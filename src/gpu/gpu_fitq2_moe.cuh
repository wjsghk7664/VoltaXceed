#pragma once
// Shared FITQ 2.0 MoE & Dense CUDA Kernels for CUDAXceed v1.1 (`Qwen4Exp` + `DeepSeek-V4.1-Flash`).
//
// Roofline-engineered, zero-spill (`0 B` ptxas stack/spill, `regs <= 128`) CUDA kernels supporting:
//   - All 15 unified FITQ 2.0 trellis codes (`fq0p5`..`fq6`, 0.50–6.00 bpw) on `input_major` `[K/16, N/16, W]` tiles
//     + `plain8` + `exact` (F32/F16/BF16)
//   - Unconditional FP32 `s_row`, Block-128 dynamic INT8 activations (`A8`, ties-to-even, 1e-8 floor),
//     exact integer factored-centre epilogue (zero FP64 regs, zero catastrophic cancellation),
//     and Sylvester FWHT Hadamard `rot_in` / `rot_out` (`1..4096`)
//   - Exact FP32-activation path for `rot_in == 1` matrices (normative FORMAT.md §4)
//   - Mixed-code grouped routed-expert MoE dispatch (`1..3`+ distinct `Fitq2Code`s in the same MoE layer,
//     matching `fitq --max-expert-codes 3`) with zero D2H sync and zero silent fallback
//   - GPU table gather (`exact` BF16/F16/F32 + `int8row` + `packedrow` `fq0p5..fq6`) for PLE / Engram / embeddings
//   - Built-in synthetic GPU+CPU parity self-check (`run_fitq2_moe_synthetic_kcheck`) for `vx gpu-kcheck --synthetic`

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "fitq/fitq2_codec.h"
#include "fitq/fitq2_file.h"

namespace vx::fitq2::gpu {

// Device-resident descriptor for a single FITQ 2.0 matrix (`packed`, `plain8`, or `exact`).
struct Fitq2MatDesc {
  StorageKind kind = StorageKind::Unknown;
  Fitq2Code code = Fitq2Code::None;
  ExactDtype exact_dtype = ExactDtype::Unknown;
  int N = 0;                 // output rows
  int K = 0;                 // input cols
  float unit = 0.0f;         // packed unit
  int rot_in = 1;            // power of 2 in [1..4096]
  int rot_out = 1;           // power of 2 in [1..4096]
  int a8_block_size = 128;   // manifest a8_block_size (0 = whole-token K)

  const uint32_t* d_streams = nullptr;  // packed [K/16, N/16, W]
  const uint8_t* d_u8 = nullptr;        // plain8 [N, K] or exact raw bytes
  const float* d_s_row = nullptr;       // packed/plain8 [N] FP32
  const uint32_t* d_sig_in = nullptr;   // optional [ceil(K/32)]
  const uint32_t* d_sig_out = nullptr;  // optional [ceil(N/32)]

  bool valid() const {
    if (N <= 0 || K <= 0) return false;
    if (kind == StorageKind::Packed) return code != Fitq2Code::None && d_streams != nullptr && d_s_row != nullptr;
    if (kind == StorageKind::Plain8) return d_u8 != nullptr && d_s_row != nullptr;
    if (kind == StorageKind::Exact) return d_u8 != nullptr && exact_dtype != ExactDtype::Unknown;
    return false;
  }
};

// Device-resident descriptor for one routed MoE expert (supports mixed codes 1..3+ in the same layer).
struct Fitq2ExpertDesc {
  uint8_t in_vram = 0;        // 1 = VRAM resident, 0 = CPU offloaded (skipped by GPU MoE kernel)
  uint8_t fused_gate_up = 1;  // 1 = fused gate_up [2*I, H]; 0 = split gate [I, H] + up [I, H]
  Fitq2Code gu_code = Fitq2Code::None;
  Fitq2Code up_code = Fitq2Code::None;
  Fitq2Code down_code = Fitq2Code::None;
  StorageKind gu_kind = StorageKind::Packed;
  StorageKind down_kind = StorageKind::Packed;
  float gu_unit = 0.0f;
  float up_unit = 0.0f;
  float down_unit = 0.0f;
  int gu_rot_in = 1;
  int gu_rot_out = 1;
  int down_rot_in = 1;
  int down_rot_out = 1;

  const uint32_t* d_gu_streams = nullptr;
  const uint8_t* d_gu_u8 = nullptr;
  const float* d_gu_s_row = nullptr;
  const uint32_t* d_gu_sig_in = nullptr;
  const uint32_t* d_gu_sig_out = nullptr;

  const uint32_t* d_up_streams = nullptr;
  const uint8_t* d_up_u8 = nullptr;
  const float* d_up_s_row = nullptr;

  const uint32_t* d_down_streams = nullptr;
  const uint8_t* d_down_u8 = nullptr;
  const float* d_down_s_row = nullptr;
  const uint32_t* d_down_sig_in = nullptr;
  const uint32_t* d_down_sig_out = nullptr;
};

// Layer-level metadata for mixed-code routed-expert MoE dispatch.
struct Fitq2MoeLayerMeta {
  const Fitq2ExpertDesc* d_experts = nullptr;  // [n_experts] in VRAM
  int n_experts = 0;
  int hidden_dim = 0;
  int inter_dim = 0;
  int a8_block_size = 128;
  // Bitmask over code slots (bit 0 = Plain8, bits 1..15 = Fitq2Code FQ0P5..FQ6) present in VRAM for this layer.
  // For `fitq --max-expert-codes 3`, at most 3 bits are set -> at most 3 zero-sync grouped launches!
  uint16_t gu_code_mask = 0;
  uint16_t down_code_mask = 0;
  // Fast path flags: true when all VRAM experts share identical input rotation (standard FITQ 2.0 layout).
  bool shared_gu_rot_in = true;
  int gu_rot_in = 1;
  const uint32_t* d_shared_gu_sig_in = nullptr;
  bool any_gu_rot_out = false;
  bool any_down_rot_out = false;
  bool any_split_gu = false;
  // Fast-path flag: true when every VRAM expert has down_rot_in in {1, 128} (enables 1-launch fused FWHT128+A8).
  bool all_down_rot_in_1_or_128 = false;
  int max_down_rot_in = 0;  // optional exact max down_rot_in across VRAM experts (0 = infer upper bound from inter_dim)
};

// Device-resident descriptor for an embedding / PLE / Engram table (`exact`, `int8row`, or `packedrow`).
struct Fitq2TableDesc {
  StorageKind kind = StorageKind::Unknown;
  Fitq2Code code = Fitq2Code::None;
  ExactDtype exact_dtype = ExactDtype::Unknown;
  int64_t rows = 0;
  int dim = 0;
  float unit = 0.0f;

  const uint32_t* d_streams = nullptr;
  const uint8_t* d_u8 = nullptr;
  const uint16_t* d_scales_f16 = nullptr;
};

// Per-engine reusable GPU scratch workspace (RAII, strictly non-static, multi-GPU safe).
struct Fitq2ActScratch {
  int device = -1;
  size_t cap_a8_bytes = 0;
  size_t cap_meta_elems = 0;
  size_t cap_rot_floats = 0;
  size_t cap_cells = 0;
  size_t cap_moe_gu_floats = 0;
  size_t cap_moe_mid_floats = 0;
  size_t cap_moe_down_floats = 0;
  size_t cap_experts = 0;
  size_t cap_grp_cells = 0;

  int8_t* d_a8 = nullptr;
  float* d_scale = nullptr;
  int32_t* d_sum_a = nullptr;
  float* d_rot_tmp = nullptr;

  int8_t* d_mid_a8 = nullptr;
  float* d_mid_scale = nullptr;
  int32_t* d_mid_sum_a = nullptr;
  size_t cap_mid_a8_bytes = 0;
  size_t cap_mid_meta_elems = 0;

  int32_t* d_gu_counts = nullptr;     // [16]
  int32_t* d_down_counts = nullptr;   // [16]
  int32_t* d_gu_cells = nullptr;      // [16 * cap_cells]
  int32_t* d_down_cells = nullptr;    // [16 * cap_cells]
  // Zero-D2H-sync GPU expert grouping buffers for batched M > 1 MoE.
  int32_t* d_exp_counts = nullptr;    // [cap_experts]
  int32_t* d_exp_offsets = nullptr;   // [cap_experts]
  int32_t* d_exp_cursor = nullptr;    // [cap_experts]
  int32_t* d_sorted_cells = nullptr;  // [cap_grp_cells]
  int32_t* d_gu_n_grps = nullptr;     // [16]
  int32_t* d_gu_grp_exp = nullptr;    // [16 * cap_grp_cells]
  int32_t* d_gu_grp_off = nullptr;    // [16 * cap_grp_cells]
  int32_t* d_gu_grp_cnt = nullptr;    // [16 * cap_grp_cells]
  int32_t* d_dn_n_grps = nullptr;     // [16]
  int32_t* d_dn_grp_exp = nullptr;    // [16 * cap_grp_cells]
  int32_t* d_dn_grp_off = nullptr;    // [16 * cap_grp_cells]
  int32_t* d_dn_grp_cnt = nullptr;    // [16 * cap_grp_cells]
  float* d_moe_gu = nullptr;          // [cap_cells * 2 * inter]
  float* d_moe_mid = nullptr;         // [cap_cells * inter]
  float* d_moe_down_tmp = nullptr;    // [cap_cells * hidden]

  Fitq2ActScratch() = default;
  ~Fitq2ActScratch();
  Fitq2ActScratch(const Fitq2ActScratch&) = delete;
  Fitq2ActScratch& operator=(const Fitq2ActScratch&) = delete;
  Fitq2ActScratch(Fitq2ActScratch&& o) noexcept;
  Fitq2ActScratch& operator=(Fitq2ActScratch&& o) noexcept;

  void release();
  cudaError_t ensure_linear(int max_rows, int max_dim, int min_a8_block = 16);
  cudaError_t ensure_rot_tmp(size_t need_floats);
  cudaError_t ensure_mid_a8(size_t need_bytes);
  cudaError_t ensure_moe(int max_rows, int top_k, int hidden_dim, int inter_dim,
                         bool need_gu_buf, bool need_down_tmp);
  cudaError_t ensure_moe_groups(int n_experts, int n_cells);
};

// Forward input rotation: `d_out[m] = H_{rot_in}(d_x[m] * diag(d_sig_in))` (supports rot_in in 1..4096).
cudaError_t launch_fitq2_rot_in_f32(const float* d_x, int M, int K,
                                    const uint32_t* d_sig_in, int rot_in,
                                    float* d_out, cudaStream_t stream);

cudaError_t launch_fitq2_rot_in_f16_to_f32(const __half* d_x, int M, int K,
                                           const uint32_t* d_sig_in, int rot_in,
                                           float* d_out, cudaStream_t stream);

// Normative Block-128 dynamic INT8 activation quantization (`ties-to-even`, `1e-8` floor, `[-127, 127]`).
cudaError_t launch_fitq2_quantize_a8(const float* d_x, int M, int K, int b_a8,
                                     int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                     cudaStream_t stream);

// Fused input rotation + Block-128 dynamic INT8 quantization.
// Uses single-launch warp-in-register FWHT-128 + A8 when `rot_in == 128 && b_a8 == 128` (zero `d_rot_tmp` round-trip).
cudaError_t launch_fitq2_rot_quant_a8_f32(const float* d_x, int M, int K,
                                          const uint32_t* d_sig_in, int rot_in, int b_a8,
                                          int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                          float* d_rot_tmp, cudaStream_t stream);

cudaError_t launch_fitq2_rot_quant_a8_f16(const __half* d_x, int M, int K,
                                          const uint32_t* d_sig_in, int rot_in, int b_a8,
                                          int8_t* d_a8, float* d_scale, int32_t* d_sum_a,
                                          float* d_rot_tmp, cudaStream_t stream);

// Inverse output rotation: `d_y[m] = diag(d_sig_out) * H_{rot_out}(d_y_in[m])` (with optional accumulate).
cudaError_t launch_fitq2_inv_rot_out_f32(const float* d_y_in, int M, int N,
                                         const uint32_t* d_sig_out, int rot_out,
                                         float* d_y_out, bool add_to_y,
                                         cudaStream_t stream);

// Pre-quantized A8 dense linear projection (ALL 15 `fq0p5..fq6` codes + `plain8` + `exact`).
// Reusable across matrices sharing the same `(rot_in, sig_in)` (e.g., Q/K/V/Indexer or gate/up).
cudaError_t launch_fitq2_linear_prequant_a8(const Fitq2MatDesc& mat,
                                            const int8_t* d_a8, const float* d_scale, const int32_t* d_sum_a,
                                            int M, int b_a8,
                                            float* d_y_out, Fitq2ActScratch& scratch,
                                            bool add_to_y, cudaStream_t stream);

// Unified dense linear projection from FP32 activations (`use_a8` defaults to true when `rot_in > 1`,
// false when `rot_in == 1` per FORMAT.md §4; set `force_a8 = true` to quantize even when `rot_in == 1`).
cudaError_t launch_fitq2_linear_f32(const Fitq2MatDesc& mat,
                                    const float* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8 = true, bool add_to_y = false, bool force_a8 = false,
                                    cudaStream_t stream = nullptr);

// Unified dense linear projection from FP16 activations.
cudaError_t launch_fitq2_linear_f16(const Fitq2MatDesc& mat,
                                    const __half* d_x, int M,
                                    float* d_y_out, Fitq2ActScratch& scratch,
                                    bool use_a8 = true, bool add_to_y = false, bool force_a8 = false,
                                    cudaStream_t stream = nullptr);

// Mixed-code (`1..3`+ distinct Fitq2Codes) grouped routed-expert MoE forward on GPU (zero D2H sync).
// Accumulates weighted outputs of all VRAM-resident experts (`in_vram == 1`) into `d_y_out[M, H]`.
// Cold CPU-offloaded experts (`in_vram == 0`) are cleanly skipped so the caller can overlap CPU AVX2 execution.
cudaError_t launch_fitq2_moe_routed_f32(const Fitq2MoeLayerMeta& meta,
                                        const float* d_x, int M,
                                        const int32_t* d_topk_ids, const float* d_topk_weights, int top_k,
                                        float* d_y_out, Fitq2ActScratch& scratch,
                                        bool add_to_y = true, float swiglu_limit = 0.0f,
                                        cudaStream_t stream = nullptr);

// GPU table gather (`exact` F32/F16/BF16, `int8row`, `packedrow` all 15 codes).
cudaError_t launch_fitq2_table_gather_f32(const Fitq2TableDesc& tbl,
                                          const int64_t* d_row_ids, int count,
                                          float* d_out, cudaStream_t stream = nullptr);

// Comprehensive live-GPU synthetic kernel check invoked by `vx gpu-kcheck --synthetic`:
//   - Tests ALL 15 `fq0p5..fq6` codes + `plain8` (decode M=1,4 & prefill M=32) + Block-128 A8 + rot_in/rot_out
//   - Tests exact FP32 path (`rot_in == 1`)
//   - Tests mixed 3-code grouped MoE dispatch (`fq2+fq3+fq4` and `fq0p5+fq3p5+fq6`, standard SwiGLU & DS41 limit=10.0)
//   - Tests `packedrow` / `int8row` / `exact` GPU table gather (PLE & Engram shapes)
//   - Verifies GPU vs CPU AVX2 vs FP64 reference (`returns number of failures`, 0 = all PASS).
int run_fitq2_moe_synthetic_kcheck(int device);

}  // namespace vx::fitq2::gpu
