#pragma once
// Exact dequantization of GGUF tensor rows to fp32 (the reference path: ref/ and every kernel test),
// unified across CUDAXceed MoE/Hybrid and Universal Dense/VLM engines.
// Supports all 30 upstream GGML formats (F32, F16 incl. sNaN->qNaN, BF16, Q1_0, Q2_0, Q4_0..Q8_1, Q2_K..Q8_K,
// IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4, GGML_NVFP4 id 40) plus internal VX_NVFP4/VX_NVFP3 (54/55),
// FITQ_T2..T5 (58..63), VTQ_T2..T5 (64..69), and Blackwell MXFP8 (70).
#include <cstddef>
#include <cstdint>

namespace vx::quant {

// True if dequant_row supports this ggml type id.
bool dequant_supported(uint32_t type);
inline bool can_dequant_type(uint32_t type) { return dequant_supported(type); }

// Dequantize n elements (a whole number of blocks) starting at the block that src points to. The lane-laid expert types
// 48-53 have no row address (4-row groups) and are refused here: use dequant_row_l4.
void dequant_row(uint32_t type, const uint8_t* src, float* dst, int64_t n);

// Overload used by Xceed-Dense modules (`(type, src, ncols, dst)` argument order).
inline void dequant_row(uint32_t type, const uint8_t* src, int ncols, float* dst) {
  dequant_row(type, src, dst, static_cast<int64_t>(ncols));
}

// Same as `dequant_row`, applying an optional per-tensor `scale2` multiplier (ModelOpt NVFP4 `weight_scale_2`).
void dequant_row_scaled(uint32_t type, const uint8_t* src, int ncols, float scale2, float* dst);

// Byte stride of one row of `ncols` elements in format `type`. Throws vx::Error if unsupported or misaligned.
size_t row_bytes(uint32_t type, int ncols);

// True for the lane-laid gate / up types: 48-50 (IQ re-laid, kern/expert_lane_layout.h) and 51-53 (NL3, quant/nl3.h).
bool dequant_l4_supported(uint32_t type);

// Row r (ncols = 2560 values) of a lane-laid gate / up matrix whose first group is at mat; same values as the GGUF row
// (48-50: dequant_row of the canonical row; 51-53: the NL3 reconstruction bit for bit).
void dequant_row_l4(uint32_t type, const uint8_t* mat, int64_t r, float* dst, int64_t ncols, int64_t nrows = -1);

float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);
inline float fp16_to_fp32(uint16_t h) { return f16_to_f32(h); }
inline float bf16_to_fp32(uint16_t b) { return bf16_to_f32(b); }
uint16_t fp32_to_fp16(float f);
uint16_t fp32_to_bf16(float f);

// Quantizes one FP32 row (`ncols` multiple of 32) to Q8_0 (34 bytes per 32 elems).
void quantize_row_q8_0(const float* src, int ncols, uint8_t* dst);

// Deterministic host FITQ-128 block encoder (greedy coordinate pass) for CPU-only host CTests.
void encode_fitq128_host_test(uint32_t type, const float* src, int ncols, uint8_t* dst);

}  // namespace vx::quant
