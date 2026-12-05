#pragma once
// Exact dequantization of GGUF tensor rows to fp32 (the reference path: ref/ and every kernel test).
// Formulas follow ggml's dequantize_row_* in the same operation order, matching upstream ggml bit-for-bit
// across all 30 upstream formats (F32, F16 incl. sNaN->qNaN, BF16, Q1_0, Q2_0, Q4_0..Q8_1, Q2_K..Q8_K,
// IQ1_S..IQ4_XS, TQ1_0, TQ2_0, MXFP4 incl. e=0xFF and +0.0f nibble 8, NVFP4 id 40) plus internal VX_NVFP4/VX_NVFP3 (54/55).
#include <cstdint>

namespace vx::quant {

// True if dequant_row supports this ggml type id.
bool dequant_supported(uint32_t type);

// Dequantize n elements (a whole number of blocks) starting at the block that src points to. The lane-laid expert types
// 48-53 have no row address (4-row groups) and are refused here: use dequant_row_l4.
void dequant_row(uint32_t type, const uint8_t* src, float* dst, int64_t n);

// True for the lane-laid gate / up types: 48-50 (IQ re-laid, kern/expert_lane_layout.h) and 51-53 (NL3, quant/nl3.h).
bool dequant_l4_supported(uint32_t type);

// Row r (ncols = 2560 values) of a lane-laid gate / up matrix whose first group is at mat; same values as the GGUF row
// (48-50: dequant_row of the canonical row; 51-53: the NL3 reconstruction bit for bit).
void dequant_row_l4(uint32_t type, const uint8_t* mat, int64_t r, float* dst, int64_t ncols, int64_t nrows = -1);

float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);

}  // namespace vx::quant
