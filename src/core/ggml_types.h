#pragma once
// GGML tensor types as GGUF files store them: id, name, block size (elements) and block bytes.
// The table is ours (no ggml dependency); ids follow upstream ggml. Id 42 ("Q2_0") appears in the
// ISTA GSQ-RCO files: 64-element blocks of 18 bytes (fp16 scale + 64 x 2-bit codes, value (q - 1) * d),
// 2.25 bpw, matching the tensor byte offsets of Q2_0 tensors in GGUF shards.
#include <cstdint>
#include <optional>
#include <string_view>

namespace vx {

enum class GgmlType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
  IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
  I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
  TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, GGML_NVFP4 = 40, Q1_0 = 41, Q2_0 = 42,
  // Internal type band 48-63 (VoltaXceed-specific, not upstream ggml): expert gate / up weights packed in the 4-row
  // lane-interleaved groups of kern/expert_lane_layout.h. 48-50 = standard IQ types re-laid into 4-row groups (same block
  // size as the base type); 51-53 = NL3 non-linear 3-bit formats (quant/nl3.h, stored directly in 4-row lane layout).
  IQ3_XXS_L4 = 48, IQ3_S_L4 = 49, IQ2_S_L4 = 50, NL3_32 = 51, NL3_16 = 52, NL3_8 = 53,
  NVFP4 = 54, NVFP3 = 55,
  VX_NVFP4 = 54, VX_NVFP3 = 55,
  NL4_32 = 56, NL4_16 = 57,
  // 58-63 = FITQ 128-element self-contained rotated trellis superblocks (quant/fitq.h):
  // [2 B fp16 d | 4*W128 B FITQ 1.0 ring-128 stream] in the R_128 = D(s_128) * H_128 basis.
  FITQ_T2 = 58, FITQ_T2P5 = 59, FITQ_T3 = 60, FITQ_T3P5 = 61, FITQ_T4 = 62, FITQ_T5 = 63,
  // 64-69 = VTQ 1.0 Volta Tensor-Core Lattice Quantization 128-element (2 x R_64) superblocks (quant/vtq.h):
  VTQ_T2 = 64, VTQ_T2P5 = 65, VTQ_T3 = 66, VTQ_T3P5 = 67, VTQ_T4 = 68, VTQ_T5 = 69,
  // 70 = MXFP8 (Blackwell sm_120 native E4M3FN + per-32 UE8M0 scale: 33 B / 32 elems = 8.25 bpw)
  MXFP8 = 70,
};

struct GgmlTypeInfo {
  GgmlType type;
  std::string_view name;
  uint32_t block_elems;
  uint32_t block_bytes;
};

// nullopt for ids we do not know; callers then take the size from the tensor offsets.
std::optional<GgmlTypeInfo> ggml_type_info(uint32_t id);
std::string_view ggml_type_name(uint32_t id);  // "type<id>" for unknown ids

// Bytes of a tensor of n elements, or nullopt if the type is unknown or n is not a whole number of blocks.
std::optional<uint64_t> ggml_tensor_bytes(uint32_t id, uint64_t n_elems);

// Canonical X-macro of the 30 historical + 2 upstream (ids 40 NVFP4, 41 Q1_0) = 32 supported quantization / float formats.
// Note: ids 54 (VX_NVFP4) and 55 (VX_NVFP3) are VoltaXceed's internal 16-element micro-scaled formats; upstream ggml NVFP4 is id 40 (64 elems, 36 B).
#define VX_ALL_30_FORMATS(X) \
  X(0,  F32)     X(1,  F16)     X(2,  Q4_0)    X(3,  Q4_1)    X(6,  Q5_0)    \
  X(7,  Q5_1)    X(8,  Q8_0)    X(9,  Q8_1)    X(10, Q2_K)    X(11, Q3_K)    \
  X(12, Q4_K)    X(13, Q5_K)    X(14, Q6_K)    X(15, Q8_K)    X(16, IQ2_XXS) \
  X(17, IQ2_XS)  X(18, IQ3_XXS) X(19, IQ1_S)   X(20, IQ4_NL)  X(21, IQ3_S)   \
  X(22, IQ2_S)   X(23, IQ4_XS)  X(29, IQ1_M)   X(30, BF16)    X(34, TQ1_0)   \
  X(35, TQ2_0)   X(39, MXFP4)   X(42, Q2_0)    X(54, NVFP4)   X(55, NVFP3)

#define VX_FITQ_FORMATS(X) \
  X(58, FITQ_T2) X(59, FITQ_T2P5) X(60, FITQ_T3) X(61, FITQ_T3P5) X(62, FITQ_T4) X(63, FITQ_T5)

#define VX_VTQ_FORMATS(X) \
  X(64, VTQ_T2) X(65, VTQ_T2P5) X(66, VTQ_T3) X(67, VTQ_T3P5) X(68, VTQ_T4) X(69, VTQ_T5)

#define VX_ALL_FORMATS(X) \
  VX_ALL_30_FORMATS(X) X(40, GGML_NVFP4) X(41, Q1_0) VX_FITQ_FORMATS(X) VX_VTQ_FORMATS(X)

#define VX_ALL_30_FORMAT_IDS(X) \
  X(0)  X(1)  X(2)  X(3)  X(6)  X(7)  X(8)  X(9)  X(10) X(11) \
  X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) \
  X(22) X(23) X(29) X(30) X(34) X(35) X(39) X(42) X(54) X(55)

#define VX_FITQ_FORMAT_IDS(X) \
  X(58) X(59) X(60) X(61) X(62) X(63)

#define VX_VTQ_FORMAT_IDS(X) \
  X(64) X(65) X(66) X(67) X(68) X(69)

#define VX_ALL_FORMAT_IDS(X) \
  VX_ALL_30_FORMAT_IDS(X) X(40) X(41) VX_FITQ_FORMAT_IDS(X) VX_VTQ_FORMAT_IDS(X)

inline constexpr uint32_t kAll30Formats[30] = {
#define VX_FMT_ID_ITEM(id, name) static_cast<uint32_t>(id),
  VX_ALL_30_FORMATS(VX_FMT_ID_ITEM)
#undef VX_FMT_ID_ITEM
};

inline constexpr uint32_t kAllFormats[44] = {
#define VX_FMT_ID_ITEM(id, name) static_cast<uint32_t>(id),
  VX_ALL_FORMATS(VX_FMT_ID_ITEM)
#undef VX_FMT_ID_ITEM
};

// True iff `id` is supported by the engine's runtime 32-element dequantizer (`kern::deq32_rt` & `quant::dequant_row`).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool ggml_deq32_supported(uint32_t id) noexcept {
  switch (id) {
#define VX_DEQ32_SUP_CASE(ID) case ID:
    VX_ALL_FORMAT_IDS(VX_DEQ32_SUP_CASE)
#undef VX_DEQ32_SUP_CASE
      return true;
    default:
      return false;
  }
}

// True iff `id` is supported for routed expert gate/up matrices with dimensions [cols, rows] (either any standard
// 32-aligned deq32 format or VoltaXceed's 4-row lane-laid L4/NL3/NL4 formats with cols == 2560 and rows % 4 == 0).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool ggml_routed_gate_up_supported(uint32_t id, uint64_t cols, uint64_t rows) noexcept {
  if (ggml_deq32_supported(id)) return (cols > 0) && ((cols % 32) == 0);
  switch (id) {
    case static_cast<uint32_t>(GgmlType::IQ3_XXS_L4):
    case static_cast<uint32_t>(GgmlType::IQ3_S_L4):
    case static_cast<uint32_t>(GgmlType::IQ2_S_L4):
    case static_cast<uint32_t>(GgmlType::NL3_32):
    case static_cast<uint32_t>(GgmlType::NL3_16):
    case static_cast<uint32_t>(GgmlType::NL3_8):
    case static_cast<uint32_t>(GgmlType::NL4_32):
    case static_cast<uint32_t>(GgmlType::NL4_16):
      return (cols == 2560) && (rows > 0) && ((rows % 4) == 0);
    default:
      return false;
  }
}

}  // namespace vx
