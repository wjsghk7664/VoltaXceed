#include "core/ggml_types.h"

#include <array>
#include <limits>
#include <string>

namespace vx {
namespace {

constexpr std::array kTypes = {
    GgmlTypeInfo{GgmlType::F32, "F32", 1, 4},          GgmlTypeInfo{GgmlType::F16, "F16", 1, 2},
    GgmlTypeInfo{GgmlType::Q4_0, "Q4_0", 32, 18},      GgmlTypeInfo{GgmlType::Q4_1, "Q4_1", 32, 20},
    GgmlTypeInfo{GgmlType::Q5_0, "Q5_0", 32, 22},      GgmlTypeInfo{GgmlType::Q5_1, "Q5_1", 32, 24},
    GgmlTypeInfo{GgmlType::Q8_0, "Q8_0", 32, 34},      GgmlTypeInfo{GgmlType::Q8_1, "Q8_1", 32, 36},
    GgmlTypeInfo{GgmlType::Q2_K, "Q2_K", 256, 84},     GgmlTypeInfo{GgmlType::Q3_K, "Q3_K", 256, 110},
    GgmlTypeInfo{GgmlType::Q4_K, "Q4_K", 256, 144},    GgmlTypeInfo{GgmlType::Q5_K, "Q5_K", 256, 176},
    GgmlTypeInfo{GgmlType::Q6_K, "Q6_K", 256, 210},    GgmlTypeInfo{GgmlType::Q8_K, "Q8_K", 256, 292},
    GgmlTypeInfo{GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66}, GgmlTypeInfo{GgmlType::IQ2_XS, "IQ2_XS", 256, 74},
    GgmlTypeInfo{GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98}, GgmlTypeInfo{GgmlType::IQ1_S, "IQ1_S", 256, 50},
    GgmlTypeInfo{GgmlType::IQ4_NL, "IQ4_NL", 32, 18},  GgmlTypeInfo{GgmlType::IQ3_S, "IQ3_S", 256, 110},
    GgmlTypeInfo{GgmlType::IQ2_S, "IQ2_S", 256, 82},   GgmlTypeInfo{GgmlType::IQ4_XS, "IQ4_XS", 256, 136},
    GgmlTypeInfo{GgmlType::I8, "I8", 1, 1},            GgmlTypeInfo{GgmlType::I16, "I16", 1, 2},
    GgmlTypeInfo{GgmlType::I32, "I32", 1, 4},          GgmlTypeInfo{GgmlType::I64, "I64", 1, 8},
    GgmlTypeInfo{GgmlType::F64, "F64", 1, 8},          GgmlTypeInfo{GgmlType::IQ1_M, "IQ1_M", 256, 56},
    GgmlTypeInfo{GgmlType::BF16, "BF16", 1, 2},        GgmlTypeInfo{GgmlType::TQ1_0, "TQ1_0", 256, 54},
    GgmlTypeInfo{GgmlType::TQ2_0, "TQ2_0", 256, 66},   GgmlTypeInfo{GgmlType::MXFP4, "MXFP4", 32, 17},
    GgmlTypeInfo{GgmlType::GGML_NVFP4, "NVFP4", 64, 36}, GgmlTypeInfo{GgmlType::Q1_0, "Q1_0", 128, 18},
    GgmlTypeInfo{GgmlType::Q2_0, "Q2_0", 64, 18},
    GgmlTypeInfo{GgmlType::IQ3_XXS_L4, "IQ3_XXS_L4", 256, 98}, GgmlTypeInfo{GgmlType::IQ3_S_L4, "IQ3_S_L4", 256, 110},
    GgmlTypeInfo{GgmlType::IQ2_S_L4, "IQ2_S_L4", 256, 82},     GgmlTypeInfo{GgmlType::NL3_32, "NL3_32", 256, 102},
    GgmlTypeInfo{GgmlType::NL3_16, "NL3_16", 256, 106},        GgmlTypeInfo{GgmlType::NL3_8, "NL3_8", 256, 114},
    GgmlTypeInfo{GgmlType::VX_NVFP4, "VX_NVFP4", 32, 18},       GgmlTypeInfo{GgmlType::VX_NVFP3, "VX_NVFP3", 32, 14},
    GgmlTypeInfo{GgmlType::NL4_32, "NL4_32", 256, 134},         GgmlTypeInfo{GgmlType::NL4_16, "NL4_16", 256, 138},
    GgmlTypeInfo{GgmlType::FITQ_T2, "FITQ_T2", 128, 34},        GgmlTypeInfo{GgmlType::FITQ_T2P5, "FITQ_T2P5", 128, 42},
    GgmlTypeInfo{GgmlType::FITQ_T3, "FITQ_T3", 128, 50},        GgmlTypeInfo{GgmlType::FITQ_T3P5, "FITQ_T3P5", 128, 58},
    GgmlTypeInfo{GgmlType::FITQ_T4, "FITQ_T4", 128, 66},        GgmlTypeInfo{GgmlType::FITQ_T5, "FITQ_T5", 128, 82},
    GgmlTypeInfo{GgmlType::VTQ_T2, "VTQ_T2", 128, 34},          GgmlTypeInfo{GgmlType::VTQ_T2P5, "VTQ_T2P5", 128, 42},
    GgmlTypeInfo{GgmlType::VTQ_T3, "VTQ_T3", 128, 50},          GgmlTypeInfo{GgmlType::VTQ_T3P5, "VTQ_T3P5", 128, 58},
    GgmlTypeInfo{GgmlType::VTQ_T4, "VTQ_T4", 128, 66},          GgmlTypeInfo{GgmlType::VTQ_T5, "VTQ_T5", 128, 82},
    GgmlTypeInfo{GgmlType::MXFP8, "MXFP8", 32, 33},
};

}  // namespace

std::optional<GgmlTypeInfo> ggml_type_info(uint32_t id) {
  for (const auto& t : kTypes)
    if (static_cast<uint32_t>(t.type) == id) return t;
  return std::nullopt;
}

std::string_view ggml_type_name(uint32_t id) {
  if (auto t = ggml_type_info(id)) return t->name;
  static thread_local std::string unknown;
  unknown = "type" + std::to_string(id);
  return unknown;
}

std::optional<uint64_t> ggml_tensor_bytes(uint32_t id, uint64_t n_elems) {
  auto t = ggml_type_info(id);
  if (!t || n_elems % t->block_elems != 0) return std::nullopt;
  const uint64_t n_blocks = n_elems / t->block_elems;
  if (t->block_bytes > 0 && n_blocks > std::numeric_limits<uint64_t>::max() / t->block_bytes) return std::nullopt;
  return n_blocks * t->block_bytes;
}

}  // namespace vx
