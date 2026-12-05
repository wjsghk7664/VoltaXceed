#pragma once
// Runtime KV-cache element precision mode.
// Default initial mode comes from the CMake build variant (VX_KV_MODE = f16 | k32 | f32 | i8),
// while --kv f16|k32|f32|i8, VX_KV_DTYPE, or --mode exact can switch KV precision at runtime
// within a single binary without recompiling.
#include <cstdint>
#include <optional>
#include <string_view>

namespace vx {

enum class KvMode : uint8_t {
  F16 = 0,     // K fp16 (2 B) + V fp16 (2 B): 26,112 B/tok (default)
  K32V16 = 1,  // K fp32 (4 B) + V fp16 (2 B): 38,400 B/tok (opt-in kv_k32)
  F32 = 2,     // K fp32 (4 B) + V fp32 (4 B): 50,688 B/tok (Exact mode)
  Int8 = 3,    // K int8 (1 B) + V int8 (1 B) + fp16 scales per 64: opt-in kv_int8
};

inline constexpr KvMode kDefaultKvMode =
#if defined(VX_KV_INT8)
    KvMode::Int8;
#elif defined(VX_KV_FP32) || (defined(VX_K_FP32) && defined(VX_V_FP32))
    KvMode::F32;
#elif defined(VX_K_FP32)
    KvMode::K32V16;
#else
    KvMode::F16;
#endif

#if defined(__CUDACC__)
#define VX_KV_HD __host__ __device__
#else
#define VX_KV_HD
#endif

VX_KV_HD inline constexpr int kv_k_bytes(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 4 : (m == KvMode::Int8 ? 1 : 2);
}

VX_KV_HD inline constexpr int kv_v_bytes(KvMode m) {
  return (m == KvMode::F32) ? 4 : (m == KvMode::Int8 ? 1 : 2);
}

VX_KV_HD inline constexpr int kv_group_scale_bytes(KvMode m) {
  return (m == KvMode::Int8) ? 2 : 0;
}

// ggml type id: F32 = 0, F16 = 1, I8 = 24
VX_KV_HD inline constexpr uint32_t kv_k_type_id(KvMode m) {
  return (m == KvMode::F32 || m == KvMode::K32V16) ? 0u : (m == KvMode::Int8 ? 24u : 1u);
}

VX_KV_HD inline constexpr uint32_t kv_v_type_id(KvMode m) {
  return (m == KvMode::F32) ? 0u : (m == KvMode::Int8 ? 24u : 1u);
}

#undef VX_KV_HD

inline constexpr const char* kv_mode_name(KvMode m) {
  switch (m) {
    case KvMode::F16: return "f16";
    case KvMode::K32V16: return "k32";
    case KvMode::F32: return "f32";
    case KvMode::Int8: return "i8";
  }
  return "f16";
}

inline std::optional<KvMode> parse_kv_mode(std::string_view s) {
  if (s.empty() || s == "auto") return std::nullopt;
  if (s == "f16" || s == "fp16" || s == "kv_fp16" || s == "kv-fp16") return KvMode::F16;
  if (s == "k32" || s == "k32v16" || s == "kv_k32" || s == "kv-k32") return KvMode::K32V16;
  if (s == "f32" || s == "fp32" || s == "exact") return KvMode::F32;
  if (s == "i8" || s == "int8" || s == "q8" || s == "kv_int8" || s == "kv-int8") return KvMode::Int8;
  return std::nullopt;
}

}  // namespace vx
