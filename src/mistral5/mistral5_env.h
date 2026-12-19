#pragma once
// Shared strict environment-variable parsers for Mistral 5 public VX_M5_* controls.
// Host-only header (no CUDA runtime includes) so the CUDA engine, CPU MoE pool, and
// host-only unit tests exercise the exact same parsing logic against vx::kPublicEnvVars.
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "core/error.h"

namespace vx::mistral5 {

enum class M5TriState { Auto, Off, On };

inline std::string trim_lower_m5_env(std::string_view raw) {
  size_t b = 0;
  while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  size_t e = raw.size();
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

inline int parse_strict_m5_env_int(std::string_view name, const std::string& norm) {
  if (norm.empty()) {
    throw vx::Error(std::string("mistral5: invalid empty integer value for ") + std::string(name));
  }
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(norm.c_str(), &end, 10);
  if (end == norm.c_str() || *end != '\0' || errno == ERANGE ||
      v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    throw vx::Error(std::string("mistral5: invalid integer value '") + norm +
                    "' for " + std::string(name));
  }
  return static_cast<int>(v);
}

// Parses a tri-state env var supporting unset/empty/"auto", "0"/"off"/"false", or "1"/"on"/"true" (or positive int).
inline M5TriState parse_m5_tristate_env(std::string_view name, const char* raw) {
  if (!raw) return M5TriState::Auto;
  const std::string s = trim_lower_m5_env(raw);
  if (s.empty() || s == "auto") return M5TriState::Auto;
  if (s == "0" || s == "off" || s == "false") return M5TriState::Off;
  if (s == "1" || s == "on" || s == "true") return M5TriState::On;
  const int v = parse_strict_m5_env_int(name, s);
  if (v == 0) return M5TriState::Off;
  if (v > 0) return M5TriState::On;
  throw vx::Error(std::string("mistral5: invalid negative value '") + s +
                  "' for " + std::string(name) + " (expected auto, 0, or 1)");
}

// Parses an optional positive integer env var (unset/empty/"auto" -> std::nullopt; <=0 or non-int -> throw).
inline std::optional<int> parse_m5_auto_positive_int_env(std::string_view name, const char* raw,
                                                         bool allow_zero_as_auto = false) {
  if (!raw) return std::nullopt;
  const std::string s = trim_lower_m5_env(raw);
  if (s.empty() || s == "auto") return std::nullopt;
  const int v = parse_strict_m5_env_int(name, s);
  if (v == 0 && allow_zero_as_auto) return std::nullopt;
  if (v <= 0) {
    throw vx::Error(std::string("mistral5: ") + std::string(name) + "=" + std::to_string(v) +
                    " must be >= 1 (or 'auto')");
  }
  return v;
}

// Parses an optional non-negative integer env var (unset/empty/"auto" -> std::nullopt; <0 or non-int -> throw).
inline std::optional<int> parse_m5_auto_nonneg_int_env(std::string_view name, const char* raw) {
  if (!raw) return std::nullopt;
  const std::string s = trim_lower_m5_env(raw);
  if (s.empty() || s == "auto") return std::nullopt;
  const int v = parse_strict_m5_env_int(name, s);
  if (v < 0) {
    throw vx::Error(std::string("mistral5: ") + std::string(name) + "=" + std::to_string(v) +
                    " must be >= 0 (or 'auto')");
  }
  return v;
}

}  // namespace vx::mistral5
