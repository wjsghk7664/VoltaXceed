#pragma once
// Shared strict CLI argument parsing utilities used across vx, vx-serve, and vx-spec.
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/error.h"

namespace vx::cli {

inline std::string_view trim_ascii(std::string_view sv) {
  size_t b = 0;
  size_t e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return sv.substr(b, e - b);
}

// Normalizes a case-insensitive boolean flag token ("1"/"true"/"on" -> "1", "0"/"false"/"off" -> "0").
inline std::optional<std::string> norm_bool01(std::string_view sv) {
  std::string lv(sv);
  for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
  if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
  return std::nullopt;
}

inline int parse_strict_int(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected integer, got '{}'", label, raw);
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return v;
}

inline int64_t parse_strict_i64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<int64_t>(v);
}

inline uint64_t parse_strict_u64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty() || s[0] == '-') fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<uint64_t>(v);
}

inline double parse_strict_double(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected finite number, got '{}'", label, raw);
  size_t end_pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected finite number, got '{}'", label, raw);
  }
  if (end_pos != s.size() || !std::isfinite(v)) fail("{}: expected finite number, got '{}'", label, raw);
  return v;
}

}  // namespace vx::cli
