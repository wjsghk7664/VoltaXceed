// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace vx::kern::hc3 {

// Canonical VTQ defaults to on. Quadpair activation quantization requires an explicit "1".
struct VoltaVtqPolicy {
  bool canonical;
  bool qp;
  int direct_gu;
  int direct_dn;
};

inline int parse_vtq_direct_mode(const char* raw) noexcept {
  const int mode = raw && *raw ? std::atoi(raw) : 2;
  return mode == 1 || mode == 2 ? mode : 0;
}

inline bool parse_volta_vtq_hc3_env(const char* raw) noexcept {
  return raw && std::string_view(raw) == "1";
}

inline VoltaVtqPolicy resolve_volta_vtq_policy(const char* hc3, const char* gu, const char* dn) noexcept {
  const std::string_view s = hc3 ? hc3 : "";
  const bool canonical = s.empty() || s == "auto" || s == "AUTO" || s == "Auto" ||
                         s == "on" || s == "ON" || s == "true" || s == "TRUE" || (hc3 && std::atoi(hc3) != 0);
  return {canonical, parse_volta_vtq_hc3_env(hc3), parse_vtq_direct_mode(gu), parse_vtq_direct_mode(dn)};
}

inline const VoltaVtqPolicy& volta_vtq_policy() noexcept {
  static const auto policy = resolve_volta_vtq_policy(
      std::getenv("VX_VOLTA_VTQ_HC3"), std::getenv("VX_VTQ_DIRECT_GU"), std::getenv("VX_VTQ_DIRECT_DN"));
  return policy;
}

// Both direct projections can change reduction order. Keep the QP tag distinct
// from older caches, whose single tag conflated all nine mode pairs.
inline constexpr uint64_t vtq_prefix_tag(const VoltaVtqPolicy& p, bool allow_qp) noexcept {
  if (allow_qp && p.qp) {
    return 0x5654514843330100ULL | (static_cast<uint64_t>(p.direct_gu) << 4) |
           static_cast<uint64_t>(p.direct_dn);
  }
  return p.canonical ? 0x5654514843330002ULL : 0;
}

}  // namespace vx::kern::hc3
