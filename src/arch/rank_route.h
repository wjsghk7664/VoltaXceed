#pragma once
// src/arch/rank_route.h
// Per-GPU independent execution route resolver for homogeneous and heterogeneous multi-GPU rigs.
//
// Guarantees that EVERY GPU in a mixed rig (intra-architecture e.g. RTX 3090 + RTX 3060, or
// cross-architecture e.g. RTX 5090 sm_120a + RTX 3090 sm_86 + V100 sm_70) independently selects
// its own optimal compiled arch pack, Tensor Core MMA route, async pipeline depth, and SMEM cap
// without ever downgrading faster/newer cards to the lowest common denominator.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "arch/execution_tier.h"

namespace vx::arch {

enum class WireDtype {
  Fp32 = 0,
  Fp16 = 1,
  Bf16 = 2,
};

inline const char* wire_dtype_name(WireDtype w) {
  switch (w) {
    case WireDtype::Fp32: return "fp32";
    case WireDtype::Fp16: return "fp16";
    case WireDtype::Bf16: return "bf16";
  }
  return "fp16";
}

struct RankRoute {
  int rank = 0;
  int device = 0;
  std::string name;
  int cc_major = 7;
  int cc_minor = 0;
  int sm_count = 0;
  int optin_smem_bytes = 49152;
  uint64_t vram_bytes = 0;
  double vram_bw_gbs = 0.0;
  ModelFamily family = ModelFamily::Qwen4Exp;
  const char* active_pack = "portable";
  ExecutionTier tier = ExecutionTier::PortableCompat;
  const char* tier_slug = "portable_compat";
  const char* mma_route = "portable/dp4a";
  bool prefer_imma = false;
  bool supports_bf16_wire = false;
  bool supports_fp8_e4m3 = false;
  bool supports_nvfp4 = false;
  bool supports_vtq_hmma = false;
  int cp_async_stages = 0;
  bool forced_portable = false;

  int cc() const { return cc_major * 10 + cc_minor; }
};

inline int default_optin_smem_for_cc(int cc) {
  if (cc >= 100 && cc < 120) return 233472;  // Blackwell Datacenter B100/B200 (228 KB)
  if (cc >= 120) return 101376;              // Blackwell GeForce/Workstation sm_120a/121a (99 KB)
  if (cc >= 90) return 233472;               // Hopper H100/H200 (228 KB)
  if (cc == 80 || cc == 87) return 167936;   // Ampere GA100 / Orin (164 KB)
  if (cc >= 86) return 102400;               // Ampere sm_86 / Ada sm_89 (100 KB)
  if (cc == 75) return 65536;                // Turing sm_75 (64 KB)
  if (cc == 70) return 98304;                // Volta sm_70 (96 KB)
  return 49152;                              // Pascal sm_61 (48 KB)
}

inline RankRoute resolve_rank_route(ModelFamily family,
                                    int rank,
                                    int device,
                                    int cc_major,
                                    int cc_minor,
                                    int sm_count = 0,
                                    int optin_smem_bytes = 0,
                                    uint64_t vram_bytes = 0,
                                    double vram_bw_gbs = 0.0,
                                    std::string name = "",
                                    bool force_portable = false) {
  RankRoute r;
  r.rank = rank;
  r.device = device;
  r.name = std::move(name);
  r.cc_major = cc_major;
  r.cc_minor = cc_minor;
  r.sm_count = sm_count;
  const int cc = cc_major * 10 + cc_minor;
  r.optin_smem_bytes = (optin_smem_bytes > 0) ? optin_smem_bytes : default_optin_smem_for_cc(cc);
  r.vram_bytes = vram_bytes;
  r.vram_bw_gbs = vram_bw_gbs;
  r.family = family;
  r.supports_bf16_wire = (cc >= 80);
  r.supports_fp8_e4m3 = (cc >= 89);
  r.forced_portable = force_portable;

  if (cc >= 100) {
    r.cp_async_stages = 3;
    r.prefer_imma = (cc >= 120);
  } else if (cc >= 90 || cc == 80 || cc == 87) {
    r.cp_async_stages = 3;
    r.prefer_imma = (cc == 87);
  } else if (cc >= 86) {
    r.cp_async_stages = 2;
    r.prefer_imma = true;
  } else {
    r.cp_async_stages = 0;
    r.prefer_imma = (cc == 75);
  }

  if (force_portable) {
    r.active_pack = "portable";
    r.tier = ExecutionTier::PortableCompat;
    r.tier_slug = "portable_compat";
    r.mma_route = "portable/forced";
    return r;
  }

  const SupportStatus st = query_model_support(family, cc_major, cc_minor);
  r.tier = st.tier;
  r.tier_slug = st.tier_slug;
  if (st.tier == ExecutionTier::Unsupported) {
    r.active_pack = "none";
    r.mma_route = "unsupported (disabled in build)";
    return r;
  }

  const bool is_volta = (cc == 70);
  const bool is_turing = (cc == 75);
  const bool is_ampere = (cc == 80 || cc == 86 || cc == 87);
  const bool is_ada = (cc == 89);
  const bool is_blackwell = (cc == 100 || cc == 120 || cc == 121);

  if (is_blackwell && is_pack_compiled("blackwell") && st.tier == ExecutionTier::NativeSpecialized) {
    r.active_pack = "blackwell";
    r.supports_nvfp4 = true;
    r.mma_route = "5th-gen NVFP4/MXFP8 (mxf4nvf4) + 3-stage";
  } else if (is_ada && is_pack_compiled("ada") && st.tier == ExecutionTier::NativeSpecialized) {
    r.active_pack = "ada";
    r.mma_route = "Ada-Dual-8 (AdaPair-S8 IMMA + Full-Rate FP8 E4M3 + Adaptive L2)";
  } else if (is_ampere && is_pack_compiled("ampere") && st.tier == ExecutionTier::NativeSpecialized) {
    r.active_pack = "ampere";
    r.mma_route = (cc == 80 || cc == 87)
                      ? "IMMA 16x8x32 / HMMA 16x8x16 + 3-stage cp.async"
                      : "IMMA 16x8x32 + 2-stage cp.async";
  } else if (is_turing && is_pack_compiled("turing") && st.tier == ExecutionTier::NativeSpecialized) {
    r.active_pack = "turing";
    r.mma_route = "TuringQ IMMA.8832/8816 + HMMA.1688 + ldmatrix (64 KiB SMEM)";
  } else if (is_volta && is_pack_compiled("volta") &&
             st.tier == ExecutionTier::NativeSpecialized) {
    r.active_pack = "volta";
    r.supports_vtq_hmma = true;
    r.mma_route = "HMMA.884 (m8n8k4) + VTQ 1.0";
  } else {
    r.active_pack = "portable";
    if (cc >= 100) {
      r.mma_route = "portable/sm100+ (m16n8k16/IMMA fallback)";
    } else if (cc >= 80) {
      r.mma_route = "portable/sm80+ (m16n8k16/dp4a fallback)";
    } else if (cc == 75) {
      r.mma_route = "portable/sm75 (m16n8k8/dp4a)";
    } else if (cc == 70) {
      r.mma_route = "portable/sm70 (HMMA.884/dp4a)";
    } else {
      r.mma_route = "portable/sm61 (dp4a/FP32)";
    }
  }
  return r;
}

struct ClusterRouteSummary {
  std::vector<RankRoute> ranks;
  bool is_heterogeneous_arch = false;
  bool is_heterogeneous_vram = false;
  bool is_heterogeneous_speed = false;
  WireDtype safe_wire_dtype = WireDtype::Fp16;

  bool is_heterogeneous() const {
    return is_heterogeneous_arch || is_heterogeneous_vram || is_heterogeneous_speed;
  }

  std::string format_report(const char* mode_label, const char* link_summary) const {
    std::string out;
    const char* kind = is_heterogeneous_arch
                           ? "Cross-Architecture Heterogeneous"
                           : (is_heterogeneous() ? "Intra-Architecture Heterogeneous" : "Homogeneous");
    out += std::format("Route Plan ({} GPU{}, {}, mode={}, wire={}):\n",
                       ranks.size(), ranks.size() == 1 ? "" : "s", kind,
                       mode_label ? mode_label : "auto", wire_dtype_name(safe_wire_dtype));
    for (const auto& r : ranks) {
      const double gib = static_cast<double>(r.vram_bytes) / (1024.0 * 1024.0 * 1024.0);
      out += std::format("  Rank {} | GPU {}: {} (sm_{}{}, {} SMs, {:.1f} GiB, {:.0f} GB/s) -> [{} / {}] ({})\n",
                         r.rank, r.device, r.name.empty() ? "CUDA GPU" : r.name,
                         r.cc_major, r.cc_minor, r.sm_count, gib, r.vram_bw_gbs,
                         r.active_pack, r.tier_slug, r.mma_route);
    }
    if (link_summary && *link_summary) {
      out += std::format("  Interconnect: {}\n", link_summary);
    }
    return out;
  }
};

inline ClusterRouteSummary summarize_cluster_routes(std::vector<RankRoute> ranks,
                                                    bool deterministic_fp32 = false) {
  ClusterRouteSummary s;
  s.ranks = std::move(ranks);
  if (s.ranks.empty()) return s;

  const int cc0 = s.ranks.front().cc();
  uint64_t min_v = UINT64_MAX, max_v = 0;
  double min_bw = 1e18, max_bw = 0.0;
  for (const auto& r : s.ranks) {
    if (r.cc() != cc0) s.is_heterogeneous_arch = true;
    if (r.vram_bytes > 0) {
      min_v = std::min(min_v, r.vram_bytes);
      max_v = std::max(max_v, r.vram_bytes);
    }
    if (r.vram_bw_gbs > 0.0) {
      min_bw = std::min(min_bw, r.vram_bw_gbs);
      max_bw = std::max(max_bw, r.vram_bw_gbs);
    }
  }
  if (max_v > 0 && min_v < UINT64_MAX) {
    s.is_heterogeneous_vram = (static_cast<double>(min_v) < 0.85 * static_cast<double>(max_v));
  }
  if (max_bw > 0.0 && min_bw < 1e17) {
    s.is_heterogeneous_speed = (min_bw < 0.75 * max_bw);
  }
  if (deterministic_fp32) {
    s.safe_wire_dtype = WireDtype::Fp32;
  } else {
    // Use IEEE FP16 by default for cross-arch safety (including Volta sm_70).
    s.safe_wire_dtype = WireDtype::Fp16;
  }
  return s;
}

inline bool cluster_allows_bf16_wire(const std::vector<RankRoute>& ranks) {
  if (ranks.empty()) return false;
  for (const auto& r : ranks) {
    if (!r.supports_bf16_wire) return false;
  }
  return true;
}

}  // namespace vx::arch
