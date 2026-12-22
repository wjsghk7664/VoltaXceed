#pragma once
// Clean-room topology-adaptive collective dispatch policy for Wave 1B (Pillars 2A & 2B).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under -DVX_CUDA=OFF).
//
// Dispatches all multi-GPU decode/verify collective and fusion paths strictly via
// ExecTopologyDesc / CommLinkKind (never hardcoding 4x NVLink):
//   - SingleGpu   : local bypass (0 P2P alloc, 0 sync)
//   - PipelineHop : PP Inbox/Link handoff
//   - HostMailbox : mapped-host LL8 / Host-L3 fallback (non-P2P / strict IOMMU / cross-NUMA PCIe)
//   - PcieP2P     : symmetric LL16-F16 (2x less PCIe wire than FP32) with CTA cap <= 8
//   - NvLinkMesh  : symmetric LL16-F16 across 2x, 3x (odd), and 4x NVLink (3-peer / RSAG on 4x)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "multi/exec_topology.h"

namespace vx::multi {

enum class CollectivePath : uint8_t {
  BypassLocal = 0,
  PipelineLink,
  HostMailbox,
  PcieP2pLl16,
  NvLinkLl16Generic,
  NvLinkLl16ThreePeer,
  NvLinkLl16Rsag
};

struct CollectivePlan {
  CollectivePath path = CollectivePath::BypassLocal;
  bool use_ll16_f16 = false;        // symmetric 6xFP16+seq (2.67 B/elem) instead of 3xFP32+seq (5.33 B/elem)
  bool use_direct_push = false;     // EpDirectPushLL16 zero-ybuf GEMV/TC2 epilogue + poll-only inject
  bool use_w2_direct_accum = false; // MoE W2 direct-accumulate into [R,H] ybuf (eliminates [C,H] dbuf)
  bool use_hc_1hop = false;         // fused inject + hyp4s + ss4 / post-inject HC 1-hop
  int cta_cap = 0;                  // maximum CTAs for collective kernel (<=8 on PCIe P2P, SM-scaled on NVLink)
  int peer_count = 0;               // active peer count = max(0, world - 1)
};

// Shared row capacity for g_q8s_ss4 / g_q8s_ss4_ffn workspace arrays (src/arch/volta/l1x_tc2_volta.cuh).
// Every fused SS4 AllReduce dispatch MUST check ss4_rows_in_bounds(R, cap) and fall back cleanly above it.
inline constexpr int kSs4MaxRows = 512;

inline bool ss4_rows_in_bounds(int R, int cap) noexcept {
  return R >= 1 && R <= kSs4MaxRows && R <= cap;
}

// Dedicated small-R row cap & disjoint ring contract for EpDirectPushLL16 (8B uint2 {h16, seq}).
// DirectPush MUST reside in its own physically disjoint ring (`peer_dp_ll8`), NEVER aliasing the
// 16B `peer_ll8` LL16 ring (whose 2nd 32-bit payload word sits at the exact offset of uint2::y seq!).
inline constexpr int kDirectPushMaxRows = 4;

inline size_t direct_push_ring_bytes(int world, int dp_rows_cap, int H, int slots = 4) noexcept {
  if (world <= 1 || dp_rows_cap <= 0 || H <= 0 || slots <= 0) return 0u;
  return static_cast<size_t>(slots) * static_cast<size_t>(world) *
         static_cast<size_t>(std::min(dp_rows_cap, kDirectPushMaxRows)) * static_cast<size_t>(H) * 8u;
}

inline bool direct_push_ring_disjoint(uintptr_t dp_base, size_t dp_bytes,
                                      uintptr_t ll8_base, size_t ll8_bytes) noexcept {
  if (dp_base == 0u || ll8_base == 0u || dp_bytes == 0u || ll8_bytes == 0u) return false;
  const uintptr_t dp_end = dp_base + dp_bytes;
  const uintptr_t ll8_end = ll8_base + ll8_bytes;
  if (dp_end < dp_base || ll8_end < ll8_base) return false;
  return (dp_end <= ll8_base) || (ll8_end <= dp_base);
}

// Canonical VX_TP_LL16 parser (VoltaXceed default is 1 when unset or empty, matching
// src/core/env_registry.h, docs/CLI_AND_ENV.md, and zero-env NVLink2 dispatch).
inline bool parse_tp_ll16_env(const char* v) noexcept {
  return (v != nullptr && *v != '\0') ? (std::atoi(v) != 0) : true;
}

// Canonical VX_TP_LL16_F16 parser (default is 1 when unset or empty; only active when
// LL16 is enabled and mode is Default/Lossless non-verify non-invariant).
inline bool parse_tp_ll16_f16_env(const char* v) noexcept {
  return (v != nullptr && *v != '\0') ? (std::atoi(v) != 0) : true;
}

// Canonical VX_TP_DIRECT_PUSH parser (default 0 on Volta sm_70: live 4x V100 profiling proved
// EpDirectPushLL16 regresses R=1 decode latency vs standard LL16).
inline bool parse_tp_direct_push_env(const char* v) noexcept {
  return (v != nullptr && *v != '\0') ? (std::atoi(v) != 0) : false;
}

// Canonical VX_TP_W2_ACCUM parser (default auto: 0 at R == 1 to avoid -48.5 us single-row
// atomicAdd overhead, 1 at R >= 2 where live 4x V100 profiling proved +12 tok/s on KO Prose
// [300.54 vs 288.47] and +1.9 tok/s on EN Prose).
inline bool parse_tp_w2_accum_env(const char* v, int R) noexcept {
  if (v != nullptr && *v != '\0') {
    if ((v[0] == 'a' || v[0] == 'A') && (v[1] == 'u' || v[1] == 'U') &&
        (v[2] == 't' || v[2] == 'T') && (v[3] == 'o' || v[3] == 'O') && v[4] == '\0') {
      return R >= 2;
    }
    return std::atoi(v) != 0;
  }
  return R >= 2;
}

// Decide whether bit-symmetric LL16-F16/BF16 (f32(f16_sat(local)) + sum(f32(f16(peer)))) is permitted.
// Enabled in Default and Lossless presets when VX_TP_LL16_F16 != 0; strictly disabled (exact FP32)
// under --mode exact, --mode reproducible, require_batch_invariance, or --verify.
inline bool allow_symmetric_ll16_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_ll16_f16_on) noexcept {
  return env_ll16_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

// Compute topology-adaptive CTA ceiling for LL16 collective launches across variable SM counts and links.
inline int ll16_cta_cap_for_topology(const ExecTopologyDesc& topo, int total_blks, int max_nvlink_ctas = 480) noexcept {
  if (topo.world < 2 || total_blks <= 0) return 0;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    const int cap = std::max(1, topo.recommended_p2p_cta_cap());  // <= 8 on PCIe P2P
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    const int sms = (topo.sm_count > 0) ? topo.sm_count : 80;
    const int sm_scaled = std::max(sms, std::min(max_nvlink_ctas, sms * 6));
    return std::min(total_blks, sm_scaled);
  }
  return 0;
}

// Unified Wave 1B collective & fusion planner across all fleet topologies.
inline CollectivePlan plan_tpep_collective(const ExecTopologyDesc& topo,
                                           int R,
                                           int H,
                                           int HC,
                                           bool is_moe,
                                           int n_used,
                                           bool default_mode,
                                           bool lossless_preset,
                                           bool require_batch_invariance,
                                           bool verify,
                                           bool env_ll16_on = true,
                                           bool env_ll16_f16_on = true,
                                           bool env_3peer_on = true,
                                           bool env_rsag_on = true,
                                           bool env_direct_push_on = true,
                                           bool env_w2_accum_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  const bool default_or_lossless = default_mode || lossless_preset;
  const bool strict_det = require_batch_invariance || verify || !default_or_lossless;
  const bool fp16_wire_ok = allow_symmetric_ll16_f16(default_or_lossless, require_batch_invariance, verify, env_ll16_f16_on);
  const bool h_ss4_ok = (H == 2048 || H == 2560) && HC == 4;
  const int c_blks = (H > 0) ? std::max(1, H / 256) : 1;
  const int total_blks = std::max(1, R) * c_blks;

  // MoE W2 direct-accumulate uses FP32 atomicAdd into [R,H] ybuf -> Default non-invariant non-verify only (R <= 16).
  plan.use_w2_direct_accum = is_moe && env_w2_accum_on && default_mode && !lossless_preset &&
                             !require_batch_invariance && !verify && R >= 1 && R <= 16 && (H > 0 && (H % 8) == 0);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu) {
    plan.path = CollectivePath::BypassLocal;
    plan.use_hc_1hop = h_ss4_ok && !strict_det;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    plan.use_hc_1hop = h_ss4_ok && !strict_det;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::HostMailbox || !env_ll16_on || topo.world > 4 || (H & 1) != 0 || H < 6) {
    plan.path = CollectivePath::HostMailbox;
    plan.use_hc_1hop = h_ss4_ok && !strict_det;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    plan.path = CollectivePath::PcieP2pLl16;
    plan.use_ll16_f16 = fp16_wire_ok;
    plan.cta_cap = ll16_cta_cap_for_topology(topo, total_blks, 8);
    plan.use_hc_1hop = h_ss4_ok;
    plan.use_direct_push = !is_moe && env_direct_push_on && fp16_wire_ok && default_mode &&
                           !require_batch_invariance && !verify && R >= 1 && R <= 16 && h_ss4_ok;
    return plan;
  }

  // CommLinkKind::NvLinkMesh (2x, 3x odd, 4x full mesh, or N+K hybrid NVLink clique)
  const bool moe_n_ok = !is_moe || (n_used == 8 || n_used == 10);
  if (topo.world == 4 && h_ss4_ok && moe_n_ok && env_3peer_on) {
    if (H == 2048 && R >= 64 && default_mode && !require_batch_invariance && !verify && env_rsag_on) {
      plan.path = CollectivePath::NvLinkLl16Rsag;
      plan.use_ll16_f16 = true;
      plan.cta_cap = std::min(R, 128);
      plan.use_hc_1hop = true;
      return plan;
    }
    const int exact_max_r = 480 / c_blks;  // 60 for H=2048, 48 for H=2560
    if (R <= exact_max_r || fp16_wire_ok) {
      plan.path = CollectivePath::NvLinkLl16ThreePeer;
      // R <= exact_max_r: symmetric LL16-F16 in Default/Lossless (exact FP32 under Exact/Reproducible/Verify/env=0).
      // R > exact_max_r : 2-loop symmetric LL16-F16.
      plan.use_ll16_f16 = (R > exact_max_r) ? true : fp16_wire_ok;
      plan.cta_cap = ll16_cta_cap_for_topology(topo, total_blks, 480);
      plan.use_hc_1hop = true;
      plan.use_direct_push = !is_moe && env_direct_push_on && plan.use_ll16_f16 && default_mode &&
                             !require_batch_invariance && !verify && R >= 1 && R <= 16;
      return plan;
    }
  }

  // Parameterized 2x, 3x (odd), or fallback 4x NVLink LL16
  plan.path = CollectivePath::NvLinkLl16Generic;
  plan.use_ll16_f16 = fp16_wire_ok;
  plan.cta_cap = ll16_cta_cap_for_topology(topo, total_blks, 640);
  plan.use_hc_1hop = h_ss4_ok;
  plan.use_direct_push = !is_moe && env_direct_push_on && fp16_wire_ok && default_mode &&
                         !require_batch_invariance && !verify && R >= 1 && R <= 16 && h_ss4_ok;
  return plan;
}

}  // namespace vx::multi
