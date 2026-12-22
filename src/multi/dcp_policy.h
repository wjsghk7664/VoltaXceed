#pragma once
// Wave 2 (Pillar 5B) — Topology-adaptive Decode Context Parallelism (DCP) policy & LSE shard merge.
// Pure C++20 header with zero CUDA runtime dependency (compiles cleanly under -DVX_CUDA=OFF).
//
// Auto-enables ONLY when ExecTopologyDesc satisfies:
//   - world in {2, 3, 4} (explicitly supporting odd 3x TP-3/EP-3!)
//   - fast direct P2P: CommLinkKind::NvLinkMesh or (PcieP2P && min_p2p_gbs >= 50.0)
//   - NOT PipelineHop / HostMailbox / SingleGpu
//   - NOT exact / reproducible / batch-invariant / verify
//   - (ctx_len >= 8192 || (kv_heads > 0 && kv_heads % world != 0))
//
// Logical KV pages are sharded cleanly as `logical_page % world == rank`, each rank computes exact
// local (O_local, m_local, l_local), and the tiny per-head (O, m, l) payload is exchanged across
// (world - 1) peers via 1-hop LL16 for exact online log-sum-exp reduction.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "multi/exec_topology.h"

namespace vx::multi {

inline constexpr int kDcpMinCtxLen = 8192;
inline constexpr int kDcpMaxWorld = 4;

enum class DcpReason : uint8_t {
  EnabledLongCtx = 0,
  EnabledUnevenKvHeads,
  EnabledForced,
  DisabledEnvOff,
  DisabledStrictMode,
  DisabledSingleGpu,
  DisabledUnsupportedWorld,
  DisabledSlowOrIndirectLink,
  DisabledShortCtxEvenHeads
};

struct DecodeDcpPlan {
  bool enable = false;
  int world = 1;
  int rank = 0;
  int peer_count = 0;
  DcpReason reason = DcpReason::DisabledSingleGpu;
};

// env_dcp_mode: < 0 = auto, 0 = force off, > 0 = force on (still requires fast P2P & non-strict mode).
inline DecodeDcpPlan plan_decode_dcp(const ExecTopologyDesc& topo,
                                     int ctx_len,
                                     int kv_heads,
                                     bool default_mode,
                                     bool lossless_preset,
                                     bool require_batch_invariance,
                                     bool verify,
                                     int env_dcp_mode = -1) noexcept {
  DecodeDcpPlan out{};
  out.world = std::max(1, topo.world);
  out.rank = (out.world > 0) ? std::clamp(topo.rank, 0, out.world - 1) : 0;

  if (env_dcp_mode == 0) {
    out.reason = DcpReason::DisabledEnvOff;
    return out;
  }
  const bool mode_ok = (default_mode || lossless_preset) && !require_batch_invariance && !verify;
  if (!mode_ok) {
    out.reason = DcpReason::DisabledStrictMode;
    return out;
  }
  if (topo.world < 2 || topo.link_kind == CommLinkKind::SingleGpu) {
    out.reason = DcpReason::DisabledSingleGpu;
    return out;
  }
  if (topo.world > kDcpMaxWorld) {
    out.reason = DcpReason::DisabledUnsupportedWorld;
    return out;
  }
  if (topo.link_kind == CommLinkKind::PipelineHop || topo.link_kind == CommLinkKind::HostMailbox ||
      !topo.is_fast_p2p()) {
    out.reason = DcpReason::DisabledSlowOrIndirectLink;
    return out;
  }

  const bool long_ctx = ctx_len >= kDcpMinCtxLen;
  const bool uneven_kv = (kv_heads > 0) && ((kv_heads % topo.world) != 0);
  if (env_dcp_mode > 0) {
    out.enable = true;
    out.peer_count = topo.world - 1;
    out.reason = DcpReason::EnabledForced;
    return out;
  }
  if (!topo.supports_dcp(ctx_len, kv_heads)) {
    out.reason = DcpReason::DisabledShortCtxEvenHeads;
    return out;
  }
  out.enable = true;
  out.peer_count = topo.world - 1;
  out.reason = uneven_kv && !long_ctx ? DcpReason::EnabledUnevenKvHeads : DcpReason::EnabledLongCtx;
  return out;
}

// Logical page ownership predicate for modulo-sharded Decode Context Parallelism.
inline constexpr bool dcp_rank_owns_logical_page(int logical_page, int rank, int world) noexcept {
  return (world <= 1) ? true : ((logical_page % world) == rank);
}

// Exact per-head DCP shard summary for one rank: unnormalized weighted sum O_local = sum_j exp(s_j - m) * V_j,
// local max logit m_local, and local partition sum l_local = sum_j exp(s_j - m).
// Empty shards have l_local == 0.0f and m_local == -inf.
struct DcpShardHead {
  float m = -std::numeric_limits<float>::infinity();
  float l = 0.0f;
  std::vector<float> o;  // length hd (either unnormalized or normalized depending on helper)
};

// Pure host reference exact log-sum-exp merge across `world` DCP shards (supports both
// unnormalized O_r = sum exp(s - m_r) V and normalized O_r = (1/l_r) sum exp(s - m_r) V).
inline std::vector<float> dcp_merge_shards_ref(const std::vector<DcpShardHead>& shards,
                                               int hd,
                                               bool shards_are_normalized = false) {
  std::vector<float> out(static_cast<size_t>(std::max(0, hd)), 0.0f);
  if (hd <= 0 || shards.empty()) return out;

  float m_global = -std::numeric_limits<float>::infinity();
  for (const auto& sh : shards) {
    if (sh.l > 0.0f && std::isfinite(sh.m) && sh.m > m_global) {
      m_global = sh.m;
    }
  }
  if (!std::isfinite(m_global)) return out;

  double l_global = 0.0;
  std::vector<double> acc(static_cast<size_t>(hd), 0.0);
  for (const auto& sh : shards) {
    if (sh.l <= 0.0f || !std::isfinite(sh.m)) continue;
    const double scale = std::exp(static_cast<double>(sh.m) - static_cast<double>(m_global));
    const double w_o = shards_are_normalized ? (scale * static_cast<double>(sh.l)) : scale;
    l_global += scale * static_cast<double>(sh.l);
    const size_t n = std::min<size_t>(static_cast<size_t>(hd), sh.o.size());
    for (size_t d = 0; d < n; ++d) {
      acc[d] += w_o * static_cast<double>(sh.o[d]);
    }
  }
  const double inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;
  for (int d = 0; d < hd; ++d) {
    out[static_cast<size_t>(d)] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_l);
  }
  return out;
}

}  // namespace vx::multi
