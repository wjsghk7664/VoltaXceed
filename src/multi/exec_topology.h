#pragma once
// Topology-adaptive runtime dispatch foundation shared across Waves 1-3 and sibling repos.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under -DVX_CUDA=OFF).
//
// Probed once at startup from hardware topology (probe::PairTopologyInfo, CardIn / GpuInfo,
// SM count, compute capability, NUMA locality, and expert VRAM residency) to drive uniform
// collective, offloading, Split-K, DCP, and speculative draft-length dispatch across:
//   - 1x PCIe (12-32 GB All-VRAM or S3/3-tier offload)
//   - 2x PCIe (P2P and non-P2P / IOMMU host-mailbox)
//   - 2x NVLink
//   - 3x odd / mixed asymmetric (PP-3 / EP-3)
//   - 4x NVLink full mesh
//   - 4x Cross-NUMA PCIe
//   - N+K Asymmetric Hybrid (e.g. 4+1, 4+2 NVLink clique + PCIe aux drafter/MoE)
//   - 6x-9x+ multi-GPU / offload rigs
//   - Variable SM counts (Volta 80, Ampere 68-108, Ada/Hopper, Blackwell 128+)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "multi/multi_engine.h"
#include "probe/probe.h"

namespace vx::multi {

// Physical/logical collective transport class for a rank within its active execution group.
enum class CommLinkKind : uint8_t {
  SingleGpu = 0,
  NvLinkMesh,
  PcieP2P,
  HostMailbox,
  PipelineHop
};

// High-level hardware topology regime used for adaptive dispatch and diagnostics.
enum class TopologyClass : uint8_t {
  SingleGpuPcie = 0,
  DualNvLink,
  DualPcieP2P,
  DualHostMailbox,
  OddMixedMultiGpu,
  QuadNvLinkMesh,
  QuadCrossNumaPcie,
  HybridClique,
  LargeMultiGpuOffload,
  GenericMultiGpu
};

inline constexpr double kNvLinkFastP2pThresholdGbs = 50.0;

inline const char* comm_link_kind_name(CommLinkKind k) noexcept {
  switch (k) {
    case CommLinkKind::SingleGpu: return "single_gpu";
    case CommLinkKind::NvLinkMesh: return "nvlink_mesh";
    case CommLinkKind::PcieP2P: return "pcie_p2p";
    case CommLinkKind::HostMailbox: return "host_mailbox";
    case CommLinkKind::PipelineHop: return "pipeline_hop";
  }
  return "unknown";
}

inline const char* topology_class_name(TopologyClass c) noexcept {
  switch (c) {
    case TopologyClass::SingleGpuPcie: return "1x_pcie";
    case TopologyClass::DualNvLink: return "2x_nvlink";
    case TopologyClass::DualPcieP2P: return "2x_pcie_p2p";
    case TopologyClass::DualHostMailbox: return "2x_host_mailbox";
    case TopologyClass::OddMixedMultiGpu: return "odd_mixed_multi_gpu";
    case TopologyClass::QuadNvLinkMesh: return "4x_nvlink_mesh";
    case TopologyClass::QuadCrossNumaPcie: return "4x_cross_numa_pcie";
    case TopologyClass::HybridClique: return "hybrid_clique";
    case TopologyClass::LargeMultiGpuOffload: return "large_multi_gpu_offload";
    case TopologyClass::GenericMultiGpu: return "generic_multi_gpu";
  }
  return "unknown";
}

// Per-rank runtime execution topology descriptor probed once at engine initialization.
struct ExecTopologyDesc {
  int rank = 0;
  int world = 1;
  int sm_count = 0;
  int arch_cc = 70;                 // compute capability major*10 + minor (e.g. 70, 80, 86, 90, 100, 120)
  int numa_node = -1;
  CommLinkKind link_kind = CommLinkKind::SingleGpu;
  bool is_hybrid_clique = false;    // N+K (e.g. 4+1, 4+2 NVLink clique + PCIe aux drafter/MoE)
  double min_p2p_gbs = 0.0;         // minimum pairwise bidirectional P2P bandwidth across group (GB/s)
  double h2d_gbs = 0.0;             // measured solo host -> device bandwidth (GB/s)
  double expert_vram_residency = 1.0;  // 1.0 = All-VRAM, < 1.0 = S3 / 3-tier offload

  bool is_offload() const noexcept {
    return std::isfinite(expert_vram_residency) && expert_vram_residency < 0.99;
  }

  bool is_fast_p2p() const noexcept {
    if (world < 2) return false;
    if (link_kind == CommLinkKind::NvLinkMesh) return true;
    return link_kind == CommLinkKind::PcieP2P && min_p2p_gbs >= kNvLinkFastP2pThresholdGbs;
  }

  bool supports_direct_push_ll16() const noexcept {
    return world >= 2 &&
           (link_kind == CommLinkKind::NvLinkMesh || link_kind == CommLinkKind::PcieP2P);
  }

  // Decode Context Parallelism (DCP) eligibility: fast P2P/NVLink with >=2 ranks at long context
  // or when kv_heads is not evenly divisible by world (e.g. odd 3x EP-3/TP-3).
  bool supports_dcp(int ctx_len, int kv_heads) const noexcept {
    if (world < 2 || !is_fast_p2p()) return false;
    if (ctx_len >= 8192) return true;
    return kv_heads > 0 && (kv_heads % world) != 0;
  }

  // PCIe P2P caps active collective CTAs to avoid root-port write-combining contention;
  // NVLink scales across all SMs; SingleGpu/HostMailbox bypass P2P CTAs.
  int recommended_p2p_cta_cap() const noexcept {
    if (world < 2) return 0;
    if (link_kind == CommLinkKind::PcieP2P) return 8;
    if (link_kind == CommLinkKind::NvLinkMesh) return (sm_count > 0) ? sm_count : 80;
    return 0;
  }

  // SM-adaptive Split-K partition count for long-context paged attention (Wave 2 contract).
  int recommended_splitk_partitions(int rows, int kv_heads, int n_tok) const noexcept {
    if (n_tok < 128) return 1;
    const int sms = (sm_count > 0) ? sm_count : 80;
    const int denom = std::max(1, std::max(1, rows) * std::max(1, kv_heads));
    const int max_by_tok = std::max(2, std::min(64, (n_tok + 63) / 64));
    const int target = (sms * 2) / denom;
    return std::clamp(target, 2, max_by_tok);
  }

  // Offload/PCIe rejected-token penalty multiplier for AdaptiveDraftKController:
  //   (1.0 - expert_vram_residency) * miss_cost_ms / max(h2d_gbs, 1.0)
  // Returns 0.0 on All-VRAM topologies (residency >= 0.99).
  double offload_reject_penalty(double miss_cost_ms = 8.0) const noexcept {
    const double res = std::isfinite(expert_vram_residency) ? std::clamp(expert_vram_residency, 0.0, 1.0) : 1.0;
    if (res >= 0.99) return 0.0;
    const double bw = (std::isfinite(h2d_gbs) && h2d_gbs > 1.0) ? h2d_gbs : 1.0;
    const double cost = (std::isfinite(miss_cost_ms) && miss_cost_ms > 0.0) ? miss_cost_ms : 8.0;
    return (1.0 - res) * cost / bw;
  }
};

// Lightweight, CUDA-free per-card input for ExecTopologyDesc construction (portable across all repos).
struct TopologyCardSpec {
  int device = 0;
  int sm_count = 0;
  int arch_cc = 70;
  int numa_node = -1;
  bool nvlink = false;
  double p2p_bw_gbs = 0.0;
  double h2d_gbs = 12.0;
  double expert_vram_residency = 1.0;
};

// Classify collective link transport from probed pair metadata and parallel execution mode.
inline CommLinkKind classify_comm_link(int world,
                                       ParallelMode mode,
                                       double min_p2p_gbs,
                                       bool all_nvlink,
                                       bool p2p_supported,
                                       bool cross_numa = false,
                                       bool acs_or_iommu_blocked = false) noexcept {
  if (world <= 1) return CommLinkKind::SingleGpu;
  if (mode == ParallelMode::Pipeline) return CommLinkKind::PipelineHop;
  if (!p2p_supported || acs_or_iommu_blocked) return CommLinkKind::HostMailbox;
  const bool fast_nvlink = (all_nvlink && (min_p2p_gbs <= 0.0 || min_p2p_gbs >= kNvLinkFastP2pThresholdGbs)) ||
                           (min_p2p_gbs >= kNvLinkFastP2pThresholdGbs);
  if (fast_nvlink) return CommLinkKind::NvLinkMesh;
  // Cross-NUMA PCIe without fast direct P2P uses hierarchical / host-mailbox wire rather than volatile cross-UPI spin.
  if (cross_numa && world >= 4 && min_p2p_gbs < 10.0) return CommLinkKind::HostMailbox;
  return CommLinkKind::PcieP2P;
}

// Classify a probed ExecTopologyDesc into one of the canonical fleet topology regimes.
inline TopologyClass classify_topology(const ExecTopologyDesc& d, bool cross_numa = false) noexcept {
  if (d.world <= 1 && !d.is_hybrid_clique) return TopologyClass::SingleGpuPcie;
  if (d.is_hybrid_clique) return TopologyClass::HybridClique;
  if (d.world >= 6) {
    return (d.is_offload() || d.link_kind == CommLinkKind::PipelineHop || d.link_kind == CommLinkKind::HostMailbox)
               ? TopologyClass::LargeMultiGpuOffload
               : TopologyClass::GenericMultiGpu;
  }
  if (d.world == 2) {
    if (d.link_kind == CommLinkKind::NvLinkMesh) return TopologyClass::DualNvLink;
    if (d.link_kind == CommLinkKind::PcieP2P) return TopologyClass::DualPcieP2P;
    if (d.link_kind == CommLinkKind::HostMailbox) return TopologyClass::DualHostMailbox;
    return TopologyClass::GenericMultiGpu;
  }
  if (d.world == 3 || (d.world > 2 && (d.world % 2) == 1)) {
    return TopologyClass::OddMixedMultiGpu;
  }
  if (d.world == 4) {
    if (d.link_kind == CommLinkKind::NvLinkMesh) return TopologyClass::QuadNvLinkMesh;
    if (cross_numa && (d.link_kind == CommLinkKind::PcieP2P || d.link_kind == CommLinkKind::HostMailbox)) {
      return TopologyClass::QuadCrossNumaPcie;
    }
    return TopologyClass::GenericMultiGpu;
  }
  return TopologyClass::GenericMultiGpu;
}

namespace detail {
inline const probe::PairTopologyInfo* find_pair_info(const std::vector<probe::PairTopologyInfo>& pairs,
                                                     int dev_a,
                                                     int dev_b) noexcept {
  for (const auto& p : pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return &p;
    }
  }
  return nullptr;
}
}  // namespace detail

// Build a runtime ExecTopologyDesc for `rank` within `group_cards`, incorporating optional
// pairwise probe data (`pairs`), auxiliary PCIe cards (`aux_cards`), and expert VRAM residency.
inline ExecTopologyDesc build_exec_topology_desc(const std::vector<TopologyCardSpec>& group_cards,
                                                 const std::vector<probe::PairTopologyInfo>& pairs,
                                                 int rank,
                                                 ParallelMode mode,
                                                 double group_expert_residency = -1.0,
                                                 int aux_pcie_cards = 0,
                                                 bool* out_cross_numa = nullptr) {
  ExecTopologyDesc out{};
  const int world = static_cast<int>(group_cards.size());
  out.world = std::max(1, world);
  out.rank = (world > 0) ? std::clamp(rank, 0, world - 1) : 0;
  if (world <= 0) {
    if (out_cross_numa) *out_cross_numa = false;
    return out;
  }

  const auto& me = group_cards[static_cast<size_t>(out.rank)];
  out.sm_count = me.sm_count;
  out.arch_cc = me.arch_cc > 0 ? me.arch_cc : 70;
  out.numa_node = me.numa_node;
  out.h2d_gbs = std::max(0.0, me.h2d_gbs);
  out.expert_vram_residency = (group_expert_residency >= 0.0 && std::isfinite(group_expert_residency))
                                  ? std::clamp(group_expert_residency, 0.0, 1.0)
                                  : std::clamp(me.expert_vram_residency, 0.0, 1.0);

  std::set<int> numa_nodes;
  for (const auto& c : group_cards) {
    if (c.numa_node >= 0) numa_nodes.insert(c.numa_node);
  }
  bool cross_numa = (numa_nodes.size() >= 2);

  if (world == 1) {
    out.link_kind = CommLinkKind::SingleGpu;
    out.is_hybrid_clique = (aux_pcie_cards > 0 && me.nvlink);
    out.min_p2p_gbs = 0.0;
    if (out_cross_numa) *out_cross_numa = false;
    return out;
  }

  bool all_nvlink = true;
  bool any_nvlink = false;
  bool all_p2p_ok = true;
  bool any_acs_blocked = false;
  bool saw_bw = false;
  double min_p2p = 0.0;

  for (int i = 0; i < world; ++i) {
    for (int j = i + 1; j < world; ++j) {
      const auto& ca = group_cards[static_cast<size_t>(i)];
      const auto& cb = group_cards[static_cast<size_t>(j)];
      if (ca.numa_node >= 0 && cb.numa_node >= 0 && ca.numa_node != cb.numa_node) {
        cross_numa = true;
      }
      const auto* pi = detail::find_pair_info(pairs, ca.device, cb.device);
      if (pi) {
        if (pi->topo == probe::PairTopo::Sys) cross_numa = true;
        const bool pair_nv = pi->nvlink_active || (pi->topo == probe::PairTopo::NvLink) ||
                             (pi->p2p_bi_gbs >= kNvLinkFastP2pThresholdGbs);
        if (pair_nv) any_nvlink = true;
        else all_nvlink = false;
        if (!pi->p2p_supported) all_p2p_ok = false;
        if (pi->acs_warning && !pi->p2p_supported) any_acs_blocked = true;
        const double bw = (pi->p2p_bi_gbs > 0.0) ? pi->p2p_bi_gbs : pi->p2p_uni_gbs;
        if (bw > 0.0) {
          min_p2p = saw_bw ? std::min(min_p2p, bw) : bw;
          saw_bw = true;
        }
      } else {
        const bool pair_nv = ca.nvlink && cb.nvlink;
        if (pair_nv) any_nvlink = true;
        else all_nvlink = false;
        const double bw = std::min(ca.p2p_bw_gbs, cb.p2p_bw_gbs);
        if (bw > 0.0) {
          min_p2p = saw_bw ? std::min(min_p2p, bw) : bw;
          saw_bw = true;
        } else if (!pair_nv) {
          // Unknown pairwise probe with zero measured P2P bandwidth on non-NVLink cards -> conservative HostMailbox.
          all_p2p_ok = false;
        }
      }
    }
  }

  out.min_p2p_gbs = saw_bw ? min_p2p : 0.0;
  out.link_kind = classify_comm_link(world, mode, out.min_p2p_gbs, all_nvlink, all_p2p_ok,
                                     cross_numa, any_acs_blocked);
  // Hybrid N+K clique: either explicit PCIe aux card(s) attached to an NVLink clique,
  // or mixed NVLink + PCIe-only ranks within the active group (e.g. 4+1, 4+2).
  out.is_hybrid_clique = (aux_pcie_cards > 0 && (all_nvlink || any_nvlink)) ||
                         (any_nvlink && !all_nvlink) ||
                         (mode == ParallelMode::Hybrid && any_nvlink);
  if (out_cross_numa) *out_cross_numa = cross_numa;
  return out;
}

// Adapter for CardIn-like structs (duck-typed so exec_topology.h stays decoupled from split_plan.h).
template <class CardLike>
inline TopologyCardSpec make_topology_card_spec(const CardLike& c,
                                                int sm_count = 0,
                                                double expert_residency = 1.0) noexcept {
  TopologyCardSpec s{};
  s.device = c.device;
  s.sm_count = sm_count;
  s.arch_cc = c.arch_cc;
  s.numa_node = c.numa_node;
  s.nvlink = c.nvlink;
  s.p2p_bw_gbs = c.p2p_bw_gbs;
  s.h2d_gbs = c.link_gbs;
  s.expert_vram_residency = expert_residency;
  return s;
}

}  // namespace vx::multi
