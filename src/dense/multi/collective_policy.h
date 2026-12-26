#pragma once
// Wave 3B (Pillar 2) — Clean-Room Variable-Topology Collective Dispatch Policy for Dense Fleet.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
//
// Dispatches multi-GPU decode/verify collective & fusion paths across world in {1, 2, 3, 4}
// strictly via ExecTopologyDesc / CommLinkKind:
//   - SingleGpu / UnifiedMemory : local bypass (0 P2P alloc, 0 sync)
//   - PipelineHop               : PP stage handoff
//   - HostMailbox               : mapped-host tear-free 8B uint2 LL8 ring (__nanosleep(32))
//   - PcieP2P                   : tear-free 8B uint2 LL8 P2P with CTA cap <= 8 (avoids root-port WC contention)
//   - NvLinkMesh                : 16B uint4 LL16-F16/BF16 multi-CTA fused norm+rot128 + DirectPush epilogue

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#if defined(__CUDACC__) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#include "multi/exec_topology.h"

namespace axd::multi {

enum class CollectivePath : uint8_t {
  BypassLocal = 0,
  PipelineLink,
  HostMailboxLl8,
  PcieP2pLl8,
  NvLinkLl16MultiCta,
  NvLinkLl16DirectPush,
  HostRingLl128,
  PcieP2pLl128,
  NvLinkLl128Push,
  BulkRowScaledF16
};

struct CollectivePlan {
  CollectivePath path = CollectivePath::BypassLocal;
  bool use_low_precision_wire = false;  // symmetric F16/BF16 wire (2x less bandwidth) vs exact FP32
  bool use_direct_push = false;         // GEMV/proj DirectPush LL16 epilogue + poll-only fused consumer
  bool use_fused_norm_rot = false;      // fuse AR + PostNorm + Residual + Tap + NextRMSNorm + FWHT
  int cta_cap = 0;                      // <= 8 on PCIe P2P, SM-scaled on NVLink
  int row_ctas = 1;                     // CTAs per row C for multi-CTA fused norm+rot128 (M * C <= sm_count)
  int peer_count = 0;                   // world - 1 in {0, 1, 2, 3}
};

// Decide whether bit-symmetric F16/BF16 wire is permitted (disabled under exact/reproducible/verify).
inline bool allow_symmetric_ll16_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_ll16_f16_on = true) noexcept {
  return env_ll16_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

// Compute topology-adaptive CTA ceiling across variable SM counts (48 / 68 / 80 / 108 / 128+) and links.
inline int collective_cta_cap_for_topology(const ExecTopologyDesc& topo,
                                           int total_blks,
                                           int max_nvlink_ctas = 480) noexcept {
  if (topo.world < 2 || total_blks <= 0) return 0;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    const int cap = std::max(1, std::min(8, topo.recommended_p2p_cta_cap()));
    return std::min(total_blks, cap);
  }
  if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    const int sms = topo.effective_collective_sm_count();
    const int sm_scaled = std::max(sms, std::min(max_nvlink_ctas, sms * 6));
    return std::min(total_blks, sm_scaled);
  }
  if (topo.link_kind == CommLinkKind::HostMailbox) {
    const int sms = topo.effective_collective_sm_count();
    return std::min(total_blks, std::min(sms, 32));
  }
  return 0;
}

// Compute wave-deadlock-free consensus multi-CTA count C per row (`M * C <= min_clique_sm_count`, capped <= 16).
inline int compute_multi_cta_per_row(const ExecTopologyDesc& topo, int M, int D) noexcept {
  if (M <= 0 || D <= 0) return 1;
  const int nb = std::max(1, D >> 7);
  const int sms = topo.effective_collective_sm_count();
  int max_c_hw = std::max(1, std::min({16, nb, std::max(1, sms / std::max(1, M))}));
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    max_c_hw = std::min(max_c_hw, std::max(1, 8 / std::max(1, M)));
  }
  int C = max_c_hw;
  if (M <= 4) C = std::min(max_c_hw, 13);
  else if (M <= 16) C = std::min(max_c_hw, 4);
  else C = std::min(max_c_hw, 2);
  return std::max(1, C);
}

// Unified Wave 3B collective & DirectPush planner across all dense fleet topologies (world in {1,2,3,4}).
inline CollectivePlan plan_dense_collective(const ExecTopologyDesc& topo,
                                            int M,
                                            int D,
                                            bool exact_fp32,
                                            bool require_batch_invariance,
                                            bool verify,
                                            bool env_ll16_on = true,
                                            bool env_ll16_f16_on = true,
                                            bool env_direct_push_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu ||
      topo.link_kind == CommLinkKind::UnifiedMemory) {
    plan.path = CollectivePath::BypassLocal;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    return plan;
  }

  const bool default_or_lossless = !exact_fp32;
  const bool low_prec_ok = allow_symmetric_ll16_f16(default_or_lossless, require_batch_invariance, verify, env_ll16_f16_on);
  const bool d_aligned_128 = (D > 0 && (D % 128) == 0 && D <= 16384);
  const int total_blks = std::max(1, M) * std::max(1, D >> 7);

  if (topo.link_kind == CommLinkKind::HostMailbox || !env_ll16_on || topo.world > 4 || M <= 0 || M > 32) {
    plan.path = CollectivePath::HostMailboxLl8;
    plan.use_low_precision_wire = false;  // HostMailbox LL8 sends exact FP32 + seq per 8B uint2
    plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 32);
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    // Tear-free 8B uint2 LL8 over PCIe P2P with strict CTA cap <= 8 to avoid root-port WC contention.
    // PostNorm/Residual/Tap/NextNorm+FWHT run via the dedicated post-op kernel immediately after LL8 reduce.
    plan.path = CollectivePath::PcieP2pLl8;
    plan.use_low_precision_wire = low_prec_ok;
    plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 8);
    plan.row_ctas = compute_multi_cta_per_row(topo, M, D);
    plan.use_fused_norm_rot = false;
    return plan;
  }

  // CommLinkKind::NvLinkMesh across world in {2, 3 (odd TP-3), 4}
  plan.use_low_precision_wire = low_prec_ok;
  plan.cta_cap = collective_cta_cap_for_topology(topo, total_blks, 480);
  plan.row_ctas = compute_multi_cta_per_row(topo, M, D);
  plan.use_fused_norm_rot = d_aligned_128 && (M <= std::max(1, topo.effective_collective_sm_count()));
  const bool can_direct_push = env_direct_push_on && low_prec_ok && !exact_fp32 &&
                               !require_batch_invariance && !verify &&
                               d_aligned_128 && M >= 1 && M <= 16;
  if (can_direct_push) {
    plan.path = CollectivePath::NvLinkLl16DirectPush;
    plan.use_direct_push = true;
  } else {
    plan.path = CollectivePath::NvLinkLl16MultiCta;
    plan.use_direct_push = false;
  }
  return plan;
}


// ---- Ampere TP=2 LL128 / BulkRowScaledF16 constants & planner ----
inline bool allow_symmetric_wire_f16(bool default_or_lossless,
                                     bool require_batch_invariance,
                                     bool verify,
                                     bool env_f16_on = true) noexcept {
  return env_f16_on && default_or_lossless && !require_batch_invariance && !verify;
}

inline constexpr int64_t kHostMailboxLl128MaxElems = 28672;  // Tier-1 1-CTA LL128 crossover (M=1..4 @ D=6656); above uses Host-DMA
inline constexpr int64_t kP2p1CtaMaxElems = 16384;           // Tier-1 1-CTA single-flag Direct-Push P2P (M=1..2 @ D=6656, M=1..8 @ D=2048)
inline constexpr int64_t kPcieP2pBoundedMaxElems = 131072;   // Tier-2 <=16-CTA Direct-Push PCIe P2P; above uses Tier-3 P2P Hardware DMA
inline constexpr int64_t kNvLinkP2pBoundedMaxElems = 524288; // Tier-2 <=32-CTA Direct-Push NVLink P2P; above uses Tier-3 P2P Hardware DMA
inline constexpr int64_t kPcieP2pBoundedF32MaxElems = 65536;
inline constexpr int64_t kNvLinkP2pBoundedF32MaxElems = 262144;
inline constexpr int kPcieP2pCtaCap = 16;
inline constexpr int kNvLinkP2pCtaCap = 32;
inline constexpr int64_t kP2pLl128F16MaxElems = kNvLinkP2pBoundedMaxElems;
inline constexpr int64_t kP2pLl128F32MaxElems = kNvLinkP2pBoundedF32MaxElems;

inline CollectivePlan plan_ampere_collective(const ExecTopologyDesc& topo,
                                            int M,
                                            int D,
                                            bool exact_fp32,
                                            bool require_batch_invariance,
                                            bool verify,
                                            bool env_f16_on = true) noexcept {
  CollectivePlan plan{};
  plan.peer_count = std::max(0, topo.world - 1);

  if (topo.world <= 1 || topo.link_kind == CommLinkKind::SingleGpu ||
      topo.link_kind == CommLinkKind::UnifiedMemory) {
    plan.path = CollectivePath::BypassLocal;
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PipelineHop) {
    plan.path = CollectivePath::PipelineLink;
    return plan;
  }

  const bool low_prec_ok = allow_symmetric_wire_f16(!exact_fp32, require_batch_invariance, verify, env_f16_on);
  const int64_t total_elems = static_cast<int64_t>(std::max(0, M)) * static_cast<int64_t>(std::max(0, D));
  const int total_blks = static_cast<int>((total_elems + 8191) / 8192);
  int64_t ll128_cap = kHostMailboxLl128MaxElems;
  if (topo.link_kind == CommLinkKind::PcieP2P) {
    ll128_cap = low_prec_ok ? kPcieP2pBoundedMaxElems : kPcieP2pBoundedF32MaxElems;
  } else if (topo.link_kind == CommLinkKind::NvLinkMesh) {
    ll128_cap = low_prec_ok ? kNvLinkP2pBoundedMaxElems : kNvLinkP2pBoundedF32MaxElems;
  }

  plan.use_low_precision_wire = low_prec_ok;
  if (total_elems <= 0 || total_elems > ll128_cap) {
    plan.path = CollectivePath::BulkRowScaledF16;
    plan.use_direct_push = (topo.link_kind == CommLinkKind::PcieP2P || topo.link_kind == CommLinkKind::NvLinkMesh);
    plan.cta_cap = std::max(1, M);
    return plan;
  }

  if (topo.link_kind == CommLinkKind::HostMailbox) {
    plan.path = CollectivePath::HostRingLl128;
    plan.use_direct_push = false;
    plan.cta_cap = 1;  // Tier-1 single-CTA single-flag LL128 matching Fitq1Tp2Backend
    return plan;
  }

  if (topo.link_kind == CommLinkKind::PcieP2P) {
    plan.path = CollectivePath::PcieP2pLl128;
    plan.use_direct_push = true;
    plan.cta_cap = (total_elems <= kP2p1CtaMaxElems)
                       ? 1
                       : collective_cta_cap_for_topology(topo, std::max(2, total_blks), kPcieP2pCtaCap);
    return plan;
  }

  plan.path = CollectivePath::NvLinkLl128Push;
  plan.use_direct_push = true;
  plan.cta_cap = (total_elems <= kP2p1CtaMaxElems)
                     ? 1
                     : collective_cta_cap_for_topology(topo, std::max(2, total_blks), kNvLinkP2pCtaCap);
  return plan;
}

// Process-wide directed-pair `(src_dev, peer_dev)` CUDA Peer Access reference counter.
// Prevents Engine A teardown or topology probes from disabling Peer Access still held by Engine B,
// and never disables Peer Access that was already enabled externally before `ref_count` went `0 -> 1`.
enum class PeerEnableOutcome : uint8_t {
  EnabledNow = 0,
  AlreadyEnabled = 1,
  Failed = 2
};

class PeerAccessLedger {
 public:
  template <class EnableFn>
  bool acquire(int src_dev, int peer_dev, EnableFn&& enable_fn) {
    if (src_dev == peer_dev) return false;
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second.ref_count > 0) {
      ++it->second.ref_count;
      return true;
    }
    const PeerEnableOutcome rc = enable_fn(src_dev, peer_dev);
    if (rc == PeerEnableOutcome::Failed) return false;
    entries_[key] = Entry{1, rc == PeerEnableOutcome::EnabledNow};
    return true;
  }

  template <class DisableFn>
  void release(int src_dev, int peer_dev, DisableFn&& disable_fn) noexcept {
    if (src_dev == peer_dev) return;
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end() || it->second.ref_count <= 0) return;
    --it->second.ref_count;
    if (it->second.ref_count == 0) {
      const bool should_disable = it->second.owned_by_pool;
      entries_.erase(it);
      if (should_disable) {
        try {
          disable_fn(src_dev, peer_dev);
        } catch (...) {
        }
      }
    }
  }

  int ref_count(int src_dev, int peer_dev) const {
    const uint64_t key = pair_key(src_dev, peer_dev);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    return (it == entries_.end()) ? 0 : it->second.ref_count;
  }

 private:
  struct Entry {
    int ref_count = 0;
    bool owned_by_pool = false;
  };
  static constexpr uint64_t pair_key(int a, int b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
  }
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Entry> entries_;
};

#if defined(__CUDACC__) || defined(AXD_HAVE_CUDA)
inline PeerAccessLedger& global_peer_access_ledger() {
  static PeerAccessLedger ledger;
  return ledger;
}

inline bool acquire_peer_access(int src_dev, int peer_dev) {
  return global_peer_access_ledger().acquire(src_dev, peer_dev, [](int s, int p) -> PeerEnableOutcome {
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, s, p) != cudaSuccess || !can) {
      (void)cudaGetLastError();
      return PeerEnableOutcome::Failed;
    }
    if (cudaSetDevice(s) != cudaSuccess) {
      (void)cudaGetLastError();
      return PeerEnableOutcome::Failed;
    }
    const cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
    if (e == cudaSuccess) return PeerEnableOutcome::EnabledNow;
    if (e == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
      return PeerEnableOutcome::AlreadyEnabled;
    }
    (void)cudaGetLastError();
    return PeerEnableOutcome::Failed;
  });
}

inline void release_peer_access(int src_dev, int peer_dev) noexcept {
  global_peer_access_ledger().release(src_dev, peer_dev, [](int s, int p) {
    if (cudaSetDevice(s) == cudaSuccess) {
      (void)cudaDeviceDisablePeerAccess(p);
      (void)cudaGetLastError();
    }
  });
}
#endif

}  // namespace axd::multi
