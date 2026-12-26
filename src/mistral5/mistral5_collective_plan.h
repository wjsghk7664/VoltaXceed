#pragma once
// Clean-room topology-adaptive Mistral 5 fused LL16-BF16 collective planner (Pillar 2C).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under -DVX_CUDA=OFF).
//
// Plans fused AllReduce + WideResWrite + [Dual]ReadRMSNorm, MoE AR + routed_norm, and
// MTP AR + add2 + RMSNorm across:
//   - 1x single GPU (bypass AR)
//   - 2x Pure PCIe P2P (CTA cap <= 8 to avoid root-port WC contention)
//   - 2x / 3x / 4x NVLink (SM-scaled multi-CTA deterministic RowBar)
//   - 5x (4+1) and 6x (4+2) Asymmetric Hybrid (NVLink clique runs fused LL16-BF16)
//   - Non-P2P / IOMMU HostMailbox, --mode exact, --mode reproducible (safe unfused / FP32 fallback)

#include <algorithm>
#include <cstdint>

#include "multi/exec_topology.h"

namespace vx::mistral5 {

constexpr int kM5Ll16BlockElems = 192;  // exact divisor of D=3072 (16 blocks) and D_lat=768 (4 blocks), 32 uint4 pkts/blk
constexpr int kM5RowBarMaxCtas = 16;
constexpr int kM5MaxFusedSmemBytes = 46 * 1024;  // stay strictly under 48 KB static SMEM cap (leaves >= 2 KB headroom)
constexpr size_t kM5Ll8WrapBarBytes = 256ULL;  // 32x uint64_t trailing barrier block (arrive[8], cleared[8], gen)

// Exact 24-bit monotonic LL8/LL16 epoch successor (matches m5_bump_epoch_kernel: 1..0x00FFFFFF -> 1).
inline uint32_t m5_ll8_next_epoch(uint32_t prev_ep) noexcept {
  uint32_t e = (prev_ep + 1u) & 0x00FFFFFFu;
  if (e == 0u) e = 1u;
  return e;
}

// Exact 16-bit LL16 sequence tag from 32-bit seq = (ep << 8) | (sync_id & 0xFF).
// 0x00FFFFFF == 255 * 65793 => ep8 wraps cleanly 255 -> 1 and is never 0 (zero-init ring safe).
inline uint16_t m5_ll16_seq16_from_seq32(uint32_t seq32) noexcept {
  const uint32_t ep = seq32 >> 8;
  const uint32_t ep_nz = (ep == 0u) ? 1u : ep;
  const uint32_t ep8 = ((ep_nz - 1u) % 255u) + 1u;
  return static_cast<uint16_t>((ep8 << 8) | (seq32 & 0xFFu));
}

// Returns true on every 255-epoch LL16 ep8 wrap boundary (255->256, 510->511, ..., 0x00FFFFFF->1)
// where all ranks must barrier-synchronize and invalidate the entire LL16 upper ring before reusing ep8 == 1.
inline bool m5_ll16_epoch_needs_ring_clear(uint32_t prev_ep, uint32_t new_ep) noexcept {
  const uint32_t new_nz = (new_ep == 0u) ? 1u : new_ep;
  return (prev_ep >= 255u) && (((new_nz - 1u) % 255u) == 0u);
}

enum class M5CollectiveOp : uint8_t {
  WideResSingleNorm = 0,
  WideResDualNorm,
  MoeRoutedNorm,
  MtpAdd2RmsNorm
};

enum class M5FusedArMode : uint8_t {
  BypassSingleGpu = 0,
  FallbackUnfused,
  FusedLl16Bf16RowBar,     // NvLinkMesh: 16B uint4 (6xBF16+seq = 2.67 B/elem) + SM-scaled RowBar
  FusedLl8Bf16PcieRowBar   // PcieP2P: tear-free 8B uint2 (2xBF16+seq) + CTA-capped (<=8) RowBar
};

struct M5CollectivePlan {
  M5FusedArMode mode = M5FusedArMode::FallbackUnfused;
  int ctas_per_row = 1;  // C dividing D/192 (or u_sh C_u for MoeRoutedNorm)
  int total_ctas = 0;    // R * C (or R * (1 + C_u) for MoeRoutedNorm)
  int block_elems = kM5Ll16BlockElems;
  bool use_ll16_bf16 = false;
  bool use_ll8_bf16 = false;
  bool use_row_bar = false;

  bool is_fused() const noexcept {
    return mode == M5FusedArMode::FusedLl16Bf16RowBar ||
           mode == M5FusedArMode::FusedLl8Bf16PcieRowBar;
  }
};

// Choose the largest exact divisor of `n_blocks` <= `max_c` (power-of-two friendly for 4 and 16).
inline int m5_choose_ctas_per_row(int n_blocks, int max_c) noexcept {
  if (n_blocks <= 1 || max_c <= 1) return 1;
  const int cap = std::min({n_blocks, max_c, kM5RowBarMaxCtas});
  for (int c = cap; c >= 1; --c) {
    if ((n_blocks % c) == 0) return c;
  }
  return 1;
}

// Compute Mistral 5 fused LL16/LL8-BF16 collective plan from ExecTopologyDesc and runtime mode flags.
// When `allow_tail_ll16 == true` (Wave 6A Rank #5), NVLink cliques use tail-guarded 16B LL16-BF16
// RowBar for ANY D % 64 == 0 (e.g., Flash-422B D = 5632 = 11 * 512 -> 86 uint4 pkts/CTA, last pkt
// pads 4 zeros), cutting NVLink AR wire traffic from 4.0 B/elem (LL8) down to 2.69 B/elem (LL16)!
inline M5CollectivePlan plan_m5_fused_collective(const vx::multi::ExecTopologyDesc& topo,
                                                 M5CollectiveOp op,
                                                 int R,
                                                 int D,
                                                 int D_lat,
                                                 bool ll8_enabled,
                                                 bool ll8_is_host,
                                                 int ll8_pack_mode,
                                                 bool det_mode,
                                                 bool has_hier_bridge = false,
                                                 bool env_fused_on = true,
                                                 bool force_ll8 = false,
                                                 bool allow_tail_ll16 = false) noexcept {
  M5CollectivePlan plan{};
  if (topo.world <= 1 || topo.link_kind == vx::multi::CommLinkKind::SingleGpu) {
    plan.mode = M5FusedArMode::BypassSingleGpu;
    return plan;
  }

  // Exact / reproducible, non-P2P host mailbox, hierarchical bridge, or non-BF16 pack modes use exact fallback.
  const bool bf16_pack_ok = (ll8_pack_mode == 3 || ll8_pack_mode == 4);
  if (!env_fused_on || det_mode || !ll8_enabled || ll8_is_host || has_hier_bridge || !bf16_pack_ok ||
      topo.link_kind == vx::multi::CommLinkKind::HostMailbox ||
      topo.link_kind == vx::multi::CommLinkKind::PipelineHop ||
      R <= 0 || R > 32 || topo.world > 8) {
    plan.mode = M5FusedArMode::FallbackUnfused;
    return plan;
  }

  const bool d_ll16_exact = (D > 0) && ((D % kM5Ll16BlockElems) == 0);
  const bool d_ll8_ok = (D > 0) && ((D % 64) == 0);
  if (!d_ll16_exact && !d_ll8_ok) {
    plan.mode = M5FusedArMode::FallbackUnfused;
    return plan;
  }
  const bool d_ll16_ok = d_ll16_exact || (allow_tail_ll16 && d_ll8_ok);
  const bool is_pcie = (topo.link_kind == vx::multi::CommLinkKind::PcieP2P);
  // Honor explicit VX_M5_LL128=0 (`force_ll8`) and LL8-only pack mode (`ll8_pack_mode == 3`).
  // When `allow_tail_ll16 == false`, models with D % 192 != 0 stay on LL8-BF16;
  // when `allow_tail_ll16 == true`, NVLink uses tail-guarded LL16-BF16 for D % 64 == 0 (e.g. D=5632).
  bool use_ll8 = is_pcie || force_ll8 || (ll8_pack_mode == 3) || !d_ll16_ok;
  if (op == M5CollectiveOp::MoeRoutedNorm) {
    if (D_lat <= 0 || (D_lat % 4) != 0) {
      plan.mode = M5FusedArMode::FallbackUnfused;
      return plan;
    }
    if (!use_ll8 && !allow_tail_ll16 && (D_lat % kM5Ll16BlockElems) != 0) {
      use_ll8 = true;
    }
  }

  const int eff_blk = d_ll16_exact
                          ? kM5Ll16BlockElems
                          : ((D % 512 == 0) ? 512 : ((D % 256 == 0) ? 256 : ((D % 128 == 0) ? 128 : 64)));
  const int n_blocks = D / eff_blk;
  const int total_cta_budget = is_pcie ? std::max(1, topo.recommended_p2p_cta_cap())
                                       : ((topo.sm_count > 0) ? topo.sm_count : 80);
  const int per_row_budget = std::max(1, total_cta_budget / std::max(1, R));

  plan.mode = use_ll8 ? M5FusedArMode::FusedLl8Bf16PcieRowBar : M5FusedArMode::FusedLl16Bf16RowBar;
  plan.block_elems = eff_blk;
  plan.use_ll16_bf16 = !use_ll8;
  plan.use_ll8_bf16 = use_ll8;

  if (op == M5CollectiveOp::MoeRoutedNorm) {
    // CTA 0 per row owns full D_lat (0 cross-CTA RowBar!);
    // CTAs 1..C_u per row handle u_sh (D) with zero cross-CTA barrier.
    const int max_cu = std::min(kM5RowBarMaxCtas, std::max(1, per_row_budget - 1));
    plan.ctas_per_row = m5_choose_ctas_per_row(n_blocks, max_cu);
    const int elems_u = D / plan.ctas_per_row;
    const int smem_b = std::max(D_lat, elems_u) * 4;
    if ((elems_u % 4) != 0 || smem_b > kM5MaxFusedSmemBytes) {
      plan = M5CollectivePlan{};
      plan.mode = M5FusedArMode::FallbackUnfused;
      return plan;
    }
    plan.total_ctas = R * (1 + plan.ctas_per_row);
    plan.use_row_bar = false;
  } else {
    const int max_c = std::min(kM5RowBarMaxCtas, per_row_budget);
    plan.ctas_per_row = m5_choose_ctas_per_row(n_blocks, max_c);
    const int elems_cta = D / plan.ctas_per_row;
    const int n_bufs = (op == M5CollectiveOp::WideResDualNorm || op == M5CollectiveOp::MtpAdd2RmsNorm) ? 2 : 1;
    const int smem_b = n_bufs * elems_cta * 4;
    if ((elems_cta % 4) != 0 || smem_b > kM5MaxFusedSmemBytes) {
      plan = M5CollectivePlan{};
      plan.mode = M5FusedArMode::FallbackUnfused;
      return plan;
    }
    plan.total_ctas = R * plan.ctas_per_row;
    plan.use_row_bar = (plan.ctas_per_row > 1);
  }
  return plan;
}

}  // namespace vx::mistral5
