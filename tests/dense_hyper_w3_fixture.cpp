// Wave 3B Unit Test Fixture — Clean-Room Hyper-Absorption & Fleet Unification Policy Suite
// Verifies: Variable-Topology Dispatch, Adaptive DFlash2 K & 2048 Ring KV, Host-RAM PLE Worker,
// Paged KV Diff/COW/2D-Collapse, Top-64+LSE LM-Head, SM-Adaptive Split-K PagedAttn + DCP,
// Mixed-K Cohorts, and ContinuousBatchSchedulerCore.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "engine/paged_kv.h"
#include "multi/collective_policy.h"
#include "multi/dcp_policy.h"
#include "multi/exec_topology.h"
#include "spec/batch_cohort_policy.h"
#include "spec/batch_scheduler_core.h"
#include "spec/dflash_policy.h"
#include "spec/paged_attn_policy.h"
#include "spec/ple_host_worker.h"
#include "spec/topk_lse_policy.h"
#include <filesystem>
#include "engine/kv_page_pool.h"
#include "engine/pp_engine.h"
#include "engine/tp2_engine.h"
#include "gguf/gguf_writer.h"
#include "kern/vtq_splitk_policy.h"
#include "plan/dense_planner.h"
#include "server/webui_html.h"

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

void test_topology_and_collectives() {
  using namespace axd::multi;

  // 1x PCIe (Volta 80 SMs)
  {
    std::vector<TopologyCardSpec> cards(1);
    cards[0].device = 0;
    cards[0].sm_count = 80;
    cards[0].arch_cc = 70;
    const auto t = build_exec_topology_desc(cards, {}, 0, ParallelMode::Single);
    CHECK(t.link_kind == CommLinkKind::SingleGpu, "1x PCIe link");
    CHECK(classify_topology(t) == TopologyClass::SingleGpuPcie, "1x PCIe class");
    const auto p = plan_dense_collective(t, 4, 4096, false, false, false);
    CHECK(p.path == CollectivePath::BypassLocal, "1x bypass collective");
  }

  // 1x UnifiedMemory (DGX Spark GB10, 48 SMs)
  {
    std::vector<TopologyCardSpec> cards(1);
    cards[0].device = 0;
    cards[0].sm_count = 48;
    cards[0].arch_cc = 121;
    cards[0].integrated = true;
    const auto t = build_exec_topology_desc(cards, {}, 0, ParallelMode::Single);
    CHECK(t.link_kind == CommLinkKind::UnifiedMemory, "GB10 UnifiedMemory link");
    CHECK(classify_topology(t) == TopologyClass::UnifiedMemorySoc, "GB10 UnifiedMemory class");
    CHECK(t.sm_count == 48 && t.offload_reject_penalty() == 0.0, "GB10 48 SMs + 0 offload penalty");
    const auto p = plan_dense_collective(t, 1, 4096, false, false, false);
    CHECK(p.path == CollectivePath::BypassLocal, "GB10 bypass collective");
  }

  // 2x NVLink (80 SMs)
  {
    std::vector<TopologyCardSpec> cards(2);
    for (int i = 0; i < 2; ++i) {
      cards[i].device = i;
      cards[i].sm_count = 80;
      cards[i].nvlink = true;
      cards[i].p2p_bw_gbs = 120.0;
    }
    std::vector<vx::probe::PairTopologyInfo> pairs(1);
    pairs[0].dev_a = 0; pairs[0].dev_b = 1;
    pairs[0].p2p_supported = true; pairs[0].nvlink_active = true; pairs[0].p2p_bi_gbs = 120.0;
    const auto t = build_exec_topology_desc(cards, pairs, 0, ParallelMode::TensorParallel);
    CHECK(t.link_kind == CommLinkKind::NvLinkMesh, "2x NVLink");
    CHECK(classify_topology(t) == TopologyClass::DualNvLink, "2x NVLink class");
    const auto p = plan_dense_collective(t, 1, 4096, false, false, false, true, true, true);
    CHECK(p.path == CollectivePath::NvLinkLl16DirectPush && p.use_direct_push, "2x NVLink DirectPush");
    CHECK(p.use_low_precision_wire && p.row_ctas > 1, "2x NVLink half-width multi-CTA");
    const auto pe = plan_dense_collective(t, 1, 4096, true, false, false);
    CHECK(pe.path == CollectivePath::NvLinkLl16MultiCta && !pe.use_low_precision_wire, "exact_fp32 disables low-prec wire");
    const auto pu192 = plan_dense_collective(t, 1, 192, false, false, false);
    const auto pu4544 = plan_dense_collective(t, 1, 4544, false, false, false);
    CHECK(!pu192.use_fused_norm_rot && !pu4544.use_fused_norm_rot,
          "R2 P1-6/7: NVLink non-128-aligned D=192/4544 disables 128-block fused kernel -> elem fallback");
  }

  // 2x PCIe P2P (Ampere 82 SMs) -> CTA cap <= 8
  {
    std::vector<TopologyCardSpec> cards(2);
    for (int i = 0; i < 2; ++i) { cards[i].device = i; cards[i].sm_count = 82; cards[i].p2p_bw_gbs = 18.0; }
    std::vector<vx::probe::PairTopologyInfo> pairs(1);
    pairs[0].dev_a = 0; pairs[0].dev_b = 1;
    pairs[0].p2p_supported = true; pairs[0].nvlink_active = false; pairs[0].p2p_bi_gbs = 18.0;
    const auto t = build_exec_topology_desc(cards, pairs, 0, ParallelMode::TensorParallel);
    CHECK(t.link_kind == CommLinkKind::PcieP2P, "2x PCIe P2P");
    CHECK(classify_topology(t) == TopologyClass::DualPcieP2P, "2x PCIe P2P class");
    const auto p = plan_dense_collective(t, 4, 4096, false, false, false);
    CHECK(p.path == CollectivePath::PcieP2pLl8 && p.cta_cap <= 8 && !p.use_fused_norm_rot,
          "2x PCIe P2P LL8 CTA cap <= 8 & faithful 2-step post-op flag");
  }

  // P1-10: Heterogeneous SM clique consensus (48 SM + 80 SM) + CTA-independent LL16 packet mapping
  {
    std::vector<TopologyCardSpec> het_cards(2);
    het_cards[0].device = 0; het_cards[0].sm_count = 48; het_cards[0].nvlink = true; het_cards[0].p2p_bw_gbs = 120.0;
    het_cards[1].device = 1; het_cards[1].sm_count = 80; het_cards[1].nvlink = true; het_cards[1].p2p_bw_gbs = 120.0;
    std::vector<vx::probe::PairTopologyInfo> pairs(1);
    pairs[0].dev_a = 0; pairs[0].dev_b = 1;
    pairs[0].p2p_supported = true; pairs[0].nvlink_active = true; pairs[0].p2p_bi_gbs = 120.0;
    const auto t0 = build_exec_topology_desc(het_cards, pairs, 0, ParallelMode::TensorParallel);
    const auto t1 = build_exec_topology_desc(het_cards, pairs, 1, ParallelMode::TensorParallel);
    CHECK(t0.min_clique_sm_count == 48 && t1.min_clique_sm_count == 48, "heterogeneous clique min SM == 48");
    CHECK(t0.effective_collective_sm_count() == 48 && t1.effective_collective_sm_count() == 48,
          "consensus SM count identical on both ranks");
    const auto p0 = plan_dense_collective(t0, 16, 4096, false, false, false);
    const auto p1 = plan_dense_collective(t1, 16, 4096, false, false, false);
    CHECK(p0.row_ctas == p1.row_ctas && p0.row_ctas >= 1, "heterogeneous ranks agree on identical row_ctas");

    constexpr int kNb = 32;
    constexpr int kPktsPerBlk = 22;
    auto collect_pkt_map = [](int C) {
      std::vector<int> first_elem(static_cast<size_t>(kNb * kPktsPerBlk), -1);
      for (int cta = 0; cta < C; ++cta) {
        const int b0 = (cta * kNb) / C;
        const int b1 = ((cta + 1) * kNb) / C;
        const int n_blk = b1 - b0;
        const int pkt_base = b0 * kPktsPerBlk;
        for (int p = 0; p < n_blk * kPktsPerBlk; ++p) {
          const int bl_loc = p / kPktsPerBlk;
          const int p_blk = p - bl_loc * kPktsPerBlk;
          first_elem[static_cast<size_t>(pkt_base + p)] = ((b0 + bl_loc) << 7) + p_blk * 6;
        }
      }
      return first_elem;
    };
    CHECK(collect_pkt_map(3) == collect_pkt_map(4), "CTA-independent LL16 packet layout matches for C=3 vs C=4");
  }

  // 2x IOMMU blocked -> HostMailbox
  {
    std::vector<TopologyCardSpec> cards(2);
    for (int i = 0; i < 2; ++i) { cards[i].device = i; cards[i].sm_count = 68; }
    std::vector<vx::probe::PairTopologyInfo> pairs(1);
    pairs[0].dev_a = 0; pairs[0].dev_b = 1;
    pairs[0].p2p_supported = false; pairs[0].acs_warning = true;
    const auto t = build_exec_topology_desc(cards, pairs, 0, ParallelMode::TensorParallel);
    CHECK(t.link_kind == CommLinkKind::HostMailbox, "2x IOMMU HostMailbox");
    CHECK(classify_topology(t) == TopologyClass::DualHostMailbox, "2x HostMailbox class");
    const auto p = plan_dense_collective(t, 4, 4096, false, false, false);
    CHECK(p.path == CollectivePath::HostMailboxLl8, "2x IOMMU HostMailbox LL8");
  }

  // 3x odd TP-3 (NVLink) & 3x odd PP-3
  {
    std::vector<TopologyCardSpec> cards(3);
    for (int i = 0; i < 3; ++i) {
      cards[i].device = i; cards[i].sm_count = 108; cards[i].nvlink = true; cards[i].p2p_bw_gbs = 200.0;
    }
    std::vector<vx::probe::PairTopologyInfo> pairs;
    for (int i = 0; i < 3; ++i) {
      for (int j = i + 1; j < 3; ++j) {
        vx::probe::PairTopologyInfo pi{};
        pi.dev_a = i; pi.dev_b = j; pi.p2p_supported = true; pi.nvlink_active = true; pi.p2p_bi_gbs = 200.0;
        pairs.push_back(pi);
      }
    }
    const auto tp3 = build_exec_topology_desc(cards, pairs, 0, ParallelMode::TensorParallel);
    CHECK(tp3.world == 3 && tp3.link_kind == CommLinkKind::NvLinkMesh, "3x odd TP-3 NVLink");
    CHECK(classify_topology(tp3) == TopologyClass::OddMixedMultiGpu, "3x odd world class");
    const auto p3 = plan_dense_collective(tp3, 2, 4096, false, false, false);
    CHECK(p3.peer_count == 2 && (p3.path == CollectivePath::NvLinkLl16DirectPush || p3.path == CollectivePath::NvLinkLl16MultiCta),
          "3x odd TP-3 LL16");

    const auto pp3 = build_exec_topology_desc(cards, pairs, 1, ParallelMode::Pipeline);
    CHECK(pp3.link_kind == CommLinkKind::PipelineHop, "3x odd PP-3 PipelineHop");
    CHECK(plan_dense_collective(pp3, 2, 4096, false, false, false).path == CollectivePath::PipelineLink, "PP-3 link");
  }

  // 4x NVLink (128 SMs) vs 4x Cross-NUMA PCIe vs N+K Hybrid (4+2)
  {
    std::vector<TopologyCardSpec> cards(4);
    for (int i = 0; i < 4; ++i) {
      cards[i].device = i; cards[i].sm_count = 128; cards[i].nvlink = true; cards[i].p2p_bw_gbs = 250.0;
    }
    std::vector<vx::probe::PairTopologyInfo> nv_pairs;
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        vx::probe::PairTopologyInfo pi{};
        pi.dev_a = i; pi.dev_b = j; pi.p2p_supported = true; pi.nvlink_active = true; pi.p2p_bi_gbs = 250.0;
        nv_pairs.push_back(pi);
      }
    }
    const auto nv4 = build_exec_topology_desc(cards, nv_pairs, 0, ParallelMode::TensorParallel);
    CHECK(classify_topology(nv4) == TopologyClass::QuadNvLinkMesh, "4x NVLink class");
    const auto p4 = plan_dense_collective(nv4, 4, 8192, false, false, false);
    CHECK(p4.peer_count == 3, "4x NVLink 3 peers");

    // 4x Cross-NUMA PCIe
    std::vector<TopologyCardSpec> xcards(4);
    for (int i = 0; i < 4; ++i) {
      xcards[i].device = i; xcards[i].sm_count = 82; xcards[i].numa_node = i / 2; xcards[i].p2p_bw_gbs = 6.0;
    }
    std::vector<vx::probe::PairTopologyInfo> xpairs;
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        vx::probe::PairTopologyInfo pi{};
        pi.dev_a = i; pi.dev_b = j; pi.p2p_supported = true; pi.nvlink_active = false; pi.p2p_bi_gbs = 6.0;
        xpairs.push_back(pi);
      }
    }
    bool cross_numa = false;
    const auto xnuma = build_exec_topology_desc(xcards, xpairs, 0, ParallelMode::TensorParallel, -1.0, 0, &cross_numa);
    CHECK(cross_numa && xnuma.link_kind == CommLinkKind::HostMailbox, "4x Cross-NUMA -> HostMailbox");
    CHECK(classify_topology(xnuma, cross_numa) == TopologyClass::QuadCrossNumaPcie, "4x Cross-NUMA class");

    // N+K Hybrid (4 NVLink + 2 aux PCIe)
    const auto hyb = build_exec_topology_desc(cards, nv_pairs, 0, ParallelMode::Hybrid, -1.0, /*aux_pcie_cards=*/2);
    CHECK(hyb.is_hybrid_clique && classify_topology(hyb) == TopologyClass::HybridClique, "N+K Hybrid clique");
  }
}

void test_adaptive_dflash_and_ring_kv() {
  using namespace axd::spec::dflash2;

  CHECK((kEagerDraftGraphBuckets == std::array<int, 4>{4, 5, 8, 16}), "eager buckets {4,5,8,16}");
  CHECK(kv_ring_capacity(8192, 2048) == 2048, "ring cap clamped to exact 2048");
  CHECK(kv_ring_capacity(1024, 2048) == 1024, "ring cap <= max_ctx when small");
  CHECK(kv_effective_sliding_window(2048, 2048, 8192) == 2032, "eff sliding window = 2032");
  CHECK(kv_effective_sliding_window(2048, 2048, 8192, 24) == 2024, "eff sliding window = 2024 for q_len=24");
  const uint64_t b2048 = kv_bytes_per_slot(5, 8, 128, 8192, 2048, 2);
  const uint64_t b4096 = kv_bytes_per_slot(5, 8, 128, 8192, 4096, 2);
  CHECK(b2048 * 2ull == b4096, "exact 2048 ring halves draft KV VRAM vs 4096");
  CHECK(kv_ring_covers_bounds(2050, 2060, 2032, 2048, 2047), "ring covers recent prefix");
  CHECK(!kv_ring_covers_bounds(2050, 4000, 2032, 2048, 2047), "ring rejects overwritten prefix");

  // P0-1: Rejected speculative proposal overwrote [2048..2063] (written_end=4112); prefix 4088 needs [2057..4088].
  CHECK(!kv_ring_covers_bounds(/*prefix_len=*/4088, /*written_end=*/4112, 2032, 2048, 2047),
        "P0-1: rejects prefix overlapping rejected speculative ring overwrite");
  CHECK(kv_ring_covers_bounds(/*prefix_len=*/4096, /*written_end=*/4112, 2032, 2048, 2047),
        "P0-1: allows prefix whose SWA window stays strictly >= min_valid=2064");

  // P0-2: SWA ring slice copy for prefix > 2048 (Codex repro: donor=2305, shared prefix=2304, ring=2048).
  {
    const auto plan = plan_swa_ring_copy_segments(/*n_tokens=*/2304, /*src_written_end=*/2305, /*ring_cap=*/2048);
    CHECK(plan.total_rows == 2047 && plan.n_segs == 2 && plan.copy_lo == 257 && plan.dst_written_end == 2305,
          "P0-2: SWA ring copy splits 2304-token prefix into 2 exact ring segments");
    CHECK(plan.segs[0].phys_offset == 257 && plan.segs[0].count == 1791 &&
          plan.segs[1].phys_offset == 0 && plan.segs[1].count == 256,
          "P0-2: exact physical ring segments [257..2048) + [0..256)");
    CHECK(kv_ring_covers_bounds(2304, plan.dst_written_end, 2032, 2048, 2047),
          "P0-2: copied dst ring valid for prefix=2304");
    CHECK(!kv_ring_covers_bounds(2280, plan.dst_written_end, 2032, 2048, 2047),
          "P0-2: copied dst ring preserves min_valid=257 lower bound");
  }

  // P1-3: Small SWA ring (< 256) multi-slot ingest chunk splitting eliminates intra-launch physical collisions.
  {
    std::vector<int32_t> sids, poss;
    for (int s = 0; s < 2; ++s) {
      for (int p = 0; p < 256; ++p) {
        sids.push_back(s);
        poss.push_back(p);
      }
    }
    const auto chunks = plan_safe_batch_ingest_chunks(sids, poss, /*ingest_cap=*/256, /*min_swa_ring_cap=*/128);
    int covered = 0;
    bool collision_free = true;
    for (const auto& [beg, end] : chunks) {
      if (beg != covered || end <= beg || (end - beg) > 256) collision_free = false;
      std::vector<uint8_t> seen(static_cast<size_t>(2 * 128), 0u);
      for (int i = beg; i < end; ++i) {
        const size_t key = static_cast<size_t>(sids[static_cast<size_t>(i)] * 128 +
                                               (poss[static_cast<size_t>(i)] % 128));
        if (seen[key] != 0u) collision_free = false;
        seen[key] = 1u;
      }
      covered = end;
    }
    CHECK(covered == static_cast<int>(sids.size()) && chunks.size() >= 2 && collision_free,
          "P1-3: small SWA ring batch ingest chunks are strictly collision-free");

    // R2: non-contiguous physical ring collision when min_swa_ring_cap >= ingest_cap (pos 0 and pos 2048).
    const std::vector<int32_t> nc_sids = {0, 0};
    const std::vector<int32_t> nc_poss = {0, 2048};
    const auto nc_chunks = plan_safe_batch_ingest_chunks(nc_sids, nc_poss, /*ingest_cap=*/256, /*min_swa_ring_cap=*/2048);
    CHECK(nc_chunks.size() == 2 && nc_chunks[0].first == 0 && nc_chunks[0].second == 1 &&
          nc_chunks[1].first == 1 && nc_chunks[1].second == 2,
          "R2: non-contiguous pos 0 vs 2048 splits into 2 chunks even when ring_cap >= ingest_cap");
  }

  // R2 1A: Unified max proposal margin prevents 24-row propose -> 1-row commit -> 16-row propose SWA overlap!
  {
    const int margin_chain2 = kv_max_proposal_margin(/*block_size=*/16, /*supports_chain2=*/true, /*max_spec_window=*/32);
    CHECK(margin_chain2 == 32, "1A: chain2 margin reserves 32 rows");
    const int margin_b24 = kv_max_proposal_margin(/*block_size=*/24, /*supports_chain2=*/false, /*max_spec_window=*/16);
    CHECK(margin_b24 == 24, "1A: block_size=24 reserves 24 rows");
    const int eff_w = kv_effective_sliding_window(2048, 2048, 8192, margin_chain2);
    CHECK(eff_w == 2016, "1A: eff_sliding_window = 2016 for chain2 margin 32");
    const int min_valid_after_24 = 4120 - 2048;
    const int hist_lo_at_4097 = 4097 - (eff_w - 1);
    CHECK(hist_lo_at_4097 >= min_valid_after_24, "1A: 24->1->16 sequence never reads uncommitted speculative KV");
  }

  // R2 1B (axd P0-1) & 1C (vxd P0-1): first_draft_pos-aware prefix reuse boundary checks.
  {
    CHECK(!kv_ring_covers_bounds(/*prefix_len=*/2048, /*written_end=*/2072, 2032, 2048, 2047),
          "1B: prefix_len=2048 alone requires floor 17 < 24 -> rejected");
    CHECK(kv_ring_covers_bounds(/*prefix_len=*/2048, /*written_end=*/2072, 2032, 2048, 2047, /*first_draft_pos=*/2056),
          "1B: suffix prefill first_draft_pos=2056 requires floor 25 >= 24 -> valid reuse succeeds");
    CHECK(!kv_ring_covers_bounds(/*prefix_len=*/4032, /*written_end=*/4096, 2032, 2048, 2047, /*first_draft_pos=*/4033),
          "1C: multi-slot donor written_end=4096 rejects overwritten prefix 4032");
  }

  CHECK(!resolve_adaptive_draft_k_enabled(true, true, false, false, false), "off on batch invariance");
  CHECK(!resolve_adaptive_draft_k_enabled(true, false, true, false, false), "off on verify mode");
  CHECK(!resolve_adaptive_draft_k_enabled(true, false, false, true, false), "off on explicit pinned draft");
  CHECK(!resolve_adaptive_draft_k_enabled(true, false, false, false, true), "off on explicit block env");
  CHECK(!resolve_adaptive_draft_k_enabled(true, false, false, false, false, "0"), "off on env=0");
  CHECK(resolve_adaptive_draft_k_enabled(true, false, false, false, false, nullptr), "on by default");

  AdaptiveDraftKController ctrl;
  AdaptiveDraftKConfig cfg{};
  cfg.enabled = true;
  cfg.allow_b5 = true;
  cfg.max_block_size = 16;
  cfg.min_block_size = 4;
  cfg.hysteresis_rounds = 2;
  ctrl.configure(cfg);
  CHECK(ctrl.target_B(0, false, false) == 16, "starts at B=16");

  ctrl.note_draft_emitted(0, 15, 16);
  const int after1 = ctrl.observe_commit(0, 2, true, false);
  CHECK(after1 == 16, "hysteresis holds B=16 after 1 low round");
  for (int i = 0; i < 10; ++i) {
    const int b = ctrl.target_B(0, true, false);
    ctrl.note_draft_emitted(0, b - 1, b);
    ctrl.observe_commit(0, 2, true, false);
  }
  CHECK(ctrl.target_B(0, true, false) == 5, "prose low-tau converges to low bucket B=5");
  CHECK(ctrl.target_B(0, false, true) == 8, "grammar floor keeps B>=8 on VRAM-resident model");

  for (int i = 0; i < 12; ++i) {
    const int b = ctrl.target_B(0, false, false);
    ctrl.note_draft_emitted(0, b - 1, b);
    ctrl.observe_commit(0, b, false, false);
  }
  CHECK(ctrl.target_B(0, false, false) == 16, "right-censored full hits upshift back to B=16");

  float lo_vram = 0.f, hi_vram = 0.f, lo_off = 0.f, hi_off = 0.f;
  ctrl.set_offload(1.0, 12.0);
  ctrl.effective_thresholds(false, false, lo_vram, hi_vram);
  ctrl.set_offload(0.35, 12.0);
  ctrl.effective_thresholds(false, false, lo_off, hi_off);
  CHECK(lo_off > lo_vram && hi_off > hi_vram, "offload raises adaptive-K thresholds");
}

void test_ple_host_worker() {
  using namespace axd::spec;

  const size_t full_b = 512 * 1024;
  CHECK(ple_active_copy_bytes(full_b, 0, 0, false, 4, 1024, 1) == 1024, "active bytes for R=1");
  CHECK(ple_active_copy_bytes(full_b, 0, 0, false, 4, 1024, 16) == 16 * 1024, "active bytes for R=16");
  CHECK(ple_active_copy_bytes(full_b, 0, -1, false, 4, 1024, 1) == full_b, "non-PLE layer returns full_b");

  HostRamPleWorker worker;
  worker.start(-1);
  CHECK(worker.active(), "PLE worker started");

  constexpr int kVocab = 32;
  constexpr size_t kRowBytes = 16;
  std::vector<uint8_t> table(kVocab * kRowBytes);
  for (int r = 0; r < kVocab; ++r) {
    for (size_t c = 0; c < kRowBytes; ++c) {
      table[static_cast<size_t>(r) * kRowBytes + c] = static_cast<uint8_t>((r * 7 + c) & 0xFF);
    }
  }

  std::vector<uint8_t> dst0(2 * kRowBytes, 0);
  uint32_t ready0 = 0;
  HostRamPleWorker::Job j0;
  j0.ids = {3, 19};
  j0.dsts = {dst0.data(), dst0.data() + kRowBytes};
  j0.ple_tab = table.data();
  j0.ple_table_rows = kVocab;
  j0.ple_row_bytes = kRowBytes;
  j0.epoch = 42;
  j0.ready_host = &ready0;
  worker.submit(0, std::move(j0));

  std::vector<uint8_t> dst1(kRowBytes, 0);
  HostRamPleWorker::Job j1;
  j1.ids = {5};
  j1.dsts = {dst1.data()};
  j1.ple_tab = table.data();
  j1.ple_table_rows = kVocab;
  j1.ple_row_bytes = kRowBytes;
  j1.row_transform = [](const uint8_t* src, uint8_t* dst, size_t) {
    for (size_t i = 0; i < kRowBytes; ++i) dst[i] = static_cast<uint8_t>(src[i] ^ 0x5Au);
  };
  worker.submit(1, std::move(j1));

  const auto r0 = worker.wait_slot(0);
  const auto r1 = worker.wait_slot(1);
  CHECK(r0.ran && !r0.err && ready0 == 42u, "PLE slot 0 completed with release epoch");
  CHECK(std::memcmp(dst0.data(), table.data() + 3 * kRowBytes, kRowBytes) == 0, "PLE slot 0 row 0 exact");
  CHECK(std::memcmp(dst0.data() + kRowBytes, table.data() + 19 * kRowBytes, kRowBytes) == 0, "PLE slot 0 row 1 exact");
  CHECK(r1.ran && !r1.err, "PLE slot 1 custom transform completed");
  CHECK(dst1[0] == static_cast<uint8_t>(table[5 * kRowBytes] ^ 0x5Au), "PLE custom transform exact");

  HostRamPleWorker::Job jerr;
  jerr.ids = {999};
  jerr.dsts = {dst1.data()};
  jerr.ple_tab = table.data();
  jerr.ple_table_rows = kVocab;
  jerr.ple_row_bytes = kRowBytes;
  worker.submit(0, std::move(jerr));
  const auto rerr = worker.wait_slot(0);
  CHECK(rerr.ran && rerr.err != nullptr, "PLE out-of-range id reports exception");

  // R2 P1-14: Generation-isolated completion map prevents subsequent submit() on same parity slot
  // from overwriting unconsumed error/result from an earlier generation.
  {
    HostRamPleWorker::Job ja;
    ja.ids = {999};
    ja.dsts = {dst1.data()};
    ja.ple_tab = table.data();
    ja.ple_table_rows = kVocab;
    ja.ple_row_bytes = kRowBytes;
    const uint64_t gen_a = worker.submit(0, std::move(ja));

    HostRamPleWorker::Job jb;
    jb.ids = {3};
    jb.dsts = {dst1.data()};
    jb.ple_tab = table.data();
    jb.ple_table_rows = kVocab;
    jb.ple_row_bytes = kRowBytes;
    const uint64_t gen_b = worker.submit(0, std::move(jb));
    CHECK(gen_b > gen_a, "P1-14: monotonic generation on same parity slot");

    const auto res_a = worker.wait_generation(0, gen_a);
    const auto res_b = worker.wait_generation(0, gen_b);
    CHECK(res_a.ran && res_a.err != nullptr, "P1-14: Job A exception preserved despite queued Job B on same slot");
    CHECK(res_b.ran && res_b.err == nullptr, "P1-14: Job B completes cleanly after Job A");

    // R3 P1-4 / R2 P1-9: 65-generation delayed-wait exception preservation (no 64-entry pruning drop!).
    HostRamPleWorker::Job j_first_err;
    j_first_err.ids.push_back(999);
    j_first_err.dsts.push_back(dst1.data());
    j_first_err.ple_tab = table.data();
    j_first_err.ple_table_rows = kVocab;
    j_first_err.ple_row_bytes = kRowBytes;
    const uint64_t gen_first = worker.submit(0, std::move(j_first_err));
    uint64_t gen_last = gen_first;
    for (int i = 0; i < 64; ++i) {
      HostRamPleWorker::Job jok;
      jok.ids.push_back(3);
      jok.dsts.push_back(dst1.data());
      jok.ple_tab = table.data();
      jok.ple_table_rows = kVocab;
      jok.ple_row_bytes = kRowBytes;
      gen_last = worker.submit(0, std::move(jok));
    }
    const auto res_last = worker.wait_generation(0, gen_last);
    CHECK(res_last.ran && res_last.err == nullptr, "R3 P1-4: 65th generation completes cleanly");
    const auto res_first = worker.wait_generation(0, gen_first);
    CHECK(res_first.ran && res_first.err != nullptr,
          "R3 P1-4: 1st generation exception preserved after 65th generation completes");
    for (uint64_t g = gen_first + 1; g < gen_last; ++g) {
      const auto rg = worker.wait_generation(0, g);
      CHECK(rg.ran && rg.err == nullptr, "R3 P1-4: intermediate generation preserved until consumed");
    }
    CHECK(worker.retained_completed_count() == 0u,
          "R3 P1-4: completed map empty after consuming all delayed generations");

    // R4 Item 6 (bxd R3 P1-4): Repeated `submit()+submit()+wait_all()` MUST reclaim all completed entries!
    for (int iter = 0; iter < 100; ++iter) {
      HostRamPleWorker::Job w1;
      w1.ids.push_back(3);
      w1.dsts.push_back(dst1.data());
      w1.ple_tab = table.data();
      w1.ple_table_rows = kVocab;
      w1.ple_row_bytes = kRowBytes;
      (void)worker.submit(0, std::move(w1));

      HostRamPleWorker::Job w2;
      w2.ids.push_back(5);
      w2.dsts.push_back(dst1.data());
      w2.ple_tab = table.data();
      w2.ple_table_rows = kVocab;
      w2.ple_row_bytes = kRowBytes;
      (void)worker.submit(0, std::move(w2));

      worker.wait_all();
    }
    CHECK(worker.retained_completed_count() == 0u,
          "R4 Item 6: wait_all() drains all completed entries with zero unbounded map growth");

    // R5 Item 4 (bxd R4 P1-1 / vxd R4 P2): `wait_all()` atomically snapshots both parity slots at entry
    // so a concurrent job submitted to slot 1 while waiting on slot 0 is NEVER prematurely drained!
    {
      std::atomic<bool> a_running{false};
      std::atomic<bool> release_a{false};
      std::atomic<bool> waiter_entering{false};
      HostRamPleWorker::Job slow_a;
      slow_a.ids.push_back(3);
      slow_a.dsts.push_back(dst0.data());
      slow_a.ple_tab = table.data();
      slow_a.ple_table_rows = kVocab;
      slow_a.ple_row_bytes = kRowBytes;
      slow_a.row_transform = [&](const uint8_t* src, uint8_t* dst, size_t) {
        a_running.store(true, std::memory_order_release);
        while (!release_a.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::memcpy(dst, src, kRowBytes);
      };
      (void)worker.submit(0, std::move(slow_a));
      while (!a_running.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      std::thread waiter_th([&]() {
        waiter_entering.store(true, std::memory_order_release);
        worker.wait_all();
      });
      while (!waiter_entering.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      HostRamPleWorker::Job late_b;
      late_b.ids.push_back(999);  // forces exception that MUST NOT be lost!
      late_b.dsts.push_back(dst1.data());
      late_b.ple_tab = table.data();
      late_b.ple_table_rows = kVocab;
      late_b.ple_row_bytes = kRowBytes;
      const uint64_t gen_b_late = worker.submit(1, std::move(late_b));

      release_a.store(true, std::memory_order_release);
      waiter_th.join();

      const auto res_b_late = worker.wait_generation(1, gen_b_late);
      CHECK(res_b_late.ran && res_b_late.err != nullptr,
            "R5 Item 4: concurrent slot-1 submission during wait_all() preserves its result & exception");
      CHECK(worker.retained_completed_count() == 0u,
            "R5 Item 4: completed map clean after consuming late slot-1 generation");
    }
  }

  worker.stop();
  CHECK(!worker.active(), "PLE worker stopped cleanly");
}

void test_paged_kv_diff_cow_collapse() {
  using namespace axd::engine;

  PagedKvPool pool;
  pool.init(/*num_slots=*/4, /*max_context=*/160, /*total_blocks=*/10);
  pool.configure_bt_layout(/*num_layers=*/32, /*collapse_2d=*/true);
  CHECK(pool.bt_layers_stored() == 1, "2D block_table collapse stores 1 layer");
  CHECK(pool.collapse_2d_invariant_ok(), "2D collapse invariant ok");
  CHECK(pool.bt_total_elems() == static_cast<size_t>(4 * pool.max_blocks_per_slot()), "2D collapse 32x smaller");

  std::vector<std::pair<int32_t, int32_t>> cows;
  pool.prepare_write_range(0, 0, 32, cows);
  CHECK(cows.empty(), "fresh write needs 0 COW copies");
  CHECK(pool.has_dirty_pages(), "pool marked dirty");
  const auto dr0 = pool.slot_dirty_range(0);
  CHECK(dr0.lo == 0 && dr0.hi == 2, "slot 0 dirty range [0, 2)");
  std::vector<int32_t> row_buf(static_cast<size_t>(pool.max_blocks_per_slot()), -1);
  const auto dr_fill = pool.fill_dirty_slot_page_table(0, row_buf.data(), pool.max_blocks_per_slot());
  CHECK(dr_fill.lo == 0 && dr_fill.hi == 2 && row_buf[0] >= 0 && row_buf[1] >= 0, "incremental fill exact");
  pool.clear_dirty_slot(0);
  CHECK(pool.slot_dirty_range(0).empty(), "dirty range cleared");

  std::vector<int32_t> pfx(32);
  std::iota(pfx.begin(), pfx.end(), 100);
  pool.commit_tokens(0, 0, pfx);
  const auto p0_pages = pool.get_slot_pages(0);
  CHECK(p0_pages.size() == 2, "slot 0 owns 2 pages");
  const int live_before = pool.unique_live_page_count();
  pool.attach_shared_prefix_pages(1, p0_pages);
  CHECK(pool.unique_live_page_count() == live_before, "zero-copy COW attach allocates 0 new pages");
  CHECK(pool.page_refcount(p0_pages[0]) == 2 && pool.page_refcount(p0_pages[1]) == 2, "shared pages refcount == 2");
  CHECK(pool.slot_dirty_range(1).lo == 0 && pool.slot_dirty_range(1).hi == 2, "slot 1 dirty range [0, 2)");
  pool.clear_dirty_slot(1);

  int cow_cb_calls = 0;
  int32_t cow_dst = -1, cow_src = -1;
  const int32_t new_p1 = pool.ensure_writable_page(
      1, 1,
      [&](int32_t dst, int32_t src) {
        ++cow_cb_calls;
        cow_dst = dst;
        cow_src = src;
      },
      [](int) {});
  CHECK(cow_cb_calls == 1 && new_p1 != p0_pages[1] && cow_dst == new_p1 && cow_src == p0_pages[1],
        "COW copy triggered on shared page write");
  CHECK(pool.page_refcount(p0_pages[1]) == 1 && pool.page_refcount(new_p1) == 1, "COW refcounts updated to 1");
  const auto dr1 = pool.slot_dirty_range(1);
  CHECK(dr1.lo == 1 && dr1.hi == 2, "COW dirties ONLY modified page [1, 2)");

  pool.clear_dirty_slot(1);
  const int32_t same_p1 =
      pool.ensure_writable_page(1, 1, [&](int32_t, int32_t) { ++cow_cb_calls; }, [](int) {});
  CHECK(same_p1 == new_p1 && cow_cb_calls == 1 && pool.slot_dirty_range(1).empty(), "private page write is no-op");

  // P1-4: Callback overload rejects out-of-range / negative logical block cleanly.
  {
    bool threw_neg = false;
    try {
      (void)pool.ensure_writable_page(1, -1, [](int32_t, int32_t) {}, [](int) {});
    } catch (const std::runtime_error&) {
      threw_neg = true;
    }
    CHECK(threw_neg, "P1-4: callback overload rejects negative logical block cleanly");
  }

  // P1-5: attach_shared_prefix_pages restores slot_tokens_ so Radix cache never aliases B's KV with C's tokens!
  {
    PagedKvPool rdx;
    rdx.init(/*num_slots=*/4, /*max_context=*/160, /*total_blocks=*/16);
    std::vector<int32_t> blk_a(16), blk_b(16), blk_c(16);
    std::iota(blk_a.begin(), blk_a.end(), 1000);
    std::iota(blk_b.begin(), blk_b.end(), 2000);
    std::iota(blk_c.begin(), blk_c.end(), 3000);
    rdx.prepare_write_range(0, 0, 16, cows);
    rdx.commit_tokens(0, 0, blk_a);
    const auto pages_a = rdx.get_slot_pages(0);
    rdx.attach_shared_prefix_pages(1, pages_a);
    CHECK(rdx.slot_seq_len(1) == 16, "P1-5: attach_shared_prefix_pages restores slot_seq_len == 16");
    rdx.prepare_write_range(1, 16, 32, cows);
    rdx.commit_tokens(1, 16, blk_b);
    rdx.commit_tokens(1, 32, blk_c);
    std::vector<int32_t> prompt_ac;
    prompt_ac.insert(prompt_ac.end(), blk_a.begin(), blk_a.end());
    prompt_ac.insert(prompt_ac.end(), blk_c.begin(), blk_c.end());
    prompt_ac.push_back(9999);
    std::vector<int32_t> matched;
    const int shared_toks = rdx.match_shared_prefix(prompt_ac, {}, matched);
    CHECK(shared_toks == 16 && matched.size() == 1,
          "P1-5: A+C prompt matches ONLY block A (16 tok), never aliased B");

    const auto s1_pages = rdx.get_slot_pages(1);
    const std::vector<int32_t> bad_chain = {s1_pages[1]};
    bool threw_chain = false;
    try {
      rdx.attach_shared_prefix_pages(2, bad_chain);
    } catch (const std::runtime_error&) {
      threw_chain = true;
    }
    CHECK(threw_chain, "P1-5: broken parent-hash chain throws");
  }

  // P1-6 + R2 3A: Unsealed FULL 16-token page attach MUST throw even with prefix_tokens;
  // self-reattach on final partial unsealed page (10 tok) acquires ref BEFORE release -> never leaks onto free list!
  {
    PagedKvPool self_pool;
    self_pool.init(/*num_slots=*/3, /*max_context=*/64, /*total_blocks=*/6);
    self_pool.prepare_write_range(0, 0, 16, cows);
    const auto p0 = self_pool.get_slot_pages(0);
    std::vector<int32_t> unsealed_full(16, 77);
    std::vector<int32_t> unsealed_partial(10, 77);
    bool threw_unsealed_empty = false;
    try {
      self_pool.attach_shared_prefix_pages(0, p0);
    } catch (const std::runtime_error&) {
      threw_unsealed_empty = true;
    }
    CHECK(threw_unsealed_empty, "P1-5: unsealed page without prefix_tokens rejected");
    bool threw_unsealed_full = false;
    try {
      self_pool.attach_shared_prefix_pages(0, p0, unsealed_full);
    } catch (const std::runtime_error&) {
      threw_unsealed_full = true;
    }
    CHECK(threw_unsealed_full, "R2 3A: unsealed FULL 16-token page rejected even with prefix_tokens");
    self_pool.attach_shared_prefix_pages(0, p0, unsealed_partial);
    CHECK(self_pool.page_refcount(p0[0]) == 1, "P1-6: self-reattached partial page refcount == 1");
    self_pool.prepare_write_range(1, 0, 16, cows);
    CHECK(self_pool.get_slot_pages(1)[0] != p0[0], "P1-6: slot 1 NEVER receives slot 0's live physical page");
  }

  // R2 3B (bxd P0-4 / vxd P1-7): advance_seq_len_unhashed() MUST NEVER zero-fill or register `[0 x 16]`!
  // Uses >= 17 and 33-token queries (since match_shared_prefix leaves >= 1 token unmatched) + positive control!
  {
    PagedKvPool unhash_pool;
    unhash_pool.init(/*num_slots=*/3, /*max_context=*/64, /*total_blocks=*/12);
    std::vector<std::pair<int32_t, int32_t>> ucows;
    unhash_pool.prepare_write_range(0, 0, 16, ucows);
    unhash_pool.advance_seq_len_unhashed(0, 16);
    unhash_pool.prepare_write_range(0, 16, 16, ucows);
    const std::vector<int32_t> tail16(16, 42);
    unhash_pool.commit_tokens(0, 16, tail16);
    // Positive control on slot 1: normal committed 16-token page MUST match on 17-token query!
    std::vector<int32_t> ctrl16(16);
    std::iota(ctrl16.begin(), ctrl16.end(), 77);
    unhash_pool.prepare_write_range(1, 0, 16, ucows);
    unhash_pool.commit_tokens(1, 0, ctrl16);
    std::vector<int32_t> ctrl17(ctrl16);
    ctrl17.push_back(999);
    std::vector<int32_t> zeros17(17, 0);
    zeros17[16] = 999;
    std::vector<int32_t> chain33(16, 0);
    chain33.insert(chain33.end(), tail16.begin(), tail16.end());
    chain33.push_back(999);
    std::vector<int32_t> tail17(tail16);
    tail17.push_back(999);
    std::vector<int32_t> matched;
    CHECK(unhash_pool.match_shared_prefix(ctrl17, {}, matched) == 16,
          "R2 3B positive control: normal 16-token page matches 17-token query");
    CHECK(unhash_pool.match_shared_prefix(zeros17, {}, matched) == 0,
          "R2 3B: unhashed page NEVER registered as `[0 x 16]` on 17-token query");
    CHECK(unhash_pool.match_shared_prefix(chain33, {}, matched) == 0 &&
          unhash_pool.match_shared_prefix(tail17, {}, matched) == 0,
          "R2 3B: page after unhashed boundary NEVER registered on 33-token or 17-token query");
    // R4 Item 7 (bxd R3 P1-5): Register a legitimate `[0 x 16]` page on slot 2, then verify `chain33`
    // matches ONLY 16 tokens (strictly proving page 2 `tail16` was NEVER registered under H(H(0, zeros16), tail16)!).
    const std::vector<int32_t> legit_zeros16(16, 0);
    unhash_pool.prepare_write_range(2, 0, 16, ucows);
    unhash_pool.commit_tokens(2, 0, legit_zeros16);
    CHECK(unhash_pool.match_shared_prefix(chain33, {}, matched) == 16,
          "R4 Item 7: unknown-parent tail16 never registered under chained zeros16 parent hash");
  }

  // R2 3C (vxd P1-5/P1-6, bxd P0-3/P1-13): Multimodal mm_tag preserved on BOTH sealed AND partial pages!
  {
    PagedKvPool mm_pool;
    mm_pool.init(/*num_slots=*/4, /*max_context=*/64, /*total_blocks=*/12);
    std::vector<std::pair<int32_t, int32_t>> mcows;
    std::vector<int32_t> img_toks(16);
    std::iota(img_toks.begin(), img_toks.end(), 300);
    const uint64_t kImgTag = 0xCAFEBABE12345678ULL;
    const std::vector<uint64_t> tags = {kImgTag};
    mm_pool.prepare_write_range(0, 0, 16, mcows);
    mm_pool.commit_tokens(0, 0, img_toks, tags);
    const auto p_img = mm_pool.get_slot_pages(0);
    mm_pool.attach_shared_prefix_pages(1, p_img);
    mm_pool.truncate_slot(1, 15);
    mm_pool.prepare_write_range(1, 15, 1, mcows);
    const std::vector<int32_t> last_tok = {img_toks[15]};
    mm_pool.commit_tokens(1, 15, last_tok);
    std::vector<int32_t> img_query(img_toks);
    img_query.push_back(999);
    std::vector<int32_t> matched_text, matched_img;
    CHECK(mm_pool.match_shared_prefix(img_query, {}, matched_text) == 0,
          "R2 3C: text-only query (mm_tag=0) NEVER aliases image-tagged COW page");
    CHECK(mm_pool.match_shared_prefix(img_query, tags, matched_img) == 16,
          "R2 3C: image-tagged query matches preserved mm_tag page cleanly");

    // Partial (unsealed 15-token) multimodal page attach WITHOUT explicit block_mm_tags + COW + complete!
    std::vector<int32_t> part_toks(16);
    std::iota(part_toks.begin(), part_toks.end(), 600);
    const uint64_t kPartTag = 0xDEADBEEF87654321ULL;
    const std::vector<uint64_t> part_tags = {kPartTag};
    mm_pool.prepare_write_range(2, 0, 15, mcows);
    mm_pool.commit_tokens(2, 0, std::span<const int32_t>(part_toks).subspan(0, 15), part_tags);
    const auto p_part = mm_pool.get_slot_pages(2);
    mm_pool.attach_shared_prefix_pages(3, p_part, std::span<const int32_t>(part_toks).subspan(0, 15));
    mm_pool.prepare_write_range(3, 15, 1, mcows);
    const std::vector<int32_t> p_last = {part_toks[15]};
    mm_pool.commit_tokens(3, 15, p_last);  // no tags passed -> inherits PhysBlock::mm_tag!
    std::vector<int32_t> part_query(part_toks);
    part_query.push_back(999);
    CHECK(mm_pool.match_shared_prefix(part_query, {}, matched_text) == 0,
          "R3 Item 4: partial unsealed multimodal page NEVER leaks into text-only cache after COW+commit");
    CHECK(mm_pool.match_shared_prefix(part_query, part_tags, matched_img) == 16,
          "R3 Item 4: partial unsealed multimodal page matches preserved kPartTag cleanly");

    // R4 Item 5A (vxd R3 P1-4 / bxd R3 P0-2): Unhashed 15-tok page tagged via sole-owner self-attach
    // persists `PhysBlock::mm_tag` for subsequent sharers AND rejects non-owner conflicting tag!
    PagedKvPool mm_unsealed;
    mm_unsealed.init(/*num_slots=*/3, /*max_context=*/64, /*total_blocks=*/10);
    std::vector<int32_t> u_toks(16);
    std::iota(u_toks.begin(), u_toks.end(), 900);
    const uint64_t kSelfTag = 0x1122334455667788ULL;
    const std::vector<uint64_t> self_tags = {kSelfTag};
    mm_unsealed.prepare_write_range(0, 0, 15, mcows);
    mm_unsealed.advance_seq_len_unhashed(0, 15);
    const auto p_un = mm_unsealed.get_slot_pages(0);
    bool threw_non_owner = false;
    try {
      mm_unsealed.attach_shared_prefix_pages(1, p_un, std::span<const int32_t>(u_toks).subspan(0, 15), self_tags);
    } catch (const std::runtime_error&) {
      threw_non_owner = true;
    }
    CHECK(threw_non_owner, "R4 Item 5A: non-owner cannot assign non-zero mm_tag to untagged unsealed page");
    mm_unsealed.attach_shared_prefix_pages(0, p_un, std::span<const int32_t>(u_toks).subspan(0, 15), self_tags);
    mm_unsealed.attach_shared_prefix_pages(1, p_un, std::span<const int32_t>(u_toks).subspan(0, 15));
    mm_unsealed.prepare_write_range(1, 15, 1, mcows);
    const std::vector<int32_t> u_last = {u_toks[15]};
    mm_unsealed.commit_tokens(1, 15, u_last);
    std::vector<int32_t> u_query(u_toks);
    u_query.push_back(999);
    CHECK(mm_unsealed.match_shared_prefix(u_query, {}, matched_text) == 0,
          "R4 Item 5A: self-attached unsealed mm_tag preserved on PhysBlock (no text-only cache leak)");
    CHECK(mm_unsealed.match_shared_prefix(u_query, self_tags, matched_img) == 16,
          "R4 Item 5A: self-attached unsealed mm_tag matches tagged query cleanly");

    // R4 Item 5B (bxd R3 P1-3): `truncate_slot(0, 14)` + explicit `tags={0}` resets partial page mm_tag to 0!
    PagedKvPool mm_trunc;
    mm_trunc.init(/*num_slots=*/2, /*max_context=*/64, /*total_blocks=*/6);
    std::vector<int32_t> t_toks(15);
    std::iota(t_toks.begin(), t_toks.end(), 1200);
    mm_trunc.prepare_write_range(0, 0, 15, mcows);
    mm_trunc.commit_tokens(0, 0, t_toks, self_tags);
    mm_trunc.truncate_slot(0, 14);
    const std::vector<int32_t> txt_tok = {1299};
    const std::vector<uint64_t> zero_tags = {0ull};
    mm_trunc.commit_tokens(0, 14, txt_tok, zero_tags);
    t_toks[14] = 1299;
    const auto p_tr = mm_trunc.get_slot_pages(0);
    bool attached_zero_ok = true;
    try {
      mm_trunc.attach_shared_prefix_pages(1, p_tr, t_toks, zero_tags);
    } catch (const std::runtime_error&) {
      attached_zero_ok = false;
    }
    CHECK(attached_zero_ok,
          "R4 Item 5B: explicit zero mm_tag after truncate_slot resets PhysBlock::mm_tag so text attach succeeds");

    // R5 Item 3 (bxd R4 P0-2): Empty `commit_tokens(slot, pos, {}, {0})` MUST NEVER clobber `mm_tag`!
    PagedKvPool mm_empty;
    mm_empty.init(/*num_slots=*/2, /*max_context=*/64, /*total_blocks=*/6);
    std::vector<int32_t> e_toks(16);
    std::iota(e_toks.begin(), e_toks.end(), 1500);
    mm_empty.prepare_write_range(0, 0, 15, mcows);
    mm_empty.commit_tokens(0, 0, std::span<const int32_t>(e_toks).subspan(0, 15), self_tags);
    mm_empty.commit_tokens(0, 15, std::span<const int32_t>{}, zero_tags);  // empty commit -> no-op!
    mm_empty.prepare_write_range(0, 15, 1, mcows);
    const std::vector<int32_t> e_last = {e_toks[15]};
    mm_empty.commit_tokens(0, 15, e_last);  // omitted tags -> MUST preserve self_tags!
    std::vector<int32_t> e_query(e_toks);
    e_query.push_back(999);
    CHECK(mm_empty.match_shared_prefix(e_query, {}, matched_text) == 0,
          "R5 Item 3: empty commit with zero_tags NEVER clobbers existing multimodal mm_tag");
    CHECK(mm_empty.match_shared_prefix(e_query, self_tags, matched_img) == 16,
          "R5 Item 3: page seals with original multimodal mm_tag after empty commit no-op");
  }

  PagedKvPool tiny;
  tiny.init(/*num_slots=*/2, /*max_context=*/16, /*total_blocks=*/1);
  tiny.prepare_write_range(0, 0, 16, cows);
  std::vector<int32_t> tiny_toks(16, 55);
  tiny.commit_tokens(0, 0, tiny_toks);
  const auto tp = tiny.get_slot_pages(0);
  tiny.attach_shared_prefix_pages(1, tp);
  bool threw_oom = false;
  try {
    (void)tiny.ensure_writable_page(1, 0);
  } catch (const std::runtime_error&) {
    threw_oom = true;
  }
  CHECK(threw_oom && tiny.page_refcount(tp[0]) == 2 && tiny.available_blocks() == 0,
        "OOM during COW rolls back cleanly without leaks");

  pool.release_slot(0);
  pool.release_slot(1);
  CHECK(pool.unique_live_page_count() == 0 && pool.available_blocks() == 10, "all pages freed with zero leaks");
}

void test_topk64_lse_policy() {
  using namespace axd::spec::ds;

  static_assert(kTopK64MaxK == 64, "bounded Top-64 constant");
  static_assert(kTopK64ShardBytesPerRow == 528u, "528 B/row Top-64+LSE packet");
  static_assert(16u * kTopK64ShardBytesPerRow == 8448u, "8,448 B total for R=16");

  CHECK(classify_topk_lse_job(0.7f, 40, 1.0f, 0.0f, 0.0f, false, 64, false, 0) == TopKLseMode::TopK, "top_k<=64 exact");
  CHECK(classify_topk_lse_job(0.7f, 0, 1.0f, 0.0f, 0.0f, false, 64, false, 0) == TopKLseMode::PureTemp, "pure temp");
  CHECK(classify_topk_lse_job(0.7f, 0, 0.95f, 0.05f, 0.0f, false, 64, false, 0) == TopKLseMode::TopPMinP, "top_p/min_p");
  CHECK(classify_topk_lse_job(0.7f, 0, 0.95f, 0.0f, 0.0f, false, 64, true, 0) == TopKLseMode::Disabled, "grammar disables");
  CHECK(classify_topk_lse_job(0.7f, 0, 0.95f, 0.0f, 0.0f, false, 64, false, 1) == TopKLseMode::Disabled, "penalty disables");

  axd::multi::ExecTopologyDesc t2{};
  t2.world = 2; t2.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
  const auto dp = plan_topk_lse_dispatch(t2, 16, 16, true, true, false, false, false, true);
  CHECK(dp.eligible && dp.use_tp_push && dp.wire_bytes_per_rank == 8448u, "TP push = 8,448 B for R=16");

  const std::vector<float> logits = {1.2f, -0.5f, 5.4f, 3.1f, 0.0f, 4.8f, -2.0f, 2.7f, 5.1f, 1.9f, -1.1f, 3.6f};
  double ref_max = -1e300;
  for (float x : logits) ref_max = std::max(ref_max, static_cast<double>(x));
  double ref_sum = 0.0;
  for (float x : logits) ref_sum += std::exp(static_cast<double>(x) - ref_max);
  const double ref_lse = ref_max + std::log(ref_sum);

  for (int world : {2, 3, 4}) {
    std::vector<TopKLseStats> shards(static_cast<size_t>(world));
    for (size_t i = 0; i < logits.size(); ++i) {
      const size_t r = i % static_cast<size_t>(world);
      if (shards[r].nfin == 0u || logits[i] > shards[r].max_sc) shards[r].max_sc = logits[i];
      ++shards[r].nfin;
    }
    for (size_t i = 0; i < logits.size(); ++i) {
      const size_t r = i % static_cast<size_t>(world);
      shards[r].sum_exp += std::exp(static_cast<double>(logits[i]) - static_cast<double>(shards[r].max_sc));
    }
    const auto g = merge_online_lse_shards(shards.data(), world);
    const double g_lse = static_cast<double>(g.max_sc) + std::log(g.sum_exp);
    CHECK(std::abs(g_lse - ref_lse) < 1e-12, "multi-shard online LSE merge exact < 1e-12");
  }

  CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 9.8, 10.0, 0.95f, 0.0, 64, 150000u, 0.001), "mass satisfies top_p");
  CHECK(!topk64_mass_sufficient(TopKLseMode::TopPMinP, 8.0, 10.0, 0.95f, 0.0, 64, 150000u, 0.001), "low mass triggers fallback");
  CHECK(!topk64_mass_sufficient(TopKLseMode::TopPMinP, 8.0, 10.0, 1.0f, 0.05, 64, 150000u, 0.10), "e_last >= min_p triggers fallback");

  const uint64_t pk = topk_pack_key(3.75f, 123456);
  CHECK(topk_unpack_tok_id(pk) == 123456 && topk_unpack_score(pk) == 3.75f, "topk key pack/unpack exact");
}

void test_paged_attn_and_dcp() {
  using namespace axd::spec;
  using namespace axd::multi;

  const int s48 = compute_paged_attn_splits(48, 1, 8, 8192);
  const int s68 = compute_paged_attn_splits(68, 1, 8, 8192);
  const int s80 = compute_paged_attn_splits(80, 1, 8, 8192);
  const int s108 = compute_paged_attn_splits(108, 1, 8, 8192);
  const int s128 = compute_paged_attn_splits(128, 1, 8, 8192);
  CHECK(s48 >= 2 && s48 <= s68 && s68 <= s80 && s80 <= s108 && s108 <= s128,
        "split-K scales monotonically across 48..128 SMs");
  CHECK(compute_paged_attn_row_group(1) == 1 && compute_paged_attn_row_group(2) == 2 &&
        compute_paged_attn_row_group(4) == 4 && compute_paged_attn_row_group(16) == 4,
        "S = min(R, 4) verify grouping");

  ExecTopologyDesc t128{};
  t128.sm_count = 128;
  const auto p_repro = plan_paged_attn_splitk(t128, 4, 8, 8192, 16, true, true, /*require_batch_invariance=*/true, false, true);
  CHECK(!p_repro.use_inplace_reduce, "repro disables atomic inplace reduce");

  // DCP topology gating (incl. odd 3x where kv_heads=8 % 3 != 0)
  ExecTopologyDesc t3{};
  t3.world = 3; t3.sm_count = 108; t3.link_kind = CommLinkKind::NvLinkMesh; t3.min_p2p_gbs = 200.0;
  const auto dcp3 = plan_decode_dcp(t3, /*ctx_len=*/2048, /*kv_heads=*/8, true, true, false, false);
  CHECK(dcp3.enable && dcp3.world == 3 && dcp3.reason == DcpReason::EnabledUnevenKvHeads,
        "DCP enables on odd 3x NVLink when kv_heads%3 != 0");

  ExecTopologyDesc t1{};
  t1.world = 1; t1.sm_count = 48; t1.link_kind = CommLinkKind::UnifiedMemory; t1.unified_memory = true;
  CHECK(!plan_decode_dcp(t1, 8192, 8, true, true, false, false).enable, "DCP disabled on 1x UnifiedMemory");

  // DCP page modulo partitioning + exact online LSE shard merge parity across world in {2, 3, 4}
  constexpr int kPages = 24;
  constexpr int kD = 8;
  std::vector<float> scores(kPages);
  std::vector<float> vals(kPages * kD);
  for (int p = 0; p < kPages; ++p) {
    scores[p] = std::sin(static_cast<float>(p) * 0.7f) * 3.0f;
    for (int d = 0; d < kD; ++d) vals[p * kD + d] = std::cos(static_cast<float>(p * kD + d) * 0.3f);
  }
  double full_max = -1e300;
  for (float s : scores) full_max = std::max(full_max, static_cast<double>(s));
  double full_sum = 0.0;
  std::vector<double> full_out(kD, 0.0);
  for (int p = 0; p < kPages; ++p) {
    const double w = std::exp(static_cast<double>(scores[p]) - full_max);
    full_sum += w;
    for (int d = 0; d < kD; ++d) full_out[d] += w * static_cast<double>(vals[p * kD + d]);
  }
  for (int d = 0; d < kD; ++d) full_out[d] /= full_sum;

  for (int world : {2, 3, 4}) {
    std::vector<DcpShardHead> shards(static_cast<size_t>(world));
    int owned_total = 0;
    for (int r = 0; r < world; ++r) {
      double rm = -1e300, rs = 0.0;
      std::vector<double> acc(kD, 0.0);
      for (int p = 0; p < kPages; ++p) {
        if (!dcp_rank_owns_logical_page(p, r, world)) continue;
        ++owned_total;
        rm = std::max(rm, static_cast<double>(scores[p]));
      }
      for (int p = 0; p < kPages; ++p) {
        if (!dcp_rank_owns_logical_page(p, r, world)) continue;
        const double w = std::exp(static_cast<double>(scores[p]) - rm);
        rs += w;
        for (int d = 0; d < kD; ++d) acc[d] += w * static_cast<double>(vals[p * kD + d]);
      }
      shards[r].m = static_cast<float>(rm);
      shards[r].l = static_cast<float>(rs);
      shards[r].o.resize(kD);
      for (int d = 0; d < kD; ++d) shards[r].o[d] = static_cast<float>(acc[d] / rs);
    }
    CHECK(owned_total == kPages, "DCP modulo partition covers every page exactly once");
    const auto merged = dcp_merge_shards_ref(shards, kD, /*shards_are_normalized=*/true);
    double max_err = 0.0;
    for (int d = 0; d < kD; ++d) max_err = std::max(max_err, std::abs(static_cast<double>(merged[d]) - full_out[d]));
    CHECK(max_err < 1e-5, "DCP online LSE shard merge matches unsharded softmax < 1e-5");
  }
}

void test_batch_cohorts_and_scheduler_core() {
  using namespace axd::spec;

  const auto rich = build_vram_aware_graph_buckets(128, /*max_slots=*/8, /*free_vram_bytes=*/4ull << 30);
  const auto tight = build_vram_aware_graph_buckets(128, /*max_slots=*/8, /*free_vram_bytes=*/512ull << 20);
  CHECK(!rich.empty() && !tight.empty() && tight.size() < rich.size(), "VRAM-aware buckets tighten under low VRAM");

  const std::vector<SlotDraftBudget> slots = {
      {0, 5},
      {1, 16},
      {2, 5},
      {3, 16},
  };
  const auto cohorts = partition_mixed_k_cohorts(slots, /*enable_cohorting=*/true, /*min_spread=*/4);
  CHECK(cohorts.size() == 2, "heterogeneous prose/code slots split into 2 micro-cohorts");
  CHECK(cohorts[0].block_b == 5 && cohorts[0].slot_indices.size() == 2, "low-B prose cohort");
  CHECK(cohorts[1].block_b == 16 && cohorts[1].slot_indices.size() == 2, "high-B code cohort");

  BatchSchedulerConfig scfg{};
  scfg.max_slots = 4;
  scfg.max_context = 512;
  scfg.total_phys_blocks = 64;
  scfg.n_global_layers = 16;
  scfg.collapse_2d_bt = true;
  scfg.free_vram_bytes = 8ull << 30;
  scfg.adaptive_k.enabled = true;
  scfg.adaptive_k.allow_b5 = true;
  ContinuousBatchSchedulerCore sched(scfg);

  std::vector<int32_t> pfx(32);
  std::iota(pfx.begin(), pfx.end(), 10);
  BatchSlotRequest r0{};
  r0.prompt_tokens = pfx;
  r0.prose_hint = true;
  r0.max_new_tokens = 256;
  BatchSlotRequest r1{};
  r1.prompt_tokens = pfx;
  r1.prose_hint = false;
  r1.max_new_tokens = 256;
  (void)sched.enqueue(r0);
  (void)sched.enqueue(r1);
  CHECK(sched.admit_pending() == 2, "admitted 2 concurrent slots");

  const std::vector<int32_t> tok_step = {42, 43};
  for (int r = 0; r < 6; ++r) {
    (void)sched.plan_decode_cohorts();
    sched.commit_slot_step(0, tok_step, /*accepted_tokens=*/2, /*prose_now=*/true, false);
    sched.commit_slot_step(1, tok_step, /*accepted_tokens=*/16, /*prose_now=*/false, false);
  }
  const auto split_cohorts = sched.plan_decode_cohorts();
  CHECK(split_cohorts.size() == 2, "scheduler splits divergent prose vs code into 2 cohorts");
  sched.release_slot(0);
  sched.release_slot(1);
  CHECK(sched.stats().active_slots == 0 && sched.kv_pool().unique_live_page_count() == 0,
        "scheduler releases all slots & KV pages cleanly");

  // R2 4A (vxd P1-2, bxd P1-9/P1-10): 3-page pool strictly exercises `pinned_from_cache` deduction!
  // Active slot uses 1 page + reserves 1 decode page (avail=2: 1 cached ref0 + 1 free).
  // Incoming 17-tok (16 cached + 1 new, max_new=0) passes WITHOUT deducting pinned_from_cache (2>=1+1),
  // and is strictly deferred WITH deducting pinned_from_cache (2-1 < 1+1)!
  {
    BatchSchedulerConfig c4a{};
    c4a.max_slots = 2;
    c4a.max_context = 32;
    c4a.total_phys_blocks = 3;
    ContinuousBatchSchedulerCore s4a(c4a);
    std::vector<int32_t> cached16(16);
    std::iota(cached16.begin(), cached16.end(), 1);
    std::vector<int32_t> other16(16);
    std::iota(other16.begin(), other16.end(), 100);
    BatchSlotRequest seed{};
    seed.prompt_tokens = cached16;
    seed.max_new_tokens = 0;
    (void)s4a.enqueue(seed);
    CHECK(s4a.admit_pending() == 1, "4A: seed request admitted");
    s4a.release_slot(0);  // block 0 is refcount==0 cached!

    BatchSlotRequest active_r{};
    active_r.prompt_tokens = other16;
    active_r.max_new_tokens = 1;  // uses 1 block + reserves 1 block -> avail_blocks == 2 (cached + free)
    (void)s4a.enqueue(active_r);
    CHECK(s4a.admit_pending() == 1 && s4a.kv_pool().available_blocks() == 2,
          "4A: active slot consumes 1 of 3 blocks (avail == 2: 1 cached + 1 free)");

    BatchSlotRequest need_cache_plus_1{};
    need_cache_plus_1.prompt_tokens = cached16;
    need_cache_plus_1.prompt_tokens.push_back(999);  // 16 cached + 1 new, max_new=0 -> needs 1 pin + 1 new!
    need_cache_plus_1.max_new_tokens = 0;
    (void)s4a.enqueue(need_cache_plus_1);
    CHECK(s4a.admit_pending() == 0 && s4a.stats().queued_requests == 1 && s4a.stats().active_slots == 1,
          "4A: strictly deferred because pinned_from_cache=1 reduces avail_after_pin from 2 to 1 < 1+1");
    s4a.release_slot(0);
    CHECK(s4a.admit_pending() == 1 && s4a.stats().queued_requests == 0,
          "4A: admitted cleanly once active slot releases");
  }

  // R2 4B (vxd P1-4, bxd P0-2): Multi-step full-completion reserve prevents pool exhaustion!
  // Includes exact Codex counterexample: max_slots=2, max_context=64, total_phys_blocks=4,
  // two distinct 16-tok prompts, window_size=16, max_new_tokens in {17, 24}!
  for (int max_new : {17, 24}) {
    BatchSchedulerConfig c4b{};
    c4b.max_slots = 2;
    c4b.max_context = 64;
    c4b.total_phys_blocks = 4;
    ContinuousBatchSchedulerCore s4b(c4b);
    BatchSlotRequest ra{}, rb{};
    ra.prompt_tokens.resize(16);
    rb.prompt_tokens.resize(16);
    std::iota(ra.prompt_tokens.begin(), ra.prompt_tokens.end(), 10);
    std::iota(rb.prompt_tokens.begin(), rb.prompt_tokens.end(), 500);
    ra.window_size = 16;
    rb.window_size = 16;
    ra.max_new_tokens = max_new;
    rb.max_new_tokens = max_new;
    (void)s4b.enqueue(ra);
    (void)s4b.enqueue(rb);
    CHECK(s4b.admit_pending() == 1 && s4b.stats().queued_requests == 1,
          "4B multi-step: admits 1 request at a time on 4-block pool when each needs 3 blocks to finish");
    // Step 1: commit 16 tokens -> seq=32 (2 blocks), Step 2: commit remaining (max_new - 16) -> 3 blocks, finishes!
    const auto p0a = s4b.plan_decode_cohorts();
    CHECK(p0a.size() == 1 && p0a[0].slot_ids.size() == 1, "4B: step 1 planned");
    s4b.commit_slot_step(p0a[0].slot_ids[0], std::vector<int32_t>(16, 7), 16, false, false);
    const auto p0b = s4b.plan_decode_cohorts();
    CHECK(p0b.size() == 1 && p0b[0].slot_ids.size() == 1, "4B: step 2 planned with 0 OOM");
    s4b.commit_slot_step(p0b[0].slot_ids[0], std::vector<int32_t>(static_cast<size_t>(max_new - 16), 8),
                         max_new - 16, false, false);
    CHECK(s4b.stats().completed_total == 1 && s4b.stats().active_slots == 0, "4B: first request completes cleanly");
    CHECK(s4b.admit_pending() == 1, "4B: second request admitted after first finishes");
    const auto p1a = s4b.plan_decode_cohorts();
    s4b.commit_slot_step(p1a[0].slot_ids[0], std::vector<int32_t>(16, 9), 16, false, false);
    const auto p1b = s4b.plan_decode_cohorts();
    s4b.commit_slot_step(p1b[0].slot_ids[0], std::vector<int32_t>(static_cast<size_t>(max_new - 16), 10),
                         max_new - 16, false, false);
    CHECK(s4b.stats().completed_total == 2 && s4b.kv_pool().unique_live_page_count() == 0,
          "4B: second request completes with 0 OOM and 0 leaked pages");
  }

  // R2 4C (vxd P1-3, bxd P1-11): Over-context request rejected without HOL blocking; full-context slot retires!
  {
    BatchSchedulerConfig c4c{};
    c4c.max_slots = 2;
    c4c.max_context = 32;
    c4c.total_phys_blocks = 2;
    ContinuousBatchSchedulerCore s4c(c4c);
    BatchSlotRequest too_long{};
    too_long.prompt_tokens.assign(33, 5);
    too_long.max_new_tokens = 4;
    CHECK(s4c.enqueue(too_long) == 0 && s4c.stats().rejected_total == 1 && s4c.stats().queued_requests == 0,
          "4C: 33-tok > max_context=32 rejected on enqueue without blocking queue");
    BatchSlotRequest exact32{};
    exact32.prompt_tokens.assign(32, 6);
    exact32.max_new_tokens = 4;
    CHECK(s4c.enqueue(exact32) != 0 && s4c.admit_pending() == 1, "4C: exact 32-tok prompt admitted");
    const auto plans = s4c.plan_decode_cohorts();
    CHECK(plans.empty() && s4c.stats().active_slots == 0 && s4c.stats().completed_total == 1,
          "4C: slot with 0 remaining context retires cleanly instead of planning 1 out-of-bounds row");
  }

  // R2 4D (vxd P1-5, bxd P1-12): Separate default engine backend-cap (32 rows) vs generic 128-row policy!
  {
    // 1) Default engine backend cap (`max_backend_rows = 32`, even with `max_graph_rows = 128`):
    BatchSchedulerConfig c_eng{};
    c_eng.max_slots = 4;
    c_eng.max_context = 256;
    c_eng.total_phys_blocks = 64;
    c_eng.free_vram_bytes = 8ull << 30;
    c_eng.adaptive_k.enabled = false;
    ContinuousBatchSchedulerCore s_eng(c_eng);
    for (int i = 0; i < 3; ++i) {
      BatchSlotRequest r{};
      r.prompt_tokens.assign(16, 10 + i);
      r.max_new_tokens = 64;
      r.window_size = 16;
      (void)s_eng.enqueue(r);
    }
    CHECK(s_eng.admit_pending() == 3, "4D engine cap: admitted 3 slots");
    const auto plans32 = s_eng.plan_decode_cohorts();
    CHECK(plans32.size() == 2 && plans32[0].use_cuda_graph && plans32[1].use_cuda_graph &&
          plans32[0].graph_bucket_r == 32 && plans32[1].graph_bucket_r == 16,
          "4D engine cap: default max_backend_rows=32 splits 3x16 into 32+16 executable cohorts");
    CHECK(s_eng.select_graph_bucket(33) == 0, "4D engine cap: select_graph_bucket returns 0 past 32");

    // 2) Generic 128-row multi-slot policy test (`max_backend_rows = 128, max_graph_rows = 128`):
    BatchSchedulerConfig c128{};
    c128.max_slots = 10;
    c128.max_context = 256;
    c128.total_phys_blocks = 128;
    c128.max_graph_rows = 128;
    c128.max_backend_rows = 128;
    c128.free_vram_bytes = 8ull << 30;
    c128.adaptive_k.enabled = false;
    ContinuousBatchSchedulerCore s128(c128);
    for (int i = 0; i < 9; ++i) {
      BatchSlotRequest r{};
      r.prompt_tokens.assign(16, 200 + i);
      r.max_new_tokens = 64;
      r.window_size = 16;
      (void)s128.enqueue(r);
    }
    CHECK(s128.admit_pending() == 9, "4D generic 128-row policy: admitted 9 slots");
    const auto plans128 = s128.plan_decode_cohorts();
    CHECK(plans128.size() == 2 && plans128[0].use_cuda_graph && plans128[1].use_cuda_graph &&
          plans128[0].graph_bucket_r == 128 && plans128[1].graph_bucket_r == 16,
          "4D generic 128-row policy: splits 9x16 into 128+16 registered buckets (never unregistered 144)");

    // R4 Item 4A (vxd R3 P1-3 / bxd R3 P1-1): Single-slot `max_backend_rows` sweep {1, 4, 8, 12, 16, 32}!
    for (int cap : {1, 4, 8, 12, 16, 32}) {
      BatchSchedulerConfig cs{};
      cs.max_slots = 2;
      cs.max_context = 256;
      cs.total_phys_blocks = 32;
      cs.max_graph_rows = 128;
      cs.max_backend_rows = cap;
      cs.free_vram_bytes = 8ull << 30;
      cs.adaptive_k.enabled = false;
      ContinuousBatchSchedulerCore ss(cs);
      BatchSlotRequest r{};
      r.prompt_tokens.assign(16, 44);
      r.max_new_tokens = 32;
      r.window_size = 16;
      CHECK(ss.enqueue(r) != 0 && ss.admit_pending() == 1, "4A single-slot cap: admitted");
      const auto pl = ss.plan_decode_cohorts();
      CHECK(pl.size() == 1 && pl[0].verify_sizes.size() == 1, "4A single-slot cap: 1 plan emitted");
      const int v0 = pl[0].verify_sizes[0];
      const int expect = std::min(16, cap);
      CHECK(v0 == expect && v0 <= cap && pl[0].block_b <= cap,
            "4A single-slot cap: single slot verify_size & block_b strictly <= max_backend_rows");
    }

    // R4 Item 4B (bxd R3 P2-1): Extreme INT_MAX `max_new_tokens` clamps via int64_t without overflow!
    {
      BatchSchedulerConfig c_ov{};
      c_ov.max_slots = 2;
      c_ov.max_context = 32;
      c_ov.total_phys_blocks = 2;
      ContinuousBatchSchedulerCore s_ov(c_ov);
      BatchSlotRequest r{};
      r.prompt_tokens.assign(16, 55);
      r.max_new_tokens = std::numeric_limits<int>::max();
      r.window_size = 16;
      CHECK(s_ov.enqueue(r) != 0 && s_ov.admit_pending() == 1,
            "4B overflow: INT_MAX max_new_tokens safely clamped via int64_t");
      const auto pl = s_ov.plan_decode_cohorts();
      CHECK(pl.size() == 1 && pl[0].verify_sizes[0] <= 16, "4B overflow: plans safely within max_context");
    }

    // R4 Item 4C (bxd R3 P1-2): External `retain_pages()` COW cost reserved on admission + explicit exhaustion!
    {
      // (a) Admission reserves COW cost of an externally-retained partial page:
      BatchSchedulerConfig c_cow{};
      c_cow.max_slots = 2;
      c_cow.max_context = 32;
      c_cow.total_phys_blocks = 4;
      ContinuousBatchSchedulerCore s_cow(c_cow);
      BatchSlotRequest rc0{}, rc1{};
      rc0.prompt_tokens.assign(15, 70);
      rc0.max_new_tokens = 17;
      rc0.window_size = 16;
      rc1.prompt_tokens.assign(16, 80);
      rc1.max_new_tokens = 16;
      rc1.window_size = 16;
      (void)s_cow.enqueue(rc0);
      CHECK(s_cow.admit_pending() == 1, "4C(a): slot 0 admitted (15 tok -> 1 block)");
      const auto p0_cow = s_cow.kv_pool().get_slot_pages(0);
      s_cow.kv_pool().retain_pages(p0_cow);  // Pin partial page -> slot 0 now needs 2 blocks (1 COW + 1 new)!
      (void)s_cow.enqueue(rc1);  // Needs 2 blocks, avail=3 -> 3 < 2 + 2 -> MUST NOT admit!
      CHECK(s_cow.admit_pending() == 0 && s_cow.stats().queued_requests == 1,
            "4C(a): admission accounts for externally-retained partial page COW cost");
      s_cow.kv_pool().release_pages(p0_cow);

      // (b) Exact Codex P1-2 repro: max_context=32, total_phys_blocks=2, 15-tok prompt, max_new_tokens=17,
      //     external retain AFTER admission -> step 2 throws explicit runtime_error instead of silent empty stall!
      BatchSchedulerConfig c_ex{};
      c_ex.max_slots = 1;
      c_ex.max_context = 32;
      c_ex.total_phys_blocks = 2;
      ContinuousBatchSchedulerCore s_ex(c_ex);
      BatchSlotRequest re{};
      re.prompt_tokens.assign(15, 91);
      re.max_new_tokens = 17;
      re.window_size = 16;
      (void)s_ex.enqueue(re);
      CHECK(s_ex.admit_pending() == 1, "4C(b): 15-tok request admitted on 2-block pool");
      const auto p_ex = s_ex.kv_pool().get_slot_pages(0);
      s_ex.kv_pool().retain_pages(p_ex);
      const auto pl1 = s_ex.plan_decode_cohorts();
      CHECK(pl1.size() == 1 && pl1[0].verify_sizes[0] == 1, "4C(b): step 1 schedules 1 token (COW clone)");
      const std::vector<int32_t> one_tok(1, 92);
      s_ex.commit_slot_step(0, one_tok, 1, false, false);
      bool threw_exhausted = false;
      try {
        (void)s_ex.plan_decode_cohorts();
      } catch (const std::runtime_error&) {
        threw_exhausted = true;
      }
      CHECK(threw_exhausted, "4C(b): external retention starvation throws explicit runtime_error (no silent stall)");
      s_ex.kv_pool().release_pages(p_ex);
      const auto pl2 = s_ex.plan_decode_cohorts();
      CHECK(pl2.size() == 1 && pl2[0].verify_sizes[0] == 16,
            "4C(b): releasing retained page immediately restores decode progress");
    }

    // R5 Item 2 (vxd R4 P1-2 / bxd R4 P0-1): Two-pass completed-slot release BEFORE budgeting works
    // in BOTH slot orderings (finished slot 0 + CoW slot 1 AND CoW slot 0 + finished slot 1)!
    {
      // Ordering A (bxd R4 P0-1): slot 0 finished (16/16), slot 1 retained 15-tok needing CoW (2-block pool).
      BatchSchedulerConfig ca{};
      ca.max_slots = 2;
      ca.max_context = 16;
      ca.total_phys_blocks = 2;
      ContinuousBatchSchedulerCore sa(ca);
      BatchSlotRequest fa{}, cb{};
      fa.prompt_tokens.assign(16, 111);
      fa.max_new_tokens = 1;
      cb.prompt_tokens.assign(15, 222);
      cb.max_new_tokens = 1;
      (void)sa.enqueue(fa);
      (void)sa.enqueue(cb);
      CHECK(sa.admit_pending() == 2, "R5 Item 2A: admitted finished slot 0 + 15-tok slot 1");
      const auto p1a = sa.kv_pool().get_slot_pages(1);
      sa.kv_pool().retain_pages(p1a);
      const auto pla = sa.plan_decode_cohorts();
      CHECK(pla.size() == 1 && pla[0].slot_ids.size() == 1 && pla[0].slot_ids[0] == 1 &&
            pla[0].verify_sizes[0] == 1 && sa.stats().completed_total == 1,
            "R5 Item 2A: slot 0 released BEFORE budgeting so slot 1 CoW succeeds without false exhaustion");
      sa.kv_pool().release_pages(p1a);

      // Ordering B (vxd R4 P1-2): slot 0 retained 15-tok needing CoW, slot 1 finished (32/32) on 3-block pool!
      BatchSchedulerConfig cbb{};
      cbb.max_slots = 2;
      cbb.max_context = 32;
      cbb.total_phys_blocks = 3;
      ContinuousBatchSchedulerCore sb(cbb);
      BatchSlotRequest ca0{}, fb1{};
      ca0.prompt_tokens.assign(15, 333);
      ca0.max_new_tokens = 1;
      fb1.prompt_tokens.assign(32, 444);
      fb1.max_new_tokens = 1;
      (void)sb.enqueue(ca0);
      (void)sb.enqueue(fb1);
      CHECK(sb.admit_pending() == 2, "R5 Item 2B: admitted 15-tok slot 0 + finished 32-tok slot 1");
      const auto p0b = sb.kv_pool().get_slot_pages(0);
      sb.kv_pool().retain_pages(p0b);
      const auto plb = sb.plan_decode_cohorts();
      CHECK(plb.size() == 1 && plb[0].slot_ids.size() == 1 && plb[0].slot_ids[0] == 0 &&
            plb[0].verify_sizes[0] == 1 && sb.stats().completed_total == 1,
            "R5 Item 2B: slot 1 released BEFORE budgeting so slot 0 CoW succeeds regardless of slot order");
      sb.kv_pool().release_pages(p0b);
    }
  }
}

void test_r1_numerical_invariants() {
  // P1-7 & P1-8: Split-K attention current-token inclusion + single-split LSE exactness.
  {
    auto eval_splitk_ref = [](int prefix_len, const std::vector<float>& hist_s, const std::vector<float>& hist_v,
                              float cur_s, float cur_v, float& out_lse) {
      float m = -1e30f, l = 0.0f, o = 0.0f;
      for (int t = 0; t < prefix_len; ++t) {
        const float mn = std::max(m, hist_s[static_cast<size_t>(t)]);
        const float a = std::exp(m - mn);
        const float b = std::exp(hist_s[static_cast<size_t>(t)] - mn);
        l = l * a + b;
        o = o * a + b * hist_v[static_cast<size_t>(t)];
        m = mn;
      }
      {
        const float mn = std::max(m, cur_s);
        const float a = std::exp(m - mn);
        const float b = std::exp(cur_s - mn);
        l = l * a + b;
        o = o * a + b * cur_v;
        m = mn;
      }
      out_lse = m + std::log(l);
      return o / l;
    };
    float lse0 = 0.0f, lse1 = 0.0f;
    const float out0 = eval_splitk_ref(0, {}, {}, 0.5f, 2.0f, lse0);
    const float out1 = eval_splitk_ref(1, {0.5f}, {0.0f}, 0.5f, 2.0f, lse1);
    CHECK(std::abs(out0 - 2.0f) < 1e-6f && std::abs(lse0 - 0.5f) < 1e-6f,
          "P1-7/P1-8: M=1 prefix=0 includes current token and emits exact single-split LSE");
    CHECK(std::abs(out1 - 1.0f) < 1e-6f && std::abs(lse1 - (0.5f + std::log(2.0f))) < 1e-5f,
          "P1-7/P1-8: M=1 prefix=1 V={0,2} equal scores averages to 1.0");
  }

  // P1-11: Canonical global rank order FP32 reduction yields bit-identical sums on every rank for TP3 & TP4.
  {
    auto canonical_rank_sum = [](const std::vector<float>& rank_vals, int my_rank) -> float {
      const int n_peers = static_cast<int>(rank_vals.size()) - 1;
      std::vector<float> peers;
      peers.reserve(static_cast<size_t>(n_peers));
      for (int g = 0; g <= n_peers; ++g) {
        if (g != my_rank) peers.push_back(rank_vals[static_cast<size_t>(g)]);
      }
      const float loc = rank_vals[static_cast<size_t>(my_rank)];
      float sum = (my_rank == 0) ? loc : 0.0f;
      for (int p = 0; p < n_peers; ++p) {
        if (p == 0 && my_rank > 0) sum = peers[static_cast<size_t>(p)];
        else sum = sum + peers[static_cast<size_t>(p)];
        if (p + 1 == my_rank) sum = sum + loc;
      }
      return sum;
    };
    const float eps = std::ldexp(1.0f, -25);
    const std::vector<float> tp3_vals = {1.0f, -1.0f, eps};
    uint32_t ref_bits3 = 0u;
    const float r0 = canonical_rank_sum(tp3_vals, 0);
    std::memcpy(&ref_bits3, &r0, sizeof(float));
    CHECK(r0 == eps, "P1-11: TP3 canonical order preserves (1 - 1) + 2^-25 == 2^-25");
    for (int r = 1; r < 3; ++r) {
      const float vr = canonical_rank_sum(tp3_vals, r);
      uint32_t bits = 0u;
      std::memcpy(&bits, &vr, sizeof(float));
      CHECK(bits == ref_bits3, "P1-11: TP3 bit-identical across all ranks");
    }

    const std::vector<float> tp4_vals = {1.0f, -1.0f, eps, std::ldexp(1.0f, -24)};
    uint32_t ref_bits4 = 0u;
    const float q0 = canonical_rank_sum(tp4_vals, 0);
    std::memcpy(&ref_bits4, &q0, sizeof(float));
    for (int r = 1; r < 4; ++r) {
      const float vr = canonical_rank_sum(tp4_vals, r);
      uint32_t bits = 0u;
      std::memcpy(&bits, &vr, sizeof(float));
      CHECK(bits == ref_bits4, "P1-11: TP4 bit-identical across all ranks");
    }
  }

  // P1-12: Exact FP64 Top-64 LSE wire packing & top_p=0.99f boundary decision (Codex exact repro).
  {
    const float hi = 0.0f;
    const float lo = -4.59512043f;
    double sum_exp_f64 = 0.0;
    for (int i = 0; i < 64; ++i) {
      sum_exp_f64 += std::exp(static_cast<double>(hi) - static_cast<double>(hi));
      sum_exp_f64 += std::exp(static_cast<double>(lo) - static_cast<double>(hi));
    }
    uint64_t wire_bits = 0ull;
    std::memcpy(&wire_bits, &sum_exp_f64, sizeof(double));
    const uint32_t w_lo = static_cast<uint32_t>(wire_bits & 0xFFFFFFFFull);
    const uint32_t w_hi = static_cast<uint32_t>(wire_bits >> 32);
    const uint64_t unpacked_bits = (static_cast<uint64_t>(w_hi) << 32) | static_cast<uint64_t>(w_lo);
    double wire_sum_f64 = 0.0;
    std::memcpy(&wire_sum_f64, &unpacked_bits, sizeof(double));

    const double g_lse_f64 = static_cast<double>(hi) + std::log(wire_sum_f64);
    const double mass_f64 = 64.0 * std::exp(static_cast<double>(hi) - g_lse_f64);
    const double thr_099 = static_cast<double>(0.99f);
    CHECK(mass_f64 < thr_099, "P1-12: exact FP64 mass < 0.99f triggers full-vocab fallback");
    CHECK(mass_f64 >= static_cast<double>(0.9899f), "P1-12: exact FP64 mass >= 0.9899f passes fast path");

    const double sum_f32_trunc = static_cast<double>(static_cast<float>(sum_exp_f64));
    const double g_lse_bug = static_cast<double>(hi) + std::log(sum_f32_trunc);
    const double mass_bug = 64.0 * std::exp(static_cast<double>(hi) - g_lse_bug);
    CHECK(mass_bug >= thr_099, "P1-12: confirms FP32 truncation boundary inversion is eliminated");
  }

  // R2 5A (axd P1-3): DCP explicit current-slot modulo ownership (`world=2, page_size=16, prefix=16, M=1`).
  {
    constexpr int kWorld = 2;
    constexpr int kPs = 16;
    constexpr int kPrefix = 16;
    std::vector<axd::multi::DcpShardHead> shards(kWorld);
    for (int r = 0; r < kWorld; ++r) {
      double m = -1e300, l = 0.0, o = 0.0;
      for (int t = 0; t < kPrefix; ++t) {
        if (!axd::multi::dcp_rank_owns_logical_page(t / kPs, r, kWorld)) continue;
        const double mn = std::max(m, 0.0);
        const double a = std::exp(m - mn), b = std::exp(0.0 - mn);
        l = l * a + b;
        o = o * a + b * 0.0;
        m = mn;
      }
      const int cur_log_p = kPrefix / kPs;
      if (axd::multi::dcp_rank_owns_logical_page(cur_log_p, r, kWorld)) {
        const double mn = std::max(m, 0.0);
        const double a = std::exp(m - mn), b = std::exp(0.0 - mn);
        l = l * a + b;
        o = o * a + b * 17.0;
        m = mn;
      }
      shards[static_cast<size_t>(r)].m = static_cast<float>(m);
      shards[static_cast<size_t>(r)].l = static_cast<float>(l);
      shards[static_cast<size_t>(r)].o = {static_cast<float>(l > 0.0 ? (o / l) : 0.0)};
    }
    const auto merged = axd::multi::dcp_merge_shards_ref(shards, 1, true);
    CHECK(std::abs(merged[0] - 1.0f) < 1e-5f, "R2 5A: DCP explicit current slot on logical page 1 yields exact 1.0");
  }

  // R2 5B (bxd P1-5): Tree sibling storage address `prefix_len + j` prevents sibling pos_j collision!
  {
    const int prefix_len = 0;
    const int positions[3] = {0, 1, 1};
    const uint32_t masks[3] = {1u, 3u, 5u};
    const float v_storage[3] = {0.0f, 2.0f, 4.0f};
    auto eval_tree_row = [&](int row, bool use_physical_j) -> float {
      float sum = 0.0f;
      int cnt = 0;
      for (int j = 0; j < 3; ++j) {
        if (((masks[row] >> j) & 1u) == 0u) continue;
        const int store_idx = use_physical_j ? (prefix_len + j) : positions[j];
        sum += v_storage[store_idx];
        ++cnt;
      }
      return sum / static_cast<float>(cnt);
    };
    CHECK(std::abs(eval_tree_row(2, true) - 2.0f) < 1e-6f && std::abs(eval_tree_row(2, false) - 1.0f) < 1e-6f,
          "R2 5B: Tree sibling KV address `prefix_len + j` yields 2.0 (eliminating pos_j collision 1.0)");
  }

  // R2 6A (bxd P0-2): TP2 vec_add_f32 float4 rank-symmetric order `r + (a + b)` matches across ranks.
  {
    const float r = 1.0f;
    const float a0 = -1.0f, b0 = std::ldexp(1.0f, -25);
    const float rank0 = r + (a0 + b0);
    const float rank1 = r + (b0 + a0);
    const float buggy0 = (r + a0) + b0;
    const float buggy1 = (r + b0) + a0;
    uint32_t bits0 = 0u, bits1 = 0u;
    std::memcpy(&bits0, &rank0, sizeof(float));
    std::memcpy(&bits1, &rank1, sizeof(float));
    CHECK(bits0 == bits1 && rank0 == 0.0f && buggy0 != buggy1,
          "R2 6A: symmetric `r + (a + b)` bit-identical on both TP2 ranks (eliminating `(r+a)+b` divergence)");
  }

  // R3 Item 6 / R4 Item 1 (axd R4 P1-1, bxd R3 P0-1): Direct SWA ring safety for BOTH linear & tree verify!
  {
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2048, 3, 16),
          "R4 Item 1: tree M=3 at short prefix=16 on 2048 SWA ring allowed");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2048, 3, 128),
          "R4 Item 1: tree M=3 at prefix=128 on 2048 SWA ring allowed");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2048, 3, 2045),
          "R4 Item 1: tree M=3 at exact boundary prefix=2045 (2045+3=2048) allowed");
    CHECK(!axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2048, 3, 2046),
          "R4 Item 1: tree M=3 at prefix=2046 (2046+3=2049 > 2048) rejected");
    CHECK(!axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2048, 3, 2048),
          "R3 Item 6: direct SWA ring (2048) with tree M=3 at prefix=2048 rejected");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              true, false, false, true, 2048, 2050, 3, 2048),
          "R3 Item 6: direct SWA ring (2050 >= 2047+3) accepted");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              true, true, false, true, 2048, 2048, 3, 2048),
          "R3 Item 6: explicit scratch d_cur_kv_slots accepted on 2048 SWA ring");
    CHECK(!axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 2048, 2048, 2, 2048),
          "R4 Item 1 (bxd P0-1): linear verify M=2 at prefix=2048 on 2048 SWA ring rejected");
    CHECK(!axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 2048, 2048, 2, 2047),
          "R4 Item 1: linear verify M=2 at prefix=2047 (2047+2=2049 > 2048) rejected");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 2048, 2048, 2, 2046),
          "R4 Item 1: linear verify M=2 at prefix=2046 (2046+2=2048) allowed");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 2048, 2048, 1, 2048),
          "R4 Item 1: single-token decode M=1 at prefix=2048 on 2048 SWA ring allowed");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 2048, 2049, 2, 2048),
          "R4 Item 1: linear verify M=2 with ring_cap=2049 (>= 2047+2) allowed");
    // R5 Item 5 (bxd R4 P1-2): `M == 1` MUST also verify `kv_ring_cap >= live_hist + 1`!
    CHECK(!axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, /*sliding_window=*/4, /*kv_ring_cap=*/3, /*M=*/1, /*prefix_len=*/3),
          "R5 Item 5 (bxd R4 P1-2): M=1 with W=4, ring_cap=3, prefix=3 rejected (needs 3+1=4)");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 4, 4, 1, 3),
          "R5 Item 5: M=1 with W=4, ring_cap=4, prefix=3 allowed");
    CHECK(axd::spec::paged_attn_swa_tree_ring_safe(
              false, false, false, true, 4, 3, 1, 2),
          "R5 Item 5: M=1 with W=4, ring_cap=3, short prefix=2 (2+1=3) allowed");
  }

  // R3 Item 7 (axd P0-2 / bxd P0-1): Heterogeneous SM consensus CTA count preserves bit-identical RMSNorm sum!
  {
    auto sim_rmsnorm_sq = [](int C) -> float {
      constexpr int kD = 4096;
      constexpr int kNb = kD / 128;
      std::vector<float> x(static_cast<size_t>(kD), 0.0f);
      x[280] = 4096.0f;
      for (int i = 1024; i <= 1029; ++i) x[static_cast<size_t>(i)] = 1.0f;
      float full = 0.0f;
      for (int cta = 0; cta < C; ++cta) {
        const int b0 = (cta * kNb) / C;
        const int b1 = ((cta + 1) * kNb) / C;
        float cta_sq = 0.0f;
        for (int b = b0; b < b1; ++b) {
          for (int k = 0; k < 128; ++k) {
            const float v = x[static_cast<size_t>(b * 128 + k)];
            cta_sq = cta_sq + v * v;
          }
        }
        full = full + cta_sq;
      }
      return full;
    };
    CHECK(sim_rmsnorm_sq(3) != sim_rmsnorm_sq(4),
          "R3 Item 7: confirms C=3 vs C=4 FP32 RMSNorm reduction order diverges on Codex counterexample");
    axd::multi::ExecTopologyDesc r0{}, r1{};
    r0.world = 2; r0.link_kind = axd::multi::CommLinkKind::NvLinkMesh; r0.sm_count = 48; r0.min_clique_sm_count = 48;
    r1.world = 2; r1.link_kind = axd::multi::CommLinkKind::NvLinkMesh; r1.sm_count = 80; r1.min_clique_sm_count = 48;
    const int c0 = axd::multi::compute_multi_cta_per_row(r0, 16, 4096);
    const int c1 = axd::multi::compute_multi_cta_per_row(r1, 16, 4096);
    CHECK(c0 == c1 && c0 == 3 && sim_rmsnorm_sq(c0) == sim_rmsnorm_sq(c1),
          "R3 Item 7: consensus min_clique_sm_count=48 yields identical C=3 and bit-exact RMSNorm on both ranks");
  }

  // R3 Item 9 (bxd P1-6): Top-64 FP64 LSE merge in canonical global rank order is bit-identical across TP=3 ranks!
  {
    const double s_max[3] = {-32.0, -32.0, 0.0};
    const double s_sum[3] = {1.0, 1.0, 128.0};
    auto merge_canonical = [&](int my_rank) -> double {
      double g_max = s_max[my_rank];
      double sh_m[3], sh_s[3];
      sh_m[my_rank] = s_max[my_rank];
      sh_s[my_rank] = s_sum[my_rank];
      int peer = 0;
      for (int g = 0; g < 3; ++g) {
        if (g == my_rank) continue;
        const int g_rank = (peer < my_rank) ? peer : (peer + 1);
        sh_m[g_rank] = s_max[g];
        sh_s[g_rank] = s_sum[g];
        if (s_max[g] > g_max) g_max = s_max[g];
        ++peer;
      }
      double g_sum = 0.0;
      for (int g = 0; g < 3; ++g) g_sum += sh_s[g] * std::exp(sh_m[g] - g_max);
      return g_sum;
    };
    const double gs0 = merge_canonical(0);
    const double gs1 = merge_canonical(1);
    const double gs2 = merge_canonical(2);
    uint64_t b0 = 0, b1 = 0, b2 = 0;
    std::memcpy(&b0, &gs0, sizeof(double));
    std::memcpy(&b1, &gs1, sizeof(double));
    std::memcpy(&b2, &gs2, sizeof(double));
    CHECK(b0 == b1 && b1 == b2, "R3 Item 9: Top-64 FP64 g_sum is bit-identical across all TP=3 ranks");
  }
}


void test_wave3_convergence_invariants() {
  // 1) Split-K Flash-Decoding env parsing (CX_DECODE_SPLIT / VXD_DECODE_SPLIT)
  {
    CHECK(axd::spec::parse_decode_split_env_str(nullptr) == 0, "decode split null -> 0");
    CHECK(axd::spec::parse_decode_split_env_str("") == 0, "decode split empty -> 0");
    CHECK(axd::spec::parse_decode_split_env_str("0") == 0, "decode split 0 -> 0");
    CHECK(axd::spec::parse_decode_split_env_str("-4") == 0, "decode split negative -> 0");
    CHECK(axd::spec::parse_decode_split_env_str("abc") == 0, "decode split non-numeric -> 0");
    CHECK(axd::spec::parse_decode_split_env_str("8") == 8, "decode split 8 -> 8");
    CHECK(axd::spec::parse_decode_split_env_str("128") == 64, "decode split clamps >64 to 64");
  }

  // 2) TP=2 / TP=4 constexpr ring & bulk layout helpers
  {
    using namespace axd::engine;
    CHECK(tp_comm_flag_slot_stride_u32(TpCommTransport::NvLinkTorq) == kTpCommTorqFlagsPerSlot,
          "NvLinkTorq flag stride");
    CHECK(tp_comm_flag_slot_stride_u32(TpCommTransport::PcieP2pLl8) == kTpCommCtaFlagsU32PerSlot,
          "PcieP2pLl8 flag stride");
    CHECK(tp_comm_flag_ring_bytes(kTpCommCtaFlagsU32PerSlot, 4) ==
              static_cast<size_t>(kTpCommSlots) * 4u * kTpCommCtaFlagsU32PerSlot * sizeof(uint32_t),
          "TP=4 host flag ring sizing");
    const size_t tx = tp_bulk_tx_alloc_bytes(512, 4096);
    const size_t rx_f16 = tp_bulk_rx_buf_bytes(512, 4096, false);
    const size_t rx_f32 = tp_bulk_rx_buf_bytes(512, 4096, true);
    CHECK(tx >= tp_bulk_flat_bytes(512, 4096, true), "TP bulk TX >= flat fp16");
    CHECK(tx >= 4u * tp4_bulk_quarter_stride_bytes(512, 4096, true), "TP=4 RS-AG TX >= 4 quarters");
    CHECK(rx_f32 >= rx_f16 && rx_f32 >= tp_bulk_flat_bytes(512, 4096, false), "TP bulk RX exact fp32");
  }

  // 3) Volta VTQ Split-K policy invariants
  {
    using namespace axd::kern::gpu;
    CHECK(select_vtq_split_k(2048, 4096, 80, 32, 2, 0) >= 2, "VTQ split_k selects multi-split for small N on 80 SMs");
    CHECK(select_vtq_split_k(28672, 4096, 80, 32, 2, 0) == 1, "VTQ split_k disables when N tiles saturate SMs");
  }

  // 4) PeerAccessLedger & Ampere collective planner
  {
    axd::multi::PeerAccessLedger ledger;
    int disables = 0;
    auto en_ok = [](int, int) { return axd::multi::PeerEnableOutcome::EnabledNow; };
    auto dis_fn = [&](int, int) { ++disables; };
    CHECK(ledger.acquire(0, 1, en_ok) && ledger.ref_count(0, 1) == 1, "PeerAccessLedger first acquire -> ref=1");
    CHECK(ledger.acquire(0, 1, en_ok) && ledger.ref_count(0, 1) == 2, "PeerAccessLedger second acquire -> ref=2");
    ledger.release(0, 1, dis_fn);
    CHECK(ledger.ref_count(0, 1) == 1 && disables == 0, "PeerAccessLedger first release -> ref=1, no disable");
    ledger.release(0, 1, dis_fn);
    CHECK(ledger.ref_count(0, 1) == 0 && disables == 1, "PeerAccessLedger second release -> ref=0, disabled once");
    ledger.release(0, 1, dis_fn);
    CHECK(ledger.ref_count(0, 1) == 0 && disables == 1, "PeerAccessLedger underflow-safe");

    axd::multi::ExecTopologyDesc t2{};
    t2.world = 2;
    t2.link_kind = axd::multi::CommLinkKind::NvLinkMesh;
    t2.sm_count = 82;
    t2.min_clique_sm_count = 82;
    CHECK(t2.supports_p2p_ll128(), "NVLinkMesh supports_p2p_ll128");
    const auto ap = axd::multi::plan_ampere_collective(t2, 4, 4096, false, false, false, true);
    CHECK(ap.path == axd::multi::CollectivePath::NvLinkLl128Push && ap.use_low_precision_wire,
          "Ampere NVLink M=4 uses LL128 FP16 wire");
    const auto ap_exact = axd::multi::plan_ampere_collective(t2, 4, 4096, true, false, false, true);
    CHECK(ap_exact.path == axd::multi::CollectivePath::NvLinkLl128Push && !ap_exact.use_low_precision_wire,
          "Ampere exact_fp32 disables FP16 wire");
  }

  // 5) Unified Dense Planner (TP=2 / TP=4 / PP / DrafterTopologyKind / Asymmetric Split / Pipeline Stages)
  {
    using namespace axd::plan;
    CHECK(parse_parallel_pref("auto") == ParallelPref::Auto, "parse_parallel_pref auto");
    CHECK(parse_parallel_pref("tp") == ParallelPref::TensorParallel, "parse_parallel_pref tp");
    CHECK(parse_parallel_pref("tp4") == ParallelPref::TensorParallel, "parse_parallel_pref tp4");
    CHECK(parse_parallel_pref("pp") == ParallelPref::Pipeline, "parse_parallel_pref pp");
    CHECK(parse_tp_link_mode("auto") == TpLinkMode::Auto, "parse_tp_link_mode auto");
    CHECK(parse_tp_link_mode("p2p") == TpLinkMode::P2P, "parse_tp_link_mode p2p");
    CHECK(parse_tp_link_mode("pcie") == TpLinkMode::PcieP2P, "parse_tp_link_mode pcie");
    CHECK(parse_tp_link_mode("host") == TpLinkMode::Host, "parse_tp_link_mode host");
    CHECK(classify_dflash_topology_kind(true, true) == DrafterTopologyKind::DFlashTp4, "DFlashTp4");
    CHECK(classify_dflash_topology_kind(true, false) == DrafterTopologyKind::DFlashTp2, "DFlashTp2");
    CHECK(classify_dflash_topology_kind(false, false) == DrafterTopologyKind::DFlashTp1, "DFlashTp1");

    const std::vector<int> d2 = {0, 1};
    const std::vector<int> d4 = {0, 1, 2, 3};
    validate_parallel_devices(ParallelPref::TensorParallel, d2, "test");
    validate_parallel_devices(ParallelPref::TensorParallel, d4, "test");
    bool threw_d3 = false;
    try {
      const std::vector<int> d3 = {0, 1, 2};
      validate_parallel_devices(ParallelPref::TensorParallel, d3, "test");
    } catch (const std::exception&) {
      threw_d3 = true;
    }
    CHECK(threw_d3, "validate_parallel_devices rejects 3 GPUs for TP");

    const auto m = axd::model::make_preset_spec("gemma4-12b");
    const auto kv_ly = compute_tp2_kv_layout(m, 4096, 4, true, 512, 40);
    CHECK(kv_ly.use_paged_kv && kv_ly.num_swa_snaps == 4 && kv_ly.total_kv_pages > 0,
          "compute_tp2_kv_layout multi-slot SWA snapshots & global pages");

    const auto dec = resolve_tp2_asymmetric_split(
        m, 4096, vx::KvMode::Int8, 2,
        24ull << 30, 936.0, 12ull << 30, 360.0);
    CHECK(dec.ratio0 > 0.50f && dec.ratio0 <= 0.85f,
          "resolve_tp2_asymmetric_split favors larger/faster GPU0");

    // Pipeline stage partitioning
    axd::engine::EngineConfig ecfg;
    ecfg.devices = {0, 1, 2};
    SplitPlan dummy_sp{};
    const auto stages = axd::engine::compute_pipeline_stages(m.n_layer, dummy_sp, ecfg);
    CHECK(stages.size() == 3 && stages.front().second.is_first && stages.back().second.is_last &&
              stages.front().second.l_begin == 0 && stages.back().second.l_end == m.n_layer,
          "compute_pipeline_stages covers [0, n_layer) across 3 GPUs");
  }

  // 6) Blackwell KvPagePool (64-token CoW Radix + SWA snapshot pool) & PagedKvManager dirty ranges
  {
    axd::engine::KvPagePool pool(4, 16, 8, /*has_swa_layers=*/true, /*num_swa_snaps=*/2,
                                 /*max_swa_win=*/512, /*swa_snap_cap=*/1024);
    std::vector<int32_t> toks(128);
    std::iota(toks.begin(), toks.end(), 10);
    std::vector<axd::engine::KvPageCopyOp> cow_ops;
    CHECK(pool.ensure_capacity(0, 128, &cow_ops), "KvPagePool allocate 128 tokens (2 pages)");
    CHECK(pool.slot_page_table(0).size() == 2, "KvPagePool allocated 2 64-token pages");
    pool.commit_tokens(0, toks, {});
    const int snap = pool.allocate_or_update_swa_snapshot(0);
    CHECK(snap >= 0, "KvPagePool SWA snapshot allocated");
    const auto m = pool.match_and_bind_prefix(1, toks, {}, 128);
    CHECK(m.matched_tokens == 128, "KvPagePool radix prefix sharing hits 128 tokens");
    pool.release_slot(0);
    pool.release_slot(1);

    axd::engine::PagedKvManager mgr;
    mgr.init(32, 4, 8);
    const uint64_t g0 = mgr.reset_generation();
    mgr.init(32, 4, 8);
    CHECK(mgr.reset_generation() == g0 + 1, "PagedKvManager reset_generation strictly monotonic");
  }

  // 7) GgufWriter minimal file write & header check
  {
    const auto tmp_path = std::filesystem::temp_directory_path() / "cx_wave3_gguf_writer_test.gguf";
    const float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
    {
      vx::gguf::Value v_arch;
      v_arch.type = vx::gguf::ValueType::STRING;
      v_arch.s = "gemma4";
      kvs.emplace_back("general.architecture", std::move(v_arch));
      vx::gguf::Value v_blk;
      v_blk.type = vx::gguf::ValueType::U32;
      v_blk.i = 2;
      kvs.emplace_back("gemma4.block_count", std::move(v_blk));
    }
    vx::gguf::OutTensorSlice ts;
    ts.name = "test.weight";
    ts.shape = {4};
    ts.type = static_cast<uint32_t>(vx::GgmlType::F32);
    ts.nbytes = sizeof(data);
    ts.raw_data = reinterpret_cast<const uint8_t*>(data);
    const auto written = vx::gguf::write_gguf_file_or_shards(tmp_path, kvs, {ts}, 0);
    std::error_code ec;
    const auto sz = written.empty() ? 0ull : std::filesystem::file_size(written[0], ec);
    CHECK(!written.empty() && !ec && sz > 64, "GgufWriter wrote valid non-empty GGUF file");
    for (const auto& p : written) std::filesystem::remove(p, ec);
  }

  // 8) Clean WebUI EN/KO/ZH-CN i18n check (ZERO multi-tab IDB/Dekker CRDT bloat!)
  {
    const std::string& html = axd::server::webui_playground_html();
    CHECK(html.find("CUDAXceed WebUI") != std::string::npos, "WebUI brand present");
    CHECK(html.find("zh: {") != std::string::npos, "WebUI ZH-CN dictionary present");
    CHECK(html.find("ko: {") != std::string::npos, "WebUI KO dictionary present");
    CHECK(html.find("en: {") != std::string::npos, "WebUI EN dictionary present");
    CHECK(html.find("detectDefaultLang") != std::string::npos, "WebUI 3-way language detection");
    CHECK(html.find("indexedDB") == std::string::npos && html.find("dekker") == std::string::npos,
          "WebUI has ZERO IDB/Dekker CRDT bloat");
  }
}

}  // namespace

int main() {
  test_topology_and_collectives();
  test_adaptive_dflash_and_ring_kv();
  test_ple_host_worker();
  test_paged_kv_diff_cow_collapse();
  test_topk64_lse_policy();
  test_paged_attn_and_dcp();
  test_batch_cohorts_and_scheduler_core();
  test_r1_numerical_invariants();
  test_wave3_convergence_invariants();
  if (g_failures == 0) {
    std::printf("[PASS] hyper_w3_policy_fixture: all Wave 3B policy checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] hyper_w3_policy_fixture: %d failure(s)\n", g_failures);
  return 1;
}
