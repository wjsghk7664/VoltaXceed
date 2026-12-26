// tests/hetero_fixture.cpp
// Tier 1 Deterministic Heterogeneous Multi-GPU Verification Suite (Host + CUDA CI, zero GPU required).
//
// Validates:
//   1. Independent per-GPU `RankRoute` resolution across intra-architecture and cross-architecture mixes
//      (zero lowest-common-denominator downgrade; exact SMEM/cp.async/pack/wire safety).
//   2. Unified `PeerLinkPolicy` across same-arch NVLink, same-arch PCIe, cross-arch pairs, and same-device.
//   3. `AsymmetricExpertMap` strict bijection, popularity-aware hot-expert placement, and VRAM-capped water-filling.
//   4. Universal Dense heterogeneous `build_split_plan` (independent per-GPU VRAM budgets, VRAM x BW DP, `--gpu-share`).
//   5. MoE heterogeneous `split_plan` (Asymmetric TP+EP, Basalt-inspired `Primary + Peer` mode, Hybrid, CLI mode aliases).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "arch/rank_route.h"
#include "core/ggml_types.h"
#include "multi/asym_expert_map.h"
#include "multi/multi_engine.h"
#include "multi/peer_link_policy.h"
#include "multi/split_plan.h"
#if defined(CX_ENABLE_DENSE_MODELS)
#include "dense/model/dense_model.h"
#include "dense/plan/dense_planner.h"
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* label) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", label);
  }
}

vx::multi::PlanIn make_synth_moe_plan_in(int n_layers, uint64_t dense_per_l, uint64_t exp_per_l,
                                         const std::vector<vx::multi::CardIn>& cards,
                                         bool prefer_dflash2 = false) {
  vx::multi::PlanIn in{};
  in.k_heads = 16;
  in.v_heads = 32;
  in.q_heads = 16;
  in.kv_heads = 2;
  in.hc_count = 4;
  in.vocab = 248320;
  in.vd = 128;
  in.hd = 256;
  in.n_used = 8;
  in.head_bytes = 500'000'000ull;
  in.per_card_fixed = 1'800'000'000ull;
  in.kv_per_qsa_layer = 16'000'000ull;
  in.state_per_gdn_layer = 4'000'000ull;
  in.rows = 1;
  in.requests = 1;
  in.prefer_tp_for_dflash2 = prefer_dflash2;
  in.hit = {{0.0, 0.0}, {0.2, 0.68}, {0.4, 0.84}, {0.6, 0.93}, {0.8, 0.975}, {1.0, 1.0}};
  for (int l = 0; l < n_layers; ++l) {
    vx::multi::LayerIn li{};
    li.dense = dense_per_l;
    li.dense_sharded = (dense_per_l * 7) / 10;
    li.experts = exp_per_l;
    li.blob = exp_per_l / 256ull;
    li.qsa = (l % 4 == 3);
    in.layers.push_back(li);
  }
  in.cards = cards;
  return in;
}

vx::multi::CardIn make_card(int dev, const char* label, uint64_t vram_gb, int cc, double bw_gbs,
                            double speed, double link_gbs = 14.0, bool nvlink = false, double p2p_gbs = 0.0) {
  vx::multi::CardIn c{};
  c.device = dev;
  c.label = label;
  c.vram = vram_gb * 1'000'000'000ull;
  c.phys_vram = c.vram;
  c.arch_cc = cc;
  c.vram_bw_gbs = bw_gbs;
  c.speed = speed;
  c.link_gbs = link_gbs;
  c.nvlink = nvlink;
  c.p2p_bw_gbs = p2p_gbs;
  return c;
}

}  // namespace

int main() {
  using namespace vx::arch;
  using namespace vx::multi;

  // =========================================================================
  // 1) Independent Per-GPU RankRoute Resolution (Zero LCD Downgrade!)
  // =========================================================================
  {
    const RankRoute r5090 = resolve_rank_route(ModelFamily::Dense, 0, 0, 12, 0, 170, 0, 32ULL << 30, 1792.0, "RTX 5090");
    const RankRoute r3090 = resolve_rank_route(ModelFamily::Dense, 1, 1, 8, 6, 82, 0, 24ULL << 30, 936.0, "RTX 3090");
    const RankRoute rv100 = resolve_rank_route(ModelFamily::Dense, 2, 2, 7, 0, 80, 0, 16ULL << 30, 900.0, "Tesla V100");

    check(r5090.cp_async_stages == 3 && r5090.supports_bf16_wire && r5090.optin_smem_bytes == 101376,
          "T1.1: RTX 5090 sm_120 gets 3-stage cp.async, BF16 wire support, 99 KB opt-in SMEM");
    check(r3090.cp_async_stages == 2 && r3090.prefer_imma && r3090.supports_bf16_wire && r3090.optin_smem_bytes == 102400,
          "T1.2: RTX 3090 sm_86 gets 2-stage cp.async, IMMA, 100 KB opt-in SMEM");
    check(rv100.cp_async_stages == 0 && !rv100.supports_bf16_wire && rv100.optin_smem_bytes == 98304,
          "T1.3: V100 sm_70 gets 0-stage cp.async, no BF16 wire, 96 KB opt-in SMEM");
    if (is_pack_compiled("blackwell")) {
      check(std::strcmp(r5090.active_pack, "blackwell") == 0 && r5090.supports_nvfp4,
            "T1.4: RTX 5090 activates blackwell pack when compiled");
    }
    if (is_pack_compiled("ampere")) {
      check(std::strcmp(r3090.active_pack, "ampere") == 0,
            "T1.5: RTX 3090 activates ampere pack when compiled");
    }
    if (is_pack_compiled("volta")) {
      check(std::strcmp(rv100.active_pack, "volta") == 0 && rv100.supports_vtq_hmma,
            "T1.6: V100 activates volta pack when compiled");
    }

    const auto cs_3gen = summarize_cluster_routes({r5090, r3090, rv100});
    check(cs_3gen.is_heterogeneous_arch && cs_3gen.is_heterogeneous_vram && cs_3gen.is_heterogeneous_speed,
          "T1.7: 5090+3090+V100 classified as cross-arch + hetero VRAM + hetero speed");
    check(cs_3gen.safe_wire_dtype == WireDtype::Fp16 && !cluster_allows_bf16_wire(cs_3gen.ranks),
          "T1.8: cluster containing V100 sm_70 disallows BF16 wire and uses FP16");

    const auto cs_5090_3090 = summarize_cluster_routes({r5090, r3090});
    check(cs_5090_3090.is_heterogeneous_arch && cluster_allows_bf16_wire(cs_5090_3090.ranks),
          "T1.9: 5090+3090 (both >= sm_80) allows BF16 wire while flagging cross-arch");

    // Intra-architecture A100 sm_80 (164 KB SMEM, 3-stage) vs RTX 3090 sm_86 (100 KB SMEM, 2-stage)
    const RankRoute ra100 = resolve_rank_route(ModelFamily::Qwen4Exp, 0, 0, 8, 0, 108, 0, 80ULL << 30, 2039.0, "A100-80GB");
    const RankRoute r3060 = resolve_rank_route(ModelFamily::Qwen4Exp, 1, 1, 8, 6, 28, 0, 12ULL << 30, 360.0, "RTX 3060");
    check(ra100.optin_smem_bytes == 167936 && ra100.cp_async_stages == 3 && !ra100.prefer_imma,
          "T1.10: A100 sm_80 keeps 164 KB SMEM & 3-stage cp.async independently of sm_86 peer");
    check(r3060.optin_smem_bytes == 102400 && r3060.cp_async_stages == 2 && r3060.prefer_imma,
          "T1.11: RTX 3060 sm_86 keeps 100 KB SMEM & 2-stage IMMA independently of sm_80 peer");

    // Intra-arch same CC: RTX 3090 + RTX 3060 (both sm_86, different VRAM & BW)
    const auto cs_intra = summarize_cluster_routes({r3090, r3060});
    check(!cs_intra.is_heterogeneous_arch && cs_intra.is_heterogeneous_vram && cs_intra.is_heterogeneous_speed,
          "T1.12: RTX 3090 + RTX 3060 classified as Intra-Architecture Heterogeneous (VRAM + speed)");
    const std::string rep = cs_intra.format_report("asym_tp_ep", "MappedHostZeroSync");
    check(rep.find("Intra-Architecture Heterogeneous") != std::string::npos &&
              rep.find("RTX 3090") != std::string::npos && rep.find("RTX 3060") != std::string::npos,
          "T1.13: ClusterRouteSummary::format_report emits per-GPU route lines");
  }

  // =========================================================================
  // 2) Unified PeerLinkPolicy (Cross-Arch & IOMMU Safety)
  // =========================================================================
  {
    PairLinkInput same_nv{0, 1, 80, 80, true, true, true, true, 300.0, true, true, false, false, false};
    const auto d_nv = evaluate_pair_link(same_nv);
    check(d_nv.kind == PeerLinkKind::NvLinkP2P && d_nv.allow_bar1_p2p && d_nv.is_nvlink && !d_nv.cross_arch && d_nv.bf16_wire_allowed,
          "T2.1: Same-arch NVLink native-atomic -> NvLinkP2P");

    // Cross-arch 5090 + 3090: even with p2p_force_on=true and can_p2p=true, MUST reject raw BAR1 P2P!
    PairLinkInput xarch_force{0, 1, 120, 86, true, true, true, true, 64.0, true, true, true, false, false};
    const auto d_xa = evaluate_pair_link(xarch_force);
    check(d_xa.kind == PeerLinkKind::MappedHostZeroSync && !d_xa.allow_bar1_p2p && d_xa.cross_arch && d_xa.bf16_wire_allowed,
          "T2.2: Cross-arch sm_120 + sm_86 rejects BAR1 P2P even with force-on and selects MappedHostZeroSync");

    // Cross-arch A100 + V100: disallows BF16 wire!
    PairLinkInput a100_v100{0, 1, 80, 70, true, true, false, false, 14.0, true, true, false, false, false};
    const auto d_av = evaluate_pair_link(a100_v100);
    check(d_av.kind == PeerLinkKind::MappedHostZeroSync && !d_av.bf16_wire_allowed && d_av.wire_dtype == WireDtype::Fp16,
          "T2.3: Cross-arch A100 + V100 uses MappedHostZeroSync + FP16 wire (no BF16)");

    // Same-arch PCIe without NVLink: IOMMU-safe default MappedHostZeroSync; opt-in PcieP2POptIn only when forced
    PairLinkInput pcie_def{0, 1, 86, 86, true, true, false, false, 20.0, true, true, false, false, false};
    check(evaluate_pair_link(pcie_def).kind == PeerLinkKind::MappedHostZeroSync,
          "T2.4: Same-arch PCIe without native atomic defaults to IOMMU-safe MappedHostZeroSync");
    pcie_def.p2p_force_on = true;
    check(evaluate_pair_link(pcie_def).kind == PeerLinkKind::PcieP2POptIn && evaluate_pair_link(pcie_def).allow_bar1_p2p,
          "T2.5: Same-arch PCIe explicit opt-in selects PcieP2POptIn");

    // Same physical device (Tier 2 virtual multi-rank)
    PairLinkInput same_dev{0, 0, 86, 86, false, false, false, false, 0.0, true, true, false, false, true};
    const auto d_sd = evaluate_pair_link(same_dev);
    check(d_sd.kind == PeerLinkKind::SameDevice && d_sd.wire_dtype == WireDtype::Fp32,
          "T2.6: Same physical device selects SameDevice + deterministic FP32 wire");

    // No host-mapping support -> PinnedAsyncCopy fallback
    PairLinkInput nomap{0, 1, 120, 75, false, false, false, false, 0.0, false, true, false, false, false};
    check(evaluate_pair_link(nomap).kind == PeerLinkKind::PinnedAsyncCopy,
          "T2.7: Missing can_map_host falls back to PinnedAsyncCopy");
  }

  // =========================================================================
  // 3) AsymmetricExpertMap Bijection, Popularity Placement & VRAM Water-Filling
  // =========================================================================
  {
    const auto m2 = build_asymmetric_expert_map(128, {0.72, 0.28});
    check(m2.validate() && m2.is_contiguous && m2.rank_counts[0] == 92 && m2.rank_counts[1] == 36 &&
              m2.rank_offsets[0] == 0 && m2.rank_offsets[1] == 92,
          "T3.1: Contiguous AsymmetricExpertMap (128E @ 72:28) is a strict bijection (92 + 36)");

    const auto m3 = build_asymmetric_expert_map(512, {50.0, 30.0, 20.0});
    check(m3.validate() && m3.is_contiguous &&
              (m3.rank_counts[0] + m3.rank_counts[1] + m3.rank_counts[2] == 512) &&
              m3.rank_counts[0] > m3.rank_counts[1] && m3.rank_counts[1] > m3.rank_counts[2],
          "T3.2: 3-GPU 50:30:20 contiguous map strictly sums to 512E in descending rank order");

    // Popularity-ordered Primary + Peer Tier placement: hottest experts guaranteed on Rank 0!
    std::vector<int> pop(256);
    for (int i = 0; i < 256; ++i) pop[static_cast<size_t>(i)] = (255 - i);  // expert 255 hottest, 0 coldest
    const auto mp = build_asymmetric_expert_map(256, {0.65, 0.35}, pop, /*peer_tier_mode=*/true);
    check(mp.validate() && !mp.is_contiguous && mp.is_peer_tier_mode &&
              mp.rank_of_expert[255] == 0 && mp.rank_of_expert[254] == 0 && mp.rank_of_expert[0] == 1,
          "T3.3: Popularity-ordered Peer Tier places hottest experts on Primary (Rank 0) and coldest on Peer");

    // Water-filling VRAM ceiling test: GPU0 has 20 GB free, GPU1 has 6 GB free, total experts = 24 GB.
    // Even if speed wants 50:50 (12 GB each), GPU1 MUST be capped at <= 6 GB and GPU0 absorbs >= 18 GB!
    const uint64_t GB = 1'000'000'000ull;
    const auto wf = compute_vram_capped_expert_weights({20 * GB, 6 * GB}, {1.0, 1.0}, 24 * GB);
    const double alloc0 = wf[0] * 24.0;
    const double alloc1 = wf[1] * 24.0;
    check(alloc0 <= 20.001 && alloc1 <= 6.001 && std::abs((alloc0 + alloc1) - 24.0) < 1e-3,
          "T3.4: Water-filling respects smaller GPU's 6 GB VRAM cap while fitting 24 GB total");
  }

  // =========================================================================
  // 4) Universal Dense Heterogeneous Planner (Independent Per-GPU VRAM & DP)
  // =========================================================================
#if defined(CX_ENABLE_DENSE_MODELS)
  {
    using namespace axd::model;
    using namespace axd::plan;

    auto make_hint = [](int dev, const char* slug) {
      const auto env = make_preset_card(slug);
      DeviceHint h{};
      h.device = dev;
      h.name = env.gpu_name;
      h.cc_major = env.cc_major;
      h.cc_minor = env.cc_minor;
      h.is_wddm = env.is_wddm;
      h.vram_total_bytes = env.vram_total_bytes;
      h.vram_free_bytes = env.vram_free_bytes;
      h.gddr_bw_gbs = env.gddr_bw_gbs;
      return h;
    };

    // 4.1: Intra-arch RTX 3090 (24G) + RTX 3060 (12G) on Gemma4-31B FITQ (~17.5 GB)
    {
      const auto mspec = make_preset_spec("gemma4-31b",
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
      const auto hw0 = make_preset_card("rtx3090-24g");
      PlanOptions po;
      po.max_context = 8192;
      po.drafter_vram_bytes = 0;
      po.devices = {0, 1};
      po.device_hints = {make_hint(0, "rtx3090-24g"), make_hint(1, "rtx3060-12g")};
      const auto sp = build_split_plan(mspec, hw0, po);

      check(sp.per_device_budgets.size() == 2, "T4.1a: 3090+3060 produces 2 independent per_device_budgets");
      const auto& b0 = sp.per_device_budgets[0];
      const auto& b1 = sp.per_device_budgets[1];
      const uint64_t used0 = b0.kv_vram_bytes + b0.workspace_vram_bytes + b0.weight_vram_bytes;
      const uint64_t used1 = b1.kv_vram_bytes + b1.workspace_vram_bytes + b1.weight_vram_bytes;
      check(used0 <= b0.usable_vram_bytes && used1 <= b1.usable_vram_bytes,
            "T4.1b: Neither RTX 3090 nor RTX 3060 exceeds its independent physical VRAM budget");
      check((b0.layer_end - b0.layer_begin) > (b1.layer_end - b1.layer_begin),
            "T4.1c: RTX 3090 (24G, 936 GB/s) receives strictly more layers than RTX 3060 (12G, 360 GB/s)");
      check(sp.host_pinned_dma_bytes == 0 && sp.host_avx2_ram_bytes == 0,
            "T4.1d: Gemma4-31B FITQ fits 100% in 3090+3060 VRAM with zero host offload");
      check(!sp.route_summary.is_heterogeneous_arch && sp.route_summary.is_heterogeneous_vram &&
                sp.route_summary.is_heterogeneous_speed,
            "T4.1e: 3090+3060 classified as Intra-Architecture Heterogeneous");
    }

    // 4.2: Cross-arch RTX 5090 (32G sm_120) + RTX 3090 (24G sm_86) on Llama3-70B FITQ (~38 GB)
    {
      const auto mspec = make_preset_spec("llama3-70b",
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
      const auto hw0 = make_preset_card("rtx5090-32g");
      PlanOptions po;
      po.max_context = 8192;
      po.drafter_vram_bytes = 0;
      po.devices = {0, 1};
      po.device_hints = {make_hint(0, "rtx5090-32g"), make_hint(1, "rtx3090-24g")};
      const auto sp = build_split_plan(mspec, hw0, po);

      check(sp.per_device_budgets.size() == 2 && sp.route_summary.is_heterogeneous_arch,
            "T4.2a: RTX 5090 + RTX 3090 classified as Cross-Architecture Heterogeneous");
      const auto& b0 = sp.per_device_budgets[0];
      const auto& b1 = sp.per_device_budgets[1];
      check((b0.kv_vram_bytes + b0.workspace_vram_bytes + b0.weight_vram_bytes) <= b0.usable_vram_bytes &&
                (b1.kv_vram_bytes + b1.workspace_vram_bytes + b1.weight_vram_bytes) <= b1.usable_vram_bytes,
            "T4.2b: Both RTX 5090 and RTX 3090 respect per-GPU physical VRAM budgets");
      check((b0.layer_end - b0.layer_begin) > (b1.layer_end - b1.layer_begin),
            "T4.2c: RTX 5090 (32G, 1792 GB/s) receives more Llama3-70B layers than RTX 3090 (24G, 936 GB/s)");
      check(sp.host_pinned_dma_bytes == 0 && sp.host_avx2_ram_bytes == 0,
            "T4.2d: Llama3-70B FITQ fits 100% in 5090+3090 VRAM");
      const std::string formatted = format_split_plan(mspec, sp);
      check(formatted.find("Cross-Architecture Heterogeneous") != std::string::npos &&
                formatted.find("Stage 0") != std::string::npos && formatted.find("Stage 1") != std::string::npos,
            "T4.2e: format_split_plan prints cross-arch Route Plan & per-stage budgets");
    }

    // 4.3: Explicit `--gpu-share 75:25` override on RTX 5090 + RTX 3060
    {
      const auto mspec = make_preset_spec("gemma4-31b",
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
      const auto hw0 = make_preset_card("rtx5090-32g");
      PlanOptions po;
      po.max_context = 4096;
      po.drafter_vram_bytes = 0;
      po.devices = {0, 1};
      po.device_hints = {make_hint(0, "rtx5090-32g"), make_hint(1, "rtx3060-12g")};
      po.gpu_share = {75.0, 25.0};
      const auto sp = build_split_plan(mspec, hw0, po);
      const int l0 = sp.per_device_budgets[0].layer_end - sp.per_device_budgets[0].layer_begin;
      const int l1 = sp.per_device_budgets[1].layer_end - sp.per_device_budgets[1].layer_begin;
      const double frac0 = static_cast<double>(l0) / static_cast<double>(mspec.n_layer);
      check(l0 + l1 == mspec.n_layer && frac0 >= 0.70 && frac0 <= 0.80,
            "T4.3: Explicit --gpu-share 75:25 partitions layers close to 75/25");
    }

    // 4.4: Extreme asymmetry A100-80G + RTX 3060-12G on Llama3-70B (no lumped-VRAM OOM on tiny secondary card!)
    {
      const auto mspec = make_preset_spec("llama3-70b",
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
                                          static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
      const auto hw0 = make_preset_card("a100-80g");
      PlanOptions po;
      po.max_context = 8192;
      po.drafter_vram_bytes = 0;
      po.devices = {0, 1};
      po.device_hints = {make_hint(0, "a100-80g"), make_hint(1, "rtx3060-12g")};
      const auto sp = build_split_plan(mspec, hw0, po);
      const auto& b1 = sp.per_device_budgets[1];
      check((b1.kv_vram_bytes + b1.workspace_vram_bytes + b1.weight_vram_bytes) <= b1.usable_vram_bytes,
            "T4.4: A100-80G + RTX 3060-12G strictly caps RTX 3060 within its 12G budget (no lumped OOM)");
    }
  }
#endif

  // =========================================================================
  // 5) MoE Heterogeneous split_plan: Asymmetric TP+EP, Primary + Peer, Hybrid
  // =========================================================================
  {
    // 5.1: Basalt CLI mode aliases (`split`, `peer`, `peer-tier`, `pool`, `tensor`)
    ParallelMode pm = ParallelMode::Auto;
    check(try_parse_parallel_mode("split", pm) && pm == ParallelMode::Pipeline &&
              try_parse_parallel_mode("peer", pm) && pm == ParallelMode::Peer &&
              try_parse_parallel_mode("peer-tier", pm) && pm == ParallelMode::Peer &&
              try_parse_parallel_mode("pool", pm) && pm == ParallelMode::Peer &&
              try_parse_parallel_mode("tensor", pm) && pm == ParallelMode::TpEp &&
              std::strcmp(parallel_mode_name(ParallelMode::Peer), "peer") == 0,
          "T5.1: ParallelMode parser accepts split/peer/peer-tier/pool/tensor aliases");

    // 5.2: Asymmetric TP+EP on RTX 3090 (24G) + RTX 3060 (12G) for a ~22 GB MoE model!
    // Uniform 50/50 would require ~10 GB experts on the 12G card (overflowing its ~7.8 GB free VRAM),
    // whereas Asymmetric EP water-fills ~68%/32% so BOTH GPUs fit 100% in VRAM!
    {
      const auto in = make_synth_moe_plan_in(
          40, /*dense=*/55'000'000ull, /*experts=*/480'000'000ull,  // 19.2 GB total experts
          {
              make_card(0, "RTX 3090", 24, 86, 936.0, 1.40, 14.0),
              make_card(1, "RTX 3060", 12, 86, 360.0, 0.55, 14.0),
          });
      const auto tp = plan_tp_ep(in, {0, 1});
      check(tp.fits && tp.stages.size() == 2, "T5.2a: Asymmetric TP+EP fits RTX 3090 + RTX 3060");
      check(tp.stages[0].resident >= 0.999 && tp.stages[1].resident >= 0.999,
            "T5.2b: Asymmetric TP+EP achieves 100% VRAM residency on BOTH 24G and 12G cards");
      check(tp.stages[0].expert_total > tp.stages[1].expert_total &&
                tp.stages[0].expert_share > 0.58 && tp.stages[1].expert_share < 0.42,
            "T5.2c: RTX 3090 shoulders larger asymmetric expert slice than RTX 3060");
      check(tp.stages[0].expert_total + tp.stages[1].expert_total == 40ull * 480'000'000ull,
            "T5.2d: Asymmetric TP+EP expert bytes sum strictly to 100% of total experts");
    }

    // 5.3: Basalt Primary + Peer Expert Tier on RTX 5090 (32G sm_120, speed 2.6) + RTX 3060 (12G sm_86, speed 0.45)
    // Total model: ~32 GB experts + ~3 GB dense/KV/fixed = ~35 GB (doesn't fit on 5090 alone!).
    // Peer mode keeps Dense+KV+Head+DFlash2+hot ~24 GB experts on 5090 and offloads only ~8 GB warm experts to 3060!
    {
      const auto in = make_synth_moe_plan_in(
          40, /*dense=*/55'000'000ull, /*experts=*/800'000'000ull,  // 32 GB experts + ~2.7 GB dense
          {
              make_card(0, "RTX 5090", 32, 120, 1792.0, 2.60, 26.0),
              make_card(1, "RTX 3060", 12, 86, 360.0, 0.45, 14.0),
          },
          /*prefer_dflash2=*/true);
      const auto peer = plan_peer_expert_tier(in, {0, 1});
      check(peer.fits && peer.mode == ParallelMode::Peer && peer.stages.size() == 2,
            "T5.3a: plan_peer_expert_tier fits RTX 5090 + RTX 3060 on 35 GB MoE");
      check(!peer.stages[0].is_peer_tier && peer.stages[0].card == 0 && peer.stages[0].dense > 0,
            "T5.3b: RTX 5090 is Primary holding all Dense + KV + Head + DFlash2 + hot experts");
      check(peer.stages[1].is_peer_tier && peer.stages[1].card == 1 &&
                peer.stages[1].dense == 0 && peer.stages[1].state == 0 && peer.stages[1].mtp == 0,
            "T5.3c: RTX 3060 is Peer Tier with 0 Dense/KV/MTP duplication");
      check(peer.stages[0].resident >= 0.999 && peer.stages[1].resident >= 0.999,
            "T5.3d: Primary + Peer achieves 100% combined VRAM residency");
      check(peer.route_summary.is_heterogeneous_arch,
            "T5.3e: Primary + Peer route_summary identifies Cross-Architecture Heterogeneous");

      // Auto planner should prefer Peer over slow PP / slow balanced TP+EP when speed disparity is 5.8x!
      const auto auto_p = select_optimal_auto_plan(in, {0, 1}, /*allow_subset=*/false, /*allow_auto_tpep=*/true);
      check(auto_p.fits && auto_p.mode == ParallelMode::Peer,
            "T5.3f: select_optimal_auto_plan automatically selects Primary+Peer on RTX 5090 + RTX 3060");
      const std::string desc = auto_p.describe(in);
      check(desc.find("[PRIMARY]") != std::string::npos && desc.find("[PEER]") != std::string::npos &&
                desc.find("Cross-Architecture Heterogeneous") != std::string::npos,
            "T5.3g: PlanOut::describe shows [PRIMARY], [PEER], and Cross-Architecture Route Plan");
    }

    // 5.4: Cross-Arch A100 40G (sm_80, speed 2.2) + T4 16G (sm_75, speed 0.35) auto-selects Primary + Peer
    {
      const auto in = make_synth_moe_plan_in(
          40, /*dense=*/60'000'000ull, /*experts=*/1'050'000'000ull,  // 42 GB experts (overflows single A100 40G!)
          {
              make_card(0, "A100-40GB", 40, 80, 1555.0, 2.20, 24.0),
              make_card(1, "Tesla T4", 16, 75, 320.0, 0.35, 12.0),
          },
          /*prefer_dflash2=*/true);
      const auto auto_p = select_optimal_auto_plan(in, {0, 1}, false, true);
      check(auto_p.fits && auto_p.mode == ParallelMode::Peer &&
                auto_p.stages[0].resident >= 0.999 && auto_p.stages[1].resident >= 0.999 &&
                !cluster_allows_bf16_wire(auto_p.route_summary.ranks),
            "T5.4: A100-40G + T4-16G auto-selects Peer (100% VRAM) and enforces FP16 wire (no sm_75 BF16)");
    }

    // 5.5: Cross-Arch 2x V100-32G (NVLink) + RTX 3090-24G (PCIe) Hybrid (PP prefix + NVLink TP+EP)
    {
      auto in = make_synth_moe_plan_in(
          40, /*dense=*/60'000'000ull, /*experts=*/1'600'000'000ull,  // 64 GB experts -> needs all 3 GPUs (88 GB)!
          {
              make_card(0, "RTX 3090", 24, 86, 936.0, 1.35, 14.0, false, 0.0),
              make_card(1, "V100-32G-A", 32, 70, 900.0, 1.00, 14.0, true, 120.0),
              make_card(2, "V100-32G-B", 32, 70, 900.0, 1.00, 14.0, true, 120.0),
          });
      const auto auto_p = select_optimal_auto_plan(in, {0, 1, 2}, false, true);
      check(auto_p.fits && auto_p.mode == ParallelMode::Hybrid && auto_p.stages.size() == 3 &&
                auto_p.route_summary.is_heterogeneous_arch &&
                !cluster_allows_bf16_wire(auto_p.route_summary.ranks),
            "T5.5: RTX 3090 (PCIe) + 2x V100 (NVLink) auto-selects Cross-Arch Hybrid with FP16 wire");
    }

    // 5.6: Explicit `--gpu-share 80:20` overrides Asymmetric TP+EP expert ratios
    {
      auto in = make_synth_moe_plan_in(
          40, /*dense=*/40'000'000ull, /*experts=*/400'000'000ull,  // 16 GB experts
          {
              make_card(0, "RTX 5090", 32, 120, 1792.0, 2.50, 26.0),
              make_card(1, "RTX 3090", 24, 86, 936.0, 1.35, 22.0),
          });
      in.gpu_share = {80.0, 20.0};
      const auto tp = plan_tp_ep(in, {0, 1});
      check(tp.fits && std::abs(tp.stages[0].expert_share - 0.80) < 0.02 &&
                std::abs(tp.stages[1].expert_share - 0.20) < 0.02,
            "T5.6: Explicit --gpu-share 80:20 steers Asymmetric TP+EP expert split to 80%/20%");
    }
  }

  std::printf("vx-hetero-fixture: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
