// Host unit tests for Wave 1B topology-adaptive dispatch, Top-64+LSE online merge & boundary checks,
// async Host-RAM PLE worker lifecycle + active-row sizing, and Mistral 5 fused collective planner.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/env_registry.h"
#include "mistral5/mistral5_collective_plan.h"
#include "multi/collective_policy.h"
#include "multi/exec_topology.h"
#include "spec/ple_host_worker.h"
#include "spec/topk_lse_policy.h"

namespace {

int g_checks = 0;

void fail_check(const char* expr, int line) {
  std::fprintf(stderr, "FAIL wave1b_policy_fixture:%d: %s\n", line, expr);
  std::exit(1);
}

#define CHECK(expr)         \
  do {                      \
    ++g_checks;             \
    if (!(expr)) {          \
      fail_check(#expr, __LINE__); \
    }                       \
  } while (0)

vx::multi::ExecTopologyDesc make_topo(int world, vx::multi::CommLinkKind lk, int sms = 80, bool hybrid = false) {
  vx::multi::ExecTopologyDesc t{};
  t.rank = 0;
  t.world = world;
  t.sm_count = sms;
  t.arch_cc = 70;
  t.link_kind = lk;
  t.is_hybrid_clique = hybrid;
  return t;
}

void test_comm_link_collective_selector() {
  using namespace vx::multi;

  // 1. Single GPU -> BypassLocal, 0 peers, 0 CTAs, W2 direct-accum allowed only in Default R<=16.
  {
    const auto t1 = make_topo(1, CommLinkKind::SingleGpu, 80);
    const auto p = plan_tpep_collective(t1, /*R=*/8, /*H=*/2048, /*HC=*/4, /*is_moe=*/true, /*n_used=*/8,
                                        /*default_mode=*/true, /*lossless=*/false, /*bi=*/false, /*verify=*/false);
    CHECK(p.path == CollectivePath::BypassLocal);
    CHECK(p.peer_count == 0);
    CHECK(p.cta_cap == 0);
    CHECK(!p.use_ll16_f16);
    CHECK(p.use_w2_direct_accum);
    CHECK(p.use_hc_1hop);

    // R=17 disables W2 direct-accum (R <= 16 bound).
    const auto p17 = plan_tpep_collective(t1, 17, 2048, 4, true, 8, true, false, false, false);
    CHECK(!p17.use_w2_direct_accum);

    // Lossless preset disables W2 direct-accum (atomicAdd is non-deterministic across threads).
    const auto pl = plan_tpep_collective(t1, 8, 2048, 4, true, 8, false, true, false, false);
    CHECK(!pl.use_w2_direct_accum);
  }

  // 2. PipelineHop & HostMailbox -> no direct P2P LL16.
  {
    const auto tpp = make_topo(4, CommLinkKind::PipelineHop, 80);
    const auto ppp = plan_tpep_collective(tpp, 4, 2048, 4, false, 0, true, false, false, false);
    CHECK(ppp.path == CollectivePath::PipelineLink);
    CHECK(!ppp.use_ll16_f16);
    CHECK(ppp.cta_cap == 0);

    const auto thm = make_topo(2, CommLinkKind::HostMailbox, 80);
    const auto phm = plan_tpep_collective(thm, 4, 2048, 4, false, 0, true, false, false, false);
    CHECK(phm.path == CollectivePath::HostMailbox);
    CHECK(!phm.use_ll16_f16);
    CHECK(!phm.use_direct_push);
  }

  // 3. PCIe P2P (2x, 3x, 4x) -> PcieP2pLl16 with strict CTA cap <= 8.
  for (int w : {2, 3, 4}) {
    const auto tp = make_topo(w, CommLinkKind::PcieP2P, 80);
    const auto p_def = plan_tpep_collective(tp, 16, 2048, 4, false, 0, true, false, false, false);
    CHECK(p_def.path == CollectivePath::PcieP2pLl16);
    CHECK(p_def.peer_count == w - 1);
    CHECK(p_def.cta_cap > 0 && p_def.cta_cap <= 8);
    CHECK(p_def.use_ll16_f16);
    CHECK(p_def.use_direct_push);

    // Lossless keeps symmetric LL16-F16, disables DirectPush.
    const auto p_lossless = plan_tpep_collective(tp, 8, 2048, 4, false, 0, false, true, false, false);
    CHECK(p_lossless.use_ll16_f16);
    CHECK(!p_lossless.use_direct_push);

    // Exact / Reproducible / Verify / VX_TP_LL16_F16=0 force exact FP32 wire.
    const auto p_exact = plan_tpep_collective(tp, 8, 2048, 4, false, 0, false, false, false, false);
    const auto p_repro = plan_tpep_collective(tp, 8, 2048, 4, false, 0, true, false, true, false);
    const auto p_ver = plan_tpep_collective(tp, 8, 2048, 4, false, 0, true, false, false, true);
    const auto p_env0 = plan_tpep_collective(tp, 8, 2048, 4, false, 0, true, false, false, false, true, false);
    CHECK(!p_exact.use_ll16_f16);
    CHECK(!p_repro.use_ll16_f16);
    CHECK(!p_ver.use_ll16_f16);
    CHECK(!p_env0.use_ll16_f16);
  }

  // 4. NvLinkMesh: 2x, 3x (odd), 4x, 4+1/4+2 hybrid, and variable SM counts.
  {
    const auto t2 = make_topo(2, CommLinkKind::NvLinkMesh, 80);
    const auto p2 = plan_tpep_collective(t2, 16, 2048, 4, false, 0, true, false, false, false);
    CHECK(p2.path == CollectivePath::NvLinkLl16Generic);
    CHECK(p2.peer_count == 1);
    CHECK(p2.use_ll16_f16);
    CHECK(p2.use_direct_push);

    const auto t3 = make_topo(3, CommLinkKind::NvLinkMesh, 68);
    const auto p3 = plan_tpep_collective(t3, 16, 2048, 4, true, 8, true, false, false, false);
    CHECK(p3.path == CollectivePath::NvLinkLl16Generic);
    CHECK(p3.peer_count == 2);
    CHECK(p3.use_ll16_f16);
    CHECK(p3.use_w2_direct_accum);
    CHECK(!p3.use_direct_push);  // MoE uses W2 direct-accum, not dense GEMV DirectPush

    const auto t4 = make_topo(4, CommLinkKind::NvLinkMesh, 80);
    const auto p4_r1 = plan_tpep_collective(t4, 1, 2048, 4, false, 0, true, false, false, false);
    CHECK(p4_r1.path == CollectivePath::NvLinkLl16ThreePeer);
    CHECK(p4_r1.use_ll16_f16);
    CHECK(p4_r1.use_direct_push);
    CHECK(p4_r1.use_hc_1hop);

    const auto p4_r60_lossless = plan_tpep_collective(t4, 60, 2048, 4, false, 0, false, true, false, false);
    CHECK(p4_r60_lossless.path == CollectivePath::NvLinkLl16ThreePeer);
    CHECK(p4_r60_lossless.use_ll16_f16);

    const auto p4_r60_exact = plan_tpep_collective(t4, 60, 2048, 4, false, 0, false, false, false, false);
    CHECK(p4_r60_exact.path == CollectivePath::NvLinkLl16ThreePeer);
    CHECK(!p4_r60_exact.use_ll16_f16);

    const auto p4_r64 = plan_tpep_collective(t4, 64, 2048, 4, false, 0, true, false, false, false);
    CHECK(p4_r64.path == CollectivePath::NvLinkLl16Rsag);
    CHECK(p4_r64.use_ll16_f16);

    // Hybrid 4+2 NVLink clique dispatches identically to 4x NVLink.
    const auto t4h = make_topo(4, CommLinkKind::NvLinkMesh, 80, /*hybrid=*/true);
    const auto p4h = plan_tpep_collective(t4h, 8, 2048, 4, false, 0, true, false, false, false);
    CHECK(p4h.path == CollectivePath::NvLinkLl16ThreePeer);
    CHECK(p4h.use_ll16_f16);

    // Variable SM count scaling check (36 SMs vs 128 SMs).
    const auto t_small_sm = make_topo(4, CommLinkKind::NvLinkMesh, 36);
    const auto t_big_sm = make_topo(4, CommLinkKind::NvLinkMesh, 128);
    CHECK(ll16_cta_cap_for_topology(t_small_sm, 400, 480) == 216);
    CHECK(ll16_cta_cap_for_topology(t_big_sm, 400, 480) == 400);
  }

  // 5. Verify VX_TP_LL16_F16, VX_TP_DIRECT_PUSH, and VX_TP_W2_ACCUM parsers and public env_registry defaults.
  CHECK(!parse_tp_direct_push_env(nullptr));
  CHECK(!parse_tp_direct_push_env(""));
  CHECK(!parse_tp_direct_push_env("0"));
  CHECK(parse_tp_direct_push_env("1"));
  CHECK(!parse_tp_w2_accum_env(nullptr, 1));
  CHECK(parse_tp_w2_accum_env(nullptr, 2));
  CHECK(parse_tp_w2_accum_env(nullptr, 16));
  CHECK(!parse_tp_w2_accum_env("auto", 1));
  CHECK(parse_tp_w2_accum_env("auto", 2));
  CHECK(!parse_tp_w2_accum_env("0", 8));
  CHECK(parse_tp_w2_accum_env("1", 1));

  bool found_ll16_f16 = false, found_dp = false, found_w2 = false;
  for (const auto& e : vx::kPublicEnvVars) {
    if (e.name == "VX_TP_LL16_F16") {
      found_ll16_f16 = true;
      CHECK(e.default_val == "1");
    } else if (e.name == "VX_TP_DIRECT_PUSH") {
      found_dp = true;
      CHECK(e.default_val == "0");
    } else if (e.name == "VX_TP_W2_ACCUM") {
      found_w2 = true;
      CHECK(e.default_val == "auto");
    }
  }
  CHECK(found_ll16_f16 && found_dp && found_w2);
}

void test_topk64_lse_merge_and_boundaries() {
  using namespace vx::spec::ds;
  using namespace vx::multi;

  // 1. Job classification.
  CHECK(classify_topk_lse_job(0.7f, 20, 0.95f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopK);
  CHECK(classify_topk_lse_job(0.7f, 40, 0.95f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopK);
  CHECK(classify_topk_lse_job(0.7f, 64, 1.0f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopK);
  CHECK(classify_topk_lse_job(0.7f, 65, 1.0f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::Disabled);
  // PureTemp (top_k=0, top_p=1, min_p=0) routes to Disabled (exact 2-pass ds::build() fallback) to preserve
  // exact global-mx FP32 subtraction across all slices (Codex R3 P0-1).
  CHECK(classify_topk_lse_job(0.7f, 0, 1.0f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::Disabled);
  CHECK(classify_topk_lse_job(1.0f, 0, 1.0f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::Disabled);
  CHECK(classify_topk_lse_job(0.7f, 0, 0.95f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopPMinP);
  CHECK(classify_topk_lse_job(0.7f, 0, 0.9f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopPMinP);
  CHECK(classify_topk_lse_job(0.7f, 0, 1.0f, 0.05f, 0.0f, false, 64, false, 0, false) == TopKLseMode::TopPMinP);
  CHECK(classify_topk_lse_job(0.0f, 40, 0.95f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::Disabled);
  CHECK(classify_topk_lse_job(0.7f, 40, 0.95f, 0.0f, 0.0f, false, 64, /*has_mask=*/true, 0, false) == TopKLseMode::Disabled);
  CHECK(classify_topk_lse_job(0.7f, 40, 0.95f, 0.0f, 0.0f, false, 64, false, /*pen_n=*/1, false) == TopKLseMode::Disabled);
  CHECK(classify_topk_lse_job(0.7f, 40, 0.95f, 0.0f, 0.0f, false, 64, false, 0, /*want_logprobs=*/true) == TopKLseMode::Disabled);

  // 2. Dispatch planning across topologies & wire-size verification (~8.3 KB for R=16).
  {
    const auto t1 = make_topo(1, CommLinkKind::SingleGpu);
    const auto p1 = plan_topk_lse_dispatch(t1, 16, 16, true, true, false, false, false);
    CHECK(p1.eligible && !p1.use_tp_push && p1.max_shards == 32 && p1.wire_bytes_per_rank == 0);

    for (auto lk : {CommLinkKind::NvLinkMesh, CommLinkKind::PcieP2P, CommLinkKind::HostMailbox}) {
      const auto t4 = make_topo(4, lk);
      const auto p4 = plan_topk_lse_dispatch(t4, 16, 16, true, true, false, false, false);
      CHECK(p4.eligible && p4.use_tp_push && p4.max_shards == 4);
      CHECK(p4.wire_bytes_per_rank == 16u * kTopK64ShardBytesPerRow);
      CHECK(p4.wire_bytes_per_rank == 8576u);
    }

    const auto t4nv = make_topo(4, CommLinkKind::NvLinkMesh);
    CHECK(!plan_topk_lse_dispatch(t4nv, 65, 65, true, true, false, false, false).eligible);
    CHECK(!plan_topk_lse_dispatch(t4nv, 16, 16, true, true, /*bi=*/true, false, false).eligible);
    CHECK(!plan_topk_lse_dispatch(t4nv, 16, 16, true, true, false, /*lp=*/true, false).eligible);
    CHECK(!plan_topk_lse_dispatch(t4nv, 16, 16, true, true, false, false, /*lang_guard=*/true).eligible);
  }

  // 3. Exact online LSE shard merge vs full-vocab ground truth (including extreme values & empty shard).
  {
    const std::vector<std::vector<float>> shard_scores = {
        {-500.0f, -2.5f, 12.25f, 4.0f, -std::numeric_limits<float>::infinity()},
        {},  // empty shard
        {980.0f, 979.5f, 1000.0f, 999.0f},
        {999.25f, -10.0f, 0.0f, 998.5f},
    };
    TopKLseStats stats[4]{};
    float ref_max = -std::numeric_limits<float>::infinity();
    uint32_t ref_nfin = 0;
    for (int s = 0; s < 4; ++s) {
      float mx = -std::numeric_limits<float>::infinity();
      uint32_t nf = 0;
      for (float v : shard_scores[static_cast<size_t>(s)]) {
        if (std::isfinite(v)) {
          mx = (nf == 0) ? v : std::max(mx, v);
          ++nf;
          ref_max = (ref_nfin == 0) ? v : std::max(ref_max, v);
          ++ref_nfin;
        }
      }
      double sum = 0.0;
      for (float v : shard_scores[static_cast<size_t>(s)]) {
        if (std::isfinite(v)) sum += std::exp(static_cast<double>(v) - static_cast<double>(mx));
      }
      stats[s] = {mx, nf, sum};
    }
    double ref_sum = 0.0;
    for (const auto& vec : shard_scores) {
      for (float v : vec) {
        if (std::isfinite(v)) ref_sum += std::exp(static_cast<double>(v) - static_cast<double>(ref_max));
      }
    }
    const TopKLseStats merged = merge_online_lse_shards(stats, 4);
    CHECK(merged.nfin == ref_nfin);
    CHECK(merged.max_sc == ref_max);
    CHECK(std::fabs(merged.sum_exp - ref_sum) <= 1e-12 * ref_sum);
  }

  // 4. Deterministic key ordering (higher score wins; lower token id wins ties; negative floats ordered correctly).
  {
    const uint64_t k_hi = topk_pack_key(1.5f, 100);
    const uint64_t k_tie_lo = topk_pack_key(1.5f, 42);
    const uint64_t k_tie_hi = topk_pack_key(1.5f, 99);
    const uint64_t k_neg_big = topk_pack_key(-0.5f, 1);
    const uint64_t k_neg_small = topk_pack_key(-10.0f, 0);
    CHECK(k_tie_lo > k_tie_hi);
    CHECK(k_tie_hi > k_hi);
    CHECK(k_hi > k_neg_big);
    CHECK(k_neg_big > k_neg_small);
  }

  // 5. Exact O(1) top_p & min_p mass-sufficiency boundary checks.
  {
    // Peaked distribution: Top-64 holds 98% of global mass -> top_p=0.95 SUFFICIENT.
    CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 9.8, 10.0, 0.95f, 0.0, 64, 248320u, 1e-4));
    // Flat distribution over 200 equal tokens: Top-64 holds 64/200 = 32% < top_p=0.95 -> FALLBACK!
    CHECK(!topk64_mass_sufficient(TopKLseMode::TopPMinP, 64.0, 200.0, 0.95f, 0.0, 64, 200u, 1.0));
    // Razor-edge equality S_top == top_p * S_glob with n_valid < nfin_glob MUST fall back (within 1e-5 margin).
    CHECK(!topk64_mass_sufficient(TopKLseMode::TopPMinP, 9.5, 10.0, 0.95f, 0.0, 64, 248320u, 0.01));
    // Safely above top_p * S_glob + margin -> SUFFICIENT.
    CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 9.5002, 10.0, 0.95f, 0.0, 64, 248320u, 0.01));
    // Small vocab where all finite tokens fit inside Top-64 -> SUFFICIENT even if sum_top < threshold rounding.
    CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 9.499, 10.0, 0.95f, 0.0, 32, 32u, 0.1));
    // Pure min_p without top_p (<1): 64th candidate e_last < min_p -> SUFFICIENT; >= min_p -> FALLBACK!
    CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 12.0, 15.0, 1.0f, 0.05, 64, 248320u, 0.049));
    CHECK(!topk64_mass_sufficient(TopKLseMode::TopPMinP, 12.0, 15.0, 1.0f, 0.05, 64, 248320u, 0.050));
    CHECK(topk64_mass_sufficient(TopKLseMode::TopPMinP, 12.0, 12.0, 1.0f, 0.05, 40, 40u, 0.25));
  }

  // 6. Codex P1-6 FP32/FP64 top_p razor-edge counterexample:
  //    ID 0 = 0.028f, ID 4000 = -2.1692243f, T = 1.0f, top_p = 0.9f.
  {
    const float sc0 = 0.028f;
    const float sc1 = -2.1692243f;
    const float mx = sc0;
    const float d0_f32 = sc0 - mx;
    const float d1_f32 = sc1 - mx;
    const double e_rank[2] = {std::exp(static_cast<double>(d0_f32)), std::exp(static_cast<double>(d1_f32))};
    const double s_top_f32 = e_rank[0] + e_rank[1];
    // Inter-shard FP64 sum: shard 0 has sc0, shard 1 has sc1 (shifted by double(sc1) - double(mx)).
    const TopKLseStats tp_shards[2] = {
        {sc0, 1u, 1.0},
        {sc1, 1u, 1.0},
    };
    const TopKLseStats merged2 = merge_online_lse_shards(tp_shards, 2);
    // Verify the exact FP32 vs FP64 threshold divergence that caused the original bug:
    CHECK(static_cast<double>(0.9f) * s_top_f32 < 1.0);
    CHECK(static_cast<double>(0.9f) * merged2.sum_exp > 1.0);

    // Case A (nfin == n_valid == 2): Stage 2 keeps S1 = S_top -> exact nl=1 matching ds::build() with 0 fallback!
    CHECK(topk64_top_p_cutoff_exact_or_fallback(e_rank, 2, 2u, s_top_f32, merged2.sum_exp, 0.9f) == 1);

    // Case B (padded 248,320-vocab where n_valid=64 < nfin=248320 and tail mass ~ 0):
    // cum[0] = 1.0 lies within 1e-5 * S_glob of T = 0.9 * S_glob -> MUST return 0 (exact ds::build() fallback!).
    double e_padded[64]{};
    e_padded[0] = e_rank[0];
    e_padded[1] = e_rank[1];
    for (int i = 2; i < 64; ++i) e_padded[i] = std::exp(-100.0);
    CHECK(topk64_top_p_cutoff_exact_or_fallback(e_padded, 64, 248320u, s_top_f32, merged2.sum_exp, 0.9f) == 0);

    // Case C (well-separated distribution far from boundary): completes cleanly on fast path without fallback.
    const double e_clear[2] = {1.0, std::exp(-2.5)};
    const double s_clear = e_clear[0] + e_clear[1];
    CHECK(topk64_top_p_cutoff_exact_or_fallback(e_clear, 2, 248320u, s_clear, s_clear + 1e-9, 0.9f) == 1);
  }

  // 7. Codex R2 P0-2: FP32 fsub(sc, mx) tie-breaking parity & dropped-tie fallback.
  //    Counterexample: TP=2, V=248320, id0=0.0f, id1=2^-26, id2=1.0f, 300 tokens=-30.0f, top_p=0.7f.
  {
    const volatile float mx_rt = 1.0f;
    const volatile float zero_rt = 0.0f;
    const float eps = std::ldexp(1.0f, -26);
    const float mx = mx_rt;
    // Verify FP32 subtraction tie at runtime (avoids MSVC C4127 constant conditional): both round to -1.0f!
    CHECK(static_cast<float>(static_cast<float>(zero_rt) - mx) == -1.0f);
    CHECK(static_cast<float>(eps - mx) == -1.0f);

    // Stage 1 raw-score sort puts id1 (2^-26) ahead of id0 (0.0f), plus 61 of the 300 (-30.0f) tokens;
    // drop_mx = -30.0f from the remaining 239 tokens.
    std::vector<TopK64Candidate> raw_top64;
    raw_top64.push_back({1.0f, 2});
    raw_top64.push_back({eps, 1});
    raw_top64.push_back({0.0f, 0});
    for (int i = 0; i < 61; ++i) raw_top64.push_back({-30.0f, 11490 + i});
    const double s_glob = 1.0 + 2.0 * std::exp(-1.0) + 300.0 * std::exp(-31.0);
    const auto res = topk64_resort_and_filter_exact_or_fallback(
        raw_top64, mx, /*drop_mx=*/-30.0f, /*nfin_glob=*/303u, s_glob, TopKLseMode::TopPMinP, 0.7f, 0.0);
    // Stage 2 re-sorts by (fkey(fsub(sc, mx)) desc, id asc) -> chooses exact {0, 2} matching ds::build()!
    CHECK(res.exact_ok);
    CHECK(res.kept_ids == std::vector<int32_t>({0, 2}));

    // Dropped-tie safety case: id100=1.0f, id1..63=2^-26 (kept), id0=0.0f (dropped into drop_mx=0.0f).
    // Since fsub(0.0f, 1.0f) == -1.0f == fsub(2^-26, 1.0f), dropped id0 ties kept tokens -> MUST fallback!
    std::vector<TopK64Candidate> drop_tie_top64;
    drop_tie_top64.push_back({1.0f, 100});
    for (int i = 1; i <= 63; ++i) drop_tie_top64.push_back({eps, i});
    const double s_tie = 1.0 + 64.0 * std::exp(-1.0);
    const auto res_drop_tie = topk64_resort_and_filter_exact_or_fallback(
        drop_tie_top64, mx, /*drop_mx=*/0.0f, /*nfin_glob=*/65u, s_tie, TopKLseMode::TopPMinP, 0.7f, 0.0);
    CHECK(!res_drop_tie.exact_ok);

    // Same dropped-tie check under TopK mode (top_k = 64): MUST also fall back cleanly!
    const auto res_topk_tie = topk64_resort_and_filter_exact_or_fallback(
        drop_tie_top64, mx, /*drop_mx=*/0.0f, /*nfin_glob=*/65u, s_tie, TopKLseMode::TopK, 1.0f, 0.0);
    CHECK(!res_topk_tie.exact_ok);
  }

  // 8. Codex R2 P0-3 & Codex R3 P0-1: PureTemp exact global-mx FP32 subtraction via ds::build() fallback.
  //    8a) Same-slice counterexample: V=248320, id0=0.028f, id1=-2.1692243f, rest=-100.0f, top_p=1.0f, u=0.9f.
  {
    constexpr int kSliceN = 7760;  // V / 32 = 248320 / 32
    std::vector<float> slice0(static_cast<size_t>(kSliceN), -100.0f);
    slice0[0] = 0.028f;
    slice0[1] = -2.1692243f;
    const auto draw0 = topk64_exact_global_pure_temp_sum_and_draw(slice0.data(), kSliceN, static_cast<double>(0.9f));
    const double s_ref_f32sub = 1.0 + std::exp(static_cast<double>(static_cast<float>(-2.1692243f - 0.028f)));
    CHECK(std::fabs(draw0.sum_exp - s_ref_f32sub) <= 1e-15);
    CHECK(draw0.first_tok_cdf > static_cast<double>(0.9f));
    CHECK(draw0.selected_tok == 0);
  }
  //    8b) Multi-slice counterexample (Codex R3 P0-1):
  //        V=248320, id0=0.0f (slice 0), id7760=-0.3049f (slice 1), id7761=-1.3363509f (slice 1),
  //        rest=-100.0f, T=1.0f, top_k=0, top_p=1.0f, min_p=0.0f, u=0.5.
  //        Exact global-mx FP32 subtraction yields S=2.000000007784268, cdf[0]=0.499999998054 < 0.5 -> selects 7760!
  {
    constexpr int kV = 248320;
    CHECK(classify_topk_lse_job(1.0f, 0, 1.0f, 0.0f, 0.0f, false, 64, false, 0, false) == TopKLseMode::Disabled);
    std::vector<float> logits(static_cast<size_t>(kV), -100.0f);
    logits[0] = 0.0f;
    logits[7760] = -0.3049f;
    logits[7761] = -1.3363509f;
    const auto draw = topk64_exact_global_pure_temp_sum_and_draw(logits.data(), kV, 0.5);
    CHECK(draw.global_mx == 0.0f);
    CHECK(std::fabs(draw.sum_exp - 2.000000007784268) < 1e-12);
    CHECK(draw.first_tok_cdf < 0.5);
    CHECK(std::fabs(draw.first_tok_cdf - 0.499999998054) < 1e-11);
    CHECK(draw.selected_tok == 7760);
  }
}

void test_host_ram_ple_worker_and_sizing() {
  using namespace vx::spec;

  // 1. Active-row H2D byte sizing (step_input() fix: copy only R active rows, not full rows_cap).
  {
    const size_t ple_off_b = 4096u;
    const size_t ple_stride = 16384u;    // 16 KB/row Host-RAM PLE
    const size_t ple_id_stride = 64u;    // VRAM PLE token IDs
    const size_t rows_cap = 64u;
    const size_t in_bytes = ple_off_b + rows_cap * ple_stride;  // 1,052,672 B

    // No PLE layer -> copy full in_bytes.
    CHECK(ple_active_copy_bytes(in_bytes, ple_off_b, -1, false, ple_id_stride, ple_stride, 1) == in_bytes);
    // Host-RAM PLE, R=1 -> copies only 4096 + 16384 = 20,480 B (51x less than full rows_cap!).
    CHECK(ple_active_copy_bytes(in_bytes, ple_off_b, 18, false, ple_id_stride, ple_stride, 1) == ple_off_b + ple_stride);
    // Host-RAM PLE, R=16 -> copies only 4096 + 16*16384 = 266,240 B.
    CHECK(ple_active_copy_bytes(in_bytes, ple_off_b, 18, false, ple_id_stride, ple_stride, 16) == ple_off_b + 16u * ple_stride);
    // VRAM PLE, R=8 -> uses ple_id_stride.
    CHECK(ple_active_copy_bytes(in_bytes, ple_off_b, 18, true, ple_id_stride, ple_stride, 8) == ple_off_b + 8u * ple_id_stride);
    // Clamp when R exceeds rows_cap.
    CHECK(ple_active_copy_bytes(in_bytes, ple_off_b, 18, false, ple_id_stride, ple_stride, 128) == in_bytes);
  }

  // 2. HostRamPleWorker lifecycle, double-buffered parity overlap, exact gather, and error non-hang guarantee.
  {
    constexpr int64_t kTableRows = 128;
    constexpr size_t kRowBytes = 256;
    std::vector<uint8_t> table(static_cast<size_t>(kTableRows) * kRowBytes);
    for (int64_t r = 0; r < kTableRows; ++r) {
      for (size_t b = 0; b < kRowBytes; ++b) {
        table[static_cast<size_t>(r) * kRowBytes + b] = static_cast<uint8_t>((r * 37 + static_cast<int64_t>(b) * 13) & 0xFF);
      }
    }

    HostRamPleWorker worker;
    CHECK(!worker.active());
    worker.start(-1);
    CHECK(worker.active());

    std::vector<uint8_t> stage[2] = {
        std::vector<uint8_t>(16u * kRowBytes, 0u),
        std::vector<uint8_t>(16u * kRowBytes, 0u),
    };
    uint32_t ready_word = 0u;

    // Submit overlapping double-buffered jobs across 8 epochs (parity 0 and 1 interleaved).
    for (uint32_t ep = 1; ep <= 8; ++ep) {
      const int par = static_cast<int>(ep & 1u);
      HostRamPleWorker::Job job{};
      job.ple_tab = table.data();
      job.ple_table_rows = kTableRows;
      job.ple_row_bytes = kRowBytes;
      job.epoch = ep;
      job.ready_host = &ready_word;
      const int n_rows = 4 + static_cast<int>(ep % 9);
      for (int i = 0; i < n_rows; ++i) {
        const int64_t id = (static_cast<int64_t>(ep) * 11 + i * 7) % kTableRows;
        job.ids.push_back(id);
        job.dsts.push_back(stage[par].data() + static_cast<size_t>(i) * kRowBytes);
      }
      worker.submit(par, std::move(job));
      const auto res = worker.wait_slot(par);
      CHECK(res.ran);
      CHECK(!res.err);
      CHECK(std::atomic_ref<uint32_t>(ready_word).load(std::memory_order_acquire) == ep);
      for (int i = 0; i < n_rows; ++i) {
        const int64_t id = (static_cast<int64_t>(ep) * 11 + i * 7) % kTableRows;
        CHECK(std::memcmp(stage[par].data() + static_cast<size_t>(i) * kRowBytes,
                          table.data() + static_cast<size_t>(id) * kRowBytes, kRowBytes) == 0);
      }
    }

    // Out-of-range row ID MUST still release ready_host (preventing GPU hang!) AND propagate exception via wait_slot().
    {
      HostRamPleWorker::Job bad{};
      bad.ple_tab = table.data();
      bad.ple_table_rows = kTableRows;
      bad.ple_row_bytes = kRowBytes;
      bad.epoch = 99u;
      bad.ready_host = &ready_word;
      bad.ids = {5, kTableRows + 10};
      bad.dsts = {stage[0].data(), stage[0].data() + kRowBytes};
      worker.submit(0, std::move(bad));
      const auto res = worker.wait_slot(0);
      CHECK(res.ran);
      CHECK(res.err != nullptr);
      CHECK(std::atomic_ref<uint32_t>(ready_word).load(std::memory_order_acquire) == 99u);
      bool caught = false;
      try {
        std::rethrow_exception(res.err);
      } catch (const std::runtime_error&) {
        caught = true;
      }
      CHECK(caught);
    }

    worker.stop();
    CHECK(!worker.active());

    // Inline fallback after stop() still copies and releases ready_host cleanly.
    {
      HostRamPleWorker::Job inline_j{};
      inline_j.ple_tab = table.data();
      inline_j.ple_table_rows = kTableRows;
      inline_j.ple_row_bytes = kRowBytes;
      inline_j.epoch = 100u;
      inline_j.ready_host = &ready_word;
      inline_j.ids = {42};
      inline_j.dsts = {stage[1].data()};
      worker.submit(1, std::move(inline_j));
      CHECK(std::atomic_ref<uint32_t>(ready_word).load(std::memory_order_acquire) == 100u);
      CHECK(std::memcmp(stage[1].data(), table.data() + 42u * kRowBytes, kRowBytes) == 0);
    }
  }
}

void test_mistral5_fused_collective_planner() {
  using namespace vx::mistral5;
  using namespace vx::multi;

  constexpr int D = 3072;
  constexpr int D_lat = 768;

  // 1. Single GPU -> BypassSingleGpu.
  {
    const auto t1 = make_topo(1, CommLinkKind::SingleGpu, 80);
    const auto p = plan_m5_fused_collective(t1, M5CollectiveOp::WideResSingleNorm, 1, D, D_lat,
                                            true, false, 4, false);
    CHECK(p.mode == M5FusedArMode::BypassSingleGpu);
    CHECK(!p.is_fused());
  }

  // 2. 2x Pure PCIe P2P -> Tear-free 8B LL8-BF16 + CTA cap <= 8 across R=1..16.
  {
    const auto t2p = make_topo(2, CommLinkKind::PcieP2P, 80);
    for (int R : {1, 2, 4, 8, 16}) {
      const auto p = plan_m5_fused_collective(t2p, M5CollectiveOp::WideResDualNorm, R, D, D_lat,
                                              true, false, 3, false);
      CHECK(p.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
      CHECK(p.is_fused() && p.use_ll8_bf16 && !p.use_ll16_bf16);
      CHECK((D / kM5Ll16BlockElems) % p.ctas_per_row == 0);
      if (R <= 8) CHECK(p.total_ctas <= 8);
      else CHECK(p.ctas_per_row == 1 && !p.use_row_bar);
    }
    const auto p_moe = plan_m5_fused_collective(t2p, M5CollectiveOp::MoeRoutedNorm, 1, D, D_lat,
                                                true, false, 3, false);
    CHECK(p_moe.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
    CHECK(!p_moe.use_row_bar);
    CHECK(p_moe.ctas_per_row == 4);
    CHECK(p_moe.total_ctas == 5);
  }

  // 3. 2x / 3x / 4x NVLink & 5x (4+1) / 6x (4+2) Asymmetric Hybrid -> LL16-BF16 + SM-scaled RowBar.
  for (int w : {2, 3, 4}) {
    for (int sms : {36, 80, 128}) {
      const auto tnv = make_topo(w, CommLinkKind::NvLinkMesh, sms, /*hybrid=*/(w == 4));
      for (int R : {1, 4, 8, 16}) {
        const auto p = plan_m5_fused_collective(tnv, M5CollectiveOp::WideResSingleNorm, R, D, D_lat,
                                                true, false, 4, false);
        CHECK(p.mode == M5FusedArMode::FusedLl16Bf16RowBar);
        CHECK(p.is_fused() && p.use_ll16_bf16 && !p.use_ll8_bf16);
        CHECK((D / kM5Ll16BlockElems) % p.ctas_per_row == 0);
        // Whenever cross-CTA RowBar is active (C > 1), total CTAs MUST fit within SM count (0 deadlock risk!).
        if (p.use_row_bar) CHECK(p.total_ctas <= sms);
      }
      const auto p_moe = plan_m5_fused_collective(tnv, M5CollectiveOp::MoeRoutedNorm, 4, D, D_lat,
                                                  true, false, 4, false);
      CHECK(p_moe.mode == M5FusedArMode::FusedLl16Bf16RowBar);
      CHECK(!p_moe.use_row_bar);
      CHECK(p_moe.total_ctas == 4 * (1 + p_moe.ctas_per_row));

      const auto p_mtp = plan_m5_fused_collective(tnv, M5CollectiveOp::MtpAdd2RmsNorm, 1, D, D_lat,
                                                  true, false, 4, false);
      CHECK(p_mtp.mode == M5FusedArMode::FusedLl16Bf16RowBar);
      CHECK(p_mtp.use_ll16_bf16 && p_mtp.use_row_bar);
    }
  }

  // 4. Exact / Reproducible / HostMailbox / Hierarchical bridge / non-BF16 / out-of-range -> FallbackUnfused.
  {
    const auto t4 = make_topo(4, CommLinkKind::NvLinkMesh, 80);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 4, D, D_lat, true, false, 4, /*det=*/true).mode ==
          M5FusedArMode::FallbackUnfused);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 4, D, D_lat, true, /*is_host=*/true, 4, false).mode ==
          M5FusedArMode::FallbackUnfused);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 4, D, D_lat, true, false, 4, false, /*hier=*/true).mode ==
          M5FusedArMode::FallbackUnfused);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 4, D, D_lat, true, false, /*fp32=*/0, false).mode ==
          M5FusedArMode::FallbackUnfused);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 32, D, D_lat, true, false, 4, false).is_fused());
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 33, D, D_lat, true, false, 4, false).mode ==
          M5FusedArMode::FallbackUnfused);
    CHECK(plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 4, 2562, D_lat, true, false, 4, false).mode ==
          M5FusedArMode::FallbackUnfused);

    // 4b. Flash-422B (D=5632 = 11 * 512, D_lat=1536): D % 192 != 0 -> MUST select FusedLl8Bf16PcieRowBar
    //     across ALL 4 collective ops (WideResSingleNorm, WideResDualNorm, MoeRoutedNorm, MtpAdd2RmsNorm)
    //     with C=11 (R=1..7) / C=1 (R=8..16), block_elems=512, and smem <= 46 KB; VX_M5_FUSED_AR=0 falls back cleanly.
    for (int R : {1, 4, 7, 8, 16}) {
      const auto p_single = plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, R, 5632, 1536,
                                                     true, false, 4, false);
      CHECK(p_single.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
      CHECK(p_single.is_fused() && p_single.use_ll8_bf16 && !p_single.use_ll16_bf16);
      CHECK(p_single.block_elems == 512 && p_single.ctas_per_row > 0 && p_single.total_ctas <= 80);
      CHECK(p_single.ctas_per_row <= kM5RowBarMaxCtas);
      if (R <= 7) CHECK(p_single.ctas_per_row == 11 && p_single.use_row_bar);
      else CHECK(p_single.ctas_per_row == 1 && !p_single.use_row_bar);
      const auto p_dual = plan_m5_fused_collective(t4, M5CollectiveOp::WideResDualNorm, R, 5632, 1536,
                                                   true, false, 4, false);
      CHECK(p_dual.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
      CHECK(p_dual.is_fused() && p_dual.total_ctas <= 80);
      // VX_M5_FUSED_AR=0 (`env_fused_on=false`) MUST cleanly fall back to unfused AR+WideRes+Norm.
      const auto p_off = plan_m5_fused_collective(t4, M5CollectiveOp::WideResDualNorm, R, 5632, 1536,
                                                  true, false, 4, false, false, /*env_fused_on=*/false);
      CHECK(p_off.mode == M5FusedArMode::FallbackUnfused && !p_off.is_fused());
    }
    const auto p_422_moe = plan_m5_fused_collective(t4, M5CollectiveOp::MoeRoutedNorm, 4, 5632, 1536,
                                                    true, false, 4, false);
    CHECK(p_422_moe.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
    CHECK(!p_422_moe.use_row_bar && p_422_moe.is_fused());
    const auto p_422_mtp = plan_m5_fused_collective(t4, M5CollectiveOp::MtpAdd2RmsNorm, 1, 5632, 1536,
                                                    true, false, 4, false);
    CHECK(p_422_mtp.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
    CHECK(p_422_mtp.is_fused() && p_422_mtp.use_row_bar && p_422_mtp.ctas_per_row == 11);

    const auto thm = make_topo(4, CommLinkKind::HostMailbox, 80);
    CHECK(plan_m5_fused_collective(thm, M5CollectiveOp::WideResSingleNorm, 4, D, D_lat, true, false, 3, false).mode ==
          M5FusedArMode::FallbackUnfused);

    // 5. P1-02: Explicit VX_M5_LL128=0 (`force_ll8=true` and/or `ll8_pack_mode=3`) on 4x NVLink MUST select
    //    LL8-BF16 and NEVER silently upgrade to LL16-BF16.
    const auto p_ll8_mode3 = plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 1, D, D_lat,
                                                      true, false, /*ll8_pack_mode=*/3, false);
    CHECK(p_ll8_mode3.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
    CHECK(p_ll8_mode3.use_ll8_bf16 && !p_ll8_mode3.use_ll16_bf16);
    const auto p_ll8_forced = plan_m5_fused_collective(t4, M5CollectiveOp::WideResSingleNorm, 1, D, D_lat,
                                                       true, false, /*ll8_pack_mode=*/4, false, false, true,
                                                       /*force_ll8=*/true);
    CHECK(p_ll8_forced.mode == M5FusedArMode::FusedLl8Bf16PcieRowBar);
    CHECK(p_ll8_forced.use_ll8_bf16 && !p_ll8_forced.use_ll16_bf16);
  }
}

void test_ss4_bounds_and_ll16_default_parity() {
  using namespace vx::multi;

  // Shared SS4 row capacity (kSs4MaxRows == 512 on Volta) prevents g_q8s_ss4 OOB for R > kSs4MaxRows.
  static_assert(kSs4MaxRows == 512, "kSs4MaxRows must match Volta g_q8s_ss4 row capacity");
  CHECK(!ss4_rows_in_bounds(0, 1024));
  CHECK(ss4_rows_in_bounds(1, 1024));
  CHECK(ss4_rows_in_bounds(16, 1024));
  CHECK(ss4_rows_in_bounds(512, 1024));
  CHECK(!ss4_rows_in_bounds(513, 1024));
  CHECK(!ss4_rows_in_bounds(1024, 1024));
  CHECK(ss4_rows_in_bounds(4, 4));
  CHECK(!ss4_rows_in_bounds(5, 4));

  // VX_TP_LL16 canonical parser parity (Volta default = 1; unset == "" == "1"; "0" disables everywhere).
  CHECK(parse_tp_ll16_env(nullptr));
  CHECK(parse_tp_ll16_env(""));
  CHECK(parse_tp_ll16_env("1"));
  CHECK(!parse_tp_ll16_env("0"));
  CHECK(parse_tp_ll16_f16_env(nullptr));
  CHECK(parse_tp_ll16_f16_env(""));
  CHECK(parse_tp_ll16_f16_env("1"));
  CHECK(!parse_tp_ll16_f16_env("0"));

  // Exact regression check: 2x NVLink, H=2560, HC=4, R=1 in Default and Lossless presets.
  const auto t2nv = make_topo(2, CommLinkKind::NvLinkMesh, 80);
  for (bool lossless : {false, true}) {
    const auto p_unset = plan_tpep_collective(t2nv, 1, 2560, 4, false, 0, !lossless, lossless, false, false,
                                              parse_tp_ll16_env(nullptr), parse_tp_ll16_f16_env(nullptr));
    const auto p_one = plan_tpep_collective(t2nv, 1, 2560, 4, false, 0, !lossless, lossless, false, false,
                                            parse_tp_ll16_env("1"), parse_tp_ll16_f16_env(nullptr));
    const auto p_zero = plan_tpep_collective(t2nv, 1, 2560, 4, false, 0, !lossless, lossless, false, false,
                                             parse_tp_ll16_env("0"), parse_tp_ll16_f16_env(nullptr));
    CHECK(p_unset.path == p_one.path);
    CHECK(p_unset.use_ll16_f16 == p_one.use_ll16_f16);
    CHECK(p_unset.path == CollectivePath::NvLinkLl16Generic);
    CHECK(p_unset.use_ll16_f16);
    CHECK(p_zero.path == CollectivePath::HostMailbox);
    CHECK(!p_zero.use_ll16_f16);
  }

  // Codex P0-4: EpDirectPushLL16 MUST live in a dedicated physically disjoint ring (`peer_dp_ll8`),
  // capped at kDirectPushMaxRows == 4 (~1.25 MiB on 4x H=2560), never aliasing 16B `peer_ll8`.
  static_assert(kDirectPushMaxRows == 4, "DirectPush dedicated ring row cap must be 4");
  const size_t dp_b = direct_push_ring_bytes(4, 4, 2560, 4);
  CHECK(dp_b == 4u * 4u * 4u * 2560u * 8u);
  CHECK(direct_push_ring_bytes(4, 64, 2560, 4) == dp_b);  // clamps to kDirectPushMaxRows
  CHECK(direct_push_ring_bytes(1, 4, 2560, 4) == 0u);
  const size_t ll8_b = 4u * 4u * 512u * 2560u * 8u;
  CHECK(!direct_push_ring_disjoint(0x10000000u, dp_b, 0x10000000u, ll8_b));             // aliased base
  CHECK(!direct_push_ring_disjoint(0x10000000u, dp_b, 0x10000000u + dp_b - 8u, ll8_b)); // partial overlap
  CHECK(!direct_push_ring_disjoint(0u, dp_b, 0x20000000u, ll8_b));                      // null base
  CHECK(direct_push_ring_disjoint(0x10000000u, dp_b, 0x10000000u + dp_b, ll8_b));       // adjacent disjoint
  CHECK(direct_push_ring_disjoint(0x30000000u, dp_b, 0x10000000u, ll8_b));              // separated disjoint
}

}  // namespace

int main() {
  test_comm_link_collective_selector();
  test_topk64_lse_merge_and_boundaries();
  test_host_ram_ple_worker_and_sizing();
  test_mistral5_fused_collective_planner();
  test_ss4_bounds_and_ll16_default_parity();
  std::printf("wave1b_policy_fixture: ALL %d CHECKS PASSED\n", g_checks);
  return 0;
}
