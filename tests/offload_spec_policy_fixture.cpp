// offload_spec_policy_fixture.cpp - Deterministic host-only unit tests for vx::spec::OffloadSpecPolicy.
// Verifies Coupon-Collector verify cost scaling, exact topological TreeSpark subtree pruning,
// autoregressive MTP online early-stop & high-confidence extension, Grammar-Jump / Suffix offload caps,
// closed-loop hardware timing & acceptance calibration, zero-regression on all-VRAM GPUs, and NaN/Inf fail-closed.
#include "spec/offload_spec_policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                              \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
      ++g_failures;                                                                        \
    }                                                                                      \
  } while (0)

void test_coupon_collector_and_residency_scaling() {
  vx::spec::OffloadSpecConfig c_ds{};
  c_ds.num_experts = 384;
  c_ds.experts_per_tok = 6;
  c_ds.vram_residency = 0.067;
  vx::spec::OffloadSpecPolicy pol_ds(c_ds);

  CHECK_TRUE(std::abs(pol_ds.coupon_ratio(1) - 1.0) < 1e-12, "coupon_ratio(1) must be 1.0");
  // Exact closed form for m=2: (1 - (1-q)^2)/q = 2 - q = 2 - 6/384 = 1.984375
  const double q_ds = 6.0 / 384.0;
  CHECK_TRUE(std::abs(pol_ds.coupon_ratio(2) - (2.0 - q_ds)) < 1e-12, "coupon_ratio(2) exact");
  double prev = 1.0;
  for (int m = 2; m <= 16; ++m) {
    const double cur = pol_ds.coupon_ratio(m);
    CHECK_TRUE(cur > prev && cur < static_cast<double>(m), "coupon_ratio strictly increasing & sublinear");
    prev = cur;
  }

  // Verify smooth residency transition: all-VRAM GPU has near-flat verify cost slope (~0.015).
  vx::spec::OffloadSpecConfig c_res = c_ds;
  c_res.vram_residency = 1.0;
  vx::spec::OffloadSpecPolicy pol_res(c_res);
  CHECK_TRUE(!pol_res.is_offload_active(), "r=1.0 must not trigger offload caps");
  CHECK_TRUE(pol_res.effective_prior_slope() < 0.02, "r=1.0 slope must be near flat");
  CHECK_TRUE(pol_ds.effective_prior_slope() > 0.35, "r=0.067 slope must reflect cold MoE penalty");
  CHECK_TRUE(pol_ds.verify_rel_cost(8) > 3.0 * pol_res.verify_rel_cost(8) / 2.0,
             "offload M=8 verify cost must substantially exceed resident M=8");
}

void test_treespark_pruning_ds41_physics() {
  // Real RTX 5090 DeepSeek-V4.1 6.7% VRAM residency telemetry:
  // AR = 43.6 ms, M=7 -> ~159 ms (~3.65x AR) => slope_rel ~ 0.45.
  vx::spec::OffloadSpecConfig cfg{};
  cfg.num_experts = 384;
  cfg.experts_per_tok = 6;
  cfg.vram_residency = 0.067;
  cfg.fixed_cost_frac = 0.25;
  cfg.cold_slope_scale = 0.65;
  cfg.draft_base_rel = 0.0;  // DSpark already sunk at verify-end
  cfg.draft_step_rel = 0.0;
  cfg.probe_interval = 4;
  vx::spec::OffloadSpecPolicy pol(cfg);

  // Calibrate timing directly with real 67446209 measurements
  for (int i = 0; i < 6; ++i) pol.observe_step_timing(1, 43.6);
  for (int i = 0; i < 8; ++i) pol.observe_step_timing(7, 159.0);
  CHECK_TRUE(std::abs(pol.ar_ms_estimate() - 43.6) < 0.5, "AR ms EMA tracks 43.6 ms");
  CHECK_TRUE(pol.learned_slope_rel() > 0.38 && pol.learned_slope_rel() < 0.55,
             "learned slope matches 67446209 verify curve");

  // Case 1: Hard prose branching TreeSpark tree (p_1 = 0.28, p_2 = 0.18, siblings low)
  // Previously forced M=7 -> 3.67x slower verify for E[tau]=1.5 -> 0.95x AR regression!
  // OffloadSpecPolicy MUST collapse to M=1 (pure AR) to guarantee >=1.00x AR!
  const int8_t par_branch[8] = {-1, 0, 1, 0, 2, 1, 3, 4};
  const float lp_prose[8] = {
      0.0f,
      std::log(0.28f),
      std::log(0.28f * 0.25f),
      std::log(0.18f),
      std::log(0.28f * 0.25f * 0.20f),
      std::log(0.28f * 0.15f),
      std::log(0.18f * 0.20f),
      std::log(0.28f * 0.25f * 0.20f * 0.15f),
  };
  const auto r_prose = pol.prune_tree(8, par_branch, lp_prose, 8, /*is_greedy=*/true, 0.0, true, false);
  CHECK_TRUE(r_prose.keep_m == 1, "low-confidence prose tree must collapse to M=1 AR");
  CHECK_TRUE(r_prose.old_idx[0] == 0 && r_prose.parent[0] == -1, "root invariant on collapse");

  // Periodic lossless probe must fire after probe_interval consecutive AR skips!
  bool saw_probe = false;
  for (int step = 0; step < 6; ++step) {
    const auto rp = pol.prune_tree(8, par_branch, lp_prose, 8, true, 0.0, true, false);
    if (rp.probed) {
      saw_probe = true;
      CHECK_TRUE(rp.keep_m == 2, "probe must test exactly 1 draft token (M=2)");
      CHECK_TRUE(rp.old_idx[1] == 1 && rp.parent[1] == 0, "probe must pick highest-prob root child");
      break;
    }
  }
  CHECK_TRUE(saw_probe, "periodic lossless probe must fire after probe_interval skips");

  // Case 2: High-confidence structured/code branching tree (chain 0->1->2->4->7 has p_edge=0.95, side branches weak)
  const float lp_code[8] = {
      0.0f,
      std::log(0.95f),
      std::log(0.95f * 0.94f),
      std::log(0.03f),
      std::log(0.95f * 0.94f * 0.93f),
      std::log(0.02f),
      std::log(0.03f * 0.50f),
      std::log(0.95f * 0.94f * 0.93f * 0.92f),
  };
  const auto r_code = pol.prune_tree(8, par_branch, lp_code, 8, true, 0.0, true, false);
  CHECK_TRUE(r_code.keep_m == 5, "high-conf tree must keep the 4 strong chain nodes and drop 3 weak branches");
  // Verify topological validity and exact subset {0, 1, 2, 4, 7}
  for (int i = 1; i < r_code.keep_m; ++i) {
    CHECK_TRUE(r_code.parent[i] >= 0 && r_code.parent[i] < i, "pruned tree must be topologically sorted");
    CHECK_TRUE(r_code.old_idx[i] != 3 && r_code.old_idx[i] != 5 && r_code.old_idx[i] != 6,
               "weak side branches must be pruned before strong main chain");
  }

  // Case 3: All-VRAM GPU (r=1.0) keeps full branching tree (zero regression on resident H100/8x5090!)
  vx::spec::OffloadSpecConfig cfg_res = cfg;
  cfg_res.vram_residency = 1.0;
  vx::spec::OffloadSpecPolicy pol_res(cfg_res);
  const auto r_res = pol_res.prune_tree(8, par_branch, lp_prose, 8, true, 0.0, true, false);
  CHECK_TRUE(r_res.keep_m >= 6, "all-VRAM resident GPU must keep aggressive branching tree");
}

void test_mistral5_mtp_chain_step_and_forced_caps() {
  // Real RTX 5090 Mistral 5 Flash 422B (7.0% VRAM residency):
  // AR = 25.5 ms, R=4 verify = 48.0 ms (~1.88x AR), Q4 draft LM = 0.9 ms/step (~0.035x AR).
  vx::spec::OffloadSpecConfig cfg{};
  cfg.num_experts = 512;
  cfg.experts_per_tok = 8;
  cfg.vram_residency = 0.070;
  cfg.fixed_cost_frac = 0.24;
  cfg.cold_slope_scale = 0.62;
  cfg.draft_base_rel = 0.0;
  cfg.draft_step_rel = 0.035;
  cfg.probe_interval = 6;
  vx::spec::OffloadSpecPolicy pol(cfg);

  for (int i = 0; i < 6; ++i) pol.observe_step_timing(1, 25.5);
  for (int i = 0; i < 6; ++i) pol.observe_step_timing(4, 48.0, 2.7, 3);

  // 1. Low-confidence prose step 1 (p = 0.18): MUST abort to R=1 AR (DropLastAndStop)!
  const auto d_low = pol.eval_chain_step(1, 1.0, 1.0, 0.18, 6, true, 0.0, true);
  CHECK_TRUE(d_low.action == vx::spec::ChainStepAction::DropLastAndStop,
             "low-prob step 1 must drop draft and run R=1 AR");

  // Brief 2-token hiccup must NOT hibernate prematurely, while sustained low-prob prose drives d=0!
  pol.observe_draft_abort(0.18, true, 0.0);
  pol.observe_draft_abort(0.18, true, 0.0);
  CHECK_TRUE(pol.recommend_initial_depth(6, true, false) >= 1,
             "brief 2-token hiccup must not trigger premature AR hibernation");
  for (int i = 0; i < 18; ++i) pol.observe_draft_abort(0.18, true, 0.0);
  CHECK_TRUE(pol.recommend_initial_depth(6, true, false) == 0,
             "sustained low-prob prose must recommend d=0 to skip MtpTrunk");

  // 2. High-confidence structured/code chain (p = 0.96 per token): MUST extend to d >= 4!
  pol.reset_request();
  for (int i = 0; i < 5; ++i) pol.observe_acceptance(4, 4, 3.6, true);
  double etau = 1.0, surv = 1.0;
  int drafted = 0;
  for (int s = 1; s <= 6; ++s) {
    const auto d = pol.eval_chain_step(s, etau, surv, 0.96, 6, true, 0.0, true);
    if (d.action == vx::spec::ChainStepAction::DropLastAndStop) break;
    ++drafted;
    surv *= pol.calibrated_token_prob(0.96, true, 0.0);
    etau = d.cur_etau;
    if (d.action == vx::spec::ChainStepAction::StopKeep) break;
  }
  CHECK_TRUE(drafted >= 4, "high-confidence chain must dynamically extend beyond fixed d=3");

  // 3. Mid-confidence chain (p_1 = 0.85, p_2 = 0.20): MUST keep token 1 and drop token 2!
  const auto d_m1 = pol.eval_chain_step(1, 1.0, 1.0, 0.85, 6, true, 0.0, true);
  CHECK_TRUE(d_m1.action != vx::spec::ChainStepAction::DropLastAndStop, "p=0.85 step 1 must be kept");
  const double surv1 = pol.calibrated_token_prob(0.85, true, 0.0);
  const auto d_m2 = pol.eval_chain_step(2, d_m1.cur_etau, surv1, 0.20, 6, true, 0.0, true);
  CHECK_TRUE(d_m2.action == vx::spec::ChainStepAction::DropLastAndStop,
             "p=0.20 step 2 after p=0.85 step 1 must drop unprofitable tail token");

  // 4. Grammar Jump offload cap (fixing en_guided R=12..16 -> 99.1 ms spike!)
  const int gj_cap_off = pol.optimal_forced_draft_cap(15, 0.99);
  CHECK_TRUE(gj_cap_off >= 3 && gj_cap_off <= 6,
             "7% VRAM offload must cap Grammar Jump to [3, 6] drafts (R <= 7)");

  // Resident GPU keeps full Grammar Jump cap (zero regression!)
  vx::spec::OffloadSpecConfig cfg_res = cfg;
  cfg_res.vram_residency = 1.0;
  vx::spec::OffloadSpecPolicy pol_res(cfg_res);
  CHECK_TRUE(pol_res.optimal_forced_draft_cap(15, 0.99) == 15,
             "resident GPU must keep full Grammar Jump cap");

  // 5. Online 2x2 WLS slope recovery WITHOUT any m=1 AR step (no circular prior lock-in!)
  // Start with inflated prior (slope ~ 0.45), feed real host with true AR=25ms, true slope=0.20 at m in {2, 5}.
  vx::spec::OffloadSpecConfig cfg_wls = cfg;
  cfg_wls.cold_slope_scale = 0.62;  // prior ~ 0.45
  vx::spec::OffloadSpecPolicy pol_wls(cfg_wls);
  for (int i = 0; i < 8; ++i) {
    const int m = (i & 1) ? 5 : 2;
    const double true_ms = 25.0 * (1.0 + 0.20 * (pol_wls.coupon_ratio(m) - 1.0));
    pol_wls.observe_step_timing(m, true_ms, 0.8 * (m - 1), m - 1);
  }
  CHECK_TRUE(std::abs(pol_wls.ar_ms_estimate() - 25.0) < 1.5,
             "2x2 WLS must recover unbiased AR intercept without any m=1 step");
  CHECK_TRUE(pol_wls.learned_slope_rel() < 0.28,
             "2x2 WLS must converge from 0.45 prior down toward true 0.20 slope");
}

void test_calibration_and_fail_closed_safety() {
  vx::spec::OffloadSpecConfig cfg{};
  cfg.vram_residency = 0.07;
  vx::spec::OffloadSpecPolicy pol(cfg);

  // Separate greedy vs sampled calibration
  const double g0 = pol.calibration_factor(true);
  const double s0 = pol.calibration_factor(false);
  for (int i = 0; i < 10; ++i) pol.observe_acceptance(4, 1, 3.0, false);
  CHECK_TRUE(pol.calibration_factor(false) < s0, "sampled overconfidence must decrease cal_sampled");
  CHECK_TRUE(std::abs(pol.calibration_factor(true) - g0) < 1e-12, "greedy calibration must stay isolated");

  // NaN / Inf / invalid inputs MUST fail closed without NaN outputs or OOB
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  pol.observe_step_timing(1, nan_f);
  pol.observe_step_timing(4, inf_f, nan_f, 3);
  pol.observe_step_timing(4, -5.0);
  CHECK_TRUE(std::isfinite(pol.learned_slope_rel()) && pol.learned_slope_rel() > 0.0,
             "NaN/Inf/negative timings must be ignored safely");

  const int8_t bad_par[4] = {-1, 0, 5, -2};  // out-of-range parents for nodes 2, 3
  const float bad_lp[4] = {0.0f, nan_f, inf_f, -1.0f};
  const auto r_bad = pol.prune_tree(4, bad_par, bad_lp, 4, true);
  CHECK_TRUE(r_bad.keep_m == 1 && std::isfinite(r_bad.pred_etau) && std::isfinite(r_bad.pred_tps_rel),
             "corrupt tree & NaN log_probs must fail closed to M=1");

  const auto d_nan = pol.eval_chain_step(1, 1.0, 1.0, nan_f, 4, true, nan_f, true);
  CHECK_TRUE(d_nan.action == vx::spec::ChainStepAction::DropLastAndStop && std::isfinite(d_nan.cur_tps_rel),
             "NaN draft confidence must fail closed to DropLastAndStop");

  // Disabled policy passes through full tree / full chain
  vx::spec::OffloadSpecConfig cfg_off = cfg;
  cfg_off.enabled = false;
  vx::spec::OffloadSpecPolicy pol_off(cfg_off);
  const int8_t lin_par[4] = {-1, 0, 1, 2};
  const float lin_lp[4] = {0.0f, -5.0f, -10.0f, -15.0f};
  const auto r_off = pol_off.prune_tree(4, lin_par, lin_lp, 4, true);
  CHECK_TRUE(r_off.keep_m == 4, "disabled policy must pass through full tree");
}

}  // namespace

int main() {
  test_coupon_collector_and_residency_scaling();
  test_treespark_pruning_ds41_physics();
  test_mistral5_mtp_chain_step_and_forced_caps();
  test_calibration_and_fail_closed_safety();

  if (g_failures > 0) {
    std::fprintf(stderr, "vx-offload-spec-policy-fixture: %d FAILURE(S)\n", g_failures);
    return 1;
  }
  std::printf("vx-offload-spec-policy-fixture: ALL PASS\n");
  return 0;
}
