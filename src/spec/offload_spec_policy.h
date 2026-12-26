#pragma once
// offload_spec_policy.h - Unified Closed-Loop Offload-Aware Speculative Decoding Controller.
//
// Pure host-only C++ header (zero CUDA dependencies) shared by DeepSeek-V4.1 (`Pack #DS5`)
// and Mistral 5 Flash (`Pack #5L`) as well as host-only unit tests (`vx-offload-spec-policy-fixture`).
//
// Physics:
//   On partially VRAM-resident MoE models (e.g. 6.7-7.6% VRAM residency on 1x RTX 5090 32 GB),
//   verifying M speculative tokens explodes unique cold experts per layer via the coupon-collector curve:
//       U(M) = (1 - r_vram) * E * (1 - (1 - K_top / E)^M)
//   so verify latency scales roughly linearly with U(M) rather than staying flat as on all-VRAM GPUs.
//   This controller maintains an online-calibrated cost model T_hat(M) and survival probability model
//   E[tau(M)] to maximize exact lossless expected throughput E[tau(M)] / T_hat(M):
//     - Tree/chain post-draft optimal pruning (`prune_tree`) for block-parallel drafters (DSpark / TreeSpark).
//     - Step-by-step online early-stop + high-confidence extension (`eval_chain_step`) for autoregressive
//       MTP drafters (Mistral 5 native MTP) using zero-extra-sync GPU softmax confidence.
//     - Offload-aware forced-jump / suffix caps (`optimal_forced_draft_cap`) eliminating R=12+ cold spikes.
//     - 100% lossless: modifies ONLY draft count/structure; target verification distribution is untouched.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace vx::spec {

struct OffloadSpecConfig {
  int num_experts = 384;          // Total routed experts per MoE layer (384 for DS4.1, 512 for Mistral 5)
  int experts_per_tok = 6;        // Active routed experts per token (6 for DS4.1, 8 for Mistral 5)
  double vram_residency = 1.0;    // Fraction of routed experts resident in VRAM [0, 1]
  double fixed_cost_frac = 0.25;  // Prior fraction of AR step time spent in dense+attn+hot+overhead
  double cold_slope_scale = 0.55; // Prior marginal cold-MoE slope per normalized unique cold expert unit
  double draft_base_rel = 0.0;    // Fixed per-window draft overhead relative to AR (e.g. block-parallel DSpark)
  double draft_step_rel = 0.04;   // Per-draft-step overhead relative to AR (e.g. sequential MTP step)
  int probe_interval = 6;         // Max consecutive AR-only skips before forcing a 1-token lossless probe
  bool enabled = true;
};

struct TreePruneResult {
  static constexpr int kMaxNodes = 16;
  int keep_m = 1;                       // Optimal node count in [1, M_in] (1 = root-only AR)
  std::array<int8_t, kMaxNodes> old_idx{}; // New node i -> original node index old_idx[i] (topological)
  std::array<int8_t, kMaxNodes> parent{};  // New parent index (-1 for root 0)
  double pred_etau = 1.0;
  double pred_tps_rel = 1.0;
  bool probed = false;
};

enum class ChainStepAction : uint8_t {
  Continue = 0,       // Keep current draft token and run another draft step
  StopKeep = 1,       // Keep current draft token and stop drafting (verify now)
  DropLastAndStop = 2 // Drop the just-drafted low-confidence token and verify the shorter prefix (or AR if 0 left)
};

struct ChainStepDecision {
  ChainStepAction action = ChainStepAction::StopKeep;
  double cur_etau = 1.0;
  double cur_tps_rel = 1.0;
  double next_tps_rel = 0.0;
};

class OffloadSpecPolicy {
 public:
  explicit OffloadSpecPolicy(const OffloadSpecConfig& cfg = {}) { configure(cfg); }

  void configure(const OffloadSpecConfig& cfg) {
    cfg_ = cfg;
    cfg_.num_experts = std::max(1, cfg_.num_experts);
    cfg_.experts_per_tok = std::clamp(cfg_.experts_per_tok, 1, cfg_.num_experts);
    cfg_.vram_residency = std::isfinite(cfg_.vram_residency) ? std::clamp(cfg_.vram_residency, 0.0, 1.0) : 1.0;
    cfg_.fixed_cost_frac = std::isfinite(cfg_.fixed_cost_frac) ? std::clamp(cfg_.fixed_cost_frac, 0.05, 0.98) : 0.25;
    cfg_.cold_slope_scale = std::isfinite(cfg_.cold_slope_scale) ? std::clamp(cfg_.cold_slope_scale, 0.0, 2.0) : 0.55;
    cfg_.draft_base_rel = std::isfinite(cfg_.draft_base_rel) ? std::clamp(cfg_.draft_base_rel, 0.0, 2.0) : 0.0;
    cfg_.draft_step_rel = std::isfinite(cfg_.draft_step_rel) ? std::clamp(cfg_.draft_step_rel, 0.0, 1.0) : 0.04;
    cfg_.probe_interval = std::clamp(cfg_.probe_interval, 1, 64);
    reset_request();
    reset_timing();
  }

  const OffloadSpecConfig& config() const { return cfg_; }

  bool is_offload_active() const { return cfg_.enabled && (cfg_.vram_residency < 0.88); }

  // Reset per-request acceptance/probe state (keeps learned host hardware timing across requests!).
  void reset_request() {
    cal_greedy_ = 1.0;
    cal_sampled_ = 0.85;
    p_step_ema_ = 0.72;
    consec_ar_skips_ = 0;
  }

  void reset_timing() {
    ar_ms_ema_ = 0.0;
    slope_rel_ema_ = effective_prior_slope();
    draft_step_rel_ema_ = cfg_.draft_step_rel;
    n_ar_obs_ = 0;
    n_ver_obs_ = 0;
    reg_w_ = 0.0;
    reg_x_ = 0.0;
    reg_xx_ = 0.0;
    reg_y_ = 0.0;
    reg_xy_ = 0.0;
  }

  // Normalized coupon-collector unique-expert ratio U(M) / U(1) for M verified tokens.
  // Exact for uniform routing over E experts with K_top active per token:
  //   rho(1) = 1.0, rho(M) = (1 - (1 - K_top/E)^M) / (K_top/E).
  double coupon_ratio(int m) const {
    if (m <= 1) return 1.0;
    const double q = static_cast<double>(cfg_.experts_per_tok) / static_cast<double>(cfg_.num_experts);
    if (q >= 1.0) return 1.0;
    const double p_miss = 1.0 - q;
    return (1.0 - std::pow(p_miss, static_cast<double>(m))) / q;
  }

  // Prior marginal verify cost slope per extra normalized unique cold expert unit.
  // Smoothly approaches ~0.015 on all-VRAM resident GPUs so resident deployments stay maximally aggressive.
  double effective_prior_slope() const {
    const double cold_frac = (1.0 - cfg_.vram_residency) * (1.0 - cfg_.fixed_cost_frac);
    return 0.015 + cold_frac * cfg_.cold_slope_scale;
  }

  double learned_slope_rel() const { return slope_rel_ema_; }
  double ar_ms_estimate() const { return ar_ms_ema_; }
  double calibration_factor(bool is_greedy) const { return is_greedy ? cal_greedy_ : cal_sampled_; }
  double step_accept_ema() const { return p_step_ema_; }

  // Relative target-verify latency T_ver(M) / T_AR (excluding draft overhead).
  double verify_rel_cost(int m) const {
    if (m <= 1) return 1.0;
    const double rho = coupon_ratio(m);
    return 1.0 + slope_rel_ema_ * (rho - 1.0);
  }

  // Relative total window latency (verify + draft) / T_AR.
  double total_rel_cost(int m, int n_draft_steps, bool include_draft_base = true) const {
    if (m <= 1 && n_draft_steps <= 0) return 1.0;
    const double d_base = (include_draft_base && n_draft_steps > 0) ? cfg_.draft_base_rel : 0.0;
    const double d_steps = static_cast<double>(std::max(0, n_draft_steps)) * draft_step_rel_ema_;
    return verify_rel_cost(m) + d_base + d_steps;
  }

  // Feed measured wall-clock timing (in ms) from an executed AR (`m == 1`) or verify (`m >= 2`) window.
  // Uses exponentially weighted 2x2 linear regression over (x = coupon_ratio(m) - 1, y = verify_ms)
  // so both `ar_ms_ema_` (intercept) and `slope_rel_ema_` (B/A) converge without circular prior lock-in,
  // even when no `m == 1` AR step has executed yet!
  void observe_step_timing(int m, double verify_ms, double draft_ms = 0.0, int n_draft_steps = 0) {
    if (!std::isfinite(verify_ms) || verify_ms <= 0.05 || verify_ms > 60000.0) return;
    const double x = (m <= 1) ? 0.0 : (coupon_ratio(m) - 1.0);
    constexpr double kGamma = 0.92;
    reg_w_ = kGamma * reg_w_ + 1.0;
    reg_x_ = kGamma * reg_x_ + x;
    reg_xx_ = kGamma * reg_xx_ + x * x;
    reg_y_ = kGamma * reg_y_ + verify_ms;
    reg_xy_ = kGamma * reg_xy_ + x * verify_ms;

    if (m <= 1) {
      if (n_ar_obs_ == 0) {
        ar_ms_ema_ = verify_ms;
      } else {
        const double a = (n_ar_obs_ < 6) ? 0.35 : 0.15;
        ar_ms_ema_ = (1.0 - a) * ar_ms_ema_ + a * verify_ms;
      }
      ++n_ar_obs_;
    } else {
      ++n_ver_obs_;
    }

    const double var_x = reg_xx_ - (reg_x_ * reg_x_) / std::max(1e-9, reg_w_);
    if (reg_w_ >= 1.8 && var_x > 0.15) {
      // Exact WLS slope B and intercept A from distinct m observations (no circular bootstrap!)
      const double b_ols = (reg_xy_ - (reg_x_ * reg_y_) / reg_w_) / var_x;
      const double a_ols = (reg_y_ - b_ols * reg_x_) / reg_w_;
      if (std::isfinite(a_ols) && std::isfinite(b_ols) && a_ols > 0.05) {
        if (n_ar_obs_ == 0) ar_ms_ema_ = a_ols;
        const double ref_a = (n_ar_obs_ > 0 && ar_ms_ema_ > 0.05) ? ar_ms_ema_ : a_ols;
        const double raw_slope = std::clamp(b_ols / ref_a, 0.01, 1.25);
        const double w_data = var_x / (var_x + 0.60);
        const double target_slope = (1.0 - w_data) * effective_prior_slope() + w_data * raw_slope;
        slope_rel_ema_ = 0.70 * slope_rel_ema_ + 0.30 * target_slope;
      }
    } else if (m > 1 && n_ar_obs_ > 0 && ar_ms_ema_ > 0.05 && x > 0.25) {
      const double obs_rel = verify_ms / ar_ms_ema_;
      const double obs_slope = std::clamp((obs_rel - 1.0) / x, 0.01, 1.25);
      const double a = (n_ver_obs_ < 8) ? 0.25 : 0.12;
      slope_rel_ema_ = (1.0 - a) * slope_rel_ema_ + a * obs_slope;
    } else if (m > 1 && n_ar_obs_ == 0 && x > 0.25) {
      const double est_rel = verify_rel_cost(m);
      if (est_rel > 0.5) ar_ms_ema_ = verify_ms / est_rel;
    }

    if (n_draft_steps > 0 && std::isfinite(draft_ms) && draft_ms >= 0.0 && ar_ms_ema_ > 0.05) {
      const double per_step_rel = std::clamp((draft_ms / static_cast<double>(n_draft_steps)) / ar_ms_ema_, 0.0, 0.50);
      draft_step_rel_ema_ = 0.80 * draft_step_rel_ema_ + 0.20 * per_step_rel;
    }
  }

  // Feed observed speculative verification outcome to calibrate probability predictions online.
  //   drafted_nodes: total draft tokens verified (`M - 1`, >= 1)
  //   accepted_drafts: accepted draft tokens (`n_acc - 1`, in [0, drafted_nodes])
  //   predicted_drafts: predicted expected accepted drafts (`pred_etau - 1.0`)
  void observe_acceptance(int drafted_nodes, int accepted_drafts, double predicted_drafts, bool is_greedy) {
    if (drafted_nodes <= 0) return;
    const int acc = std::clamp(accepted_drafts, 0, drafted_nodes);
    const int trials = std::min(drafted_nodes, acc + 1);
    const double p_obs = static_cast<double>(acc) / static_cast<double>(std::max(1, trials));
    // Trial-weighted smoothing (~12-trial effective window) prevents 1-token Bernoulli noise from
    // triggering premature AR hibernation while still tracking real workload transitions rapidly.
    const double a_p = std::clamp(0.08 * static_cast<double>(std::min(trials, 3)), 0.08, 0.24);
    p_step_ema_ = std::clamp((1.0 - a_p) * p_step_ema_ + a_p * p_obs, 0.05, 0.99);

    if (std::isfinite(predicted_drafts) && predicted_drafts >= 0.15) {
      // Unbiased Robbins-Monro stochastic approximation targeting E[acc] == E[predicted_drafts]
      // (zero Jensen / clamp-asymmetry downward bias across arbitrary chain/tree depths!).
      const double err = static_cast<double>(acc) - predicted_drafts;
      const double step = std::clamp(0.08 * err / (predicted_drafts + 1.0), -0.10, 0.10);
      double& cal = is_greedy ? cal_greedy_ : cal_sampled_;
      cal = std::clamp(cal * std::exp(step), 0.45, 1.25);
    }
  }

  // Feed a step-0 draft abort (DropLastAndStop on the first draft token -> R=1 AR) so sustained
  // low-confidence prose lowers p_step_ema_ smoothly and skips even MtpTrunk until the periodic probe!
  void observe_draft_abort(double p_raw, bool is_greedy, double relax_r = 0.0) {
    const double p_cal = calibrated_token_prob(p_raw, is_greedy, relax_r);
    p_step_ema_ = std::clamp(0.90 * p_step_ema_ + 0.10 * p_cal, 0.05, 0.99);
  }

  // Calibrated single-token acceptance probability from raw draft probability p_raw in [0, 1].
  double calibrated_token_prob(double p_raw, bool is_greedy, double relax_r = 0.0) const {
    if (!std::isfinite(p_raw) || p_raw <= 0.0) return 0.0;
    const double p_clamped = std::clamp(p_raw, 0.0, 1.0);
    const double rr = (is_greedy && std::isfinite(relax_r) && relax_r > 0.0) ? std::clamp(relax_r, 0.0, 1.0) : 0.0;
    const double p_rel = std::min(1.0, p_clamped + (1.0 - p_clamped) * rr);
    const double cal = calibration_factor(is_greedy);
    return std::clamp(p_rel * cal, 0.0, 0.999);
  }

  // Exact optimal rooted-subtree pruner for block-parallel drafters (DSpark / TreeSpark).
  //
  // Given an input draft tree of `M_in` nodes (root 0, parent[u] in [0, u-1]) and per-node cumulative
  // log-probability `log_prob_in[u] <= 0` (exact joint probability P(path from root to u)):
  //   By linearity of expectation over mutually exclusive sibling subtrees,
  //       E[tau(S)] = 1 + sum_{u in S \ {0}} q_u
  //   is EXACT for any valid rooted prefix subtree S.
  //   We grow S in topological best-first order of calibrated q_u and select the EXACT global argmax
  //       m* = argmax_{m in [1..max_m]} E[tau(S_m)] / T_total(m).
  TreePruneResult prune_tree(int M_in, const int8_t* parent_in, const float* log_prob_in,
                             int max_m, bool is_greedy, double relax_r = 0.0,
                             bool allow_zero_draft = true, bool include_draft_base = true) {
    TreePruneResult res{};
    res.keep_m = 1;
    res.old_idx[0] = 0;
    res.parent[0] = -1;
    res.pred_etau = 1.0;
    res.pred_tps_rel = 1.0;

    const int eff_max = std::clamp(std::min(M_in, max_m), 1, TreePruneResult::kMaxNodes);
    if (eff_max <= 1 || !parent_in || !log_prob_in) return res;

    std::array<int8_t, TreePruneResult::kMaxNodes> depth{};
    std::array<double, TreePruneResult::kMaxNodes> q_node{};
    std::array<uint8_t, TreePruneResult::kMaxNodes> valid{};
    depth[0] = 0;
    q_node[0] = 1.0;
    valid[0] = 1u;

    const double cal = calibration_factor(is_greedy);
    const double rr = (is_greedy && std::isfinite(relax_r) && relax_r > 0.0) ? std::clamp(relax_r, 0.0, 1.0) : 0.0;

    for (int u = 1; u < eff_max; ++u) {
      const int p = static_cast<int>(parent_in[u]);
      if (p < 0 || p >= u || !valid[static_cast<size_t>(p)]) {
        valid[static_cast<size_t>(u)] = 0u;
        continue;
      }
      valid[static_cast<size_t>(u)] = 1u;
      depth[static_cast<size_t>(u)] = static_cast<int8_t>(depth[static_cast<size_t>(p)] + 1);
      const float lp_f = log_prob_in[u];
      double p_cum = 0.0;
      if (std::isfinite(lp_f)) {
        const double lp = std::clamp(static_cast<double>(lp_f), -30.0, 0.0);
        p_cum = std::exp(lp);
      }
      // Recover per-edge conditional probability relative to parent for accurate calibration & relax rescue.
      double p_parent_raw = 1.0;
      if (p > 0 && std::isfinite(log_prob_in[p])) {
        p_parent_raw = std::exp(std::clamp(static_cast<double>(log_prob_in[p]), -30.0, 0.0));
      }
      const double p_cond = (p_parent_raw > 1e-9) ? std::clamp(p_cum / p_parent_raw, 0.0, 1.0) : 0.0;
      const double p_edge = std::clamp((p_cond + (1.0 - p_cond) * rr) * cal, 0.0, 0.999);
      q_node[static_cast<size_t>(u)] = q_node[static_cast<size_t>(p)] * p_edge;
    }

    // Build topological best-first prefix ordering: always add the highest-q valid frontier node whose parent is chosen.
    std::array<int8_t, TreePruneResult::kMaxNodes> chosen_old{};
    std::array<int8_t, TreePruneResult::kMaxNodes> chosen_new_par{};
    std::array<int8_t, TreePruneResult::kMaxNodes> new_idx_of{};
    new_idx_of.fill(-1);
    chosen_old[0] = 0;
    chosen_new_par[0] = -1;
    new_idx_of[0] = 0;

    std::array<double, TreePruneResult::kMaxNodes> prefix_etau{};
    prefix_etau[0] = 1.0;
    int n_ordered = 1;

    while (n_ordered < eff_max) {
      int best_u = -1;
      double best_q = -1.0;
      for (int u = 1; u < eff_max; ++u) {
        if (!valid[static_cast<size_t>(u)] || new_idx_of[static_cast<size_t>(u)] >= 0) continue;
        const int p = static_cast<int>(parent_in[u]);
        if (new_idx_of[static_cast<size_t>(p)] < 0) continue;
        if (q_node[static_cast<size_t>(u)] > best_q) {
          best_q = q_node[static_cast<size_t>(u)];
          best_u = u;
        }
      }
      if (best_u < 0) break;
      const int p_old = static_cast<int>(parent_in[best_u]);
      chosen_old[static_cast<size_t>(n_ordered)] = static_cast<int8_t>(best_u);
      chosen_new_par[static_cast<size_t>(n_ordered)] = new_idx_of[static_cast<size_t>(p_old)];
      new_idx_of[static_cast<size_t>(best_u)] = static_cast<int8_t>(n_ordered);
      prefix_etau[static_cast<size_t>(n_ordered)] = prefix_etau[static_cast<size_t>(n_ordered - 1)] + best_q;
      ++n_ordered;
    }

    if (!cfg_.enabled) {
      res.keep_m = n_ordered;
      for (int i = 0; i < n_ordered; ++i) {
        res.old_idx[static_cast<size_t>(i)] = chosen_old[static_cast<size_t>(i)];
        res.parent[static_cast<size_t>(i)] = chosen_new_par[static_cast<size_t>(i)];
      }
      res.pred_etau = prefix_etau[static_cast<size_t>(n_ordered - 1)];
      res.pred_tps_rel = res.pred_etau / total_rel_cost(n_ordered, n_ordered - 1, include_draft_base);
      return res;
    }

    const int start_m = allow_zero_draft ? 1 : std::min(2, n_ordered);
    int best_m = start_m;
    double best_score = -1.0;
    for (int m = start_m; m <= n_ordered; ++m) {
      const double etau = prefix_etau[static_cast<size_t>(m - 1)];
      // Note: When `include_draft_base == false`, draft was already computed at end of previous step (sunk cost);
      // when `true`, we compare full steady-state throughput including draft amortization!
      const double cost = total_rel_cost(m, (m > 1) ? (m - 1) : 0, include_draft_base);
      const double score = etau / std::max(0.05, cost);
      if (score > best_score + 1e-9) {
        best_score = score;
        best_m = m;
      }
    }

    // Periodic 1-token exploration probe so consecutive AR skips recover instantly on prose -> code transitions.
    if (best_m == 1 && n_ordered >= 2 && allow_zero_draft) {
      if (consec_ar_skips_ >= cfg_.probe_interval) {
        consec_ar_skips_ = 0;
        best_m = 2;
        res.probed = true;
      } else {
        ++consec_ar_skips_;
      }
    } else if (best_m > 1) {
      consec_ar_skips_ = 0;
    }

    res.keep_m = best_m;
    for (int i = 0; i < best_m; ++i) {
      res.old_idx[static_cast<size_t>(i)] = chosen_old[static_cast<size_t>(i)];
      res.parent[static_cast<size_t>(i)] = chosen_new_par[static_cast<size_t>(i)];
    }
    res.pred_etau = prefix_etau[static_cast<size_t>(best_m - 1)];
    res.pred_tps_rel = res.pred_etau / std::max(0.05, total_rel_cost(best_m, best_m - 1, include_draft_base));
    return res;
  }

  // Step-by-step online decision for autoregressive MTP drafting (Mistral 5 native MTP).
  // Called RIGHT AFTER MTP step `cur_drafts` (1-indexed: 1, 2, ..., max_drafts) produces a draft token
  // with raw softmax probability `p_last_raw` in [0, 1].
  //   etau_prev: expected accepted tokens BEFORE this draft token (`1.0` when cur_drafts == 1)
  //   cum_surv_prev: survival probability up to `cur_drafts - 1` (`1.0` when cur_drafts == 1)
  //   allow_drop_to_ar: if true and cur_drafts == 1 fails verify breakeven, returns DropLastAndStop (R=1 AR!).
  ChainStepDecision eval_chain_step(int cur_drafts, double etau_prev, double cum_surv_prev,
                                    double p_last_raw, int max_drafts, bool is_greedy,
                                    double relax_r = 0.0, bool allow_drop_to_ar = true) const {
    ChainStepDecision dec{};
    if (cur_drafts <= 0) {
      dec.action = ChainStepAction::StopKeep;
      return dec;
    }

    const double p_step = calibrated_token_prob(p_last_raw, is_greedy, relax_r);
    const double cum_surv_cur = std::clamp(cum_surv_prev * p_step, 0.0, 1.0);
    const double etau_cur = etau_prev + cum_surv_cur;
    dec.cur_etau = etau_cur;

    // Draft steps 1..cur_drafts are ALREADY sunk (`t_sunk = cur_drafts * draft_step_rel_ema_`).
    // Compare exact realized window throughput if we keep vs drop the just-drafted token `cur_drafts`!
    const double t_sunk = static_cast<double>(cur_drafts) * draft_step_rel_ema_;
    const double t_ver_prev = t_sunk + verify_rel_cost(cur_drafts);
    const double t_ver_cur = t_sunk + verify_rel_cost(cur_drafts + 1);
    const double tps_prev = etau_prev / std::max(0.05, t_ver_prev);
    const double tps_cur = etau_cur / std::max(0.05, t_ver_cur);
    dec.cur_tps_rel = tps_cur;

    if (!cfg_.enabled) {
      dec.action = (cur_drafts < max_drafts) ? ChainStepAction::Continue : ChainStepAction::StopKeep;
      return dec;
    }

    // Should we even verify this just-drafted token?
    // For cur_drafts == 1, dropping means pure AR (R=1), saving the entire M=1->2 cold-expert jump!
    if (tps_cur + 1e-6 < tps_prev) {
      if (cur_drafts > 1 || allow_drop_to_ar) {
        dec.action = ChainStepAction::DropLastAndStop;
        dec.cur_etau = etau_prev;
        dec.cur_tps_rel = tps_prev;
        return dec;
      }
    }

    if (cur_drafts >= max_drafts) {
      dec.action = ChainStepAction::StopKeep;
      return dec;
    }

    // Decide whether running ONE MORE draft step (`cur_drafts + 1`) + verifying it beats stopping at `cur_drafts`.
    // Because `DropLastAndStop` gives a free real-option to discard token `s+1` if its observed softmax confidence
    // turns out low (paying only `draft_step_rel_ema_` ~ 3%), peeking uses the upper-tail estimate `p_peek` while
    // the actual verify commit above stays 100% strict on observed `p_step`!
    const double p_base_next = std::clamp(std::max(p_step_ema_, 0.65 * p_step + 0.35 * p_step_ema_), 0.05, 0.99);
    const double p_peek = std::clamp(p_base_next + 0.25 * (1.0 - p_base_next), 0.05, 0.97);
    const double cum_next = cum_surv_cur * p_peek;
    const double etau_next = etau_cur + cum_next;
    // Exact window cost if we run 1 more draft step + verify M+1 instead of stopping now:
    const double t_if_continue = t_sunk + draft_step_rel_ema_ + verify_rel_cost(cur_drafts + 2);
    const double tps_if_continue = etau_next / std::max(0.05, t_if_continue);
    dec.next_tps_rel = tps_if_continue;

    dec.action = (tps_if_continue > tps_cur + 1e-6) ? ChainStepAction::Continue : ChainStepAction::StopKeep;
    return dec;
  }

  // Optimal initial depth recommendation BEFORE drafting starts (used for skipping MtpTrunk entirely on
  // sustained low-acceptance prose OR deciding DSpark block size B).
  int recommend_initial_depth(int max_d, bool allow_zero = true, bool include_draft_base = false) {
    if (max_d <= 0) return 0;
    if (!cfg_.enabled) return max_d;

    const double p = std::clamp(p_step_ema_, 0.05, 0.99);
    // When skipping step-0 draft entirely (`allow_zero`), apply small hysteresis (0.97) because peeking
    // at token 0 only costs `draft_step_rel` (~3%) and immediately aborts to R=1 AR if p_0 is low!
    int best_d = allow_zero ? 0 : 1;
    double best_score = allow_zero ? 0.97 : -1.0;
    double etau = 1.0;
    double p_pow = 1.0;
    for (int d = 1; d <= max_d; ++d) {
      p_pow *= p;
      etau += p_pow;
      const double cost = total_rel_cost(d + 1, d, include_draft_base);
      const double score = etau / std::max(0.05, cost);
      if (score > best_score + 1e-9) {
        best_score = score;
        best_d = d;
      }
    }
    if (best_d == 0 && allow_zero) {
      if (consec_ar_skips_ >= cfg_.probe_interval) {
        consec_ar_skips_ = 0;
        return 1;  // Lossless periodic probe
      }
      ++consec_ar_skips_;
      return 0;
    }
    if (best_d > 0) consec_ar_skips_ = 0;
    return best_d;
  }

  // Offload-aware cap for Grammar Jump (`p_tok ~ 0.99-1.0`) and Suffix Decoding (`p_tok ~ 0.80-0.95`).
  // Prevents R=12..16 cold-expert spikes on ultra-low-residency GPUs (`en_guided` 99.1 ms!) while keeping
  // full jump-forward depth on high-residency GPUs.
  int optimal_forced_draft_cap(int max_cap, double p_tok = 0.99) const {
    if (max_cap <= 1) return std::max(0, max_cap);
    if (!is_offload_active()) return max_cap;

    // On ultra-low residency (< 0.25), cap forced verify chain at <= 6 drafts (R <= 7, inside 1-pass dp4a<8>
    // and bounded L3 working set); partial residency (0.25..0.88) allows up to 7 drafts (R <= 8).
    const int hw_cap = (cfg_.vram_residency < 0.25) ? 6 : 7;
    const int lim = std::min(max_cap, hw_cap);
    const double p = std::clamp(p_tok, 0.10, 1.0);

    int best_d = 1;
    double best_score = 0.0;
    double etau = 1.0;
    double p_pow = 1.0;
    for (int d = 1; d <= lim; ++d) {
      p_pow *= p;
      etau += p_pow;
      const double score = etau / std::max(0.05, verify_rel_cost(d + 1));
      if (score > best_score + 1e-9) {
        best_score = score;
        best_d = d;
      }
    }
    return best_d;
  }

 private:
  OffloadSpecConfig cfg_{};
  double cal_greedy_ = 1.0;
  double cal_sampled_ = 0.85;
  double p_step_ema_ = 0.72;
  double ar_ms_ema_ = 0.0;
  double slope_rel_ema_ = 0.35;
  double draft_step_rel_ema_ = 0.04;
  int n_ar_obs_ = 0;
  int n_ver_obs_ = 0;
  int consec_ar_skips_ = 0;
  double reg_w_ = 0.0;
  double reg_x_ = 0.0;
  double reg_xx_ = 0.0;
  double reg_y_ = 0.0;
  double reg_xy_ = 0.0;
};

}  // namespace vx::spec
