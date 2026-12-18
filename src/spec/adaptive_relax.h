#pragma once
// Adaptive Variable Relaxed Acceptance (VX_ADAPTIVE_RELAX=1):
// Dynamically adapts the per-window relaxed acceptance threshold `eff_relax_r` for unshaped greedy speculative
// decoding based on each request's observed strict-exact acceptance fraction (`exact_ratio_ema`) and post-relax
// continuation yield (`rescue_yield_ema`).
//
// Invariants:
//   - Only active when `base_r > 0.f` AND `VX_ADAPTIVE_RELAX != 0` (default "1"). Never called/active under
//     --no-relax, --mode exact/lossless/reproducible, temperature > 0, or active grammar.
//   - `effective_relax_r(base_r)` ALWAYS returns either `0.0f` (strict exact bypass: 0 us l3 walk overhead and
//     zero DepthRule over-inflation) or a value in `[base_r, max(base_r, 0.70f)]` — NEVER looser than `base_r`.
#include <algorithm>
#include <cstdlib>

namespace vx::spec {

inline bool env_adaptive_relax_enabled() noexcept {
  static const bool on = [] {
    const char* s = std::getenv("VX_ADAPTIVE_RELAX");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

struct AdaptiveRelaxState {
  static constexpr int kWarmupWindows = 2;
  static constexpr int kProbePeriod = 8;
  static constexpr float kHighExactBypass = 0.82f;
  static constexpr float kModExactLo = 0.65f;
  static constexpr float kDriftTightenYield = 0.85f;
  static constexpr float kDriftBypassYield = 0.45f;
  static constexpr float kMaxEffectiveR = 0.70f;

  int windows = 0;
  int bypass_streak = 0;
  int relax_events = 0;
  float exact_ratio_ema = 0.50f;
  float rescue_yield_ema = 1.00f;

  void reset() noexcept { *this = AdaptiveRelaxState{}; }

  float effective_relax_r(float base_r, bool enabled = env_adaptive_relax_enabled()) const noexcept {
    if (!(base_r > 0.0f)) return 0.0f;
    if (!enabled) return base_r;
    const float lo = base_r;
    const float cap = std::max(lo, kMaxEffectiveR);

    // Warmup: keep user's base threshold for the first 2 windows so EMA has signal.
    if (windows < kWarmupWindows) return lo;

    // Periodic probe: after 8 consecutive bypass windows, probe 1 window at base_r so domain shifts
    // (e.g., structured/code -> prose/JSON) re-engage immediately.
    if (bypass_streak >= kProbePeriod) return lo;

    // High exact-hit bypass: drafter already matches exact argmax on >= 82% of drafted tokens.
    if (exact_ratio_ema >= kHighExactBypass) return 0.0f;

    // Drift backoff: when relaxed acceptances repeatedly fail to extend the chain (cascade rejection / drift),
    // tighten toward min(0.65, base_r * 1.6) or bypass to 0.0 below yield 0.45.
    float drift_r = lo;
    if (relax_events >= 2 && rescue_yield_ema < kDriftTightenYield) {
      if (rescue_yield_ema < kDriftBypassYield) return 0.0f;
      const float d_frac =
          std::clamp((kDriftTightenYield - rescue_yield_ema) / (kDriftTightenYield - kDriftBypassYield), 0.0f, 1.0f);
      const float d_hi = std::clamp(std::max(lo, std::min(0.65f, lo * 1.6f)), lo, cap);
      drift_r = std::clamp(lo + d_frac * (d_hi - lo), lo, cap);
    }

    // Moderate exact-hit tightening: linearly tighten base_r toward min(0.60, base_r + 0.25) over [0.65, 0.82).
    float mod_r = lo;
    if (exact_ratio_ema >= kModExactLo) {
      const float m_frac =
          std::clamp((exact_ratio_ema - kModExactLo) / (kHighExactBypass - kModExactLo), 0.0f, 1.0f);
      const float m_hi = std::clamp(std::max(lo, std::min(0.60f, lo + 0.25f)), lo, cap);
      mod_r = std::clamp(lo + m_frac * (m_hi - lo), lo, cap);
    }

    // Low exact-hit with healthy yield retains full base_r; never looser than lo or above cap.
    return std::clamp(std::max(drift_r, mod_r), lo, cap);
  }

  void observe(int drafted, int accepted, int relaxed, float eff_relax_r) noexcept {
    if (drafted <= 0) return;
    const int acc = std::clamp(accepted, 0, drafted);
    const int rel = std::clamp(relaxed, 0, acc);
    const int exact_matches = std::max(0, acc - rel);
    const float exact_ratio = static_cast<float>(exact_matches) / static_cast<float>(drafted);

    if (windows == 0) {
      exact_ratio_ema = exact_ratio;
    } else {
      exact_ratio_ema = 0.70f * exact_ratio_ema + 0.30f * exact_ratio;
    }

    if (!(eff_relax_r > 0.0f)) {
      ++bypass_streak;
    } else {
      bypass_streak = 0;
    }

    if (eff_relax_r > 0.0f && rel > 0) {
      // Post-relax downstream continuation yield:
      // - Full-window acceptance (acc >= drafted) suffered zero rejection -> healthy yield (>= 1.0).
      // - Partial acceptance after relaxed token(s) measures non-relaxed continuation per relaxed token (capped at 2.0);
      //   immediate cascade rejection after a relaxed acceptance yields 0.0 and triggers backoff/bypass.
      const float yield = (acc >= drafted)
                              ? std::max(1.0f, std::min(2.0f, static_cast<float>(acc) / static_cast<float>(rel)))
                              : std::min(2.0f, static_cast<float>(exact_matches) / static_cast<float>(rel));
      if (relax_events == 0) {
        rescue_yield_ema = yield;
      } else {
        rescue_yield_ema = 0.65f * rescue_yield_ema + 0.35f * yield;
      }
      ++relax_events;
    }

    ++windows;
  }
};

}  // namespace vx::spec
