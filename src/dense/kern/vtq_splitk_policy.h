#pragma once
// Batch-invariant Volta sm_70 Split-K wave-alignment policy for VTQ-QP / FITQ-SP GEMV & TC kernels.
// Pure C++ header (host-testable without CUDA) shared by `gpu_fitq_sm86.cuh` and `test_axd_host.cpp`.
#include <algorithm>

namespace axd::kern::gpu {

inline constexpr int kVoltaSplitKMaxSplits = 8;
inline constexpr int kVoltaSplitKMaxToks = 32;
// Covers TP=2 Gate+Up across Muse-Glimmer (19968), Gemma-4 31B (21504), Qwen3-32B (25600),
// and Llama-3.3-70B (28672), plus 1-GPU Gemma-4 31B Global QKV (18432).
inline constexpr int kVoltaSplitKMaxRows = 28672;
inline constexpr int kVoltaSplitKMaxTiles = kVoltaSplitKMaxRows / 32;  // 896 (covers 32-row & 64-row CTAs)

// Selects a batch-invariant Split-K factor `S >= 1` depending ONLY on `(N, K, sms, tile_rows, ctas_per_sm, sk_mode)`.
// Guarantees strict bit-invariance across M within a kernel regime (e.g. M=2..8 vs M=9..16, M=17..32).
// Real-silicon V100 calibration (`sk_mode = 0`, default): targets exact 2 CTAs/SM (`160` CTAs on 80-SM V100) for
// `m8`/`m16`/`m32` TC kernels (matching actual 74-80 reg + 100% SMEM carveout occupancy so `N=5120 -> S=2` hits 1.00
// full wave without spilling into a half-empty 2nd wave or paying extra atomic reductions). Opt-in `sk_mode = 1/2/3`
// exposes higher-occupancy wave-alignment search via `VXD_VTQ_SK_MODE`.
inline int select_vtq_split_k(int N, int K, int sms, int tile_rows, int ctas_per_sm,
                              int sk_mode = 0,
                              int max_rows = kVoltaSplitKMaxRows,
                              int max_splits = kVoltaSplitKMaxSplits) {
  if (N <= 0 || K < 128 || sms <= 0 || tile_rows <= 0 || ctas_per_sm <= 0) return 1;
  if (N > max_rows) return 1;

  const int n_tiles = (N + tile_rows - 1) / tile_rows;
  const int nb = K >> 7;
  const int nb_split = (nb >= 8) ? ((nb + 7) >> 3) : ((nb + 3) >> 2);
  if (nb_split < 2) return 1;

  const int max_s = std::min(max_splits, nb_split);
  const int wave = ctas_per_sm * sms;
  if (wave <= 0) return 1;

  if (sk_mode == 0) {
    if (N <= max_rows && n_tiles < 2 * sms) {
      return std::min(max_s, std::max(1, (2 * sms + n_tiles / 2) / std::max(1, n_tiles)));
    }
    return 1;
  }

  // Case 1: Multiple splits fit cleanly inside 1 SM wave (`2 * n_tiles <= wave`).
  // Fill 1 full wave without spilling into a tail wave (e.g., QKV+Gate 68->3, Wo/Down 64->3, DFlash Q 32->7).
  if (n_tiles * 2 <= wave) {
    const int s_fit = std::max(1, wave / n_tiles);
    return std::min(max_s, s_fit);
  }

  // Legacy sk_mode=1 disables multi-wave tail-alignment (useful for A/B profiling via VXD_VTQ_SK_MODE=1).
  if (sk_mode < 2) return 1;

  // Case 2: Single-CTA-per-tile spans > 50% of 1 wave (or multiple waves with a partial tail wave).
  // Search small splits `cand in [2..cand_cap]` to eliminate tail-wave starvation when wave efficiency
  // improves meaningfully (>= +9.5 percentage points), skipping already-full shapes (>= 88% util).
  auto wave_eff = [wave](int tot) -> double {
    const int waves = (tot + wave - 1) / wave;
    return static_cast<double>(tot) / static_cast<double>(waves * wave);
  };

  const double base_eff = wave_eff(n_tiles);
  if (base_eff >= 0.88) return 1;

  const int cand_cap = std::min(max_s, (sk_mode >= 3) ? 4 : ((K >= 16384 && nb >= 128) ? 7 : 3));
  int best_s = 1;
  double best_eff = base_eff;
  for (int cand = 2; cand <= cand_cap; ++cand) {
    const double eff = wave_eff(n_tiles * cand);
    const double req_gain = (cand <= 3) ? 0.095 : 0.060;
    if (eff > best_eff + req_gain) {
      best_eff = eff;
      best_s = cand;
      if (eff >= 0.93) break;
    }
  }
  return best_s;
}

}  // namespace axd::kern::gpu
