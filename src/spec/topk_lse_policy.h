#pragma once
// Clean-room Bounded Top-64 + Online LSE LM-Head Policy & Reference Merger (Pillar 3C).
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under -DVX_CUDA=OFF).
//
// Shared contract between single-GPU LM-Head Top-64+LSE epilogue (R=1..64),
// ds_topk_sliced_stage2_kernel, and multi-GPU TP tp_push_topk_lse (~8.3 KB vs 15.9 MB):
//   - Per-row per-shard payload: 64 sorted (score_key, ~tok_id) uint64_t keys +
//     (mx_s << 32 | nfin_s) uint64_t + double sum_s (66 * 8 B = 528 B/row -> 8,448 B for R=16).
//   - Exact online LSE reduction across arbitrary shard counts (NvLinkMesh, PcieP2P, HostMailbox).
//   - Exact O(1) top_p / min_p mass-sufficiency boundary check with automatic full-vocab fallback.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "multi/exec_topology.h"

namespace vx::spec::ds {

inline constexpr int kTopK64MaxK = 64;
inline constexpr int kTopK64MaxRows = 64;
inline constexpr int kTopK64ShardStrideU64 = kTopK64MaxK + 2;  // [0..63]: keys, [64]: (mx<<32)|nfin, [65]: double sum_s
inline constexpr size_t kTopK64ShardBytesPerRow = static_cast<size_t>(kTopK64ShardStrideU64) * sizeof(uint64_t);  // 528 B
// Relative boundary safety margin for TopPMinP when n_valid < nfin_glob: absorbs the <= ~1e-6 relative delta
// between FP64 online-LSE slice sums and ds::build()'s FP32 `fsub(sc, mx)` exponent sums by falling back
// cleanly to exact full-vocab ds::build() whenever a cumulative mass sits within 1e-5 * S_glob of top_p * S_glob.
inline constexpr double kTopK64TopPBoundaryRelTol = 1e-5;

enum class TopKLseMode : uint8_t {
  Disabled = 0,
  TopK = 1,      // top_k in [1..64]
  PureTemp = 2,  // top_k == 0, top_p >= 1, eff_min_p <= 0 -> exact kWide
  TopPMinP = 3   // top_k == 0, (top_p < 1 || eff_min_p > 0) -> exact kList when Top-64 covers mass
};

struct TopKLseStats {
  float max_sc = -std::numeric_limits<float>::infinity();
  uint32_t nfin = 0;
  double sum_exp = 0.0;
};

struct TopKLsePlan {
  bool eligible = false;
  bool use_tp_push = false;
  size_t wire_bytes_per_rank = 0;
  int max_shards = 1;
};

// Classify whether a single sampling job can be satisfied by bounded Top-64 + online LSE.
inline TopKLseMode classify_topk_lse_job(float temperature,
                                         int top_k,
                                         float top_p,
                                         float min_p,
                                         float q_min_p,
                                         bool is_drafter,
                                         int eff_cap,
                                         bool has_mask,
                                         int pen_n,
                                         bool want_logprobs = false) noexcept {
  if (has_mask || pen_n > 0 || want_logprobs) return TopKLseMode::Disabled;
  if (!(temperature > 0.0f) || !std::isfinite(temperature)) return TopKLseMode::Disabled;
  if (min_p > 1.0f || (is_drafter && q_min_p > 1.0f)) return TopKLseMode::Disabled;
  if (top_k > 0) {
    if (top_k > kTopK64MaxK || top_k > eff_cap) return TopKLseMode::Disabled;
    return TopKLseMode::TopK;
  }
  const float eff_emin = (is_drafter && q_min_p > min_p) ? q_min_p : min_p;
  if (top_p >= 1.0f && !(eff_emin > 0.0f)) return TopKLseMode::PureTemp;
  if (eff_cap >= kTopK64MaxK) return TopKLseMode::TopPMinP;
  return TopKLseMode::Disabled;
}

// Plan bounded Top-64 + online LSE LM-Head & multi-GPU TP tp_push_topk_lse across any ExecTopologyDesc.
inline TopKLsePlan plan_topk_lse_dispatch(const vx::multi::ExecTopologyDesc& topo,
                                          int R,
                                          int n_jobs,
                                          bool all_jobs_eligible,
                                          bool default_mode,
                                          bool require_batch_invariance,
                                          bool want_logprobs,
                                          bool has_lang_guard,
                                          bool env_enabled = true) noexcept {
  TopKLsePlan p{};
  if (!env_enabled || !default_mode || require_batch_invariance || want_logprobs || has_lang_guard ||
      !all_jobs_eligible || R < 1 || R > kTopK64MaxRows || n_jobs <= 0 || n_jobs > kTopK64MaxRows) {
    return p;
  }
  p.eligible = true;
  if (topo.world >= 2 && topo.link_kind != vx::multi::CommLinkKind::SingleGpu &&
      topo.link_kind != vx::multi::CommLinkKind::PipelineHop) {
    p.use_tp_push = true;
    p.max_shards = topo.world;
    p.wire_bytes_per_rank = static_cast<size_t>(n_jobs) * kTopK64ShardBytesPerRow;
  } else {
    p.use_tp_push = false;
    p.max_shards = 32;
    p.wire_bytes_per_rank = 0;
  }
  return p;
}

// Exact online LSE shard merger: combines per-shard (max_sc, nfin, sum_exp) in IEEE-754 double.
inline TopKLseStats merge_online_lse_shards(const TopKLseStats* shards, int n_shards) noexcept {
  TopKLseStats out{};
  if (!shards || n_shards <= 0) return out;
  uint32_t nfin = 0;
  float mx = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n_shards; ++i) {
    if (shards[i].nfin > 0u && std::isfinite(shards[i].max_sc)) {
      if (nfin == 0u || shards[i].max_sc > mx) mx = shards[i].max_sc;
      nfin += shards[i].nfin;
    }
  }
  if (nfin == 0u || !std::isfinite(mx)) return out;
  double S = 0.0;
  for (int i = 0; i < n_shards; ++i) {
    if (shards[i].nfin > 0u && std::isfinite(shards[i].max_sc)) {
      S += shards[i].sum_exp * std::exp(static_cast<double>(shards[i].max_sc) - static_cast<double>(mx));
    }
  }
  out.max_sc = mx;
  out.nfin = nfin;
  out.sum_exp = S;
  return out;
}

// Exact O(1) top_p / min_p mass-sufficiency check for bounded Top-64 candidates.
// Returns true iff the merged Top-64 list is mathematically guaranteed to yield the exact same
// post-filter distribution as a full-vocab sort; returns false to trigger exact full-vocab fallback.
inline bool topk64_mass_sufficient(TopKLseMode mode,
                                   double sum_top_exp,
                                   double sum_glob_exp,
                                   float top_p,
                                   double eff_min_p,
                                   int n_valid,
                                   uint32_t nfin_glob,
                                   double e_last) noexcept {
  if (mode == TopKLseMode::Disabled) return false;
  if (mode == TopKLseMode::TopK) return n_valid > 0;
  if (mode == TopKLseMode::PureTemp) {
    return nfin_glob > 0u && std::isfinite(sum_glob_exp) && sum_glob_exp > 0.0;
  }
  // TopPMinP:
  if (nfin_glob == 0u || !std::isfinite(sum_glob_exp) || !(sum_glob_exp > 0.0)) return false;
  if (top_p < 1.0f) {
    if (static_cast<uint32_t>(n_valid) == nfin_glob) return n_valid > 0;
    const double threshold = static_cast<double>(top_p) * sum_glob_exp;
    const double margin = kTopK64TopPBoundaryRelTol * sum_glob_exp;
    return sum_top_exp >= threshold + margin;
  }
  // Pure min_p without top_p (< 1): exact iff all finite tokens are in Top-64 OR the 64th token is already < min_p.
  return (static_cast<uint32_t>(n_valid) == nfin_glob) ||
         (n_valid == kTopK64MaxK && e_last < eff_min_p);
}

// Reference Top-P cutoff mirroring ds_topk_sliced_stage2_kernel:
//   - Returns kept prefix count `nl` in [1..n_valid] when mathematically proven equivalent to ds::build().
//   - Returns 0 to trigger exact full-vocab fallback whenever `n_valid < nfin_glob` and either
//     `sum_top_exp < top_p * sum_glob_exp + margin` or any cumulative prefix sits within `margin`
//     of `top_p * sum_glob_exp`.
//   - When `n_valid == nfin_glob`, uses `sum_top_exp` directly (0-ULP bit-identical to ds::build()).
inline int topk64_top_p_cutoff_exact_or_fallback(const double* e_rank,
                                                 int n_valid,
                                                 uint32_t nfin_glob,
                                                 double sum_top_exp,
                                                 double sum_glob_exp,
                                                 float top_p) noexcept {
  if (!e_rank || n_valid <= 0 || nfin_glob == 0u) return 0;
  if (!(top_p < 1.0f)) return n_valid;
  const bool all_in_top = (static_cast<uint32_t>(n_valid) == nfin_glob);
  const double s1 = all_in_top ? sum_top_exp : sum_glob_exp;
  if (!std::isfinite(s1) || !(s1 > 0.0)) return 0;
  const double threshold = static_cast<double>(top_p) * s1;
  const double margin = all_in_top ? 0.0 : (kTopK64TopPBoundaryRelTol * s1);
  if (!all_in_top && !(sum_top_exp >= threshold + margin)) return 0;
  double cum = 0.0;
  for (int i = 0; i < n_valid; ++i) {
    cum += e_rank[i];
    if (!all_in_top && std::fabs(cum - threshold) <= margin) return 0;
    if (cum >= threshold) return i + 1;
  }
  return all_in_top ? n_valid : 0;
}

// Reference Top-K key encoding matching dsampler_dev.cuh (`fkey(score) << 32 | (~tok_id)`).
inline uint32_t topk_float_sort_key(float x) noexcept {
  uint32_t u = 0;
  static_assert(sizeof(u) == sizeof(x));
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}

inline uint64_t topk_pack_key(float score, int32_t tok_id) noexcept {
  return (static_cast<uint64_t>(topk_float_sort_key(score)) << 32) |
         static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(tok_id));
}

}  // namespace vx::spec::ds
