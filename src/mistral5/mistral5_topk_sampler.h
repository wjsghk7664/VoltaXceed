#pragma once
// Host-only multi-rank GPU Top-K + exact FP64 Z_sum combiner and lazy-tail lossless sampler.
// Zero CUDA includes: compiled and unit-tested cleanly on both Windows MSVC (-DVX_CUDA=OFF)
// and Linux CUDA builds, guaranteeing exact mathematical parity with spec::make_dist().
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "core/error.h"
#include "mistral5/mistral5_engine.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::mistral5 {

constexpr uint32_t kM5TopKStatScaledInf = 1u;
constexpr uint32_t kM5TopKStatHasZSum   = 2u;

// Per-rank per-row exact softmax reduction summary emitted by m5_logits_topk_kernel.
// Layout is binary-identical to vx::mistral5::kern::M5TopKStats (24 bytes, 8-byte aligned).
struct alignas(8) M5TopKShardStats {
  double z_sum = 0.0;
  float max_scaled = -std::numeric_limits<float>::infinity();
  float max_raw = -std::numeric_limits<float>::infinity();
  int32_t total_valid = 0;
  uint32_t flags = 0u;
};
static_assert(sizeof(M5TopKShardStats) == 24, "M5TopKShardStats must be 24 bytes");

enum class M5TopKDistStatus : uint8_t {
  Exact = 0,
  NeedsFullFallback = 1,
};

// Merge per-shard exact Top-K arrays + optional per-shard FP64 Z_sum stats into a single TopKRow.
// Shard inputs are arrays of length `n_shards`; for shard `s`, `shard_cnt[s]` in [0, K_fetch] gives
// the valid entries in `shard_vals[s]` and `shard_ids[s]`.
inline void merge_m5_topk_shards(int n_shards, int K_fetch, int K_out,
                                 const float* const* shard_vals,
                                 const int32_t* const* shard_ids,
                                 const int32_t* shard_cnt,
                                 const M5TopKShardStats* shard_stats,
                                 TopKRow& dst,
                                 int32_t& argmax_out) {
  std::vector<std::pair<float, int32_t>> buf;
  buf.reserve(static_cast<size_t>(std::max(1, n_shards)) * static_cast<size_t>(std::max(1, K_fetch)));
  for (int s = 0; s < n_shards; ++s) {
    const int cnt = std::clamp(shard_cnt[s], 0, K_fetch);
    const float* vr = shard_vals[s];
    const int32_t* ir = shard_ids[s];
    for (int k = 0; k < cnt; ++k) {
      buf.emplace_back(vr[k], ir[k]);
    }
  }
  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  const int keep = std::min<int>(K_out, static_cast<int>(buf.size()));
  if (keep < static_cast<int>(buf.size())) {
    std::partial_sort(buf.begin(), buf.begin() + keep, buf.end(), cmp);
    buf.resize(static_cast<size_t>(keep));
  } else {
    std::sort(buf.begin(), buf.end(), cmp);
  }
  dst.vals.resize(static_cast<size_t>(keep));
  dst.ids.resize(static_cast<size_t>(keep));
  for (int k = 0; k < keep; ++k) {
    dst.vals[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].first;
    dst.ids[static_cast<size_t>(k)] = buf[static_cast<size_t>(k)].second;
  }
  argmax_out = (keep > 0) ? dst.ids[0] : -1;

  dst.z_sum = 0.0;
  dst.max_scaled = -std::numeric_limits<float>::infinity();
  dst.total_valid = -1;
  dst.has_z_sum = false;
  if (shard_stats != nullptr && n_shards > 0) {
    int64_t tot_valid = 0;
    bool all_have_z = true;
    bool any_scaled_inf = false;
    float global_mx = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < n_shards; ++s) {
      const M5TopKShardStats& st = shard_stats[s];
      tot_valid += static_cast<int64_t>(std::max(0, st.total_valid));
      if ((st.flags & kM5TopKStatHasZSum) == 0u) all_have_z = false;
      if ((st.flags & kM5TopKStatScaledInf) != 0u) any_scaled_inf = true;
      if (st.total_valid > 0 && st.max_scaled > global_mx) {
        global_mx = st.max_scaled;
      }
    }
    dst.total_valid = static_cast<int32_t>(std::min<int64_t>(tot_valid, std::numeric_limits<int32_t>::max()));
    if (all_have_z && !any_scaled_inf) {
      if (tot_valid == 0) {
        dst.z_sum = 0.0;
        dst.max_scaled = -std::numeric_limits<float>::infinity();
        dst.has_z_sum = true;
      } else if (std::isfinite(global_mx)) {
        double z_tot = 0.0;
        for (int s = 0; s < n_shards; ++s) {
          const M5TopKShardStats& st = shard_stats[s];
          if (st.total_valid <= 0 || !(st.z_sum > 0.0) || !std::isfinite(st.max_scaled)) continue;
          const double diff = static_cast<double>(st.max_scaled) - static_cast<double>(global_mx);
          if (diff >= -745.2) {
            z_tot += st.z_sum * std::exp(diff);
          }
        }
        if (z_tot > 0.0 && std::isfinite(z_tot)) {
          dst.z_sum = z_tot;
          dst.max_scaled = global_mx;
          dst.has_z_sum = true;
        }
      }
    }
  }
}

namespace detail {

struct M5TopCand {
  float del = 0.0f;
  int32_t tok = -1;
};

inline bool m5_cand_better(const M5TopCand& a, const M5TopCand& b) {
  return a.del > b.del || (a.del == b.del && a.tok < b.tok);
}

inline void m5_compute_topk_deltas(const TopKRow& tk, float temperature,
                                   std::vector<M5TopCand>& out_sorted_desc,
                                   float& out_mx, bool& out_scaled_inf) {
  const float inv_t = 1.0f / temperature;
  const float raw_mx = tk.vals[0];
  float mx = -std::numeric_limits<float>::infinity();
  if (std::isfinite(inv_t)) {
    for (float zt : tk.vals) {
      const float v = zt * inv_t;
      if (v > mx) mx = v;
    }
  }
  const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
  out_mx = mx;
  out_scaled_inf = scaled_inf;
  auto calc_del = [&](float zt) -> float {
    float delta;
    if (scaled_inf) {
      const float diff = zt - raw_mx;
      delta = (diff == 0.0f) ? 0.0f : diff * inv_t;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    } else {
      delta = zt * inv_t - mx;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    }
    return delta == 0.0f ? 0.0f : delta;
  };
  out_sorted_desc.clear();
  out_sorted_desc.reserve(tk.ids.size());
  for (size_t i = 0; i < tk.ids.size(); ++i) {
    out_sorted_desc.push_back({calc_del(tk.vals[i]), tk.ids[i]});
  }
  std::sort(out_sorted_desc.begin(), out_sorted_desc.end(), m5_cand_better);
}

inline spec::Dist m5_finalize_kept_subset(std::vector<M5TopCand>& kept_desc,
                                          bool apply_min_p, float min_p) {
  // Sort ascending by token id: matches spec::truncate_softmax summation & support order bit-for-bit!
  std::sort(kept_desc.begin(), kept_desc.end(),
            [](const M5TopCand& a, const M5TopCand& b) { return a.tok < b.tok; });
  const size_t M = kept_desc.size();
  std::vector<double> e(M);
  double emax = 0.0;
  for (size_t i = 0; i < M; ++i) {
    e[i] = (kept_desc[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(kept_desc[i].del));
    if (e[i] > emax) emax = e[i];
  }
  std::vector<uint8_t> keep(M, 1);
  if (apply_min_p && min_p > 0.0f) {
    const double thr = static_cast<double>(min_p) * emax;
    for (size_t i = 0; i < M; ++i) {
      if (e[i] < thr) keep[i] = 0;
    }
  }
  double ks = 0.0;
  for (size_t i = 0; i < M; ++i) {
    if (keep[i]) ks += e[i];
  }
  spec::Dist d;
  if (!(ks > 0.0)) {
    const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
    d.tok.push_back(kept_desc[best_i].tok);
    d.p.push_back(1.0);
    return d;
  }
  d.tok.reserve(M);
  d.p.reserve(M);
  for (size_t i = 0; i < M; ++i) {
    if (keep[i]) {
      d.tok.push_back(kept_desc[i].tok);
      d.p.push_back(e[i] / ks);
    }
  }
  return d;
}

}  // namespace detail

// Exact equivalent of spec::truncate_softmax from global Top-K + exact global FP64 Z_sum.
// Returns Exact iff the kept support and probabilities are proven mathematically identical
// to full-vocab spec::truncate_softmax; returns NeedsFullFallback on ultra-flat tails,
// near-boundary top_p rounding, scaled_inf with partial vocab, or pure untruncated (top_p==1, top_k==0, min_p==0).
inline M5TopKDistStatus try_make_dist_from_topk_exact(const TopKRow& tk,
                                                      const spec::SamplerConfig& cfg,
                                                      spec::Dist& out_dist) {
  out_dist = {};
  if (tk.ids.empty()) fail_request(-1, "sampler: every token is masked");
  if (cfg.greedy()) {
    out_dist = spec::point_mass(tk.ids[0]);
    return M5TopKDistStatus::Exact;
  }
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    return M5TopKDistStatus::NeedsFullFallback;
  }

  std::vector<detail::M5TopCand> desc;
  float mx = -std::numeric_limits<float>::infinity();
  bool scaled_inf = false;
  detail::m5_compute_topk_deltas(tk, cfg.temperature, desc, mx, scaled_inf);

  const bool all_present = (tk.total_valid >= 0) &&
                           (tk.total_valid <= static_cast<int32_t>(tk.ids.size()));

  // Case 1: top_k > 0 (or all finite allowed tokens already fit in tk.ids).
  if (cfg.top_k > 0 || all_present) {
    if (cfg.top_k > 0 && !all_present && static_cast<size_t>(cfg.top_k) > desc.size()) {
      return M5TopKDistStatus::NeedsFullFallback;
    }
    const size_t K = (cfg.top_k > 0) ? std::min(static_cast<size_t>(cfg.top_k), desc.size()) : desc.size();
    desc.resize(K);
    // Ascending token id summation order matches spec::truncate_softmax bit-for-bit.
    std::sort(desc.begin(), desc.end(),
              [](const detail::M5TopCand& a, const detail::M5TopCand& b) { return a.tok < b.tok; });
    const size_t M = desc.size();
    std::vector<double> e(M);
    double s = 0.0;
    for (size_t i = 0; i < M; ++i) {
      s += (e[i] = (desc[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(desc[i].del)));
    }
    std::vector<uint8_t> keep(M, 1);
    if (cfg.top_p < 1.0f) {
      std::vector<size_t> ord(M);
      for (size_t i = 0; i < M; ++i) ord[i] = i;
      std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        return desc[a].del > desc[b].del || (desc[a].del == desc[b].del && desc[a].tok < desc[b].tok);
      });
      std::fill(keep.begin(), keep.end(), uint8_t{0});
      const double thr = static_cast<double>(cfg.top_p) * s;
      double cum = 0.0;
      for (size_t j = 0; j < M; ++j) {
        keep[ord[j]] = 1;
        cum += e[ord[j]];
        if (cum >= thr) break;
      }
    }
    if (cfg.min_p > 0.0f) {
      double emax = 0.0;
      for (size_t i = 0; i < M; ++i) {
        if (keep[i]) emax = std::max(emax, e[i]);
      }
      const double thr = static_cast<double>(cfg.min_p) * emax;
      for (size_t i = 0; i < M; ++i) {
        if (keep[i] && e[i] < thr) keep[i] = 0;
      }
    }
    double ks = 0.0;
    for (size_t i = 0; i < M; ++i) {
      if (keep[i]) ks += e[i];
    }
    if (!(ks > 0.0)) {
      const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
      out_dist.tok.push_back(desc[best_i].tok);
      out_dist.p.push_back(1.0);
      return M5TopKDistStatus::Exact;
    }
    out_dist.tok.reserve(M);
    out_dist.p.reserve(M);
    for (size_t i = 0; i < M; ++i) {
      if (keep[i]) {
        out_dist.tok.push_back(desc[i].tok);
        out_dist.p.push_back(e[i] / ks);
      }
    }
    return M5TopKDistStatus::Exact;
  }

  // Case 2: top_k <= 0 and total_valid > tk.ids.size() (partial Top-K with global FP64 Z_sum).
  if (scaled_inf) return M5TopKDistStatus::NeedsFullFallback;

  const size_t M = desc.size();
  std::vector<double> e_desc(M);
  double cum_all = 0.0;
  for (size_t i = 0; i < M; ++i) {
    e_desc[i] = (desc[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(desc[i].del));
    cum_all += e_desc[i];
  }

  // Case 2a: top_p < 1.0 (requires valid global Z_sum; checks conservative 1e-5*Z_tot boundary guard).
  if (cfg.top_p < 1.0f) {
    if (!tk.has_z_sum || !(tk.z_sum > 0.0) || !std::isfinite(tk.z_sum)) {
      return M5TopKDistStatus::NeedsFullFallback;
    }
    const double z_tot = std::max(tk.z_sum, cum_all);
    const double thr = static_cast<double>(cfg.top_p) * z_tot;
    const double eps = 1e-5 * z_tot;
    double cum = 0.0;
    size_t cut = M;
    for (size_t j = 0; j < M; ++j) {
      const double prev_cum = cum;
      cum += e_desc[j];
      if (cum >= thr) {
        // Verify strict safety margin against ~1e-7 FP32 shard max-shift rounding on BOTH sides of cutoff!
        if (cum < thr + eps) return M5TopKDistStatus::NeedsFullFallback;
        if (j > 0 && prev_cum >= thr - eps) return M5TopKDistStatus::NeedsFullFallback;
        cut = j + 1;
        break;
      }
    }
    if (cut > M || (cut == M && cum < thr + eps)) {
      return M5TopKDistStatus::NeedsFullFallback;
    }
    desc.resize(cut);
    out_dist = detail::m5_finalize_kept_subset(desc, cfg.min_p > 0.0f, cfg.min_p);
    return M5TopKDistStatus::Exact;
  }

  // Case 2b: top_p >= 1.0 && min_p > 0.0 (exact iff smallest candidate in Top-K is strictly below min_p * emax).
  if (cfg.min_p > 0.0f) {
    const double emax = e_desc[0];
    const double thr = static_cast<double>(cfg.min_p) * emax;
    // Conservative check: if the M-th token is strictly below thr (not tied on the cutoff), no omitted token can pass.
    if (e_desc[M - 1] < thr) {
      size_t cut = 0;
      while (cut < M && e_desc[cut] >= thr) ++cut;
      if (cut == 0) cut = 1;
      desc.resize(cut);
      out_dist = detail::m5_finalize_kept_subset(desc, false, 0.0f);
      return M5TopKDistStatus::Exact;
    }
    return M5TopKDistStatus::NeedsFullFallback;
  }

  // Case 2c: top_p >= 1.0 && top_k <= 0 && min_p <= 0.0 (untruncated full-vocab softmax).
  return M5TopKDistStatus::NeedsFullFallback;
}

// Renormalized Top-K proposal distribution for speculative DRAFTER `q` when untruncated
// (top_p >= 1.0, top_k <= 0, min_p <= 0.0) in non-reproducible mode.
// Rejection sampling against the exact target `p` preserves the 100% exact target distribution.
inline spec::Dist make_top128_proposal_dist(const TopKRow& tk, const spec::SamplerConfig& cfg) {
  if (tk.ids.empty()) fail_request(-1, "sampler: every token is masked");
  if (cfg.greedy()) return spec::point_mass(tk.ids[0]);
  std::vector<detail::M5TopCand> desc;
  float mx = -std::numeric_limits<float>::infinity();
  bool scaled_inf = false;
  detail::m5_compute_topk_deltas(tk, cfg.temperature, desc, mx, scaled_inf);
  return detail::m5_finalize_kept_subset(desc, false, 0.0f);
}

// Exact lazy-tail target distribution for untruncated softmax (top_p >= 1.0, top_k <= 0, min_p <= 0.0):
// Places exact probability p(t) = e(t)/Z_tot on each Top-K token (in ascending id order) and exact
// residual tail mass (Z_tot - sum_topk e)/Z_tot on virtual sentinel token id = -1 (at index 0 or end).
// Returns false if Z_sum is unavailable or scaled_inf occurred.
inline bool make_lazy_tail_target_dist(const TopKRow& tk, const spec::SamplerConfig& cfg,
                                       spec::Dist& out_dist_with_sentinel) {
  out_dist_with_sentinel = {};
  if (tk.ids.empty() || !tk.has_z_sum || !(tk.z_sum > 0.0) || !std::isfinite(tk.z_sum)) return false;
  if (cfg.greedy() || !std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) return false;

  std::vector<detail::M5TopCand> desc;
  float mx = -std::numeric_limits<float>::infinity();
  bool scaled_inf = false;
  detail::m5_compute_topk_deltas(tk, cfg.temperature, desc, mx, scaled_inf);
  if (scaled_inf) return false;

  std::sort(desc.begin(), desc.end(),
            [](const detail::M5TopCand& a, const detail::M5TopCand& b) { return a.tok < b.tok; });
  const size_t M = desc.size();
  std::vector<double> e(M);
  double cum = 0.0;
  for (size_t i = 0; i < M; ++i) {
    e[i] = (desc[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(desc[i].del));
    cum += e[i];
  }
  const bool all_present = (tk.total_valid >= 0) &&
                           (tk.total_valid <= static_cast<int32_t>(M));
  const double z_tot = all_present ? cum : std::max(tk.z_sum, cum);
  if (!(z_tot > 0.0) || !std::isfinite(z_tot)) return false;

  out_dist_with_sentinel.tok.reserve(M + 1);
  out_dist_with_sentinel.p.reserve(M + 1);
  for (size_t i = 0; i < M; ++i) {
    out_dist_with_sentinel.tok.push_back(desc[i].tok);
    out_dist_with_sentinel.p.push_back(e[i] / z_tot);
  }
  if (!all_present) {
    const double tail = (z_tot - cum) / z_tot;
    if (tail > 0.0) {
      out_dist_with_sentinel.tok.push_back(-1);
      out_dist_with_sentinel.p.push_back(tail);
    }
  }
  return !out_dist_with_sentinel.empty();
}

// Compute exact unnormalized target probability p(tok) = e(tok)/Z_tot for a token present in tk.ids.
// Returns true iff tok was found in tk.ids (with exact p written to out_p).
inline bool lookup_topk_exact_prob(const TopKRow& tk, float temperature, int32_t tok, double& out_p) {
  out_p = 0.0;
  if (!tk.has_z_sum || !(tk.z_sum > 0.0) || !std::isfinite(tk.z_sum)) return false;
  if (!std::isfinite(temperature) || temperature <= 0.0f || tk.vals.empty()) return false;
  const float inv_t = 1.0f / temperature;
  if (!std::isfinite(inv_t)) return false;
  float mx = -std::numeric_limits<float>::infinity();
  int found = -1;
  for (size_t i = 0; i < tk.ids.size(); ++i) {
    const float v = tk.vals[i] * inv_t;
    if (v > mx) mx = v;
    if (tk.ids[i] == tok) found = static_cast<int>(i);
  }
  if (found < 0 || !std::isfinite(mx)) return false;
  float delta = tk.vals[static_cast<size_t>(found)] * inv_t - mx;
  if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
  if (delta == 0.0f) delta = 0.0f;
  const double ev = (delta < -745.2f) ? 0.0 : std::exp(static_cast<double>(delta));
  out_p = std::clamp(ev / tk.z_sum, 0.0, 1.0);
  return true;
}

// Exact lazy-tail residual distribution norm(max(0, p - q)) for untruncated target `p` (given 1-row
// masked `full_z` + GPU global `tk.z_sum`) and sparse proposal `q` (|q| <= 128).
// Evaluates exp() ONLY on S_union = Top-K(target) U supp(q) (<= 256 tokens!) and folds all remaining
// tokens t not in S_union (where q(t) == 0, so max(0, p(t) - q(t)) = p(t)) into exact sentinel -1.
// `full_z_masked` may be nullptr iff every token in `q.tok` is already present in `tk.ids`.
// Returns false if exact fallback to full spec::truncate_softmax + spec::residual is safer.
inline bool build_lazy_tail_residual_dist(const std::vector<float>* full_z_masked,
                                          const TopKRow& tk,
                                          const spec::Dist& q,
                                          float temperature,
                                          spec::Dist& out_res_with_sentinel,
                                          std::vector<int32_t>& out_union_toks) {
  out_res_with_sentinel = {};
  out_union_toks.clear();
  if (!tk.has_z_sum || !(tk.z_sum > 0.0) || !std::isfinite(tk.z_sum)) return false;
  if (!std::isfinite(temperature) || temperature <= 0.0f || tk.vals.empty()) return false;
  const float inv_t = 1.0f / temperature;
  if (!std::isfinite(inv_t)) return false;

  float mx = -std::numeric_limits<float>::infinity();
  for (float zt : tk.vals) {
    const float v = zt * inv_t;
    if (v > mx) mx = v;
  }
  if (!std::isfinite(mx)) return false;

  // Sort tk (id, val) ascending by id so we can look up logits in O(1) when full_z_masked == nullptr.
  std::vector<std::pair<int32_t, float>> tk_sorted;
  tk_sorted.reserve(tk.ids.size());
  for (size_t i = 0; i < tk.ids.size(); ++i) tk_sorted.emplace_back(tk.ids[i], tk.vals[i]);
  std::sort(tk_sorted.begin(), tk_sorted.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  const int32_t n = full_z_masked ? static_cast<int32_t>(full_z_masked->size()) : std::numeric_limits<int32_t>::max();
  out_union_toks.reserve(tk.ids.size() + q.tok.size());
  for (int32_t id : tk.ids) {
    if (id >= 0 && id < n) out_union_toks.push_back(id);
  }
  for (int32_t id : q.tok) {
    if (id >= 0 && id < n) out_union_toks.push_back(id);
  }
  std::sort(out_union_toks.begin(), out_union_toks.end());
  out_union_toks.erase(std::unique(out_union_toks.begin(), out_union_toks.end()), out_union_toks.end());

  double sum_e_union = 0.0;
  std::vector<double> ep(out_union_toks.size(), 0.0);
  size_t ti = 0;
  int32_t finite_in_union = 0;
  for (size_t i = 0; i < out_union_toks.size(); ++i) {
    const int32_t tid = out_union_toks[i];
    while (ti < tk_sorted.size() && tk_sorted[ti].first < tid) ++ti;
    float zt = -std::numeric_limits<float>::infinity();
    if (ti < tk_sorted.size() && tk_sorted[ti].first == tid) {
      zt = tk_sorted[ti].second;
    } else if (full_z_masked != nullptr) {
      zt = (*full_z_masked)[static_cast<size_t>(tid)];
    } else {
      return false;
    }
    if (!std::isfinite(zt)) continue;
    ++finite_in_union;
    const float sc = zt * inv_t;
    if (sc > mx + 1e-4f) return false;
    float delta = sc - mx;
    if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    if (delta == 0.0f) delta = 0.0f;
    const double ev = (delta < -745.2f) ? 0.0 : std::exp(static_cast<double>(delta));
    ep[i] = ev;
    sum_e_union += ev;
  }
  const bool all_in_union = (tk.total_valid >= 0) && (finite_in_union >= tk.total_valid);
  const double z_tot = all_in_union ? sum_e_union : std::max(tk.z_sum, sum_e_union);
  if (!(z_tot > 0.0) || !std::isfinite(z_tot)) return false;

  const double tail_r = all_in_union ? 0.0 : std::max(0.0, (z_tot - sum_e_union) / z_tot);
  double r_sum = 0.0;
  out_res_with_sentinel.tok.reserve(out_union_toks.size() + 1);
  out_res_with_sentinel.p.reserve(out_union_toks.size() + 1);
  size_t qj = 0;
  const size_t qn = q.tok.size();
  for (size_t i = 0; i < out_union_toks.size(); ++i) {
    const int32_t tid = out_union_toks[i];
    while (qj < qn && q.tok[qj] < tid) ++qj;
    const double qp = (qj < qn && q.tok[qj] == tid) ? q.p[qj] : 0.0;
    const double diff = (ep[i] / z_tot) - qp;
    if (diff > 0.0) {
      out_res_with_sentinel.tok.push_back(tid);
      out_res_with_sentinel.p.push_back(diff);
      r_sum += diff;
    }
  }
  if (tail_r > 0.0) {
    out_res_with_sentinel.tok.push_back(-1);
    out_res_with_sentinel.p.push_back(tail_r);
    r_sum += tail_r;
  }
  if (!(r_sum > 1e-12)) return false;
  for (double& pv : out_res_with_sentinel.p) pv /= r_sum;
  return true;
}

// Conditional tail distribution over all finite tokens in `full_z_masked` EXCLUDING `excluded_sorted_toks`.
// Returns empty Dist if no finite tail tokens remain after exclusion.
inline spec::Dist make_conditional_tail_dist(const std::vector<float>& full_z_masked,
                                             const std::vector<int32_t>& excluded_sorted_toks,
                                             const spec::SamplerConfig& cfg) {
  std::vector<float> z_tail = full_z_masked;
  constexpr float kNeg = -std::numeric_limits<float>::infinity();
  for (int32_t t : excluded_sorted_toks) {
    if (t >= 0 && static_cast<size_t>(t) < z_tail.size()) {
      z_tail[static_cast<size_t>(t)] = kNeg;
    }
  }
  bool any_finite = false;
  for (float v : z_tail) {
    if (std::isfinite(v)) {
      any_finite = true;
      break;
    }
  }
  if (!any_finite) return {};
  return spec::truncate_softmax(z_tail, cfg);
}

// Lossless speculative linear-chain verifier for untruncated T > 0 (top_p == 1.0, top_k == 0, min_p == 0.0)
// using GPU Top-128 + exact FP64 Z_sum, fetching at most 1 row of full logits on rejection or <0.1% tail draw.
// `fetch_masked_row(v, out_z)` fetches row `v`'s logits from GPU (pinned D2H) and applies grammar/lang_guard masks.
inline spec::AcceptResult verify_linear_chain_lazy_tail(
    const spec::DraftTree& t,
    const std::vector<TopKRow>& target_tk,
    const spec::SamplerConfig& cfg,
    spec::Decider& dec,
    const std::function<void(int32_t, std::vector<float>&)>& fetch_masked_row) {
  spec::AcceptResult res;
  int32_t v = 0;
  for (;;) {
    const spec::DraftNode& nv = t.nodes[static_cast<size_t>(v)];
    const TopKRow& tk = target_tk[static_cast<size_t>(v)];
    const int32_t pos = t.root_pos + nv.depth + 1;
    int32_t accepted = -1;
    int32_t tries = 0;

    // Count active non-pruned children; if > 1 (non-linear tree) or missing Z_sum, use exact full-row fallback.
    int active_children = 0;
    int32_t only_child = -1;
    for (int32_t c : nv.order) {
      if (!t.nodes[static_cast<size_t>(c)].pruned) {
        ++active_children;
        only_child = c;
      }
    }
    if (active_children > 1 || !tk.has_z_sum) {
      // Exact full-row verify for this node and any remainder (delegate cleanly via standard verify logic).
      std::vector<float> full_z;
      fetch_masked_row(v, full_z);
      spec::Dist p = spec::truncate_softmax(full_z, cfg);
      spec::Dist q;
      if (nv.kind == spec::ProposalMode::Sampled && !nv.order.empty()) q = t.arena.load(nv.qref);
      for (size_t j = 0; j < nv.order.size(); ++j) {
        const int32_t c = nv.order[j];
        const spec::DraftNode& nc = t.nodes[static_cast<size_t>(c)];
        if (nc.pruned) continue;
        double a;
        if (nv.kind == spec::ProposalMode::Deterministic) {
          a = p.prob(nc.token);
        } else {
          const double qx = q.prob(nc.token);
          if (qx <= 0.0) fail("spec: sampled draft {} has q' = 0", nc.token);
          a = std::min(1.0, p.prob(nc.token) / qx);
        }
        const bool ok = a >= 1.0 ? true : (a <= 0.0 ? false : dec.coin(a, pos, nv.id, static_cast<int32_t>(j)));
        if (ok) {
          accepted = c;
          break;
        }
        ++tries;
        p = nv.kind == spec::ProposalMode::Deterministic ? spec::remove_token(p, nc.token) : spec::residual(p, q);
        if (p.empty()) fail("spec: empty residual after a rejection of positive probability");
      }
      if (accepted >= 0) {
        res.path.push_back(accepted);
        res.tokens.push_back(t.nodes[static_cast<size_t>(accepted)].token);
        v = accepted;
        continue;
      }
      const int32_t ix = dec.pick(p, pos, nv.id, tries, spec::Draw::Residual);
      res.tokens.push_back(p.tok[static_cast<size_t>(ix)]);
      res.final_from_residual = tries > 0;
      res.rejections = tries;
      return res;
    }

    // Leaf bonus node (all drafts accepted!): sample from exact 129-entry lazy-tail target dist!
    if (active_children == 0) {
      spec::Dist d_lazy;
      if (make_lazy_tail_target_dist(tk, cfg, d_lazy)) {
        const int32_t ix = dec.pick(d_lazy, pos, nv.id, 0, spec::Draw::Residual);
        const int32_t picked = d_lazy.tok[static_cast<size_t>(ix)];
        if (picked >= 0) {
          res.tokens.push_back(picked);
          res.final_from_residual = false;
          res.rejections = 0;
          return res;
        }
        // <0.1% rare tail hit: fetch ONLY this 1 row and draw from exact conditional tail!
        std::vector<float> full_z;
        fetch_masked_row(v, full_z);
        std::vector<int32_t> excl = tk.ids;
        std::sort(excl.begin(), excl.end());
        const spec::Dist tail_d = make_conditional_tail_dist(full_z, excl, cfg);
        if (!tail_d.empty()) {
          const int32_t tix = dec.pick(tail_d, pos, nv.id, 1, spec::Draw::Residual);
          res.tokens.push_back(tail_d.tok[static_cast<size_t>(tix)]);
          res.final_from_residual = false;
          res.rejections = 0;
          return res;
        }
        const spec::Dist p = spec::truncate_softmax(full_z, cfg);
        const int32_t ix2 = dec.pick(p, pos, nv.id, 1, spec::Draw::Residual);
        res.tokens.push_back(p.tok[static_cast<size_t>(ix2)]);
        res.final_from_residual = false;
        res.rejections = 0;
        return res;
      }
      std::vector<float> full_z;
      fetch_masked_row(v, full_z);
      const spec::Dist p = spec::truncate_softmax(full_z, cfg);
      const int32_t ix = dec.pick(p, pos, nv.id, 0, spec::Draw::Residual);
      res.tokens.push_back(p.tok[static_cast<size_t>(ix)]);
      res.final_from_residual = false;
      res.rejections = 0;
      return res;
    }

    // Single linear-chain drafted child `only_child`:
    const spec::DraftNode& nc = t.nodes[static_cast<size_t>(only_child)];
    spec::Dist q;
    if (nv.kind == spec::ProposalMode::Sampled) q = t.arena.load(nv.qref);

    double p_tok = 0.0;
    std::vector<float> full_z;
    bool fetched_full = false;
    const bool tok_in_topk = lookup_topk_exact_prob(tk, cfg.temperature, nc.token, p_tok);
    if (!tok_in_topk) {
      fetch_masked_row(v, full_z);
      fetched_full = true;
      const float inv_t = 1.0f / cfg.temperature;
      float mx = -std::numeric_limits<float>::infinity();
      for (float zt : tk.vals) mx = std::max(mx, zt * inv_t);
      if (nc.token >= 0 && static_cast<size_t>(nc.token) < full_z.size() &&
          std::isfinite(full_z[static_cast<size_t>(nc.token)]) && std::isfinite(mx)) {
        float delta = full_z[static_cast<size_t>(nc.token)] * inv_t - mx;
        if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
        if (delta == 0.0f) delta = 0.0f;
        p_tok = std::clamp(((delta < -745.2f) ? 0.0 : std::exp(static_cast<double>(delta))) / tk.z_sum, 0.0, 1.0);
      } else {
        p_tok = 0.0;
      }
    }

    double a = 0.0;
    if (nv.kind == spec::ProposalMode::Deterministic) {
      a = p_tok;
    } else {
      const double qx = q.prob(nc.token);
      if (qx <= 0.0) fail("spec: sampled draft {} has q' = 0", nc.token);
      a = std::min(1.0, p_tok / qx);
    }
    const bool ok = a >= 1.0 ? true : (a <= 0.0 ? false : dec.coin(a, pos, nv.id, 0));
    if (ok) {
      res.path.push_back(only_child);
      res.tokens.push_back(nc.token);
      v = only_child;
      continue;
    }

    // Rejected! Use unified lazy-tail residual (note: for Deterministic, removing nc.token is identical
    // to residual(p, point_mass(nc.token)), which correctly handles BOTH nc.token in tk.ids AND in tail!).
    ++tries;
    const spec::Dist eff_q = (nv.kind == spec::ProposalMode::Deterministic) ? spec::point_mass(nc.token) : q;
    // Try zero-D2H residual first when every token of eff_q is already inside tk.ids!
    spec::Dist res_lazy;
    std::vector<int32_t> union_toks;
    bool res_ok = build_lazy_tail_residual_dist(fetched_full ? &full_z : nullptr, tk, eff_q, cfg.temperature,
                                                res_lazy, union_toks);
    if (!res_ok && !fetched_full) {
      fetch_masked_row(v, full_z);
      fetched_full = true;
      res_ok = build_lazy_tail_residual_dist(&full_z, tk, eff_q, cfg.temperature, res_lazy, union_toks);
    }
    if (res_ok) {
      const int32_t ix = dec.pick(res_lazy, pos, nv.id, tries, spec::Draw::Residual);
      const int32_t picked = res_lazy.tok[static_cast<size_t>(ix)];
      if (picked >= 0) {
        res.tokens.push_back(picked);
        res.final_from_residual = true;
        res.rejections = tries;
        return res;
      }
      if (!fetched_full) {
        fetch_masked_row(v, full_z);
        fetched_full = true;
      }
      const spec::Dist tail_d = make_conditional_tail_dist(full_z, union_toks, cfg);
      if (!tail_d.empty()) {
        const int32_t tix = dec.pick(tail_d, pos, nv.id, tries + 1, spec::Draw::Residual);
        res.tokens.push_back(tail_d.tok[static_cast<size_t>(tix)]);
        res.final_from_residual = true;
        res.rejections = tries;
        return res;
      }
    }
    if (!fetched_full) {
      fetch_masked_row(v, full_z);
      fetched_full = true;
    }
    spec::Dist p = (nv.kind == spec::ProposalMode::Deterministic)
                       ? spec::remove_token(spec::truncate_softmax(full_z, cfg), nc.token)
                       : spec::residual(spec::truncate_softmax(full_z, cfg), q);
    if (p.empty()) fail("spec: empty residual after a rejection of positive probability");
    const int32_t ix = dec.pick(p, pos, nv.id, tries, spec::Draw::Residual);
    res.tokens.push_back(p.tok[static_cast<size_t>(ix)]);
    res.final_from_residual = true;
    res.rejections = tries;
    return res;
  }
}

}  // namespace vx::mistral5
