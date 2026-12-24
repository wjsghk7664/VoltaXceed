#pragma once
// src/multi/asym_expert_map.h
// Asymmetric & Popularity-Aware MoE Expert Partitioning for Heterogeneous Multi-GPU Rigs.
//
// Supports:
//   1. Asymmetric EP (`mode=tp_ep`): partitions E experts across W heterogeneous GPUs proportional
//      to post-dense available VRAM & compute speed (or explicit `--gpu-share`), strictly respecting
//      each GPU's VRAM ceiling when aggregate VRAM fits all experts.
//   2. Basalt-inspired Primary + Peer Tier (`mode=peer`): Rank 0 (Primary) holds Dense + KV + Head
//      + DFlash2 + hottest E_0 experts; Ranks 1..W-1 (Peer tiers) dedicate 100% of usable VRAM to
//      warm experts with zero Dense/KV/Head duplication and zero-hit bypass.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace vx::multi {

struct AsymmetricExpertMap {
  int world = 1;
  int n_expert = 0;
  bool is_peer_tier_mode = false;
  bool is_contiguous = true;

  std::vector<int> rank_of_expert;            // [n_expert] -> owning rank in [0, world)
  std::vector<int> local_idx;                 // [n_expert] -> local expert index on owning rank
  std::vector<int> rank_counts;               // [world]    -> number of experts owned by rank
  std::vector<int> rank_offsets;              // [world]    -> contiguous start offset (-1 if non-contiguous)
  std::vector<std::vector<int>> rank_experts; // [world]    -> global expert IDs owned by each rank
  double primary_hot_coverage = 1.0;          // fraction of experts owned by rank 0

  bool validate() const {
    if (world <= 0 || n_expert < 0) return false;
    if (static_cast<int>(rank_of_expert.size()) != n_expert) return false;
    if (static_cast<int>(local_idx.size()) != n_expert) return false;
    if (static_cast<int>(rank_counts.size()) != world) return false;
    if (static_cast<int>(rank_offsets.size()) != world) return false;
    if (static_cast<int>(rank_experts.size()) != world) return false;

    int sum_counts = 0;
    std::vector<uint8_t> seen(static_cast<size_t>(n_expert), 0);
    for (int r = 0; r < world; ++r) {
      if (rank_counts[static_cast<size_t>(r)] < 0) return false;
      if (static_cast<int>(rank_experts[static_cast<size_t>(r)].size()) != rank_counts[static_cast<size_t>(r)]) {
        return false;
      }
      sum_counts += rank_counts[static_cast<size_t>(r)];
      for (int li = 0; li < rank_counts[static_cast<size_t>(r)]; ++li) {
        const int ge = rank_experts[static_cast<size_t>(r)][static_cast<size_t>(li)];
        if (ge < 0 || ge >= n_expert) return false;
        if (seen[static_cast<size_t>(ge)]) return false;
        seen[static_cast<size_t>(ge)] = 1;
        if (rank_of_expert[static_cast<size_t>(ge)] != r) return false;
        if (local_idx[static_cast<size_t>(ge)] != li) return false;
      }
    }
    if (sum_counts != n_expert) return false;
    for (int e = 0; e < n_expert; ++e) {
      if (!seen[static_cast<size_t>(e)]) return false;
    }
    if (is_contiguous) {
      int cur = 0;
      for (int r = 0; r < world; ++r) {
        if (rank_offsets[static_cast<size_t>(r)] != cur) return false;
        for (int li = 0; li < rank_counts[static_cast<size_t>(r)]; ++li) {
          if (rank_experts[static_cast<size_t>(r)][static_cast<size_t>(li)] != cur + li) return false;
        }
        cur += rank_counts[static_cast<size_t>(r)];
      }
    }
    return true;
  }
};

// Water-fills `total_bytes` across ranks respecting each rank's `avail_vram[r]` ceiling whenever
// `sum(avail_vram) >= total_bytes`, steering share toward `explicit_share` (if provided) or
// compute `speed` so faster GPUs shoulder proportionally more experts without overflowing smaller GPUs.
inline std::vector<double> compute_vram_capped_expert_weights(
    const std::vector<uint64_t>& avail_vram,
    const std::vector<double>& speed,
    uint64_t total_expert_bytes,
    const std::vector<double>& explicit_share = {}) {
  const size_t W = avail_vram.size();
  std::vector<double> out(W, 0.0);
  if (W == 0) return out;
  if (W == 1) {
    out[0] = 1.0;
    return out;
  }

  // Target ideal weights (positive).
  std::vector<double> target(W, 0.0);
  bool has_explicit = (explicit_share.size() == W);
  if (has_explicit) {
    double s = 0.0;
    for (double v : explicit_share) {
      if (!std::isfinite(v) || v < 0.0) { has_explicit = false; break; }
      s += v;
    }
    if (s <= 0.0) has_explicit = false;
  }

  uint64_t sum_avail = 0;
  for (uint64_t v : avail_vram) sum_avail += v;

  if (has_explicit) {
    for (size_t i = 0; i < W; ++i) target[i] = explicit_share[i];
  } else {
    for (size_t i = 0; i < W; ++i) {
      const double vf = (sum_avail > 0) ? (static_cast<double>(avail_vram[i]) / static_cast<double>(sum_avail))
                                        : (1.0 / static_cast<double>(W));
      const double sp = (i < speed.size() && std::isfinite(speed[i]) && speed[i] > 0.0) ? speed[i] : 1.0;
      target[i] = (avail_vram[i] == 0 && sum_avail > 0) ? 0.0 : (0.65 * vf + 0.35 * sp);
    }
  }

  double sum_t = 0.0;
  for (double t : target) sum_t += t;
  if (sum_t <= 0.0) {
    std::fill(out.begin(), out.end(), 1.0 / static_cast<double>(W));
    return out;
  }
  for (double& t : target) t /= sum_t;

  // If no byte budget or total VRAM cannot fit all experts, allocate by VRAM capacity (or explicit share).
  if (total_expert_bytes == 0 || sum_avail < total_expert_bytes) {
    if (has_explicit) return target;
    if (sum_avail == 0) {
      std::fill(out.begin(), out.end(), 1.0 / static_cast<double>(W));
      return out;
    }
    for (size_t i = 0; i < W; ++i) {
      out[i] = static_cast<double>(avail_vram[i]) / static_cast<double>(sum_avail);
    }
    return out;
  }

  // Water-fill exact byte allocations `alloc[i] <= avail_vram[i]` summing to `total_expert_bytes`.
  std::vector<double> alloc(W, 0.0);
  std::vector<uint8_t> capped(W, 0);
  double rem = static_cast<double>(total_expert_bytes);

  for (size_t iter = 0; iter < W + 2 && rem > 1.0; ++iter) {
    double active_w = 0.0;
    for (size_t i = 0; i < W; ++i) {
      if (!capped[i]) active_w += (target[i] > 0.0 ? target[i] : 1e-6);
    }
    if (active_w <= 0.0) break;
    bool newly_capped = false;
    for (size_t i = 0; i < W; ++i) {
      if (capped[i]) continue;
      const double wi = (target[i] > 0.0 ? target[i] : 1e-6) / active_w;
      const double want = alloc[i] + rem * wi;
      const double cap = static_cast<double>(avail_vram[i]);
      if (want >= cap - 1e-3) {
        rem -= std::max(0.0, cap - alloc[i]);
        alloc[i] = cap;
        capped[i] = 1;
        newly_capped = true;
      }
    }
    if (!newly_capped) {
      for (size_t i = 0; i < W; ++i) {
        if (capped[i]) continue;
        const double wi = (target[i] > 0.0 ? target[i] : 1e-6) / active_w;
        alloc[i] += rem * wi;
      }
      rem = 0.0;
      break;
    }
  }

  double sum_a = 0.0;
  for (double a : alloc) sum_a += a;
  if (sum_a <= 0.0) {
    std::fill(out.begin(), out.end(), 1.0 / static_cast<double>(W));
    return out;
  }
  for (size_t i = 0; i < W; ++i) out[i] = alloc[i] / sum_a;
  return out;
}

// Builds a strict bijection mapping `n_expert` experts across `weights.size()` ranks.
// - When `popularity_order` is empty: contiguous slices `[rank_offsets[r], rank_offsets[r] + rank_counts[r])`.
// - When `popularity_order` is a permutation of `0..n_expert-1` sorted hottest-first: rank 0 receives
//   the hottest `rank_counts[0]` experts, rank 1 the next hottest `rank_counts[1]`, etc.
inline AsymmetricExpertMap build_asymmetric_expert_map(
    int n_expert,
    const std::vector<double>& weights,
    const std::vector<int>& popularity_order = {},
    bool peer_tier_mode = false,
    int min_per_rank = 0) {
  AsymmetricExpertMap m;
  const int W = std::max(1, static_cast<int>(weights.size()));
  m.world = W;
  m.n_expert = std::max(0, n_expert);
  m.is_peer_tier_mode = peer_tier_mode;
  m.rank_counts.assign(static_cast<size_t>(W), 0);
  m.rank_offsets.assign(static_cast<size_t>(W), -1);
  m.rank_experts.assign(static_cast<size_t>(W), {});
  m.rank_of_expert.assign(static_cast<size_t>(m.n_expert), 0);
  m.local_idx.assign(static_cast<size_t>(m.n_expert), 0);

  if (m.n_expert == 0) {
    m.is_contiguous = true;
    std::fill(m.rank_offsets.begin(), m.rank_offsets.end(), 0);
    m.primary_hot_coverage = 1.0;
    return m;
  }

  std::vector<double> w(static_cast<size_t>(W), 0.0);
  double sum_w = 0.0;
  for (int r = 0; r < W; ++r) {
    const double v = (r < static_cast<int>(weights.size()) && std::isfinite(weights[static_cast<size_t>(r)]) &&
                      weights[static_cast<size_t>(r)] > 0.0)
                         ? weights[static_cast<size_t>(r)]
                         : 0.0;
    w[static_cast<size_t>(r)] = v;
    sum_w += v;
  }
  if (sum_w <= 0.0) {
    std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(W));
  } else {
    for (double& v : w) v /= sum_w;
  }

  const int eff_min = (min_per_rank > 0 && W * min_per_rank <= m.n_expert) ? min_per_rank : 0;
  int rem = m.n_expert - eff_min * W;
  std::vector<std::pair<double, int>> frac(static_cast<size_t>(W));
  int assigned = eff_min * W;
  for (int r = 0; r < W; ++r) {
    const double exact = static_cast<double>(rem) * w[static_cast<size_t>(r)];
    const int base = static_cast<int>(std::floor(exact));
    m.rank_counts[static_cast<size_t>(r)] = eff_min + base;
    assigned += base;
    frac[static_cast<size_t>(r)] = {exact - static_cast<double>(base), r};
  }
  std::stable_sort(frac.begin(), frac.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  for (int i = 0; assigned < m.n_expert && i < W; ++i) {
    ++m.rank_counts[static_cast<size_t>(frac[static_cast<size_t>(i)].second)];
    ++assigned;
  }

  // Validate optional popularity_order permutation.
  bool use_pop = (static_cast<int>(popularity_order.size()) == m.n_expert);
  if (use_pop) {
    std::vector<uint8_t> seen(static_cast<size_t>(m.n_expert), 0);
    for (int ge : popularity_order) {
      if (ge < 0 || ge >= m.n_expert || seen[static_cast<size_t>(ge)]) {
        use_pop = false;
        break;
      }
      seen[static_cast<size_t>(ge)] = 1;
    }
  }

  if (!use_pop) {
    m.is_contiguous = true;
    int cur = 0;
    for (int r = 0; r < W; ++r) {
      const int cnt = m.rank_counts[static_cast<size_t>(r)];
      m.rank_offsets[static_cast<size_t>(r)] = cur;
      m.rank_experts[static_cast<size_t>(r)].resize(static_cast<size_t>(cnt));
      for (int li = 0; li < cnt; ++li) {
        const int ge = cur + li;
        m.rank_experts[static_cast<size_t>(r)][static_cast<size_t>(li)] = ge;
        m.rank_of_expert[static_cast<size_t>(ge)] = r;
        m.local_idx[static_cast<size_t>(ge)] = li;
      }
      cur += cnt;
    }
  } else {
    m.is_contiguous = false;
    int cur = 0;
    for (int r = 0; r < W; ++r) {
      const int cnt = m.rank_counts[static_cast<size_t>(r)];
      m.rank_experts[static_cast<size_t>(r)].resize(static_cast<size_t>(cnt));
      for (int li = 0; li < cnt; ++li) {
        const int ge = popularity_order[static_cast<size_t>(cur + li)];
        m.rank_experts[static_cast<size_t>(r)][static_cast<size_t>(li)] = ge;
        m.rank_of_expert[static_cast<size_t>(ge)] = r;
        m.local_idx[static_cast<size_t>(ge)] = li;
      }
      cur += cnt;
    }
  }

  m.primary_hot_coverage = static_cast<double>(m.rank_counts[0]) / static_cast<double>(m.n_expert);
  return m;
}

}  // namespace vx::multi
