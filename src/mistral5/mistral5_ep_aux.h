#pragma once
// Host-only topology detection and VRAM-aware expert shard planner for Mistral 5
// Asymmetric TP(N)-NVLink + EP(N+K)-Asym (`ep_aux`) hybrid configurations
// (e.g. 5x 1xPCIe+4xNVLink [4+1], 6x 2xPCIe+4xNVLink [4+2], and general N+K).
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace vx::mistral5 {

struct M5HybridTopology {
  std::vector<int> nv_idx;    // indices into devices forming a verified full NVLink clique (size >= 2)
  std::vector<int> pcie_idx;  // indices into devices with zero NVLink links (size >= 1)

  bool valid() const { return nv_idx.size() >= 2 && !pcie_idx.empty(); }
};

// Detects any verified N-GPU full-mesh NVLink clique (N >= 2) paired with K PCIe-only
// auxiliary GPUs (K >= 1, zero NVLink edges to any GPU) across W = N + K devices.
inline M5HybridTopology detect_m5_nvlink_pcie_hybrid(int W, const std::vector<std::vector<uint8_t>>& nv_adj) {
  M5HybridTopology out;
  if (W < 3 || static_cast<int>(nv_adj.size()) != W) return out;
  for (int i = 0; i < W; ++i) {
    if (static_cast<int>(nv_adj[static_cast<size_t>(i)].size()) != W) return out;
  }
  auto linked = [&](int a, int b) -> bool {
    return a != b && nv_adj[static_cast<size_t>(a)][static_cast<size_t>(b)] != 0 &&
           nv_adj[static_cast<size_t>(b)][static_cast<size_t>(a)] != 0;
  };
  for (int i = 0; i < W; ++i) {
    int deg = 0;
    for (int j = 0; j < W; ++j) {
      if (linked(i, j)) ++deg;
    }
    if (deg == 0) {
      out.pcie_idx.push_back(i);
    } else {
      out.nv_idx.push_back(i);
    }
  }
  if (out.nv_idx.size() < 2 || out.pcie_idx.empty()) {
    out.nv_idx.clear();
    out.pcie_idx.clear();
    return out;
  }
  // Verify nv_idx is a complete mutual NVLink clique (rejects disjoint NVLink islands).
  for (size_t a = 0; a < out.nv_idx.size(); ++a) {
    for (size_t b = a + 1; b < out.nv_idx.size(); ++b) {
      if (!linked(out.nv_idx[a], out.nv_idx[b])) {
        out.nv_idx.clear();
        out.pcie_idx.clear();
        return out;
      }
    }
  }
  return out;
}

// Default total routed-expert count placed across all K PCIe auxiliary GPUs.
// Aux GPUs skip Shared Expert, Dense, GDP, MQA, KV, LM head, and MTP, so each aux GPU
// absorbs ~15-20% more routed experts than an NVLink GPU while finishing in parallel.
inline int default_m5_ep_aux_exps(int E, int n_nv, int n_aux) {
  if (n_nv < 2 || n_aux < 1 || E < n_nv + n_aux) return 0;
  int def_aux = 0;
  if (E == 512 && n_nv == 4 && n_aux == 1) {
    def_aux = 112;  // 4x100 NVLink + 1x112 PCIe aux
  } else if (E == 512 && n_nv == 4 && n_aux == 2) {
    def_aux = 192;  // 4x80 NVLink + 2x96 PCIe aux
  } else {
    const int64_t num = static_cast<int64_t>(E) * static_cast<int64_t>(n_aux) * 115LL;
    const int64_t den = static_cast<int64_t>(n_nv) * 100LL + static_cast<int64_t>(n_aux) * 115LL;
    def_aux = static_cast<int>((num + den / 2) / den);
  }
  return std::clamp(def_aux, n_aux, std::max(n_aux, E - n_nv));
}

struct M5EpAuxShardPlan {
  bool fits = false;
  int total_aux_exps = 0;
  int nv_max_exps = 0;
  int aux_max_exps = 0;
  std::vector<int> nv_e0;
  std::vector<int> nv_el;
  std::vector<int> aux_e0;
  std::vector<int> aux_el;
};

// Plans contiguous routed-expert shards [0..E) across `n_nv` NVLink GPUs + `aux_caps.size()` PCIe aux GPUs,
// with bidirectional VRAM-aware rebalancing when `!explicit_aux_exps` and waterfill across heterogeneous aux VRAM.
inline M5EpAuxShardPlan plan_m5_ep_aux_shards(int E, int n_nv, int min_nv_cap,
                                              const std::vector<int>& aux_caps,
                                              int req_aux_exps, bool explicit_aux_exps) {
  M5EpAuxShardPlan plan;
  const int n_aux = static_cast<int>(aux_caps.size());
  if (n_nv < 2 || n_aux < 1 || E < n_nv + n_aux) return plan;

  const int nv_cap = std::clamp(min_nv_cap, 0, E);
  std::vector<int> caps(static_cast<size_t>(n_aux), 0);
  int64_t total_aux_cap = 0;
  bool all_aux_ge1 = true;
  for (int a = 0; a < n_aux; ++a) {
    caps[static_cast<size_t>(a)] = std::clamp(aux_caps[static_cast<size_t>(a)], 0, E);
    total_aux_cap += caps[static_cast<size_t>(a)];
    if (caps[static_cast<size_t>(a)] < 1) all_aux_ge1 = false;
  }

  int aux_tot = std::clamp(req_aux_exps, n_aux, E - n_nv);
  if (!explicit_aux_exps) {
    const int cur_nv_max = (E - aux_tot + n_nv - 1) / n_nv;
    if (cur_nv_max > nv_cap && total_aux_cap > aux_tot) {
      const int64_t need_aux = static_cast<int64_t>(E) - static_cast<int64_t>(nv_cap) * static_cast<int64_t>(n_nv);
      const int64_t hi = std::min<int64_t>(total_aux_cap, static_cast<int64_t>(E - n_nv));
      aux_tot = static_cast<int>(std::clamp<int64_t>(need_aux, aux_tot, hi));
    } else if (aux_tot > total_aux_cap && total_aux_cap >= n_aux) {
      aux_tot = static_cast<int>(total_aux_cap);
    }
  }

  const int E_tp = E - aux_tot;
  plan.total_aux_exps = aux_tot;
  plan.nv_e0.resize(static_cast<size_t>(n_nv), 0);
  plan.nv_el.resize(static_cast<size_t>(n_nv), 0);
  for (int r = 0; r < n_nv; ++r) {
    plan.nv_e0[static_cast<size_t>(r)] = (r * E_tp) / n_nv;
    plan.nv_el[static_cast<size_t>(r)] = ((r + 1) * E_tp) / n_nv - plan.nv_e0[static_cast<size_t>(r)];
    plan.nv_max_exps = std::max(plan.nv_max_exps, plan.nv_el[static_cast<size_t>(r)]);
  }

  plan.aux_e0.resize(static_cast<size_t>(n_aux), 0);
  plan.aux_el.resize(static_cast<size_t>(n_aux), 0);
  bool aux_ok = all_aux_ge1 && (static_cast<int64_t>(aux_tot) <= total_aux_cap);
  if (aux_ok) {
    // Waterfill evenly across aux GPUs while respecting heterogeneous per-card aux capacities.
    for (int a = 0; a < n_aux; ++a) plan.aux_el[static_cast<size_t>(a)] = 1;
    int rem = aux_tot - n_aux;
    while (rem > 0) {
      int n_open = 0;
      int min_headroom = E;
      for (int a = 0; a < n_aux; ++a) {
        const int hr = caps[static_cast<size_t>(a)] - plan.aux_el[static_cast<size_t>(a)];
        if (hr > 0) {
          ++n_open;
          min_headroom = std::min(min_headroom, hr);
        }
      }
      if (n_open == 0) {
        aux_ok = false;
        break;
      }
      const int share = rem / n_open;
      if (share >= 1) {
        const int add = std::min(min_headroom, share);
        for (int a = 0; a < n_aux; ++a) {
          if (plan.aux_el[static_cast<size_t>(a)] < caps[static_cast<size_t>(a)]) {
            plan.aux_el[static_cast<size_t>(a)] += add;
            rem -= add;
          }
        }
      } else {
        for (int a = 0; a < n_aux && rem > 0; ++a) {
          if (plan.aux_el[static_cast<size_t>(a)] < caps[static_cast<size_t>(a)]) {
            plan.aux_el[static_cast<size_t>(a)] += 1;
            --rem;
          }
        }
      }
    }
  } else {
    // Fallback even split so forced VX_M5_EP_AUX=1 diagnostics still report clean per-rank bounds.
    for (int a = 0; a < n_aux; ++a) {
      const int b0 = (a * aux_tot) / n_aux;
      const int b1 = ((a + 1) * aux_tot) / n_aux;
      plan.aux_el[static_cast<size_t>(a)] = b1 - b0;
    }
  }

  int cur_e = E_tp;
  for (int a = 0; a < n_aux; ++a) {
    plan.aux_e0[static_cast<size_t>(a)] = cur_e;
    cur_e += plan.aux_el[static_cast<size_t>(a)];
    plan.aux_max_exps = std::max(plan.aux_max_exps, plan.aux_el[static_cast<size_t>(a)]);
  }
  plan.fits = aux_ok && (plan.nv_max_exps <= nv_cap) && (cur_e == E);
  return plan;
}

// Capacity-bounded proportional VRAM-budget shard planner for 3-tier RemoteAux
// (NVLink + heterogeneous PCIe aux + RemoteAux).
//
// `layer_pair_bytes` holds each MoE layer's uniform per-expert byte cost (`up_bytes + dn_bytes`).
// When non-empty, Phase 1 maximizes exact usable local VRAM bytes under ascending-size greedy
// packing (matching `plan_m5_3tier_experts()`'s `prior_pop / pair_bytes()` ordering when priors
// are equal across experts):
//   1. Sorts positive layer sizes into ascending `(size, layer_count)` runs (`trunk_b = sum(layer_pair_bytes)`).
//      For GPU `i` holding `k` trunk experts with budget `B`, `eval_k(B, k)` computes exact local
//      bytes and layer-expert count packed when smallest layers are admitted first.
//   2. Greedily assigns each expert to the GPU with the highest positive marginal byte gain
//      (tie-breaking by marginal layer-expert count, then lowest relative fill `el[i] / budget[i]`,
//      then smaller `el[i]`, then lower GPU index).
//      This guarantees NO GPU leaves usable local VRAM idle while another overflows — both on
//      fractional uniform budgets (e.g. [32.75, 160] -> [32, 160]) AND varying per-layer sizes
//      (e.g. 20L*U + 20L*2U with [32B+27U, 159B+28U] -> [32, 160]).
//   3. Only after all GPUs reach zero positive marginal byte gain (or when `layer_pair_bytes` is empty)
//      are remaining overflow experts distributed proportionally via Hamilton largest-remainder apportionment.
inline M5EpAuxShardPlan plan_m5_ep_aux_shards_proportional(int E,
                                                           const std::vector<uint64_t>& nv_budgets,
                                                           const std::vector<uint64_t>& aux_budgets,
                                                           int explicit_aux_exps,
                                                           const std::vector<uint64_t>& layer_pair_bytes) {
  M5EpAuxShardPlan plan;
  const int n_nv = static_cast<int>(nv_budgets.size());
  const int n_aux = static_cast<int>(aux_budgets.size());
  if (n_nv < 2 || n_aux < 1 || E < n_nv + n_aux) return plan;

  std::vector<uint64_t> sorted_s;
  sorted_s.reserve(layer_pair_bytes.size());
  uint64_t trunk_b = 0ULL;
  for (uint64_t sb : layer_pair_bytes) {
    if (sb > 0ULL) {
      sorted_s.push_back(sb);
      trunk_b += sb;
    }
  }
  std::sort(sorted_s.begin(), sorted_s.end());
  const uint64_t total_layers_u64 = static_cast<uint64_t>(sorted_s.size());
  std::vector<std::pair<uint64_t, uint64_t>> size_runs;
  for (uint64_t sb : sorted_s) {
    if (!size_runs.empty() && size_runs.back().first == sb) {
      ++size_runs.back().second;
    } else {
      size_runs.emplace_back(sb, 1ULL);
    }
  }

  auto allocate_group = [&](int span, const std::vector<uint64_t>& budgets, std::vector<int>& out_el) {
    const int n = static_cast<int>(budgets.size());
    out_el.assign(static_cast<size_t>(n), 1);
    int rem = span - n;
    if (rem <= 0) return;

    // Phase 1: Exact marginal-byte-gain maximization of usable local VRAM under ascending-size packing.
    if (!size_runs.empty()) {
      auto eval_k = [&](uint64_t budget, int k, uint64_t* out_cnt) -> uint64_t {
        if (k <= 0) {
          *out_cnt = 0ULL;
          return 0ULL;
        }
        if (trunk_b > 0ULL && static_cast<uint64_t>(k) <= budget / trunk_b) {
          *out_cnt = static_cast<uint64_t>(k) * total_layers_u64;
          return static_cast<uint64_t>(k) * trunk_b;
        }
        uint64_t rem_b = budget;
        uint64_t used_b = 0ULL;
        uint64_t cnt = 0ULL;
        for (const auto& [sz, n_l] : size_runs) {
          const uint64_t n_avail = static_cast<uint64_t>(k) * n_l;
          const uint64_t max_fit = rem_b / sz;
          if (max_fit == 0ULL) break;
          const uint64_t take = std::min(n_avail, max_fit);
          used_b += take * sz;
          rem_b -= take * sz;
          cnt += take;
          if (take < n_avail) break;
        }
        *out_cnt = cnt;
        return used_b;
      };
      while (rem > 0) {
        int best = -1;
        uint64_t best_gain_b = 0ULL;
        uint64_t best_gain_c = 0ULL;
        for (int i = 0; i < n; ++i) {
          uint64_t cur_c = 0ULL, nxt_c = 0ULL;
          const uint64_t cur_b = eval_k(budgets[static_cast<size_t>(i)], out_el[static_cast<size_t>(i)], &cur_c);
          const uint64_t nxt_b = eval_k(budgets[static_cast<size_t>(i)], out_el[static_cast<size_t>(i)] + 1, &nxt_c);
          const uint64_t gain_b = (nxt_b > cur_b) ? (nxt_b - cur_b) : 0ULL;
          const uint64_t gain_c = (nxt_c > cur_c) ? (nxt_c - cur_c) : 0ULL;
          if (gain_b == 0ULL) continue;
          if (best < 0 || gain_b > best_gain_b || (gain_b == best_gain_b && gain_c > best_gain_c)) {
            best = i;
            best_gain_b = gain_b;
            best_gain_c = gain_c;
          } else if (gain_b == best_gain_b && gain_c == best_gain_c) {
            // Tie-break by lowest relative fill `el[i] / budget[i]` (cross-multiplied in double to prevent u64 overflow).
            const double lhs = static_cast<double>(out_el[static_cast<size_t>(i)]) *
                               static_cast<double>(budgets[static_cast<size_t>(best)]);
            const double rhs = static_cast<double>(out_el[static_cast<size_t>(best)]) *
                               static_cast<double>(budgets[static_cast<size_t>(i)]);
            if (lhs < rhs || (lhs == rhs && out_el[static_cast<size_t>(i)] < out_el[static_cast<size_t>(best)])) {
              best = i;
            }
          }
        }
        if (best < 0 || best_gain_b == 0ULL) break;
        ++out_el[static_cast<size_t>(best)];
        --rem;
      }
    }

    // Phase 2: All local capacities saturated (or unprovided) -> Hamilton largest-remainder proportional split.
    if (rem > 0) {
      double w_sum = 0.0;
      for (uint64_t b : budgets) w_sum += static_cast<double>(b);
      if (w_sum <= 0.0) {
        for (int i = 0; i < rem; ++i) ++out_el[static_cast<size_t>(i % n)];
      } else {
        std::vector<double> fracs(static_cast<size_t>(n), 0.0);
        int distributed = 0;
        for (int i = 0; i < n; ++i) {
          const double exact = (static_cast<double>(rem) * static_cast<double>(budgets[static_cast<size_t>(i)])) / w_sum;
          const int fl = std::min(rem - distributed, static_cast<int>(exact));
          out_el[static_cast<size_t>(i)] += fl;
          distributed += fl;
          fracs[static_cast<size_t>(i)] = exact - static_cast<double>(fl);
        }
        int left = rem - distributed;
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          if (fracs[static_cast<size_t>(a)] != fracs[static_cast<size_t>(b)]) {
            return fracs[static_cast<size_t>(a)] > fracs[static_cast<size_t>(b)];
          }
          if (budgets[static_cast<size_t>(a)] != budgets[static_cast<size_t>(b)]) {
            return budgets[static_cast<size_t>(a)] > budgets[static_cast<size_t>(b)];
          }
          return a < b;
        });
        for (int k = 0; k < left; ++k) {
          ++out_el[static_cast<size_t>(order[static_cast<size_t>(k % n)])];
        }
      }
    }
  };

  plan.nv_e0.assign(static_cast<size_t>(n_nv), 0);
  plan.nv_el.assign(static_cast<size_t>(n_nv), 0);
  plan.aux_e0.assign(static_cast<size_t>(n_aux), 0);
  plan.aux_el.assign(static_cast<size_t>(n_aux), 0);

  if (explicit_aux_exps >= 0) {
    const int aux_tot = std::clamp(explicit_aux_exps, n_aux, E - n_nv);
    const int E_tp = E - aux_tot;
    allocate_group(E_tp, nv_budgets, plan.nv_el);
    allocate_group(aux_tot, aux_budgets, plan.aux_el);
    plan.total_aux_exps = aux_tot;
  } else {
    // Joint global optimization across ALL (n_nv + n_aux) local GPUs simultaneously so no NVLink or
    // PCIe aux GPU leaves a usable local expert slot idle while any other local GPU overflows!
    std::vector<uint64_t> all_buds;
    all_buds.reserve(static_cast<size_t>(n_nv + n_aux));
    all_buds.insert(all_buds.end(), nv_budgets.begin(), nv_budgets.end());
    all_buds.insert(all_buds.end(), aux_budgets.begin(), aux_budgets.end());
    std::vector<int> all_el;
    allocate_group(E, all_buds, all_el);
    int aux_sum = 0;
    for (int r = 0; r < n_nv; ++r) plan.nv_el[static_cast<size_t>(r)] = all_el[static_cast<size_t>(r)];
    for (int a = 0; a < n_aux; ++a) {
      plan.aux_el[static_cast<size_t>(a)] = all_el[static_cast<size_t>(n_nv + a)];
      aux_sum += plan.aux_el[static_cast<size_t>(a)];
    }
    plan.total_aux_exps = aux_sum;
  }

  int cur = 0;
  for (int r = 0; r < n_nv; ++r) {
    plan.nv_e0[static_cast<size_t>(r)] = cur;
    cur += plan.nv_el[static_cast<size_t>(r)];
    plan.nv_max_exps = std::max(plan.nv_max_exps, plan.nv_el[static_cast<size_t>(r)]);
  }
  for (int a = 0; a < n_aux; ++a) {
    plan.aux_e0[static_cast<size_t>(a)] = cur;
    cur += plan.aux_el[static_cast<size_t>(a)];
    plan.aux_max_exps = std::max(plan.aux_max_exps, plan.aux_el[static_cast<size_t>(a)]);
  }
  plan.fits = (cur == E);
  return plan;
}

// Convenience overload when all `n_moe_layers` share identical per-expert byte cost (`bytes_per_trunk_exp / n_moe_layers`),
// or when `bytes_per_trunk_exp == 0` (pure Hamilton proportional split).
inline M5EpAuxShardPlan plan_m5_ep_aux_shards_proportional(int E,
                                                           const std::vector<uint64_t>& nv_budgets,
                                                           const std::vector<uint64_t>& aux_budgets,
                                                           int explicit_aux_exps = -1,
                                                           uint64_t bytes_per_trunk_exp = 0,
                                                           int n_moe_layers = 1) {
  std::vector<uint64_t> layer_bytes;
  if (bytes_per_trunk_exp > 0ULL) {
    const int L = std::max(1, n_moe_layers);
    const uint64_t per_l = std::max<uint64_t>(1ULL, bytes_per_trunk_exp / static_cast<uint64_t>(L));
    layer_bytes.assign(static_cast<size_t>(L), per_l);
  }
  return plan_m5_ep_aux_shards_proportional(E, nv_budgets, aux_budgets, explicit_aux_exps, layer_bytes);
}

}  // namespace vx::mistral5
