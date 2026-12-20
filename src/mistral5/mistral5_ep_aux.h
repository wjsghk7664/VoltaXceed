#pragma once
// Host-only topology detection and VRAM-aware expert shard planner for Mistral 5
// Asymmetric TP(N)-NVLink + EP(N+K)-Asym (`ep_aux`) hybrid configurations
// (e.g. 5x 1xPCIe+4xNVLink [4+1], 6x 2xPCIe+4xNVLink [4+2], and general N+K).
#include <algorithm>
#include <cstdint>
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

}  // namespace vx::mistral5
