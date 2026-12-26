#pragma once
// DeepSeek-V4.1 (`deepseek_v41`) host-side VRAM / Host-RAM residency & topology planner for `vx plan`.
// Pure C++20 (zero CUDA dependency): works identically in offline what-if mode (`--cards 2x16 --ram 64 --ctx 4096`)
// and live probed mode, honoring `--cards`, `--ram`, `--ctx`, `--slots`, `--chunk-max`, `--no-drafter`, `--vision`,
// `--mode`, `--plan-margin-gb`, and host topology env policies (`VXDS_FORCE_PP`, `VXDS_NVLINK_TPEP`, `VXDS_PRE_TP2`,
// `VXDS_EP_AUX`).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"
#include "platform/platform.h"

namespace vx::ds41 {

// Supported DeepSeek-V4.1 concurrent slot limit shared across `vx plan`, `vx serve`, and `Ds41Backend` (Codex R3 P1-01).
inline constexpr int kDs41MaxSlots = 8;

inline bool ds41_validate_slots(int slots, std::string* err = nullptr) {
  if (slots < 1 || slots > kDs41MaxSlots) {
    if (err) {
      *err = "deepseek_v41: --slots " + std::to_string(slots) +
             " outside supported range [1, " + std::to_string(kDs41MaxSlots) + "]";
    }
    return false;
  }
  return true;
}

enum class Ds41TopologyKind : uint8_t {
  Pp = 0,
  TpEp2,
  TpEp4,
  TpEp4LocalAux,
  HybridPreTp2TpEp4,         // 6x (`VXDS_EP_AUX=0`, `VXDS_ZERO_SERIAL=1`): L0..pre-1 TP+EP-2 + L[pre..39] TP+EP-4
  HybridPreSerialTpEp4,      // 5x (`VXDS_EP_AUX=0`, `VXDS_ZERO_SERIAL=1`): L0..pre-1 PP-1 + L[pre..39] TP+EP-4
  HybridPreTpEp4PostSerial,  // >=5x (`VXDS_EP_AUX=0`, `VXDS_ZERO_SERIAL=0` or non-P2P extras): Pre PP + TP+EP-4 + Post PP-1
};

struct Ds41TopologyInput {
  int n_cards = 0;
  bool has_dspark = true;
  bool has_vision = false;
  bool collect_imatrix = false;
  bool has_remote_aux = false;
  // Optional per-card available VRAM bytes for VRAM-weighted PP layer splitting (shared with Ds41StagePipeline::init).
  std::vector<uint64_t> card_avail_vram_bytes;
  // Optional live/synthetic N*N row-major matrices (`[i * n_cards + j]`).
  // When `has_link_info == false` (what-if `--cards`), assumes bidirectional P2P for 2 GPUs
  // and a 4-GPU native-atomic NVLink clique on indices `{0, 1, 2, 3}` for >= 4 GPUs
  // (plus bidirectional P2P between extras `{4, 5}` for 6x what-if when `VXDS_EP_AUX=0`).
  bool has_link_info = false;
  bool host_mapped_tp2_ok = false;
  std::vector<uint8_t> p2p_matrix;
  std::vector<uint8_t> native_atomic_matrix;
  std::vector<int> perf_rank_matrix;
  // Optional overrides (-1 = read env var; >=0 = explicit override for deterministic tests).
  int force_pp_override = -1;
  int nvlink_tpep_override = -1;
  int pre_tp2_override = -1;
  int ep_aux_override = -1;
  int zero_serial_override = -1;
  int pre_layers_override = -1;
  int post_layers_override = -1;
};

struct Ds41CardStagePlan {
  int card_idx = 0;
  bool is_local_aux = false;
  bool is_unused = false;
  bool is_first_stage = false;
  bool is_terminal = false;
  bool has_dspark = false;
  bool dspark_tpep4 = false;
  int tp_rank = 0;
  int tp_size = 1;
  int layer_begin = 0;
  int layer_end = 0;
};

struct Ds41TopologyChoice {
  bool ok = true;
  std::string error;
  Ds41TopologyKind kind = Ds41TopologyKind::Pp;
  std::vector<int> primary_indices;      // Non-aux card indices in stage/rank order
  std::vector<int> pre_serial_indices;   // Pre-PP serial stage card indices (`stages_`)
  std::vector<int> pre_tp2_indices;      // Pre-TP+EP-2 card indices (`pre_tpep_stages_`)
  std::vector<int> tpep4_indices;        // NVLink TP+EP-4 card indices (`tpep_stages_`)
  std::vector<int> post_serial_indices;  // Post-PP serial stage card indices (`post_stages_`)
  std::vector<int> aux_indices;          // Local PCIe EP-Aux card indices (`local_aux_gpus_`)
  int pre_layers = 0;
  int post_layers = 0;
  std::vector<Ds41CardStagePlan> card_plans;  // Indexed by card_idx in [0, n_cards)
  std::string name;
  std::string assumption_note;           // Non-empty when what-if link assumptions were applied
};

// Shared 4-GPU native-atomic clique selector matching `ds41_engine.cu::find_nvlink_clique_4`.
inline bool ds41_find_native_atomic_clique_4(int n_cards,
                                             const std::vector<uint8_t>& p2p_matrix,
                                             const std::vector<uint8_t>& native_atomic_matrix,
                                             const std::vector<int>& perf_rank_matrix,
                                             int out_primary[4],
                                             std::vector<int>& out_aux) {
  if (n_cards < 4) return false;
  const size_t need = static_cast<size_t>(n_cards) * static_cast<size_t>(n_cards);
  if (p2p_matrix.size() < need || native_atomic_matrix.size() < need) return false;
  const bool have_prank = (perf_rank_matrix.size() >= need);

  int best_score = 1000000000;
  int best_idx[4] = {-1, -1, -1, -1};
  for (int a = 0; a < n_cards; ++a) {
    for (int b = a + 1; b < n_cards; ++b) {
      for (int c = b + 1; c < n_cards; ++c) {
        for (int d = c + 1; d < n_cards; ++d) {
          const int idxs[4] = {a, b, c, d};
          bool ok = true;
          int score = 0;
          for (int i = 0; i < 4 && ok; ++i) {
            for (int j = 0; j < 4 && ok; ++j) {
              if (i == j) continue;
              const size_t cell = static_cast<size_t>(idxs[i]) * static_cast<size_t>(n_cards) +
                                  static_cast<size_t>(idxs[j]);
              if (p2p_matrix[cell] == 0u || native_atomic_matrix[cell] == 0u) {
                ok = false;
                break;
              }
              if (have_prank) score += perf_rank_matrix[cell];
            }
          }
          if (ok && (score < best_score ||
                     (score == best_score && (a + b + c + d) > (best_idx[0] + best_idx[1] + best_idx[2] + best_idx[3])))) {
            best_score = score;
            for (int k = 0; k < 4; ++k) best_idx[k] = idxs[k];
          }
        }
      }
    }
  }
  if (best_idx[0] < 0) return false;
  for (int k = 0; k < 4; ++k) out_primary[k] = best_idx[k];
  out_aux.clear();
  for (int i = 0; i < n_cards; ++i) {
    if (i != best_idx[0] && i != best_idx[1] && i != best_idx[2] && i != best_idx[3]) {
      out_aux.push_back(i);
    }
  }
  return true;
}

// Exact terminal-GPU VRAM reserve for lm_head + 3L DSpark (384 routed experts + 3L dense + markov + runtime).
// Prevents legacy 8.5 GiB MXFP4/FP16 reserve from starving compact VTQ-T2 terminal GPUs and pushing 5 layers
// onto 16 GiB worker cards (e.g., epyc2 16+16+32G -> exact 4+4+7 for L25..39 or 4+4+8 for L24..39).
inline constexpr uint64_t ds41_est_dspark_terminal_reserve_bytes(DType expert_dtype, bool exact_head = true) {
  const uint64_t head_b = exact_head ? (1280ULL << 20) : (640ULL << 20);
  switch (expert_dtype) {
    case DType::VTQ_T2:
      return head_b + (4500ULL << 20);
    case DType::VTQ_T3:
    case DType::NVFP3_BLK32:
      return head_b + (6100ULL << 20);
    default:
      return 8500ULL << 20;
  }
}

// Shared VRAM-weighted PP layer split used identically by `vx plan` (`ds41_select_host_topology`)
// and `Ds41StagePipeline::init()` (Codex R4 P1-03).
inline std::vector<int> ds41_compute_weighted_pp_layer_counts(
    int n_cards,
    const std::vector<uint64_t>& avail_vram_bytes,
    int l_begin,
    int l_end,
    bool has_dspark,
    bool has_vision,
    uint64_t dspark_terminal_reserve_bytes = 0ULL) {
  const int total_layers = std::max(0, l_end - l_begin);
  if (n_cards <= 0 || total_layers <= 0) return {};
  const int active_n = std::min(n_cards, total_layers);
  std::vector<int> counts(static_cast<size_t>(active_n), 1);
  if (total_layers <= active_n) {
    return counts;
  }

  std::vector<uint64_t> weight(static_cast<size_t>(active_n), 0ULL);
  double total_weight = 0.0;
  const bool has_vram = (static_cast<int>(avail_vram_bytes.size()) >= active_n);
  const uint64_t eff_dspark_res = (dspark_terminal_reserve_bytes > 0ULL)
                                      ? dspark_terminal_reserve_bytes
                                      : (8500ULL << 20);
  for (int i = 0; i < active_n; ++i) {
    const uint64_t f = has_vram ? avail_vram_bytes[static_cast<size_t>(i)] : (16ULL << 30);
    uint64_t reserve = 1600ULL << 20;
    if (i + 1 == active_n && l_end == Config::kNumLayers) {
      reserve += has_dspark ? eff_dspark_res : (1800ULL << 20);
    }
    if (i == 0 && has_vision) {
      reserve += (1200ULL << 20) + Config::kVisionRuntimeWorkspaceReserveBytes;
    }
    weight[static_cast<size_t>(i)] = (f > reserve) ? (f - reserve) : (512ULL << 20);
    total_weight += static_cast<double>(weight[static_cast<size_t>(i)]);
  }

  std::vector<double> frac(static_cast<size_t>(active_n), 0.0);
  int sum_c = 0;
  for (int i = 0; i < active_n; ++i) {
    const double ideal = static_cast<double>(total_layers) *
                         (static_cast<double>(weight[static_cast<size_t>(i)]) / total_weight);
    counts[static_cast<size_t>(i)] = std::max(1, static_cast<int>(std::floor(ideal)));
    frac[static_cast<size_t>(i)] = ideal - static_cast<double>(counts[static_cast<size_t>(i)]);
    sum_c += counts[static_cast<size_t>(i)];
  }
  while (sum_c > total_layers) {
    int best = 0;
    for (int i = 1; i < active_n; ++i) {
      if (counts[static_cast<size_t>(i)] > counts[static_cast<size_t>(best)]) best = i;
    }
    --counts[static_cast<size_t>(best)];
    --sum_c;
  }
  while (sum_c < total_layers) {
    int best = 0;
    double best_f = -1e9;
    for (int i = 0; i < active_n; ++i) {
      if (frac[static_cast<size_t>(i)] > best_f) {
        best_f = frac[static_cast<size_t>(i)];
        best = i;
      }
    }
    ++counts[static_cast<size_t>(best)];
    frac[static_cast<size_t>(best)] = -1e9;
    ++sum_c;
  }
  if (l_end == Config::kNumLayers && has_dspark && total_layers >= active_n + 2) {
    while (counts.back() < 3) {
      int donor = 0;
      for (int i = 1; i + 1 < active_n; ++i) {
        if (counts[static_cast<size_t>(i)] > counts[static_cast<size_t>(donor)]) donor = i;
      }
      if (counts[static_cast<size_t>(donor)] <= 1) break;
      --counts[static_cast<size_t>(donor)];
      ++counts.back();
    }
  }
  return counts;
}

// Post-condition invariant checker ensuring EVERY active stage in a selected topology has a strictly positive
// layer range (`0 <= layer_begin < layer_end <= kNumLayers`) and contiguous full-model coverage (Codex R4 P1-04).
inline Ds41TopologyChoice ds41_validate_topology_choice(Ds41TopologyChoice ch) {
  const int n = static_cast<int>(ch.card_plans.size());
  if (n <= 0) {
    ch.ok = false;
    ch.error = "deepseek_v41: topology has 0 cards";
    return ch;
  }
  auto check_idx = [&](int ci, const char* role) -> bool {
    if (ci < 0 || ci >= n) {
      ch.ok = false;
      ch.error = std::string("deepseek_v41: invalid card index ") + std::to_string(ci) + " in " + role;
      return false;
    }
    const auto& cp = ch.card_plans[static_cast<size_t>(ci)];
    if (cp.is_unused || cp.layer_begin < 0 || cp.layer_end <= cp.layer_begin || cp.layer_end > Config::kNumLayers) {
      ch.ok = false;
      ch.error = std::string("deepseek_v41: invalid layer range [") + std::to_string(cp.layer_begin) + ", " +
                 std::to_string(cp.layer_end) + ") on card " + std::to_string(ci) + " (" + role + ")";
      return false;
    }
    return true;
  };
  for (int i = 0; i < n; ++i) {
    const auto& cp = ch.card_plans[static_cast<size_t>(i)];
    if (cp.is_unused) continue;
    if (cp.layer_begin < 0 || cp.layer_end <= cp.layer_begin || cp.layer_end > Config::kNumLayers) {
      ch.ok = false;
      ch.error = "deepseek_v41: invalid layer range [" + std::to_string(cp.layer_begin) + ", " +
                 std::to_string(cp.layer_end) + ") on card " + std::to_string(i);
      return ch;
    }
  }
  for (int ci : ch.primary_indices) {
    if (!check_idx(ci, "primary")) return ch;
  }
  for (int ci : ch.pre_serial_indices) {
    if (!check_idx(ci, "pre_serial")) return ch;
  }
  for (int ci : ch.pre_tp2_indices) {
    if (!check_idx(ci, "pre_tp2")) return ch;
  }
  for (int ci : ch.tpep4_indices) {
    if (!check_idx(ci, "tpep4")) return ch;
  }
  for (int ci : ch.post_serial_indices) {
    if (!check_idx(ci, "post_serial")) return ch;
  }
  for (int ci : ch.aux_indices) {
    if (!check_idx(ci, "local_aux")) return ch;
  }
  // Verify exact single coverage of every layer [0, kNumLayers) across rank-0 primary stages.
  std::vector<int> layer_cov(static_cast<size_t>(Config::kNumLayers), 0);
  for (int ci : ch.primary_indices) {
    const auto& cp = ch.card_plans[static_cast<size_t>(ci)];
    if (cp.is_local_aux || cp.is_unused || cp.tp_rank != 0) continue;
    for (int l = cp.layer_begin; l < cp.layer_end; ++l) {
      ++layer_cov[static_cast<size_t>(l)];
    }
  }
  for (int l = 0; l < Config::kNumLayers; ++l) {
    if (layer_cov[static_cast<size_t>(l)] != 1) {
      ch.ok = false;
      ch.error = "deepseek_v41: topology layer L" + std::to_string(l) + " covered " +
                 std::to_string(layer_cov[static_cast<size_t>(l)]) + " times (expected 1)";
      return ch;
    }
  }
  ch.ok = true;
  ch.error.clear();
  return ch;
}

// Shared host topology & layer-range selector used by BOTH `vx plan` and `Ds41StagePipeline::init()` (Codex R3 P1-02).
inline Ds41TopologyChoice ds41_select_host_topology(const Ds41TopologyInput& in) {
  Ds41TopologyChoice ch{};
  const int n = in.n_cards;
  if (n <= 0) {
    ch.ok = false;
    ch.error = "deepseek_v41: topology requires at least 1 card";
    return ch;
  }
  ch.card_plans.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) ch.card_plans[static_cast<size_t>(i)].card_idx = i;

  auto resolve_flag = [](int ovr, const char* env_name, bool def_val) -> bool {
    if (ovr >= 0) return ovr != 0;
    if (const char* ev = std::getenv(env_name); ev && *ev) return std::atoi(ev) != 0;
    return def_val;
  };
  auto resolve_int = [](int ovr, const char* env_name, int def_val) -> int {
    if (ovr >= 0) return ovr;
    if (const char* ev = std::getenv(env_name); ev && *ev) return std::atoi(ev);
    return def_val;
  };

  const bool force_pp = resolve_flag(in.force_pp_override, "VXDS_FORCE_PP", false);
  const bool want_tpep = !force_pp && resolve_flag(in.nvlink_tpep_override, "VXDS_NVLINK_TPEP", true);
  const bool want_pre_tp2 = resolve_flag(in.pre_tp2_override, "VXDS_PRE_TP2", true);

  if (want_tpep && n == 2 && want_pre_tp2) {
    bool has_p2p = false;
    if (in.has_link_info) {
      if (in.p2p_matrix.size() >= 4) {
        has_p2p = (in.p2p_matrix[1] != 0u && in.p2p_matrix[2] != 0u);
      }
    } else {
      has_p2p = true;
      ch.assumption_note = "assumed bidirectional P2P between the 2 what-if GPUs (TP+EP-2; set VXDS_FORCE_PP=1 for PP-2)";
    }
    const bool host_tp2 = !has_p2p && in.host_mapped_tp2_ok && resolve_flag(-1, "VXDS_HOST_TP2", true);
    if (has_p2p || host_tp2) {
      ch.kind = Ds41TopologyKind::TpEp2;
      ch.primary_indices = {0, 1};
      ch.pre_tp2_indices = {0, 1};
      for (int r = 0; r < 2; ++r) {
        auto& cp = ch.card_plans[static_cast<size_t>(r)];
        cp.is_first_stage = (r == 0);
        cp.is_terminal = (r == 0);
        cp.has_dspark = (r == 0) && in.has_dspark;
        cp.dspark_tpep4 = false;
        cp.tp_rank = r;
        cp.tp_size = 2;
        cp.layer_begin = 0;
        cp.layer_end = Config::kNumLayers;
      }
      ch.name = has_p2p ? "TP+EP-2 (P2P)" : "TP+EP-2 (Host-Mapped)";
      return ds41_validate_topology_choice(std::move(ch));
    }
  }

  if (want_tpep && n >= 4) {
    int nv4[4] = {0, 1, 2, 3};
    std::vector<int> extra;
    bool has_clique = false;
    if (in.has_link_info) {
      has_clique = ds41_find_native_atomic_clique_4(n, in.p2p_matrix, in.native_atomic_matrix,
                                                    in.perf_rank_matrix, nv4, extra);
    } else {
      has_clique = true;
      for (int i = 4; i < n; ++i) extra.push_back(i);
    }
    if (has_clique) {
      const bool default_ep_aux = (!extra.empty() || in.has_remote_aux);
      const bool want_ep_aux = !in.collect_imatrix && resolve_flag(in.ep_aux_override, "VXDS_EP_AUX", default_ep_aux);

      // 1) Generalized 4+K Local PCIe EP-Aux (or 4+0+R RemoteAux)
      if (want_ep_aux && (!extra.empty() || in.has_remote_aux)) {
        ch.kind = Ds41TopologyKind::TpEp4LocalAux;
        ch.primary_indices.assign(nv4, nv4 + 4);
        ch.tpep4_indices.assign(nv4, nv4 + 4);
        ch.aux_indices = extra;
        for (int r = 0; r < 4; ++r) {
          auto& cp = ch.card_plans[static_cast<size_t>(nv4[r])];
          cp.is_first_stage = (r == 0);
          cp.is_terminal = true;
          cp.has_dspark = in.has_dspark;
          cp.dspark_tpep4 = in.has_dspark;
          cp.tp_rank = r;
          cp.tp_size = 4;
          cp.layer_begin = 0;
          cp.layer_end = Config::kNumLayers;
        }
        for (int ai : extra) {
          auto& cp = ch.card_plans[static_cast<size_t>(ai)];
          cp.is_local_aux = true;
          cp.layer_begin = 0;
          cp.layer_end = Config::kNumLayers;
        }
        ch.name = "TP+EP-4 + " + std::to_string(ch.aux_indices.size()) + " Local PCIe EP-Aux";
        if (!in.has_link_info) {
          ch.assumption_note =
              "assumed 4-GPU native-atomic NVLink clique on cards [0..3] + Local PCIe EP-Aux on remaining cards (set VXDS_FORCE_PP=1 for PP)";
        }
        return ds41_validate_topology_choice(std::move(ch));
      }

      // 2) Pure 4-GPU NVLink TP+EP-4
      if (extra.empty()) {
        ch.kind = Ds41TopologyKind::TpEp4;
        ch.primary_indices.assign(nv4, nv4 + 4);
        ch.tpep4_indices.assign(nv4, nv4 + 4);
        for (int r = 0; r < 4; ++r) {
          auto& cp = ch.card_plans[static_cast<size_t>(nv4[r])];
          cp.is_first_stage = (r == 0);
          cp.is_terminal = true;
          cp.has_dspark = in.has_dspark;
          cp.dspark_tpep4 = in.has_dspark;
          cp.tp_rank = r;
          cp.tp_size = 4;
          cp.layer_begin = 0;
          cp.layer_end = Config::kNumLayers;
        }
        ch.name = "TP+EP-4 (NVLink)";
        if (!in.has_link_info) {
          ch.assumption_note =
              "assumed 4-GPU native-atomic NVLink clique across what-if cards (set VXDS_FORCE_PP=1 for PP-4)";
        }
        return ds41_validate_topology_choice(std::move(ch));
      }

      // 3) >=5 GPUs with EP-Aux disabled (`VXDS_EP_AUX=0` or `collect_imatrix`): Legacy PP+TP+EP Hybrid Modes
      const bool want_zero_serial = resolve_flag(in.zero_serial_override, "VXDS_ZERO_SERIAL", true);
      bool extra2_p2p = false;
      if (extra.size() == 2) {
        if (in.has_link_info) {
          const size_t need = static_cast<size_t>(n) * static_cast<size_t>(n);
          if (in.p2p_matrix.size() >= need) {
            const size_t c01 = static_cast<size_t>(extra[0]) * static_cast<size_t>(n) + static_cast<size_t>(extra[1]);
            const size_t c10 = static_cast<size_t>(extra[1]) * static_cast<size_t>(n) + static_cast<size_t>(extra[0]);
            extra2_p2p = (in.p2p_matrix[c01] != 0u && in.p2p_matrix[c10] != 0u);
          }
        } else {
          extra2_p2p = true;
        }
      }

      // 3a) 6x Zero-Serial Mode: Pre TP+EP-2 (L0..pre-1) + NVLink TP+EP-4 (L[pre..39])
      if (want_zero_serial && extra.size() == 2 && extra2_p2p) {
        const int pre_l = std::clamp(resolve_int(in.pre_layers_override, "VXDS_PRE_LAYERS", 8),
                                     1, Config::kNumLayers - 4);
        ch.kind = Ds41TopologyKind::HybridPreTp2TpEp4;
        ch.pre_layers = pre_l;
        ch.pre_tp2_indices = {extra[0], extra[1]};
        ch.tpep4_indices.assign(nv4, nv4 + 4);
        ch.primary_indices = {extra[0], extra[1], nv4[0], nv4[1], nv4[2], nv4[3]};
        for (int r = 0; r < 2; ++r) {
          auto& cp = ch.card_plans[static_cast<size_t>(extra[static_cast<size_t>(r)])];
          cp.is_first_stage = (r == 0);
          cp.is_terminal = false;
          cp.tp_rank = r;
          cp.tp_size = 2;
          cp.layer_begin = 0;
          cp.layer_end = pre_l;
        }
        for (int r = 0; r < 4; ++r) {
          auto& cp = ch.card_plans[static_cast<size_t>(nv4[r])];
          cp.is_first_stage = false;
          cp.is_terminal = true;
          cp.has_dspark = in.has_dspark;
          cp.dspark_tpep4 = in.has_dspark;
          cp.tp_rank = r;
          cp.tp_size = 4;
          cp.layer_begin = pre_l;
          cp.layer_end = Config::kNumLayers;
        }
        ch.name = "Hybrid TP+EP-2 (L0..L" + std::to_string(pre_l - 1) + ") + TP+EP-4 (L" +
                  std::to_string(pre_l) + "..L39)";
        if (!in.has_link_info) {
          ch.assumption_note =
              "assumed 4-GPU NVLink clique on cards [0..3] + bidirectional P2P on cards [4..5] (VXDS_EP_AUX=0, VXDS_ZERO_SERIAL=1)";
        }
        return ds41_validate_topology_choice(std::move(ch));
      }

      // 3b) 5x Zero-Serial Mode: Pre PP-1 (L0..pre-1) + NVLink TP+EP-4 (L[pre..39])
      if (want_zero_serial && extra.size() == 1) {
        const int pre_l = std::clamp(resolve_int(in.pre_layers_override, "VXDS_PRE_LAYERS", 2),
                                     1, Config::kNumLayers - 4);
        ch.kind = Ds41TopologyKind::HybridPreSerialTpEp4;
        ch.pre_layers = pre_l;
        ch.pre_serial_indices = {extra[0]};
        ch.tpep4_indices.assign(nv4, nv4 + 4);
        ch.primary_indices = {extra[0], nv4[0], nv4[1], nv4[2], nv4[3]};
        {
          auto& cp = ch.card_plans[static_cast<size_t>(extra[0])];
          cp.is_first_stage = true;
          cp.is_terminal = false;
          cp.tp_rank = 0;
          cp.tp_size = 1;
          cp.layer_begin = 0;
          cp.layer_end = pre_l;
        }
        for (int r = 0; r < 4; ++r) {
          auto& cp = ch.card_plans[static_cast<size_t>(nv4[r])];
          cp.is_first_stage = false;
          cp.is_terminal = true;
          cp.has_dspark = in.has_dspark;
          cp.dspark_tpep4 = in.has_dspark;
          cp.tp_rank = r;
          cp.tp_size = 4;
          cp.layer_begin = pre_l;
          cp.layer_end = Config::kNumLayers;
        }
        ch.name = "Hybrid Pre-PP-1 (L0..L" + std::to_string(pre_l - 1) + ") + TP+EP-4 (L" +
                  std::to_string(pre_l) + "..L39)";
        if (!in.has_link_info) {
          ch.assumption_note =
              "assumed 4-GPU NVLink clique on cards [0..3] + 1 serial pre-stage on card [4] (VXDS_EP_AUX=0, VXDS_ZERO_SERIAL=1)";
        }
        return ds41_validate_topology_choice(std::move(ch));
      }

      // 3c) Legacy Pre-Serial + NVLink TP+EP-4 + Post-Serial (1 terminal GPU)
      // Enforce `pre_l >= n_pre_gpus` and balanced positive layer counts on every pre-stage (Codex R4 P1-04).
      const int post_l = std::clamp(resolve_int(in.post_layers_override, "VXDS_POST_LAYERS", in.has_dspark ? 3 : 4),
                                    3, 12);
      const int n_pre_gpus = (extra.size() >= 2) ? static_cast<int>(extra.size() - 1) : 0;
      const int min_tp_l = (n_pre_gpus <= Config::kNumLayers - post_l - 4) ? 4 : 1;
      const int max_pre_l = Config::kNumLayers - post_l - min_tp_l;
      if (n_pre_gpus <= max_pre_l) {
        const int pre_l = (n_pre_gpus > 0)
                              ? std::clamp(resolve_int(in.pre_layers_override, "VXDS_PRE_LAYERS", std::max(8, n_pre_gpus)),
                                           n_pre_gpus, max_pre_l)
                              : 0;
        const int tp_end = Config::kNumLayers - post_l;
        ch.kind = Ds41TopologyKind::HybridPreTpEp4PostSerial;
        ch.pre_layers = pre_l;
        ch.post_layers = post_l;
        int cur_l = 0;
        const int pre_base = (n_pre_gpus > 0) ? (pre_l / n_pre_gpus) : 0;
        const int pre_rem = (n_pre_gpus > 0) ? (pre_l % n_pre_gpus) : 0;
        for (int si = 0; si < n_pre_gpus; ++si) {
          const int ci = extra[static_cast<size_t>(si)];
          const int lb = cur_l;
          const int le = cur_l + pre_base + ((si < pre_rem) ? 1 : 0);
          cur_l = le;
          ch.pre_serial_indices.push_back(ci);
          ch.primary_indices.push_back(ci);
          auto& cp = ch.card_plans[static_cast<size_t>(ci)];
          cp.is_first_stage = (si == 0);
          cp.is_terminal = false;
          cp.tp_rank = 0;
          cp.tp_size = 1;
          cp.layer_begin = lb;
          cp.layer_end = le;
        }
        ch.tpep4_indices.assign(nv4, nv4 + 4);
        for (int r = 0; r < 4; ++r) {
          ch.primary_indices.push_back(nv4[r]);
          auto& cp = ch.card_plans[static_cast<size_t>(nv4[r])];
          cp.is_first_stage = (n_pre_gpus == 0 && r == 0);
          cp.is_terminal = false;
          cp.tp_rank = r;
          cp.tp_size = 4;
          cp.layer_begin = cur_l;
          cp.layer_end = tp_end;
        }
        const int term_ci = extra.back();
        ch.post_serial_indices = {term_ci};
        ch.primary_indices.push_back(term_ci);
        {
          auto& cp = ch.card_plans[static_cast<size_t>(term_ci)];
          cp.is_first_stage = false;
          cp.is_terminal = true;
          cp.has_dspark = in.has_dspark;
          cp.dspark_tpep4 = false;
          cp.tp_rank = 0;
          cp.tp_size = 1;
          cp.layer_begin = tp_end;
          cp.layer_end = Config::kNumLayers;
        }
        ch.name = (n_pre_gpus > 0)
                      ? ("Hybrid Pre-PP-" + std::to_string(n_pre_gpus) + " (L0..L" + std::to_string(pre_l - 1) +
                         ") + TP+EP-4 (L" + std::to_string(cur_l) + "..L" + std::to_string(tp_end - 1) +
                         ") + Post-PP-1 (L" + std::to_string(tp_end) + "..L39)")
                      : ("Hybrid TP+EP-4 (L0..L" + std::to_string(tp_end - 1) + ") + Post-PP-1 (L" +
                         std::to_string(tp_end) + "..L39)");
        if (!in.has_link_info) {
          ch.assumption_note =
              "assumed 4-GPU NVLink clique on cards [0..3] + serial PP stages on remaining cards (VXDS_EP_AUX=0)";
        }
        return ds41_validate_topology_choice(std::move(ch));
      }
    }
  }

  // Default: VRAM-weighted balanced serial pipeline parallelism (1..min(N, kNumLayers) active GPUs)
  ch.kind = Ds41TopologyKind::Pp;
  const std::vector<int> counts = ds41_compute_weighted_pp_layer_counts(
      n, in.card_avail_vram_bytes, 0, Config::kNumLayers, in.has_dspark, in.has_vision);
  const int active_n = static_cast<int>(counts.size());
  ch.primary_indices.reserve(static_cast<size_t>(active_n));
  int cur_l = 0;
  for (int i = 0; i < active_n; ++i) {
    ch.primary_indices.push_back(i);
    auto& cp = ch.card_plans[static_cast<size_t>(i)];
    cp.is_first_stage = (i == 0);
    cp.is_terminal = (i + 1 == active_n);
    cp.has_dspark = (i + 1 == active_n) && in.has_dspark;
    cp.dspark_tpep4 = false;
    cp.tp_rank = 0;
    cp.tp_size = 1;
    cp.layer_begin = cur_l;
    cp.layer_end = cur_l + counts[static_cast<size_t>(i)];
    cur_l = cp.layer_end;
  }
  for (int i = active_n; i < n; ++i) {
    auto& cp = ch.card_plans[static_cast<size_t>(i)];
    cp.is_unused = true;
    cp.layer_begin = 0;
    cp.layer_end = 0;
  }
  ch.name = "PP-" + std::to_string(active_n);
  return ds41_validate_topology_choice(std::move(ch));
}

// Exact LM head VRAM bytes matching `ds41_engine.cu:4341-4369`:
//   - Default FP8 (`!strict_lossless`): 129280 * 5120 * 1 + (129280/32) * (5120/32) * 1 = 662,560,000 B (631.87 MiB)
//   - Lossless FP16 (`strict_lossless`): 129280 * 5120 * 2 = 1,323,827,200 B (1,262.50 MiB)
inline uint64_t ds41_lm_head_vram_bytes(bool strict_lossless) {
  bool use_fp8_head = !strict_lossless;
  if (!strict_lossless) {
    if (const auto b = parse_env_bool("VX_DS41_EXACT_HEAD"); b.has_value()) {
      use_fp8_head = !*b;
    }
    if (const auto b = parse_env_bool("VXDS_FP8_LM_HEAD"); b.has_value()) {
      use_fp8_head = *b;
    }
  }
  const uint64_t v = static_cast<uint64_t>(Config::kVocabSize);
  const uint64_t d = static_cast<uint64_t>(Config::kDim);
  if (use_fp8_head) {
    return v * d + (v / 32ULL) * (d / 32ULL);
  }
  return v * d * sizeof(uint16_t);
}

struct Ds41PlanCard {
  uint64_t vram_bytes = 0;
  std::string label;
  bool integrated = false;
};

struct Ds41PlanRequest {
  ResolvedDs41Paths paths;
  std::vector<Ds41PlanCard> cards;
  uint64_t ram_total_bytes = 0;
  uint64_t ram_avail_bytes = 0;
  uint64_t margin_bytes = 500000000ULL;  // 0.5 GB default matching vx plan
  int ctx = 32768;
  int slots = 1;
  int max_chunk = 512;
  bool strict_lossless = false;
  bool include_dspark = true;
  bool include_vision = false;
  bool what_if_cards = false;
  // Explicit opt-in for synthetic unit tests that intentionally pass unreadable/missing files.
  // Production `vx plan` keeps this `false` so corrupt/unreadable shards fail immediately instead of estimating.
  bool allow_estimated_weights = false;
  // Optional live/synthetic N*N link matrices for topology selection.
  bool has_link_info = false;
  std::vector<uint8_t> p2p_matrix;
  std::vector<uint8_t> native_atomic_matrix;
  std::vector<int> perf_rank_matrix;
  // Optional env-policy overrides (-1 = read env; >=0 = explicit).
  int force_pp_override = -1;
  int nvlink_tpep_override = -1;
  int pre_tp2_override = -1;
  int ep_aux_override = -1;
  int zero_serial_override = -1;
  int pre_layers_override = -1;
  int post_layers_override = -1;
  std::string mode_name = "default";
};

struct Ds41PlanGpuResult {
  std::string label;
  bool is_local_aux = false;
  int layer_begin = 0;
  int layer_end = 0;
  uint64_t total_vram = 0;
  uint64_t fixed_reserve = 0;
  uint64_t dense_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t scratch_bytes = 0;
  uint64_t sidecar_vram_bytes = 0;  // DSpark + Vision
  uint64_t margin_bytes = 0;
  uint64_t mandatory_vram = 0;
  uint64_t expert_vram_budget = 0;
  int owned_experts = 0;
  int resident_experts = 0;
  bool fits_mandatory = false;
};

struct Ds41PlanResult {
  bool ok = false;
  bool feasible = false;
  bool weights_estimated = false;
  std::string error;
  Ds41TopologyKind topology_kind = Ds41TopologyKind::Pp;
  std::string topology_name;
  std::string topology_assumption_note;
  int total_experts = Config::kNumLayers * Config::kNumRoutedExperts;
  int resident_experts = 0;
  int ram_cold_experts = 0;
  double vram_residency_pct = 0.0;
  double avg_expert_bpw = 0.0;

  uint64_t lm_head_vram_bytes = 0;
  uint64_t total_dense_bytes = 0;
  uint64_t total_expert_bytes = 0;
  uint64_t avg_expert_slab_bytes = 0;
  uint64_t dspark_vram_bytes = 0;
  uint64_t vision_vram_bytes = 0;
  uint64_t engram_file_bytes = 0;
  uint64_t total_vram_bytes = 0;
  uint64_t total_mandatory_vram = 0;
  uint64_t total_expert_vram_budget = 0;
  uint64_t vram_expert_bytes = 0;
  uint64_t ram_cold_expert_bytes = 0;
  uint64_t ram_kv_snapshot_bytes = 0;
  uint64_t ram_kv_swap_snapshot_bytes = 0;
  uint64_t ram_staging_bytes = 0;
  uint64_t ram_required_bytes = 0;
  uint64_t ram_budget_bytes = 0;
  bool vram_mandatory_ok = false;
  bool ram_cold_ok = false;
  std::string verdict_reason;
  std::vector<Ds41PlanGpuResult> gpus;
};

inline uint64_t ds41_expert_slab_bytes_for_dtype(DType dt) {
  const uint64_t dim = static_cast<uint64_t>(Config::kDim);
  const uint64_t inter = static_cast<uint64_t>(Config::kMoeInterDim);
  const uint64_t total_elems = 3ULL * dim * inter;  // w1 + w3 + w2
  switch (dt) {
    case DType::VTQ_T2:      return (total_elems / 128ULL) * 34ULL;
    case DType::VTQ_T25:     return (total_elems / 128ULL) * 42ULL;
    case DType::VTQ_T3:      return (total_elems / 128ULL) * 50ULL;
    case DType::VTQ_T35:     return (total_elems / 128ULL) * 58ULL;
    case DType::VTQ_T4:      return (total_elems / 128ULL) * 66ULL;
    case DType::VTQ_T5:      return (total_elems / 128ULL) * 82ULL;
    case DType::MXFP4_BLK32: return (total_elems / 32ULL) * 17ULL;
    case DType::NVFP3_BLK32: return (total_elems / 32ULL) * 14ULL;
    case DType::FP4_E2M1_X2: return (total_elems / 32ULL) * 17ULL;  // packed on load into MXFP4_BLK32
    default:                 return (total_elems / 128ULL) * 50ULL; // VTQ_T3 canonical fallback
  }
}

inline bool ds41_is_routed_expert_tensor_name(const std::string& name) {
  return name.find(".experts.") != std::string::npos ||
         name.find("_exps.") != std::string::npos ||
         name.find(".mlp.experts.") != std::string::npos;
}

inline bool ds41_is_engram_tensor_name(const std::string& name) {
  return name.rfind("engram.", 0) == 0 ||
         name.find("engram.embed") != std::string::npos ||
         name.find("engram.meta.") != std::string::npos;
}

inline bool ds41_is_lm_head_tensor_name(const std::string& name) {
  return name == "head.weight" || name == "lm_head.weight" || name == "output.weight";
}

inline uint64_t ds41_safe_file_size(const std::filesystem::path& p) {
  if (p.empty()) return 0ULL;
  std::error_code ec;
  if (std::filesystem::is_regular_file(p, ec)) {
    const auto sz = std::filesystem::file_size(p, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
  }
  return 0ULL;
}

// Compute per-slot CSA2 KV + Indexer cache bytes for layers `[l_begin, l_end)` at context length `ctx`.
inline uint64_t ds41_csa2_kv_bytes_for_range(int l_begin, int l_end, int ctx, int slots) {
  bool need_kv_slot[4] = {false, false, false, false};
  for (int l = l_begin; l < l_end; ++l) {
    const int kvs = Config::kv_source_of(l);
    if (kvs >= 0) need_kv_slot[Config::kv_source_slot(kvs)] = true;
  }
  uint64_t per_slot = 0ULL;
  for (int s = 0; s < 4; ++s) {
    if (!need_kv_slot[s]) continue;
    const uint64_t ratio = (s < 3) ? 2ULL : 1ULL;
    const uint64_t cap = static_cast<uint64_t>(ctx) / ratio + static_cast<uint64_t>(Config::kMaxSpecWindow);
    per_slot += cap * static_cast<uint64_t>(Config::kHeadDim + Config::kIndexHeadDim) * sizeof(uint16_t);
  }
  // Sliding window KV + backup rings across assigned layers: 2 * 128 * 512 * 2 B per layer
  const uint64_t n_layers = static_cast<uint64_t>(std::max(0, l_end - l_begin));
  per_slot += n_layers * 2ULL * static_cast<uint64_t>(Config::kSlidingWindow) *
              static_cast<uint64_t>(Config::kHeadDim) * sizeof(uint16_t);
  return per_slot * static_cast<uint64_t>(std::max(1, slots));
}

// Per-inactive-slot host RAM KV snapshot bytes matching `Ds41StagePipeline::snapshot_kv()` (Codex R3 P1-01 + R4 P1-01):
// DeepSeek-V4.1 keeps 1 active KV set on GPU and parks `(slots - 1)` inactive slots as host-RAM snapshots.
// Because `snapshot_kv()` snapshots every serial stage and every TP group's rank 0 independently, compressed KV
// sources shared across stage boundaries (e.g. L20 shared by TP4 [8,36) and Post-PP [36,40), or PP-2 [0,28) and [28,40))
// are duplicated per snapshotted stage.
inline uint64_t ds41_host_kv_snapshot_bytes(const Ds41TopologyChoice& topo,
                                            int ctx, int max_chunk, bool include_dspark) {
  uint64_t b = 0ULL;
  const uint64_t mh_rows = static_cast<uint64_t>(std::max(max_chunk, Config::kSlidingWindow));
  bool any_stage = false;
  for (const auto& cp : topo.card_plans) {
    if (cp.is_local_aux || cp.is_unused || cp.tp_rank != 0) continue;
    any_stage = true;
    bool need_kv_slot[4] = {false, false, false, false};
    for (int l = cp.layer_begin; l < cp.layer_end; ++l) {
      const int kvs = Config::kv_source_of(l);
      if (kvs >= 0) need_kv_slot[Config::kv_source_slot(kvs)] = true;
      if (Config::is_kv_source(l)) {
        // Compressor carryover state (`comp_kv_state` + `comp_sc_state`, each [2 * kHeadDim] FP32)
        b += 2ULL * 2ULL * static_cast<uint64_t>(Config::kHeadDim) * sizeof(float);
      }
    }
    for (int s = 0; s < 4; ++s) {
      if (!need_kv_slot[s]) continue;
      const uint64_t ratio = (s < 3) ? 2ULL : 1ULL;
      const uint64_t cap = static_cast<uint64_t>(ctx) / ratio + static_cast<uint64_t>(Config::kMaxSpecWindow);
      b += cap * static_cast<uint64_t>(Config::kHeadDim + Config::kIndexHeadDim) * sizeof(uint16_t);
    }
    const uint64_t n_layers = static_cast<uint64_t>(std::max(0, cp.layer_end - cp.layer_begin));
    b += n_layers * static_cast<uint64_t>(Config::kSlidingWindow) *
         static_cast<uint64_t>(Config::kHeadDim) * sizeof(uint16_t);
    if (cp.is_terminal) {
      b += mh_rows * 3ULL * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t);
    }
  }
  if (!any_stage) {
    // Fallback for synthetic single-stage callers without card_plans
    for (int s = 0; s < 4; ++s) {
      const uint64_t ratio = (s < 3) ? 2ULL : 1ULL;
      const uint64_t cap = static_cast<uint64_t>(ctx) / ratio + static_cast<uint64_t>(Config::kMaxSpecWindow);
      b += cap * static_cast<uint64_t>(Config::kHeadDim + Config::kIndexHeadDim) * sizeof(uint16_t);
    }
    b += static_cast<uint64_t>(Config::kNumLayers) * static_cast<uint64_t>(Config::kSlidingWindow) *
         static_cast<uint64_t>(Config::kHeadDim) * sizeof(uint16_t);
    b += 4ULL * 2ULL * 2ULL * static_cast<uint64_t>(Config::kHeadDim) * sizeof(float);
    b += mh_rows * 3ULL * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t);
  }
  // Engram & suffix histories (stored once per slot)
  b += 2ULL * static_cast<uint64_t>(std::max(0, ctx)) * sizeof(int32_t);
  if (include_dspark) {
    b += static_cast<uint64_t>(Config::kNumMtpLayers) * static_cast<uint64_t>(Config::kSlidingWindow) *
         static_cast<uint64_t>(Config::kHeadDim) * sizeof(uint16_t);
  }
  return b;
}

inline uint64_t ds41_host_kv_snapshot_bytes(int ctx, int max_chunk, bool include_dspark) {
  Ds41TopologyChoice single{};
  single.card_plans.push_back(Ds41CardStagePlan{
      /*card_idx=*/0, /*is_local_aux=*/false, /*is_unused=*/false,
      /*is_first_stage=*/true, /*is_terminal=*/true, /*has_dspark=*/include_dspark,
      /*dspark_tpep4=*/false, /*tp_rank=*/0, /*tp_size=*/1,
      /*layer_begin=*/0, /*layer_end=*/Config::kNumLayers});
  return ds41_host_kv_snapshot_bytes(single, ctx, max_chunk, include_dspark);
}

// Compute runtime activation + CSA2 prefill scratch bytes for a primary stage GPU.
inline uint64_t ds41_stage_scratch_bytes(int l_begin, int l_end, int ctx, int max_chunk,
                                         int tp_size, bool is_terminal) {
  const uint64_t mc = static_cast<uint64_t>(std::max(64, max_chunk));
  const uint64_t ctx_cap = static_cast<uint64_t>(ctx) + static_cast<uint64_t>(Config::kMaxSpecWindow);
  const uint64_t tp = static_cast<uint64_t>(std::max(1, tp_size));
  const uint64_t local_heads = static_cast<uint64_t>(Config::kNumHeads) / tp;
  const uint64_t local_og = static_cast<uint64_t>(Config::kOGroups) / tp;
  const uint64_t local_sh_inter = static_cast<uint64_t>(Config::kMoeInterDim) / tp;

  uint64_t b = 0ULL;
  const bool need_cand = (l_end > Config::kCandidateSourceLayer);
  if (need_cand) b += mc * ctx_cap;                         // candidate_mask (uint8)
  b += mc * ctx_cap * sizeof(float);                        // d_idx_scores (f32)
  b += mc * static_cast<uint64_t>(Config::kIndexTopK) * sizeof(int32_t);
  b += mc * 4ULL * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t) * 2ULL;  // d_h4 + d_h4_alt
  b += mc * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t) * 2ULL;         // d_x + d_sub
  b += mc * local_heads * static_cast<uint64_t>(Config::kHeadDim) * sizeof(uint16_t) * 2ULL;  // d_q + d_attn_o
  b += mc * local_og * static_cast<uint64_t>(Config::kOLoraRank) * sizeof(uint16_t);
  b += mc * local_sh_inter * sizeof(uint16_t) * 3ULL;
  b += mc * static_cast<uint64_t>(Config::kIndexNumHeads * Config::kIndexHeadDim) * sizeof(uint16_t);
  b += mc * static_cast<uint64_t>(Config::kDim) * sizeof(float) * (tp > 1 ? 2ULL : 1ULL);  // d_y_accum
  if (tp > 1) {
    b += mc * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t) * 2ULL;  // d_sub_local[2]
    b += mc * static_cast<uint64_t>(Config::kDim) * sizeof(float) * 2ULL;     // y_cold_dev_tp[2]
  } else {
    b += mc * static_cast<uint64_t>(Config::kDim) * sizeof(float);
  }
  if (is_terminal) {
    const uint64_t hidden_rows = static_cast<uint64_t>(Config::kSlidingWindow);
    b += hidden_rows * 3ULL * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t);  // d_main_hiddens (128 rows)
    const uint64_t vocab_rows = static_cast<uint64_t>(Config::kVocabSize) / ((tp == 4) ? 4ULL : 1ULL);
    b += static_cast<uint64_t>(Config::kMaxSpecWindow) * vocab_rows * sizeof(float);   // d_logits
  }
  // ExpertPool staging + bounded 2048-row intermediate scratch + VTQ/Q8 activation prequant scratch
  b += (96ULL << 20);
  (void)l_begin;
  return b;
}

inline Ds41PlanResult plan_deepseek_v41(const Ds41PlanRequest& req) {
  Ds41PlanResult res{};
  if (req.cards.empty()) {
    res.error = "no cards: give --cards (what-if) or run on a machine with CUDA GPUs";
    return res;
  }
  if (req.ctx < 64 || req.ctx > Config::kMaxPosEmbed) {
    res.error = "ctx " + std::to_string(req.ctx) + " outside [64, " + std::to_string(Config::kMaxPosEmbed) + "]";
    return res;
  }
  if (!ds41_validate_slots(req.slots, &res.error)) {
    return res;
  }
  if (req.max_chunk < 64 || req.max_chunk > 4096) {
    res.error = "chunk-max " + std::to_string(req.max_chunk) + " outside [64, 4096]";
    return res;
  }

  // 1. Inspect core shard metadata (header-only mmap) with strict error propagation (P1-03) and
  //    mutually exclusive tensor classification (P1-02: never double-count Raw Safetensors sidecars!).
  uint64_t measured_dense_body = 0ULL;
  uint64_t measured_head_raw = 0ULL;
  uint64_t measured_expert_raw = 0ULL;
  uint64_t measured_expert_vram = 0ULL;
  uint64_t measured_dspark_vram = 0ULL;
  uint64_t measured_vision_vram = 0ULL;
  uint64_t measured_engram_bytes = 0ULL;
  int measured_expert_tensors = 0;
  bool opened = false;
  if (!req.paths.core_paths.empty()) {
    VxdsShard shard;
    std::string serr;
    if (!shard.open_any(req.paths.core_paths.front(), &serr, req.paths.engram_meta_bin_path)) {
      if (!req.allow_estimated_weights) {
        res.error = serr.empty()
                        ? ("failed to open DeepSeek-V4.1 checkpoint: " +
                           vx::platform::path_to_utf8(req.paths.core_paths.front()))
                        : serr;
        return res;
      }
    } else {
      opened = true;
      for (size_t i = 1; i < req.paths.core_paths.size(); ++i) {
        std::string xerr;
        if (!shard.open_extra_any(req.paths.core_paths[i], &xerr)) {
          if (!req.allow_estimated_weights) {
            res.error = xerr.empty()
                            ? ("failed to open extra DeepSeek-V4.1 shard: " +
                               vx::platform::path_to_utf8(req.paths.core_paths[i]))
                            : xerr;
            return res;
          }
          opened = false;
          break;
        }
      }
    }
    if (opened) {
      auto packed_vram_bytes = [](const TensorView& tv, bool is_expert_tensor) -> uint64_t {
        if (tv.dtype == DType::FP4_E2M1_X2) {
          return (tv.nbytes / 16ULL) * 17ULL;
        }
        if (is_expert_tensor && tv.dtype == DType::UE8M0) {
          return 0ULL;  // Already accounted for inside FP4_E2M1_X2 -> MXFP4_BLK32 packing
        }
        return tv.nbytes;
      };
      for (const auto& tv : shard.tensors()) {
        // Mutually exclusive classification: Engram | DSpark (`mtp.*`) | Vision (`vision.*`) | LM head | Experts | Core dense
        if (ds41_is_engram_tensor_name(tv.name)) {
          measured_engram_bytes += tv.nbytes;
        } else if (tv.name.rfind("mtp.", 0) == 0) {
          const bool is_exp = ds41_is_routed_expert_tensor_name(tv.name);
          measured_dspark_vram += packed_vram_bytes(tv, is_exp);
        } else if (tv.name.rfind("vision.", 0) == 0) {
          measured_vision_vram += tv.nbytes;
        } else if (ds41_is_lm_head_tensor_name(tv.name)) {
          measured_head_raw += tv.nbytes;
        } else if (ds41_is_routed_expert_tensor_name(tv.name)) {
          measured_expert_raw += tv.nbytes;
          ++measured_expert_tensors;
          measured_expert_vram += packed_vram_bytes(tv, true);
        } else {
          measured_dense_body += tv.nbytes;
        }
      }
    }
  }
  (void)measured_head_raw;
  (void)measured_expert_raw;

  // Canonical DeepSeek-V4.1 architectural fallback when inspecting an empty/synthetic test fixture
  const int kTotExperts = Config::kNumLayers * Config::kNumRoutedExperts;  // 15,360
  const uint64_t lm_head_bytes = ds41_lm_head_vram_bytes(req.strict_lossless);
  const uint64_t kDefaultDenseBodyBytes = (15ULL << 30) - ds41_lm_head_vram_bytes(/*strict_lossless=*/true);
  const uint64_t kDefaultExpertSlab = ds41_expert_slab_bytes_for_dtype(
      (req.paths.format == SourceFormat::RawSafetensors) ? DType::MXFP4_BLK32 : DType::VTQ_T3);
  const uint64_t kDefaultAllExperts = static_cast<uint64_t>(kTotExperts) * kDefaultExpertSlab;

  uint64_t body_dense_bytes = 0ULL;
  if (opened && measured_expert_tensors >= Config::kNumLayers && measured_expert_vram >= (1ULL << 30)) {
    body_dense_bytes = std::max<uint64_t>(measured_dense_body, 2ULL << 30);
    res.total_expert_bytes = measured_expert_vram;
    res.weights_estimated = false;
  } else {
    body_dense_bytes = kDefaultDenseBodyBytes;
    res.total_expert_bytes = kDefaultAllExperts;
    res.weights_estimated = true;
  }
  res.lm_head_vram_bytes = lm_head_bytes;
  res.total_dense_bytes = body_dense_bytes + lm_head_bytes;
  res.total_experts = kTotExperts;
  res.avg_expert_slab_bytes = std::max<uint64_t>(1ULL, res.total_expert_bytes / static_cast<uint64_t>(kTotExperts));
  // Active bits per weight across 3 * 5120 * 2304 = 35,389,440 weights per expert
  constexpr double kWeightsPerExpert = 3.0 * static_cast<double>(Config::kDim) * static_cast<double>(Config::kMoeInterDim);
  res.avg_expert_bpw = (static_cast<double>(res.avg_expert_slab_bytes) * 8.0) / kWeightsPerExpert;

  auto is_embedded_sidecar = [&](const std::filesystem::path& sp) -> bool {
    if (sp.empty()) return false;
    std::error_code ec;
    for (const auto& cp : req.paths.core_paths) {
      if (sp == cp) return true;
      if (std::filesystem::equivalent(sp, cp, ec) && !ec) return true;
    }
    return false;
  };

  if (req.include_dspark && !req.paths.dspark_path.empty()) {
    if (req.paths.format == SourceFormat::RawSafetensors && is_embedded_sidecar(req.paths.dspark_path)) {
      res.dspark_vram_bytes = (measured_dspark_vram > 0ULL)
                                  ? measured_dspark_vram
                                  : (req.allow_estimated_weights ? (2ULL << 30) : 0ULL);
    } else {
      const uint64_t sz = ds41_safe_file_size(req.paths.dspark_path);
      res.dspark_vram_bytes = (sz >= (256ULL << 20)) ? sz : (req.allow_estimated_weights ? (2ULL << 30) : sz);
    }
  }
  if (req.include_vision && !req.paths.vision_path.empty()) {
    if (req.paths.format == SourceFormat::RawSafetensors && is_embedded_sidecar(req.paths.vision_path)) {
      res.vision_vram_bytes = (measured_vision_vram > 0ULL)
                                  ? measured_vision_vram
                                  : (req.allow_estimated_weights ? (1200ULL << 20) : 0ULL);
    } else {
      const uint64_t sz = ds41_safe_file_size(req.paths.vision_path);
      res.vision_vram_bytes = (sz >= (128ULL << 20)) ? sz : (req.allow_estimated_weights ? (1200ULL << 20) : sz);
    }
  }
  if (!req.paths.engram_path.empty()) {
    if (req.paths.format == SourceFormat::RawSafetensors && is_embedded_sidecar(req.paths.engram_path)) {
      res.engram_file_bytes = measured_engram_bytes;
    } else {
      res.engram_file_bytes = ds41_safe_file_size(req.paths.engram_path);
    }
  }

  // 2. Partition cards via shared DeepSeek-V4.1 host topology & stage-range selector (Codex R3 P1-02 + R4 P1-03/P1-04).
  const int n_cards = static_cast<int>(req.cards.size());
  Ds41TopologyInput tin{};
  tin.n_cards = n_cards;
  tin.has_dspark = req.include_dspark && !req.paths.dspark_path.empty();
  tin.has_vision = req.include_vision && !req.paths.vision_path.empty();
  tin.card_avail_vram_bytes.reserve(static_cast<size_t>(n_cards));
  for (int i = 0; i < n_cards; ++i) {
    tin.card_avail_vram_bytes.push_back(req.cards[static_cast<size_t>(i)].vram_bytes);
  }
  tin.has_link_info = req.has_link_info;
  tin.p2p_matrix = req.p2p_matrix;
  tin.native_atomic_matrix = req.native_atomic_matrix;
  tin.perf_rank_matrix = req.perf_rank_matrix;
  tin.force_pp_override = req.force_pp_override;
  tin.nvlink_tpep_override = req.nvlink_tpep_override;
  tin.pre_tp2_override = req.pre_tp2_override;
  tin.ep_aux_override = req.ep_aux_override;
  tin.zero_serial_override = req.zero_serial_override;
  tin.pre_layers_override = req.pre_layers_override;
  tin.post_layers_override = req.post_layers_override;
  const Ds41TopologyChoice topo = ds41_select_host_topology(tin);
  if (!topo.ok) {
    res.error = topo.error.empty() ? "deepseek_v41: invalid host topology selection" : topo.error;
    return res;
  }

  res.topology_kind = topo.kind;
  res.topology_name = topo.name;
  res.topology_assumption_note = topo.assumption_note;

  // Global Waterfill (`4+K` EP-Aux) pools routed experts across NVLink4 + LocalAux GPUs; ALL other topologies
  // (`PP`, `TP+EP-2`, `TP+EP-4`, and `VXDS_EP_AUX=0` hybrids) strictly restrict each GPU to the experts belonging
  // to its assigned `[layer_begin, layer_end)` and `ep_rank` (`(layer_end - layer_begin) * 384 / tp_size`) (Codex R4 P1-02).
  const bool uses_global_waterfill = (topo.kind == Ds41TopologyKind::TpEp4LocalAux);

  res.gpus.clear();
  res.gpus.reserve(static_cast<size_t>(n_cards));
  res.vram_mandatory_ok = true;
  uint64_t worst_vram_deficit = 0ULL;
  int worst_gpu_idx = -1;

  for (int i = 0; i < n_cards; ++i) {
    const auto& card = req.cards[static_cast<size_t>(i)];
    const auto& cp = topo.card_plans[static_cast<size_t>(i)];
    Ds41PlanGpuResult g{};
    g.label = card.label.empty() ? ("GPU " + std::to_string(i)) : card.label;
    g.total_vram = card.vram_bytes;
    g.margin_bytes = cp.is_unused ? 0ULL : req.margin_bytes;
    g.fixed_reserve = cp.is_unused ? 0ULL : std::min<uint64_t>(1024ULL << 20, card.vram_bytes / 4ULL);
    g.is_local_aux = cp.is_local_aux;
    g.layer_begin = cp.layer_begin;
    g.layer_end = cp.layer_end;

    if (cp.is_unused) {
      g.dense_bytes = 0ULL;
      g.kv_bytes = 0ULL;
      g.scratch_bytes = 0ULL;
      g.sidecar_vram_bytes = 0ULL;
      g.owned_experts = 0;
    } else if (cp.is_local_aux) {
      g.dense_bytes = 0ULL;
      g.kv_bytes = 0ULL;
      g.scratch_bytes = (384ULL << 20) + static_cast<uint64_t>(req.max_chunk) *
                                             static_cast<uint64_t>(Config::kDim) * (sizeof(uint16_t) + sizeof(float));
      g.sidecar_vram_bytes = 0ULL;
      g.owned_experts = kTotExperts;
    } else {
      const uint64_t n_l = static_cast<uint64_t>(std::max(0, cp.layer_end - cp.layer_begin));
      const uint64_t range_dense = (body_dense_bytes * n_l) / static_cast<uint64_t>(Config::kNumLayers);
      if (cp.tp_size == 4) {
        g.dense_bytes = (range_dense * 11ULL) / 40ULL + (cp.is_terminal ? (lm_head_bytes / 4ULL) : 0ULL);
      } else if (cp.tp_size == 2) {
        g.dense_bytes = (range_dense * 11ULL) / 20ULL + (cp.is_terminal ? lm_head_bytes : 0ULL);
      } else {
        g.dense_bytes = range_dense + (cp.is_terminal ? lm_head_bytes : 0ULL);
      }
      // DeepSeek-V4.1 holds 1 active KV set in GPU VRAM and snapshots `(slots - 1)` inactive slots in host RAM!
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(cp.layer_begin, cp.layer_end, req.ctx, /*slots=*/1);
      g.scratch_bytes = ds41_stage_scratch_bytes(cp.layer_begin, cp.layer_end, req.ctx, req.max_chunk,
                                                 cp.tp_size, cp.is_terminal);
      uint64_t sc_vram = 0ULL;
      if (cp.has_dspark) {
        sc_vram += cp.dspark_tpep4 ? (res.dspark_vram_bytes / 4ULL) : res.dspark_vram_bytes;
      }
      if (cp.is_first_stage) {
        sc_vram += res.vision_vram_bytes;
      }
      g.sidecar_vram_bytes = sc_vram;
      g.owned_experts = uses_global_waterfill
                            ? kTotExperts
                            : (static_cast<int>(n_l) * (Config::kNumRoutedExperts / std::max(1, cp.tp_size)));
    }

    g.mandatory_vram = g.fixed_reserve + g.dense_bytes + g.kv_bytes + g.scratch_bytes + g.sidecar_vram_bytes + g.margin_bytes;
    g.fits_mandatory = (g.mandatory_vram <= g.total_vram);
    if (g.fits_mandatory && !cp.is_unused) {
      g.expert_vram_budget = g.total_vram - g.mandatory_vram;
      const uint64_t raw_exp = g.expert_vram_budget / res.avg_expert_slab_bytes;
      g.resident_experts = static_cast<int>(std::min<uint64_t>(raw_exp, static_cast<uint64_t>(std::max(0, g.owned_experts))));
    } else if (cp.is_unused) {
      g.expert_vram_budget = 0ULL;
      g.resident_experts = 0;
    } else {
      g.expert_vram_budget = 0ULL;
      g.resident_experts = 0;
      const uint64_t def = g.mandatory_vram - g.total_vram;
      if (def > worst_vram_deficit) {
        worst_vram_deficit = def;
        worst_gpu_idx = i;
      }
      if (!g.is_local_aux) res.vram_mandatory_ok = false;
    }

    res.total_vram_bytes += g.total_vram;
    res.total_mandatory_vram += g.mandatory_vram;
    res.total_expert_vram_budget += g.expert_vram_budget;
    res.gpus.push_back(std::move(g));
  }

  // 3. Aggregate expert VRAM residency vs host DDR4 RAM cold offload + host KV snapshots.
  //    Steady-state holds `(slots - 1)` inactive slot snapshots; during a slot swap, the active
  //    slot is saved into host RAM before the target slot is restored and freed, so peak host RAM
  //    concurrently holds `slots` snapshots (`(slots - 1)` steady + 1 swap-in-flight) whenever `slots > 1`.
  int64_t total_slots = 0;
  for (const auto& g : res.gpus) total_slots += g.resident_experts;
  res.resident_experts = static_cast<int>(std::min<int64_t>(kTotExperts, total_slots));
  res.ram_cold_experts = kTotExperts - res.resident_experts;
  res.vram_residency_pct = 100.0 * static_cast<double>(res.resident_experts) / static_cast<double>(kTotExperts);
  res.vram_expert_bytes = static_cast<uint64_t>(res.resident_experts) * res.avg_expert_slab_bytes;
  res.ram_cold_expert_bytes = static_cast<uint64_t>(res.ram_cold_experts) * res.avg_expert_slab_bytes;
  const uint64_t per_snapshot_bytes =
      ds41_host_kv_snapshot_bytes(topo, req.ctx, req.max_chunk, req.include_dspark && !req.paths.dspark_path.empty());
  res.ram_kv_snapshot_bytes = static_cast<uint64_t>(std::max(0, req.slots - 1)) * per_snapshot_bytes;
  res.ram_kv_swap_snapshot_bytes = (req.slots > 1) ? per_snapshot_bytes : 0ULL;
  res.ram_staging_bytes = (res.ram_cold_experts > 0) ? (2ULL << 30) : (1ULL << 30);
  res.ram_required_bytes =
      res.ram_cold_expert_bytes + res.ram_kv_snapshot_bytes + res.ram_kv_swap_snapshot_bytes + res.ram_staging_bytes;
  res.ram_budget_bytes = (req.ram_avail_bytes > 0 && !req.what_if_cards)
                             ? std::min(req.ram_total_bytes, req.ram_avail_bytes)
                             : req.ram_total_bytes;
  res.ram_cold_ok = (res.ram_budget_bytes == 0ULL)
                        ? (res.ram_cold_experts == 0 && res.ram_kv_snapshot_bytes == 0ULL &&
                           res.ram_kv_swap_snapshot_bytes == 0ULL)
                        : (res.ram_required_bytes <= res.ram_budget_bytes);

  res.feasible = res.vram_mandatory_ok && res.ram_cold_ok;
  if (res.feasible) {
    if (res.ram_cold_experts == 0) {
      res.verdict_reason = "All-VRAM resident (100.0% routed experts in HBM2/VRAM, 0 cold CPU offload)";
    } else {
      char buf[192];
      std::snprintf(buf, sizeof(buf),
                    "Hybrid VRAM+RAM offload (%.1f%% experts in VRAM, %d cold experts / %.1f GiB in host RAM)",
                    res.vram_residency_pct, res.ram_cold_experts,
                    static_cast<double>(res.ram_cold_expert_bytes) / static_cast<double>(1ULL << 30));
      res.verdict_reason = buf;
    }
  } else if (!res.vram_mandatory_ok) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "mandatory dense+KV+scratch exceeds GPU %d VRAM by %.2f GiB",
                  worst_gpu_idx, static_cast<double>(worst_vram_deficit) / static_cast<double>(1ULL << 30));
    res.verdict_reason = buf;
  } else {
    const uint64_t def = res.ram_required_bytes - res.ram_budget_bytes;
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "host RAM requirement (cold experts + slot KV snapshots + staging) %.1f GiB exceeds %.1f GiB budget by %.1f GiB",
                  static_cast<double>(res.ram_required_bytes) / static_cast<double>(1ULL << 30),
                  static_cast<double>(res.ram_budget_bytes) / static_cast<double>(1ULL << 30),
                  static_cast<double>(def) / static_cast<double>(1ULL << 30));
    res.verdict_reason = buf;
  }

  res.ok = true;
  return res;
}

inline void print_deepseek_v41_plan(const Ds41PlanRequest& req, const Ds41PlanResult& res,
                                    const char* probe_tag = nullptr) {
  auto gib = [](uint64_t b) -> double { return static_cast<double>(b) / static_cast<double>(1ULL << 30); };
  auto mib = [](uint64_t b) -> double { return static_cast<double>(b) / static_cast<double>(1ULL << 20); };
  const char* fmt_s = VxdsShard::source_format_name(req.paths.format);
  const std::string main_s = !req.paths.core_paths.empty()
                                 ? vx::platform::path_to_utf8(req.paths.core_paths.front())
                                 : std::string("(model)");

  std::printf("model     deepseek_v41 (%s, %zu core shard(s)%s): %s\n",
              fmt_s, req.paths.core_paths.size(),
              res.weights_estimated ? ", weights estimated" : "",
              main_s.c_str());
  if (req.include_dspark && !req.paths.dspark_path.empty()) {
    std::printf("drafter   dspark-3l (%.2f GiB VRAM): %s\n",
                gib(res.dspark_vram_bytes), vx::platform::path_to_utf8(req.paths.dspark_path).c_str());
  }
  if (!req.paths.engram_path.empty()) {
    std::printf("engram    %.2f GiB host-sidecar (0 VRAM, mmap/NVMe): %s\n",
                gib(res.engram_file_bytes), vx::platform::path_to_utf8(req.paths.engram_path).c_str());
  }
  if (req.include_vision && !req.paths.vision_path.empty()) {
    std::printf("vision    %.2f GiB VRAM (GPU 0): %s\n",
                gib(res.vision_vram_bytes), vx::platform::path_to_utf8(req.paths.vision_path).c_str());
  }
  std::printf("workload  ctx=%d  slots=%d  chunk=%d  mode=%s  kv=csa2-native  lm_head=%.1f MiB (%s)\n",
              req.ctx, req.slots, req.max_chunk, req.mode_name.c_str(),
              mib(res.lm_head_vram_bytes),
              (res.lm_head_vram_bytes > (900ULL << 20)) ? "FP16 exact" : "FP8");
  std::printf("hardware  %zu GPU(s), %.2f GiB VRAM total | %.1f GiB host RAM (%s)%s\n",
              res.gpus.size(), gib(res.total_vram_bytes), gib(res.ram_budget_bytes),
              req.what_if_cards ? "what-if --cards/--ram" : "probed",
              probe_tag ? probe_tag : "");
  std::printf("topology  %s | avg expert %.2f MiB (%.3f bpw)\n",
              res.topology_name.c_str(),
              mib(res.avg_expert_slab_bytes),
              res.avg_expert_bpw);
  if (!res.topology_assumption_note.empty()) {
    std::printf("assume    %s\n", res.topology_assumption_note.c_str());
  }
  std::printf("weights   dense=%.2f GiB (incl. %.1f MiB lm_head)  experts=%.2f GiB (%d experts)\n",
              gib(res.total_dense_bytes), mib(res.lm_head_vram_bytes),
              gib(res.total_expert_bytes), res.total_experts);
  for (size_t i = 0; i < res.gpus.size(); ++i) {
    const auto& g = res.gpus[i];
    std::printf("  [%zu] %-18s %-8s L%02d..%02d | vram=%.2f GiB  fixed+dense+kv+scr=%.2f GiB  exp_vram=%.2f GiB (~%d exp)%s\n",
                i, g.label.c_str(), g.is_local_aux ? "aux" : "primary",
                g.layer_begin, g.layer_end, gib(g.total_vram), gib(g.mandatory_vram),
                gib(g.expert_vram_budget), g.resident_experts,
                g.fits_mandatory ? "" : "  [OVERFLOW]");
  }
  std::printf("residency vram=%d/%d experts (%.1f%%, %.2f GiB) | ram_cold=%d experts (%.2f GiB + %.2f GiB kv_snaps[%d+swap%d] + %.2f GiB staging = %.2f / %.2f GiB RAM)\n",
              res.resident_experts, res.total_experts, res.vram_residency_pct, gib(res.vram_expert_bytes),
              res.ram_cold_experts, gib(res.ram_cold_expert_bytes),
              gib(res.ram_kv_snapshot_bytes + res.ram_kv_swap_snapshot_bytes),
              std::max(0, req.slots - 1), (req.slots > 1) ? 1 : 0, gib(res.ram_staging_bytes),
              gib(res.ram_required_bytes), gib(res.ram_budget_bytes));
  std::printf("verdict   %s — %s\n", res.feasible ? "FEASIBLE" : "INFEASIBLE", res.verdict_reason.c_str());
}

}  // namespace vx::ds41
