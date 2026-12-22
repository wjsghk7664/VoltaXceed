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

enum class Ds41TopologyKind : uint8_t {
  Pp = 0,
  TpEp2,
  TpEp4,
  TpEp4LocalAux,
};

struct Ds41TopologyInput {
  int n_cards = 0;
  // Optional live/synthetic N*N row-major matrices (`[i * n_cards + j]`).
  // When `has_link_info == false` (what-if `--cards`), assumes bidirectional P2P for 2 GPUs
  // and a 4-GPU native-atomic NVLink clique on indices `{0, 1, 2, 3}` for >= 4 GPUs.
  bool has_link_info = false;
  std::vector<uint8_t> p2p_matrix;
  std::vector<uint8_t> native_atomic_matrix;
  std::vector<int> perf_rank_matrix;
  // Optional overrides (-1 = read env var; 0/1 = explicit override for deterministic tests).
  int force_pp_override = -1;
  int nvlink_tpep_override = -1;
  int pre_tp2_override = -1;
  int ep_aux_override = -1;
};

struct Ds41TopologyChoice {
  Ds41TopologyKind kind = Ds41TopologyKind::Pp;
  std::vector<int> primary_indices;  // Card indices in rank order
  std::vector<int> aux_indices;      // Local PCIe EP-Aux card indices
  std::string name;
  std::string assumption_note;       // Non-empty when what-if link assumptions were applied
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

// Shared host topology selector mirroring `Ds41StagePipeline::init()` in `ds41_engine.cu`.
inline Ds41TopologyChoice ds41_select_host_topology(const Ds41TopologyInput& in) {
  Ds41TopologyChoice ch{};
  const int n = in.n_cards;
  if (n <= 0) return ch;

  auto resolve_flag = [](int ovr, const char* env_name, bool def_val) -> bool {
    if (ovr >= 0) return ovr != 0;
    if (const char* ev = std::getenv(env_name); ev && *ev) return std::atoi(ev) != 0;
    return def_val;
  };

  const bool force_pp = resolve_flag(in.force_pp_override, "VXDS_FORCE_PP", false);
  const bool want_tpep = !force_pp && resolve_flag(in.nvlink_tpep_override, "VXDS_NVLINK_TPEP", true);
  const bool want_pre_tp2 = resolve_flag(in.pre_tp2_override, "VXDS_PRE_TP2", true);
  const bool want_ep_aux = resolve_flag(in.ep_aux_override, "VXDS_EP_AUX", true);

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
    if (has_p2p) {
      ch.kind = Ds41TopologyKind::TpEp2;
      ch.primary_indices = {0, 1};
      ch.name = "TP+EP-2 (P2P)";
      return ch;
    }
  }

  if (want_tpep && n >= 4) {
    int nv4[4] = {0, 1, 2, 3};
    std::vector<int> aux;
    bool has_clique = false;
    if (in.has_link_info) {
      has_clique = ds41_find_native_atomic_clique_4(n, in.p2p_matrix, in.native_atomic_matrix,
                                                    in.perf_rank_matrix, nv4, aux);
    } else {
      has_clique = true;
      for (int i = 4; i < n; ++i) aux.push_back(i);
      ch.assumption_note = (n > 4)
                               ? "assumed 4-GPU native-atomic NVLink clique on cards [0..3] + Local PCIe EP-Aux on remaining cards (set VXDS_FORCE_PP=1 for PP)"
                               : "assumed 4-GPU native-atomic NVLink clique across what-if cards (set VXDS_FORCE_PP=1 for PP-4)";
    }
    if (has_clique) {
      if (!aux.empty() && want_ep_aux) {
        ch.kind = Ds41TopologyKind::TpEp4LocalAux;
        ch.primary_indices.assign(nv4, nv4 + 4);
        ch.aux_indices = std::move(aux);
        ch.name = "TP+EP-4 + " + std::to_string(ch.aux_indices.size()) + " Local PCIe EP-Aux";
        return ch;
      }
      if (aux.empty()) {
        ch.kind = Ds41TopologyKind::TpEp4;
        ch.primary_indices.assign(nv4, nv4 + 4);
        ch.name = "TP+EP-4 (NVLink)";
        return ch;
      }
      // `n > 4 && !want_ep_aux`: fall through to PP-N (conservative planner model matching disabled EP-Aux)
    }
  }

  ch.kind = Ds41TopologyKind::Pp;
  ch.primary_indices.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) ch.primary_indices.push_back(i);
  ch.name = "PP-" + std::to_string(n);
  return ch;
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
  // Optional env-policy overrides (-1 = read env; 0/1 = explicit).
  int force_pp_override = -1;
  int nvlink_tpep_override = -1;
  int pre_tp2_override = -1;
  int ep_aux_override = -1;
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
    const uint64_t hidden_rows = std::max<uint64_t>(mc, static_cast<uint64_t>(Config::kSlidingWindow));
    b += hidden_rows * 3ULL * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t);  // d_main_hiddens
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
  if (req.slots < 1 || req.slots > 4096) {
    res.error = "slots " + std::to_string(req.slots) + " outside [1, 4096]";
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

  // 2. Partition cards via shared DeepSeek-V4.1 host topology selector (P1-04).
  const int n_cards = static_cast<int>(req.cards.size());
  Ds41TopologyInput tin{};
  tin.n_cards = n_cards;
  tin.has_link_info = req.has_link_info;
  tin.p2p_matrix = req.p2p_matrix;
  tin.native_atomic_matrix = req.native_atomic_matrix;
  tin.perf_rank_matrix = req.perf_rank_matrix;
  tin.force_pp_override = req.force_pp_override;
  tin.nvlink_tpep_override = req.nvlink_tpep_override;
  tin.pre_tp2_override = req.pre_tp2_override;
  tin.ep_aux_override = req.ep_aux_override;
  const Ds41TopologyChoice topo = ds41_select_host_topology(tin);

  res.topology_kind = topo.kind;
  res.topology_name = topo.name;
  res.topology_assumption_note = topo.assumption_note;

  // Map card index -> role and rank
  std::vector<bool> card_is_aux(static_cast<size_t>(n_cards), false);
  std::vector<int> card_primary_rank(static_cast<size_t>(n_cards), -1);
  for (size_t r = 0; r < topo.primary_indices.size(); ++r) {
    card_primary_rank[static_cast<size_t>(topo.primary_indices[r])] = static_cast<int>(r);
  }
  for (int ai : topo.aux_indices) {
    card_is_aux[static_cast<size_t>(ai)] = true;
  }
  const int n_primary = static_cast<int>(topo.primary_indices.size());

  res.gpus.clear();
  res.gpus.reserve(static_cast<size_t>(n_cards));
  res.vram_mandatory_ok = true;
  uint64_t worst_vram_deficit = 0ULL;
  int worst_gpu_idx = -1;

  for (int i = 0; i < n_cards; ++i) {
    const auto& card = req.cards[static_cast<size_t>(i)];
    Ds41PlanGpuResult g{};
    g.label = card.label.empty() ? ("GPU " + std::to_string(i)) : card.label;
    g.total_vram = card.vram_bytes;
    g.margin_bytes = req.margin_bytes;
    g.fixed_reserve = std::min<uint64_t>(1024ULL << 20, card.vram_bytes / 4ULL);

    if (card_is_aux[static_cast<size_t>(i)]) {
      g.is_local_aux = true;
      g.layer_begin = 0;
      g.layer_end = Config::kNumLayers;
      g.dense_bytes = 0ULL;
      g.kv_bytes = 0ULL;
      g.scratch_bytes = (384ULL << 20) + static_cast<uint64_t>(req.max_chunk) *
                                             static_cast<uint64_t>(Config::kDim) * (sizeof(uint16_t) + sizeof(float));
      g.sidecar_vram_bytes = 0ULL;
    } else if (topo.kind == Ds41TopologyKind::TpEp4 || topo.kind == Ds41TopologyKind::TpEp4LocalAux) {
      const int r = card_primary_rank[static_cast<size_t>(i)];
      g.is_local_aux = false;
      g.layer_begin = 0;
      g.layer_end = Config::kNumLayers;
      // TP4 shards dense attention/FFN across 4 ranks (with small replicated norms/router ~10%) + exact 1/4 LM head!
      g.dense_bytes = (body_dense_bytes * 11ULL) / 40ULL + (lm_head_bytes / 4ULL);
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(0, Config::kNumLayers, req.ctx, req.slots);
      g.scratch_bytes = ds41_stage_scratch_bytes(0, Config::kNumLayers, req.ctx, req.max_chunk, 4, true);
      g.sidecar_vram_bytes = (res.dspark_vram_bytes / 4ULL) + ((r == 0) ? res.vision_vram_bytes : 0ULL);
    } else if (topo.kind == Ds41TopologyKind::TpEp2) {
      const int r = card_primary_rank[static_cast<size_t>(i)];
      const bool is_term = (r == 0);  // Matches `ds41_engine.cu:5773`: rank 0 holds LM head, DSpark & Vision!
      g.is_local_aux = false;
      g.layer_begin = 0;
      g.layer_end = Config::kNumLayers;
      // TP2 shards dense attention/FFN across 2 ranks (~55% each) + full LM head on rank 0
      g.dense_bytes = (body_dense_bytes * 11ULL) / 20ULL + (is_term ? lm_head_bytes : 0ULL);
      // Both TP2 ranks hold full-layer L0..L39 KV caches
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(0, Config::kNumLayers, req.ctx, req.slots);
      g.scratch_bytes = ds41_stage_scratch_bytes(0, Config::kNumLayers, req.ctx, req.max_chunk, 2, is_term);
      g.sidecar_vram_bytes = is_term ? (res.dspark_vram_bytes + res.vision_vram_bytes) : 0ULL;
    } else {
      const int r = card_primary_rank[static_cast<size_t>(i)];
      g.is_local_aux = false;
      g.layer_begin = (r * Config::kNumLayers) / std::max(1, n_primary);
      g.layer_end = ((r + 1) * Config::kNumLayers) / std::max(1, n_primary);
      const uint64_t n_l = static_cast<uint64_t>(g.layer_end - g.layer_begin);
      const bool is_term = (r + 1 == n_primary);
      g.dense_bytes = (body_dense_bytes * n_l) / static_cast<uint64_t>(Config::kNumLayers) +
                      (is_term ? lm_head_bytes : 0ULL);
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(g.layer_begin, g.layer_end, req.ctx, req.slots);
      g.scratch_bytes = ds41_stage_scratch_bytes(g.layer_begin, g.layer_end, req.ctx, req.max_chunk, 1, is_term);
      g.sidecar_vram_bytes = (is_term ? res.dspark_vram_bytes : 0ULL) + ((r == 0) ? res.vision_vram_bytes : 0ULL);
    }

    g.mandatory_vram = g.fixed_reserve + g.dense_bytes + g.kv_bytes + g.scratch_bytes + g.sidecar_vram_bytes + g.margin_bytes;
    g.fits_mandatory = (g.mandatory_vram <= g.total_vram);
    if (g.fits_mandatory) {
      g.expert_vram_budget = g.total_vram - g.mandatory_vram;
      g.resident_experts = static_cast<int>(g.expert_vram_budget / res.avg_expert_slab_bytes);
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

  // 3. Aggregate expert VRAM residency vs host DDR4 RAM cold offload
  int64_t total_slots = 0;
  for (const auto& g : res.gpus) total_slots += g.resident_experts;
  res.resident_experts = static_cast<int>(std::min<int64_t>(kTotExperts, total_slots));
  res.ram_cold_experts = kTotExperts - res.resident_experts;
  res.vram_residency_pct = 100.0 * static_cast<double>(res.resident_experts) / static_cast<double>(kTotExperts);
  res.vram_expert_bytes = static_cast<uint64_t>(res.resident_experts) * res.avg_expert_slab_bytes;
  res.ram_cold_expert_bytes = static_cast<uint64_t>(res.ram_cold_experts) * res.avg_expert_slab_bytes;
  res.ram_staging_bytes = (res.ram_cold_experts > 0) ? (2ULL << 30) : (1ULL << 30);
  res.ram_required_bytes = res.ram_cold_expert_bytes + res.ram_staging_bytes;
  res.ram_budget_bytes = (req.ram_avail_bytes > 0 && !req.what_if_cards)
                             ? std::min(req.ram_total_bytes, req.ram_avail_bytes)
                             : req.ram_total_bytes;
  res.ram_cold_ok = (res.ram_budget_bytes == 0ULL) ? (res.ram_cold_experts == 0)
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
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "cold routed experts require %.1f GiB host RAM, exceeding %.1f GiB budget by %.1f GiB",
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
  std::printf("residency vram=%d/%d experts (%.1f%%, %.2f GiB) | ram_cold=%d experts (%.2f GiB + %.2f GiB staging = %.2f / %.2f GiB RAM)\n",
              res.resident_experts, res.total_experts, res.vram_residency_pct, gib(res.vram_expert_bytes),
              res.ram_cold_experts, gib(res.ram_cold_expert_bytes), gib(res.ram_staging_bytes),
              gib(res.ram_required_bytes), gib(res.ram_budget_bytes));
  std::printf("verdict   %s — %s\n", res.feasible ? "FEASIBLE" : "INFEASIBLE", res.verdict_reason.c_str());
}

}  // namespace vx::ds41
