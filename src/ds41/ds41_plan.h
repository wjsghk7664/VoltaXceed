#pragma once
// DeepSeek-V4.1 (`deepseek_v41`) host-side VRAM / Host-RAM residency & topology planner for `vx plan`.
// Pure C++20 (zero CUDA dependency): works identically in offline what-if mode (`--cards 2x16 --ram 64 --ctx 4096`)
// and live probed mode, honoring `--cards`, `--ram`, `--ctx`, `--slots`, `--chunk-max`, `--no-drafter`, `--vision`,
// `--mode`, and `--plan-margin-gb`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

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
  std::string topology_name;
  int total_experts = Config::kNumLayers * Config::kNumRoutedExperts;
  int resident_experts = 0;
  int ram_cold_experts = 0;
  double vram_residency_pct = 0.0;
  double avg_expert_bpw = 0.0;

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

  // 1. Inspect core shard metadata (header-only mmap) for exact dense & routed expert byte sizes.
  uint64_t measured_dense = 0ULL;
  uint64_t measured_expert_raw = 0ULL;
  uint64_t measured_expert_vram = 0ULL;
  int measured_expert_tensors = 0;
  bool opened = false;
  if (!req.paths.core_paths.empty()) {
    VxdsShard shard;
    std::string serr;
    if (shard.open_any(req.paths.core_paths.front(), &serr, req.paths.engram_meta_bin_path)) {
      opened = true;
      for (size_t i = 1; i < req.paths.core_paths.size(); ++i) {
        (void)shard.open_extra_any(req.paths.core_paths[i], &serr);
      }
      for (const auto& tv : shard.tensors()) {
        if (ds41_is_routed_expert_tensor_name(tv.name)) {
          measured_expert_raw += tv.nbytes;
          ++measured_expert_tensors;
          if (tv.dtype == DType::FP4_E2M1_X2) {
            // Raw FP4 packs 16 bytes + 1 byte UE8M0 scale -> 17 B / 32 weights
            measured_expert_vram += (tv.nbytes / 16ULL) * 17ULL;
          } else if (tv.dtype == DType::UE8M0) {
            // Already accounted for inside FP4_E2M1_X2 packing above
          } else {
            measured_expert_vram += tv.nbytes;
          }
        } else {
          // Exclude host-only Engram embeddings from GPU dense weight footprint
          if (tv.name.find("engram.embed") == std::string::npos &&
              tv.name.find("engram.meta.") == std::string::npos) {
            measured_dense += tv.nbytes;
          }
        }
      }
    }
  }

  // Canonical DeepSeek-V4.1 architectural fallback when inspecting a partial/synthetic test GGUF
  const int kTotExperts = Config::kNumLayers * Config::kNumRoutedExperts;  // 15,360
  const uint64_t kDefaultDenseBytes = 15ULL << 30;                         // ~15 GiB dense + head
  const uint64_t kDefaultExpertSlab = ds41_expert_slab_bytes_for_dtype(
      (req.paths.format == SourceFormat::RawSafetensors) ? DType::MXFP4_BLK32 : DType::VTQ_T3);
  const uint64_t kDefaultAllExperts = static_cast<uint64_t>(kTotExperts) * kDefaultExpertSlab;

  if (opened && measured_expert_tensors >= Config::kNumLayers && measured_expert_vram >= (1ULL << 30)) {
    res.total_dense_bytes = std::max<uint64_t>(measured_dense, 2ULL << 30);
    res.total_expert_bytes = measured_expert_vram;
    res.weights_estimated = false;
  } else {
    res.total_dense_bytes = kDefaultDenseBytes;
    res.total_expert_bytes = kDefaultAllExperts;
    res.weights_estimated = true;
  }
  res.total_experts = kTotExperts;
  res.avg_expert_slab_bytes = std::max<uint64_t>(1ULL, res.total_expert_bytes / static_cast<uint64_t>(kTotExperts));
  // Active bits per weight across 3 * 5120 * 2304 = 35,389,440 weights per expert
  constexpr double kWeightsPerExpert = 3.0 * static_cast<double>(Config::kDim) * static_cast<double>(Config::kMoeInterDim);
  res.avg_expert_bpw = (static_cast<double>(res.avg_expert_slab_bytes) * 8.0) / kWeightsPerExpert;

  if (req.include_dspark && !req.paths.dspark_path.empty()) {
    const uint64_t sz = ds41_safe_file_size(req.paths.dspark_path);
    res.dspark_vram_bytes = (sz >= (256ULL << 20)) ? sz : (2ULL << 30);
  }
  if (req.include_vision && !req.paths.vision_path.empty()) {
    const uint64_t sz = ds41_safe_file_size(req.paths.vision_path);
    res.vision_vram_bytes = (sz >= (128ULL << 20)) ? sz : (1200ULL << 20);
  }
  if (!req.paths.engram_path.empty()) {
    res.engram_file_bytes = ds41_safe_file_size(req.paths.engram_path);
  }

  // 2. Partition cards into DeepSeek-V4.1 topology:
  //    - >= 4 GPUs: TP+EP-4 primary (first 4 GPUs) + (N - 4) Local PCIe EP-Aux GPUs
  //    - 1..3 GPUs: PP-N primary stages splitting 40 layers evenly
  const int n_cards = static_cast<int>(req.cards.size());
  const bool use_tp4 = (n_cards >= 4);
  const int n_primary = use_tp4 ? 4 : n_cards;
  const int n_aux = use_tp4 ? (n_cards - 4) : 0;
  res.topology_name = use_tp4
                          ? (n_aux > 0 ? ("TP+EP-4 + " + std::to_string(n_aux) + " Local PCIe EP-Aux")
                                       : "TP+EP-4 (NVLink/PCIe)")
                          : ("PP-" + std::to_string(n_primary));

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

    if (use_tp4 && i >= 4) {
      g.is_local_aux = true;
      g.layer_begin = 0;
      g.layer_end = Config::kNumLayers;
      g.dense_bytes = 0ULL;
      g.kv_bytes = 0ULL;
      g.scratch_bytes = (384ULL << 20) + static_cast<uint64_t>(req.max_chunk) *
                                             static_cast<uint64_t>(Config::kDim) * (sizeof(uint16_t) + sizeof(float));
      g.sidecar_vram_bytes = 0ULL;
    } else if (use_tp4) {
      g.is_local_aux = false;
      g.layer_begin = 0;
      g.layer_end = Config::kNumLayers;
      // TP4 shards dense attention/FFN/LM-head across 4 ranks (with small replicated norms/router ~10%)
      g.dense_bytes = (res.total_dense_bytes * 11ULL) / 40ULL;
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(0, Config::kNumLayers, req.ctx, req.slots);
      g.scratch_bytes = ds41_stage_scratch_bytes(0, Config::kNumLayers, req.ctx, req.max_chunk, 4, true);
      g.sidecar_vram_bytes = (res.dspark_vram_bytes / 4ULL) + ((i == 0) ? res.vision_vram_bytes : 0ULL);
    } else {
      g.is_local_aux = false;
      g.layer_begin = (i * Config::kNumLayers) / n_primary;
      g.layer_end = ((i + 1) * Config::kNumLayers) / n_primary;
      const uint64_t n_l = static_cast<uint64_t>(g.layer_end - g.layer_begin);
      const bool is_term = (i + 1 == n_primary);
      // PP-N splits layer dense weights proportionally + terminal stage holds lm_head (~1.3 GiB)
      const uint64_t head_est = req.strict_lossless ? (1350ULL << 20) : (700ULL << 20);
      const uint64_t body_dense = (res.total_dense_bytes > head_est) ? (res.total_dense_bytes - head_est) : res.total_dense_bytes;
      g.dense_bytes = (body_dense * n_l) / static_cast<uint64_t>(Config::kNumLayers) + (is_term ? head_est : 0ULL);
      g.kv_bytes = ds41_csa2_kv_bytes_for_range(g.layer_begin, g.layer_end, req.ctx, req.slots);
      g.scratch_bytes = ds41_stage_scratch_bytes(g.layer_begin, g.layer_end, req.ctx, req.max_chunk, 1, is_term);
      g.sidecar_vram_bytes = (is_term ? res.dspark_vram_bytes : 0ULL) + ((i == 0) ? res.vision_vram_bytes : 0ULL);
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
  const char* fmt_s = VxdsShard::source_format_name(req.paths.format);
  const std::string main_s = !req.paths.core_paths.empty() ? req.paths.core_paths.front().string() : std::string("(model)");

  std::printf("model     deepseek_v41 (%s, %zu core shard(s)%s): %s\n",
              fmt_s, req.paths.core_paths.size(),
              res.weights_estimated ? ", weights estimated" : "",
              main_s.c_str());
  if (req.include_dspark && !req.paths.dspark_path.empty()) {
    std::printf("drafter   dspark-3l (%.2f GiB VRAM): %s\n", gib(res.dspark_vram_bytes), req.paths.dspark_path.string().c_str());
  }
  if (!req.paths.engram_path.empty()) {
    std::printf("engram    %.2f GiB host-sidecar (0 VRAM, mmap/NVMe): %s\n",
                gib(res.engram_file_bytes), req.paths.engram_path.string().c_str());
  }
  if (req.include_vision && !req.paths.vision_path.empty()) {
    std::printf("vision    %.2f GiB VRAM (GPU 0): %s\n", gib(res.vision_vram_bytes), req.paths.vision_path.string().c_str());
  }
  std::printf("workload  ctx=%d  slots=%d  chunk=%d  mode=%s  kv=csa2-native\n",
              req.ctx, req.slots, req.max_chunk, req.mode_name.c_str());
  if (req.slots > 1) {
    std::printf("note      DS4.1 KV cache budgeted for %d slots (current vx serve runs 1 active sequence per replica)\n", req.slots);
  }
  std::printf("hardware  %zu GPU(s), %.2f GiB VRAM total | %.1f GiB host RAM (%s)%s\n",
              res.gpus.size(), gib(res.total_vram_bytes), gib(res.ram_budget_bytes),
              req.what_if_cards ? "what-if --cards/--ram" : "probed",
              probe_tag ? probe_tag : "");
  std::printf("topology  %s | avg expert %.2f MiB (%.3f bpw)\n",
              res.topology_name.c_str(),
              static_cast<double>(res.avg_expert_slab_bytes) / static_cast<double>(1ULL << 20),
              res.avg_expert_bpw);
  std::printf("weights   dense=%.2f GiB  experts=%.2f GiB (%d experts)\n",
              gib(res.total_dense_bytes), gib(res.total_expert_bytes), res.total_experts);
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
