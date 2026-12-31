#pragma once
// VoltaXceed DeepSeek-V4.1 (`sm_70`) multi-GPU execution engine:
//   - VisionEngine: 32L ViT + 3x3 Aligner + image delimiter embeddings
//   - DsparkEngine: 3L DSpark MTP (L40..42) + 128E-K3 + Markov rank-256 + Confidence head (1-GPU or 4-GPU NVLink TP+EP-4)
//   - Ds41StagePipeline: Unified 1..6-GPU execution (6-GPU Zero-Serial `2 PIX TP+EP-2 + 4 NV2 TP+EP-4`,
//     5-GPU `1 PIX + 4 NV2 TP+EP-4`, 4-GPU `NV2 TP+EP-4`, 2-GPU `PIX TP+EP-2`, or 1..N-GPU VRAM-weighted `PP`)
//     supporting VTQ GGUF v3 (`VTQ_T2..T5` + `Q8P_BLK32`), 0-Conversion Raw HF Safetensors (`FP4_E2M1_X2` + `FP8_E4M3` + `BF16`),
//     and legacy `.vxds` shards natively on Volta `sm_70`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ds41/ds41_config.h"

namespace vx::ds41 {

namespace kern {
class GpuSamplerWorkspace;
}

// Official DeepSeek-V4.1 image_processor.py grid planner (host-only pure math, zero CUDA dependency).
struct VisionGridPlan {
  int n_llm_h = 0;           // height in 3x3 aligned LLM vision rows
  int n_llm_w = 0;           // width in 3x3 aligned LLM vision columns
  int n_vit_h = 0;           // height in 14x14 ViT patches (best_h / patch_size)
  int n_vit_w = 0;           // width in 14x14 ViT patches (best_w / patch_size)
  int best_h = 0;            // padded image height in pixels (multiple of patch_size)
  int best_w = 0;            // padded image width in pixels (multiple of patch_size)
  int num_image_tokens = 0;  // n_llm_h * (n_llm_w + 1) + 2
};

inline int num_image_tokens(int n_llm_h, int n_llm_w) {
  return n_llm_h * (n_llm_w + 1) + 2;
}

inline void solve_resize_ratio(int orig_h, int orig_w, int patch_size, int downsample_ratio,
                               int max_image_tokens, int& out_best_h, int& out_best_w) {
  const int cell = patch_size * downsample_ratio;  // 42
  const double h = static_cast<double>(std::max(1, orig_h));
  const double w = static_cast<double>(std::max(1, orig_w));
  const double r = h / w;
  const double budget = static_cast<double>(std::max(3, max_image_tokens) - 2);
  const double max_w = std::sqrt(budget / r + 0.25) - 0.5;
  const double max_h = max_w * r;
  if (max_w < 1.0) {
    // Ultratall image: collapse to 1 LLM column (n_llm_w = 1 -> n_llm_h * 2 + 2 <= max_image_tokens).
    out_best_w = patch_size;
    const int cap_h = std::max(1, (max_image_tokens - 2) / 2) * cell;
    const double beta = std::min(1.0, static_cast<double>(cap_h) / h);
    const int bh = static_cast<int>(std::floor((h * beta) / static_cast<double>(patch_size))) * patch_size;
    out_best_h = std::clamp(bh, patch_size, cap_h);
  } else if (max_h < 1.0) {
    // Ultrawide image: collapse to 1 LLM row (1 * (n_llm_w + 1) + 2 <= max_image_tokens).
    out_best_h = patch_size;
    const int cap_w = std::max(1, max_image_tokens - 3) * cell;
    const double beta = std::min(1.0, static_cast<double>(cap_w) / w);
    const int bw = static_cast<int>(std::floor((w * beta) / static_cast<double>(patch_size))) * patch_size;
    out_best_w = std::clamp(bw, patch_size, cap_w);
  } else {
    const double beta_w = (std::floor(max_w) * static_cast<double>(cell)) / w;
    const double beta_h = (std::floor(max_h) * static_cast<double>(cell)) / h;
    const double beta = std::min(beta_w, beta_h);
    out_best_h = std::max(
        patch_size, static_cast<int>(std::floor((h * beta) / static_cast<double>(patch_size))) * patch_size);
    out_best_w = std::max(
        patch_size, static_cast<int>(std::floor((w * beta) / static_cast<double>(patch_size))) * patch_size);
  }
  // Guard against floating-point boundary overshoot so num_image_tokens <= max_image_tokens strictly holds.
  for (;;) {
    const int nh = ((out_best_h / patch_size) + downsample_ratio - 1) / downsample_ratio;
    const int nw = ((out_best_w / patch_size) + downsample_ratio - 1) / downsample_ratio;
    if (num_image_tokens(nh, nw) <= max_image_tokens) break;
    if (out_best_h >= out_best_w && out_best_h > patch_size) {
      out_best_h -= patch_size;
    } else if (out_best_w > patch_size) {
      out_best_w -= patch_size;
    } else {
      break;
    }
  }
}

inline VisionGridPlan plan_image_grid(int orig_w, int orig_h,
                                      int patch_size = 14,
                                      int downsample_ratio = 3,
                                      int max_image_tokens = 1024,
                                      int min_pixels = 295936) {
  VisionGridPlan p{};
  int w = std::max(1, orig_w);
  int h = std::max(1, orig_h);
  const double cur_px = static_cast<double>(w) * static_cast<double>(h);
  if (min_pixels > 0 && cur_px < static_cast<double>(min_pixels)) {
    const double ratio = std::sqrt(static_cast<double>(min_pixels) / cur_px);
    w = std::max(1, static_cast<int>(static_cast<double>(w) * ratio));
    h = std::max(1, static_cast<int>(static_cast<double>(h) * ratio));
  }
  int best_w = ((w + patch_size - 1) / patch_size) * patch_size;
  int best_h = ((h + patch_size - 1) / patch_size) * patch_size;
  int n_vit_w = best_w / patch_size;
  int n_vit_h = best_h / patch_size;
  int n_llm_w = (n_vit_w + downsample_ratio - 1) / downsample_ratio;
  int n_llm_h = (n_vit_h + downsample_ratio - 1) / downsample_ratio;
  if (num_image_tokens(n_llm_h, n_llm_w) > max_image_tokens) {
    solve_resize_ratio(h, w, patch_size, downsample_ratio, max_image_tokens, best_h, best_w);
    n_vit_w = best_w / patch_size;
    n_vit_h = best_h / patch_size;
    n_llm_w = (n_vit_w + downsample_ratio - 1) / downsample_ratio;
    n_llm_h = (n_vit_h + downsample_ratio - 1) / downsample_ratio;
  }
  p.n_llm_h = n_llm_h;
  p.n_llm_w = n_llm_w;
  p.n_vit_h = n_vit_h;
  p.n_vit_w = n_vit_w;
  p.best_h = best_h;
  p.best_w = best_w;
  p.num_image_tokens = num_image_tokens(n_llm_h, n_llm_w);
  return p;
}

// Exact host-logits token logprob + top-K alternatives (for OpenAI/Ollama logprobs serving hooks).
struct Ds41TokenLogprob {
  int32_t token = -1;
  float logprob = -std::numeric_limits<float>::infinity();
  std::vector<std::pair<int32_t, float>> top;  // (token_id, logprob), descending by logprob
};

inline Ds41TokenLogprob compute_ds41_token_logprob_from_logits(
    const float* logits, int vocab_size, int32_t chosen_id, int top_k = 0) {
  Ds41TokenLogprob out{};
  out.token = chosen_id;
  if (!logits || vocab_size <= 0) return out;

  float mx = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < vocab_size; ++i) {
    const float z = logits[i];
    if (std::isfinite(z) && z > mx) mx = z;
  }
  if (!std::isfinite(mx)) return out;

  double sum_exp = 0.0;
  for (int i = 0; i < vocab_size; ++i) {
    const float z = logits[i];
    if (!std::isfinite(z)) continue;
    const double d = static_cast<double>(z) - static_cast<double>(mx);
    if (d > -745.0) sum_exp += std::exp(d);
  }
  const double lse = static_cast<double>(mx) + ((sum_exp > 0.0) ? std::log(sum_exp) : 0.0);
  if (chosen_id >= 0 && chosen_id < vocab_size && std::isfinite(logits[chosen_id])) {
    out.logprob = static_cast<float>(static_cast<double>(logits[chosen_id]) - lse);
  }

  const int k = std::clamp(top_k, 0, std::min(vocab_size, 64));
  if (k > 0) {
    struct Entry {
      float z;
      int32_t id;
    };
    auto better = [](const Entry& a, const Entry& b) {
      return a.z > b.z || (a.z == b.z && a.id < b.id);
    };
    std::vector<Entry> heap;
    heap.reserve(static_cast<size_t>(k));
    for (int i = 0; i < vocab_size; ++i) {
      const float z = logits[i];
      if (!std::isfinite(z)) continue;
      Entry e{z, static_cast<int32_t>(i)};
      if (static_cast<int>(heap.size()) < k) {
        heap.push_back(e);
        if (static_cast<int>(heap.size()) == k) {
          std::make_heap(heap.begin(), heap.end(), better);
        }
      } else if (better(e, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = e;
        std::push_heap(heap.begin(), heap.end(), better);
      }
    }
    std::sort(heap.begin(), heap.end(), better);
    out.top.reserve(heap.size());
    for (const auto& e : heap) {
      out.top.emplace_back(e.id, static_cast<float>(static_cast<double>(e.z) - lse));
    }
  }
  return out;
}

struct Ds41GpuKvSlab {
  int dev = -1;
  uint8_t* ptr = nullptr;
  size_t cap_bytes = 0;
  size_t used_bytes = 0;
  Ds41GpuKvSlab() = default;
  ~Ds41GpuKvSlab();
  Ds41GpuKvSlab(const Ds41GpuKvSlab&) = delete;
  Ds41GpuKvSlab& operator=(const Ds41GpuKvSlab&) = delete;
};

struct DsparkKvSnapshot {
  std::vector<uint16_t> win_kv;  // [kNumMtpLayers * kSlidingWindow * kHeadDim] FP16
  std::vector<std::shared_ptr<Ds41GpuKvSlab>> gpu_slabs;
  size_t host_bytes() const {
    size_t b = win_kv.size() * sizeof(uint16_t);
    for (const auto& sl : gpu_slabs) {
      if (sl) b += sl->used_bytes;
    }
    return b;
  }
  void clear_preserving_gpu_slabs() {
    win_kv.clear();
    for (auto& sl : gpu_slabs) {
      if (!sl) continue;
      if (sl.use_count() > 1) sl.reset();
      else sl->used_bytes = 0;
    }
  }
};

struct Ds41KvSnapshot {
  struct LayerKvSnap {
    int layer_id = 0;
    int win_kv_valid_pos = 0;
    int win_kv_end_pos = 0;
    std::vector<uint16_t> win_kv;        // [128 * 512] FP16
    std::vector<float> comp_kv_state;    // optional [2 * 512] FP32
    std::vector<float> comp_sc_state;    // optional [2 * 512] FP32
  };
  struct StageKvSnap {
    int l_begin = 0;
    int l_end = 0;
    std::vector<LayerKvSnap> layers;
    std::vector<uint16_t> compress_kv[4];
    std::vector<uint16_t> index_k[4];
    int comp_rows[4] = {0, 0, 0, 0};
    std::vector<uint16_t> main_hiddens;  // [main_hiddens_rows * 3 * kDim] FP16
    int main_hiddens_rows = 0;
    std::vector<std::shared_ptr<Ds41GpuKvSlab>> gpu_slabs;
    void clear_preserving_gpu_slabs() {
      layers.clear();
      for (int i = 0; i < 4; ++i) {
        compress_kv[i].clear();
        index_k[i].clear();
        comp_rows[i] = 0;
      }
      main_hiddens.clear();
      main_hiddens_rows = 0;
      for (auto& sl : gpu_slabs) {
        if (!sl) continue;
        if (sl.use_count() > 1) sl.reset();
        else sl->used_bytes = 0;
      }
    }
  };

  int committed_pos = 0;
  int last_kv_len[4] = {0, 0, 0, 0};
  int last_prefill_seqlen = 0;
  int last_prefill_dspark_rows = 0;
  // CED-min pruning provenance (Codex R3 P0-05):
  // If `ced_pruned` is true, decoder layers skipped/cropped tokens assuming prompt length >= `ced_target_end_pos`.
  // Intermediate snapshots with `committed_pos < ced_target_end_pos` (or any layer missing full sliding window up to
  // `committed_pos`) are valid ONLY for resuming that same in-progress slot, NEVER for external prefix caching!
  bool ced_pruned = false;
  int ced_target_end_pos = 0;
  std::vector<int32_t> engram_slot_cache;
  std::vector<StageKvSnap> stages;
  StageKvSnap pre_tpep_snap;
  bool has_pre_tpep = false;
  StageKvSnap tpep_snap;
  bool has_tpep = false;
  std::vector<StageKvSnap> post_stages;
  DsparkKvSnapshot dspark;
  bool has_dspark = false;

  bool is_complete_for_reuse() const {
    if (committed_pos < 0) return false;
    if (ced_pruned && committed_pos < ced_target_end_pos) return false;
    const int expect_valid = std::min(committed_pos, Config::kSlidingWindow);
    auto stage_complete = [&](const StageKvSnap& s) -> bool {
      for (const auto& ly : s.layers) {
        if (ly.win_kv_end_pos != committed_pos) return false;
        if (ly.win_kv_valid_pos < expect_valid) return false;
      }
      return true;
    };
    for (const auto& s : stages) {
      if (!stage_complete(s)) return false;
    }
    if (has_pre_tpep && !stage_complete(pre_tpep_snap)) return false;
    if (has_tpep && !stage_complete(tpep_snap)) return false;
    for (const auto& s : post_stages) {
      if (!stage_complete(s)) return false;
    }
    return true;
  }

  size_t host_bytes() const {
    auto stage_bytes = [](const StageKvSnap& s) -> size_t {
      size_t b = s.main_hiddens.size() * sizeof(uint16_t);
      for (int i = 0; i < 4; ++i) {
        b += s.compress_kv[i].size() * sizeof(uint16_t);
        b += s.index_k[i].size() * sizeof(uint16_t);
      }
      for (const auto& ly : s.layers) {
        b += ly.win_kv.size() * sizeof(uint16_t);
        b += (ly.comp_kv_state.size() + ly.comp_sc_state.size()) * sizeof(float);
      }
      for (const auto& sl : s.gpu_slabs) {
        if (sl) b += sl->used_bytes;
      }
      return b;
    };
    size_t tot = engram_slot_cache.size() * sizeof(int32_t);
    for (const auto& s : stages) tot += stage_bytes(s);
    if (has_pre_tpep) tot += stage_bytes(pre_tpep_snap);
    if (has_tpep) tot += stage_bytes(tpep_snap);
    for (const auto& s : post_stages) tot += stage_bytes(s);
    if (has_dspark) tot += dspark.host_bytes();
    return tot;
  }

  void clear_preserving_gpu_slabs() {
    committed_pos = -1;
    for (int i = 0; i < 4; ++i) last_kv_len[i] = 0;
    last_prefill_seqlen = 0;
    last_prefill_dspark_rows = 0;
    ced_pruned = false;
    ced_target_end_pos = 0;
    engram_slot_cache.clear();
    for (auto& s : stages) s.clear_preserving_gpu_slabs();
    pre_tpep_snap.clear_preserving_gpu_slabs();
    tpep_snap.clear_preserving_gpu_slabs();
    for (auto& s : post_stages) s.clear_preserving_gpu_slabs();
    dspark.clear_preserving_gpu_slabs();
  }
};

// Codex R13 P0-1: Merge per-worker CUDA error codes across TP ranks (preserving the first non-zero error
// and the failing rank index, matching `cudaSuccess == 0`).
inline int ds41_first_rank_cuda_error(const int* rank_err_codes, int n_ranks, int* out_fail_rank = nullptr) {
  if (out_fail_rank) *out_fail_rank = -1;
  if (!rank_err_codes || n_ranks <= 0) return 0;
  for (int r = 0; r < n_ranks; ++r) {
    if (rank_err_codes[r] != 0) {
      if (out_fail_rank) *out_fail_rank = r;
      return rank_err_codes[r];
    }
  }
  return 0;
}

// Codex R13 P1-1: Shared TP4 Pre-KV cuBLAS retry-budget state machine (3 independent cuBLAS paths:
// `dense_sm`, `dense_aux`, `f32_comp` -> 4 total attempts guarantee an all-native final pass across
// all 6 sequential failure permutations in non-strict mode, while failing immediately in strict_lossless).
static constexpr int kDs41PreKvCublasPaths = 3;
static constexpr int kDs41PreKvMaxAttempts = kDs41PreKvCublasPaths + 1;  // 4

struct Ds41PreKvCublasRetryState {
  bool allow_dense_sm = true;
  bool allow_dense_aux = true;
  bool allow_f32 = true;
  int attempt = 0;
};

enum class Ds41PreKvRetryDecision : uint8_t {
  Proceed = 0,         // All 3 paths succeeded unanimously -> advance to KV commit
  RetryAfterSync = 1,  // Non-strict: >=1 path failed & was disabled; sync streams and run next attempt
  Fail = 2,            // strict_lossless failure, non-progress, or retry budget exhausted
};

inline Ds41PreKvRetryDecision ds41_step_prekv_cublas_retry(
    Ds41PreKvCublasRetryState* st,
    const bool sm_fail[4],
    const bool aux_fail[4],
    const bool f32_fail[4],
    bool strict_lossless) {
  if (!st) return Ds41PreKvRetryDecision::Fail;
  const Ds41CublasRuntimeAction sm_act =
      ds41_resolve_tp4_cublas_runtime_failure(sm_fail, 4, strict_lossless);
  const Ds41CublasRuntimeAction aux_act =
      ds41_resolve_tp4_cublas_runtime_failure(aux_fail, 4, strict_lossless);
  const Ds41CublasRuntimeAction f32_act =
      ds41_resolve_tp4_cublas_runtime_failure(f32_fail, 4, strict_lossless);
  if (sm_act == Ds41CublasRuntimeAction::Proceed &&
      aux_act == Ds41CublasRuntimeAction::Proceed &&
      f32_act == Ds41CublasRuntimeAction::Proceed) {
    return Ds41PreKvRetryDecision::Proceed;
  }
  if (sm_act == Ds41CublasRuntimeAction::FailStrict ||
      aux_act == Ds41CublasRuntimeAction::FailStrict ||
      f32_act == Ds41CublasRuntimeAction::FailStrict ||
      st->attempt + 1 >= kDs41PreKvMaxAttempts) {
    return Ds41PreKvRetryDecision::Fail;
  }
  bool disabled_any = false;
  if (sm_act == Ds41CublasRuntimeAction::RetryAllNative && st->allow_dense_sm) {
    st->allow_dense_sm = false;
    disabled_any = true;
  }
  if (aux_act == Ds41CublasRuntimeAction::RetryAllNative && st->allow_dense_aux) {
    st->allow_dense_aux = false;
    disabled_any = true;
  }
  if (f32_act == Ds41CublasRuntimeAction::RetryAllNative && st->allow_f32) {
    st->allow_f32 = false;
    disabled_any = true;
  }
  if (!disabled_any) {
    return Ds41PreKvRetryDecision::Fail;
  }
  ++st->attempt;
  return Ds41PreKvRetryDecision::RetryAfterSync;
}

// General M<=16 Speculative Tree (linear chain is exact special case parent[u] = u - 1, is_tree = false)
struct SpecTree {
  int M = 1;
  int32_t tok[Config::kMaxSpecWindow] = {};
  int8_t parent[Config::kMaxSpecWindow] = {};
  int8_t depth[Config::kMaxSpecWindow] = {};
  uint16_t anc_mask[Config::kMaxSpecWindow] = {};
  float log_prob[Config::kMaxSpecWindow] = {};
  bool has_log_prob = false;
  bool is_tree = false;

  void init_linear(const int32_t* ids, int n) {
    M = (n > Config::kMaxSpecWindow) ? Config::kMaxSpecWindow : ((n < 1) ? 1 : n);
    is_tree = false;
    has_log_prob = false;
    for (int i = 0; i < M; ++i) {
      tok[i] = ids[i];
      parent[i] = static_cast<int8_t>(i - 1);
      depth[i] = static_cast<int8_t>(i);
      anc_mask[i] = static_cast<uint16_t>((1u << (i + 1)) - 1u);
      log_prob[i] = 0.0f;
    }
  }

  void finalize_masks() {
    is_tree = false;
    depth[0] = 0;
    parent[0] = -1;
    anc_mask[0] = 1u;
    for (int i = 1; i < M; ++i) {
      const int p = static_cast<int>(parent[i]);
      if (p < 0 || p >= i) {
        parent[i] = -1;
        depth[i] = 0;
        anc_mask[i] = static_cast<uint16_t>(1u << i);
        is_tree = true;
      } else {
        depth[i] = static_cast<int8_t>(depth[p] + 1);
        anc_mask[i] = static_cast<uint16_t>(anc_mask[p] | (1u << i));
        if (p != i - 1) is_tree = true;
      }
    }
  }

  // Wave 6A: Pad tree M -> {4, 8, 12, 16} with isolated dummy nodes (`parent=-1`, `anc_mask=1<<u`)
  // so real nodes never attend to dummies and verification / KV commit strictly ignore them.
  void pad_to_graph_bucket(float* draft_conf = nullptr) {
    const int target = ds41_graph_tree_bucket_m(M);
    if (M <= 1 || target <= M || target > Config::kMaxSpecWindow) return;
    for (int u = M; u < target; ++u) {
      tok[u] = tok[0];
      parent[u] = -1;
      depth[u] = 0;
      anc_mask[u] = static_cast<uint16_t>(1u << u);
      if (draft_conf && u > 0) draft_conf[u - 1] = -1e9f;
    }
    M = target;
    is_tree = true;
  }

  int max_depth() const {
    int md = 0;
    for (int i = 0; i < M; ++i) {
      if (depth[i] > md) md = depth[i];
    }
    return md;
  }

  uint64_t pack_depths() const {
    if (!is_tree) return 0ULL;
    uint64_t packed = 0ULL;
    for (int i = 0; i < M; ++i) {
      packed |= (static_cast<uint64_t>(depth[i] & 0xF) << (4 * i));
    }
    return packed;
  }
};

}  // namespace vx::ds41

#if !defined(VX_DS41_VISION_GRID_ONLY)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"
#include "ds41/ds41_engram.h"
#include "ds41/ds41_expert_pool.h"
#include "ds41/ds41_kernels.cuh"
#include "ds41/ds41_remote_pp.h"
#include "ds41/ds41_remote_aux.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

// ---- 32L ViT Vision Tower + 3x3 Aligner ----
class VisionEngine {
 public:
  // Peak temporary activation workspace for VisionEngine::encode_image() across all plan_image_grid()
  // aspect ratios up to kVisionMaxTokens=1024 (93x93 square = 286.08 MiB, 1x1021 ultrawide = 303.9 MiB)
  // plus alignment and cuBLAS headroom. Reserved on the Vision GPU before expert pool placement.
  static constexpr uint64_t kRuntimeWorkspaceReserveBytes = Config::kVisionRuntimeWorkspaceReserveBytes;

  VisionEngine() = default;
  ~VisionEngine();
  VisionEngine(const VisionEngine&) = delete;
  VisionEngine& operator=(const VisionEngine&) = delete;

  bool load(const std::filesystem::path& vxvis_path, int device_id, std::string* err = nullptr);
  bool load_from_shard(const VxdsShard& shard, int device_id, std::string* err = nullptr);
  void shutdown();
  bool is_loaded() const { return loaded_; }
  int device() const { return dev_; }

  // patches_f16: host [n_h * n_w, 3 * 14 * 14] FP16 (raw normalized patches from image_processor)
  // out_embeds_f16: host [ceil(n_h/3) * ceil(n_w/3), 5120] FP16
  bool encode_image(const uint16_t* patches_f16, int n_h, int n_w,
                    std::vector<uint16_t>* out_embeds_f16, std::string* err = nullptr,
                    bool* out_oom = nullptr);

  const std::vector<uint16_t>& image_start_emb() const { return img_start_h_; }
  const std::vector<uint16_t>& image_end_emb() const { return img_end_h_; }
  const std::vector<uint16_t>& image_newline_emb() const { return img_newline_h_; }

 private:
  struct VitBlockDev {
    float* norm1 = nullptr;
    __half* wqkv = nullptr;
    float* bqkv = nullptr;
    __half* wo = nullptr;
    float* bo = nullptr;
    float* norm2 = nullptr;
    __half* w1 = nullptr;
    __half* w2 = nullptr;
  };

  int dev_ = 0;
  bool loaded_ = false;
  cudaStream_t stream_ = nullptr;
  std::vector<void*> dev_allocs_;

  __half* patch_w_ = nullptr;
  float* patch_b_ = nullptr;
  VitBlockDev blocks_[Config::kVisionLayers];
  float* final_norm_ = nullptr;
  __half* align_w1_ = nullptr;
  float* align_b1_ = nullptr;
  __half* align_w2_ = nullptr;
  float* align_b2_ = nullptr;

  std::vector<uint16_t> img_start_h_, img_end_h_, img_newline_h_;
};

// ---- Shared Dense Layer Weights on GPU ----
// Note: quantized linear `(w, s)` pairs hold either `FP8_E4M3 + UE8M0 [N/32, K/32]` (`*_q8p == false`)
// or Volta planar `Q8P_BLK32` (`int8_t [N, K]` + `__half [N, K/32]`, `*_q8p == true`) unpacked from `GGUF_Q8_0`.
struct DenseLayerDev {
  int layer_id = 0;
  bool wq_a_q8p = false;
  bool wq_b_q8p = false;
  bool wkv_q8p = false;
  bool wo_a_q8p = false;
  bool wo_b_q8p = false;
  bool idx_wqb_q8p = false;
  bool eng_wkv_q8p = false;
  bool sh_q8p = false;
  bool sh_w2_q8p = false;

  float* attn_norm = nullptr;
  float* ffn_norm = nullptr;
  // mHC (hc_mult = 4)
  float* hc_attn_fn = nullptr;
  float* hc_attn_base = nullptr;
  float* hc_attn_scale = nullptr;
  float* hc_ffn_fn = nullptr;
  float* hc_ffn_base = nullptr;
  float* hc_ffn_scale = nullptr;
  // Attention
  float* attn_sink = nullptr;
  uint8_t* wq_a_w = nullptr; uint8_t* wq_a_s = nullptr;
  float* q_norm = nullptr;
  uint8_t* wq_b_w = nullptr; uint8_t* wq_b_s = nullptr;
  uint8_t* wkv_w = nullptr;  uint8_t* wkv_s = nullptr;
  float* kv_norm = nullptr;
  __half* wo_a_w = nullptr;  // dequantized FP16 [(8/tp)*1024, 4096] (used when wo_a_q8p == false)
  uint8_t* wo_a_q8p_w = nullptr; uint8_t* wo_a_q8p_s = nullptr;  // Wave 6C Lever 3: Native Q8P_BLK32 wo_a (100% lossless on GGUF Q8_0)
  uint8_t* wo_b_w = nullptr; uint8_t* wo_b_s = nullptr;
  // Optional Compressor (L2, 8, 14, 20)
  float* comp_wkv = nullptr;
  float* comp_wgate = nullptr;  // only for r=2 (L2, 8, 14)
  float* comp_norm = nullptr;
  // Optional Indexer (L2, 8, 14, 20, 24, 28, 32, 36)
  uint8_t* idx_wqb_w = nullptr; uint8_t* idx_wqb_s = nullptr;
  __half* idx_weights_proj = nullptr;
  __half* idx_wk = nullptr;      // only for kv_source (L2, 8, 14, 20)
  float* idx_k_norm = nullptr;   // only for kv_source
  // Optional Engram GPU projection (L1, L14; table lives in host DDR4 / NVMe!)
  uint8_t* eng_wkv_w = nullptr; uint8_t* eng_wkv_s = nullptr;
  float* eng_q_w = nullptr;
  float* eng_k_w = nullptr;
  // MoE router & shared expert
  float* gate_w = nullptr;
  float* gate_bias = nullptr;
  float* gate_bias_vl = nullptr;
  uint8_t* sh_w1_w = nullptr; uint8_t* sh_w1_s = nullptr;
  uint8_t* sh_w2_w = nullptr; uint8_t* sh_w2_s = nullptr;
  uint8_t* sh_w3_w = nullptr; uint8_t* sh_w3_s = nullptr;
  // Per-layer sliding window KV cache + optional compressor carryover state + speculative rollback snapshots
  __half* win_kv_cache = nullptr;  // [resident_kv_slots, 128, 512]
  __half* win_backup_kv = nullptr; // [16, 512] shared backup of overwritten slots during R<=16 speculative verify
  int win_kv_valid_pos[Config::kMaxSpecWindow] = {};  // contiguous valid entries per resident slot (for CED-min)
  int win_kv_end_pos[Config::kMaxSpecWindow] = {};    // exclusive end position of valid window per resident slot
  float* comp_kv_state = nullptr;  // [resident_kv_slots, 2, 512]
  float* comp_sc_state = nullptr;  // [resident_kv_slots, 2, 512]
  float* comp_kv_hist = nullptr;   // [17, 2, 512] exact per-step snapshots during R<=16 speculative verify
  float* comp_sc_hist = nullptr;   // [17, 2, 512]
};

struct SamplingParams {
  float temperature = 0.0f;  // <= 0.0f means exact greedy argmax
  float top_p = 0.95f;
  uint64_t seed = 42;
  float relax_r = 0.0f;      // > 0.0f enables VoltaXceed quality-gated relaxed greedy verify
  int dspark_block = 0;      // 0 = worker env / default 5; 1..10 = override DSpark draft block length
};

struct TpepLaunchPool;

enum class DsparkLoadError : uint8_t {
  None = 0,
  VramInsufficient,
  Other,
};

// ---- DSpark 3L Speculative Drafter (100% resident on 1 GPU or 4-GPU NVLink TP+EP-4!) ----
class DsparkEngine {
 public:
  DsparkEngine() = default;
  ~DsparkEngine();
  DsparkEngine(const DsparkEngine&) = delete;
  DsparkEngine& operator=(const DsparkEngine&) = delete;

  bool load(const std::filesystem::path& dspark_vxds, int device_id,
            const __half* lm_head_dev, const uint8_t* lm_head_fp8_w, const uint8_t* lm_head_fp8_s,
            const uint16_t* embed_host_f16, std::string* err = nullptr,
            const VxdsShard* shared_shard_opt = nullptr,
            bool exact_head = false,
            int max_ctx = Config::kMaxPosEmbed,
            uint64_t max_vram_budget_opt = 0,
            uint64_t min_free_reserve_opt = 0,
            DsparkLoadError* out_err_kind = nullptr,
            bool strict_lossless = false,
            uint64_t main_stage_full_need_bytes = 0ULL,
            bool sharded_pp_head_active = false,
            const VxdsShard* head_shard_opt = nullptr);
  bool load_tpep4(const std::filesystem::path& dspark_vxds, const int devs[4],
                  const cudaStream_t streams[4],
                  const uint8_t* const lm_head_fp8_w[4], const uint8_t* const lm_head_fp8_s[4],
                  const __half* const lm_head_f16[4],
                  const uint16_t* embed_host_f16, TpepLaunchPool* pool,
                  std::string* err = nullptr,
                  const VxdsShard* shared_shard_opt = nullptr,
                  bool exact_head = false,
                  int max_ctx = Config::kMaxPosEmbed,
                  const uint64_t min_free_reserve_per_rank_opt[4] = nullptr,
                  DsparkLoadError* out_err_kind = nullptr,
                  bool strict_lossless = false);
  void shutdown();
  bool is_loaded() const { return loaded_; }
  bool is_tpep4() const { return loaded_ && tp_size_ == 4; }
  bool reset_kv(cudaStream_t single_stream_opt = nullptr);
  bool snapshot_kv(DsparkKvSnapshot* out, std::string* err = nullptr,
                   bool prefer_gpu = false, cudaStream_t single_stream_opt = nullptr) const;
  bool restore_kv(const DsparkKvSnapshot& snap, std::string* err = nullptr,
                  cudaStream_t single_stream_opt = nullptr);
  void evict_expert_mmap_pages() const { shard_.evict_expert_mmap_pages(); }
  void set_embed_host_f16(const uint16_t* p) { embed_host_f16_ = p; }
  bool has_raw_mmap_cold_refs() const;
  void collect_raw_cold_ptrs(std::unordered_set<const uint8_t*>* out) const;
  void set_default_tree_max_m(int m) { default_tree_max_m_ = std::clamp(m, 4, Config::kMaxSpecWindow); }
  void set_default_tree_min_m(int m) { default_tree_min_m_ = std::clamp(m, 1, Config::kMaxSpecWindow); }
  void set_use_ll128(bool en) {
    use_ll128_ = en;
    if (en) collective_mode_ = Ds41CollectiveMode::Ll128Bf16;
    else if (collective_mode_ == Ds41CollectiveMode::Ll128Bf16) collective_mode_ = Ds41CollectiveMode::Ll8;
  }
  void set_collective_mode(Ds41CollectiveMode mode) {
    collective_mode_ = mode;
    use_ll128_ = (mode == Ds41CollectiveMode::Ll128Bf16);
  }
  void invalidate_graphs();
  bool coll_launch_aborted() const { return coll_launch_aborted_; }
  DsparkFailKind last_fail_kind() const { return last_fail_state_.kind; }
  bool kv_possibly_mutated() const { return last_fail_state_.kv_possibly_mutated || coll_launch_aborted_ || unrecoverable_error_; }
  bool unrecoverable_error() const { return unrecoverable_error_; }
  bool needs_recovery() const {
    return coll_launch_aborted_ || unrecoverable_error_ ||
           last_fail_state_.kind == DsparkFailKind::PartialLaunch ||
           last_fail_state_.kind == DsparkFailKind::AsyncExec;
  }
  void recover_after_partial_launch_failure(cudaStream_t single_stream_opt = nullptr);

  bool prefill_seed(const __half* main_hidden_dev, int seqlen, int start_pos, cudaStream_t stream,
                    bool sync_stream = false, std::string* err = nullptr);
  bool prefill_seed_tpep4(const __half* const main_hidden_devs[4], int seqlen, int start_pos,
                          bool sync_streams = false, std::string* err = nullptr);

  int draft_block(int32_t last_token_id, const __half* main_hidden_dev, int n_seed, int seed_start_pos,
                  const SamplingParams& samp, int block_size,
                  int32_t* out_draft_ids, float* out_conf,
                  cudaStream_t stream, std::string* err = nullptr);

  int draft_tree(int32_t last_token_id, const __half* main_hidden_dev, int n_seed, int seed_start_pos,
                 const SamplingParams& samp, int block_size,
                 SpecTree* out_tree, float* out_conf,
                 cudaStream_t stream, std::string* err = nullptr);
  int draft_tree_tpep4(int32_t last_token_id, const __half* const main_hidden_devs[4],
                       int n_seed, int seed_start_pos, const SamplingParams& samp, int block_size,
                       SpecTree* out_tree, float* out_conf,
                       uint2* const peer_ll8[4] = nullptr, uint32_t* ll8_flag_ptr = nullptr,
                       int ll8_num_slots = 0, std::string* err = nullptr);

 private:
  int dev_ = 0;
  int tp_size_ = 1;
  int max_ctx_ = Config::kMaxPosEmbed;
  int rope_max_pos_ = Config::kMaxPosEmbed;
  TpepLaunchPool* tp_pool_ = nullptr;
  bool loaded_ = false;

  struct TpRankState {
    int dev = 0;
    bool main_proj_q8p = false;
    bool all_vram_gpu_moe = false;
    DType uniform_vram_dtype = DType::MXFP4_BLK32;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    std::vector<void*> allocs;
    GpuExpertPool expert_pool;
    DenseLayerDev mtp_layers[Config::kNumMtpLayers];
    uint8_t* main_proj_w = nullptr;
    uint8_t* main_proj_s = nullptr;
    float* main_norm_w = nullptr;
    float* out_norm_w = nullptr;
    __half* markov_embed_dev = nullptr;
    __half* markov_head_f16 = nullptr;      // [32320, 256] fallback
    uint8_t* markov_head_fp8_w = nullptr;   // [32320, 256] row-sliced FP8
    uint8_t* markov_head_fp8_s = nullptr;   // [1010, 8] UE8M0
    int8_t* markov_head_q8p_w = nullptr;    // [32320, 256] row-sliced lossless Q8P_BLK32
    __half* markov_head_q8p_s = nullptr;    // [32320, 8] Q8P block scales
    float* conf_proj_w = nullptr;
    const __half* lm_head_f16 = nullptr;    // borrowed [32320, 5120]
    const uint8_t* lm_head_fp8_w = nullptr; // borrowed [32320, 5120]
    const uint8_t* lm_head_fp8_s = nullptr; // borrowed [1010, 160]
    const uint8_t** d_expert_ptrs[Config::kNumMtpLayers] = {nullptr, nullptr, nullptr};
    void* d_gpu_tasks = nullptr;
    int32_t* d_gpu_tok_ids = nullptr;
    float* d_gpu_tok_wts = nullptr;
    float* d_gpu_scratch_inter = nullptr;
    float* d_det_y_slots_dec = nullptr;
    int32_t* d_gpu_tok_slots = nullptr;
    uint8_t* d_gpu_slot_mask = nullptr;
    uint8_t* d_gpu_task_tiers = nullptr;
    int32_t* d_gpu_moe_counts = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    __half* d_main_x = nullptr;
    __half* d_h4 = nullptr;
    __half* d_h4_alt = nullptr;
    __half* d_x_norm = nullptr;
    __half* d_sub = nullptr;
    __half* d_tmp = nullptr;
    __half* d_ao = nullptr;
    __half* d_sg = nullptr;
    __half* d_su = nullptr;
    __half* d_sm = nullptr;
    __half* d_sub_local[2] = {nullptr, nullptr};
    float* d_y_accum_buf[2] = {nullptr, nullptr};
    float* d_mhc_scratch = nullptr;
    float* d_pre_mix = nullptr;
    float* d_next_pre = nullptr;
    float* d_post = nullptr;
    float* d_comb = nullptr;
    float* d_logits = nullptr;              // [B, 32320]
    float* d_conf_out = nullptr;            // [B]
    int32_t* d_idxs = nullptr;
    int32_t* d_router_idx = nullptr;
    float* d_router_w = nullptr;
    int32_t* d_draft_ids = nullptr;         // [B+4]
    kern::Top2Out* d_top2_local = nullptr;  // [B+4]
    kern::Top2Out* d_top2_global = nullptr; // [B+4]
    uint2* d_top2_ll8_buf = nullptr;        // Wave 5B LL8 Top-2 ring [kTop2Ll8Slots * 4 * 4] (4 KB/GPU)
    kern::GpuTreeSparkState* d_ts_state = nullptr;   // Wave A.2 GPU Best-First TreeSpark state
    kern::Top4ZOut* d_top4z_local = nullptr;         // [1] per-rank Top-4 + LSE
    kern::Top4ZOut* d_top4z_global = nullptr;        // [1] merged global Top-4 + LSE
    kern::GpuTreeSparkResult* d_ts_res = nullptr;    // [1] finalized tree (148 B)
    uint2* d_top4z_ll8_buf = nullptr;                // LL8 Top-4+Z ring [kTop4ZLl8Slots * 4 * kTop4ZWords] (10 KB/GPU)
    kern::Top32SampleOut* d_top32_local = nullptr;   // [B] Zero-Sync GPU T>0 Top-32 candidates
    static constexpr int kGraphArgsRing = 8;
    kern::DsparkGraphArgs* d_graph_args = nullptr;   // Device-side graph replay parameters
    kern::DsparkGraphArgs* h_graph_args_ring = nullptr;  // Pinned ring [kGraphArgsRing]
    cudaEvent_t graph_args_ev[kGraphArgsRing] = {};
    bool graph_args_in_use[kGraphArgsRing] = {};
    int graph_args_cursor = 0;
    cudaEvent_t attn_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t attn_ar_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t ffn_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t ffn_ar_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t h4_ready_ev = nullptr;
    cudaEvent_t mhc_ready_ev = nullptr;
    cudaEvent_t x_ready_ev = nullptr;
    cudaEvent_t kv_ready_ev = nullptr;
    cudaEvent_t router_ready_ev = nullptr;
    cudaEvent_t markov_ready_ev[Config::kMaxDsparkBlock + 4] = {};
    cudaEvent_t top4z_ready_ev[Config::kMaxSpecWindow] = {};
  };
  TpRankState tp_ranks_[4];
  Ds41CollLaunchGate* h_coll_gate_ = nullptr;
  uint64_t* d_coll_gate_[4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t coll_gate_gen_ = 0u;
  bool coll_launch_aborted_ = false;
  DsparkFailureState last_fail_state_{};
  bool unrecoverable_error_ = false;
  cudaStream_t last_single_stream_ = nullptr;
  uint32_t top2_ll8_flag_ = 0;
  uint32_t top4z_ll8_flag_ = 0;
  int default_tree_max_m_ = 12;
  int default_tree_min_m_ = 3;
  bool use_ll128_ = false;
  bool strict_lossless_ = false;
  Ds41CollectiveMode collective_mode_ = Ds41CollectiveMode::Ll16;
  struct DsparkGraphKey {
    int seed_take = 0;
    int B = 0;
    int M_budget = 0;
    int mode = 0;  // 1 = top4z_ll8, 2 = top2_ll8
    uint32_t inv_temp_bits = 0;
    uint32_t min_lp_bits = 0;
    uintptr_t mh0_ptr = 0;
    uintptr_t ll8_ptr = 0;
    uint8_t coll_mode = 0;
    uint8_t allow_cublas_router = 0;
    bool operator==(const DsparkGraphKey& o) const {
      return seed_take == o.seed_take && B == o.B && M_budget == o.M_budget && mode == o.mode &&
             inv_temp_bits == o.inv_temp_bits && min_lp_bits == o.min_lp_bits &&
             mh0_ptr == o.mh0_ptr && ll8_ptr == o.ll8_ptr && coll_mode == o.coll_mode &&
             allow_cublas_router == o.allow_cublas_router;
    }
  };
  struct DsparkGraphEntry {
    DsparkGraphKey key;
    bool warmed = false;
    bool failed = false;
    uint64_t scratch_gen = 0;
    cudaGraphExec_t exec[4] = {nullptr, nullptr, nullptr, nullptr};
  };
  std::vector<DsparkGraphEntry> dspark_graphs_;
  // Phase 3: Single-GPU DSpark CUDA Graph (draft_tree + greedy draft_block, zero live events captured).
  static constexpr int kSingleGraphArgsRing = 8;
  kern::DsparkGraphArgs* d_graph_args_single_ = nullptr;
  kern::DsparkGraphArgs* h_graph_args_single_ring_ = nullptr;
  cudaEvent_t graph_args_single_ev_[kSingleGraphArgsRing] = {};
  bool graph_args_single_in_use_[kSingleGraphArgsRing] = {};
  int graph_args_single_cursor_ = 0;
  struct SingleDsparkGraphKey {
    int seed_take = 0;
    int B = 0;
    int M_budget = 0;
    int mode = 0;  // 1 = single_treespark, 2 = single_greedy_block
    uint32_t inv_temp_bits = 0;
    uint32_t min_lp_bits = 0;
    uintptr_t mh_ptr = 0;
    uintptr_t stream_ptr = 0;
    uint8_t allow_cublas_router = 0;
    bool operator==(const SingleDsparkGraphKey& o) const {
      return seed_take == o.seed_take && B == o.B && M_budget == o.M_budget && mode == o.mode &&
             inv_temp_bits == o.inv_temp_bits && min_lp_bits == o.min_lp_bits &&
             mh_ptr == o.mh_ptr && stream_ptr == o.stream_ptr &&
             allow_cublas_router == o.allow_cublas_router;
    }
  };
  struct SingleDsparkGraphEntry {
    SingleDsparkGraphKey key;
    bool warmed = false;
    bool failed = false;
    uint64_t scratch_gen = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<SingleDsparkGraphEntry> single_dspark_graphs_;
  DType expert_dtype_ = DType::MXFP4_BLK32;
  VxdsShard shard_;
  std::vector<uint16_t> embed_host_owned_;
  std::vector<void*> dev_allocs_;
  GpuExpertPool expert_pool_;

  DenseLayerDev mtp_layers_[Config::kNumMtpLayers];
  bool main_proj_q8p_ = false;
  uint8_t* main_proj_w_ = nullptr;
  uint8_t* main_proj_s_ = nullptr;
  float* main_norm_w_ = nullptr;
  float* out_norm_w_ = nullptr;
  __half* markov_embed_dev_ = nullptr;   // [129280, 256] FP16
  __half* markov_head_dev_ = nullptr;    // [129280, 256] FP16 (when VXDS_FP8_MARKOV_HEAD=0)
  uint8_t* markov_head_fp8_w_ = nullptr; // [129280, 256] FP8 E4M3 (when VXDS_FP8_MARKOV_HEAD=1, default!)
  uint8_t* markov_head_fp8_s_ = nullptr; // [4040, 8] UE8M0 scales
  int8_t* markov_head_q8p_w_ = nullptr;  // [129280, 256] lossless Q8P_BLK32
  __half* markov_head_q8p_s_ = nullptr;  // [129280, 8] Q8P block scales
  float* conf_proj_w_ = nullptr;         // [5120 + 256] F32
  const __half* lm_head_dev_ = nullptr;
  const uint8_t* lm_head_fp8_w_ = nullptr;
  const uint8_t* lm_head_fp8_s_ = nullptr;
  uint8_t* own_lm_head_fp8_w_ = nullptr; // Wave 6B P1-1: Drafter-only private FP8 lm_head (target stays FP16!)
  uint8_t* own_lm_head_fp8_s_ = nullptr;
  const uint16_t* embed_host_f16_ = nullptr;

  bool all_vram_gpu_moe_ = false;
  DType uniform_vram_dtype_ = DType::MXFP4_BLK32;
  const uint8_t** d_expert_ptrs_[Config::kNumMtpLayers] = {nullptr, nullptr, nullptr};
  void* d_gpu_tasks_ = nullptr;
  int32_t* d_gpu_tok_ids_ = nullptr;
  float* d_gpu_tok_wts_ = nullptr;
  float* d_gpu_scratch_inter_ = nullptr;
  float* d_det_y_slots_dec_ = nullptr;
  int32_t* d_gpu_tok_slots_ = nullptr;
  uint8_t* d_gpu_slot_mask_ = nullptr;
  uint8_t* d_gpu_task_tiers_ = nullptr;
  int32_t* d_gpu_moe_counts_ = nullptr;
  uint16_t* h_emb_pin_ = nullptr;
  int32_t* h_draft_pin_ = nullptr;
  float* h_conf_pin_ = nullptr;
  int32_t* d_draft_ids_ = nullptr;
  kern::Top2Out* d_top2_ = nullptr;
  kern::Top2Out* h_top2_pin_ = nullptr;
  kern::GpuTreeSparkState* d_ts_state_ = nullptr;
  kern::Top4ZOut* d_top4z_ = nullptr;
  kern::GpuTreeSparkResult* d_ts_res_ = nullptr;
  kern::GpuTreeSparkResult* h_ts_res_pin_ = nullptr;
  kern::Top32SampleOut* d_top32_ = nullptr;

  float* rope_cos_ = nullptr;
  float* rope_sin_ = nullptr;

  __half* d_main_x_ = nullptr;
  __half* d_h4_ = nullptr;
  __half* d_h4_alt_ = nullptr;
  __half* d_x_norm_ = nullptr;
  __half* d_sub_ = nullptr;
  __half* d_tmp_ = nullptr;
  __half* d_ao_ = nullptr;
  __half* d_sg_ = nullptr;
  __half* d_su_ = nullptr;
  __half* d_sm_ = nullptr;
  float* d_pre_mix_ = nullptr;
  float* d_next_pre_ = nullptr;
  float* d_post_ = nullptr;
  float* d_comb_ = nullptr;
  float* d_y_accum_ = nullptr;
  float* d_logits_ = nullptr;
  float* d_markov_bias_ = nullptr;
  float* d_conf_out_ = nullptr;
  int32_t* d_idxs_ = nullptr;
  int32_t* d_router_idx_ = nullptr;
  float* d_router_w_ = nullptr;
  int32_t* d_argmax_ = nullptr;
  std::vector<float> h_logits_tmp_;
};

// Optional incremental CSA2 state handoff across Node 0 -> Node 1 when split_layer > 20
struct Csa2Handoff {
  int comp_len = 0;
  int topk_k = 0;
  int cand_rows = 0;
  int out_start_pos = 0;
  int out_seqlen = 0;
  bool cand_mask_bitpacked = false;
  bool ced_skipped_tail = false;
  std::vector<uint16_t> comp_kv;
  std::vector<uint16_t> idx_k;
  std::vector<uint8_t> cand_mask;
  std::vector<int32_t> topk_idxs;
};

struct DecoderStepProfile {
  float layers_ms = 0.0f;
  float head_ms = 0.0f;
  float dspark_ms = 0.0f;
  uint32_t worker_graph_hits = 0u;
  uint32_t worker_graph_misses = 0u;
};

struct BatchedDecodeDev {
  int32_t slot_ids[Config::kMaxSpecWindow];
  int32_t positions[Config::kMaxSpecWindow];
  int32_t comp_lens_r2[Config::kMaxSpecWindow];
  int32_t comp_lens_r1[Config::kMaxSpecWindow];
  int32_t emit_r2[Config::kMaxSpecWindow];
  int32_t emit_r1[Config::kMaxSpecWindow];
};

struct BatchedDecodeCtx {
  int batch_size = 0;
  int32_t slot_ids[Config::kMaxSpecWindow] = {};
  int32_t positions[Config::kMaxSpecWindow] = {};
  int32_t comp_lens_r2[Config::kMaxSpecWindow] = {};
  int32_t comp_lens_r1[Config::kMaxSpecWindow] = {};
  int32_t emit_r2[Config::kMaxSpecWindow] = {};
  int32_t emit_r1[Config::kMaxSpecWindow] = {};
  int max_comp_len_r2 = 0;
  int max_comp_len_r1 = 0;
};

struct PipelineConfig {
  int l_begin = 0;
  int l_end = 40;
  int max_ctx = 32768;
  int max_chunk = 512;
  int max_slots = 1;
  std::vector<int> gpu_ids;
  std::filesystem::path vxds_path;
  std::filesystem::path extra_vxds_path;
  std::vector<std::filesystem::path> extra_vxds_paths;
  std::filesystem::path engram_meta_bin_path;
  std::filesystem::path engram_path;
  std::filesystem::path vision_path;
  std::filesystem::path dspark_path;
  std::filesystem::path embed_for_dspark_path;
  std::filesystem::path popularity_path;
  std::string aux_peer;          // Optional remote 40GbE QSFP aux worker ("HOST:PORT", or VXDS_AUX_PEER env)
  std::string pp_peer;           // Optional remote 40GbE QSFP PP worker ("HOST:PORT", or VXDS_PP_PEER env)
  bool collect_imatrix = false;
  bool pin_host_ram = true;
  bool exact_head = false;       // Keep full FP16 lm_head & markov_head without runtime FP8 requantization (--mode exact/lossless)
  bool strict_lossless = false;  // Enforce strict lossless execution and reject lossy env overrides (--mode exact/lossless)
  // Lossless & accelerated DeepSeek-V4.1 policies (each individually overridable via CLI or env):
  bool ced_min = true;           // 100% lossless Causal Encoder-Decoder prefill (L20..39 last 128*(20-k) rows)
  int pf_far_topk = 0;           // B-9 far-context prefill top-k (0 = off / full top-6, 1..5 = keep top-k for pos < end - far_near)
  int pf_far_near = 4096;        // B-9 protected near-tail token count at the end of prompt
  float route_tau = 0.0f;        // Dynamic routing gate threshold w_k < tau * sum(w) (top-1 preserved, no renorm; 0 = off)
  int tail_skip = 0;             // Wave-8F cold-only decode tail-skip rank (0 = off, 1..5 = skip cold rank >= tail_skip)
  bool tail_skip_renorm = true;  // Renormalize remaining expert weights when tail_skip drops cold slots
  bool w2_q8 = false;            // Fast INT8 activation quantization for W2 down projection during decode
};

struct SingleNodeStepProfile {
  float pre_ms = 0.0f;
  float tpep_ms = 0.0f;
  float post_ms = 0.0f;
  float head_ms = 0.0f;
  float dspark_ms = 0.0f;
};

class Ds41StagePipeline {
 public:
  Ds41StagePipeline();
  ~Ds41StagePipeline();
  Ds41StagePipeline(const Ds41StagePipeline&) = delete;
  Ds41StagePipeline& operator=(const Ds41StagePipeline&) = delete;

  bool init(const PipelineConfig& cfg, std::string* err = nullptr);
  bool init_with_shards(const PipelineConfig& cfg,
                        VxdsShard&& preloaded_core,
                        VxdsShard&& preloaded_overlay,
                        std::vector<uint32_t>&& preloaded_pop,
                        bool has_in_memory_dspark,
                        bool overlay_fit_vram,
                        std::string* err = nullptr);
  void shutdown();
  void reset_kv();
  bool reset_kv_slot(int hw_slot);
  Ds41SnapshotKvStatus snapshot_kv(Ds41KvSnapshot* out, int committed_pos,
                                   std::string* err = nullptr, bool prefer_gpu = false);
  Ds41SnapshotKvStatus snapshot_kv_slot(int hw_slot, Ds41KvSnapshot* out, int committed_pos,
                                        std::string* err = nullptr, bool prefer_gpu = false);
  bool restore_kv(const Ds41KvSnapshot& snap, std::string* err = nullptr);
  bool restore_kv_slot(int hw_slot, const Ds41KvSnapshot& snap, std::string* err = nullptr);
  bool compute_embedding(const int32_t* token_ids, int seqlen, std::vector<float>* out_vec,
                         std::string* err = nullptr);

  void commit_spec_window(int start_pos, int seqlen, int n_accepted, int hw_slot = 0);
  void commit_spec_tree(int start_pos, const SpecTree& tree,
                        const int8_t* accepted_nodes, const int32_t* accepted_ids, int n_accepted,
                        int hw_slot = 0);

  using HostVerifyCallback = std::function<int(
      const float* eval_logits, int n_eval, const SpecTree* in_tree, const int32_t* linear_ids,
      int32_t out_accepted[Config::kMaxSpecWindow], int8_t out_accepted_nodes[Config::kMaxSpecWindow])>;

  using GpuVerifyCallback = std::function<int(
      bool is_tp4, const int devs[4], const cudaStream_t streams[4],
      const float* const d_logits[4], int v_loc, int n_eval,
      const SpecTree* in_tree, const int32_t* linear_ids,
      int32_t out_accepted[Config::kMaxSpecWindow],
      int8_t out_accepted_nodes[Config::kMaxSpecWindow],
      bool* out_need_host_fallback)>;

  bool forward_single_node(const int32_t* token_ids, int seqlen, int start_pos,
                           const uint8_t* image_mask, const uint16_t* vision_override_f16,
                           bool is_prefill, bool run_dspark, const SamplingParams& samp,
                           const SpecTree* in_tree,
                           int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                           SpecTree* out_next_tree, float out_draft_conf[Config::kMaxSpecWindow],
                           std::string* err = nullptr, SingleNodeStepProfile* out_prof = nullptr,
                           std::vector<float>* out_last_logits = nullptr,
                           const HostVerifyCallback* host_verify_cb = nullptr,
                           int prompt_total_end_pos = -1,
                           const GpuVerifyCallback* gpu_verify_cb = nullptr,
                           int hw_slot = 0);

  bool forward_decode_batch(const int32_t* hw_slots, const int32_t* token_ids,
                            const int32_t* positions, int batch_size,
                            bool want_logits,
                            int32_t* out_argmax,
                            std::vector<std::vector<float>>* out_logits,
                            std::string* err = nullptr);

  bool draft_initial_tree(int32_t first_token_id, int last_prompt_pos,
                          const SamplingParams& samp,
                          SpecTree* out_tree, float out_draft_conf[Config::kMaxSpecWindow],
                          bool* out_kv_mutated = nullptr, std::string* err = nullptr);

  bool forward_encoder(const int32_t* token_ids, int seqlen, int start_pos,
                       const uint8_t* image_mask, const uint16_t* vision_override_f16,
                       std::vector<uint16_t>* out_x_fp16, std::vector<float>* out_pre_mix,
                       std::string* err = nullptr, Csa2Handoff* out_csa2 = nullptr,
                       std::optional<bool> is_prefill = std::nullopt,
                       const SpecTree* in_tree = nullptr,
                       int prompt_total_end_pos = -1);

  bool forward_decoder(const uint16_t* in_x_fp16, const float* in_pre_mix,
                       const int32_t* input_ids, int seqlen, int start_pos,
                       const uint8_t* image_mask, bool is_prefill, bool run_dspark,
                       bool return_last_logits, const SamplingParams& samp,
                       int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                       int32_t* out_n_draft, int32_t out_draft[Config::kMaxSpecWindow], float out_draft_conf[Config::kMaxSpecWindow],
                       std::vector<float>* out_last_logits,
                       std::string* err = nullptr,
                       const Csa2Handoff* in_csa2 = nullptr,
                       DecoderStepProfile* out_prof = nullptr,
                       const SpecTree* in_tree = nullptr,
                       SpecTree* out_next_tree = nullptr,
                       int prompt_total_end_pos = -1,
                       const HostVerifyCallback* host_verify_cb = nullptr,
                       const GpuVerifyCallback* gpu_verify_cb = nullptr,
                       int8_t out_accepted_nodes[Config::kMaxSpecWindow] = nullptr,
                       bool defer_commit_and_return_eval_logits = false,
                       std::vector<float>* out_eval_logits = nullptr);

  bool commit_and_draft_after_eval(int start_pos, int seqlen, bool is_prefill, bool run_dspark,
                                   const SpecTree* in_tree,
                                   int n_accepted,
                                   const int32_t accepted_ids[Config::kMaxSpecWindow],
                                   const int8_t accepted_nodes[Config::kMaxSpecWindow],
                                   const SamplingParams& samp,
                                   SpecTree* out_next_tree,
                                   float out_draft_conf[Config::kMaxSpecWindow],
                                   float* out_dspark_ms = nullptr,
                                   std::string* err = nullptr);

  // Phase 3: Worker-side thread-per-stage pipelined prefill wave (epyc2 PP-3: GPU 0 -> GPU 1 -> GPU 2).
  struct PpWorkerMbInput {
    std::vector<uint16_t> x_fp16;
    std::vector<float> pre_mix;
    Csa2Handoff csa2;
    int start_pos = 0;
    int seqlen = 0;
    int prompt_total_end_pos = -1;
    bool is_final = false;
    bool run_dspark = false;
    bool return_last_logits = false;
    SamplingParams samp{};
  };
  struct PpWorkerMbOutput {
    int32_t n_accepted = 0;
    int32_t accepted_ids[Config::kMaxSpecWindow] = {};
    int8_t accepted_nodes[Config::kMaxSpecWindow] = {};
    SpecTree next_tree{};
    float draft_conf[Config::kMaxSpecWindow] = {};
    std::vector<float> last_logits;
    DecoderStepProfile prof{};
  };
  bool begin_decoder_pp_wave(std::string* err = nullptr);
  bool submit_decoder_pp_mb(PpWorkerMbInput&& mb, std::string* err = nullptr);
  bool finish_decoder_pp_wave(PpWorkerMbOutput* out, std::string* err = nullptr);
  void abort_decoder_pp_wave();
  bool decoder_pp_wave_active() const;

  bool dump_popularity(const std::filesystem::path& path, std::string* err = nullptr) const;
  bool dump_imatrix(const std::filesystem::path& path, std::string* err = nullptr) const;

  int l_begin() const { return cfg_.l_begin; }
  int l_end() const { return pp_peer_active_ ? Config::kNumLayers : cfg_.l_end; }
  int max_ctx() const { return cfg_.max_ctx; }
  int max_chunk() const { return cfg_.max_chunk; }
  int resident_kv_slots() const { return resident_kv_slots_; }
  uint64_t kv_global_reset_epoch() const { return kv_global_reset_epoch_; }
  bool has_dspark() const { return (dspark_ && dspark_->is_loaded()) || (pp_peer_active_ && pp_remote_has_dspark_); }
  bool has_engram() const { return has_engram_; }
  bool actual_exact_head() const { return pp_peer_active_ ? pp_remote_exact_head_ : actual_exact_head_; }
  bool is_remote_pp() const { return pp_peer_active_; }
  int pp_split_layer() const { return pp_split_layer_; }
  bool would_be_ced_incomplete(int committed_pos, int hw_slot = 0) const {
    const int s = (hw_slot >= 0 && hw_slot < Config::kMaxSpecWindow) ? hw_slot : 0;
    if (kv_ced_pruned_[s] && committed_pos < kv_ced_target_end_pos_[s]) return true;
    if (s == 0 && cfg_.ced_min && !pf_pending_toks_.empty() &&
        pf_pending_end_pos_ > committed_pos && pf_pending_end_pos_ > Config::kSlidingWindow) {
      return true;
    }
    return false;
  }
  DType expert_dtype() const { return expert_dtype_; }
  SourceFormat source_format() const { return shard_.source_format(); }
  VisionEngine* vision() const { return vision_.get(); }
  void set_micro_prof_enabled(bool en) {
    micro_prof_enabled_ = en;
    micro_prof_.reset(en);
  }
  const Ds41MicroProfiler& micro_prof() const { return micro_prof_; }
  uint64_t total_graph_hits() const { return total_graph_hits_; }
  uint64_t total_graph_misses() const { return total_graph_misses_; }
  ExpertCacheStats aggregate_cache_stats() const;
  double vram_residency_ratio() const;
  std::string topology_summary() const;

 private:
  struct StageGpu {
    int dev = 0;
    int l_begin = 0;
    int l_end = 0;
    int tp_rank = 0;
    int tp_size = 1;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t h4_ready_ev = nullptr;
    cudaEvent_t mhc_ready_ev = nullptr;
    cudaEvent_t x_ready_ev = nullptr;
    cudaEvent_t kv_ready_ev = nullptr;
    cudaEvent_t router_done_ev = nullptr;
    cudaEvent_t x_d2h_ev = nullptr;
    cudaEvent_t stage_done_ev = nullptr;
    bool all_vram_gpu_moe = false;
    bool gpu_moe_tables_bound = false;
    bool runtime_prewarmed = false;
    DType uniform_vram_dtype = DType::MXFP4_BLK32;
    std::vector<std::array<DType, 2>> layer_tier_dtypes;
    std::vector<uint8_t> layer_num_tiers;
    std::vector<const uint8_t**> d_expert_ptrs;
    std::vector<uint8_t*> d_expert_tiers;
    void* d_gpu_tasks = nullptr;
    int32_t* d_gpu_tok_ids = nullptr;
    float* d_gpu_tok_wts = nullptr;
    float* d_gpu_scratch_inter = nullptr;
    float* d_det_y_slots_dec = nullptr;
    int32_t* d_gpu_tok_slots = nullptr;
    uint8_t* d_gpu_slot_mask = nullptr;
    uint8_t* d_gpu_task_tiers = nullptr;
    int32_t* d_gpu_moe_counts = nullptr;
    int32_t* h_router_idx_pin = nullptr;
    float* h_router_w_pin = nullptr;
    uint16_t* h_x_pin = nullptr;
    int h_x_pin_cap = 0;
    // Gate 2A P0-1/P0-2: Per-stage pinned decode handoff bounce buffers (fast & race-free under strict IOMMU non-P2P!)
    uint16_t* h_handoff_x_pin = nullptr;
    float* h_handoff_pre_pin = nullptr;
    int32_t* h_handoff_topk_pin = nullptr;
    cudaEvent_t handoff_rx_done_ev = nullptr;
    bool handoff_rx_pending = false;
    std::vector<void*> dev_allocs;
    std::vector<DenseLayerDev> layers;
    GpuExpertPool expert_pool;

    __half* d_sub_local[2] = {nullptr, nullptr};
    float* d_y_accum_buf[2] = {nullptr, nullptr};
    uint2* d_ll8_buf = nullptr;  // Track 8 LL8 NVLink Direct-PUSH ring [kLl8Slots, 4, kMaxSpecWindow, kDim]
    bool d_ll8_is_host = false;
    cudaEvent_t attn_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t attn_ar_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t ffn_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t ffn_ar_done_ev[2] = {nullptr, nullptr};
    float* y_cold_pin_tp = nullptr;
    float* d_y_cold_mapped_tp = nullptr;
    float* y_cold_dev_tp[2] = {nullptr, nullptr};
    cudaEvent_t y_cold_h2d_ev = nullptr;
    bool y_cold_h2d_pending = false;
    int max_cold_tp_m = 0;
    // Wave B.3: 4-slot Direct-PUSH Local Aux receive ring on rank 0 (zero single-slot stall, folded into LL128/LL8 AR!)
    float* d_aux_recv_ring[4][4] = {};
    cudaEvent_t aux_recv_free_ev[4][4] = {};
    bool aux_recv_in_use[4][4] = {};

    __half* compress_kv[4] = {};
    __half* index_k[4] = {};
    size_t comp_kv_cap[4] = {};
    size_t comp_kv_slot_stride[4] = {};
    size_t index_k_slot_stride[4] = {};
    __half* d_ik_tmp = nullptr;
    BatchedDecodeDev* d_batch_meta = nullptr;
    int32_t* d_batch_argmax = nullptr;
    int32_t* shared_topk_idxs = nullptr;
    uint8_t* candidate_mask = nullptr;

    float* rope_base_cos = nullptr;
    float* rope_base_sin = nullptr;
    float* rope_comp_cos = nullptr;
    float* rope_comp_sin = nullptr;

    __half* d_h4 = nullptr;
    __half* d_h4_alt = nullptr;
    __half* d_x = nullptr;
    __half* d_qr = nullptr;
    __half* d_q = nullptr;
    __half* d_kv = nullptr;
    __half* d_win_cat = nullptr;
    __half* d_attn_o = nullptr;
    __half* d_woa_o = nullptr;
    __half* d_sub = nullptr;
    __half* d_sh_g = nullptr;
    __half* d_sh_u = nullptr;
    __half* d_sh_m = nullptr;
    __half* d_eng_in[Config::kNumEngramLayers] = {};
    cudaEvent_t eng_bcast_ev[Config::kNumEngramLayers] = {};
    cudaEvent_t eng_bcast_done_ev[Config::kNumEngramLayers] = {};
    bool eng_bcast_done_pending[Config::kNumEngramLayers] = {};
    bool strict_lossless_registered = false;
    __half* d_eng_kv = nullptr;
    __half* d_idx_q = nullptr;
    __half* d_comp_lat = nullptr;
    float* d_comp_kv_f32 = nullptr;
    float* d_comp_sc_f32 = nullptr;
    float* d_idx_w = nullptr;
    float* d_idx_scores = nullptr;
    float* d_pre_mix = nullptr;
    float* d_next_pre = nullptr;
    float* d_post = nullptr;
    float* d_comb = nullptr;
    float* d_y_accum = nullptr;
    float* d_mhc_scratch = nullptr;
    float* d_router_scores = nullptr;
    int32_t* d_win_idxs = nullptr;
    int32_t* d_full_idxs = nullptr;
    int32_t* d_router_idx = nullptr;
    float* d_router_w = nullptr;
    uint8_t* d_img_mask = nullptr;
    uint8_t* d_eng_mask = nullptr;

    float* d_final_norm = nullptr;
    __half* d_lm_head = nullptr;
    uint8_t* d_lm_head_fp8_w = nullptr;
    uint8_t* d_lm_head_fp8_s = nullptr;
    float* d_logits = nullptr;
    __half* d_main_hiddens = nullptr;
    int lm_head_row_begin = 0;
    int lm_head_vocab_rows = 0;
    kern::VerifyShardPart* d_verify_part = nullptr;
    Ds41ShardedArgmaxPart* d_sharded_argmax = nullptr;
    Ds41ShardedArgmaxPart* h_sharded_argmax_pin = nullptr;
    __half* h_eval_x_pin = nullptr;
    cudaEvent_t lm_head_ready_ev = nullptr;
    cudaEvent_t verify_part_ready_ev = nullptr;
    cudaEvent_t mprof_ev[2] = {nullptr, nullptr};
    int32_t* h_draft_next_pin = nullptr;
    int32_t* h_target_toks_pin = nullptr;
    float* h_eval_logits_pin = nullptr;  // Pinned fallback host logits [kMaxSpecWindow, kVocabSize] for Track 6/host_verify_cb

    double* d_imp_x = nullptr;
    double* d_imp_mid = nullptr;
    std::vector<double> h_imp_mid;
    // Per-GPU super-chunk workspace high-water mark (Codex R3 P2-2): only bumped after this stage ACTUALLY
    // executes a super-chunk layer at `cur_len` (never falsely bumped on CED-skipped downstream stages!).
    int super_ws_warmed_m = 0;

    // Extreme Squeeze: Per-rank device-side graph replay parameters & captured CUDA Graphs for decode/verify.
    static constexpr int kGraphArgsRing = 128;  // > 2 * 40L -> zero host wait within a forward pass!
    kern::BackboneLayerGraphArgs* d_graph_args = nullptr;
    kern::BackboneLayerGraphArgs* h_graph_args_ring = nullptr;  // Pinned ring [kGraphArgsRing]
    cudaEvent_t graph_args_ev[kGraphArgsRing] = {};
    bool graph_args_in_use[kGraphArgsRing] = {};
    int graph_args_cursor = 0;
    struct PreMoeGraphKey {
      int layer_idx = -1;
      int seqlen = 0;
      int attn_sk = 0;
      int comp_cap_bucket = 0;
      uint16_t flags = 0;  // bit0: is_tree, bit1: has_comp, bit2: all_vram_gpu, bit3: x_d2h_launched, bit4..5: coll_mode,
                           // bit6: cublas_router, bit7: cublas_f32, bit8: has_engram, bit9: cublas_dense_sm,
                           // bit10: cublas_dense_aux, bit11: is_index_src, bit12: has_cmask, bit13: use_tc_idx
      uintptr_t h4_ptr = 0;
      bool operator==(const PreMoeGraphKey& o) const {
        return layer_idx == o.layer_idx && seqlen == o.seqlen && attn_sk == o.attn_sk &&
               comp_cap_bucket == o.comp_cap_bucket && flags == o.flags && h4_ptr == o.h4_ptr;
      }
    };
    struct PreMoeGraphEntry {
      PreMoeGraphKey key;
      bool warmed = false;
      bool failed = false;
      uint64_t scratch_gen = 0;
      cudaGraphExec_t exec = nullptr;
    };
    struct MoeArGraphKey {
      int layer_idx = -1;
      int seqlen = 0;
      uint8_t coll_mode = 0;
      uintptr_t h4_ptr = 0;
      bool operator==(const MoeArGraphKey& o) const {
        return layer_idx == o.layer_idx && seqlen == o.seqlen && coll_mode == o.coll_mode && h4_ptr == o.h4_ptr;
      }
    };
    struct MoeArGraphEntry {
      MoeArGraphKey key;
      bool warmed = false;
      bool failed = false;
      uint64_t s3_gen = 0;
      uint64_t scratch_gen = 0;
      cudaGraphExec_t exec = nullptr;
    };
    // Extreme Squeeze Pillar 3: Split 4+2 / 4+2+3R CUDA Graphs (Graph 2A: NVLink4 VRAM MoE, Graph 2B: Fused Extra-Aux + AR2).
    struct SplitMoeGraphKey {
      int layer_idx = -1;
      int seqlen = 0;
      uint8_t buf_idx = 0;
      bool operator==(const SplitMoeGraphKey& o) const {
        return layer_idx == o.layer_idx && seqlen == o.seqlen && buf_idx == o.buf_idx;
      }
    };
    struct SplitMoeGraphEntry {
      SplitMoeGraphKey key;
      bool warmed = false;
      bool failed = false;
      uint64_t s3_gen = 0;
      uint64_t scratch_gen = 0;
      cudaGraphExec_t exec = nullptr;
    };
    struct Ar2GraphKey {
      int layer_idx = -1;
      int seqlen = 0;
      uint8_t buf_idx = 0;
      uint8_t coll_mode = 0;
      uint8_t have_extra_host = 0;
      uint8_t n_aux = 0;
      uintptr_t h4_ptr = 0;
      uintptr_t extra_cold_ptr = 0;
      uintptr_t aux_ptrs[4] = {};
      bool operator==(const Ar2GraphKey& o) const {
        return layer_idx == o.layer_idx && seqlen == o.seqlen && buf_idx == o.buf_idx &&
               coll_mode == o.coll_mode && have_extra_host == o.have_extra_host && n_aux == o.n_aux &&
               h4_ptr == o.h4_ptr && extra_cold_ptr == o.extra_cold_ptr &&
               aux_ptrs[0] == o.aux_ptrs[0] && aux_ptrs[1] == o.aux_ptrs[1] &&
               aux_ptrs[2] == o.aux_ptrs[2] && aux_ptrs[3] == o.aux_ptrs[3];
      }
    };
    struct Ar2GraphEntry {
      Ar2GraphKey key;
      bool warmed = false;
      bool failed = false;
      cudaGraphExec_t exec = nullptr;
    };
    std::vector<PreMoeGraphEntry> pre_moe_graphs;
    std::vector<MoeArGraphEntry> moe_ar_graphs;
    std::vector<SplitMoeGraphEntry> split_moe_graphs;
    std::vector<Ar2GraphEntry> ar2_graphs;
    // Phase 3: Full-layer TP=1 CUDA Graph for All-VRAM PP stages (L24..39 on epyc2 & pure PP-6 on Master).
    struct Tp1LayerGraphKey {
      int layer_idx = -1;
      int seqlen = 0;
      int attn_sk = 0;
      int comp_cap_bucket = 0;
      uint16_t flags = 0;  // bit0: is_tree, bit1: has_comp, bit2: is_idx_src, bit3: has_cmask, bit4: use_tc_idx,
                           // bit5: has_main_hiddens, bit6: cublas_router, bit7: cublas_dense_sm, bit8: cublas_dense_aux
      uintptr_t h4_ptr = 0;
      uintptr_t pre_ptr = 0;
      bool operator==(const Tp1LayerGraphKey& o) const {
        return layer_idx == o.layer_idx && seqlen == o.seqlen && attn_sk == o.attn_sk &&
               comp_cap_bucket == o.comp_cap_bucket && flags == o.flags &&
               h4_ptr == o.h4_ptr && pre_ptr == o.pre_ptr;
      }
    };
    struct Tp1LayerGraphEntry {
      Tp1LayerGraphKey key;
      bool warmed = false;
      bool failed = false;
      uint64_t s3_gen = 0;
      uint64_t scratch_gen = 0;
      cudaGraphExec_t exec = nullptr;
    };
    std::vector<Tp1LayerGraphEntry> tp1_layer_graphs;
    std::vector<Tp1LayerGraphEntry> tp1_pre_moe_graphs;
    std::vector<Tp1LayerGraphEntry> tp1_moe_post_graphs;

    // Wave 6C Lever 4 + Hopper Track D: Multi-layer Stage-level CUDA Graphs (up to 48 layers -> 1 single 40L graph on 4x H100!).
    static constexpr int kMaxStageGraphLayers = 48;
    static constexpr int kStageGraphArgsRing = 8;
    kern::BackboneLayerGraphArgs* d_stage_graph_args = nullptr;      // [kMaxStageGraphLayers] contiguous on device
    kern::BackboneLayerGraphArgs* h_stage_graph_args_ring = nullptr; // [kStageGraphArgsRing * kMaxStageGraphLayers] pinned
    cudaEvent_t stage_graph_args_ev[kStageGraphArgsRing] = {};
    bool stage_graph_args_in_use[kStageGraphArgsRing] = {};
    int stage_graph_args_cursor = 0;
    struct StageGraphKey {
      int seqlen = 0;
      uint32_t attn_sk_hash = 0;
      uint32_t comp_cap_hash = 0;
      uint32_t flags_hash = 0;
      uint8_t coll_mode = 0;
      uintptr_t h4_ptr = 0;
      uintptr_t pre_ptr = 0;
      bool operator==(const StageGraphKey& o) const {
        return seqlen == o.seqlen && attn_sk_hash == o.attn_sk_hash && comp_cap_hash == o.comp_cap_hash &&
               flags_hash == o.flags_hash && coll_mode == o.coll_mode &&
               h4_ptr == o.h4_ptr && pre_ptr == o.pre_ptr;
      }
    };
    struct StageGraphEntry {
      StageGraphKey key;
      bool failed = false;
      uint64_t s3_gen = 0;
      uint64_t scratch_gen = 0;
      cudaGraphExec_t exec = nullptr;
    };
    std::vector<StageGraphEntry> stage_graphs;
  };

  struct LocalAuxGpu {
    static constexpr int kRingSlots = 4;
    int dev = 0;
    int aux_idx = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t p2p_read_ev = nullptr;  // Recorded on st0.stream after st0 finishes P2P-adding aux.d_y
    __half* d_x = nullptr;
    float* d_y = nullptr;
    float* h_y_pin = nullptr;
    int max_m = 0;
    // Wave B.3: 4-slot Direct-PUSH decode ring (M <= kMaxSpecWindow, P2P VRAM push OR mapped-pinned host fallback!)
    __half* d_x_ring[kRingSlots] = {};
    float* d_y_ring[kRingSlots] = {};
    float* h_y_map_ring[kRingSlots] = {};
    float* d_y_map_st0[kRingSlots] = {};
    cudaEvent_t ring_done_ev[kRingSlots] = {};
    bool ring_mapped_ok = false;
    int ring_active_slot = -1;
    bool ring_used_this_layer = false;
    bool ring_p2p_y_this_layer = false;
    bool active_this_layer = false;
    bool p2p_from_st0 = false;
    bool p2p_to_st0 = false;
    bool p2p_read_pending = false;
    int p2p_sup_rank = 0;
    int p2p_sup_dev = -1;
    bool p2p_from_sup_rank = false;
    cudaEvent_t p2p_sup_read_ev = nullptr;
    bool p2p_sup_read_pending = false;
    float* d_aux_sup_recv = nullptr;
    int aux_sup_recv_elems = 0;
    int aux_sup_recv_dev = -1;
    cudaEvent_t preload_done_ev = nullptr;  // P1-2: Tracks Phase-1 P2P X-slice DMA independently of active_this_layer
    bool preload_dma_pending = false;
    bool preload_ev_recorded = false;
    int preload_src_rank = -1;
    int super_ws_warmed_m = 0;
    GpuExpertPool expert_pool;
  };

  struct CedLayerCtx {
    bool active = false;
    int prompt_end_pos = -1;       // total_prompt_end_pos for CED-min & B-9 far-context pruning
    bool skip_kv_source = false;   // true on L20 body after L20 KV-only pass ran for full chunk
    int full_comp_len = -1;        // >= 0: L20 full chunk_end comp_len when skip_kv_source == true
    int cand_row_offset = 0;       // row offset into candidate_mask for L24/28/32/36
    int topk_row_offset = 0;       // row offset into shared_topk_idxs for Reuse layers
    int topk_win_len = 0;          // win_len at the last index-source layer (for topk_idx_delta)
    bool clamp_dspark_tail = false;// true during CED-min: L37..39 write only last min(seqlen, 128) rows to d_main_hiddens
    int dspark_seed_len = 0;       // rows stored in d_main_hiddens when clamp_dspark_tail == true
  };

  bool init_impl(const PipelineConfig& cfg, std::string* err);
  bool init_stage_gpu(StageGpu& st, int dev, int l_begin, int l_end, int tp_rank, int tp_size,
                      bool is_first_stage, bool is_terminal_stage,
                      const std::vector<uint32_t>* pop_ptr, std::string* err,
                      bool defer_expert_pool = false,
                      int sharded_head_row_begin = -1,
                      int sharded_head_vocab_rows = 0);
  uint64_t vision_runtime_reserve_bytes(int dev) const;
  uint64_t super_chunk_stage_reserve_bytes() const;
  uint64_t compute_stage_reserve_bytes(int dev = -1, bool runtime_prewarmed = false) const;
  uint64_t compute_stage_vram_budget(const StageGpu& st) const;
  uint64_t compute_aux_vram_budget(const LocalAuxGpu& aux, size_t max_slab_bytes) const;
  bool handle_dspark_load_failure(DsparkLoadError err_kind, const std::string& ds_err,
                                  const std::string& where_label, std::string* err);
  bool try_load_dspark_single_gpu(const StageGpu& st, uint64_t main_expert_reserve_bytes,
                                  const char* topo_label, std::string* err,
                                  uint64_t main_stage_full_need_bytes = 0ULL);
  void commit_spec_tree_subset(int start_pos, const SpecTree& tree,
                               const int8_t* accepted_nodes, const int32_t* accepted_ids,
                               int n_accepted, bool commit_engram,
                               bool terminal_only, bool non_terminal_only,
                               int hw_slot = 0);
  bool run_pp_sharded_lm_head_eval(const __half* term_eval_x, int n_eval, bool need_full_logits,
                                   float* h_full_logits_out, int32_t* out_greedy_toks,
                                   std::string* err);
  template <int TP_N>
  bool try_run_stage_tpep_graph(std::vector<std::unique_ptr<StageGpu>>& group, TpepLaunchPool* pool,
                                bool ar_attn[2], bool ar_ffn[2],
                                int seqlen, int start_pos,
                                const int64_t* engram_hashes_host,
                                int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                                const SpecTree* tree, bool* out_ran_graph, std::string* err,
                                bool* out_mprof_recorded = nullptr);
  bool try_run_stage_tp1_graph(StageGpu& st, int seqlen, int start_pos,
                               int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                               const SpecTree* tree, bool* out_ran_graph, std::string* err);
  bool try_load_dspark_tpep4(const int nv4[4], std::string* err);
  bool init_stage_expert_pool(StageGpu& st, const std::vector<uint32_t>* pop_ptr, std::string* err,
                              const std::vector<uint8_t>* custom_owner_mask = nullptr,
                              uint64_t vram_budget_override = 0,
                              ColdRamBudgetCoord* cold_ram_coord = nullptr);
  bool init_expert_pools_parallel(const std::vector<StageGpu*>& stage_list,
                                  const std::vector<LocalAuxGpu*>& aux_list,
                                  const std::vector<std::vector<uint8_t>>* stage_masks,
                                  const std::vector<uint64_t>* stage_budgets,
                                  const std::vector<std::vector<uint8_t>>* aux_masks,
                                  const std::vector<uint64_t>* aux_budgets,
                                  const std::vector<uint32_t>* pop_ptr,
                                  std::string* err,
                                  const std::vector<int8_t>* remote_gpu_of_expert = nullptr,
                                  DType remote_max_dtype = DType::MXFP4_BLK32);
  void destroy_local_aux_gpu(LocalAuxGpu& aux);
  void destroy_stage_gpu(StageGpu& st);
  void invalidate_stage_graphs(StageGpu& st);
  void invalidate_all_graphs();
  cudaError_t prepare_coll_gate_wrap(uint32_t* out_next_cand);
  cudaError_t next_coll_gen(uint32_t* out_gen);
  cudaError_t prepare_pre_coll_gate_wrap(uint32_t* out_next_cand);
  cudaError_t next_pre_coll_gen(uint32_t* out_gen);
  cudaError_t ensure_ll8_headroom(uint32_t need_flags);
  void recover_after_partial_launch_failure();
  void run_l20_kv_proj_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen,
                                bool allow_cublas_f32 = true, bool* cublas_failed_out = nullptr);
  cudaError_t run_l20_kv_commit_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos,
                                         int hw_slot = 0);
  cudaError_t run_l20_kv_only_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos,
                                       int hw_slot = 0);
  template <int TP_N>
  bool run_l20_kv_only_tpep(std::vector<std::unique_ptr<StageGpu>>& group, TpepLaunchPool* pool,
                            int layer_idx, int seqlen, int start_pos, std::string* err = nullptr,
                            int hw_slot = 0);
  bool run_layer_on_stage(StageGpu& st, DenseLayerDev& ly, int seqlen, int start_pos,
                          const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                          int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                          const SpecTree* tree = nullptr, CedLayerCtx* ced = nullptr,
                          std::string* err = nullptr,
                          const uint16_t* pre_gathered_eng_f16 = nullptr,
                          int hw_slot = 0, const BatchedDecodeCtx* batch = nullptr);
  template <int TP_N>
  bool run_layer_tpep(std::vector<std::unique_ptr<StageGpu>>& group, TpepLaunchPool* pool,
                      bool ar_attn[2], bool ar_ffn[2],
                      int layer_idx, int seqlen, int start_pos,
                      const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                      int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                      const SpecTree* tree = nullptr, CedLayerCtx* ced = nullptr,
                      std::string* err = nullptr, bool is_prefill = false,
                      const uint16_t* pre_gathered_eng_f16 = nullptr,
                      int hw_slot = 0, const BatchedDecodeCtx* batch = nullptr);
  bool run_layer_tpep4(int layer_idx, int seqlen, int start_pos,
                       const uint8_t* img_mask_host, const int64_t* engram_hashes_host,
                       int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                       const SpecTree* tree = nullptr, CedLayerCtx* ced = nullptr,
                       std::string* err = nullptr, bool is_prefill = false,
                       const uint16_t* pre_gathered_eng_f16 = nullptr,
                       int hw_slot = 0, const BatchedDecodeCtx* batch = nullptr);
  bool flush_pending_prefill(std::string* err);
  bool run_super_chunk_prefill(const int32_t* toks, int M_tot, int start_pos, int prompt_end_pos,
                               bool is_final, bool run_dspark, const SamplingParams& samp,
                               int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                               SpecTree* out_next_tree, float out_draft_conf[Config::kMaxSpecWindow],
                               std::vector<float>* out_last_logits, std::string* err);
  struct PpSuperMbRankBufs {
    int dev = -1;
    __half* d_h4 = nullptr;
    __half* d_x = nullptr;
    float* d_y = nullptr;
    float* d_pre = nullptr;
    float* d_post = nullptr;
    float* d_comb = nullptr;
    int32_t* d_topk = nullptr;
  };
  template <int TP_N>
  bool run_pp_super_mb_layer(StageGpu* const* stp, TpepLaunchPool* pool,
                             PpSuperMbRankBufs* rbufs,
                             int32_t* h_ridx_sup, float* h_rw_sup,
                             std::vector<uint8_t>* h_cand_sup,
                             int layer_idx, int row_base, int cur_len, int cur_start, int chunk_end,
                             const uint16_t* pre_eng,
                             int* active_kv_slot, int* active_comp_len, int* active_topk_k,
                             CedLayerCtx* ced, std::string* err);
  bool run_pp_pipelined_prefill(const int32_t* toks, int M_tot, int start_pos, int prompt_end_pos,
                                bool is_final, bool run_dspark, const SamplingParams& samp,
                                int32_t* out_n_accepted, int32_t out_accepted[Config::kMaxSpecWindow],
                                SpecTree* out_next_tree, float out_draft_conf[Config::kMaxSpecWindow],
                                std::vector<float>* out_last_logits, std::string* err);

  PipelineConfig cfg_;
  bool actual_exact_head_ = false;
  DType expert_dtype_ = DType::MXFP4_BLK32;
  VxdsShard shard_;
  VxdsShard overlay_shard_;
  bool has_overlay_shard_ = false;
  bool overlay_fit_vram_ = false;
  VxdsShard engram_shard_;
  EngramHostRuntime engram_host_;
  bool has_engram_ = false;
  std::vector<uint16_t> embed_host_owned_;
  const uint16_t* embed_host_f16_ = nullptr;
  std::unique_ptr<VisionEngine> vision_;
  std::unique_ptr<DsparkEngine> dspark_;
  std::vector<std::unique_ptr<StageGpu>> stages_;
  std::vector<std::unique_ptr<StageGpu>> pre_tpep_stages_;
  std::vector<std::unique_ptr<StageGpu>> tpep_stages_;
  std::vector<std::unique_ptr<StageGpu>> post_stages_;
  std::vector<std::unique_ptr<LocalAuxGpu>> local_aux_gpus_;
  std::unique_ptr<RemoteAuxClient> remote_aux_;
  std::unique_ptr<RemotePpClient> remote_pp_;
  bool pp_peer_active_ = false;
  int pp_split_layer_ = Config::kNumLayers;
  bool pp_remote_has_dspark_ = false;
  bool pp_remote_exact_head_ = false;
  bool preloaded_shards_active_ = false;
  bool preloaded_has_dspark_ = false;
  bool preloaded_overlay_fit_vram_ = false;
  std::vector<uint32_t> preloaded_pop_order_;
  std::vector<uint16_t> pp_enc_x_;
  std::vector<float> pp_enc_pre_;
  int pp_mb_size_ = 0;
  bool pp_mb_explicit_ = false;
  int pp_pipe_window_ = 0;
  struct PpPinSlot {
    uint16_t* x_fp16 = nullptr;                // [cap * 4 * kDim] (reused as [cap * kDim] emb_fp16 on stage 0)
    float* pre_mix = nullptr;                  // [cap * 4]
    uint16_t* eng_f16[2] = {nullptr, nullptr}; // [cap * EngramHostRuntime::kOutDim] each
    uint16_t* comp_kv = nullptr;               // [cap * kHeadDim] pinned CSA2 compressed KV handoff
    uint16_t* idx_k = nullptr;                 // [cap * kIndexHeadDim] pinned CSA2 index K handoff
    int32_t* topk_idxs = nullptr;              // [cap * kIndexTopK] pinned CSA2 topk handoff
    uint8_t* cand_raw = nullptr;               // Wave 6C Fix 1C-2: pinned raw cand_mask for async Path B + net bitpack
    size_t cand_raw_cap = 0;
  };
  std::vector<PpPinSlot> pp_pin_pool_;
  int pp_pin_pool_cap_ = 0;
  bool pp_pin_pool_has_eng_ = false;
  void free_pp_pin_pool();
  struct WorkerPinSlot {
    uint16_t* x_fp16 = nullptr;
    float* pre_mix = nullptr;
  };
  std::vector<WorkerPinSlot> worker_pin_pool_;
  size_t worker_pin_x_cap_ = 0;
  size_t worker_pin_pre_cap_ = 0;
  void ensure_worker_pin_pool(size_t n_pin);
  void free_worker_pin_pool();
  struct PpDecoderWaveState;
  std::unique_ptr<PpDecoderWaveState> pp_dec_wave_;
  bool ep_aux_mode_ = false;
  bool tier_waterfill_used_ = true;
  bool balanced_waterfill_used_ = false;
  bool aux_p2p_enabled_ = true;
  std::vector<int8_t> expert_owner_;           // [n_layers * 384]: 0..3 NVLink, 4..4+K-1 Local Aux, 64 Remote Aux, -1 CPU Cold
  std::vector<int8_t> cold_owner_rank_;        // [n_layers * 384]: 0..3 unique NVLink cold owner for -1 experts
  std::vector<int8_t> remote_gpu_of_expert_;   // [n_layers * 384]: 0..R-1 RemoteAux GPU index (-1 if not remote)
  std::vector<uint8_t> layer_has_local_aux_;   // [n_layers]
  std::vector<uint8_t> layer_has_remote_aux_;  // [n_layers]
  bool pre_tpep_enabled_ = false;
  bool pre_p2p_direct_ = false;
  bool tpep_enabled_ = false;
  bool term_is_tpep4_ = false;
  static constexpr int kLl8Slots = 4;
  static constexpr int kMaxLocalAuxFold = 4;
  bool ll8_enabled_ = false;
  bool ll16_enabled_ = true;
  bool ll128_enabled_ = false;
  bool lamport_enabled_ = false;
  bool pre_ll16_enabled_ = false;
  bool pre_lamport_2_ = false;
  Ds41CollectiveMode collective_mode_ = Ds41CollectiveMode::Ll16;
  bool cuda_graph_enabled_ = true;
  bool stage_graph_enabled_ = true;
  bool pp_sharded_head_ = false;
  bool split_graphs_enabled_ = false;
  std::unique_ptr<kern::GpuSamplerWorkspace> gpu_sampler_;
  Ds41CollLaunchGate* h_coll_gate_ = nullptr;
  uint64_t* d_coll_gate_[4] = {nullptr, nullptr, nullptr, nullptr};
  uint32_t coll_gate_gen_ = 0u;
  Ds41CollLaunchGate* h_pre_coll_gate_ = nullptr;
  uint64_t* d_pre_coll_gate_[2] = {nullptr, nullptr};
  uint32_t pre_coll_gate_gen_ = 0u;
  void* h_pre_ll8_host_[2] = {nullptr, nullptr};
  __half* h_pre_ar_f16_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  __half* d_pre_ar_f16_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  float* h_pre_ar_f32_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  float* d_pre_ar_f32_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  float* h_pre_ar_f32_sup_[2] = {nullptr, nullptr};
  float* d_pre_ar_f32_sup_[2] = {nullptr, nullptr};
  int pre_ar_f32_sup_cap_ = 0;
  bool ensure_pre_ar_f32_sup(int need_rows, std::string* err);
  bool coll_launch_aborted_ = false;
  bool pipeline_poisoned_ = false;
  uint32_t ll8_flag_ = 0;
  int ll8_slot_ = 0;
  uint32_t pre_ll8_flag_ = 0;
  int pre_ll8_slot_ = 0;
  int aux_ring_slot_ = 0;
  uint64_t total_graph_hits_ = 0ULL;
  uint64_t total_graph_misses_ = 0ULL;
  double decode_acc_ema_ = 4.5;
  uint64_t decode_acc_steps_ = 0;
  int base_tree_max_m_ = 8;
  bool adaptive_tree_enabled_ = false;
  bool micro_prof_enabled_ = false;
  Ds41MicroProfiler micro_prof_;
  int pf_super_chunk_ = 0;
  int super_host_cap_ = 0;
  uint16_t* super_h_h4_pin_ = nullptr;
  uint16_t* super_h_x_cpu_pin_ = nullptr;
  float* super_h_y_cold_pin_ = nullptr;
  int32_t* super_h_ridx_pin_ = nullptr;
  float* super_h_rw_pin_ = nullptr;
  uint16_t* super_h_eng_pin_[2] = {nullptr, nullptr};
  bool in_super_flush_ = false;
  std::vector<int32_t> pf_pending_toks_;
  int pf_pending_start_pos_ = -1;
  int pf_pending_end_pos_ = -1;
  bool pre_ar_attn_in_flight_[2] = {false, false};
  bool pre_ar_ffn_in_flight_[2] = {false, false};
  bool ar_attn_in_flight_[2] = {false, false};
  bool ar_ffn_in_flight_[2] = {false, false};

  struct DecodeStageProfile {
    uint64_t steps = 0;
    uint64_t total_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t layers = 0;
    double attn_ms = 0.0;
    double sh_ms = 0.0;
    double moe_nv_ms = 0.0;
    double local_aux_ms = 0.0;
    double remote_aux_ms = 0.0;
    double cpu_cold_ms = 0.0;
    double ar_ms = 0.0;
    double head_ms = 0.0;
    double dspark_ms = 0.0;
    uint64_t skip_local_aux_layers = 0;
    uint64_t skip_remote_aux_layers = 0;
  };
  bool dec_prof_enabled_ = false;
  bool dec_prof_active_step_ = false;
  DecodeStageProfile dec_prof_;

  uint16_t* h_emb_pin_ = nullptr;
  int h_emb_pin_cap_ = 0;
  std::vector<uint16_t> h_x_stage_;
  std::vector<float> h_pre_stage_;
  std::vector<int32_t> h_router_idx_;
  std::vector<float> h_router_w_;
  std::vector<int64_t> h_engram_hashes_;
  std::vector<uint16_t> h_engram_gather_;
  uint16_t* h_engram_pin_[2] = {nullptr, nullptr};
  int h_engram_pin_cap_ = 0;
  struct EngramPrefetchPool;
  std::unique_ptr<EngramPrefetchPool> engram_pool_;
  struct CpuDispatchThread;
  std::unique_ptr<CpuDispatchThread> cpu_dispatch_;
  std::unique_ptr<TpepLaunchPool> pre_tpep_pool_;
  std::unique_ptr<TpepLaunchPool> tpep_pool_;
  bool engram_prefetched_ = false;
  std::vector<uint16_t> h_comp_kv_xfer_;
  std::vector<uint16_t> h_idx_k_xfer_;
  std::vector<int32_t> h_topk_xfer_;
  std::vector<uint8_t> h_cand_xfer_;
  int resident_kv_slots_ = 1;
  uint64_t kv_global_reset_epoch_ = 0;
  int committed_pos_[Config::kMaxSpecWindow] = {};
  int last_kv_len_[Config::kMaxSpecWindow][4] = {};
  int last_prefill_seqlen_ = 0;
  int last_prefill_dspark_rows_ = 0;  // Actual row count written into d_main_hiddens by the last prefill chunk (CED-min aware)
  bool kv_ced_pruned_[Config::kMaxSpecWindow] = {};
  int kv_ced_target_end_pos_[Config::kMaxSpecWindow] = {};
  bool capture_final_hidden_ = false;
  std::vector<uint16_t> last_final_hidden_f16_;
};

}  // namespace vx::ds41

#endif  // !defined(VX_DS41_VISION_GRID_ONLY)
