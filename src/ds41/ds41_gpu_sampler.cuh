#pragma once
// Wave-4B Volta (sm_70) GPU Speculative Sampler & Grammar Bitmask Verification Engine for DeepSeek-V4.1.
// Eliminates 4.14 MB pageable FP32 logit D2H + sequential CPU top-p sorts at T > 0, grammar-constrained,
// language-guard, and penalty-shaped decode steps while maintaining 100% lossless exactness (automatic
// host fallback whenever a top-p nucleus genuinely extends beyond the exact top-K merged prefix).
#include <cuda_runtime.h>

#include <cstdint>

#include "ds41/ds41_config.h"
#include "ds41/ds41_kernels.cuh"

namespace vx::ds41::kern {

struct GpuSampleParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  float min_p = 0.0f;
  float repeat_penalty = 1.0f;
  float freq_penalty = 0.0f;
  float pres_penalty = 0.0f;
  uint64_t base_seed = 0;
  int start_pos = 0;
  bool is_tree = false;
  int8_t tree_depth[Config::kMaxSpecWindow] = {};
  int n_recent = 0;
  int32_t recent_ids[256] = {};
  uint16_t recent_counts[256] = {};
  const uint32_t* h_lang_mask = nullptr;  // packed ceil(V/32) words, bit=1 allowed; nullptr = off
  bool lang_hard = false;
  float lang_bias = 0.0f;
  const uint32_t* h_grammar_masks[Config::kMaxSpecWindow] = {};  // optional per-row bitmask, bit=1 allowed
  float relax_r = 0.0f;
  TreeChildrenMeta relax_children {};
};

// Extended speculative tree verification parameters for Ds41Backend::GpuVerifyCallback.
// Matches spec::verify_tree (Deterministic Rule-3 + Philox4x32-10) and spec::verify_relaxed exactly,
// supporting per-row penalty windows, simultaneous hard+soft language guard masks, and per-row grammar masks.
struct GpuVerifyParams {
  GpuSampleParams base {};
  // Optional secondary soft language-guard mask (bit=1 allowed, bit=0 gets += lang_soft_bias) when both hard ban
  // (base.h_lang_mask with lang_hard=true) and soft EN penalty are active simultaneously.
  const uint32_t* h_lang_soft_mask = nullptr;
  float lang_soft_bias = 0.0f;
  // Per-row penalty windows (overrides base.n_recent/recent_ids/recent_counts when true).
  bool use_per_row_penalties = false;
  int row_n_recent[Config::kMaxSpecWindow] = {};
  int32_t row_recent_ids[Config::kMaxSpecWindow][256] = {};
  uint16_t row_recent_counts[Config::kMaxSpecWindow][256] = {};
  // Speculative tree topology (node 0 = root; linear chain has node_child[u][0] = u + 1).
  int32_t node_tok[Config::kMaxSpecWindow] = {};
  int8_t node_depth[Config::kMaxSpecWindow] = {};
  int8_t node_n_child[Config::kMaxSpecWindow] = {};
  int8_t node_child[Config::kMaxSpecWindow][Config::kMaxSpecWindow] = {};
  // Bitmask of reachable rows (0 = unreachable illegal draft row, skipped on GPU).
  uint8_t row_valid[Config::kMaxSpecWindow] = {};
  // Protected special token bounds for relaxed greedy verification (tk <= special_lo || tk >= special_hi).
  int32_t special_lo = Config::kPadTokenId;
  int32_t special_hi = 128000;
  bool mtp3_runner_up = false;
};

class GpuSamplerWorkspace {
 public:
  GpuSamplerWorkspace() = default;
  ~GpuSamplerWorkspace();
  GpuSamplerWorkspace(const GpuSamplerWorkspace&) = delete;
  GpuSamplerWorkspace& operator=(const GpuSamplerWorkspace&) = delete;

  void destroy();

  bool sample_single(int dev, cudaStream_t stream, const float* d_logits, int n_eval, int vocab,
                     const GpuSampleParams& p, int32_t* out_toks, bool* out_fallback,
                     uint32_t* out_row_fb_mask = nullptr);

  bool sample_tp4(const int devs[4], const cudaStream_t streams[4], const float* const d_logits[4],
                  int n_eval, int v_loc, int vocab, const GpuSampleParams& p,
                  int32_t* out_toks, bool* out_fallback,
                  uint32_t* out_row_fb_mask = nullptr);

  // Exact lossless speculative tree verification on GPU (1-GPU or 4-GPU NVLink TP-4).
  // Returns n_acc in [1, n_eval] with *out_fallback = false on success.
  // When a visited node requires host fallback (e.g. flat top-p nucleus > top-K):
  //   - If `out_fallback_node != nullptr`, preserves the already-verified prefix [0..prefix_acc-1] in
  //     out_accepted/out_accepted_nodes, sets *out_fallback_node = visited_node, *out_fallback = true,
  //     and returns prefix_acc (in [0, n_eval-1]) so callers can finish via per-row 517 KB D2H!
  //   - If `out_fallback_node == nullptr` (or on CUDA/non-node error), sets *out_fallback = true and returns 0.
  int verify_single(int dev, cudaStream_t stream, const float* d_logits, int n_eval, int vocab,
                    const GpuVerifyParams& vp,
                    int32_t out_accepted[Config::kMaxSpecWindow],
                    int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                    int* out_relaxed, bool* out_fallback,
                    int* out_fallback_node = nullptr);

  int verify_tp4(const int devs[4], const cudaStream_t streams[4], const float* const d_logits[4],
                 int n_eval, int v_loc, int vocab, const GpuVerifyParams& vp,
                 int32_t out_accepted[Config::kMaxSpecWindow],
                 int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                 int* out_relaxed, bool* out_fallback,
                 int* out_fallback_node = nullptr);

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace vx::ds41::kern
