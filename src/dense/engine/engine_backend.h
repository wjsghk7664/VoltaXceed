#pragma once
// Internal polymorphic backend interface for `HybridDenseEngine` allowing both:
//   1. `GgufEngineBackend` (`src/engine/hybrid_engine.cu`): FITQ-128 / VTQ-128 / GGML GGUF models
//   2. `Fitq1EngineBackend` (`src/engine/fitq1_engine_backend.cu`): Morrowmake FITQ 1.0 (`.fitq`) containers
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "core/error.h"
#include "dense/engine/hybrid_engine.h"

namespace axd::engine {

using SlotPrefillTapCallback =
    std::function<void(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;

struct StageSlice {
  int l_begin = 0;
  int l_end = -1;       // <0 means `spec.n_layer`
  bool is_first = true; // Owns token embeddings
  bool is_last = true;  // Owns output_norm + LM head + GPU sampler
};

class EngineBackend {
 public:
  virtual ~EngineBackend() = default;

  virtual void reset_kv() = 0;
  virtual void truncate_kv(int new_seq_len) = 0;
  virtual bool can_reuse_kv_prefix(int prefix_len) const = 0;
  virtual int seq_len() const = 0;
  virtual int max_slots() const = 0;
  virtual void reset_slot_kv(int slot_id) = 0;
  virtual void truncate_slot_kv(int slot_id, int new_seq_len) = 0;
  virtual bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const = 0;
  virtual int slot_seq_len(int slot_id) const = 0;
  virtual int max_logit_rows() const = 0;
  virtual int max_eval_batch_tokens() const { return kMaxBatchTokens; }
  virtual int device() const = 0;
  virtual bool uses_int8_kv() const = 0;
  virtual bool uses_fp4_kv() const { return false; }
  virtual int kv_xq_bits() const { return 0; }
  virtual bool uses_paged_kv() const { return false; }
  virtual PagedKvStats paged_kv_stats() const { return {}; }
  virtual int slot_allocated_kv_blocks(int slot_id) const {
    const int sl = slot_seq_len(slot_id);
    return (sl > 0) ? ((sl + kKvBlockSize - 1) / kKvBlockSize) : 0;
  }
  virtual int prepare_slot_prefix(int /*slot_id*/, std::span<const int32_t> /*prompt_tokens*/, bool /*allow_prefix_share*/) { return 0; }
  virtual void commit_slot_prefix_tokens(int /*slot_id*/, std::span<const int32_t> /*tokens*/, bool /*cacheable*/) {}
  virtual void release_slot_kv(int slot_id) { reset_slot_kv(slot_id); }
  virtual void extract_embedding(std::span<const int32_t> tokens,
                                 float* out_embd,
                                 bool mean_pool,
                                 bool l2_normalize) = 0;
  virtual const model::DenseModelSpec& spec() const = 0;
  virtual const plan::SplitPlan& split_plan() const = 0;
  virtual const EngineStats& stats() const = 0;

  virtual int32_t prefill(std::span<const int32_t> prompt_tokens,
                          float* last_logits_out,
                          std::span<const MultimodalEmbedSpan> mm_spans,
                          bool keep_device_logits) = 0;

  virtual int32_t prefill_slot(int slot_id,
                               std::span<const int32_t> prompt_tokens,
                               float* last_logits_out,
                               std::span<const MultimodalEmbedSpan> mm_spans,
                               bool keep_device_logits) = 0;

  virtual int max_batch_tokens() const {
    const int mb = stats().max_batch;
    return (mb > 0) ? mb : kPrefillChunkSize;
  }
  virtual bool supports_batched_prefill() const { return false; }

  virtual int prefill_batch(std::span<const BatchPrefillSlice> slices,
                            int32_t* argmax_out,
                            bool keep_device_logits) {
    int n_fin = 0;
    size_t last_fin = 0;
    for (size_t i = 0; i < slices.size(); ++i) {
      if (slices[i].compute_logits) {
        ++n_fin;
        last_fin = i;
      }
    }
    // Base sequential fallback can only keep device logits when at most one slice requests them AND it runs last.
    if (keep_device_logits && n_fin > 0 && (n_fin > 1 || last_fin + 1 != slices.size())) {
      vx::fail("EngineBackend::prefill_batch: sequential fallback cannot preserve device logits for {} finished / {} slices",
               n_fin, slices.size());
    }
    for (size_t i = 0; i < slices.size(); ++i) {
      const auto& sl = slices[i];
      const int32_t tok = prefill_slot(sl.slot_id, sl.tokens, nullptr, {},
                                       keep_device_logits && sl.compute_logits);
      if (argmax_out) argmax_out[i] = sl.compute_logits ? tok : 0;
    }
    return n_fin;
  }

  virtual int32_t decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) = 0;

  virtual void evaluate_tree(const TreeWindow& tree,
                             int32_t* argmax_per_node,
                             float* logits_out,
                             Top20Row* top20_out,
                             bool keep_device_logits) = 0;

  virtual void evaluate_batch(std::span<const BatchSeqWindow> windows,
                              int32_t* argmax_out,
                              bool keep_device_logits) = 0;

  virtual void commit_batch_paths(std::span<const BatchSlotCommit> commits) = 0;

  virtual void copy_logit_row(int row, float* dst_host) = 0;

  virtual RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) = 0;

  // Multi-GPU Pipeline Parallelism stage hooks (only invoked by `PipelineEngineBackend`):
  virtual void pipeline_prefill_chunk(int /*slot_id*/,
                                      std::span<const int32_t> /*tokens*/,
                                      std::span<const MultimodalEmbedSpan> /*mm_spans*/,
                                      const float* /*h_in_hidden*/,
                                      float* /*h_out_hidden*/,
                                      bool /*is_last_chunk*/,
                                      bool /*need_logits*/,
                                      float* /*last_logits_out*/,
                                      bool /*keep_device_logits*/,
                                      int32_t* /*out_next_tok*/) {}
  virtual void pipeline_eval_batch(std::span<const BatchSeqWindow> /*windows*/,
                                   const float* /*h_in_hidden*/,
                                   float* /*h_out_hidden*/,
                                   int32_t* /*argmax_out*/,
                                   bool /*keep_device_logits*/) {}
  virtual void pipeline_extract_hidden(std::span<const int32_t> /*tokens*/,
                                       const float* /*h_in_hidden*/,
                                       float* /*h_out_hidden*/,
                                       bool /*apply_final_norm*/) {}

  virtual void query_gpu_tree_probs(int M, float temperature, float min_p,
                                    const GpuLogitQuery& q, GpuRowProbStats& out,
                                    const uint64_t* const* row_masks, int mask_words) = 0;

  virtual void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                           const GpuLogitQuery& q, GpuRowProbStats& out,
                                           const uint64_t* const* row_masks, int mask_words) = 0;

  virtual void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                                       float row_max, double row_Z,
                                       const int32_t* tok_ids, int n_toks, float* probs_out,
                                       const uint64_t* row_mask, int mask_words) = 0;

  virtual int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                          float row_max, double row_Z,
                                          const GpuSparseSub& sub, double u_rand,
                                          const uint64_t* row_mask, int mask_words) = 0;

  virtual bool supports_gpu_dense_residual(int /*draft_device*/) const { return false; }

  virtual int32_t sample_gpu_dense_residual_row(int /*row*/, const float* /*d_draft_row*/,
                                                float /*draft_mult*/, float /*draft_softcap*/,
                                                float /*draft_row_max*/, double /*draft_row_Z*/,
                                                float /*temperature*/, float /*min_p*/,
                                                float /*target_row_max*/, double /*target_row_Z*/,
                                                double /*u_rand*/,
                                                const uint64_t* /*row_mask*/, int /*mask_words*/) {
    return 0;
  }

  virtual void commit_tree_path(std::span<const int32_t> accepted_nodes) = 0;

  virtual void prefetch_layer0_dma() = 0;

  virtual void configure_target_taps(std::span<const int32_t> layer_ids,
                                     PrefillTapCallback on_prefill_chunk,
                                     int min_prefill_tap_pos = 0) = 0;
  virtual void set_slot_prefill_tap_callback(SlotPrefillTapCallback /*on_slot_prefill_chunk*/) {}
  virtual void set_slot_prefill_tap_min_pos(int /*slot_id*/, int /*min_prefill_tap_pos*/) {}
  virtual void configure_slot_target_taps(std::span<const int32_t> layer_ids,
                                          SlotPrefillTapCallback on_slot_prefill_chunk,
                                          int default_min_prefill_tap_pos = 0) {
    configure_target_taps(layer_ids, {}, default_min_prefill_tap_pos);
    set_slot_prefill_tap_callback(std::move(on_slot_prefill_chunk));
  }
  virtual const uint16_t* tap_buffer_bf16() const = 0;
  virtual int tap_concat_dim() const = 0;

  virtual SharedHeadView shared_output_head() const = 0;
  virtual SharedHeadView shared_output_head_rank(int rank) const {
    return (rank == 0) ? shared_output_head() : SharedHeadView{};
  }
  virtual SharedHeadView shared_output_head_shard(int rank, int* out_v0 = nullptr) const {
    if (out_v0) *out_v0 = 0;
    return (rank == 0) ? shared_output_head() : SharedHeadView{};
  }
  virtual void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const = 0;

  virtual int tp_world() const { return 1; }
  virtual int tp_device(int rank) const { return (rank == 0) ? device() : -1; }
  virtual bool tp_p2p_active() const { return false; }
  virtual std::string tp_link_label() const { return "single-gpu"; }
  virtual DualRankExecutor* tp2_executor() const { return nullptr; }
  virtual bool supports_dflash() const { return true; }
  virtual const uint16_t* tap_buffer_bf16_rank(int rank) const {
    return (rank == 0) ? tap_buffer_bf16() : nullptr;
  }
};

std::unique_ptr<EngineBackend> make_fitq1_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                         const plan::SplitPlan& split_plan,
                                                         const EngineConfig& cfg,
                                                         StageSlice stage = {});

bool can_use_fitq1_tp2(const fitq::Fitq1DenseWeights& weights,
                       const plan::SplitPlan& split_plan,
                       const EngineConfig& cfg,
                       std::string* why_not = nullptr);

std::unique_ptr<EngineBackend> make_fitq1_tp2_engine_backend(const fitq::Fitq1DenseWeights& weights,
                                                             const plan::SplitPlan& split_plan,
                                                             const EngineConfig& cfg);

// Bridge helpers forwarding slot-indexed DFlash tap configuration to `HybridDenseEngine`'s active backend.
void configure_engine_slot_target_taps(HybridDenseEngine& engine,
                                       std::span<const int32_t> layer_ids,
                                       SlotPrefillTapCallback on_slot_prefill_chunk,
                                       int default_min_prefill_tap_pos = 0);
void set_engine_slot_prefill_tap_callback(HybridDenseEngine& engine,
                                          SlotPrefillTapCallback on_slot_prefill_chunk);
void set_engine_slot_prefill_tap_min_pos(HybridDenseEngine& engine,
                                         int slot_id,
                                         int min_prefill_tap_pos);

}  // namespace axd::engine
