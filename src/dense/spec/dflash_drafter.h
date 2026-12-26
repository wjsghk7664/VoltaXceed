#pragma once
// Native Volta `sm_70` / Turing `sm_75` / Ampere `sm_86` GPU Block-Diffusion Speculative Drafter
// (`DFlashDraftModel` & `DFlash2DraftModel`) for VoltaXceed-Dense (`vxd`).
//
// Volta `sm_70` optimizations ported from VoltaXceed:
//   - Matrix-level Split-Plane (`FITQ-SP`) + native `mma.sync.aligned.m8n8k4` (`0` weight SMEM, `0` extra VRAM)
//   - Concatenated `WKV` (`[wk; wv]`) & `GateUp` (`[ffn_gate; ffn_up]`) + fused `RMSNorm/SwiGLU + FWHT128`
//   - 16-byte aligned Split-Q8 `CandidateSelector` codebooks + 512-thread (`16`-warp) parallel trilinear scorer
//   - Full-vocab log-sum-exp `row_mass` (`Z_top16 / Z_full`) calibration + multi-branch Rank-2/Rank-3 continuations
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "engine/hybrid_engine.h"
#include "gguf/gguf.h"

namespace axd::spec {

struct DFlashSpec {
  std::string name;
  int n_layer = 5;
  int n_embd = 6656;
  int n_ff = 19968;
  int n_head = 32;
  int n_head_kv = 8;
  int head_dim = 128;
  int block_size = 16;
  int32_t mask_token_id = 201818;
  std::vector<int32_t> target_layer_ids;
  std::vector<bool> layer_is_sliding;
  std::vector<bool> layer_is_causal;
  float rms_eps = 1e-5f;
  float rope_base = 500000.0f;
  int sliding_window = 2048;
  float final_logit_softcap = 0.0f;
  float input_embedding_scale = 0.0f;
  float output_multiplier = 1.0f;

  // DFlash-2 extensions (`GroupedDynamicCausalConv` + `CandidateSelector`)
  bool is_dflash2 = false;
  int conv_kernel_size = 0;   // 2 on DFlash-2
  int conv_group_size = 0;    // 16 on DFlash-2
  int selector_rank = 0;      // 256 on DFlash-2
  int selector_top_k = 0;     // 16 on DFlash-2

  int q_dim() const { return n_head * head_dim; }
  int kv_dim() const { return n_head_kv * head_dim; }
  int concat_tap_dim() const { return static_cast<int>(target_layer_ids.size()) * n_embd; }
  int conv_groups() const { return (conv_group_size > 0) ? (n_embd / conv_group_size) : 0; }
  int conv_proj_dim() const { return 2 * conv_kernel_size * conv_groups(); }
};

// Rich calibrated multi-branch proposal emitted by the 512-thread DFlash-2 parallel CandidateSelector (< 1 KiB D2H).
struct DFlashProposal {
  static constexpr int kMaxDraft = engine::kMaxSpecWindow - 1;  // 31
  int32_t n_draft = 0;

  // Primary chain (`0 .. n_draft - 1`) + `Z_full`-calibrated confidence probabilities
  int32_t toks[kMaxDraft] = {};
  float probs[kMaxDraft] = {};

  // Per-position Rank-2 backup fork + up to 2-step trilinear-conditioned continuations
  // plus Rank-3 (`alt2`) & Rank-4 (`alt3`) multi-branch candidates for wide `M = 32` SpecTree verification!
  int32_t alt_tok[kMaxDraft] = {};
  float alt_prob[kMaxDraft] = {};
  int32_t alt_cont1[kMaxDraft] = {};
  float alt_cont1_prob[kMaxDraft] = {};
  int32_t alt_cont2[kMaxDraft] = {};
  float alt_cont2_prob[kMaxDraft] = {};
  int32_t alt2_tok[kMaxDraft] = {};
  float alt2_prob[kMaxDraft] = {};
  int32_t alt2_cont1[12] = {};
  float alt2_cont1_prob[12] = {};
  int32_t alt3_tok[kMaxDraft] = {};
  float alt3_prob[kMaxDraft] = {};

  // Full Selector-ranked Root (`pos = 0`) Top-16, Step-1 (`pos = 1`) Top-8, Step-2 (`pos = 2`) Top-6 &
  // Step-3 (`pos = 3`) Top-4 candidates plus depth-2/3 trilinear continuations (wide `M = 32` SpecTree packing!).
  static constexpr int kRootTopK = 16;
  static constexpr int kStep1TopK = 8;
  static constexpr int kStep2TopK = 6;
  static constexpr int kStep3TopK = 4;
  int32_t root_rank_tok[kRootTopK] = {};
  float root_rank_prob[kRootTopK] = {};
  int32_t root_rank_cont1[12] = {};
  float root_rank_cont1_prob[12] = {};
  int32_t root_rank_cont2[8] = {};
  float root_rank_cont2_prob[8] = {};
  int32_t step1_rank_tok[kStep1TopK] = {};
  float step1_rank_prob[kStep1TopK] = {};
  int32_t step1_rank_cont1[kStep1TopK] = {};
  float step1_rank_cont1_prob[kStep1TopK] = {};
  int32_t step2_rank_tok[kStep2TopK] = {};
  float step2_rank_prob[kStep2TopK] = {};
  int32_t step2_rank_cont1[kStep2TopK] = {};
  float step2_rank_cont1_prob[kStep2TopK] = {};
  int32_t step3_rank_tok[kStep3TopK] = {};
  float step3_rank_prob[kStep3TopK] = {};
};

// Pairwise `CandidateSelector` compatibility matrix for Best-First Dynamic Draft Trees (`DDTree` / `DForkTree`, M <= 32).
// Populated on GPU in ~15 us (`~19.5 KiB` pinned D2H) without inflating `DFlashProposal` (`<= 4 KiB` invariant preserved!).
struct DFlashDdTreeCandidates {
  static constexpr int kMaxDepth = 16;
  static constexpr int kMaxTopK = 16;
  static constexpr int kParentStride = kMaxTopK + 1;  // [0..top_k-1] = prev-depth top-k; [top_k] = root_token

  int32_t depth = 0;       // Valid draft depths (0..kMaxDepth)
  int32_t top_k = 0;       // Candidates per depth (0..kMaxTopK)
  int32_t has_compat = 0;  // 1 when DFlash-2 pairwise `compat` is valid; 0 for DFlash-1 unary-only
  int32_t pad0 = 0;

  int32_t cand_ids[kMaxDepth * kMaxTopK] = {};
  float cand_unary[kMaxDepth * kMaxTopK] = {};
  float row_mass[kMaxDepth] = {};
  // Layout: compat[((d * (top_k + 1) + p) * top_k) + c]
  // For d == 0 or p == top_k: parent is `root_token`.
  // For d > 0 and p < top_k: parent is `cand_ids[(d - 1) * top_k + p]`.
  float compat[kMaxDepth * kParentStride * kMaxTopK] = {};
};

struct BatchTapIngestItem {
  int slot_id = 0;
  int start_pos = 0;
  std::vector<int32_t> row_indices;  // Global row indices inside target `d_tap_bf16`
};

struct BatchDraftRequest {
  int slot_id = 0;
  int32_t root_token = 0;
  int verify_size = 16;   // 2..block_size
  float temperature = 0.0f;
  uint64_t rng_seed = 0;
  int max_draft_out = 0;  // 0 = verify_size - 1
};

struct BatchDraftResult {
  int n_draft = 0;
  int32_t tokens[DFlashProposal::kMaxDraft] = {};
  // Populated when temperature > 0 and has_candidate_selector(): [n_draft * selector_top_k]
  std::vector<int32_t> sparse_cand_ids;
  std::vector<float> sparse_cand_probs;
  DFlashProposal proposal{};  // Populated when want_proposals == true
};

bool is_dflash_gguf(const vx::gguf::ModelFiles& mf);
bool is_dflash_safetensors_dir(const std::filesystem::path& path);
DFlashSpec parse_dflash_safetensors_spec(const std::filesystem::path& path);
uint64_t estimate_dflash_vram_bytes(const vx::gguf::ModelFiles& mf, int max_context, int max_slots = 1);
uint64_t estimate_dflash_safetensors_vram_bytes(const std::filesystem::path& path, int max_context, int max_slots = 1);
int run_dflash_svd_and_ddtree_kcheck(int device);

class DFlashDrafter {
 public:
  DFlashDrafter(const vx::gguf::ModelFiles& mf,
                engine::HybridDenseEngine& target,
                int device = 0,
                int max_context = 4096,
                int max_slots = 1,
                std::string svd_head_path = {});
  DFlashDrafter(const std::filesystem::path& hf_safetensors_path,
                engine::HybridDenseEngine& target,
                int device = 0,
                int max_context = 4096,
                int max_slots = 1,
                std::string svd_head_path = {});
  ~DFlashDrafter();
  DFlashDrafter(const DFlashDrafter&) = delete;
  DFlashDrafter& operator=(const DFlashDrafter&) = delete;

  const DFlashSpec& spec() const;
  int block_size() const;
  bool has_candidate_selector() const;
  bool has_svd_draft_head() const;
  int selector_top_k() const;
  bool supports_sparse_proposal() const;
  int proposal_top_k() const;
  int committed_len() const;
  int max_slots() const;
  int slot_committed_len(int slot_id) const;
  int kv_ring_cap() const;
  int effective_sliding_window() const;
  double total_draft_ms() const;
  double last_propose_ms() const;
  uint64_t draft_calls() const;
  uint64_t reset_generation() const;

  // Eagerly pre-captures CUDA Graph buckets `{4, 5, 8, 16}` matching AdaptiveDraftKController.
  void warmup_eager_draft_graphs(int32_t root_token = 0);

  void reset_kv();
  void truncate_kv(int new_len);
  bool can_reuse_kv_prefix(int prefix_len, int first_draft_pos = -1) const;
  bool all_layers_swa() const;
  int swa_tail_keep_tokens() const;
  void reset_slot_kv(int slot_id);
  void truncate_slot_kv(int slot_id, int new_len);
  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len, int first_draft_pos = -1) const;
  bool copy_slot_kv_prefix(int src_slot, int dst_slot, int n_tokens, int first_draft_pos = -1);

  void ingest_contiguous_taps(const uint16_t* d_taps_bf16, int start_pos, int num_tokens);
  void ingest_slot_contiguous_taps(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens);

  void ingest_indexed_taps(const uint16_t* d_taps_bf16,
                           std::span<const int32_t> row_indices,
                           int start_pos,
                           bool sync_after = true);

  void ingest_batch_indexed_taps(const uint16_t* d_taps_bf16,
                                 std::span<const BatchTapIngestItem> items,
                                 bool sync_after = true);

  void sync_stream() const;

  // Device pointer to `[n_draft, n_vocab]` raw draft logits from the most recent `propose_block()` call,
  // plus owning CUDA device ordinal, enabling zero-D2H GPU SpecInfer verification (`T > 0`).
  const float* device_logits() const;
  int device_ordinal() const;

  // Exact GPU-side categorical sampling on resident `d_logits[row_offset .. row_offset + n_rows)` (`~60 B` D2H!).
  void sample_draft_rows_gpu(int row_offset, int n_rows, float temperature,
                             const double* u_rands,
                             int32_t* out_toks, float* out_probs,
                             float* out_row_max, double* out_row_Z,
                             const uint64_t* const* row_masks = nullptr, int mask_words = 0);

  // Runs one non-autoregressive block-diffusion pass rooted at `root_token` (at position `committed_len()`)
  // for `verify_size` (`2 <= verify_size <= block_size()`) positions, writing `verify_size - 1` drafted token IDs
  // to `draft_tokens_out[0 .. verify_size - 2]`, plus optional `DFlashProposal` multi-branch tree proposals
  // and `T > 0` Top-K candidate softmax probabilities for lossless SpecInfer rejection sampling.
  void propose_block(int32_t root_token,
                     int verify_size,
                     int32_t* draft_tokens_out,
                     float* logits_out = nullptr,
                     float temperature = 0.0f,
                     uint64_t rng_seed = 0,
                     int32_t* sparse_cand_ids_out = nullptr,
                     float* sparse_cand_probs_out = nullptr,
                     DFlashProposal* proposal_out = nullptr,
                     int max_draft_out = 0,
                     DFlashDdTreeCandidates* ddtree_out = nullptr);

  // 2-Step Semi-Autoregressive Block-Diffusion Continuation (`M = 32` single-read Target verification!):
  // Conditions `[root_token, prefix_draft_tokens...]` (`1 + P` concrete embeddings, clean prefix mask) followed by
  // `tail_draft_count` (`<= 15`) masked positions (`q_len <= 31`), evaluating `LMHead + TopK + Selector` only on the tail!
  void propose_chained_continuation(int32_t root_token,
                                    std::span<const int32_t> prefix_draft_tokens,
                                    int tail_draft_count,
                                    int32_t* tail_tokens_out,
                                    DFlashProposal* tail_proposal_out);

  // Multi-Slot Batched DFlash-2 proposal: runs all active slots in ONE batched 5-layer diffusion pass
  // + Shared LM Head + parallel `<<<C, 512>>>` CandidateSelector!
  void propose_batch(std::span<const BatchDraftRequest> reqs,
                     std::vector<BatchDraftResult>& outs,
                     bool want_proposals = false);

 private:
  struct SingleRankTag {};
  DFlashDrafter(SingleRankTag,
                const vx::gguf::ModelFiles& mf,
                engine::HybridDenseEngine& target,
                int device,
                int tp_rank,
                int max_context,
                int max_slots,
                std::string svd_head_path = {});
  DFlashDrafter(SingleRankTag,
                const std::filesystem::path& hf_safetensors_path,
                engine::HybridDenseEngine& target,
                int device,
                int tp_rank,
                int max_context,
                int max_slots,
                std::string svd_head_path = {});

  void ingest_batch_indexed_taps_single(const uint16_t* d_taps_bf16,
                                        std::span<const BatchTapIngestItem> items,
                                        bool sync_after);
  void propose_batch_single(std::span<const BatchDraftRequest> reqs,
                            std::vector<BatchDraftResult>& outs,
                            bool want_proposals,
                            bool record_stats);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<DFlashDrafter> peer_r1_;
  int total_max_slots_ = 1;
};

}  // namespace axd::spec
