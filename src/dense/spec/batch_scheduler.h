#pragma once
// Continuous Batching + Chunked Prefill Interleaving + 100% Lossless Batched DFlash-2 Scheduler
// for AmpereXceed-Dense (`axd`).
//
// Features:
//   - Single dedicated GPU worker thread owning all target & drafter operations (zero GPU lock contention).
//   - Dynamic request admission & completion (`C = 1 .. max_slots`) with zero batch-padding stalls.
//   - Chunked Prefill Interleaving (`prefill_chunk_size = 512` tokens/tick) so long prompts never stall
//     active streaming decode clients (smooth ITL & TTFT under heavy concurrency).
//   - Zero-Copy Paged KV Radix Prefix Sharing (and instant D2D DFlash KV prefix sharing / same-slot LCP reuse).
//   - 100% Lossless Batched DFlash-2 (`T = 0.0` exact greedy & `T > 0` SpecInfer Theorem 3.1 rejection sampling),
//     plus full single-slot fast path preserving peak `C = 1` CUDA-Graph performance when `max_slots == 1`.
//   - Immediate client disconnect cancellation (checked while queued, before every prefill chunk, and every decode step).
//   - Exact GPU-side `logprobs` / `top_logprobs` (`0..20`), Grammar-Guided JSON Schema per slot, and serialized
//     `POST /v1/embeddings` execution with live `/slots` & `/metrics` telemetry snapshots.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace axd::spec {

// Pure host-testable per-slot KV advance & block-demand calculators for `step_batched_decode()`.
// Guarantees paged-KV headroom checks never overestimate speculative block demand by raw
// `total_row_budget / eff_C` (e.g. 256 rows = 16 blocks for a single slot with `max_tokens=8`).
struct PagedDecodeSlotBudget {
  int cur_len = 0;
  int max_ctx = 0;
  int rem_gen = 1;
  int req_window_size = 1;
  bool c1_ddtree_eligible = false;
};

inline int compute_paged_decode_step_advance(bool run_dflash,
                                             const PagedDecodeSlotBudget& sb,
                                             int df_block_cap,
                                             int max_spec_window,
                                             int max_b_per_slot) noexcept {
  if (!run_dflash) return 1;
  const int gen_cap = std::max(1, sb.c1_ddtree_eligible ? (sb.rem_gen + 1) : sb.rem_gen);
  const int rem_ctx = sb.max_ctx - sb.cur_len - 1;
  const int ctx_cap = std::max(1, rem_ctx);
  const int win_cap = std::max(1, sb.req_window_size);
  const int spec_cap = std::max(1, max_spec_window);
  const int slot_cap = std::max(1, max_b_per_slot);
  int adv = std::min({win_cap, spec_cap, slot_cap, gen_cap, ctx_cap});
  if (!sb.c1_ddtree_eligible && df_block_cap > 0) {
    adv = std::min(adv, df_block_cap);
  }
  return std::max(1, adv);
}

inline int compute_paged_decode_new_blocks(int cur_len, int step_adv, int kv_block_size = 16) noexcept {
  if (step_adv <= 0 || kv_block_size <= 0) return 0;
  const int cur_blks = (cur_len > 0) ? ((cur_len + kv_block_size - 1) / kv_block_size) : 0;
  const int next_len = std::max(0, cur_len) + step_adv;
  const int next_blks = (next_len > 0) ? ((next_len + kv_block_size - 1) / kv_block_size) : 0;
  return std::max(0, next_blks - cur_blks);
}

// Pure host-testable Paged KV admission-control policy (`admit_pending_jobs`).
// Keeps excess long-context requests safely queued instead of over-admitting slots past physical
// Paged KV capacity and triggering mid-flight HTTP 503 KV preemptions.
inline int paged_kv_unallocated_blocks(int target_len,
                                       int allocated_blocks,
                                       int kv_block_size = 16) noexcept {
  if (target_len <= 0 || kv_block_size <= 0) return 0;
  const int need_blks = (target_len + kv_block_size - 1) / kv_block_size;
  return std::max(0, need_blks - std::max(0, allocated_blocks));
}

inline int paged_kv_decode_reserve_blocks(int rem_gen_tokens,
                                          int pool_total_blocks,
                                          int kv_block_size = 16) noexcept {
  if (rem_gen_tokens <= 0 || kv_block_size <= 0) return 0;
  const int rem_blks = (rem_gen_tokens + kv_block_size - 1) / kv_block_size;
  const int cap_blks = (pool_total_blocks >= 4096) ? 192 : 32;
  return std::min(rem_blks, cap_blks);
}

inline bool paged_kv_admission_allows(int active_slots,
                                      int avail_blocks,
                                      int active_pending_blocks,
                                      int cand_prompt_blocks,
                                      int cand_decode_reserve_blocks) noexcept {
  if (active_slots <= 0) return true;  // Never starve the head request when the GPU is idle.
  const int64_t needed = static_cast<int64_t>(std::max(0, active_pending_blocks)) +
                         static_cast<int64_t>(std::max(1, cand_prompt_blocks)) +
                         static_cast<int64_t>(std::max(0, cand_decode_reserve_blocks));
  return needed <= static_cast<int64_t>(avail_blocks);
}

}  // namespace axd::spec

#if defined(AXD_HAVE_CUDA)

#include "engine/hybrid_engine.h"
#include "spec/batch_cohort_policy.h"
#include "spec/dflash_drafter.h"
#include "spec/dflash_policy.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"

namespace axd::spec {

// Typed error raised/recorded when the dynamic Paged KV block pool cannot satisfy a step and a single
// victim slot is preempted (mapped to HTTP 503 so other active slots finish cleanly).
struct KvPoolExhaustedError : std::runtime_error {
  int victim_slot = -1;
  explicit KvPoolExhaustedError(std::string msg, int slot = -1)
      : std::runtime_error(std::move(msg)), victim_slot(slot) {}
};

struct TokenLogprobInfo {
  int32_t token_id = 0;
  float logprob = 0.0f;
  std::vector<engine::TopLogprobItem> top_logprobs;
};

struct BatchRequest {
  std::vector<int32_t> prompt_tokens;
  int max_new_tokens = 256;
  int32_t eos_id = -1;
  SpecConfig cfg{};
  bool want_logprobs = false;
  int top_logprobs = 0;         // 0..20
  bool allow_prefix_cache = true;
  // Optional callback invoked immediately when the request is admitted and prefix reuse is known (before prefill).
  std::function<void(int prompt_tokens, int reused_prefix_tokens)> on_admit;
  // Optional streaming callback invoked for every emitted non-EOS token. Return false to stop early.
  std::function<bool(int32_t tok_id, const TokenLogprobInfo* lp)> on_token;
  // Optional client-disconnect / cancellation probe (checked in queue, prefill chunks, and decode steps).
  std::function<bool()> is_cancelled;
};

struct BatchJobResult {
  SpecResult spec{};
  std::vector<TokenLogprobInfo> logprobs;  // 1:1 with emitted non-EOS tokens when want_logprobs == true
  bool cancelled = false;
  int http_status = 0;  // 0 = default, 503 = server_overloaded / kv_pool_exhausted
  std::string error;
};

struct EmbeddingRequest {
  std::vector<int32_t> tokens;
  bool mean_pool = false;
  bool l2_normalize = true;
  std::function<bool()> is_cancelled;
};

struct EmbeddingResult {
  std::vector<float> embedding;
  int prompt_tokens = 0;
  double elapsed_ms = 0.0;
  bool cancelled = false;
  std::string error;
};

struct SlotSnapshot {
  int slot_id = 0;
  bool active = false;
  std::string state;  // "idle", "prefilling", "decoding"
  uint64_t request_id = 0;
  int prompt_tokens = 0;
  int prefilled_tokens = 0;
  int reused_prefix_tokens = 0;
  int generated_tokens = 0;
  int max_new_tokens = 0;
  int kv_len = 0;
};

struct SchedulerMetrics {
  int max_slots = 1;
  int active_slots = 0;
  int prefilling_slots = 0;
  int decoding_slots = 0;
  int queued_requests = 0;
  int queued_embeddings = 0;
  bool uses_paged_kv = false;
  bool uses_fp4_kv = false;
  bool uses_int8_kv = false;
  int kv_xq_bits = 0;
  bool has_dflash = false;
  engine::PagedKvStats paged_kv{};
  uint64_t requests_total = 0;
  uint64_t requests_completed = 0;
  uint64_t requests_cancelled = 0;
  uint64_t requests_failed = 0;
  uint64_t prompt_tokens_total = 0;
  uint64_t cached_prefix_tokens_total = 0;
  uint64_t generated_tokens_total = 0;
  uint64_t decode_steps_total = 0;
  uint64_t batch_slot_steps_total = 0;
  uint64_t spec_rounds_total = 0;
  uint64_t spec_accepted_total = 0;
  uint64_t embeddings_total = 0;
  double avg_batch_size() const {
    return decode_steps_total > 0 ? (static_cast<double>(batch_slot_steps_total) / decode_steps_total) : 0.0;
  }
  double avg_accept_len() const {
    return spec_rounds_total > 0 ? (static_cast<double>(spec_accepted_total) / spec_rounds_total) : 1.0;
  }
};

class BatchJobHandle {
 public:
  BatchJobResult wait();
  bool wait_for(int timeout_ms, BatchJobResult& out);
  bool is_done() const;
  uint64_t request_id() const { return request_id_; }

 private:
  friend class ContinuousBatchScheduler;
  explicit BatchJobHandle(uint64_t id) : request_id_(id) {}
  void finish(BatchJobResult res);

  uint64_t request_id_ = 0;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool done_ = false;
  BatchJobResult result_;
};

class EmbeddingJobHandle {
 public:
  EmbeddingResult wait();
  bool is_done() const;

 private:
  friend class ContinuousBatchScheduler;
  void finish(EmbeddingResult res);

  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool done_ = false;
  EmbeddingResult result_;
};

class ContinuousBatchScheduler {
 public:
  ContinuousBatchScheduler(engine::HybridDenseEngine& target,
                           engine::HybridDenseEngine* companion_drafter,
                           DFlashDrafter* dflash_drafter,
                           int prefill_chunk_size = 0,
                           size_t max_pending_jobs = 0,
                           int auto_verify_rows = 0);
  ~ContinuousBatchScheduler();

  ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
  ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

  // Non-blocking submission (enables concurrent `n > 1`, multi-prompt arrays, and multi-client benchmarking).
  std::shared_ptr<BatchJobHandle> submit(BatchRequest req);
  // Atomic multi-request batch submission (zero worker-wakeup stagger race for bursts & `bench-serve`!).
  std::vector<std::shared_ptr<BatchJobHandle>> submit_batch(std::vector<BatchRequest> reqs);
  // Blocking convenience wrapper around `submit(...)->wait()`.
  BatchJobResult run(BatchRequest req);

  // Non-blocking / blocking embedding extraction serialized safely on the GPU worker thread.
  std::shared_ptr<EmbeddingJobHandle> submit_embedding(EmbeddingRequest req);
  EmbeddingResult run_embedding(EmbeddingRequest req);

  // Live observability snapshots for `GET /slots` and `GET /metrics`.
  std::vector<SlotSnapshot> snapshot_slots() const;
  SchedulerMetrics snapshot_metrics() const;
  const std::vector<int>& vram_graph_buckets() const noexcept { return vram_graph_buckets_; }

  // Fatal worker error propagation so `/health` immediately reports 503 after an unrecoverable worker crash.
  bool has_fatal_error() const;
  std::string fatal_error() const;

  // Stops the worker thread cleanly (called automatically by destructor).
  void stop();

 private:
  struct PendingJob {
    uint64_t req_id = 0;
    BatchRequest req;
    std::shared_ptr<BatchJobHandle> handle;
  };

  struct PendingEmbedding {
    EmbeddingRequest req;
    std::shared_ptr<EmbeddingJobHandle> handle;
  };

  enum class SlotPhase : uint8_t { Idle = 0, Prefilling = 1, Decoding = 2 };

  struct ActiveSlot {
    int slot_id = 0;
    SlotPhase phase = SlotPhase::Idle;
    uint64_t req_id = 0;
    BatchRequest req;
    std::shared_ptr<BatchJobHandle> handle;
    BatchJobResult res;

    // Prompt & prefill progress
    int prefill_cursor = 0;
    int reused_prefix = 0;
    bool cacheable = true;
    std::vector<int32_t> committed_tokens;  // Exact tokens committed in target (+ DFlash) KV cache

    // Decode state
    int32_t pending_root = 0;
    int generated_count = 0;
    std::mt19937_64 rng{42};
    std::unordered_map<int32_t, int> gen_counts;
    std::unordered_set<int32_t> seen_all;
    JsonGrammarState grammar_state;
    bool has_grammar = false;
    std::chrono::steady_clock::time_point gen_t0;
    bool gen_started = false;
    // C=1 DDTree + TALON + Suffix UMiss rescue state (seamlessly active whenever 1 slot decodes!)
    SuffixTreeDrafter suffix_drafter;
    int32_t prev_root_tok = -1;
    double ema_pred_p0 = 0.78;
    double ema_true_hit0 = 0.78;
    int cal_obs = 0;
  };

  void worker_loop();
  void run_single_slot_fast(PendingJob& job);
  void admit_pending_jobs(bool hold_slot0_for_embedding);
  void process_embeddings_if_ready();
  bool step_one_prefill_chunk();
  bool step_batched_prefill();
  bool step_batched_decode();
  void ensure_dflash_ingest_synced();
  void maybe_print_batch_profile();
  void finish_slot(ActiveSlot& slot, bool cancelled, const std::string& error_msg = "", int http_status = 0);
  int pick_paged_kv_preemption_victim(const std::vector<int>& preferred_sids = {}) const;
  bool ensure_paged_kv_headroom_or_preempt(int needed_new_blocks, const std::vector<int>& preferred_sids = {});
  bool preempt_single_victim_on_kv_exhaustion(const std::string& reason, const std::vector<int>& preferred_sids = {});
  void handle_kv_invalidated(const std::string& error_msg);
  void publish_snapshots();

  bool is_stop_token(const BatchRequest& req, int32_t tok) const;
  bool slot_has_stop_tokens(const BatchRequest& req) const;
  bool slot_needs_min_tokens_mask(const ActiveSlot& slot, int pending_extra_toks = 0) const;
  bool req_has_logit_modifiers(const SpecConfig& cfg) const;
  int32_t sample_from_gpu_row(int row, ActiveSlot& slot, TokenLogprobInfo* lp_out);
  int32_t sample_from_host_logits(float* logits, ActiveSlot& slot,
                                  std::span<const int32_t> extra_path_toks,
                                  TokenLogprobInfo* lp_out);

  engine::HybridDenseEngine& target_;
  engine::HybridDenseEngine* companion_drafter_ = nullptr;
  DFlashDrafter* dflash_drafter_ = nullptr;
  int prefill_chunk_size_ = engine::kPrefillChunkSize;
  int max_slots_ = 1;
  size_t max_pending_jobs_ = 1024;
  bool use_dflash_batched_ = false;
  dflash2::AdaptiveDraftKController adaptive_k_{};
  bool mixed_k_cohorts_enabled_ = true;
  int auto_verify_rows_ = 0;
  std::vector<int> vram_graph_buckets_;

  // Worker-owned per-slot state & persistent prefix history
  struct MmSpanSig {
    int token_offset = 0;
    int num_tokens = 0;
    uint64_t content_hash = 0;
    bool operator==(const MmSpanSig&) const = default;
  };
  std::vector<ActiveSlot> slots_;
  std::vector<std::vector<int32_t>> slot_last_tokens_;
  std::vector<bool> slot_last_had_mm_;
  std::vector<std::vector<MmSpanSig>> slot_last_mm_sigs_;
  int active_tap_slot_ = 0;
  int prefill_rr_cursor_ = 0;
  int decode_rr_cursor_ = 0;
  bool dflash_ingest_pending_ = false;
  bool last_decode_was_multi_slot_ = false;
  bool c1_ewma_init_ = false;
  double c1_bucket_prior_[6] = {22.0, 22.0, 22.3, 22.8, 23.6, 24.3};
  double c1_bucket_ms_[6] = {22.0, 22.0, 22.3, 22.8, 23.6, 24.3};
  uint32_t c1_bucket_cnt_[6] = {0, 0, 0, 0, 0, 0};
  DFlashDdTreeCandidates c1_ddtree_buf_{};
  bool batch_prof_enabled_ = false;
  uint64_t prof_pf_calls_ = 0;
  uint64_t prof_pf_toks_ = 0;
  double prof_pf_ms_ = 0.0;
  uint64_t prof_dec_rounds_ = 0;
  uint64_t prof_dec_slots_sum_ = 0;
  uint64_t prof_dec_m_sum_ = 0;
  double prof_draft_ms_ = 0.0;
  double prof_target_ms_ = 0.0;
  double prof_commit_ms_ = 0.0;
  double prof_tap_ms_ = 0.0;
  std::vector<float> host_logits_buf_;

  // Thread synchronization & queues
  mutable std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::deque<PendingJob> pending_jobs_;
  std::deque<PendingEmbedding> pending_embeddings_;
  uint64_t next_req_id_ = 1;
  bool stop_ = false;
  std::atomic<bool> fatal_failed_{false};
  std::string fatal_error_msg_;
  std::shared_ptr<BatchJobHandle> active_fast_handle_;
  std::shared_ptr<EmbeddingJobHandle> active_emb_handle_;
  std::mutex join_mu_;

  // Snapshot telemetry protected by snap_mu_
  mutable std::mutex snap_mu_;
  std::vector<SlotSnapshot> cached_slots_;
  SchedulerMetrics metrics_;

  std::thread worker_;
};

}  // namespace axd::spec

#endif  // AXD_HAVE_CUDA
