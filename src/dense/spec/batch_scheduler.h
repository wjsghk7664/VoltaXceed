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
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/hybrid_engine.h"
#include "spec/batch_cohort_policy.h"
#include "spec/dflash_drafter.h"
#include "spec/dflash_policy.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"

namespace axd::spec {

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
  // Optional streaming callback invoked for every emitted non-EOS token. Return false to stop early.
  std::function<bool(int32_t tok_id, const TokenLogprobInfo* lp)> on_token;
  // Optional client-disconnect / cancellation probe (checked in queue, prefill chunks, and decode steps).
  std::function<bool()> is_cancelled;
};

struct BatchJobResult {
  SpecResult spec{};
  std::vector<TokenLogprobInfo> logprobs;  // 1:1 with emitted non-EOS tokens when want_logprobs == true
  bool cancelled = false;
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
                           int prefill_chunk_size = engine::kPrefillChunkSize);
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
  void finish_slot(ActiveSlot& slot, bool cancelled, const std::string& error_msg = "");
  void handle_kv_invalidated(const std::string& error_msg);
  void publish_snapshots();

  bool is_stop_token(const BatchRequest& req, int32_t tok) const;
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
  bool use_dflash_batched_ = false;
  dflash2::AdaptiveDraftKController adaptive_k_{};
  bool mixed_k_cohorts_enabled_ = true;
  std::vector<int> vram_graph_buckets_;

  // Worker-owned per-slot state & persistent prefix history
  std::vector<ActiveSlot> slots_;
  std::vector<std::vector<int32_t>> slot_last_tokens_;
  std::vector<bool> slot_last_had_mm_;
  int active_tap_slot_ = 0;
  int prefill_rr_cursor_ = 0;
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
