#pragma once
// Wave 3B (Pillar 5D) — Continuous Batching + Mixed-K Micro-Cohort + PagedKV COW Scheduler
// ported across the Dense Fleet (`voltaxceed-dense` & `blackwellxceed-dense`) for full parity
// with `amperexceed-dense/src/spec/batch_scheduler.cpp`.
//
// Pure C++20 header/impl with zero CUDA runtime dependency so both host-only CI builds and CUDA
// engines drive identical slot admission, Zero-Copy COW prefix sharing, per-slot AdaptiveDraftK,
// mixed prose/code micro-cohort partitioning, and VRAM-aware CUDA graph bucket selection.

#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <vector>

#include "engine/paged_kv.h"
#include "spec/batch_cohort_policy.h"
#include "spec/dflash_policy.h"

namespace axd::spec {

struct BatchSlotRequest {
  uint64_t request_id = 0;
  std::vector<int32_t> prompt_tokens;
  std::vector<uint64_t> block_mm_tags;
  int max_new_tokens = 256;
  int window_size = 16;
  bool prose_hint = false;
  bool has_grammar = false;
  bool allow_prefix_cache = true;
};

struct BatchStepCohortPlan {
  int block_b = 16;                 // Uniform draft block size B = K + 1 for this micro-cohort
  int graph_bucket_r = 16;          // Selected VRAM-aware CUDA graph row bucket >= sum(rows) (0 = eager fallback)
  bool use_cuda_graph = true;       // False when total rows exceed largest registered graph bucket
  std::vector<int> slot_ids;        // Active slot IDs in this cohort
  std::vector<int> verify_sizes;    // Per-slot verify window length in [1, block_b]
};

struct BatchSchedulerConfig {
  int max_slots = 16;
  int max_context = 8192;
  int total_phys_blocks = 1024;
  int n_global_layers = 10;
  bool collapse_2d_bt = true;
  int max_graph_rows = 128;
  int max_backend_rows = 32;  // Engine speculative batch row ceiling (`engine::kMaxSpecWindow = 32`)
  uint64_t free_vram_bytes = 4ull * 1024ull * 1024ull * 1024ull;
  bool enable_mixed_k_cohorts = true;
  int min_cohort_spread = 4;
  dflash2::AdaptiveDraftKConfig adaptive_k{};
};

struct BatchSchedulerStats {
  int max_slots = 0;
  int active_slots = 0;
  int queued_requests = 0;
  uint64_t admitted_total = 0;
  uint64_t completed_total = 0;
  uint64_t rejected_total = 0;
  uint64_t prefix_reused_tokens = 0;
  uint64_t cohort_dispatches = 0;
  uint64_t split_cohort_steps = 0;
  engine::PagedKvPoolStats kv_stats{};
};

class ContinuousBatchSchedulerCore {
 public:
  explicit ContinuousBatchSchedulerCore(const BatchSchedulerConfig& cfg = {});

  void reset(const BatchSchedulerConfig& cfg);

  uint64_t enqueue(BatchSlotRequest req);

  // Admits queued requests into free slots with Zero-Copy COW prefix matching via PagedKvPool.
  // Returns the number of newly admitted slots.
  int admit_pending();

  // Plans the next decode step across all active slots, partitioning divergent prose/code slots
  // into <= 2 micro-cohorts and snapping each cohort's total rows to the VRAM-aware graph buckets.
  std::vector<BatchStepCohortPlan> plan_decode_cohorts();

  // Records committed tokens for `slot_id` (updating PagedKvPool prefix blocks + AdaptiveDraftK EMA).
  // Automatically retires slots reaching `max_new_tokens` or `hit_stop == true`.
  void commit_slot_step(int slot_id,
                        std::span<const int32_t> newly_committed_tokens,
                        int accepted_tokens,
                        bool prose_now,
                        bool hit_stop = false);

  void release_slot(int slot_id);

  int select_graph_bucket(int total_rows) const noexcept;
  const std::vector<int>& graph_buckets() const noexcept { return graph_buckets_; }
  engine::PagedKvPool& kv_pool() noexcept { return kv_pool_; }
  const engine::PagedKvPool& kv_pool() const noexcept { return kv_pool_; }
  const dflash2::AdaptiveDraftKController& adaptive_k() const noexcept { return adaptive_k_; }
  BatchSchedulerStats stats() const;

 private:
  struct SlotEntry {
    int slot_id = 0;
    bool active = false;
    BatchSlotRequest req{};
    int reused_prefix = 0;
    int generated = 0;
    int seq_len = 0;
  };

  BatchSchedulerConfig cfg_{};
  engine::PagedKvPool kv_pool_{};
  dflash2::AdaptiveDraftKController adaptive_k_{};
  std::vector<int> graph_buckets_;
  std::vector<SlotEntry> slots_;
  std::deque<BatchSlotRequest> queue_;
  uint64_t next_req_id_ = 1;
  uint64_t admitted_total_ = 0;
  uint64_t completed_total_ = 0;
  uint64_t rejected_total_ = 0;
  uint64_t prefix_reused_tokens_ = 0;
  uint64_t cohort_dispatches_ = 0;
  uint64_t split_cohort_steps_ = 0;
};

}  // namespace axd::spec
