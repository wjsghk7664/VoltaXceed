#include "spec/batch_scheduler_core.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace axd::spec {

namespace {

inline int blocks_for_tokens(int n_tokens) noexcept {
  return (n_tokens <= 0) ? 0 : ((n_tokens + engine::kKvPageSize - 1) / engine::kKvPageSize);
}

}  // namespace

ContinuousBatchSchedulerCore::ContinuousBatchSchedulerCore(const BatchSchedulerConfig& cfg) {
  reset(cfg);
}

void ContinuousBatchSchedulerCore::reset(const BatchSchedulerConfig& cfg) {
  cfg_ = cfg;
  cfg_.max_slots = std::clamp(cfg_.max_slots, 1, dflash2::kMaxBatchReqs);
  cfg_.max_context = std::max(engine::kKvPageSize, cfg_.max_context);
  kv_pool_.init(cfg_.max_slots, cfg_.max_context, cfg_.total_phys_blocks,
                cfg_.n_global_layers, cfg_.collapse_2d_bt);
  adaptive_k_.configure(cfg_.adaptive_k);
  const int eff_max_graph_rows =
      (cfg_.max_backend_rows > 0) ? std::min(cfg_.max_graph_rows, cfg_.max_backend_rows) : cfg_.max_graph_rows;
  graph_buckets_ = build_vram_aware_graph_buckets(
      eff_max_graph_rows, cfg_.max_slots, cfg_.free_vram_bytes,
      /*pow2_above_16=*/false, /*include_r3=*/false, /*include_r5=*/true);

  slots_.assign(static_cast<size_t>(cfg_.max_slots), SlotEntry{});
  for (int i = 0; i < cfg_.max_slots; ++i) {
    slots_[static_cast<size_t>(i)].slot_id = i;
  }
  queue_.clear();
  admitted_total_ = 0;
  completed_total_ = 0;
  rejected_total_ = 0;
  prefix_reused_tokens_ = 0;
  cohort_dispatches_ = 0;
  split_cohort_steps_ = 0;
}

uint64_t ContinuousBatchSchedulerCore::enqueue(BatchSlotRequest req) {
  const int prompt_len = static_cast<int>(req.prompt_tokens.size());
  const int64_t max_final_64 =
      std::min<int64_t>(cfg_.max_context,
                        static_cast<int64_t>(prompt_len) + std::max<int64_t>(0, req.max_new_tokens));
  const int max_final = static_cast<int>(max_final_64);
  const int need_total_blocks = blocks_for_tokens(max_final);
  if (prompt_len <= 0 || prompt_len > cfg_.max_context ||
      need_total_blocks > kv_pool_.total_phys_blocks()) {
    ++rejected_total_;
    return 0;
  }
  if (req.request_id == 0) req.request_id = next_req_id_++;
  const uint64_t id = req.request_id;
  queue_.push_back(std::move(req));
  return id;
}

int ContinuousBatchSchedulerCore::admit_pending() {
  int admitted = 0;
  while (!queue_.empty()) {
    int free_sid = -1;
    for (int i = 0; i < cfg_.max_slots; ++i) {
      if (!slots_[static_cast<size_t>(i)].active) {
        free_sid = i;
        break;
      }
    }
    if (free_sid < 0) break;

    BatchSlotRequest req = std::move(queue_.front());
    const int prompt_len = static_cast<int>(req.prompt_tokens.size());
    const int64_t cand_max_final_64 =
        std::min<int64_t>(cfg_.max_context,
                          static_cast<int64_t>(prompt_len) + std::max<int64_t>(0, req.max_new_tokens));
    const int cand_max_final = static_cast<int>(cand_max_final_64);
    const int cand_total_blocks = blocks_for_tokens(cand_max_final);
    if (prompt_len <= 0 || prompt_len > cfg_.max_context ||
        cand_total_blocks > kv_pool_.total_phys_blocks()) {
      queue_.pop_front();
      ++rejected_total_;
      continue;
    }

    std::vector<int32_t> matched_pages;
    int reused = 0;
    if (req.allow_prefix_cache && !req.prompt_tokens.empty()) {
      reused = kv_pool_.match_shared_prefix(req.prompt_tokens, req.block_mm_tags, matched_pages);
    }

    // Deduct unique refcount==0 cached prefix pages that attaching `matched_pages` will pin (P1-9).
    int pinned_from_cache = 0;
    if (!matched_pages.empty()) {
      std::vector<int32_t> uniq_matched(matched_pages.begin(), matched_pages.end());
      std::sort(uniq_matched.begin(), uniq_matched.end());
      uniq_matched.erase(std::unique(uniq_matched.begin(), uniq_matched.end()), uniq_matched.end());
      for (int32_t pb : uniq_matched) {
        if (kv_pool_.page_refcount(pb) == 0) ++pinned_from_cache;
      }
    }

    // Reserve full remaining worst-case generation blocks (INCLUDING any CoW clones required for
    // shared/retained trailing partial pages via `additional_blocks_needed_for_write`) for every
    // active slot + incoming candidate so multi-step decode can ALWAYS complete without exhaustion!
    int active_full_reserve = 0;
    for (const auto& s : slots_) {
      if (!s.active) continue;
      const int64_t rem_gen_64 = std::max<int64_t>(0, static_cast<int64_t>(s.req.max_new_tokens) - s.generated);
      const int64_t max_final_64 = std::min<int64_t>(cfg_.max_context, static_cast<int64_t>(s.seq_len) + rem_gen_64);
      const int rem_to_final = static_cast<int>(std::max<int64_t>(0, max_final_64 - s.seq_len));
      active_full_reserve += kv_pool_.additional_blocks_needed_for_write(s.slot_id, s.seq_len, rem_to_final);
    }

    const int rem_prompt = std::max(0, prompt_len - reused);
    const int cand_need_new_and_gen = std::max(0, cand_total_blocks - static_cast<int>(matched_pages.size()));
    const int avail_after_pin = kv_pool_.available_blocks() - pinned_from_cache;
    if (avail_after_pin < active_full_reserve + cand_need_new_and_gen) {
      queue_.front() = std::move(req);
      break;
    }

    // Atomically attach prefix + allocate prompt blocks BEFORE popping from queue or activating slot.
    try {
      if (!matched_pages.empty()) {
        kv_pool_.attach_prefix_blocks(free_sid, matched_pages,
                                      std::span<const int32_t>(req.prompt_tokens).subspan(0, static_cast<size_t>(reused)),
                                      req.block_mm_tags);
      } else {
        kv_pool_.release_slot(free_sid);
      }
      std::vector<std::pair<int32_t, int32_t>> cow_copies;
      if (rem_prompt > 0) {
        kv_pool_.prepare_write_range(free_sid, reused, rem_prompt, cow_copies);
        kv_pool_.commit_tokens(free_sid, reused,
                               std::span<const int32_t>(req.prompt_tokens).subspan(static_cast<size_t>(reused)),
                               req.block_mm_tags);
      }
    } catch (...) {
      kv_pool_.release_slot(free_sid);
      queue_.front() = std::move(req);
      break;
    }

    queue_.pop_front();
    auto& st = slots_[static_cast<size_t>(free_sid)];
    st = SlotEntry{};
    st.slot_id = free_sid;
    st.active = true;
    st.reused_prefix = reused;
    st.seq_len = prompt_len;
    adaptive_k_.reset_slot(free_sid);
    adaptive_k_.note_slot_context(free_sid, req.prose_hint, req.has_grammar);
    st.req = std::move(req);
    ++admitted;
    ++admitted_total_;
    prefix_reused_tokens_ += static_cast<uint64_t>(reused);
  }
  return admitted;
}

int ContinuousBatchSchedulerCore::select_graph_bucket(int total_rows) const noexcept {
  if (total_rows <= 0) return 0;
  for (int b : graph_buckets_) {
    if (b >= total_rows) return b;
  }
  return 0;  // Exceeds largest registered graph bucket -> explicit eager fallback (never emit unregistered bucket)
}

std::vector<BatchStepCohortPlan> ContinuousBatchSchedulerCore::plan_decode_cohorts() {
  // Enforce backend & graph row ceiling BEFORE per-slot budgeting so even a single active slot
  // can NEVER exceed `max_backend_rows` (even in eager fallback).
  int max_cohort_rows = (cfg_.max_graph_rows > 0) ? cfg_.max_graph_rows : 128;
  if (cfg_.max_backend_rows > 0) {
    max_cohort_rows = std::min(max_cohort_rows, cfg_.max_backend_rows);
  }
  if (!graph_buckets_.empty()) {
    max_cohort_rows = std::min(max_cohort_rows, graph_buckets_.back());
  }
  max_cohort_rows = std::max(1, max_cohort_rows);
  const int slot_row_cap = std::min(16, max_cohort_rows);

  // Pass 1: release ALL slots that have already reached `max_new_tokens` or `max_context`
  // BEFORE snapshotting `available_blocks()`, so pages freed by finished slots are immediately
  // usable by remaining slots regardless of slot ordering!
  for (int sid = 0; sid < cfg_.max_slots; ++sid) {
    auto& st = slots_[static_cast<size_t>(sid)];
    if (!st.active) continue;
    const int64_t rem_gen_64 = static_cast<int64_t>(st.req.max_new_tokens) - st.generated;
    const int rem_ctx = cfg_.max_context - st.seq_len;
    if (rem_gen_64 <= 0 || rem_ctx <= 0) {
      release_slot(sid);
      ++completed_total_;
    }
  }

  std::vector<SlotDraftBudget> budgets;
  budgets.reserve(static_cast<size_t>(cfg_.max_slots));
  std::vector<int> slot_eff_b(static_cast<size_t>(cfg_.max_slots), 0);
  int avail_blocks_budget = kv_pool_.available_blocks();
  bool has_blocked_active = false;

  // Pass 2: compute per-slot write budgets against the post-release available block pool.
  for (int sid = 0; sid < cfg_.max_slots; ++sid) {
    auto& st = slots_[static_cast<size_t>(sid)];
    if (!st.active) continue;
    const int64_t rem_gen_64 = static_cast<int64_t>(st.req.max_new_tokens) - st.generated;
    const int rem_ctx = cfg_.max_context - st.seq_len;
    const int rem_gen = static_cast<int>(std::min<int64_t>(rem_gen_64, rem_ctx));
    const int want_b = adaptive_k_.target_B(st.slot_id, st.req.prose_hint, st.req.has_grammar);
    int eff_b = std::clamp(std::min({want_b, std::max(1, st.req.window_size), rem_gen, rem_ctx}), 1, slot_row_cap);
    // Belt-and-suspenders runtime KV block budget check: never schedule more write rows than fit in
    // available physical pages on this step!
    int need_blks = kv_pool_.additional_blocks_needed_for_write(sid, st.seq_len, eff_b);
    while (eff_b > 0 && need_blks > avail_blocks_budget) {
      --eff_b;
      need_blks = (eff_b > 0) ? kv_pool_.additional_blocks_needed_for_write(sid, st.seq_len, eff_b) : 0;
    }
    if (eff_b <= 0) {
      has_blocked_active = true;
      continue;
    }
    avail_blocks_budget -= need_blks;
    slot_eff_b[static_cast<size_t>(sid)] = eff_b;
    budgets.push_back(SlotDraftBudget{st.slot_id, eff_b});
  }
  if (budgets.empty()) {
    if (has_blocked_active) {
      throw std::runtime_error(
          "ContinuousBatchSchedulerCore::plan_decode_cohorts: physical KV pool exhausted "
          "(retained/shared pages leave insufficient blocks for any active slot to make progress)");
    }
    return {};
  }

  const auto cohorts = partition_mixed_k_cohorts(budgets, cfg_.enable_mixed_k_cohorts, cfg_.min_cohort_spread);

  std::vector<BatchStepCohortPlan> plans;
  plans.reserve(cohorts.size());
  for (const auto& c : cohorts) {
    const int capped_block_b = std::clamp(c.block_b, 1, slot_row_cap);
    BatchStepCohortPlan cur{};
    cur.block_b = capped_block_b;
    int sub_rows = 0;

    auto flush_cur = [&]() {
      if (cur.slot_ids.empty()) return;
      cur.graph_bucket_r = select_graph_bucket(sub_rows);
      cur.use_cuda_graph = (cur.graph_bucket_r > 0);
      plans.push_back(std::move(cur));
      ++cohort_dispatches_;
      cur = BatchStepCohortPlan{};
      cur.block_b = capped_block_b;
      sub_rows = 0;
    };

    for (int sid : c.slot_indices) {
      const int vsz = std::clamp(std::min(capped_block_b, slot_eff_b[static_cast<size_t>(sid)]), 1, slot_row_cap);
      if (!cur.slot_ids.empty() && sub_rows + vsz > max_cohort_rows) {
        flush_cur();
      }
      cur.slot_ids.push_back(sid);
      cur.verify_sizes.push_back(vsz);
      adaptive_k_.note_draft_emitted(sid, std::max(0, vsz - 1), vsz);
      sub_rows += vsz;
    }
    flush_cur();
  }
  if (plans.size() > 1) ++split_cohort_steps_;
  return plans;
}

void ContinuousBatchSchedulerCore::commit_slot_step(int slot_id,
                                                    std::span<const int32_t> newly_committed_tokens,
                                                    int accepted_tokens,
                                                    bool prose_now,
                                                    bool hit_stop) {
  if (slot_id < 0 || slot_id >= cfg_.max_slots) return;
  auto& st = slots_[static_cast<size_t>(slot_id)];
  if (!st.active) return;

  if (!newly_committed_tokens.empty()) {
    std::vector<std::pair<int32_t, int32_t>> cow_copies;
    kv_pool_.prepare_write_range(slot_id, st.seq_len, static_cast<int>(newly_committed_tokens.size()), cow_copies);
    kv_pool_.commit_tokens(slot_id, st.seq_len, newly_committed_tokens);
    st.seq_len += static_cast<int>(newly_committed_tokens.size());
  }
  const int acc = std::max(1, accepted_tokens);
  st.generated += acc;
  st.req.prose_hint = prose_now;
  (void)adaptive_k_.observe_commit(slot_id, acc, prose_now, st.req.has_grammar);

  if (hit_stop || st.generated >= st.req.max_new_tokens || st.seq_len >= cfg_.max_context) {
    release_slot(slot_id);
    ++completed_total_;
  }
}

void ContinuousBatchSchedulerCore::release_slot(int slot_id) {
  if (slot_id < 0 || slot_id >= cfg_.max_slots) return;
  auto& st = slots_[static_cast<size_t>(slot_id)];
  if (st.active) {
    kv_pool_.release_slot(slot_id);
    adaptive_k_.reset_slot(slot_id);
    st = SlotEntry{};
    st.slot_id = slot_id;
  }
}

BatchSchedulerStats ContinuousBatchSchedulerCore::stats() const {
  BatchSchedulerStats s{};
  s.max_slots = cfg_.max_slots;
  s.queued_requests = static_cast<int>(queue_.size());
  s.admitted_total = admitted_total_;
  s.completed_total = completed_total_;
  s.rejected_total = rejected_total_;
  s.prefix_reused_tokens = prefix_reused_tokens_;
  s.cohort_dispatches = cohort_dispatches_;
  s.split_cohort_steps = split_cohort_steps_;
  for (const auto& st : slots_) {
    if (st.active) ++s.active_slots;
  }
  s.kv_stats = kv_pool_.stats();
  return s;
}

}  // namespace axd::spec
