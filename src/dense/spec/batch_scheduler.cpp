#include "spec/batch_scheduler.h"
#include "spec/worker_lifecycle.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <utility>

#include "core/error.h"
#include "engine/engine_backend.h"

namespace axd::spec {

namespace {

void softmax_temp_host(const float* logits, int V, float temp, std::vector<float>& probs) {
  probs.resize(static_cast<size_t>(V));
  const float inv_t = 1.0f / std::max(1e-5f, temp);
  float mx = -1e38f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f) mx = std::max(mx, logits[i] * inv_t);
  }
  if (mx <= -1e30f) mx = 0.0f;
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] <= -1e30f) {
      probs[static_cast<size_t>(i)] = 0.0f;
    } else {
      const float e = std::exp(logits[i] * inv_t - mx);
      probs[static_cast<size_t>(i)] = e;
      sum += e;
    }
  }
  const float inv_s = static_cast<float>(1.0 / std::max(1e-30, sum));
  for (int i = 0; i < V; ++i) probs[static_cast<size_t>(i)] *= inv_s;
}

void softmax_sample_probs_host(const float* logits, int V, float temp,
                               float top_p, int top_k, float min_p,
                               std::vector<float>& probs) {
  if (top_p <= 0.0f) {
    probs.assign(static_cast<size_t>(V), 0.0f);
    int best = 0;
    float best_v = -1e38f;
    for (int i = 0; i < V; ++i) {
      if (logits[i] > best_v) {
        best_v = logits[i];
        best = i;
      }
    }
    if (V > 0) probs[static_cast<size_t>(best)] = 1.0f;
    return;
  }
  softmax_temp_host(logits, V, temp, probs);
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
  const bool use_top_k = (top_k > 0 && top_k < V);
  const bool use_min_p = (min_p > 0.0f && min_p <= 1.0f);
  if (!use_top_p && !use_top_k && !use_min_p) return;

  float max_p = 0.0f;
  int max_idx = 0;
  for (int i = 0; i < V; ++i) {
    if (probs[static_cast<size_t>(i)] > max_p) {
      max_p = probs[static_cast<size_t>(i)];
      max_idx = i;
    }
  }
  const float min_thresh = use_min_p ? (max_p * min_p) : 0.0f;
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(use_top_k ? static_cast<size_t>(std::min(V, std::max(top_k * 4, 256))) : 256);
  for (int i = 0; i < V; ++i) {
    const float p = probs[static_cast<size_t>(i)];
    if (p > 0.0f && (i == max_idx || p >= min_thresh)) {
      cand.emplace_back(p, i);
    }
  }
  if (cand.empty()) return;

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  };
  if (use_top_k && static_cast<int>(cand.size()) > top_k) {
    std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(), cmp);
    cand.resize(static_cast<size_t>(top_k));
  } else if (use_top_p) {
    std::sort(cand.begin(), cand.end(), cmp);
  }
  if (use_top_p) {
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += static_cast<double>(cand[i].first);
      keep = i + 1;
      if (cum >= static_cast<double>(top_p)) break;
    }
    cand.resize(std::max<size_t>(1, keep));
  }

  std::fill(probs.begin(), probs.end(), 0.0f);
  double rsum = 0.0;
  for (const auto& [p, idx] : cand) {
    probs[static_cast<size_t>(idx)] = p;
    rsum += static_cast<double>(p);
  }
  if (rsum > 1e-30) {
    const float inv_r = static_cast<float>(1.0 / rsum);
    for (const auto& [_, idx] : cand) probs[static_cast<size_t>(idx)] *= inv_r;
  } else {
    probs[static_cast<size_t>(max_idx)] = 1.0f;
  }
}

void apply_logit_modifiers_host(float* logits, int V, const SpecConfig& cfg,
                                const std::unordered_map<int32_t, int>& gen_counts,
                                const std::unordered_set<int32_t>& seen_all,
                                std::span<const int32_t> extra_path_toks) {
  for (const auto& [tid, bias] : cfg.logit_bias) {
    if (tid >= 0 && tid < V && logits[tid] > -1e30f) {
      logits[tid] += bias;
    }
  }
  const bool use_pf = (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
  const bool use_rp = (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f);
  if (!use_pf && !use_rp) return;

  if (use_pf) {
    if (extra_path_toks.empty()) {
      for (const auto& [tid, cnt] : gen_counts) {
        if (cnt > 0 && tid >= 0 && tid < V && logits[tid] > -1e30f) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(cnt));
        }
      }
    } else {
      std::unordered_map<int32_t, int> extra_cnt;
      for (int32_t t : extra_path_toks) extra_cnt[t] += 1;
      for (const auto& [tid, cnt] : gen_counts) {
        if (tid < 0 || tid >= V || logits[tid] <= -1e30f) continue;
        int total_c = cnt;
        if (auto it = extra_cnt.find(tid); it != extra_cnt.end()) {
          total_c += it->second;
          it->second = 0;
        }
        if (total_c > 0) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(total_c));
        }
      }
      for (const auto& [tid, cnt] : extra_cnt) {
        if (cnt > 0 && tid >= 0 && tid < V && logits[tid] > -1e30f) {
          logits[tid] -= (cfg.presence_penalty + cfg.frequency_penalty * static_cast<float>(cnt));
        }
      }
    }
  }
  if (use_rp) {
    const float rp = std::max(1e-4f, cfg.repetition_penalty);
    auto apply_rp_tok = [&](int32_t tid) {
      if (tid < 0 || tid >= V || logits[tid] <= -1e30f) return;
      logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
    };
    for (int32_t tid : seen_all) apply_rp_tok(tid);
    if (!extra_path_toks.empty()) {
      std::unordered_set<int32_t> extra_new;
      for (int32_t tid : extra_path_toks) {
        if (seen_all.find(tid) == seen_all.end() && extra_new.insert(tid).second) {
          apply_rp_tok(tid);
        }
      }
    }
  }
}

void mask_stop_tokens_host(float* logits, int V, const BatchRequest& req, bool has_grammar) {
  if (req.cfg.ignore_eos) return;
  auto is_stop = [&](int32_t tid) -> bool {
    if (req.eos_id >= 0 && tid == req.eos_id) return true;
    for (int32_t e : req.cfg.extra_eos_ids) {
      if (e >= 0 && tid == e) return true;
    }
    return false;
  };
  if (has_grammar) {
    bool any_non_stop_allowed = false;
    for (int i = 0; i < V; ++i) {
      if (logits[i] > -1e30f && !is_stop(i)) {
        any_non_stop_allowed = true;
        break;
      }
    }
    if (!any_non_stop_allowed) return;
  }
  if (req.eos_id >= 0 && req.eos_id < V) logits[req.eos_id] = -1e30f;
  for (int32_t eid : req.cfg.extra_eos_ids) {
    if (eid >= 0 && eid < V) logits[eid] = -1e30f;
  }
}

int32_t argmax_host(const float* logits, int V) {
  int32_t best = 0;
  float best_v = (V > 0) ? logits[0] : -1e38f;
  for (int i = 1; i < V; ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = i;
    }
  }
  return best;
}

int32_t sample_cat_host(const std::vector<float>& probs, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  int32_t last_nz = 0;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0f) last_nz = static_cast<int32_t>(i);
    r -= probs[i];
    if (r <= 0.0 && probs[i] > 0.0f) return static_cast<int32_t>(i);
  }
  return last_nz;
}

void compute_host_logprobs(const float* logits, int V, int32_t chosen_tok, int top_k, TokenLogprobInfo& out) {
  out.token_id = chosen_tok;
  out.top_logprobs.clear();
  float mx = -1e38f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > mx) mx = logits[i];
  }
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > -1e30f) sum += std::exp(static_cast<double>(logits[i] - mx));
  }
  const double lse = static_cast<double>(mx) + std::log(std::max(1e-30, sum));
  if (chosen_tok >= 0 && chosen_tok < V && logits[chosen_tok] > -1e30f) {
    out.logprob = static_cast<float>(static_cast<double>(logits[chosen_tok]) - lse);
  } else {
    out.logprob = -100.0f;
  }
  const int k = std::clamp(top_k, 0, 20);
  if (k <= 0) return;
  std::vector<std::pair<float, int32_t>> best;
  best.reserve(static_cast<size_t>(k + 1));
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (v <= -1e30f) continue;
    if (static_cast<int>(best.size()) < k) {
      best.emplace_back(v, i);
      if (static_cast<int>(best.size()) == k) {
        std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
      }
    } else if (v > best.back().first) {
      best.back() = {v, i};
      for (int j = k - 1; j > 0; --j) {
        if (best[static_cast<size_t>(j)].first > best[static_cast<size_t>(j - 1)].first) {
          std::swap(best[static_cast<size_t>(j)], best[static_cast<size_t>(j - 1)]);
        } else {
          break;
        }
      }
    }
  }
  if (static_cast<int>(best.size()) < k) {
    std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
  }
  out.top_logprobs.reserve(best.size());
  for (const auto& [v, id] : best) {
    out.top_logprobs.push_back(engine::TopLogprobItem{id, static_cast<float>(static_cast<double>(v) - lse)});
  }
}

void build_dedup_sparse_sub_local(const int32_t* sparse_ids_row, const float* sparse_probs_row,
                                  int sel_top_k, int V, engine::GpuSparseSub& sub) {
  sub.count = 0;
  if (!sparse_ids_row || !sparse_probs_row || sel_top_k <= 0) return;
  for (int j = 0; j < sel_top_k; ++j) {
    const int32_t cid = sparse_ids_row[j];
    const float qp = sparse_probs_row[j];
    if (cid < 0 || cid >= V || qp <= 0.0f) continue;
    int found = -1;
    for (int k = 0; k < sub.count; ++k) {
      if (sub.ids[k] == cid) { found = k; break; }
    }
    if (found >= 0) {
      sub.probs[found] += qp;
    } else if (sub.count < engine::GpuSparseSub::kMaxEntries) {
      sub.ids[sub.count] = cid;
      sub.probs[sub.count] = qp;
      ++sub.count;
    }
  }
}

bool subtract_sparse_q_host(std::vector<float>& p_rem,
                            const int32_t* sparse_ids_row,
                            const float* sparse_probs_row,
                            int sel_top_k,
                            int V) {
  for (int j = 0; j < sel_top_k; ++j) {
    const int32_t cid = sparse_ids_row[j];
    if (cid >= 0 && cid < V) {
      p_rem[static_cast<size_t>(cid)] -= sparse_probs_row[j];
    }
  }
  double rsum = 0.0;
  for (float& v : p_rem) {
    v = std::max(0.0f, v);
    rsum += static_cast<double>(v);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

size_t compute_lcp(std::span<const int32_t> a, std::span<const int32_t> b, size_t max_len) {
  const size_t lim = std::min({a.size(), b.size(), max_len});
  size_t k = 0;
  while (k < lim && a[k] == b[k]) ++k;
  return k;
}

bool is_kv_exhausted_message(std::string_view msg) {
  return msg.find("kv_pool_exhausted") != std::string_view::npos ||
         msg.find("KV pool exhausted") != std::string_view::npos ||
         msg.find("KV exhausted") != std::string_view::npos ||
         msg.find("paged pool exhausted") != std::string_view::npos ||
         msg.find("paged SWA exhausted") != std::string_view::npos ||
         msg.find("out of physical blocks") != std::string_view::npos;
}

int paged_blocks_for_len(int seq_len) noexcept {
  if (seq_len <= 0) return 0;
  return (seq_len + engine::kKvBlockSize - 1) / engine::kKvBlockSize;
}

}  // namespace

// ============================================================================
// BatchJobHandle / EmbeddingJobHandle
// ============================================================================

BatchJobResult BatchJobHandle::wait() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&]() { return done_; });
  return result_;
}

bool BatchJobHandle::wait_for(int timeout_ms, BatchJobResult& out) {
  std::unique_lock<std::mutex> lk(mu_);
  if (!done_) {
    cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), [&]() { return done_; });
  }
  if (!done_) return false;
  out = result_;
  return true;
}

bool BatchJobHandle::is_done() const {
  std::lock_guard<std::mutex> lk(mu_);
  return done_;
}

void BatchJobHandle::finish(BatchJobResult res) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (done_) return;
    result_ = std::move(res);
    done_ = true;
  }
  cv_.notify_all();
}

EmbeddingResult EmbeddingJobHandle::wait() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&]() { return done_; });
  return result_;
}

bool EmbeddingJobHandle::is_done() const {
  std::lock_guard<std::mutex> lk(mu_);
  return done_;
}

void EmbeddingJobHandle::finish(EmbeddingResult res) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (done_) return;
    result_ = std::move(res);
    done_ = true;
  }
  cv_.notify_all();
}

// ============================================================================
// ContinuousBatchScheduler
// ============================================================================

ContinuousBatchScheduler::ContinuousBatchScheduler(engine::HybridDenseEngine& target,
                                                   engine::HybridDenseEngine* companion_drafter,
                                                   DFlashDrafter* dflash_drafter,
                                                   int prefill_chunk_size,
                                                   size_t max_pending_jobs,
                                                   int auto_verify_rows)
    : target_(target),
      companion_drafter_(companion_drafter),
      dflash_drafter_(dflash_drafter),
      prefill_chunk_size_((prefill_chunk_size <= 0)
                              ? std::max(32, target.max_batch_tokens())
                              : std::clamp(prefill_chunk_size, 32, std::max(32, target.max_batch_tokens()))),
      max_slots_(std::max(1, target.max_slots())),
      max_pending_jobs_(max_pending_jobs > 0
                            ? max_pending_jobs
                            : std::max<size_t>(1024, static_cast<size_t>(std::max(1, target.max_slots())) * 16u)) {
  auto_verify_rows_ = auto_verify_rows;
  use_dflash_batched_ = (dflash_drafter_ != nullptr && dflash_drafter_->max_slots() >= max_slots_);
  if (const char* e = std::getenv("AXD_PROFILE_BATCH")) {
    batch_prof_enabled_ = (e[0] == '1');
  }
  {
    // B1: Dense target weight transfer is B-invariant for B <= 16, so AdaptiveDraftK defaults OFF
    // (full B=16) and is opt-in only via AXD_ADAPTIVE_DRAFT_K=1 with neutralized offload penalty.
    dflash2::AdaptiveDraftKConfig ak{};
    ak.enabled = dflash2::resolve_adaptive_draft_k_enabled(
        /*preset_default_or_lossless=*/true,
        /*require_batch_invariance=*/false,
        /*verify_mode=*/false,
        /*draft_explicitly_pinned=*/false,
        /*block_env_explicit=*/false,
        std::getenv("AXD_ADAPTIVE_DRAFT_K"));
    ak.allow_b5 = true;
    ak.max_block_size = dflash_drafter_ ? std::clamp(dflash_drafter_->block_size(), 2, 16) : 16;
    ak.weight_vram_residency = 1.0;  // B-invariant Dense weight transfer -> zero offload shrink penalty
    adaptive_k_.configure(ak);
    if (const char* mc = std::getenv("AXD_MIXED_K_COHORTS")) {
      mixed_k_cohorts_enabled_ = (mc[0] != '0');
    }
    const uint64_t free_headroom =
        (target_.split_plan().usable_vram_budget > target_.split_plan().total_vram_used_bytes)
            ? (target_.split_plan().usable_vram_budget - target_.split_plan().total_vram_used_bytes)
            : 0ull;
    vram_graph_buckets_ = build_vram_aware_graph_buckets(
        engine::kMaxBatchTokens, max_slots_, free_headroom, false, false, true);
  }

  slots_.resize(static_cast<size_t>(max_slots_));
  slot_last_tokens_.resize(static_cast<size_t>(max_slots_));
  slot_last_had_mm_.assign(static_cast<size_t>(max_slots_), false);
  slot_last_mm_sigs_.resize(static_cast<size_t>(max_slots_));
  for (int i = 0; i < max_slots_; ++i) {
    slots_[static_cast<size_t>(i)].slot_id = i;
  }

  cached_slots_.resize(static_cast<size_t>(max_slots_));
  for (int i = 0; i < max_slots_; ++i) {
    cached_slots_[static_cast<size_t>(i)].slot_id = i;
    cached_slots_[static_cast<size_t>(i)].state = "idle";
  }

  metrics_.max_slots = max_slots_;
  metrics_.uses_paged_kv = target_.uses_paged_kv();
  metrics_.uses_fp4_kv = target_.uses_fp4_kv();
  metrics_.uses_int8_kv = target_.uses_int8_kv();
  metrics_.kv_xq_bits = target_.kv_xq_bits();
  metrics_.has_dflash = (dflash_drafter_ != nullptr);

  const bool is_offload_init =
      (target_.split_plan().host_pinned_dma_bytes + target_.split_plan().host_avx2_ram_bytes) > 0;
  if (is_offload_init) {
    const double off_prior[6] = {175.0, 175.0, 178.0, 183.0, 192.0, 202.0};
    for (int bi = 0; bi < 6; ++bi) {
      c1_bucket_prior_[bi] = off_prior[bi];
      c1_bucket_ms_[bi] = off_prior[bi];
      c1_bucket_cnt_[bi] = 0;
    }
  }
  c1_ewma_init_ = true;

  if (use_dflash_batched_) {
    engine::configure_engine_slot_target_taps(
        target_,
        dflash_drafter_->spec().target_layer_ids,
        [this](int slot_id, const uint16_t* d_taps, int start_pos, int n_tok) {
          dflash_drafter_->ingest_slot_contiguous_taps(slot_id, d_taps, start_pos, n_tok);
          dflash_drafter_->sync_stream();
        },
        0);
  }

  worker_ = std::thread([this]() { worker_loop(); });
}

ContinuousBatchScheduler::~ContinuousBatchScheduler() {
  stop();
}

void ContinuousBatchScheduler::stop() {
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    stop_ = true;
  }
  q_cv_.notify_all();
  // Always reclaim a joinable worker thread even if worker_loop() already set `stop_ = true`
  // on a fatal exception (prevents std::terminate() on reload/unload/destructor!).
  reclaim_worker_thread_once(join_mu_, worker_);
}

bool ContinuousBatchScheduler::has_fatal_error() const {
  return fatal_failed_.load(std::memory_order_acquire);
}

std::string ContinuousBatchScheduler::fatal_error() const {
  std::lock_guard<std::mutex> lk(q_mu_);
  return fatal_error_msg_;
}

std::shared_ptr<BatchJobHandle> ContinuousBatchScheduler::submit(BatchRequest req) {
  std::shared_ptr<BatchJobHandle> h;
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    const uint64_t id = next_req_id_++;
    h = std::shared_ptr<BatchJobHandle>(new BatchJobHandle(id));
    if (stop_ || fatal_failed_.load(std::memory_order_acquire)) {
      BatchJobResult err;
      err.http_status = 503;
      err.error = fatal_error_msg_.empty() ? "ContinuousBatchScheduler is stopped" : fatal_error_msg_;
      h->finish(std::move(err));
      return h;
    }
    if (pending_jobs_.size() >= max_pending_jobs_) {
      BatchJobResult err;
      err.http_status = 503;
      err.error = "server_overloaded: pending request queue is full (cap=" + std::to_string(max_pending_jobs_) + ")";
      h->finish(std::move(err));
      std::lock_guard<std::mutex> slk(snap_mu_);
      metrics_.requests_failed += 1;
      return h;
    }
    pending_jobs_.push_back(PendingJob{id, std::move(req), h});
  }
  {
    std::lock_guard<std::mutex> lk(snap_mu_);
    metrics_.requests_total += 1;
  }
  q_cv_.notify_one();
  return h;
}

std::vector<std::shared_ptr<BatchJobHandle>> ContinuousBatchScheduler::submit_batch(std::vector<BatchRequest> reqs) {
  std::vector<std::shared_ptr<BatchJobHandle>> handles;
  handles.reserve(reqs.size());
  if (reqs.empty()) return handles;
  size_t added = 0;
  size_t rejected = 0;
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    for (auto& req : reqs) {
      const uint64_t id = next_req_id_++;
      auto h = std::shared_ptr<BatchJobHandle>(new BatchJobHandle(id));
      if (stop_ || fatal_failed_.load(std::memory_order_acquire)) {
        BatchJobResult err;
        err.http_status = 503;
        err.error = fatal_error_msg_.empty() ? "ContinuousBatchScheduler is stopped" : fatal_error_msg_;
        h->finish(std::move(err));
      } else if (pending_jobs_.size() >= max_pending_jobs_) {
        BatchJobResult err;
        err.http_status = 503;
        err.error = "server_overloaded: pending request queue is full (cap=" + std::to_string(max_pending_jobs_) + ")";
        h->finish(std::move(err));
        ++rejected;
      } else {
        pending_jobs_.push_back(PendingJob{id, std::move(req), h});
        ++added;
      }
      handles.push_back(std::move(h));
    }
  }
  if (rejected > 0) {
    std::lock_guard<std::mutex> lk(snap_mu_);
    metrics_.requests_failed += rejected;
  }
  if (added > 0) {
    {
      std::lock_guard<std::mutex> lk(snap_mu_);
      metrics_.requests_total += added;
    }
    q_cv_.notify_one();
  }
  return handles;
}

void ContinuousBatchScheduler::ensure_dflash_ingest_synced() {
  if (use_dflash_batched_ && dflash_ingest_pending_) {
    dflash_ingest_pending_ = false;
    dflash_drafter_->sync_stream();
  }
}

void ContinuousBatchScheduler::maybe_print_batch_profile() {
  if (!batch_prof_enabled_) return;
  if (prof_pf_calls_ == 0 && prof_dec_rounds_ == 0) return;
  const double avg_c = (prof_dec_rounds_ > 0)
                           ? (static_cast<double>(prof_dec_slots_sum_) / static_cast<double>(prof_dec_rounds_))
                           : 0.0;
  const double avg_m = (prof_dec_rounds_ > 0)
                           ? (static_cast<double>(prof_dec_m_sum_) / static_cast<double>(prof_dec_rounds_))
                           : 0.0;
  const double tot_ms = prof_pf_ms_ + prof_draft_ms_ + prof_target_ms_ + prof_commit_ms_ + prof_tap_ms_;
  std::fprintf(stderr,
               "[AXD_PROFILE_BATCH] pf_calls=%llu (%llu tok, %.2f ms) | dec_rounds=%llu (avg_C=%.2f, avg_M=%.1f) | "
               "draft=%.2f ms (%.2f/rnd) | target=%.2f ms (%.2f/rnd) | commit=%.2f ms | tap_launch=%.2f ms | sum=%.2f ms\n",
               static_cast<unsigned long long>(prof_pf_calls_),
               static_cast<unsigned long long>(prof_pf_toks_),
               prof_pf_ms_,
               static_cast<unsigned long long>(prof_dec_rounds_),
               avg_c, avg_m,
               prof_draft_ms_,
               prof_dec_rounds_ > 0 ? prof_draft_ms_ / static_cast<double>(prof_dec_rounds_) : 0.0,
               prof_target_ms_,
               prof_dec_rounds_ > 0 ? prof_target_ms_ / static_cast<double>(prof_dec_rounds_) : 0.0,
               prof_commit_ms_,
               prof_tap_ms_,
               tot_ms);
  std::fflush(stderr);
  prof_pf_calls_ = 0;
  prof_pf_toks_ = 0;
  prof_pf_ms_ = 0.0;
  prof_dec_rounds_ = 0;
  prof_dec_slots_sum_ = 0;
  prof_dec_m_sum_ = 0;
  prof_draft_ms_ = 0.0;
  prof_target_ms_ = 0.0;
  prof_commit_ms_ = 0.0;
  prof_tap_ms_ = 0.0;
}

BatchJobResult ContinuousBatchScheduler::run(BatchRequest req) {
  return submit(std::move(req))->wait();
}

std::shared_ptr<EmbeddingJobHandle> ContinuousBatchScheduler::submit_embedding(EmbeddingRequest req) {
  auto h = std::shared_ptr<EmbeddingJobHandle>(new EmbeddingJobHandle());
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    if (stop_ || fatal_failed_.load(std::memory_order_acquire)) {
      EmbeddingResult err;
      err.error = fatal_error_msg_.empty() ? "ContinuousBatchScheduler is stopped" : fatal_error_msg_;
      h->finish(std::move(err));
      return h;
    }
    pending_embeddings_.push_back(PendingEmbedding{std::move(req), h});
  }
  q_cv_.notify_one();
  return h;
}

EmbeddingResult ContinuousBatchScheduler::run_embedding(EmbeddingRequest req) {
  return submit_embedding(std::move(req))->wait();
}

std::vector<SlotSnapshot> ContinuousBatchScheduler::snapshot_slots() const {
  std::lock_guard<std::mutex> lk(snap_mu_);
  return cached_slots_;
}

SchedulerMetrics ContinuousBatchScheduler::snapshot_metrics() const {
  SchedulerMetrics m;
  {
    std::lock_guard<std::mutex> lk(snap_mu_);
    m = metrics_;
  }
  {
    std::lock_guard<std::mutex> qlk(q_mu_);
    m.queued_requests = static_cast<int>(pending_jobs_.size());
    m.queued_embeddings = static_cast<int>(pending_embeddings_.size());
  }
  return m;
}

bool ContinuousBatchScheduler::is_stop_token(const BatchRequest& req, int32_t tok) const {
  if (req.cfg.ignore_eos) return false;
  if (req.eos_id >= 0 && tok == req.eos_id) return true;
  for (int32_t e : req.cfg.extra_eos_ids) {
    if (e >= 0 && tok == e) return true;
  }
  return false;
}

bool ContinuousBatchScheduler::slot_has_stop_tokens(const BatchRequest& req) const {
  if (req.cfg.ignore_eos) return false;
  if (req.eos_id >= 0) return true;
  for (int32_t e : req.cfg.extra_eos_ids) {
    if (e >= 0) return true;
  }
  return false;
}

bool ContinuousBatchScheduler::slot_needs_min_tokens_mask(const ActiveSlot& slot, int pending_extra_toks) const {
  return slot.req.cfg.min_tokens > 0 &&
         (slot.generated_count + pending_extra_toks) < slot.req.cfg.min_tokens &&
         slot_has_stop_tokens(slot.req);
}

bool ContinuousBatchScheduler::req_has_logit_modifiers(const SpecConfig& cfg) const {
  return cfg.presence_penalty != 0.0f ||
         cfg.frequency_penalty != 0.0f ||
         std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f ||
         !cfg.logit_bias.empty();
}

int32_t ContinuousBatchScheduler::sample_from_host_logits(float* logits,
                                                          ActiveSlot& slot,
                                                          std::span<const int32_t> extra_path_toks,
                                                          TokenLogprobInfo* lp_out) {
  const int V = target_.spec().n_vocab;
  const SpecConfig& cfg = slot.req.cfg;
  apply_logit_modifiers_host(logits, V, cfg, slot.gen_counts, slot.seen_all, extra_path_toks);
  if (slot.has_grammar && cfg.grammar) {
    JsonGrammarState st = slot.grammar_state;
    for (int32_t t : extra_path_toks) st = cfg.grammar->advance(st, t);
    (void)cfg.grammar->mask_logits(st, logits, V);
  }
  if (slot_needs_min_tokens_mask(slot, static_cast<int>(extra_path_toks.size()))) {
    mask_stop_tokens_host(logits, V, slot.req, slot.has_grammar);
  }

  int32_t chosen = 0;
  if (cfg.temperature <= 0.0f) {
    chosen = argmax_host(logits, V);
  } else {
    std::vector<float> probs;
    softmax_sample_probs_host(logits, V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, probs);
    chosen = sample_cat_host(probs, slot.rng);
  }
  if (lp_out) {
    compute_host_logprobs(logits, V, chosen, slot.req.top_logprobs, *lp_out);
  }
  return chosen;
}

int32_t ContinuousBatchScheduler::sample_from_gpu_row(int row, ActiveSlot& slot, TokenLogprobInfo* lp_out) {
  const int V = target_.spec().n_vocab;
  const SpecConfig& cfg = slot.req.cfg;
  const bool need_host = req_has_logit_modifiers(cfg) ||
                         slot_needs_min_tokens_mask(slot, 0) ||
                         (cfg.temperature > 0.0f && (cfg.top_p < 1.0f || cfg.top_k > 0)) ||
                         (slot.has_grammar && cfg.temperature <= 0.0f) ||
                         (slot.has_grammar && lp_out != nullptr);
  if (need_host) {
    if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
    target_.copy_logit_row(row, host_logits_buf_.data());
    return sample_from_host_logits(host_logits_buf_.data(), slot, {}, lp_out);
  }

  int32_t chosen = 0;
  if (cfg.temperature <= 0.0f) {
    // Unmodified greedy: argmax already computed or fetch via top-1 logprob/copy
    auto rlp = target_.query_gpu_row_top_logprobs(row, 0, std::max(1, slot.req.top_logprobs));
    chosen = rlp.top.empty() ? 0 : rlp.top[0].id;
    if (lp_out) {
      lp_out->token_id = chosen;
      lp_out->logprob = rlp.top.empty() ? 0.0f : rlp.top[0].logprob;
      if (slot.req.top_logprobs > 0) {
        lp_out->top_logprobs = std::move(rlp.top);
      } else {
        lp_out->top_logprobs.clear();
      }
    }
    return chosen;
  }

  std::shared_ptr<const std::vector<uint64_t>> mask_owner;
  const uint64_t* mask_ptr = nullptr;
  int mask_words = 0;
  if (slot.has_grammar && cfg.grammar) {
    mask_owner = cfg.grammar->allowed_bitset_shared(slot.grammar_state);
    mask_ptr = mask_owner->data();
    mask_words = static_cast<int>(mask_owner->size());
  }
  engine::GpuLogitQuery q{};
  engine::GpuRowProbStats stats{};
  target_.query_gpu_tree_probs_offset(row, 1, cfg.temperature, cfg.min_p, q, stats,
                                      mask_ptr ? &mask_ptr : nullptr, mask_words);
  if (mask_ptr && stats.row_Z[0] <= 1e-30) {
    if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
    target_.copy_logit_row(row, host_logits_buf_.data());
    return sample_from_host_logits(host_logits_buf_.data(), slot, {}, lp_out);
  }
  engine::GpuSparseSub empty_sub{};
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  chosen = target_.sample_gpu_residual_row(row, cfg.temperature, cfg.min_p,
                                           stats.row_max[0], stats.row_Z[0],
                                           empty_sub, u01(slot.rng),
                                           mask_ptr, mask_words);
  if (lp_out) {
    auto rlp = target_.query_gpu_row_top_logprobs(row, chosen, slot.req.top_logprobs);
    lp_out->token_id = chosen;
    lp_out->logprob = rlp.chosen_logprob;
    lp_out->top_logprobs = std::move(rlp.top);
  }
  return chosen;
}

void ContinuousBatchScheduler::run_single_slot_fast(PendingJob& job) {
  if (job.req.is_cancelled && job.req.is_cancelled()) {
    BatchJobResult res;
    res.cancelled = true;
    {
      std::lock_guard<std::mutex> lk(snap_mu_);
      metrics_.requests_cancelled += 1;
    }
    job.handle->finish(std::move(res));
    return;
  }

  // Publish active slot 0 telemetry
  {
    std::lock_guard<std::mutex> lk(snap_mu_);
    auto& ss = cached_slots_[0];
    ss.active = true;
    ss.state = "decoding";
    ss.request_id = job.req_id;
    ss.prompt_tokens = static_cast<int>(job.req.prompt_tokens.size());
    ss.max_new_tokens = job.req.max_new_tokens;
    metrics_.active_slots = 1;
    metrics_.decoding_slots = 1;
  }

  BatchJobResult out;
  try {
    ensure_dflash_ingest_synced();
    SpecConfig scfg = job.req.cfg;
    std::vector<MmSpanSig> cur_mm_sigs;
    cur_mm_sigs.reserve(scfg.mm_spans.size());
    for (const auto& sp : scfg.mm_spans) {
      if (sp.num_tokens > 0) {
        cur_mm_sigs.push_back(MmSpanSig{sp.token_offset, sp.num_tokens, sp.content_hash});
      }
    }
    const bool allow_lcp = job.req.allow_prefix_cache && job.req.prompt_tokens.size() > 1;
    size_t lcp = 0;
    if (allow_lcp) {
      lcp = compute_lcp(slot_last_tokens_[0], job.req.prompt_tokens, job.req.prompt_tokens.size() - 1);
      auto clamp_against = [&](const std::vector<MmSpanSig>& a, const std::vector<MmSpanSig>& b) {
        for (const auto& sa : a) {
          if (static_cast<size_t>(sa.token_offset) >= lcp) continue;
          if (sa.content_hash == 0) {
            lcp = std::min(lcp, static_cast<size_t>(sa.token_offset));
            continue;
          }
          if (lcp < static_cast<size_t>(sa.token_offset + sa.num_tokens)) {
            lcp = std::min(lcp, static_cast<size_t>(sa.token_offset));
            continue;
          }
          bool exact_match = false;
          for (const auto& sb : b) {
            if (sb == sa) { exact_match = true; break; }
          }
          if (!exact_match) {
            lcp = std::min(lcp, static_cast<size_t>(sa.token_offset));
          }
        }
      };
      if (lcp > 0 && (!cur_mm_sigs.empty() || !slot_last_mm_sigs_[0].empty())) {
        clamp_against(slot_last_mm_sigs_[0], cur_mm_sigs);
        clamp_against(cur_mm_sigs, slot_last_mm_sigs_[0]);
      }
      if (lcp > 0 && !target_.can_reuse_slot_kv_prefix(0, static_cast<int>(lcp))) lcp = 0;
      // VoltaXceed-Dense#10: do NOT zero Target KV `lcp` when only DFlash SWA ring rolled back past 2048;
      // `generate_speculative()` decouples Target truncate from DFlash reset + suffix re-warm cleanly.
    }
    scfg.reuse_prefix_len = static_cast<int>(lcp);
    scfg.preserve_kv_on_exit = true;
    if (job.req.on_admit) {
      job.req.on_admit(static_cast<int>(job.req.prompt_tokens.size()), scfg.reuse_prefix_len);
    }

    bool user_cancelled = false;
    scfg.on_token = [&](int32_t tok_id) -> bool {
      if (job.req.is_cancelled && job.req.is_cancelled()) {
        user_cancelled = true;
        return false;
      }
      if (job.req.on_token) {
        return job.req.on_token(tok_id, nullptr);
      }
      return true;
    };

    out.spec = generate_speculative(target_, companion_drafter_, job.req.prompt_tokens,
                                    job.req.max_new_tokens, job.req.eos_id, scfg, dflash_drafter_);
    out.cancelled = user_cancelled;

    // Record exact committed KV sequence for subsequent multi-turn LCP reuse
    slot_last_tokens_[0].clear();
    slot_last_had_mm_[0] = !cur_mm_sigs.empty();
    slot_last_mm_sigs_[0].clear();
    if (out.spec.committed_kv_len > 0) {
      slot_last_tokens_[0].reserve(job.req.prompt_tokens.size() + out.spec.tokens.size());
      slot_last_tokens_[0].assign(job.req.prompt_tokens.begin(), job.req.prompt_tokens.end());
      slot_last_tokens_[0].insert(slot_last_tokens_[0].end(), out.spec.tokens.begin(), out.spec.tokens.end());
      if (static_cast<size_t>(out.spec.committed_kv_len) <= slot_last_tokens_[0].size()) {
        slot_last_tokens_[0].resize(static_cast<size_t>(out.spec.committed_kv_len));
        for (const auto& s : cur_mm_sigs) {
          if (s.token_offset + s.num_tokens <= out.spec.committed_kv_len) {
            slot_last_mm_sigs_[0].push_back(s);
          }
        }
      } else {
        slot_last_tokens_[0].clear();
      }
    }

    // Re-bind scheduler tap callback if needed (generate_speculative overwrote it for slot 0)
    if (use_dflash_batched_) {
      engine::configure_engine_slot_target_taps(
          target_,
          dflash_drafter_->spec().target_layer_ids,
          [this](int slot_id, const uint16_t* d_taps, int start_pos, int n_tok) {
            dflash_drafter_->ingest_slot_contiguous_taps(slot_id, d_taps, start_pos, n_tok);
            dflash_drafter_->sync_stream();
          },
          0);
    }

    {
      std::lock_guard<std::mutex> lk(snap_mu_);
      if (out.cancelled) metrics_.requests_cancelled += 1;
      else metrics_.requests_completed += 1;
      metrics_.prompt_tokens_total += job.req.prompt_tokens.size();
      metrics_.cached_prefix_tokens_total += static_cast<uint64_t>(std::max(0, out.spec.reused_prefix_tokens));
      metrics_.generated_tokens_total += out.spec.tokens.size();
      metrics_.decode_steps_total += out.spec.rounds;
      metrics_.batch_slot_steps_total += out.spec.rounds;
      metrics_.spec_rounds_total += out.spec.rounds;
      metrics_.spec_accepted_total += out.spec.total_accepted;
    }
  } catch (const vx::KvInvalidatedError& e) {
    handle_kv_invalidated(e.what());
    out.error = e.what();
    std::lock_guard<std::mutex> lk(snap_mu_);
    metrics_.requests_failed += 1;
  } catch (const std::exception& e) {
    slot_last_tokens_[0].clear();
    slot_last_mm_sigs_[0].clear();
    out.error = e.what();
    if (is_kv_exhausted_message(out.error)) out.http_status = 503;
    std::lock_guard<std::mutex> lk(snap_mu_);
    metrics_.requests_failed += 1;
  }

  publish_snapshots();
  job.handle->finish(std::move(out));
}

void ContinuousBatchScheduler::process_embeddings_if_ready() {
  if (slots_[0].phase != SlotPhase::Idle) return;

  while (true) {
    PendingEmbedding emb;
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (pending_embeddings_.empty()) return;
      emb = std::move(pending_embeddings_.front());
      pending_embeddings_.pop_front();
    }
    active_emb_handle_ = emb.handle;

    EmbeddingResult res;
    if (emb.req.is_cancelled && emb.req.is_cancelled()) {
      res.cancelled = true;
      emb.handle->finish(std::move(res));
      active_emb_handle_.reset();
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
      res.prompt_tokens = static_cast<int>(emb.req.tokens.size());
      res.embedding.resize(static_cast<size_t>(target_.spec().n_embd));
      // extract_embedding uses slot 0 KV scratch and resets slot 0 on exit
      ensure_dflash_ingest_synced();
      slot_last_tokens_[0].clear();
      slot_last_had_mm_[0] = false;
      slot_last_mm_sigs_[0].clear();
      if (dflash_drafter_) dflash_drafter_->reset_slot_kv(0);
      target_.extract_embedding(emb.req.tokens, res.embedding.data(),
                                emb.req.mean_pool, emb.req.l2_normalize);
      const auto t1 = std::chrono::steady_clock::now();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      std::lock_guard<std::mutex> lk(snap_mu_);
      metrics_.embeddings_total += 1;
    } catch (const vx::KvInvalidatedError& e) {
      res.embedding.clear();
      res.error = e.what();
      handle_kv_invalidated(e.what());
      emb.handle->finish(std::move(res));
      active_emb_handle_.reset();
      return;
    } catch (const std::exception& e) {
      res.embedding.clear();
      res.error = e.what();
    } catch (...) {
      res.embedding.clear();
      res.error = "extract_embedding: unknown exception";
    }
    emb.handle->finish(std::move(res));
    active_emb_handle_.reset();
  }
}

void ContinuousBatchScheduler::admit_pending_jobs(bool hold_slot0_for_embedding) {
  while (true) {
    // Check if any free slot is available and count active slots for KV-budget admission control
    std::vector<int> free_slots;
    free_slots.reserve(static_cast<size_t>(max_slots_));
    int active_slots = 0;
    for (int i = 0; i < max_slots_; ++i) {
      if (slots_[static_cast<size_t>(i)].phase != SlotPhase::Idle) {
        ++active_slots;
      } else if (!(hold_slot0_for_embedding && i == 0)) {
        free_slots.push_back(i);
      }
    }
    if (free_slots.empty()) return;

    // Paged KV-aware admission control: compute available (free + evictable) blocks and
    // active slots' remaining prompt + decode reserve outside `q_mu_` to avoid lock nesting.
    bool enforce_kv_budget = false;
    int avail_kv_blocks = 0;
    int active_pending_blocks = 0;
    int pool_total_blocks = 0;
    if (active_slots > 0 && target_.uses_paged_kv()) {
      const auto pks = target_.paged_kv_stats();
      if (pks.blocks_total > 0) {
        enforce_kv_budget = true;
        pool_total_blocks = pks.blocks_total;
        avail_kv_blocks = std::max(0, pks.blocks_free + pks.blocks_cached);
        for (int i = 0; i < max_slots_; ++i) {
          const ActiveSlot& as = slots_[static_cast<size_t>(i)];
          if (as.phase == SlotPhase::Idle) continue;
          const int plen = static_cast<int>(as.req.prompt_tokens.size());
          const int alloc_blks = std::max(0, target_.slot_allocated_kv_blocks(i));
          const int rem_gen = std::max(0, as.req.max_new_tokens - as.generated_count);
          active_pending_blocks += paged_kv_unallocated_blocks(plen, alloc_blks, engine::kKvBlockSize);
          active_pending_blocks += paged_kv_decode_reserve_blocks(rem_gen, pool_total_blocks, engine::kKvBlockSize);
        }
      }
    }

    PendingJob job;
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      if (pending_jobs_.empty()) return;
      job = std::move(pending_jobs_.front());
      pending_jobs_.pop_front();
    }

    // Immediate cancellation & validation BEFORE KV budget check (outside `q_mu_`) so a cancelled
    // head request never stalls subsequent runnable jobs or blocks its own HTTP handler thread.
    if (job.req.is_cancelled && job.req.is_cancelled()) {
      BatchJobResult res;
      res.cancelled = true;
      {
        std::lock_guard<std::mutex> lk(snap_mu_);
        metrics_.requests_cancelled += 1;
      }
      job.handle->finish(std::move(res));
      continue;
    }

    if (job.req.prompt_tokens.empty() || job.req.max_new_tokens <= 0) {
      BatchJobResult res;
      res.error = "ContinuousBatchScheduler: empty prompt or non-positive max_new_tokens";
      {
        std::lock_guard<std::mutex> lk(snap_mu_);
        metrics_.requests_failed += 1;
      }
      job.handle->finish(std::move(res));
      continue;
    }

    if (enforce_kv_budget) {
      const int cand_pblks = paged_blocks_for_len(static_cast<int>(job.req.prompt_tokens.size()));
      const int cand_dblks =
          paged_kv_decode_reserve_blocks(job.req.max_new_tokens, pool_total_blocks, engine::kKvBlockSize);
      if (!paged_kv_admission_allows(active_slots, avail_kv_blocks, active_pending_blocks,
                                     cand_pblks, cand_dblks)) {
        std::lock_guard<std::mutex> lk(q_mu_);
        pending_jobs_.push_front(std::move(job));
        return;
      }
    }

    // Prefix-Affinity Slot Selection: pick idle slot with longest matching prior prefix
    int chosen_sid = free_slots[0];
    size_t best_lcp = 0;
    const bool allow_cache = job.req.allow_prefix_cache && job.req.cfg.mm_spans.empty() &&
                             job.req.prompt_tokens.size() > 1;
    if (allow_cache) {
      for (int sid : free_slots) {
        if (slot_last_had_mm_[static_cast<size_t>(sid)]) continue;
        const size_t lcp = compute_lcp(slot_last_tokens_[static_cast<size_t>(sid)],
                                       job.req.prompt_tokens,
                                       job.req.prompt_tokens.size() - 1);
        if (lcp > best_lcp) {
          best_lcp = lcp;
          chosen_sid = sid;
        }
      }
    }

    ActiveSlot& slot = slots_[static_cast<size_t>(chosen_sid)];
    slot = ActiveSlot{};
    slot.slot_id = chosen_sid;
    slot.req_id = job.req_id;
    slot.req = std::move(job.req);
    slot.handle = std::move(job.handle);
    slot.cacheable = allow_cache;
    slot.rng.seed(slot.req.cfg.seed);
    slot.has_grammar = (slot.req.cfg.grammar != nullptr);
    if (slot.has_grammar) {
      slot.grammar_state = slot.req.cfg.grammar->start_state();
    }
    slot.suffix_drafter.reset(slot.req.prompt_tokens);
    slot.prev_root_tok = slot.req.prompt_tokens.empty() ? -1 : slot.req.prompt_tokens.back();
    slot.ema_pred_p0 = 0.78;
    slot.ema_true_hit0 = 0.78;
    slot.cal_obs = 0;
    if (std::abs(slot.req.cfg.repetition_penalty - 1.0f) > 1e-6f) {
      slot.seen_all.reserve(slot.req.prompt_tokens.size() + 64);
      for (int32_t t : slot.req.prompt_tokens) slot.seen_all.insert(t);
    }

    // Setup KV cache + Prefix Sharing (Zero-Copy Paged Radix or Contiguous Same-Slot LCP)
    try {
      ensure_dflash_ingest_synced();
      int shared = 0;
      const std::span<const int32_t> prompt_span(slot.req.prompt_tokens);
      const std::span<const int32_t> shareable_span =
          (prompt_span.size() > 1) ? prompt_span.subspan(0, prompt_span.size() - 1) : std::span<const int32_t>{};

      if (target_.uses_paged_kv()) {
        if (!use_dflash_batched_) {
          shared = target_.prepare_slot_prefix(chosen_sid, prompt_span, /*allow_prefix_share=*/allow_cache);
        } else {
          // DFlash-2 + Paged Radix: find best donor slot with synchronized DFlash KV prefix (block-aligned!)
          int best_donor = -1;
          int best_df_shared = 0;
          if (allow_cache && shareable_span.size() >= static_cast<size_t>(engine::kKvBlockSize)) {
            for (int j = 0; j < max_slots_; ++j) {
              const bool j_active = (slots_[static_cast<size_t>(j)].phase != SlotPhase::Idle);
              const bool j_has_mm = j_active ? !slots_[static_cast<size_t>(j)].req.cfg.mm_spans.empty()
                                             : slot_last_had_mm_[static_cast<size_t>(j)];
              if (j_has_mm) continue;
              const std::vector<int32_t>& donor_toks =
                  j_active ? slots_[static_cast<size_t>(j)].committed_tokens
                           : slot_last_tokens_[static_cast<size_t>(j)];
              if (donor_toks.empty()) continue;
              const size_t raw_lcp = compute_lcp(donor_toks, shareable_span, shareable_span.size());
              const int aligned = static_cast<int>(raw_lcp / engine::kKvBlockSize) * engine::kKvBlockSize;
              const int first_draft_pos = static_cast<int>(prompt_span.size());
              if ((aligned > best_df_shared || (aligned == best_df_shared && j == chosen_sid)) &&
                  dflash_drafter_->can_reuse_slot_kv_prefix(j, aligned, first_draft_pos)) {
                best_df_shared = aligned;
                best_donor = j;
              }
            }
          }
          bool dflash_reused = false;
          if (best_donor >= 0 && best_df_shared >= engine::kKvBlockSize &&
              static_cast<size_t>(best_df_shared) < prompt_span.size()) {
            shared = target_.prepare_slot_prefix(
                chosen_sid, prompt_span.subspan(0, static_cast<size_t>(best_df_shared) + 1), true);
            const int first_draft_pos = static_cast<int>(prompt_span.size());
            dflash_reused = (shared > 0 && dflash_drafter_->copy_slot_kv_prefix(best_donor, chosen_sid, shared, first_draft_pos));
          }
          if (!dflash_reused) {
            // VoltaXceed-Dense#10: keep Target zero-copy Paged Radix prefix whenever DFlash is all-SWA;
            // reset only DFlash so suffix tap ingestion advances slot_min_valid_pos and avoids reading stale KV.
            const bool keep_target_prefix = allow_cache && dflash_drafter_->all_layers_swa();
            shared = target_.prepare_slot_prefix(chosen_sid, prompt_span, keep_target_prefix);
            dflash_drafter_->reset_slot_kv(chosen_sid);
          }
        }
      } else {
        // Contiguous multi-slot KV: same-slot LCP reuse (decoupled from DFlash SWA rollback)
        if (allow_cache && best_lcp > 0) {
          const int cand_lcp = static_cast<int>(best_lcp);
          const int first_draft_pos = static_cast<int>(prompt_span.size());
          const bool ok_t = target_.can_reuse_slot_kv_prefix(chosen_sid, cand_lcp);
          const bool ok_df = !use_dflash_batched_ || dflash_drafter_->can_reuse_slot_kv_prefix(chosen_sid, cand_lcp, first_draft_pos);
          if (ok_t && (ok_df || dflash_drafter_->all_layers_swa())) {
            target_.truncate_slot_kv(chosen_sid, cand_lcp);
            if (use_dflash_batched_) {
              if (ok_df) {
                dflash_drafter_->truncate_slot_kv(chosen_sid, cand_lcp);
              } else {
                dflash_drafter_->reset_slot_kv(chosen_sid);
              }
            }
            shared = cand_lcp;
          }
        }
        if (shared == 0) {
          target_.reset_slot_kv(chosen_sid);
          if (use_dflash_batched_) dflash_drafter_->reset_slot_kv(chosen_sid);
        }
      }

      const int max_shared = std::max(0, static_cast<int>(prompt_span.size()) - 1);
      if (shared > max_shared) {
        shared = max_shared;
        target_.truncate_slot_kv(chosen_sid, shared);
        if (use_dflash_batched_) dflash_drafter_->truncate_slot_kv(chosen_sid, shared);
      }

      slot.reused_prefix = shared;
      slot.prefill_cursor = shared;
      slot.res.spec.reused_prefix_tokens = shared;
      slot.committed_tokens.assign(slot.req.prompt_tokens.begin(),
                                   slot.req.prompt_tokens.begin() + shared);
      if (use_dflash_batched_) {
        const int swa_tail_keep = dflash_drafter_->swa_tail_keep_tokens();
        const int prompt_len = static_cast<int>(slot.req.prompt_tokens.size());
        const int min_tap_pos =
            (swa_tail_keep > 0 && prompt_len > swa_tail_keep)
                ? std::max(shared, prompt_len - swa_tail_keep)
                : 0;
        engine::set_engine_slot_prefill_tap_min_pos(target_, chosen_sid, min_tap_pos);
      }
      slot.phase = SlotPhase::Prefilling;
      if (slot.req.on_admit) {
        slot.req.on_admit(static_cast<int>(slot.req.prompt_tokens.size()), shared);
      }
    } catch (const vx::KvInvalidatedError& e) {
      finish_slot(slot, /*cancelled=*/false, e.what());
      handle_kv_invalidated(e.what());
      return;
    } catch (const KvPoolExhaustedError& e) {
      finish_slot(slot, /*cancelled=*/false, e.what(), 503);
    } catch (const std::exception& e) {
      const std::string emsg = e.what();
      if (is_kv_exhausted_message(emsg)) {
        KvPoolExhaustedError kve("kv_pool_exhausted: " + emsg, chosen_sid);
        finish_slot(slot, /*cancelled=*/false, kve.what(), 503);
      } else {
        finish_slot(slot, /*cancelled=*/false, emsg);
      }
    }
  }
}

bool ContinuousBatchScheduler::step_one_prefill_chunk() {
  // Shortest-Remaining-Prefill-First (SRPF) among active prefilling slots so short requests get minimal TTFT!
  int chosen = -1;
  int best_rem = 1 << 30;
  for (int k = 0; k < max_slots_; ++k) {
    const int sid = (prefill_rr_cursor_ + k) % max_slots_;
    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.phase != SlotPhase::Prefilling) continue;
    if (s.req.is_cancelled && s.req.is_cancelled()) {
      finish_slot(s, /*cancelled=*/true);
      continue;
    }
    const int rem = static_cast<int>(s.req.prompt_tokens.size()) - s.prefill_cursor;
    if (rem < best_rem) {
      best_rem = rem;
      chosen = sid;
    }
  }
  if (chosen < 0) return false;
  prefill_rr_cursor_ = (chosen + 1) % max_slots_;

  ActiveSlot& slot = slots_[static_cast<size_t>(chosen)];
  const int total_prompt = static_cast<int>(slot.req.prompt_tokens.size());
  if (slot.prefill_cursor >= total_prompt) {
    finish_slot(slot, /*cancelled=*/false, "ContinuousBatchScheduler: empty remaining prefill span");
    return true;
  }
  const int engine_max_batch = std::max(1, target_.max_batch_tokens());
  if (!slot.req.cfg.mm_spans.empty()) {
    try {
      engine::validate_prefill_mm_spans(target_.spec().family, target_.spec().n_embd,
                                        static_cast<size_t>(total_prompt),
                                        static_cast<size_t>(engine_max_batch),
                                        slot.req.cfg.mm_spans);
    } catch (const std::exception& e) {
      finish_slot(slot, /*cancelled=*/false, e.what());
      return true;
    }
  }
  const int pref_chunk = std::min(prefill_chunk_size_, engine_max_batch);
  const int chunk_len = static_cast<int>(engine::plan_prefill_chunk_size(
      target_.spec().family,
      static_cast<size_t>(slot.prefill_cursor),
      static_cast<size_t>(total_prompt),
      target_.slot_seq_len(chosen),
      static_cast<size_t>(pref_chunk),
      /*l2_adaptive_pf_chunk=*/false,
      slot.req.cfg.mm_spans,
      static_cast<size_t>(engine_max_batch)));
  const bool is_last_chunk = (slot.prefill_cursor + chunk_len == total_prompt);

  // Slice multimodal spans overlapping [slot.prefill_cursor, slot.prefill_cursor + chunk_len)
  std::vector<engine::MultimodalEmbedSpan> chunk_mm;
  const int c_lo = slot.prefill_cursor;
  const int c_hi = c_lo + chunk_len;
  const int n_embd = target_.spec().n_embd;
  for (const auto& sp : slot.req.cfg.mm_spans) {
    if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
    const int s_lo = std::max(c_lo, sp.token_offset);
    const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
    if (s_lo < s_hi) {
      const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
      chunk_mm.push_back(engine::MultimodalEmbedSpan{
          s_lo - c_lo,
          s_hi - s_lo,
          sp.embeds_f32 + row_skip * static_cast<size_t>(n_embd),
          n_embd,
          static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(n_embd),
      });
    }
  }

  const bool min_tok_first = is_last_chunk && slot_needs_min_tokens_mask(slot, 0);
  const bool need_logits_last = is_last_chunk &&
                                (slot.req.cfg.temperature > 0.0f ||
                                 slot.req.want_logprobs ||
                                 slot.has_grammar ||
                                 req_has_logit_modifiers(slot.req.cfg) ||
                                 min_tok_first);
  const bool need_host_last = need_logits_last &&
                              (req_has_logit_modifiers(slot.req.cfg) ||
                               (slot.req.cfg.temperature > 0.0f &&
                                (slot.req.cfg.top_p < 1.0f || slot.req.cfg.top_k > 0 || min_tok_first)) ||
                               slot.has_grammar ||
                               (slot.req.want_logprobs && min_tok_first));

  if (target_.uses_paged_kv()) {
    const int cur_len = target_.slot_seq_len(chosen);
    const int alloc_blks = std::max(paged_blocks_for_len(cur_len), target_.slot_allocated_kv_blocks(chosen));
    const int need_new_blks = paged_kv_unallocated_blocks(cur_len + chunk_len, alloc_blks, engine::kKvBlockSize);
    if (!ensure_paged_kv_headroom_or_preempt(need_new_blks, {chosen})) {
      return true;
    }
  }

  try {
    ensure_dflash_ingest_synced();
    const auto t0 = std::chrono::steady_clock::now();
    active_tap_slot_ = chosen;
    const std::span<const int32_t> chunk_span(slot.req.prompt_tokens.data() + c_lo,
                                              static_cast<size_t>(chunk_len));
    float* host_out = nullptr;
    if (need_host_last) {
      if (static_cast<int>(host_logits_buf_.size()) < target_.spec().n_vocab) {
        host_logits_buf_.resize(static_cast<size_t>(target_.spec().n_vocab));
      }
      host_out = host_logits_buf_.data();
    }
    const int32_t greedy_tok = target_.prefill_slot(chosen, chunk_span, host_out, chunk_mm,
                                                    /*keep_device_logits=*/need_logits_last && !need_host_last);
    const auto t1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    slot.res.spec.prefill_ms += pf_ms;
    prof_pf_calls_ += 1;
    prof_pf_toks_ += static_cast<uint64_t>(chunk_len);
    prof_pf_ms_ += pf_ms;
    slot.res.spec.prefilled_tokens += chunk_len;
    slot.prefill_cursor += chunk_len;
    slot.committed_tokens.insert(slot.committed_tokens.end(), chunk_span.begin(), chunk_span.end());

    if (target_.uses_paged_kv()) {
      target_.commit_slot_prefix_tokens(chosen, chunk_span, slot.cacheable);
    }

    if (!is_last_chunk) return true;

    // Sample first generated token (TTFT complete!)
    TokenLogprobInfo lp{};
    TokenLogprobInfo* lp_ptr = slot.req.want_logprobs ? &lp : nullptr;
    int32_t first_tok = greedy_tok;
    if (need_host_last) {
      first_tok = sample_from_host_logits(host_logits_buf_.data(), slot, {}, lp_ptr);
    } else if (need_logits_last) {
      if (min_tok_first && slot.req.cfg.temperature <= 0.0f && !slot.req.want_logprobs) {
        if (is_stop_token(slot.req, first_tok)) {
          const int V = target_.spec().n_vocab;
          if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
          target_.copy_logit_row(0, host_logits_buf_.data());
          mask_stop_tokens_host(host_logits_buf_.data(), V, slot.req, /*has_grammar=*/false);
          first_tok = argmax_host(host_logits_buf_.data(), V);
        }
      } else {
        first_tok = sample_from_gpu_row(0, slot, lp_ptr);
      }
    }

    slot.res.spec.tokens.push_back(first_tok);
    slot.generated_count += 1;
    slot.gen_counts[first_tok] += 1;
    if (std::abs(slot.req.cfg.repetition_penalty - 1.0f) > 1e-6f) slot.seen_all.insert(first_tok);
    if (slot.has_grammar && slot.req.cfg.grammar) {
      slot.grammar_state = slot.req.cfg.grammar->advance(slot.grammar_state, first_tok);
    }

    if (is_stop_token(slot.req, first_tok)) {
      slot.res.spec.hit_stop_token = true;
      finish_slot(slot, /*cancelled=*/false);
      return true;
    }

    if (slot.req.want_logprobs) slot.res.logprobs.push_back(lp);
    if (slot.req.on_token) {
      if (!slot.req.on_token(first_tok, lp_ptr)) {
        slot.res.spec.stopped_by_callback = true;
        const bool canc = (slot.req.is_cancelled && slot.req.is_cancelled());
        finish_slot(slot, canc);
        return true;
      }
    }

    if (slot.generated_count >= slot.req.max_new_tokens ||
        target_.slot_seq_len(chosen) + 1 >= target_.split_plan().opts.max_context) {
      finish_slot(slot, /*cancelled=*/false);
      return true;
    }

    slot.pending_root = first_tok;
    slot.gen_started = false;  // Stamp gen_t0 at first actual decode round (excludes queued prefill bursts)
    slot.phase = SlotPhase::Decoding;
    return true;
  } catch (const vx::KvInvalidatedError& e) {
    handle_kv_invalidated(e.what());
    return true;
  } catch (const KvPoolExhaustedError& e) {
    finish_slot(slot, /*cancelled=*/false, e.what(), 503);
    return true;
  } catch (const std::exception& e) {
    const std::string emsg = e.what();
    if (is_kv_exhausted_message(emsg)) {
      (void)preempt_single_victim_on_kv_exhaustion(emsg, {chosen});
    } else {
      finish_slot(slot, /*cancelled=*/false, emsg);
    }
    return true;
  }
}

bool ContinuousBatchScheduler::step_batched_prefill() {
  // Collect all active prefilling slots (cancelling disconnected ones) sorted by Shortest-Remaining-Prefill-First (SRPF)
  struct PfCand {
    int sid = 0;
    int rem = 0;
    int rr_rank = 0;
  };
  std::vector<PfCand> cands;
  cands.reserve(static_cast<size_t>(max_slots_));
  for (int k = 0; k < max_slots_; ++k) {
    const int sid = (prefill_rr_cursor_ + k) % max_slots_;
    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.phase != SlotPhase::Prefilling) continue;
    if (s.req.is_cancelled && s.req.is_cancelled()) {
      finish_slot(s, /*cancelled=*/true);
      continue;
    }
    const int rem = static_cast<int>(s.req.prompt_tokens.size()) - s.prefill_cursor;
    cands.push_back(PfCand{sid, rem, k});
  }
  if (cands.empty()) return false;
  std::sort(cands.begin(), cands.end(), [](const PfCand& a, const PfCand& b) {
    if (a.rem != b.rem) return a.rem < b.rem;
    return a.rr_rank < b.rr_rank;
  });

  if (!target_.supports_batched_prefill() || cands.size() <= 1 ||
      !slots_[static_cast<size_t>(cands[0].sid)].req.cfg.mm_spans.empty()) {
    return step_one_prefill_chunk();
  }

  const int budget = std::min(prefill_chunk_size_, target_.max_batch_tokens());
  const int logit_cap = target_.max_logit_rows();
  std::vector<engine::BatchPrefillSlice> slices;
  std::vector<int> slice_cursor_before;
  std::vector<bool> slice_need_logits;
  slices.reserve(cands.size());
  slice_cursor_before.reserve(cands.size());
  slice_need_logits.reserve(cands.size());

  int total_toks = 0;
  int n_finished = 0;
  bool any_needs_logits = false;
  for (const auto& c : cands) {
    if (total_toks >= budget) break;
    auto& s = slots_[static_cast<size_t>(c.sid)];
    if (!s.req.cfg.mm_spans.empty()) continue;  // Multimodal prompts use dedicated single-slot path
    const int total_prompt = static_cast<int>(s.req.prompt_tokens.size());
    const int rem = total_prompt - s.prefill_cursor;
    const int chunk_len = std::min(rem, budget - total_toks);
    const bool is_last = (s.prefill_cursor + chunk_len == total_prompt);
    const bool min_tok_i = is_last && slot_needs_min_tokens_mask(s, 0);
    const bool need_logits_i = is_last &&
                               (s.req.cfg.temperature > 0.0f ||
                                s.req.want_logprobs ||
                                s.has_grammar ||
                                req_has_logit_modifiers(s.req.cfg) ||
                                min_tok_i);
    const bool next_any_logits = any_needs_logits || need_logits_i;
    const int next_fin = n_finished + (is_last ? 1 : 0);
    if (next_any_logits && next_fin > logit_cap) break;

    engine::BatchPrefillSlice sl{};
    sl.slot_id = c.sid;
    sl.tokens = std::span<const int32_t>(s.req.prompt_tokens.data() + s.prefill_cursor,
                                         static_cast<size_t>(chunk_len));
    sl.compute_logits = is_last;
    slices.push_back(sl);
    slice_cursor_before.push_back(s.prefill_cursor);
    slice_need_logits.push_back(need_logits_i);
    total_toks += chunk_len;
    n_finished = next_fin;
    any_needs_logits = next_any_logits;
  }

  if (slices.size() <= 1) {
    return step_one_prefill_chunk();
  }
  if (target_.uses_paged_kv()) {
    int total_need_blks = 0;
    std::vector<int> slice_sids;
    slice_sids.reserve(slices.size());
    for (const auto& sl : slices) {
      slice_sids.push_back(sl.slot_id);
      const int cur_len = target_.slot_seq_len(sl.slot_id);
      const int alloc_blks = std::max(paged_blocks_for_len(cur_len), target_.slot_allocated_kv_blocks(sl.slot_id));
      total_need_blks += paged_kv_unallocated_blocks(
          cur_len + static_cast<int>(sl.tokens.size()), alloc_blks, engine::kKvBlockSize);
    }
    if (!ensure_paged_kv_headroom_or_preempt(total_need_blks, slice_sids)) {
      return true;
    }
  }
  prefill_rr_cursor_ = (slices.back().slot_id + 1) % max_slots_;

  try {
    ensure_dflash_ingest_synced();
    std::vector<int32_t> argmax_out(slices.size(), 0);
    const auto t0 = std::chrono::steady_clock::now();
    (void)target_.prefill_batch(slices, argmax_out.data(), /*keep_device_logits=*/any_needs_logits);
    const auto t1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_pf_calls_ += 1;
    prof_pf_toks_ += static_cast<uint64_t>(total_toks);
    prof_pf_ms_ += pf_ms;

    // Queue Batched DFlash-2 tap ingestion asynchronously on DFlash stream before host sampling/emission!
    if (use_dflash_batched_ && target_.tap_buffer_bf16() != nullptr) {
      const int swa_tail_keep = dflash_drafter_->swa_tail_keep_tokens();
      std::vector<BatchTapIngestItem> tap_items;
      tap_items.reserve(slices.size());
      int tok_off = 0;
      for (size_t i = 0; i < slices.size(); ++i) {
        const int mc = static_cast<int>(slices[i].tokens.size());
        const int sid = slices[i].slot_id;
        const auto& s_ref = slots_[static_cast<size_t>(sid)];
        const int prompt_len = static_cast<int>(s_ref.req.prompt_tokens.size());
        const int min_tap_pos =
            (swa_tail_keep > 0 && prompt_len > swa_tail_keep)
                ? std::max(s_ref.reused_prefix, prompt_len - swa_tail_keep)
                : 0;
        const int start_p = slice_cursor_before[i];
        const int skip_j = (min_tap_pos > start_p) ? std::min(mc, min_tap_pos - start_p) : 0;
        if (skip_j < mc) {
          BatchTapIngestItem ti{};
          ti.slot_id = sid;
          ti.start_pos = start_p + skip_j;
          ti.row_indices.resize(static_cast<size_t>(mc - skip_j));
          for (int j = skip_j; j < mc; ++j) {
            ti.row_indices[static_cast<size_t>(j - skip_j)] = tok_off + j;
          }
          tap_items.push_back(std::move(ti));
        }
        tok_off += mc;
      }
      if (!tap_items.empty()) {
        const auto tt0 = std::chrono::steady_clock::now();
        dflash_drafter_->ingest_batch_indexed_taps(target_.tap_buffer_bf16(), tap_items, /*sync_after=*/false);
        dflash_ingest_pending_ = true;
        const auto tt1 = std::chrono::steady_clock::now();
        prof_tap_ms_ += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
      }
    }

    int logit_row = 0;
    const int max_ctx = target_.split_plan().opts.max_context;
    for (size_t i = 0; i < slices.size(); ++i) {
      auto& slot = slots_[static_cast<size_t>(slices[i].slot_id)];
      const int chunk_len = static_cast<int>(slices[i].tokens.size());
      slot.res.spec.prefill_ms += (total_toks > 0)
                                      ? (pf_ms * static_cast<double>(chunk_len) / static_cast<double>(total_toks))
                                      : 0.0;
      slot.res.spec.prefilled_tokens += chunk_len;
      slot.prefill_cursor += chunk_len;
      slot.committed_tokens.insert(slot.committed_tokens.end(), slices[i].tokens.begin(), slices[i].tokens.end());

      if (target_.uses_paged_kv()) {
        target_.commit_slot_prefix_tokens(slot.slot_id, slices[i].tokens, slot.cacheable);
      }

      if (!slices[i].compute_logits) continue;
      const int my_logit_row = logit_row++;

      TokenLogprobInfo lp{};
      TokenLogprobInfo* lp_ptr = slot.req.want_logprobs ? &lp : nullptr;
      int32_t first_tok = argmax_out[i];
      if (slice_need_logits[i]) {
        const bool greedy_min_fast = slot_needs_min_tokens_mask(slot, 0) &&
                                     slot.req.cfg.temperature <= 0.0f &&
                                     !slot.req.want_logprobs &&
                                     !slot.has_grammar &&
                                     !req_has_logit_modifiers(slot.req.cfg);
        if (greedy_min_fast) {
          if (is_stop_token(slot.req, first_tok)) {
            const int V = target_.spec().n_vocab;
            if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
            target_.copy_logit_row(my_logit_row, host_logits_buf_.data());
            mask_stop_tokens_host(host_logits_buf_.data(), V, slot.req, /*has_grammar=*/false);
            first_tok = argmax_host(host_logits_buf_.data(), V);
          }
        } else {
          first_tok = sample_from_gpu_row(my_logit_row, slot, lp_ptr);
        }
      }

      slot.res.spec.tokens.push_back(first_tok);
      slot.generated_count += 1;
      slot.gen_counts[first_tok] += 1;
      if (std::abs(slot.req.cfg.repetition_penalty - 1.0f) > 1e-6f) slot.seen_all.insert(first_tok);
      if (slot.has_grammar && slot.req.cfg.grammar) {
        slot.grammar_state = slot.req.cfg.grammar->advance(slot.grammar_state, first_tok);
      }

      if (is_stop_token(slot.req, first_tok)) {
        slot.res.spec.hit_stop_token = true;
        finish_slot(slot, /*cancelled=*/false);
        continue;
      }

      if (slot.req.want_logprobs) slot.res.logprobs.push_back(lp);
      if (slot.req.on_token) {
        if (!slot.req.on_token(first_tok, lp_ptr)) {
          slot.res.spec.stopped_by_callback = true;
          const bool canc = (slot.req.is_cancelled && slot.req.is_cancelled());
          finish_slot(slot, canc);
          continue;
        }
      }

      if (slot.generated_count >= slot.req.max_new_tokens ||
          target_.slot_seq_len(slot.slot_id) + 1 >= max_ctx) {
        finish_slot(slot, /*cancelled=*/false);
        continue;
      }

      slot.pending_root = first_tok;
      slot.gen_started = false;  // Stamp gen_t0 at first actual decode round (excludes subsequent prefill bursts)
      slot.phase = SlotPhase::Decoding;
    }
    return true;
  } catch (const vx::KvInvalidatedError& e) {
    handle_kv_invalidated(e.what());
    return true;
  } catch (const KvPoolExhaustedError& e) {
    std::vector<int> sids;
    sids.reserve(slices.size());
    for (const auto& sl : slices) sids.push_back(sl.slot_id);
    if (!preempt_single_victim_on_kv_exhaustion(e.what(), sids)) {
      for (const auto& sl : slices) {
        finish_slot(slots_[static_cast<size_t>(sl.slot_id)], /*cancelled=*/false, e.what(), 503);
      }
    }
    return true;
  } catch (const std::exception& e) {
    const std::string emsg = e.what();
    if (is_kv_exhausted_message(emsg)) {
      std::vector<int> sids;
      sids.reserve(slices.size());
      for (const auto& sl : slices) sids.push_back(sl.slot_id);
      if (preempt_single_victim_on_kv_exhaustion(emsg, sids)) return true;
    }
    for (const auto& sl : slices) {
      finish_slot(slots_[static_cast<size_t>(sl.slot_id)], /*cancelled=*/false, emsg);
    }
    return true;
  }
}

bool ContinuousBatchScheduler::step_batched_decode() {
  std::vector<int> dec_sids;
  dec_sids.reserve(static_cast<size_t>(max_slots_));
  const int start_sid = (max_slots_ > 0) ? (decode_rr_cursor_ % max_slots_) : 0;
  for (int off = 0; off < max_slots_; ++off) {
    const int i = (start_sid + off) % max_slots_;
    auto& s = slots_[static_cast<size_t>(i)];
    if (s.phase != SlotPhase::Decoding) continue;
    if (s.req.is_cancelled && s.req.is_cancelled()) {
      finish_slot(s, /*cancelled=*/true);
      continue;
    }
    dec_sids.push_back(i);
  }
  if (dec_sids.empty()) return false;

  const int C = static_cast<int>(dec_sids.size());
  const int V = target_.spec().n_vocab;
  const int max_ctx = target_.split_plan().opts.max_context;
  const int logit_cap = std::max(1, target_.max_logit_rows());
  const int engine_eval_cap = std::max(1, std::min(engine::kMaxBatchTokens, target_.max_eval_batch_tokens()));
  const int vram_row_cap =
      vram_graph_buckets_.empty() ? engine_eval_cap : std::max(1, vram_graph_buckets_.back());
  const int base_row_cap = std::max(1, std::min(engine_eval_cap, vram_row_cap));

  // First cap active decode slots by the backend's hard evaluate_batch() token limit (e.g. 32 on GGUF TP).
  if (C > base_row_cap) {
    dec_sids.resize(static_cast<size_t>(base_row_cap));
  }

  bool any_needs_logits = false;
  bool any_wants_dflash = false;
  for (int sid : dec_sids) {
    const auto& s = slots_[static_cast<size_t>(sid)];
    if (s.req.cfg.temperature > 0.0f || s.req.want_logprobs || s.has_grammar ||
        req_has_logit_modifiers(s.req.cfg) || slot_needs_min_tokens_mask(s, 0)) {
      any_needs_logits = true;
    }
    if (use_dflash_batched_ && s.req.cfg.window_size >= 2 &&
        (s.req.max_new_tokens - s.generated_count) > 1 &&
        (max_ctx - target_.slot_seq_len(sid)) > 2) {
      any_wants_dflash = true;
    }
  }

  const int total_row_budget = any_needs_logits
                                   ? std::max(1, std::min(base_row_cap, logit_cap))
                                   : base_row_cap;

  // If active decode slots still exceed total_row_budget (e.g., C > logit_cap when logits are needed), slice cleanly
  // and advance the round-robin cursor so all slots make fair progress without starvation.
  if (static_cast<int>(dec_sids.size()) > total_row_budget) {
    dec_sids.resize(static_cast<size_t>(total_row_budget));
  }
  if (static_cast<int>(dec_sids.size()) < C && max_slots_ > 0) {
    decode_rr_cursor_ = (dec_sids.back() + 1) % max_slots_;
  }

  // Stamp decode start time when each slot enters its first actual decode round (accurate pure_dec!)
  const auto dec_step_t0 = std::chrono::steady_clock::now();
  for (int sid : dec_sids) {
    auto& s = slots_[static_cast<size_t>(sid)];
    if (!s.gen_started) {
      s.gen_t0 = dec_step_t0;
      s.gen_started = true;
    }
  }

  const int eff_C = static_cast<int>(dec_sids.size());
  int max_b_per_slot = std::max(1, total_row_budget / eff_C);
  if (auto_verify_rows_ > 0) {
    max_b_per_slot = std::min(max_b_per_slot, dflash2::auto_slot_window(auto_verify_rows_, eff_C));
  }
  bool run_dflash = use_dflash_batched_ && any_wants_dflash && (max_b_per_slot >= 2);
  const int df_block_cap = (run_dflash && dflash_drafter_) ? dflash_drafter_->block_size() : 1;

  if (target_.uses_paged_kv()) {
    auto compute_step_need_blocks = [&](bool with_dflash) -> int {
      int total_need = 0;
      for (int sid : dec_sids) {
        const auto& s = slots_[static_cast<size_t>(sid)];
        const int cur_len = target_.slot_seq_len(sid);
        const int rem_gen = s.req.max_new_tokens - s.generated_count;
        const bool c1_ddtree_elig =
            (eff_C == 1 && with_dflash && dflash_drafter_ && dflash_drafter_->supports_sparse_proposal() &&
             s.slot_id == 0 && !s.req.want_logprobs && !req_has_logit_modifiers(s.req.cfg));
        const PagedDecodeSlotBudget sb{cur_len, max_ctx, rem_gen, s.req.cfg.window_size, c1_ddtree_elig};
        const int step_adv = compute_paged_decode_step_advance(
            with_dflash, sb, df_block_cap, engine::kMaxSpecWindow, max_b_per_slot);
        total_need += compute_paged_decode_new_blocks(cur_len, step_adv, engine::kKvBlockSize);
      }
      return total_need;
    };

    int need_new_blks = compute_step_need_blocks(run_dflash);
    if (run_dflash && need_new_blks > 0) {
      const engine::PagedKvStats ps = target_.paged_kv_stats();
      if (ps.blocks_total > 0) {
        const int avail = ps.blocks_free + ps.blocks_cached;
        if (avail < need_new_blks) {
          const int need_decode1 = compute_step_need_blocks(/*with_dflash=*/false);
          if (avail >= need_decode1) {
            // Gracefully step down speculation for this step instead of falsely preempting a healthy request.
            run_dflash = false;
            need_new_blks = need_decode1;
          }
        }
      }
    }
    if (!ensure_paged_kv_headroom_or_preempt(need_new_blks, dec_sids)) {
      return true;
    }
  }

  try {
    // 1. Optional Batched DFlash-2 Proposal Pass (or C=1 Full DDTree M=32 with Paged/Radix KV compatibility!)
    std::vector<BatchDraftRequest> df_reqs;
    std::vector<BatchDraftResult> df_outs;
    std::vector<int> slot_df_idx(static_cast<size_t>(eff_C), -1);
    double draft_ms = 0.0;

    bool use_c1_ddtree = false;
    DFlashProposal c1_df_prop{};
    engine::TreeWindow c1_tree{};
    std::vector<JsonGrammarState> c1_node_states;
    std::vector<int32_t> c1_node_stoch;
    if (eff_C == 1 && run_dflash && dflash_drafter_->supports_sparse_proposal()) {
      auto& s0 = slots_[static_cast<size_t>(dec_sids[0])];
      const bool has_mod0 = req_has_logit_modifiers(s0.req.cfg);
      const bool greedy0 = (s0.req.cfg.temperature <= 0.0f);
      const bool gpu_samp0 = (!greedy0) && !has_mod0 &&
                             (s0.req.cfg.top_p >= 1.0f || s0.req.cfg.top_p <= 0.0f) &&
                             (s0.req.cfg.top_k <= 0 || s0.req.cfg.top_k >= V);
      const int rem_gen0 = s0.req.max_new_tokens - s0.generated_count;
      const int rem_ctx0 = max_ctx - target_.slot_seq_len(s0.slot_id) - 1;
      const int win_b0 = std::min({s0.req.cfg.window_size, engine::kMaxSpecWindow, max_b_per_slot,
                                   std::max(1, rem_gen0 + 1), std::max(1, rem_ctx0)});
      const bool ddtree_env = []() {
        if (const char* e = std::getenv("AXD_DDTREE"); e && *e) return std::atoi(e) != 0;
        if (const char* e = std::getenv("VXD_DDTREE"); e && *e) return std::atoi(e) != 0;
        return true;
      }();
      if (ddtree_env && s0.slot_id == 0 && win_b0 >= 2 &&
          !s0.req.want_logprobs && !has_mod0 &&
          (greedy0 || (gpu_samp0 && !slot_needs_min_tokens_mask(s0, 0))) &&
          (dflash_drafter_->block_size() - 1 <= DFlashDdTreeCandidates::kMaxDepth) &&
          (dflash_drafter_->proposal_top_k() <= DFlashDdTreeCandidates::kMaxTopK)) {
        if (dflash_ingest_pending_ && last_decode_was_multi_slot_) {
          ensure_dflash_ingest_synced();
        }
        const int df_run_sz = dflash_drafter_->block_size();
        const int sel_k0 = dflash_drafter_->proposal_top_k();
        std::vector<int32_t> c1_toks(static_cast<size_t>(std::max(df_run_sz, engine::kMaxSpecWindow)), 0);
        std::vector<int32_t> c1_sids(s0.has_grammar ? static_cast<size_t>(df_run_sz * sel_k0) : 0, 0);
        c1_ddtree_buf_.depth = 0;
        c1_ddtree_buf_.top_k = 0;
        c1_ddtree_buf_.has_compat = 0;

        const int c1_depths = dflash2::ddtree_draft_depths(
            df_run_sz, std::min({s0.req.cfg.window_size, engine::kMaxSpecWindow, max_b_per_slot}));
        const auto td0 = std::chrono::steady_clock::now();
        dflash_drafter_->propose_block(s0.pending_root, df_run_sz, c1_toks.data(),
                                       nullptr, 0.0f, 0ULL,
                                       s0.has_grammar ? c1_sids.data() : nullptr, nullptr,
                                       &c1_df_prop, c1_depths, &c1_ddtree_buf_);
        dflash_ingest_pending_ = false;
        const auto td1 = std::chrono::steady_clock::now();
        draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        prof_draft_ms_ += draft_ms;

        if (c1_ddtree_buf_.depth > 0) {
          DFlashTreeBuildInput tbi{};
          tbi.cur_tok = s0.pending_root;
          tbi.prev_root_tok = s0.prev_root_tok;
          tbi.win_budget = win_b0;
          tbi.greedy = greedy0;
          tbi.force_full_chain = false;
          tbi.prose_now = !s0.has_grammar;
          tbi.is_target_offloading =
              (target_.split_plan().host_pinned_dma_bytes + target_.split_plan().host_avx2_ram_bytes) > 0;
          tbi.eff_relax_r = 0.0f;
          tbi.gram_jump_on = true;
          tbi.dflash_suffix_on = false;
          tbi.grammar = s0.req.cfg.grammar;
          tbi.g_state = s0.grammar_state;
          tbi.df_sparse_ids = c1_sids.empty() ? nullptr : c1_sids.data();
          tbi.sel_top_k = sel_k0;
          tbi.suffix_drafter = &s0.suffix_drafter;
          tbi.recycling = nullptr;
          tbi.dms = draft_ms;
          tbi.ema_pred_p0 = s0.ema_pred_p0;
          tbi.ema_true_hit0 = s0.ema_true_hit0;
          tbi.cal_obs = s0.cal_obs;
          tbi.ddtree = &c1_ddtree_buf_;
          tbi.temperature = s0.req.cfg.temperature;

          auto est_ms_fn = [&](int actual_rows) -> double {
            const int b = (actual_rows <= 2) ? 0
                          : ((actual_rows <= 4) ? 1
                             : ((actual_rows <= 8) ? 2
                                : ((actual_rows <= 16) ? 3
                                   : ((actual_rows <= 24) ? 4 : 5))));
            return c1_bucket_ms_[b];
          };
          auto stop_fn = [&](int32_t tk) -> bool { return is_stop_token(s0.req, tk); };
          int prim_len = 0, er_leaf = -1, er_step = -1;
          build_dflash_verification_tree(c1_df_prop, tbi, stop_fn, est_ms_fn,
                                         c1_tree, c1_node_states, c1_node_stoch,
                                         prim_len, er_leaf, er_step);
          if (!c1_tree.tokens.empty()) {
            use_c1_ddtree = true;
          }
        }
      }
    }

    if (run_dflash && !use_c1_ddtree) {
      const int df_block_cap = dflash_drafter_->block_size();
      df_reqs.reserve(static_cast<size_t>(eff_C));
      std::vector<SlotDraftBudget> budgets;
      budgets.reserve(static_cast<size_t>(eff_C));
      for (int i = 0; i < eff_C; ++i) {
        auto& s = slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(i)])];
        const int rem_gen = s.req.max_new_tokens - s.generated_count;
        const int rem_ctx = max_ctx - target_.slot_seq_len(s.slot_id) - 1;
        const int adaptive_b = adaptive_k_.target_B(s.slot_id, /*prose_now=*/false, s.has_grammar);
        const int w_cap = std::min({s.req.cfg.window_size, df_block_cap, max_b_per_slot,
                                    adaptive_b, std::max(1, rem_gen), std::max(1, rem_ctx)});
        if (w_cap >= 2) {
          budgets.push_back(SlotDraftBudget{i, w_cap});
        }
      }
      // Partition heterogeneous prose (low-B) and code/structured (high-B) slots into <= 2 micro-cohorts
      // so prose slots never drag code slots down and code slots never waste verify rows on prose.
      const auto cohorts = partition_mixed_k_cohorts(budgets, mixed_k_cohorts_enabled_, 4);
      const auto td0 = std::chrono::steady_clock::now();
      for (const auto& cohort : cohorts) {
        std::vector<BatchDraftRequest> c_reqs;
        std::vector<BatchDraftResult> c_outs;
        c_reqs.reserve(cohort.slot_indices.size());
        for (int idx_i : cohort.slot_indices) {
          auto& s = slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(idx_i)])];
          const int rem_gen = s.req.max_new_tokens - s.generated_count;
          const int rem_ctx = max_ctx - target_.slot_seq_len(s.slot_id) - 1;
          const int w_cap = std::min({cohort.block_b, s.req.cfg.window_size, df_block_cap,
                                      max_b_per_slot, std::max(1, rem_gen), std::max(1, rem_ctx)});
          if (w_cap >= 2) {
            slot_df_idx[static_cast<size_t>(idx_i)] = static_cast<int>(df_reqs.size());
            BatchDraftRequest dr{};
            dr.slot_id = s.slot_id;
            dr.root_token = s.pending_root;
            dr.verify_size = w_cap;
            dr.temperature = (s.req.cfg.temperature > 0.0f) ? s.req.cfg.temperature : 0.0f;
            dr.rng_seed = s.rng();
            dr.max_draft_out = w_cap - 1;
            adaptive_k_.note_draft_emitted(s.slot_id, dr.max_draft_out, w_cap);
            df_reqs.push_back(dr);
            c_reqs.push_back(dr);
          }
        }
        if (!c_reqs.empty()) {
          dflash_drafter_->propose_batch(c_reqs, c_outs, /*want_proposals=*/false);
          df_outs.insert(df_outs.end(),
                         std::make_move_iterator(c_outs.begin()),
                         std::make_move_iterator(c_outs.end()));
        }
      }
      if (!df_reqs.empty()) {
        dflash_ingest_pending_ = false;  // `propose_batch` runs in FIFO order after async tap ingest & syncs!
        const auto td1 = std::chrono::steady_clock::now();
        draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        prof_draft_ms_ += draft_ms;
      }
    }
    if (!use_c1_ddtree && df_reqs.empty()) {
      ensure_dflash_ingest_synced();
    }

    // 2. Build Batched Verification Windows (`C` slots, total `M <= total_row_budget`)
    std::vector<engine::BatchSeqWindow> windows(static_cast<size_t>(eff_C));
    std::vector<int> row_offsets(static_cast<size_t>(eff_C), 0);
    std::vector<int> kv_pos_before(static_cast<size_t>(eff_C), 0);
    int total_m = 0;

    if (use_c1_ddtree) {
      auto& s = slots_[static_cast<size_t>(dec_sids[0])];
      row_offsets[0] = 0;
      kv_pos_before[0] = target_.slot_seq_len(s.slot_id);
      windows[0].slot_id = s.slot_id;
      windows[0].tokens = c1_tree.tokens;
      windows[0].parent = c1_tree.parent;
      total_m = static_cast<int>(windows[0].tokens.size());
    } else {
      for (int i = 0; i < eff_C; ++i) {
        auto& s = slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(i)])];
        row_offsets[static_cast<size_t>(i)] = total_m;
        kv_pos_before[static_cast<size_t>(i)] = target_.slot_seq_len(s.slot_id);
        auto& w = windows[static_cast<size_t>(i)];
        w.slot_id = s.slot_id;
        w.tokens.push_back(s.pending_root);
        const int di = slot_df_idx[static_cast<size_t>(i)];
        if (di >= 0 && di < static_cast<int>(df_outs.size())) {
          const auto& dout = df_outs[static_cast<size_t>(di)];
          if (s.has_grammar && s.req.cfg.grammar) {
            // Prune draft chain at first token violating JSON grammar so every verified node stays grammar-valid!
            JsonGrammarState gst = s.grammar_state;
            for (int k = 0; k < dout.n_draft; ++k) {
              const int32_t dt = dout.tokens[k];
              if (!s.req.cfg.grammar->is_token_allowed(gst, dt)) break;
              w.tokens.push_back(dt);
              gst = s.req.cfg.grammar->advance(gst, dt);
            }
          } else {
            for (int k = 0; k < dout.n_draft; ++k) {
              w.tokens.push_back(dout.tokens[k]);
            }
          }
        }
        total_m += static_cast<int>(w.tokens.size());
      }
    }

    // 3. Single Batched Target Forward Pass!
    bool any_needs_argmax = false;
    for (int i = 0; i < eff_C; ++i) {
      if (slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(i)])].req.cfg.temperature <= 0.0f) {
        any_needs_argmax = true;
        break;
      }
    }
    std::vector<int32_t> argmax_all(static_cast<size_t>(total_m), 0);
    const auto te0 = std::chrono::steady_clock::now();
    target_.evaluate_batch(windows, any_needs_argmax ? argmax_all.data() : nullptr,
                           /*keep_device_logits=*/any_needs_logits);
    const auto te1 = std::chrono::steady_clock::now();
    const double step_target_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
    prof_target_ms_ += step_target_ms;
    prof_dec_rounds_ += 1;
    prof_dec_slots_sum_ += static_cast<uint64_t>(eff_C);
    prof_dec_m_sum_ += static_cast<uint64_t>(total_m);
    if (use_c1_ddtree && total_m >= 2 && std::isfinite(step_target_ms) &&
        step_target_ms >= 0.25 && step_target_ms <= 5000.0) {
      const int bi = (total_m <= 2) ? 0
                     : ((total_m <= 4) ? 1
                        : ((total_m <= 8) ? 2
                           : ((total_m <= 16) ? 3
                              : ((total_m <= 24) ? 4 : 5))));
      if (c1_bucket_cnt_[bi] == 0) {
        c1_bucket_ms_[bi] = step_target_ms;
      } else {
        const double x = std::min(step_target_ms, 2.0 * c1_bucket_ms_[bi]);
        const double a = (c1_bucket_cnt_[bi] < 4) ? 0.30 : 0.16;
        c1_bucket_ms_[bi] = (1.0 - a) * c1_bucket_ms_[bi] + a * x;
      }
      c1_bucket_cnt_[bi] += 1;
      double rsum = 0.0;
      int rcnt = 0;
      for (int k = 0; k < 6; ++k) {
        if (c1_bucket_cnt_[k] > 0 && c1_bucket_prior_[k] > 0.1) {
          rsum += c1_bucket_ms_[k] / c1_bucket_prior_[k];
          ++rcnt;
        }
      }
      if (rcnt > 0) {
        const double sc = std::clamp(rsum / rcnt, 0.15, 30.0);
        for (int k = 0; k < 6; ++k) {
          if (c1_bucket_cnt_[k] == 0) c1_bucket_ms_[k] = c1_bucket_prior_[k] * sc;
        }
      }
    }

    // 4. Exact 100% Lossless Verification per slot (Greedy + Grammar + SpecInfer Theorem 3.1 T>0 + Logprobs!)
    std::vector<engine::BatchSlotCommit> commits;
    commits.reserve(static_cast<size_t>(eff_C));
    std::vector<BatchTapIngestItem> tap_items;
    if (use_dflash_batched_) tap_items.reserve(static_cast<size_t>(eff_C));

    struct SlotStepEmission {
      std::vector<int32_t> new_toks;
      std::vector<TokenLogprobInfo> new_lps;
      int32_t bonus_tok = 0;
      bool hit_stop = false;
      int accepted_count = 1;
    };
    std::vector<SlotStepEmission> emissions(static_cast<size_t>(eff_C));
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int i = 0; i < eff_C; ++i) {
      auto& s = slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(i)])];
      const auto& w = windows[static_cast<size_t>(i)];
      const int B = static_cast<int>(w.tokens.size());
      const int r0 = row_offsets[static_cast<size_t>(i)];
      const int rem_gen = s.req.max_new_tokens - s.generated_count;
      const int max_accept_draft = std::max(0, std::min(B - 1, rem_gen - 1));
      const SpecConfig& cfg = s.req.cfg;

      engine::BatchSlotCommit cm{};
      cm.slot_id = s.slot_id;
      cm.accepted_nodes.push_back(0);  // root token always committed

      auto& em = emissions[static_cast<size_t>(i)];
      const int di = slot_df_idx[static_cast<size_t>(i)];
      const bool min_tok_active = slot_needs_min_tokens_mask(s, 0);
      const bool has_mod = req_has_logit_modifiers(cfg) ||
                           (min_tok_active && (cfg.temperature > 0.0f || s.req.want_logprobs));
      const bool use_gpu_sampling = (cfg.temperature > 0.0f) && !has_mod &&
                                    (cfg.top_p >= 1.0f) && (cfg.top_k <= 0);

      if (use_c1_ddtree) {
        // 100% Lossless C=1 DDTree Verification (Greedy, Grammar-Guided Greedy, & T>0 GPU SpecInfer Theorem 3.1!)
        int32_t bonus = -1;
        if (cfg.temperature <= 0.0f) {
          int cur_node = 0;
          while (true) {
            int32_t want = argmax_all[static_cast<size_t>(cur_node)];
            if (s.has_grammar && cfg.grammar) {
              if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
              target_.copy_logit_row(cur_node, host_logits_buf_.data());
              want = cfg.grammar->mask_logits(c1_node_states[static_cast<size_t>(cur_node)],
                                              host_logits_buf_.data(), V);
              if (slot_needs_min_tokens_mask(s, static_cast<int>(em.new_toks.size())) &&
                  is_stop_token(s.req, want)) {
                mask_stop_tokens_host(host_logits_buf_.data(), V, s.req, /*has_grammar=*/true);
                want = argmax_host(host_logits_buf_.data(), V);
              }
            } else if (slot_needs_min_tokens_mask(s, static_cast<int>(em.new_toks.size())) &&
                       is_stop_token(s.req, want)) {
              if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
              target_.copy_logit_row(cur_node, host_logits_buf_.data());
              mask_stop_tokens_host(host_logits_buf_.data(), V, s.req, /*has_grammar=*/false);
              want = argmax_host(host_logits_buf_.data(), V);
            }
            if (cur_node == 0 && B >= 2) {
              const double obs_p0 = std::clamp(static_cast<double>(c1_df_prop.probs[0]), 1e-4, 0.9999);
              const double obs_hit0 = (want == c1_df_prop.toks[0]) ? 1.0 : 0.0;
              const double a = (s.cal_obs == 0) ? 0.50 : ((s.cal_obs < 5) ? 0.35 : 0.18);
              s.ema_pred_p0 = (1.0 - a) * s.ema_pred_p0 + a * obs_p0;
              s.ema_true_hit0 = (1.0 - a) * s.ema_true_hit0 + a * obs_hit0;
              ++s.cal_obs;
            }
            int matched_child = -1;
            for (int c = cur_node + 1; c < B; ++c) {
              if (c1_tree.parent[static_cast<size_t>(c)] == cur_node &&
                  c1_tree.tokens[static_cast<size_t>(c)] == want) {
                matched_child = c;
                break;
              }
            }
            if (matched_child >= 0 && static_cast<int>(cm.accepted_nodes.size()) <= max_accept_draft) {
              if (is_stop_token(s.req, want)) {
                bonus = want;
                break;
              }
              cm.accepted_nodes.push_back(matched_child);
              em.new_toks.push_back(want);
              cur_node = matched_child;
            } else {
              bonus = want;
              break;
            }
          }
          em.bonus_tok = bonus;
          em.new_toks.push_back(bonus);
        } else {
          std::vector<float> p_fallback;
          auto stop_fn = [&](int32_t tk) -> bool { return is_stop_token(s.req, tk); };
          verify_specinfer_tree_sample_gpu(
              target_, c1_tree, V, cfg.temperature, cfg.min_p,
              c1_node_stoch.data(), nullptr, nullptr, 0, -1, -1,
              max_accept_draft, cfg.grammar, s.has_grammar ? &c1_node_states : nullptr,
              stop_fn, s.rng, host_logits_buf_, p_fallback, cm.accepted_nodes, bonus);
          for (size_t k = 1; k < cm.accepted_nodes.size(); ++k) {
            em.new_toks.push_back(c1_tree.tokens[static_cast<size_t>(cm.accepted_nodes[k])]);
          }
          em.bonus_tok = bonus;
          em.new_toks.push_back(bonus);
        }
      } else if (cfg.temperature <= 0.0f && !has_mod && !s.has_grammar) {
        // Ultra-fast 100% Exact Lossless Greedy Verification (Zero host logit copy on non-EOS fast path!)
        auto resolve_greedy_tok = [&](int row_idx, int emitted_so_far) -> int32_t {
          int32_t tok = argmax_all[static_cast<size_t>(row_idx)];
          if (slot_needs_min_tokens_mask(s, emitted_so_far) && is_stop_token(s.req, tok)) {
            if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
            target_.copy_logit_row(row_idx, host_logits_buf_.data());
            mask_stop_tokens_host(host_logits_buf_.data(), V, s.req, /*has_grammar=*/false);
            tok = argmax_host(host_logits_buf_.data(), V);
          }
          return tok;
        };
        int32_t bonus = 0;
        bool broke = false;
        for (int step = 0; step < B - 1; ++step) {
          const int32_t pred = resolve_greedy_tok(r0 + step, static_cast<int>(em.new_toks.size()));
          const int32_t cand = w.tokens[static_cast<size_t>(step + 1)];
          if (pred == cand && step < max_accept_draft && !is_stop_token(s.req, cand)) {
            em.new_toks.push_back(cand);
            cm.accepted_nodes.push_back(step + 1);
          } else {
            bonus = pred;
            broke = true;
            break;
          }
        }
        if (!broke) {
          bonus = resolve_greedy_tok(r0 + B - 1, static_cast<int>(em.new_toks.size()));
        }
        em.bonus_tok = bonus;
        em.new_toks.push_back(bonus);
        if (s.req.want_logprobs) {
          em.new_lps.resize(em.new_toks.size());
          for (size_t k = 0; k < em.new_toks.size(); ++k) {
            auto rlp = target_.query_gpu_row_top_logprobs(
                r0 + static_cast<int>(k), em.new_toks[k], s.req.top_logprobs);
            em.new_lps[k].token_id = em.new_toks[k];
            em.new_lps[k].logprob = rlp.chosen_logprob;
            em.new_lps[k].top_logprobs = std::move(rlp.top);
          }
        }
      } else if (use_gpu_sampling && B > 1 && di >= 0 && di < static_cast<int>(df_outs.size())) {
        // 100% Lossless GPU SpecInfer Theorem 3.1 Rejection Sampling (`~384 B` D2H per slot!)
        const auto& dout = df_outs[static_cast<size_t>(di)];
        const bool has_sparse = dflash_drafter_->has_candidate_selector() &&
                                !dout.sparse_cand_ids.empty() && !dout.sparse_cand_probs.empty();
        const int sel_k = dflash_drafter_->selector_top_k();

        engine::GpuLogitQuery q{};
        q.count = B - 1;
        for (int step = 0; step < B - 1; ++step) {
          q.row[step] = step;
          q.tok[step] = w.tokens[static_cast<size_t>(step + 1)];
        }

        std::array<std::shared_ptr<const std::vector<uint64_t>>, engine::kMaxSpecWindow> mask_owners{};
        std::array<const uint64_t*, engine::kMaxSpecWindow> mask_ptrs{};
        std::vector<JsonGrammarState> node_gstates;
        int mask_words = 0;
        if (s.has_grammar && cfg.grammar) {
          node_gstates.resize(static_cast<size_t>(B));
          node_gstates[0] = s.grammar_state;
          for (int m = 1; m < B; ++m) {
            node_gstates[static_cast<size_t>(m)] = cfg.grammar->advance(node_gstates[static_cast<size_t>(m - 1)],
                                                                        w.tokens[static_cast<size_t>(m)]);
          }
          for (int m = 0; m < B; ++m) {
            mask_owners[static_cast<size_t>(m)] =
                cfg.grammar->allowed_bitset_shared(node_gstates[static_cast<size_t>(m)]);
            mask_ptrs[static_cast<size_t>(m)] = mask_owners[static_cast<size_t>(m)]->data();
            mask_words = static_cast<int>(mask_owners[static_cast<size_t>(m)]->size());
          }
        }

        engine::GpuRowProbStats stats{};
        target_.query_gpu_tree_probs_offset(r0, B, cfg.temperature, cfg.min_p, q, stats,
                                            (s.has_grammar && mask_words > 0) ? mask_ptrs.data() : nullptr,
                                            mask_words);

        int32_t bonus = -1;
        int cur_step = 0;
        bool rejected = false;
        for (int step = 0; step < B - 1; ++step) {
          cur_step = step;
          if (s.has_grammar && stats.row_Z[step] <= 1e-30) {
            // Dead grammar fallback
            if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
            target_.copy_logit_row(r0 + step, host_logits_buf_.data());
            bonus = sample_from_host_logits(host_logits_buf_.data(), s, em.new_toks, nullptr);
            rejected = true;
            break;
          }
          const int32_t cand = w.tokens[static_cast<size_t>(step + 1)];
          const float pt = stats.edge_prob[step];
          float qd = 1.0f;
          if (has_sparse && sel_k > 0) {
            qd = 0.0f;
            const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(sel_k);
            for (int j = 0; j < sel_k; ++j) {
              if (dout.sparse_cand_ids[sb + static_cast<size_t>(j)] == cand) {
                qd += dout.sparse_cand_probs[sb + static_cast<size_t>(j)];
              }
            }
          }
          const bool accept = (qd <= 0.0f) ? (pt > 0.0f)
                                           : (u01(s.rng) * static_cast<double>(qd) < static_cast<double>(pt));
          if (accept) {
            if (is_stop_token(s.req, cand) || step >= max_accept_draft) {
              bonus = cand;
              rejected = true;
              break;
            }
            em.new_toks.push_back(cand);
            cm.accepted_nodes.push_back(step + 1);
            cur_step = step + 1;
          } else {
            engine::GpuSparseSub sub{};
            if (has_sparse && sel_k > 0) {
              const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(sel_k);
              build_dedup_sparse_sub_local(dout.sparse_cand_ids.data() + sb,
                                           dout.sparse_cand_probs.data() + sb,
                                           sel_k, V, sub);
            } else if (cand >= 0 && cand < V) {
              sub.ids[0] = cand;
              sub.probs[0] = 2.0f;
              sub.count = 1;
            }
            bonus = target_.sample_gpu_residual_row(
                r0 + step, cfg.temperature, cfg.min_p,
                stats.row_max[step], stats.row_Z[step], sub, u01(s.rng),
                (s.has_grammar && mask_words > 0) ? mask_ptrs[static_cast<size_t>(step)] : nullptr,
                mask_words);
            rejected = true;
            break;
          }
        }
        if (!rejected) {
          // All draft tokens accepted: sample bonus token at leaf row `B - 1`
          if (s.has_grammar && stats.row_Z[B - 1] <= 1e-30) {
            if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
            target_.copy_logit_row(r0 + B - 1, host_logits_buf_.data());
            bonus = sample_from_host_logits(host_logits_buf_.data(), s, em.new_toks, nullptr);
          } else {
            engine::GpuSparseSub empty_sub{};
            bonus = target_.sample_gpu_residual_row(
                r0 + B - 1, cfg.temperature, cfg.min_p,
                stats.row_max[B - 1], stats.row_Z[B - 1], empty_sub, u01(s.rng),
                (s.has_grammar && mask_words > 0) ? mask_ptrs[static_cast<size_t>(B - 1)] : nullptr,
                mask_words);
          }
        }
        (void)cur_step;
        em.bonus_tok = bonus;
        em.new_toks.push_back(bonus);
        if (s.req.want_logprobs) {
          em.new_lps.resize(em.new_toks.size());
          for (size_t k = 0; k < em.new_toks.size(); ++k) {
            if (!s.has_grammar) {
              auto rlp = target_.query_gpu_row_top_logprobs(
                  r0 + static_cast<int>(k), em.new_toks[k], s.req.top_logprobs);
              em.new_lps[k].token_id = em.new_toks[k];
              em.new_lps[k].logprob = rlp.chosen_logprob;
              em.new_lps[k].top_logprobs = std::move(rlp.top);
            } else {
              if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
              target_.copy_logit_row(r0 + static_cast<int>(k), host_logits_buf_.data());
              (void)cfg.grammar->mask_logits(node_gstates[k], host_logits_buf_.data(), V);
              compute_host_logprobs(host_logits_buf_.data(), V, em.new_toks[k], s.req.top_logprobs, em.new_lps[k]);
            }
          }
        }
      } else if (B == 1) {
        // Pure AR slot (supports GPU fast sampling, penalties, top_p/top_k, grammar, logprobs)
        TokenLogprobInfo lp{};
        TokenLogprobInfo* lp_ptr = s.req.want_logprobs ? &lp : nullptr;
        const int32_t tok = sample_from_gpu_row(r0, s, lp_ptr);
        em.bonus_tok = tok;
        em.new_toks.push_back(tok);
        if (s.req.want_logprobs) em.new_lps.push_back(std::move(lp));
      } else {
        // General Host-Logits Lossless Verification (supports penalties, top_p/top_k, logit_bias, grammar)
        if (static_cast<int>(host_logits_buf_.size()) < V) host_logits_buf_.resize(static_cast<size_t>(V));
        const bool has_sparse = (di >= 0 && di < static_cast<int>(df_outs.size()) &&
                                 dflash_drafter_->has_candidate_selector() &&
                                 !df_outs[static_cast<size_t>(di)].sparse_cand_ids.empty());
        const int sel_k = dflash_drafter_ ? dflash_drafter_->selector_top_k() : 0;

        int32_t bonus = -1;
        bool decided = false;
        std::vector<float> probs;
        for (int step = 0; step < B - 1; ++step) {
          target_.copy_logit_row(r0 + step, host_logits_buf_.data());
          apply_logit_modifiers_host(host_logits_buf_.data(), V, cfg, s.gen_counts, s.seen_all, em.new_toks);
          if (s.has_grammar && cfg.grammar) {
            JsonGrammarState st = s.grammar_state;
            for (int32_t t : em.new_toks) st = cfg.grammar->advance(st, t);
            (void)cfg.grammar->mask_logits(st, host_logits_buf_.data(), V);
          }
          if (slot_needs_min_tokens_mask(s, static_cast<int>(em.new_toks.size()))) {
            mask_stop_tokens_host(host_logits_buf_.data(), V, s.req, s.has_grammar);
          }

          const int32_t cand = w.tokens[static_cast<size_t>(step + 1)];
          if (cfg.temperature <= 0.0f) {
            const int32_t pred = argmax_host(host_logits_buf_.data(), V);
            if (pred == cand && step < max_accept_draft && !is_stop_token(s.req, cand)) {
              if (s.req.want_logprobs) {
                TokenLogprobInfo lp{};
                compute_host_logprobs(host_logits_buf_.data(), V, cand, s.req.top_logprobs, lp);
                em.new_lps.push_back(std::move(lp));
              }
              em.new_toks.push_back(cand);
              cm.accepted_nodes.push_back(step + 1);
              continue;
            }
            bonus = pred;
            if (s.req.want_logprobs) {
              TokenLogprobInfo lp{};
              compute_host_logprobs(host_logits_buf_.data(), V, bonus, s.req.top_logprobs, lp);
              em.new_lps.push_back(std::move(lp));
            }
            decided = true;
            break;
          } else {
            softmax_sample_probs_host(host_logits_buf_.data(), V, cfg.temperature,
                                      cfg.top_p, cfg.top_k, cfg.min_p, probs);
            const float pt = (cand >= 0 && cand < V) ? probs[static_cast<size_t>(cand)] : 0.0f;
            float qd = 1.0f;
            if (has_sparse && sel_k > 0) {
              qd = 0.0f;
              const auto& dout = df_outs[static_cast<size_t>(di)];
              const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(sel_k);
              for (int j = 0; j < sel_k; ++j) {
                if (dout.sparse_cand_ids[sb + static_cast<size_t>(j)] == cand) {
                  qd += dout.sparse_cand_probs[sb + static_cast<size_t>(j)];
                }
              }
            }
            const bool accept = (qd <= 0.0f) ? (pt > 0.0f)
                                             : (u01(s.rng) * static_cast<double>(qd) < static_cast<double>(pt));
            if (accept) {
              if (s.req.want_logprobs) {
                TokenLogprobInfo lp{};
                compute_host_logprobs(host_logits_buf_.data(), V, cand, s.req.top_logprobs, lp);
                em.new_lps.push_back(std::move(lp));
              }
              if (is_stop_token(s.req, cand) || step >= max_accept_draft) {
                bonus = cand;
                decided = true;
                break;
              }
              em.new_toks.push_back(cand);
              cm.accepted_nodes.push_back(step + 1);
            } else {
              std::vector<float> p_rem = probs;
              bool ok_res = false;
              if (has_sparse && sel_k > 0) {
                const auto& dout = df_outs[static_cast<size_t>(di)];
                const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(sel_k);
                ok_res = subtract_sparse_q_host(p_rem, dout.sparse_cand_ids.data() + sb,
                                                dout.sparse_cand_probs.data() + sb, sel_k, V);
              } else if (cand >= 0 && cand < V) {
                p_rem[static_cast<size_t>(cand)] = 0.0f;
                double rsum = 0.0;
                for (float v : p_rem) rsum += v;
                if (rsum > 1e-12) {
                  const float inv_r = static_cast<float>(1.0 / rsum);
                  for (float& v : p_rem) v *= inv_r;
                  ok_res = true;
                }
              }
              bonus = sample_cat_host(ok_res ? p_rem : probs, s.rng);
              if (s.req.want_logprobs) {
                TokenLogprobInfo lp{};
                compute_host_logprobs(host_logits_buf_.data(), V, bonus, s.req.top_logprobs, lp);
                em.new_lps.push_back(std::move(lp));
              }
              decided = true;
              break;
            }
          }
        }
        if (!decided) {
          target_.copy_logit_row(r0 + B - 1, host_logits_buf_.data());
          TokenLogprobInfo lp{};
          TokenLogprobInfo* lp_ptr = s.req.want_logprobs ? &lp : nullptr;
          bonus = sample_from_host_logits(host_logits_buf_.data(), s, em.new_toks, lp_ptr);
          if (s.req.want_logprobs) em.new_lps.push_back(std::move(lp));
        }
        em.bonus_tok = bonus;
        em.new_toks.push_back(bonus);
      }

      em.accepted_count = static_cast<int>(cm.accepted_nodes.size());

      if (use_dflash_batched_) {
        BatchTapIngestItem ti{};
        ti.slot_id = s.slot_id;
        ti.start_pos = kv_pos_before[static_cast<size_t>(i)];
        ti.row_indices.reserve(cm.accepted_nodes.size());
        for (int32_t local_idx : cm.accepted_nodes) {
          ti.row_indices.push_back(r0 + local_idx);
        }
        tap_items.push_back(std::move(ti));
      }

      commits.push_back(std::move(cm));
    }

    // 5. Overlap Async DFlash-2 Tap Ingest (on DFlash stream) with Target KV Commit (on compute stream) + CPU Emission!
    if (use_dflash_batched_ && !tap_items.empty()) {
      const auto tt0 = std::chrono::steady_clock::now();
      dflash_drafter_->ingest_batch_indexed_taps(target_.tap_buffer_bf16(), tap_items, /*sync_after=*/false);
      dflash_ingest_pending_ = true;
      last_decode_was_multi_slot_ = (eff_C > 1);
      const auto tt1 = std::chrono::steady_clock::now();
      prof_tap_ms_ += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
    }
    const auto tc0 = std::chrono::steady_clock::now();
    target_.commit_batch_paths(commits);
    const auto tc1 = std::chrono::steady_clock::now();
    prof_commit_ms_ += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    // 6. Emit tokens, update prefix cache, and retire finished slots!
    uint64_t step_accepted_total = 0;
    for (int i = 0; i < eff_C; ++i) {
      auto& s = slots_[static_cast<size_t>(dec_sids[static_cast<size_t>(i)])];
      const auto& w = windows[static_cast<size_t>(i)];
      const auto& cm = commits[static_cast<size_t>(i)];
      auto& em = emissions[static_cast<size_t>(i)];

      // Record exact committed tokens (matches target_.slot_seq_len(s.slot_id) 1:1!)
      std::vector<int32_t> newly_committed;
      newly_committed.reserve(cm.accepted_nodes.size());
      for (int32_t local_idx : cm.accepted_nodes) {
        const int32_t t = w.tokens[static_cast<size_t>(local_idx)];
        s.committed_tokens.push_back(t);
        s.suffix_drafter.append(t);
        s.prev_root_tok = t;
        newly_committed.push_back(t);
      }
      if (target_.uses_paged_kv() && !newly_committed.empty()) {
        target_.commit_slot_prefix_tokens(s.slot_id, newly_committed, s.cacheable);
      }

      s.res.spec.rounds += 1;
      s.res.spec.total_accepted += static_cast<uint64_t>(em.accepted_count);
      s.res.spec.draft_ms += (eff_C > 0) ? (draft_ms / static_cast<double>(eff_C)) : 0.0;
      step_accepted_total += static_cast<uint64_t>(em.accepted_count);
      if (run_dflash && slot_df_idx[static_cast<size_t>(i)] >= 0) {
        (void)adaptive_k_.observe_commit(s.slot_id, em.accepted_count, std::nullopt, s.has_grammar);
      }

      bool slot_done = false;
      bool slot_cancelled = false;

      for (size_t k = 0; k < em.new_toks.size(); ++k) {
        const int32_t tok = em.new_toks[k];
        s.res.spec.tokens.push_back(tok);
        s.generated_count += 1;
        s.gen_counts[tok] += 1;
        if (std::abs(s.req.cfg.repetition_penalty - 1.0f) > 1e-6f) s.seen_all.insert(tok);
        if (s.has_grammar && s.req.cfg.grammar) {
          s.grammar_state = s.req.cfg.grammar->advance(s.grammar_state, tok);
        }

        if (is_stop_token(s.req, tok)) {
          s.res.spec.hit_stop_token = true;
          slot_done = true;
          break;
        }

        const TokenLogprobInfo* lp_ptr =
            (s.req.want_logprobs && k < em.new_lps.size()) ? &em.new_lps[k] : nullptr;
        if (lp_ptr) s.res.logprobs.push_back(*lp_ptr);

        if (s.req.on_token) {
          if (!s.req.on_token(tok, lp_ptr)) {
            s.res.spec.stopped_by_callback = true;
            slot_cancelled = (s.req.is_cancelled && s.req.is_cancelled());
            slot_done = true;
            break;
          }
        }

        if (s.generated_count >= s.req.max_new_tokens) {
          slot_done = true;
          break;
        }
      }

      if (!slot_done && target_.slot_seq_len(s.slot_id) + 1 >= max_ctx) {
        slot_done = true;
      }

      if (slot_done) {
        finish_slot(s, slot_cancelled);
      } else {
        s.pending_root = em.bonus_tok;
      }
    }

    {
      std::lock_guard<std::mutex> lk(snap_mu_);
      metrics_.decode_steps_total += 1;
      metrics_.batch_slot_steps_total += static_cast<uint64_t>(eff_C);
      metrics_.spec_rounds_total += static_cast<uint64_t>(eff_C);
      metrics_.spec_accepted_total += step_accepted_total;
    }
    return true;
  } catch (const vx::KvInvalidatedError& e) {
    handle_kv_invalidated(e.what());
    return true;
  } catch (const KvPoolExhaustedError& e) {
    if (!preempt_single_victim_on_kv_exhaustion(e.what(), dec_sids)) {
      for (int sid : dec_sids) {
        isolate_cleanup_step([&]() { finish_slot(slots_[static_cast<size_t>(sid)], /*cancelled=*/false, e.what(), 503); });
      }
    }
    return true;
  } catch (const std::exception& e) {
    const std::string emsg = e.what();
    if (is_kv_exhausted_message(emsg) && preempt_single_victim_on_kv_exhaustion(emsg, dec_sids)) {
      return true;
    }
    for (int sid : dec_sids) {
      isolate_cleanup_step([&]() { finish_slot(slots_[static_cast<size_t>(sid)], /*cancelled=*/false, emsg); });
    }
    return true;
  } catch (...) {
    for (int sid : dec_sids) {
      isolate_cleanup_step([&]() { finish_slot(slots_[static_cast<size_t>(sid)], /*cancelled=*/false, "step_batched_decode: unknown exception"); });
    }
    return true;
  }
}

int ContinuousBatchScheduler::pick_paged_kv_preemption_victim(const std::vector<int>& preferred_sids) const {
  int victim = -1;
  size_t best_kv = 0;
  uint64_t best_req_id = 0;
  auto consider = [&](int sid) {
    if (sid < 0 || sid >= max_slots_) return;
    const auto& s = slots_[static_cast<size_t>(sid)];
    if (s.phase == SlotPhase::Idle) return;
    const size_t kv_len = s.committed_tokens.size();
    if (victim < 0 || kv_len > best_kv || (kv_len == best_kv && s.req_id > best_req_id)) {
      victim = sid;
      best_kv = kv_len;
      best_req_id = s.req_id;
    }
  };
  for (int sid : preferred_sids) consider(sid);
  if (victim < 0) {
    for (int sid = 0; sid < max_slots_; ++sid) consider(sid);
  }
  return victim;
}

bool ContinuousBatchScheduler::preempt_single_victim_on_kv_exhaustion(const std::string& reason,
                                                                      const std::vector<int>& preferred_sids) {
  const int victim = pick_paged_kv_preemption_victim(preferred_sids);
  if (victim < 0) return false;
  KvPoolExhaustedError err(
      "kv_pool_exhausted: paged KV pool exhausted; preempted slot " + std::to_string(victim) + " (" + reason + ")",
      victim);
  isolate_cleanup_step([&]() { finish_slot(slots_[static_cast<size_t>(victim)], /*cancelled=*/false, err.what(), 503); });
  return true;
}

bool ContinuousBatchScheduler::ensure_paged_kv_headroom_or_preempt(int needed_new_blocks,
                                                                   const std::vector<int>& preferred_sids) {
  if (!target_.uses_paged_kv() || needed_new_blocks <= 0) return true;
  const engine::PagedKvStats ps = target_.paged_kv_stats();
  if (ps.blocks_total <= 0) return true;
  const int avail = ps.blocks_free + ps.blocks_cached;
  if (avail >= needed_new_blocks) return true;
  const std::string detail = "need " + std::to_string(needed_new_blocks) + " blocks, avail " + std::to_string(avail);
  (void)preempt_single_victim_on_kv_exhaustion(detail, preferred_sids);
  return false;
}

void ContinuousBatchScheduler::finish_slot(ActiveSlot& slot, bool cancelled, const std::string& error_msg, int http_status) {
  const int sid = slot.slot_id;
  if (slot.gen_started) {
    const auto now = std::chrono::steady_clock::now();
    slot.res.spec.gen_ms = std::chrono::duration<double, std::milli>(now - slot.gen_t0).count();
  }
  slot.res.spec.committed_kv_len = static_cast<int>(slot.committed_tokens.size());
  slot.res.cancelled = cancelled;
  if (http_status > 0) {
    slot.res.http_status = http_status;
  } else if (!error_msg.empty() && is_kv_exhausted_message(error_msg)) {
    slot.res.http_status = 503;
  }
  slot.res.error = error_msg;

  // Save prefix history for future prefix-affinity & DFlash D2D reuse
  if (error_msg.empty()) {
    if (slot.req.cfg.mm_spans.empty()) {
      slot_last_tokens_[static_cast<size_t>(sid)] = slot.committed_tokens;
      slot_last_had_mm_[static_cast<size_t>(sid)] = false;
      slot_last_mm_sigs_[static_cast<size_t>(sid)].clear();
    } else {
      // Non-fast-path (e.g., logprobs / min_tokens) multimodal completions invalidate slot prefix history
      // so stale image signatures from an earlier fast-path turn can never match overwritten KV.
      slot_last_tokens_[static_cast<size_t>(sid)].clear();
      slot_last_had_mm_[static_cast<size_t>(sid)] = true;
      slot_last_mm_sigs_[static_cast<size_t>(sid)].clear();
    }
  } else {
    slot_last_tokens_[static_cast<size_t>(sid)].clear();
    slot_last_had_mm_[static_cast<size_t>(sid)] = false;
    slot_last_mm_sigs_[static_cast<size_t>(sid)].clear();
  }

  // Isolate GPU KV / DFlash cleanup failures so secondary CUDA exceptions can NEVER bypass
  // handle completion or escape worker_loop() into std::terminate()!
  isolate_cleanup_step([&]() {
    if (target_.uses_paged_kv()) {
      target_.release_slot_kv(sid);
    } else if (!error_msg.empty()) {
      ensure_dflash_ingest_synced();
      target_.reset_slot_kv(sid);
      if (use_dflash_batched_) dflash_drafter_->reset_slot_kv(sid);
    }
  });

  {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (!error_msg.empty()) metrics_.requests_failed += 1;
    else if (cancelled) metrics_.requests_cancelled += 1;
    else metrics_.requests_completed += 1;
    metrics_.prompt_tokens_total += slot.req.prompt_tokens.size();
    metrics_.cached_prefix_tokens_total += static_cast<uint64_t>(std::max(0, slot.reused_prefix));
    metrics_.generated_tokens_total += slot.res.spec.tokens.size();
  }

  auto handle = std::move(slot.handle);
  auto result = std::move(slot.res);
  adaptive_k_.reset_slot(sid);
  slot = ActiveSlot{};
  slot.slot_id = sid;
  slot.phase = SlotPhase::Idle;

  if (handle) handle->finish(std::move(result));
}

void ContinuousBatchScheduler::handle_kv_invalidated(const std::string& error_msg) {
  try {
    ensure_dflash_ingest_synced();
  } catch (...) {
    dflash_ingest_pending_ = false;
  }
  for (int sid = 0; sid < max_slots_; ++sid) {
    auto& s = slots_[static_cast<size_t>(sid)];
    if (s.phase != SlotPhase::Idle) {
      finish_slot(s, /*cancelled=*/false, error_msg);
    }
    slot_last_tokens_[static_cast<size_t>(sid)].clear();
    slot_last_had_mm_[static_cast<size_t>(sid)] = false;
    slot_last_mm_sigs_[static_cast<size_t>(sid)].clear();
    if (dflash_drafter_) {
      try {
        dflash_drafter_->reset_slot_kv(sid);
      } catch (...) {
      }
    }
  }
  if (companion_drafter_) {
    try {
      companion_drafter_->reset_kv();
    } catch (...) {
    }
  }
  publish_snapshots();
}

void ContinuousBatchScheduler::publish_snapshots() {
  int active = 0, prefilling = 0, decoding = 0;
  std::vector<SlotSnapshot> snaps(static_cast<size_t>(max_slots_));
  for (int i = 0; i < max_slots_; ++i) {
    const auto& s = slots_[static_cast<size_t>(i)];
    auto& out = snaps[static_cast<size_t>(i)];
    out.slot_id = i;
    out.active = (s.phase != SlotPhase::Idle);
    if (s.phase == SlotPhase::Idle) {
      out.state = "idle";
    } else if (s.phase == SlotPhase::Prefilling) {
      out.state = "prefilling";
      ++active;
      ++prefilling;
    } else {
      out.state = "decoding";
      ++active;
      ++decoding;
    }
    out.request_id = s.req_id;
    out.prompt_tokens = static_cast<int>(s.req.prompt_tokens.size());
    out.prefilled_tokens = s.prefill_cursor;
    out.reused_prefix_tokens = s.reused_prefix;
    out.generated_tokens = s.generated_count;
    out.max_new_tokens = s.req.max_new_tokens;
    out.kv_len = out.active ? static_cast<int>(s.committed_tokens.size()) : 0;
  }
  const engine::PagedKvStats pstats = target_.paged_kv_stats();

  std::lock_guard<std::mutex> lk(snap_mu_);
  cached_slots_ = std::move(snaps);
  metrics_.active_slots = active;
  metrics_.prefilling_slots = prefilling;
  metrics_.decoding_slots = decoding;
  metrics_.paged_kv = pstats;
}

void ContinuousBatchScheduler::worker_loop() {
  std::string fatal_msg;
  try {
  while (true) {
    bool any_active = false;
    for (const auto& s : slots_) {
      if (s.phase != SlotPhase::Idle) {
        any_active = true;
        break;
      }
    }

    bool has_pending_emb = false;
    bool has_pending_job = false;
    {
      std::unique_lock<std::mutex> lk(q_mu_);
      if (!any_active && pending_jobs_.empty() && pending_embeddings_.empty()) {
        if (stop_) break;
        q_cv_.wait(lk, [&]() {
          return stop_ || !pending_jobs_.empty() || !pending_embeddings_.empty();
        });
        if (stop_ && pending_jobs_.empty() && pending_embeddings_.empty()) break;
      }
      has_pending_emb = !pending_embeddings_.empty();
      has_pending_job = !pending_jobs_.empty();
    }

    // 1. Drain pending embeddings whenever slot 0 is idle (zero KV clobber!)
    if (has_pending_emb) {
      process_embeddings_if_ready();
    }

    // 2. Single-slot fast path when `max_slots == 1 && !uses_paged_kv()` and next job doesn't request logprobs
    if (max_slots_ == 1 && !target_.uses_paged_kv() && !any_active && has_pending_job) {
      PendingJob single_job;
      bool take_fast = false;
      {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (!pending_jobs_.empty() && !pending_jobs_.front().req.want_logprobs &&
            pending_jobs_.front().req.cfg.min_tokens <= 0) {
          single_job = std::move(pending_jobs_.front());
          pending_jobs_.pop_front();
          take_fast = true;
        }
      }
      if (take_fast) {
        active_fast_handle_ = single_job.handle;
        run_single_slot_fast(single_job);
        active_fast_handle_.reset();
        continue;
      }
    }

    // 3. Admit pending requests into free slots (holding slot 0 if an embedding is queued)
    bool emb_waiting = false;
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      emb_waiting = !pending_embeddings_.empty();
    }
    admit_pending_jobs(/*hold_slot0_for_embedding=*/emb_waiting);

    // 4. Batched Prefill + Anti-Stagger Burst Coalescing + Chunked Prefill Interleaving:
    //    - When NO slot is actively decoding (`had_decoders == false`, fresh burst arrival!), drain up to 4
    //      batched prefill passes if total remaining burst prompt tokens fit in `<= 4 * prefill_chunk_size_`.
    //      This prevents the catastrophic stagger where Slot 0 finishes before Slot 15 even enters decode!
    //    - Once any slot is actively decoding (`had_decoders == true`), run at most ONE batched prefill pass
    //      per tick so active streaming decode clients keep smooth ITL.
    bool had_decoders = false;
    for (const auto& s : slots_) {
      if (s.phase == SlotPhase::Decoding) { had_decoders = true; break; }
    }

    bool did_prefill = step_batched_prefill();
    if (did_prefill && !had_decoders) {
      const int max_burst_iters = std::max(16, max_slots_);
      for (int burst_it = 1; burst_it < max_burst_iters; ++burst_it) {
        {
          std::lock_guard<std::mutex> lk(q_mu_);
          emb_waiting = !pending_embeddings_.empty();
        }
        admit_pending_jobs(/*hold_slot0_for_embedding=*/emb_waiting);
        int rem_pf_slots = 0;
        int max_rem_slot = 0;
        for (const auto& s : slots_) {
          if (s.phase == SlotPhase::Prefilling) {
            ++rem_pf_slots;
            max_rem_slot = std::max(max_rem_slot, static_cast<int>(s.req.prompt_tokens.size()) - s.prefill_cursor);
          }
        }
        // Coalesce entire simultaneous short/medium prompt burst so all slots enter Round 1 decode in lockstep,
        // while immediately interleaving whenever any long prompt (> prefill_chunk_size_) is present!
        if (rem_pf_slots == 0 || max_rem_slot > prefill_chunk_size_) break;
        if (!step_batched_prefill()) break;
      }
    }

    const bool did_decode = step_batched_decode();

    if (did_prefill || did_decode) {
      publish_snapshots();
      if (batch_prof_enabled_) {
        bool now_active = false;
        for (const auto& s : slots_) {
          if (s.phase != SlotPhase::Idle) { now_active = true; break; }
        }
        if (!now_active) {
          bool q_empty = false;
          {
            std::lock_guard<std::mutex> lk(q_mu_);
            q_empty = pending_jobs_.empty();
          }
          if (q_empty) maybe_print_batch_profile();
        }
      }
    }

    if (stop_) {
      bool still_active = false;
      for (const auto& s : slots_) {
        if (s.phase != SlotPhase::Idle) { still_active = true; break; }
      }
      if (!still_active) {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (pending_jobs_.empty() && pending_embeddings_.empty()) break;
      }
    }
  }
  } catch (const std::exception& e) {
    fatal_msg = std::string("Scheduler fatal error: ") + e.what();
  } catch (...) {
    fatal_msg = "Scheduler fatal error: unknown exception";
  }

  if (!fatal_msg.empty()) {
    {
      std::lock_guard<std::mutex> lk(q_mu_);
      fatal_error_msg_ = fatal_msg;
      stop_ = true;
    }
    fatal_failed_.store(true, std::memory_order_release);
    if (active_fast_handle_) {
      auto h = std::move(active_fast_handle_);
      isolate_cleanup_step([&]() {
        BatchJobResult r;
        r.error = fatal_msg;
        h->finish(std::move(r));
      });
    }
    if (active_emb_handle_) {
      auto eh = std::move(active_emb_handle_);
      isolate_cleanup_step([&]() {
        EmbeddingResult r;
        r.error = fatal_msg;
        eh->finish(std::move(r));
      });
    }
    for (auto& s : slots_) {
      if (s.phase != SlotPhase::Idle || s.handle) {
        isolate_cleanup_step([&]() { finish_slot(s, /*cancelled=*/false, fatal_msg); });
        // Guarantee handle completion even if anything inside finish_slot threw before handle->finish()!
        if (s.handle) {
          auto h = std::move(s.handle);
          s.phase = SlotPhase::Idle;
          isolate_cleanup_step([&]() {
            BatchJobResult r;
            r.error = fatal_msg;
            h->finish(std::move(r));
          });
        }
      }
    }
    isolate_cleanup_step([&]() { publish_snapshots(); });
  }

  // Drain any unstarted jobs on stop or fatal failure (strictly exception-isolated!)
  std::deque<PendingJob> rem_jobs;
  std::deque<PendingEmbedding> rem_embs;
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    rem_jobs.swap(pending_jobs_);
    rem_embs.swap(pending_embeddings_);
  }
  const std::string drain_err = fatal_msg.empty() ? std::string("Scheduler stopped") : fatal_msg;
  const bool is_cancel = fatal_msg.empty();
  for (auto& j : rem_jobs) {
    isolate_cleanup_step([&]() {
      BatchJobResult r;
      r.cancelled = is_cancel;
      r.error = drain_err;
      if (j.handle) j.handle->finish(std::move(r));
    });
  }
  for (auto& e : rem_embs) {
    isolate_cleanup_step([&]() {
      EmbeddingResult r;
      r.cancelled = is_cancel;
      r.error = drain_err;
      if (e.handle) e.handle->finish(std::move(r));
    });
  }
}

}  // namespace axd::spec
