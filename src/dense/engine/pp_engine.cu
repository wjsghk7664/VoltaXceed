// Multi-GPU Pipeline Parallelism (`PP`) polymorphic EngineBackend wrapper (`src/dense/engine/pp_engine.cu`).
// Shards contiguous transformer layers across heterogeneous or homogeneous GPUs (`GgufEngineBackend` or
// `Fitq1EngineBackend`) and streams only `[M, n_embd]` FP32 hidden activations across stage boundaries via
// portable pinned bounce buffers, while keeping DFlash cleanly guarded (`supports_dflash() == false`).
#include "dense/engine/pp_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "arch/rank_route.h"
#include "core/error.h"
#include "gpu/device_ctx.cuh"
#include "multi/peer_link_policy.h"

namespace axd::engine {

namespace {

class PipelineEngineBackend final : public EngineBackend {
 public:
  PipelineEngineBackend(std::vector<std::unique_ptr<EngineBackend>> stages,
                        const plan::SplitPlan& full_plan)
      : stages_(std::move(stages)), full_plan_(full_plan) {
    if (stages_.empty()) vx::fail("PipelineEngineBackend: empty stages");
    int min_mb = stages_.front()->stats().max_batch;
    for (const auto& st : stages_) min_mb = std::min(min_mb, st->stats().max_batch);
    stats_.max_batch = std::max(1, min_mb);
    ensure_pinned_bounce(static_cast<size_t>(std::max(kPrefillChunkSize, stats_.max_batch)) *
                         static_cast<size_t>(stages_.front()->spec().n_embd));
    std::string link_summary;
    for (size_t i = 0; i + 1 < stages_.size(); ++i) {
      const auto lk = vx::multi::probe_live_pair_link(stages_[i]->device(), stages_[i + 1]->device(), false);
      if (!link_summary.empty()) link_summary += ", ";
      link_summary += "s" + std::to_string(i) + "->s" + std::to_string(i + 1) + ":" +
                      vx::multi::peer_link_kind_name(lk.kind);
    }
    if (link_summary.empty()) link_summary = "PinnedHostBounce(single-stage)";
    if (!full_plan_.route_summary.ranks.empty()) {
      const std::string rep = full_plan_.route_summary.format_report("Dense Pipeline", link_summary.c_str());
      std::fwrite(rep.data(), 1, rep.size(), stderr);
    } else {
      std::vector<vx::arch::RankRoute> routes;
      routes.reserve(stages_.size());
      for (size_t i = 0; i < stages_.size(); ++i) {
        const int dev = stages_[i]->device();
        const auto info = vx::gpu::query_device_exec_info(dev);
        routes.push_back(vx::arch::resolve_rank_route(
            vx::arch::ModelFamily::Dense, static_cast<int>(i), dev,
            info.cc_major, info.cc_minor, info.sm_count, info.max_optin_smem));
      }
      const auto cs = vx::arch::summarize_cluster_routes(std::move(routes), /*deterministic_fp32=*/true);
      const std::string rep = cs.format_report("Dense Pipeline", link_summary.c_str());
      std::fwrite(rep.data(), 1, rep.size(), stderr);
    }
  }

  ~PipelineEngineBackend() override {
    if (h_bounce_a_) {
      (void)cudaFreeHost(h_bounce_a_);
      h_bounce_a_ = nullptr;
    }
    if (h_bounce_b_) {
      (void)cudaFreeHost(h_bounce_b_);
      h_bounce_b_ = nullptr;
    }
  }

  void reset_kv() override {
    for (auto& s : stages_) s->reset_kv();
  }
  void truncate_kv(int n) override {
    for (auto& s : stages_) s->truncate_kv(n);
  }
  bool can_reuse_kv_prefix(int p) const override {
    for (const auto& s : stages_) {
      if (!s->can_reuse_kv_prefix(p)) return false;
    }
    return true;
  }
  int seq_len() const override { return stages_.front()->seq_len(); }
  int max_slots() const override { return stages_.front()->max_slots(); }
  void reset_slot_kv(int sid) override {
    for (auto& s : stages_) s->reset_slot_kv(sid);
  }
  void truncate_slot_kv(int sid, int n) override {
    for (auto& s : stages_) s->truncate_slot_kv(sid, n);
  }
  bool can_reuse_slot_kv_prefix(int sid, int p) const override {
    for (const auto& s : stages_) {
      if (!s->can_reuse_slot_kv_prefix(sid, p)) return false;
    }
    return true;
  }
  int slot_seq_len(int sid) const override { return stages_.front()->slot_seq_len(sid); }
  int max_logit_rows() const override { return stages_.back()->max_logit_rows(); }
  int max_eval_batch_tokens() const override {
    int cap = kMaxBatchTokens;
    for (const auto& s : stages_) cap = std::min(cap, s->max_eval_batch_tokens());
    return cap;
  }
  int device() const override { return stages_.front()->device(); }
  bool uses_int8_kv() const override { return stages_.front()->uses_int8_kv(); }
  bool uses_fp4_kv() const override { return stages_.front()->uses_fp4_kv(); }
  int kv_xq_bits() const override { return stages_.front()->kv_xq_bits(); }
  bool uses_paged_kv() const override { return stages_.front()->uses_paged_kv(); }
  PagedKvStats paged_kv_stats() const override { return stages_.front()->paged_kv_stats(); }
  int slot_allocated_kv_blocks(int slot_id) const override { return stages_.front()->slot_allocated_kv_blocks(slot_id); }
  int prepare_slot_prefix(int sid, std::span<const int32_t> toks, bool allow_share) override {
    int shared = stages_.front()->prepare_slot_prefix(sid, toks, allow_share);
    for (size_t i = 1; i < stages_.size(); ++i) {
      const int si = stages_[i]->prepare_slot_prefix(sid, toks, allow_share);
      if (si != shared) {
        for (auto& st : stages_) (void)st->prepare_slot_prefix(sid, toks, false);
        return 0;
      }
    }
    return shared;
  }
  void commit_slot_prefix_tokens(int sid, std::span<const int32_t> toks, bool cacheable) override {
    for (auto& s : stages_) s->commit_slot_prefix_tokens(sid, toks, cacheable);
  }
  void release_slot_kv(int sid) override {
    for (auto& s : stages_) s->release_slot_kv(sid);
  }
  const model::DenseModelSpec& spec() const override { return stages_.front()->spec(); }
  const plan::SplitPlan& split_plan() const override { return full_plan_; }
  const EngineStats& stats() const override { return stats_; }

  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool,
                         bool l2_normalize) override {
    if (tokens.empty() || !out_embd) vx::fail("PipelineEngineBackend::extract_embedding: invalid args");
    const int max_ctx = full_plan_.opts.max_context;
    if (max_ctx > 0 && static_cast<int64_t>(tokens.size()) > static_cast<int64_t>(max_ctx)) {
      vx::fail("PipelineEngineBackend::extract_embedding: tokens {} > max_context {}", tokens.size(), max_ctx);
    }
    reset_slot_kv(0);
    if (uses_paged_kv()) (void)prepare_slot_prefix(0, tokens, false);
    const int d = spec().n_embd;
    const size_t chunk_cap = static_cast<size_t>(std::max(1, stats_.max_batch));
    std::vector<double> acc(static_cast<size_t>(d), 0.0);
    try {
      for (size_t off = 0; off < tokens.size(); off += chunk_cap) {
        const size_t chunk = std::min<size_t>(chunk_cap, tokens.size() - off);
        const bool is_last = (off + chunk == tokens.size());
        ensure_pinned_bounce(chunk * static_cast<size_t>(d));
        for (size_t i = 0; i < stages_.size(); ++i) {
          const bool is_first = (i == 0);
          const bool is_final = (i + 1 == stages_.size());
          const float* in_p = is_first ? nullptr : ((i & 1u) ? bounce_a_ptr() : bounce_b_ptr());
          float* out_p = (i & 1u) ? bounce_b_ptr() : bounce_a_ptr();
          stages_[i]->pipeline_extract_hidden(tokens.subspan(off, chunk), in_p, out_p, is_final);
        }
        const float* final_h = ((stages_.size() - 1) & 1u) ? bounce_b_ptr() : bounce_a_ptr();
        if (mean_pool) {
          for (size_t m = 0; m < chunk; ++m) {
            for (int k = 0; k < d; ++k) acc[static_cast<size_t>(k)] += final_h[m * static_cast<size_t>(d) + k];
          }
        } else if (is_last) {
          for (int k = 0; k < d; ++k) acc[static_cast<size_t>(k)] = final_h[(chunk - 1) * static_cast<size_t>(d) + k];
        }
      }
    } catch (...) {
      reset_all_stages_nothrow();
      throw;
    }
    reset_slot_kv(0);
    const double scale = mean_pool ? (1.0 / static_cast<double>(tokens.size())) : 1.0;
    for (int k = 0; k < d; ++k) out_embd[k] = static_cast<float>(acc[static_cast<size_t>(k)] * scale);
    if (l2_normalize) {
      double sq = 0.0;
      for (int k = 0; k < d; ++k) sq += static_cast<double>(out_embd[k]) * out_embd[k];
      if (sq > 1e-24) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (int k = 0; k < d; ++k) out_embd[k] *= inv;
      }
    }
  }

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans,
                  bool keep_device_logits) override {
    return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, keep_device_logits);
  }

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out,
                       std::span<const MultimodalEmbedSpan> mm_spans,
                       bool keep_device_logits) override {
    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const int d = spec().n_embd;
    const size_t pf_cap = static_cast<size_t>(std::max(1, stats_.max_batch));
    validate_prefill_mm_spans(spec().family, d, prompt_tokens.size(), pf_cap, mm_spans);
    std::vector<MultimodalEmbedSpan> chunk_mm;
    for (size_t off = 0; off < prompt_tokens.size();) {
      const size_t chunk = plan_prefill_chunk_size(
          spec().family, off, prompt_tokens.size(), slot_seq_len(slot_id), pf_cap, false, mm_spans);
      const bool is_last = (off + chunk == prompt_tokens.size());
      chunk_mm.clear();
      const int c_lo = static_cast<int>(off);
      const int c_hi = c_lo + static_cast<int>(chunk);
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(c_lo, sp.token_offset);
        const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          chunk_mm.push_back(MultimodalEmbedSpan{
              s_lo - c_lo, s_hi - s_lo,
              sp.embeds_f32 + static_cast<size_t>(s_lo - sp.token_offset) * static_cast<size_t>(d),
              d, static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(d)});
        }
      }
      ensure_pinned_bounce(chunk * static_cast<size_t>(d));
      for (size_t i = 0; i < stages_.size(); ++i) {
        const bool is_first = (i == 0);
        const bool is_final = (i + 1 == stages_.size());
        const float* in_p = is_first ? nullptr : ((i & 1u) ? bounce_a_ptr() : bounce_b_ptr());
        float* out_p = is_final ? nullptr : ((i & 1u) ? bounce_b_ptr() : bounce_a_ptr());
        try {
          stages_[i]->pipeline_prefill_chunk(slot_id, prompt_tokens.subspan(off, chunk), chunk_mm,
                                             in_p, out_p, is_last, is_last,
                                             is_final ? last_logits_out : nullptr,
                                             is_final && keep_device_logits,
                                             is_final ? &next_tok : nullptr);
        } catch (const vx::KvInvalidatedError&) {
          reset_all_stages_nothrow();
          throw;
        } catch (const std::exception& e) {
          if (i > 0 || off > 0) {
            reset_all_stages_nothrow();
            vx::fail_kv_invalidated("PipelineEngineBackend::prefill_slot: stage {} failed mid-prefill ({}); "
                                    "all pipeline stages reset", i, e.what());
          }
          throw;
        } catch (...) {
          if (i > 0 || off > 0) {
            reset_all_stages_nothrow();
            vx::fail_kv_invalidated("PipelineEngineBackend::prefill_slot: stage {} failed mid-prefill; "
                                    "all pipeline stages reset", i);
          }
          throw;
        }
      }
      off += chunk;
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.prefill_tokens += prompt_tokens.size();
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  int32_t decode_one(int32_t token_id, float* logits_out, bool keep_device_logits) override {
    BatchSeqWindow w;
    w.slot_id = 0;
    w.tokens = {token_id};
    int32_t next_tok = 0;
    evaluate_batch(std::span<const BatchSeqWindow>(&w, 1), &next_tok, keep_device_logits || (logits_out != nullptr));
    if (logits_out) copy_logit_row(0, logits_out);
    BatchSlotCommit c{0, {0}};
    commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
    return next_tok;
  }

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out,
                     bool keep_device_logits) override {
    BatchSeqWindow w;
    w.slot_id = 0;
    w.tokens = tree.tokens;
    w.parent = tree.parent;
    evaluate_batch(std::span<const BatchSeqWindow>(&w, 1), argmax_per_node,
                   keep_device_logits || (logits_out != nullptr) || (top20_out != nullptr));
    if (logits_out) {
      for (size_t m = 0; m < tree.tokens.size(); ++m) {
        copy_logit_row(static_cast<int>(m), logits_out + m * static_cast<size_t>(spec().n_vocab));
      }
    }
    if (top20_out) {
      for (size_t m = 0; m < tree.tokens.size(); ++m) {
        const auto lp = query_gpu_row_top_logprobs(static_cast<int>(m), 0, Top20Row::kK);
        for (int k = 0; k < Top20Row::kK; ++k) {
          top20_out[m].ids[k] = (k < static_cast<int>(lp.top.size())) ? lp.top[static_cast<size_t>(k)].id : 0;
          top20_out[m].vals[k] =
              (k < static_cast<int>(lp.top.size())) ? lp.top[static_cast<size_t>(k)].logprob : -1e30f;
        }
      }
    }
  }

  void evaluate_batch(std::span<const BatchSeqWindow> windows,
                      int32_t* argmax_out,
                      bool keep_device_logits) override {
    const auto t0 = std::chrono::steady_clock::now();
    size_t total_m = 0;
    for (const auto& w : windows) total_m += w.tokens.size();
    const size_t elems = total_m * static_cast<size_t>(spec().n_embd);
    ensure_pinned_bounce(elems);
    for (size_t i = 0; i < stages_.size(); ++i) {
      const bool is_first = (i == 0);
      const bool is_final = (i + 1 == stages_.size());
      const float* in_p = is_first ? nullptr : ((i & 1u) ? bounce_a_ptr() : bounce_b_ptr());
      float* out_p = is_final ? nullptr : ((i & 1u) ? bounce_b_ptr() : bounce_a_ptr());
      try {
        stages_[i]->pipeline_eval_batch(windows, in_p, out_p, is_final ? argmax_out : nullptr,
                                        is_final && keep_device_logits);
      } catch (const vx::KvInvalidatedError&) {
        reset_all_stages_nothrow();
        throw;
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.decode_steps += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_batch_paths(std::span<const BatchSlotCommit> commits) override {
    for (size_t i = 0; i < stages_.size(); ++i) {
      try {
        stages_[i]->commit_batch_paths(commits);
      } catch (const vx::KvInvalidatedError&) {
        reset_all_stages_nothrow();
        throw;
      } catch (const std::exception& e) {
        if (i > 0) {
          reset_all_stages_nothrow();
          vx::fail_kv_invalidated("PipelineEngineBackend::commit_batch_paths: stage {} failed after earlier stage "
                                  "commit ({}); all pipeline stages reset", i, e.what());
        }
        throw;
      } catch (...) {
        if (i > 0) {
          reset_all_stages_nothrow();
          vx::fail_kv_invalidated("PipelineEngineBackend::commit_batch_paths: stage {} failed after earlier stage "
                                  "commit; all pipeline stages reset", i);
        }
        throw;
      }
    }
    for (const auto& c : commits) stats_.decode_tokens += c.accepted_nodes.size();
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    BatchSlotCommit c{0, std::vector<int32_t>(accepted_nodes.begin(), accepted_nodes.end())};
    commit_batch_paths(std::span<const BatchSlotCommit>(&c, 1));
  }

  void copy_logit_row(int row, float* dst_host) override { stages_.back()->copy_logit_row(row, dst_host); }
  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t tok, int top_k) override {
    return stages_.back()->query_gpu_row_top_logprobs(row, tok, top_k);
  }
  void query_gpu_tree_probs(int M, float t, float mp, const GpuLogitQuery& q, GpuRowProbStats& o,
                            const uint64_t* const* rm, int mw) override {
    stages_.back()->query_gpu_tree_probs(M, t, mp, q, o, rm, mw);
  }
  void query_gpu_tree_probs_offset(int ro, int M, float t, float mp, const GpuLogitQuery& q, GpuRowProbStats& o,
                                   const uint64_t* const* rm, int mw) override {
    stages_.back()->query_gpu_tree_probs_offset(ro, M, t, mp, q, o, rm, mw);
  }
  void query_gpu_row_tok_probs(int row, float t, float mp, float rmax, double rZ,
                               const int32_t* tids, int nt, float* pout, const uint64_t* rm, int mw) override {
    stages_.back()->query_gpu_row_tok_probs(row, t, mp, rmax, rZ, tids, nt, pout, rm, mw);
  }
  int32_t sample_gpu_residual_row(int row, float t, float mp, float rmax, double rZ,
                                  const GpuSparseSub& sub, double u, const uint64_t* rm, int mw) override {
    return stages_.back()->sample_gpu_residual_row(row, t, mp, rmax, rZ, sub, u, rm, mw);
  }
  bool supports_gpu_dense_residual(int draft_device) const override {
    return stages_.back()->supports_gpu_dense_residual(draft_device);
  }
  int32_t sample_gpu_dense_residual_row(int row, const float* d_draft_row, float dm, float dc,
                                        float dmax, double dZ, float t, float mp,
                                        float tmax, double tZ, double u, const uint64_t* rm, int mw) override {
    return stages_.back()->sample_gpu_dense_residual_row(row, d_draft_row, dm, dc, dmax, dZ,
                                                         t, mp, tmax, tZ, u, rm, mw);
  }
  void prefetch_layer0_dma() override { stages_.front()->prefetch_layer0_dma(); }
  void configure_target_taps(std::span<const int32_t>, PrefillTapCallback, int) override {}
  const uint16_t* tap_buffer_bf16() const override { return nullptr; }
  int tap_concat_dim() const override { return 0; }
  bool supports_dflash() const override { return false; }
  SharedHeadView shared_output_head() const override { return stages_.back()->shared_output_head(); }
  void dequant_token_embedding(int32_t tid, float* out, float sc) const override {
    stages_.front()->dequant_token_embedding(tid, out, sc);
  }

 private:
  void reset_all_stages_nothrow() noexcept {
    for (auto& st : stages_) {
      try {
        if (st) st->reset_kv();
      } catch (...) {
      }
    }
  }

  void ensure_pinned_bounce(size_t elems) {
    if (elems <= bounce_cap_) return;
    const size_t bytes = elems * sizeof(float);
    float* na = nullptr;
    float* nb = nullptr;
    if (cudaHostAlloc(&na, bytes, cudaHostAllocPortable) == cudaSuccess &&
        cudaHostAlloc(&nb, bytes, cudaHostAllocPortable) == cudaSuccess) {
      if (h_bounce_a_) (void)cudaFreeHost(h_bounce_a_);
      if (h_bounce_b_) (void)cudaFreeHost(h_bounce_b_);
      h_bounce_a_ = na;
      h_bounce_b_ = nb;
      bounce_cap_ = elems;
      hidden_bounce_.clear();
      hidden_bounce2_.clear();
      return;
    }
    if (na) (void)cudaFreeHost(na);
    if (nb) (void)cudaFreeHost(nb);
    (void)cudaGetLastError();
    if (h_bounce_a_) {
      (void)cudaFreeHost(h_bounce_a_);
      h_bounce_a_ = nullptr;
    }
    if (h_bounce_b_) {
      (void)cudaFreeHost(h_bounce_b_);
      h_bounce_b_ = nullptr;
    }
    bounce_cap_ = 0;
    hidden_bounce_.resize(elems);
    hidden_bounce2_.resize(elems);
    bounce_cap_ = elems;
  }

  float* bounce_a_ptr() { return h_bounce_a_ ? h_bounce_a_ : hidden_bounce_.data(); }
  float* bounce_b_ptr() { return h_bounce_b_ ? h_bounce_b_ : hidden_bounce2_.data(); }

  std::vector<std::unique_ptr<EngineBackend>> stages_;
  plan::SplitPlan full_plan_;
  EngineStats stats_{};
  float* h_bounce_a_ = nullptr;
  float* h_bounce_b_ = nullptr;
  size_t bounce_cap_ = 0;
  std::vector<float> hidden_bounce_;
  std::vector<float> hidden_bounce2_;
};

}  // namespace

std::unique_ptr<EngineBackend> make_pipeline_engine_backend(
    std::vector<std::unique_ptr<EngineBackend>> stages,
    const plan::SplitPlan& full_plan) {
  return std::make_unique<PipelineEngineBackend>(std::move(stages), full_plan);
}

}  // namespace axd::engine
