#include "spec/speculative.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "core/error.h"
#include "spec/adaptive_relax.h"
#include "spec/dflash_policy.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"

namespace axd::spec {

void SuffixTreeDrafter::reset(std::span<const int32_t> prompt) {
  history_.assign(prompt.begin(), prompt.end());
}

void SuffixTreeDrafter::append(int32_t tok) {
  history_.push_back(tok);
}

engine::TreeWindow SuffixTreeDrafter::draft_tree(int32_t root_token, int max_nodes, bool linear_only) const {
  engine::TreeWindow tw;
  tw.tokens.push_back(root_token);
  tw.parent.push_back(-1);
  if (max_nodes <= 1 || history_.size() < 2) return tw;

  std::vector<int32_t> ctx_tail;
  ctx_tail.reserve(6);
  const size_t keep = std::min<size_t>(5, history_.size());
  for (size_t k = history_.size() - keep; k < history_.size(); ++k) {
    ctx_tail.push_back(history_[k]);
  }
  ctx_tail.push_back(root_token);

  const int min_ngram = linear_only ? 3 : 2;
  const int max_ngram = std::min(6, static_cast<int>(ctx_tail.size()));
  if (max_ngram < min_ngram) return tw;

  std::unordered_set<int32_t> root_children_used;
  const int n = static_cast<int>(history_.size());
  int eff_max_nodes = 1;
  int max_branches = 1;
  int max_chain_cap = 0;

  for (int ngram = max_ngram; ngram >= min_ngram; --ngram) {
    if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
    const int32_t* pat = ctx_tail.data() + (ctx_tail.size() - static_cast<size_t>(ngram));

    for (int pos = n - ngram - 1; pos >= 0; --pos) {
      if (eff_max_nodes > 1 && static_cast<int>(tw.tokens.size()) >= eff_max_nodes) break;
      bool match = true;
      for (int j = 0; j < ngram; ++j) {
        if (history_[static_cast<size_t>(pos + j)] != pat[j]) {
          match = false;
          break;
        }
      }
      if (!match) continue;

      const int first_cont_idx = pos + ngram;
      if (first_cont_idx >= n) continue;
      const int32_t first_tok = history_[static_cast<size_t>(first_cont_idx)];
      if (root_children_used.count(first_tok)) continue;

      if (ngram == 2) {
        bool confirmed_consistent = false;
        for (int p2 = pos - 1; p2 >= 0; --p2) {
          if (history_[static_cast<size_t>(p2)] == pat[0] &&
              history_[static_cast<size_t>(p2 + 1)] == pat[1]) {
            confirmed_consistent = (history_[static_cast<size_t>(p2 + 2)] == first_tok);
            break;
          }
        }
        if (!confirmed_consistent) break;
      }

      if (eff_max_nodes == 1) {
        if (linear_only) {
          eff_max_nodes = std::min(max_nodes, (ngram >= 4) ? 8 : 4);
          max_branches = 1;
          max_chain_cap = eff_max_nodes - 1;
        } else if (ngram >= 4) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 7;
        } else if (ngram == 3) {
          eff_max_nodes = std::min(max_nodes, 8);
          max_branches = 2;
          max_chain_cap = 5;
        } else {
          eff_max_nodes = std::min(max_nodes, 4);
          max_branches = 1;
          max_chain_cap = 3;
        }
      }

      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
      if (ngram == 2 && !root_children_used.empty()) break;
      root_children_used.insert(first_tok);

      int cur_parent = 0;
      const int branch_cap = (root_children_used.size() == 1) ? max_chain_cap : std::min(2, max_chain_cap);
      const int max_chain = std::min(branch_cap, eff_max_nodes - static_cast<int>(tw.tokens.size()));
      for (int step = 0; step < max_chain && (first_cont_idx + step) < n; ++step) {
        const int node_idx = static_cast<int>(tw.tokens.size());
        tw.tokens.push_back(history_[static_cast<size_t>(first_cont_idx + step)]);
        tw.parent.push_back(cur_parent);
        cur_parent = node_idx;
      }
      if (static_cast<int>(root_children_used.size()) >= max_branches) break;
    }
    if (static_cast<int>(root_children_used.size()) >= max_branches) break;
  }
  return tw;
}

namespace {

inline double clamp_prob_d(double p) {
  return std::isfinite(p) ? std::clamp(p, 1e-6, 1.0) : 1e-6;
}

void softmax_temp(const float* logits, int V, float temp, std::vector<float>& probs) {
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

void softmax_sample_probs(const float* logits, int V, float temp,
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
  softmax_temp(logits, V, temp, probs);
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

bool has_logit_modifiers(const SpecConfig& cfg) {
  return cfg.presence_penalty != 0.0f ||
         cfg.frequency_penalty != 0.0f ||
         std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f ||
         !cfg.logit_bias.empty();
}

void apply_logit_modifiers(float* logits, int V, const SpecConfig& cfg,
                           const std::unordered_map<int32_t, int>& gen_counts,
                           const std::unordered_set<int32_t>& seen_all,
                           std::span<const int32_t> extra_path_toks = {}) {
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

int32_t argmax_logits(const float* logits, int V) {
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

const char* getenv_axd_or_vxd(const char* axd_name, const char* vxd_name, const char* vx_name = nullptr) {
  if (const char* e = std::getenv(axd_name); e && *e) return e;
  if (const char* e = std::getenv(vxd_name); e && *e) return e;
  if (vx_name) {
    if (const char* e = std::getenv(vx_name); e && *e) return e;
  }
  return nullptr;
}

int32_t sample_categorical(const std::vector<float>& probs, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng);
  int32_t last_nonzero = 0;
  for (size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0f) last_nonzero = static_cast<int32_t>(i);
    r -= probs[i];
    if (r <= 0.0 && probs[i] > 0.0f) return static_cast<int32_t>(i);
  }
  return last_nonzero;
}

// Live EWMA hardware bucket latency estimator for `HybridDenseEngine::evaluate_tree`:
//   Buckets: `R <= 2`, `R <= 4`, `R <= 8`, `R <= 16` (`MTILE=16`), `R <= 24` & `R <= 32` (`MTILE=32` Offload Wide SpecTree!).
struct TargetBucketEwma {
  static constexpr int kNB = 6;
  static constexpr std::array<int, kNB> kBucketRows = {2, 4, 8, 16, 24, 32};
  std::array<double, kNB> prior_ms = {22.0, 22.0, 22.3, 22.8, 23.6, 24.3};
  std::array<double, kNB> cur_ms = {22.0, 22.0, 22.3, 22.8, 23.6, 24.3};
  std::array<uint32_t, kNB> count = {0, 0, 0, 0, 0, 0};

  static TargetBucketEwma make_default(bool is_offloading) {
    TargetBucketEwma e;
    if (is_offloading) {
      e.prior_ms = {175.0, 175.0, 178.0, 183.0, 192.0, 202.0};
      e.cur_ms = e.prior_ms;
    }
    return e;
  }

  static int bucket_idx(int rows) {
    if (rows <= 2) return 0;
    if (rows <= 4) return 1;
    if (rows <= 8) return 2;
    if (rows <= 16) return 3;
    if (rows <= 24) return 4;
    return 5;
  }

  double estimate_ms(int rows) const {
    std::array<double, kNB> m = cur_ms;
    for (int i = 1; i < kNB; ++i) {
      if (m[static_cast<size_t>(i)] < m[static_cast<size_t>(i - 1)]) {
        m[static_cast<size_t>(i)] = m[static_cast<size_t>(i - 1)];
      }
    }
    const int idx = bucket_idx(rows);
    return m[static_cast<size_t>(idx)] + 0.005 * std::max(0, rows);
  }

  void observe(int rows, double ms) {
    if (rows < 2 || !std::isfinite(ms) || ms < 0.25 || ms > 5000.0) return;
    const size_t idx = static_cast<size_t>(bucket_idx(rows));
    if (count[idx] == 0) {
      cur_ms[idx] = ms;
    } else {
      const double x = std::min(ms, 2.0 * cur_ms[idx]);
      const double a = (count[idx] < 4) ? 0.30 : 0.16;
      cur_ms[idx] = (1.0 - a) * cur_ms[idx] + a * x;
    }
    count[idx] += 1;

    // Rescale unobserved buckets proportionally so hardware prior adapts after Round 1 on any GPU!
    double rsum = 0.0;
    int rcnt = 0;
    for (size_t i = 0; i < kNB; ++i) {
      if (count[i] > 0 && prior_ms[i] > 0.1) {
        rsum += cur_ms[i] / prior_ms[i];
        ++rcnt;
      }
    }
    if (rcnt > 0) {
      const double scale = std::clamp(rsum / rcnt, 0.15, 30.0);
      for (size_t j = 0; j < kNB; ++j) {
        if (count[j] == 0) cur_ms[j] = prior_ms[j] * scale;
      }
    }
  }
};

struct TargetBucketEwmaRegistry {
  std::mutex mu;
  std::unordered_map<const void*, TargetBucketEwma> table;
};

TargetBucketEwmaRegistry& target_bucket_ewma_registry() {
  static TargetBucketEwmaRegistry reg;
  return reg;
}

TargetBucketEwma get_target_bucket_ewma(const void* key, bool is_offloading) {
  auto& reg = target_bucket_ewma_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  auto it = reg.table.find(key);
  return (it != reg.table.end()) ? it->second : TargetBucketEwma::make_default(is_offloading);
}

void save_target_bucket_ewma(const void* key, const TargetBucketEwma& ewma) {
  auto& reg = target_bucket_ewma_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  if (reg.table.size() >= 16 && reg.table.find(key) == reg.table.end()) reg.table.clear();
  reg.table[key] = ewma;
}

bool subtract_sparse_q_and_normalize(std::vector<float>& p_rem,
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

bool subtract_dense_q_and_normalize(std::vector<float>& p_rem,
                                    const float* q_row,
                                    int V) {
  double rsum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float diff = std::max(0.0f, p_rem[static_cast<size_t>(i)] - q_row[i]);
    p_rem[static_cast<size_t>(i)] = diff;
    rsum += static_cast<double>(diff);
  }
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

bool zero_point_and_normalize(std::vector<float>& p_rem, int32_t cand, int V) {
  if (cand >= 0 && cand < V) p_rem[static_cast<size_t>(cand)] = 0.0f;
  double rsum = 0.0;
  for (float v : p_rem) rsum += static_cast<double>(v);
  if (rsum <= 1e-12) return false;
  const float inv_r = static_cast<float>(1.0 / rsum);
  for (float& v : p_rem) v *= inv_r;
  return true;
}

void build_dedup_sparse_sub(const int32_t* sparse_ids_row, const float* sparse_probs_row,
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

struct GpuDenseDraftView {
  const float* d_logits = nullptr;
  float mult = 1.0f;
  float softcap = 0.0f;
  const float* tok_prob = nullptr;
  const float* row_max = nullptr;
  const double* row_Z = nullptr;
};

void verify_specinfer_tree_sample_gpu_impl(engine::HybridDenseEngine& target,
                                           const engine::TreeWindow& tree,
                                           int V,
                                           float temperature,
                                           float min_p,
                                           const int32_t* node_stoch_step,
                                           const int32_t* sparse_ids,
                                           const float* sparse_probs,
                                           int sel_top_k,
                                           int early_reject_leaf_node,
                                           int early_reject_step,
                                           int max_accept_draft,
                                           const JsonSchemaGrammar* grammar,
                                           const std::vector<JsonGrammarState>* node_states,
                                           const std::function<bool(int32_t)>& is_stop_tok,
                                           std::mt19937_64& rng,
                                           std::vector<float>& single_row_logits,
                                           std::vector<float>& p_fallback,
                                           std::vector<int32_t>& accepted_nodes,
                                           int32_t& bonus_tok,
                                           const GpuDenseDraftView* dense_draft = nullptr) {
  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;

  const int M = static_cast<int>(tree.tokens.size());
  engine::GpuLogitQuery q{};
  q.count = M - 1;
  for (int c = 1; c < M; ++c) {
    q.row[c - 1] = tree.parent[static_cast<size_t>(c)];
    q.tok[c - 1] = tree.tokens[static_cast<size_t>(c)];
  }

  std::array<std::shared_ptr<const std::vector<uint64_t>>, engine::kMaxSpecWindow> mask_owners{};
  std::array<const uint64_t*, engine::kMaxSpecWindow> mask_ptrs{};
  int mask_words = 0;
  const bool use_mask = (grammar != nullptr && node_states != nullptr &&
                         static_cast<int>(node_states->size()) >= M);
  if (use_mask) {
    for (int m = 0; m < M; ++m) {
      mask_owners[static_cast<size_t>(m)] = grammar->allowed_bitset_shared((*node_states)[static_cast<size_t>(m)]);
      mask_ptrs[static_cast<size_t>(m)] = mask_owners[static_cast<size_t>(m)]->data();
      mask_words = static_cast<int>(mask_owners[static_cast<size_t>(m)]->size());
    }
  }

  engine::GpuRowProbStats stats{};
  target.query_gpu_tree_probs(M, temperature, min_p, q, stats,
                              use_mask ? mask_ptrs.data() : nullptr, mask_words);

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  int cur_node = 0;

  while (true) {
    // Rare dead-grammar fallback (matches `JsonSchemaGrammar::mask_logits` end-token fallback 1:1):
    if (use_mask && stats.row_Z[cur_node] <= 1e-30) {
      if (single_row_logits.empty()) single_row_logits.resize(static_cast<size_t>(V));
      target.copy_logit_row(cur_node, single_row_logits.data());
      (void)grammar->mask_logits((*node_states)[static_cast<size_t>(cur_node)],
                                 single_row_logits.data(), V);
      softmax_sample_probs(single_row_logits.data(), V, temperature, 1.0f, 0, min_p, p_fallback);
      bonus_tok = sample_categorical(p_fallback, rng);
      return;
    }

    int stoch_child = -1;
    std::vector<int> det_children;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] != cur_node) continue;
      if (node_stoch_step && node_stoch_step[c] >= 0 && stoch_child < 0) {
        stoch_child = c;
      } else {
        det_children.push_back(c);
      }
    }

    int accepted_child = -1;
    int rejected_dense_step = -1;
    bool resid_valid = true;
    double Z_cur = 1.0;
    engine::GpuSparseSub sub{};

    if (stoch_child >= 0) {
      const int step = node_stoch_step[stoch_child];
      const int32_t cand = tree.tokens[static_cast<size_t>(stoch_child)];
      const float pt = stats.edge_prob[stoch_child - 1];
      float qd = 1.0f;
      if (dense_draft && dense_draft->tok_prob) {
        qd = dense_draft->tok_prob[step];
      } else if (sparse_ids && sparse_probs && sel_top_k > 0) {
        qd = 0.0f;
        const size_t sb = static_cast<size_t>(step) * sel_top_k;
        for (int j = 0; j < sel_top_k; ++j) {
          if (sparse_ids[sb + j] == cand) qd += sparse_probs[sb + j];
        }
      }

      if (qd <= 0.0f ? (pt > 0.0f) : (u01(rng) * static_cast<double>(qd) < static_cast<double>(pt))) {
        accepted_child = stoch_child;
      } else {
        if (dense_draft && dense_draft->d_logits) {
          rejected_dense_step = step;
        } else if (sparse_ids && sparse_probs && sel_top_k > 0) {
          const size_t sb = static_cast<size_t>(step) * sel_top_k;
          build_dedup_sparse_sub(sparse_ids + sb, sparse_probs + sb, sel_top_k, V, sub);
          if (!det_children.empty() && sub.count > 0) {
            float sub_p0[engine::GpuSparseSub::kMaxEntries] = {};
            target.query_gpu_row_tok_probs(cur_node, temperature, min_p,
                                           stats.row_max[cur_node], stats.row_Z[cur_node],
                                           sub.ids, sub.count, sub_p0,
                                           use_mask ? mask_ptrs[static_cast<size_t>(cur_node)] : nullptr,
                                           mask_words);
            double drop = 0.0;
            for (int k = 0; k < sub.count; ++k) {
              drop += std::min<double>(sub_p0[k], sub.probs[k]);
            }
            Z_cur = 1.0 - drop;
            if (Z_cur <= 1e-12) resid_valid = false;
          }
        } else if (cand >= 0 && cand < V) {
          sub.ids[0] = cand;
          sub.probs[0] = 2.0f;
          sub.count = 1;
          Z_cur = 1.0 - static_cast<double>(pt);
          if (Z_cur <= 1e-12) resid_valid = false;
        }
      }
    }

    // SpecInfer Theorem 3.1 Stage 2..B: test deterministic backup children against exact normalized residual!
    if (accepted_child < 0 && resid_valid && !det_children.empty()) {
      for (int dc : det_children) {
        const int32_t cand = tree.tokens[static_cast<size_t>(dc)];
        const float p0_dc = stats.edge_prob[dc - 1];
        int sub_idx = -1;
        for (int k = 0; k < sub.count; ++k) {
          if (sub.ids[k] == cand) { sub_idx = k; break; }
        }
        const double raw_dc = (sub_idx >= 0)
                                  ? std::max(0.0, static_cast<double>(p0_dc) - static_cast<double>(sub.probs[sub_idx]))
                                  : static_cast<double>(p0_dc);
        const double pr = (Z_cur > 1e-12) ? (raw_dc / Z_cur) : 0.0;
        if (pr > 0.0 && u01(rng) < pr) {
          accepted_child = dc;
          break;
        }
        if (cand >= 0 && cand < V) {
          if (sub_idx >= 0) {
            sub.probs[sub_idx] = 2.0f;
          } else if (sub.count < engine::GpuSparseSub::kMaxEntries) {
            sub.ids[sub.count] = cand;
            sub.probs[sub.count] = 2.0f;
            ++sub.count;
          }
        }
        const double Z_next = Z_cur - raw_dc;
        if (Z_next <= 1e-12 || (Z_next / Z_cur) <= 1e-12) {
          resid_valid = false;
          break;
        }
        Z_cur = Z_next;
      }
    }

    if (accepted_child >= 0) {
      const int32_t cand = tree.tokens[static_cast<size_t>(accepted_child)];
      if (is_stop_tok(cand) || static_cast<int>(accepted_nodes.size()) > max_accept_draft) {
        bonus_tok = cand;
        return;
      }
      accepted_nodes.push_back(accepted_child);
      cur_node = accepted_child;
      continue;
    }

    // Leaf or all children rejected at `cur_node`: sample exact residual directly on GPU (`4 B` D2H!).
    if (stoch_child < 0 && det_children.empty() &&
        early_reject_leaf_node == cur_node && early_reject_step >= 0 &&
        sparse_ids && sparse_probs && sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(early_reject_step) * sel_top_k;
      build_dedup_sparse_sub(sparse_ids + sb, sparse_probs + sb, sel_top_k, V, sub);
    }
    if (!resid_valid) sub.count = 0;
    const double u_draw = u01(rng);
    if (rejected_dense_step >= 0 && det_children.empty() && dense_draft && dense_draft->d_logits &&
        dense_draft->row_Z[rejected_dense_step] > 1e-30) {
      bonus_tok = target.sample_gpu_dense_residual_row(
          cur_node,
          dense_draft->d_logits + static_cast<size_t>(rejected_dense_step) * static_cast<size_t>(V),
          dense_draft->mult, dense_draft->softcap,
          dense_draft->row_max[rejected_dense_step], dense_draft->row_Z[rejected_dense_step],
          temperature, min_p,
          stats.row_max[cur_node], stats.row_Z[cur_node],
          u_draw,
          use_mask ? mask_ptrs[static_cast<size_t>(cur_node)] : nullptr,
          mask_words);
    } else {
      bonus_tok = target.sample_gpu_residual_row(cur_node, temperature, min_p,
                                                 stats.row_max[cur_node], stats.row_Z[cur_node],
                                                 sub, u_draw,
                                                 use_mask ? mask_ptrs[static_cast<size_t>(cur_node)] : nullptr,
                                                 mask_words);
    }
    return;
  }
}

// Finds the most recent match of a suffix `seq[seq_len - k .. seq_len - 1]` (`k >= min_k`) inside `seq[0 .. seq_len - 2]`.
int find_recent_kgram(const int32_t* seq, int seq_len, int min_k, int& out_k) {
  out_k = 0;
  if (!seq || seq_len <= min_k + 1) return -1;
  const int k_max = std::min(12, seq_len - 2);
  for (int k = k_max; k >= min_k; --k) {
    const int32_t* pat = seq + (seq_len - k);
    for (int j = seq_len - k - 1; j >= 0; --j) {
      if (std::memcmp(seq + j, pat, static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
        out_k = k;
        return j;
      }
    }
  }
  return -1;
}

// Ported 1:1 from VoltaXceed `dflash2_cuda.cu`: 2-token-verified PLD + DFlash2 tail stabilizer (100% lossless).
bool stabilize_pld_tail(const int32_t* hist, int hist_len, int32_t root_token,
                        const std::function<bool(int32_t)>& is_stop_tok,
                        int M, int32_t* raw_toks, float* raw_probs,
                        int32_t* raw_alt_toks, float* raw_alt_probs) {
  if (!hist || hist_len < 10 || M < 6) return false;
  const int max_cap = hist_len + 1 + M;
  int32_t seq_stk[4160];
  std::vector<int32_t> seq_heap;
  int32_t* seq = seq_stk;
  if (max_cap > 4160) {
    seq_heap.resize(static_cast<size_t>(max_cap));
    seq = seq_heap.data();
  }
  std::memcpy(seq, hist, static_cast<size_t>(hist_len) * sizeof(int32_t));
  seq[hist_len] = root_token;

  int best_p = -1;
  int best_j = -1;
  int best_k = 0;
  for (int p = 1; p <= std::min(5, M - 3); ++p) {
    if (p >= 2 && raw_probs[p - 1] < 0.70f) break;
    if (is_stop_tok(raw_toks[p - 1])) return false;
    seq[hist_len + p] = raw_toks[p - 1];
    const int seq_len = hist_len + 1 + p;
    int km = 0;
    const int jm = find_recent_kgram(seq, seq_len, 4, km);
    if (jm < 0) continue;
    const int c0 = jm + km;
    if (c0 + 1 >= seq_len - 1) continue;
    const int32_t h0 = seq[c0];
    const int32_t h1 = seq[c0 + 1];
    const bool agree0 = (h0 == raw_toks[p]);
    const bool agree1 = (h1 == raw_toks[p + 1] || h1 == raw_alt_toks[p + 1]);
    if (agree0 && (agree1 || km >= 7)) {
      best_p = p;
      best_j = jm;
      best_k = km;
      break;
    }
  }
  if (best_p < 0) return false;

  for (int i = 0; i < best_p; ++i) seq[hist_len + 1 + i] = raw_toks[i];
  int seq_len = hist_len + 1 + best_p;
  int cur_pos = best_j + best_k;
  const int orig_limit = hist_len + 1;
  bool changed = false;

  for (int m = best_p; m < M; ++m) {
    if (cur_pos >= orig_limit) {
      int km2 = 0;
      const int jm2 = find_recent_kgram(seq, seq_len, 5, km2);
      if (jm2 < 0 || jm2 + km2 >= orig_limit) break;
      cur_pos = jm2 + km2;
    }
    const int32_t h_tok = seq[cur_pos];
    if (raw_toks[m] == h_tok) {
      if (raw_probs[m] < 0.86f) raw_probs[m] = std::max(raw_probs[m], 0.86f);
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
    } else if (raw_probs[m] >= 0.72f) {
      if (h_tok >= 0 && !is_stop_tok(h_tok) && raw_alt_probs[m] < 0.24f) {
        raw_alt_toks[m] = h_tok;
        raw_alt_probs[m] = 0.24f;
      }
      seq[seq_len++] = raw_toks[m];
      if (is_stop_tok(raw_toks[m])) break;
      if (cur_pos + 1 < orig_limit && m + 1 < M &&
          (seq[cur_pos + 1] == raw_toks[m + 1] || seq[cur_pos + 1] == raw_alt_toks[m + 1])) {
        ++cur_pos;
      } else {
        int km2 = 0;
        const int jm2 = find_recent_kgram(seq, seq_len, 4, km2);
        if (jm2 >= 0 && jm2 + km2 < orig_limit) {
          cur_pos = jm2 + km2;
        } else {
          break;
        }
      }
    } else {
      if (is_stop_tok(h_tok)) break;
      const int32_t orig_tok = raw_toks[m];
      const float orig_prob = raw_probs[m];
      raw_toks[m] = h_tok;
      raw_probs[m] = std::max(raw_probs[m], 0.82f);
      if (orig_tok >= 0 && orig_tok != h_tok) {
        raw_alt_toks[m] = orig_tok;
        raw_alt_probs[m] = std::max(raw_alt_probs[m], std::max(0.32f, orig_prob));
      }
      seq[seq_len++] = h_tok;
      ++cur_pos;
      changed = true;
    }
  }
  return changed;
}

// Ported 1:1 from VoltaXceed `dflash2_cuda.cu`: Suffix tail extension (respecting hardware bucket cliffs, 100% lossless).
void apply_suffix_extend(const int32_t* hist, int hist_len, int32_t root_token,
                         const std::function<bool(int32_t)>& is_stop_tok,
                         int max_total, std::vector<int32_t>& draft, int bkt_rows) {
  if (!hist || hist_len < 4 || static_cast<int>(draft.size()) >= max_total) return;
  static const int cliff_k = [] {
    const char* e = getenv_axd_or_vxd("AXD_DFLASH2_SFX_CLIFF_K", "VXD_DFLASH2_SFX_CLIFF_K", "VX_DFLASH2_SFX_CLIFF_K");
    return e ? std::atoi(e) : 5;
  }();
  static const int no_self_cliff = [] {
    const char* e = getenv_axd_or_vxd("AXD_DFLASH2_SFX_NOSELF", "VXD_DFLASH2_SFX_NOSELF", "VX_DFLASH2_SFX_NOSELF");
    return !e ? 1 : std::atoi(e);
  }();
  const int orig_lim = hist_len + 1;
  const int same_bkt_cap = (bkt_rows > 1) ? std::min(max_total, bkt_rows - 1) : max_total;
  std::vector<int32_t> seq;
  seq.reserve(static_cast<size_t>(hist_len) + 1 + static_cast<size_t>(max_total));
  seq.insert(seq.end(), hist, hist + hist_len);
  seq.push_back(root_token);
  seq.insert(seq.end(), draft.begin(), draft.end());
  while (static_cast<int>(draft.size()) < max_total) {
    if (!draft.empty() && is_stop_tok(draft.back())) break;
    const int cur_sz = static_cast<int>(draft.size());
    const bool at_cliff = (cur_sz == same_bkt_cap && same_bkt_cap < max_total);
    const int req_min_k = at_cliff ? cliff_k : 3;
    if (req_min_k > 12) break;
    const int L = static_cast<int>(seq.size());
    bool matched = false;
    const int k_max = std::min(12, L - 1);
    for (int k = k_max; k >= req_min_k && !matched; --k) {
      for (int j = L - k - 1; j >= 0; --j) {
        if (at_cliff && no_self_cliff && (j + k >= orig_lim)) continue;
        if (std::memcmp(&seq[static_cast<size_t>(j)], &seq[static_cast<size_t>(L - k)],
                        static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
          const int32_t nxt = seq[static_cast<size_t>(j + k)];
          if (is_stop_tok(nxt)) { matched = false; break; }
          draft.push_back(nxt);
          seq.push_back(nxt);
          matched = true;
          break;
        }
      }
    }
    if (!matched) break;
  }
}

// Intra-request Pre-DFlash2 CPU Suffix Bypass (ported from VoltaXceed `VX_DFLASH2_PRE_SUFFIX=1`, 100% lossless).
engine::TreeWindow try_pre_suffix_bypass(const std::vector<int32_t>& hist,
                                         int32_t root_token,
                                         int max_draft,
                                         bool is_greedy,
                                         bool prose_now,
                                         const std::function<bool(int32_t)>& is_stop_tok) {
  engine::TreeWindow tw;
  if (static_cast<int>(hist.size()) < 8 || max_draft < 4) return tw;
  // Require a longer n-gram anchor during prose so short recurring boilerplate phrases never hijack a wide tree round.
  const int min_m = prose_now ? 8 : (is_greedy ? 5 : 6);
  const int req_len = std::max(4, std::min(max_draft, 12));

  std::vector<int32_t> seq;
  seq.reserve(hist.size() + 1 + static_cast<size_t>(max_draft));
  seq.insert(seq.end(), hist.begin(), hist.end());
  seq.push_back(root_token);
  const int orig_len = static_cast<int>(seq.size());

  int km = 0;
  const int jm = find_recent_kgram(seq.data(), orig_len, min_m, km);
  if (jm < 0) return tw;
  int cur_pos = jm + km;
  if (cur_pos >= orig_len - 1) return tw;

  std::vector<int32_t> chain;
  chain.reserve(static_cast<size_t>(max_draft));
  while (static_cast<int>(chain.size()) < max_draft && cur_pos < orig_len - 1) {
    const int32_t nxt = seq[static_cast<size_t>(cur_pos)];
    if (is_stop_tok(nxt)) break;
    chain.push_back(nxt);
    ++cur_pos;
  }
  if (static_cast<int>(chain.size()) < req_len) return tw;

  tw.tokens.push_back(root_token);
  tw.parent.push_back(-1);
  for (size_t i = 0; i < chain.size(); ++i) {
    tw.parent.push_back(static_cast<int32_t>(i));
    tw.tokens.push_back(chain[i]);
  }
  return tw;
}

}  // namespace

void verify_specinfer_tree_sample_gpu(engine::HybridDenseEngine& target,
                                      const engine::TreeWindow& tree,
                                      int V,
                                      float temperature,
                                      float min_p,
                                      const int32_t* node_stoch_step,
                                      const int32_t* sparse_ids,
                                      const float* sparse_probs,
                                      int sel_top_k,
                                      int early_reject_leaf_node,
                                      int early_reject_step,
                                      int max_accept_draft,
                                      const JsonSchemaGrammar* grammar,
                                      const std::vector<JsonGrammarState>* node_states,
                                      const std::function<bool(int32_t)>& is_stop_tok,
                                      std::mt19937_64& rng,
                                      std::vector<float>& single_row_logits,
                                      std::vector<float>& p_fallback,
                                      std::vector<int32_t>& accepted_nodes,
                                      int32_t& bonus_tok) {
  verify_specinfer_tree_sample_gpu_impl(
      target, tree, V, temperature, min_p, node_stoch_step, sparse_ids, sparse_probs,
      sel_top_k, early_reject_leaf_node, early_reject_step, max_accept_draft,
      grammar, node_states, is_stop_tok, rng, single_row_logits, p_fallback,
      accepted_nodes, bonus_tok, nullptr);
}

int verify_relaxed_from_topk20(const engine::TreeWindow& tree,
                               const engine::Top20Row* top20,
                               double eff_relax_r,
                               int max_accept_draft,
                               const std::function<bool(int32_t)>& is_stop_tok,
                               const std::function<bool(int32_t)>& is_protected_tok,
                               std::vector<int32_t>& accepted_nodes,
                               int32_t& bonus_tok) {
  static const bool mtp3_ru = [] {
    const char* s = getenv_axd_or_vxd("AXD_MTP3_RUNNER_UP", "VXD_MTP3_RUNNER_UP", "VX_MTP3_RUNNER_UP");
    return s && std::atoi(s) != 0;
  }();

  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;
  int relaxed_cnt = 0;
  const int M = static_cast<int>(tree.tokens.size());
  int cur_node = 0;

  while (true) {
    const auto& row = top20[cur_node];
    const int32_t am = row.ids[0];
    const float zmax = row.vals[0];

    auto passes = [&](int32_t tk) -> bool {
      if (is_protected_tok(am) || is_protected_tok(tk)) return false;
      if (!(eff_relax_r > 0.0) || !std::isfinite(zmax)) return false;
      for (int above = 0; above < engine::Top20Row::kK; ++above) {
        if (row.ids[above] < 0) break;
        if (row.ids[above] == tk) {
          const float zt = row.vals[above];
          if (!std::isfinite(zt)) return false;
          const double rel = std::exp(static_cast<double>(zt) - static_cast<double>(zmax));
          const double r_min = mtp3_ru ? 0.65 * eff_relax_r : eff_relax_r;
          return (rel >= eff_relax_r && above < engine::Top20Row::kK) || (mtp3_ru && above == 1 && rel >= r_min);
        }
      }
      return false;
    };

    int matched_child = -1;
    bool matched_relaxed = false;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == am) {
        matched_child = c;
        break;
      }
    }
    if (matched_child < 0 && eff_relax_r > 0.0) {
      for (int c = cur_node + 1; c < M; ++c) {
        if (tree.parent[static_cast<size_t>(c)] == cur_node && passes(tree.tokens[static_cast<size_t>(c)])) {
          matched_child = c;
          matched_relaxed = true;
          break;
        }
      }
    }

    if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
      const int32_t cand = tree.tokens[static_cast<size_t>(matched_child)];
      if (is_stop_tok(cand)) {
        bonus_tok = cand;
        break;
      }
      if (matched_relaxed) ++relaxed_cnt;
      accepted_nodes.push_back(matched_child);
      cur_node = matched_child;
    } else {
      bonus_tok = am;
      break;
    }
  }
  return relaxed_cnt;
}

void verify_specinfer_tree_sample(const engine::TreeWindow& tree,
                                  const float* target_logits,
                                  int V,
                                  float temperature,
                                  const int32_t* node_stoch_step,
                                  const int32_t* sparse_ids,
                                  const float* sparse_probs,
                                  int sel_top_k,
                                  const float* dense_chain_probs,
                                  int early_reject_leaf_node,
                                  int early_reject_step,
                                  int max_accept_draft,
                                  const std::function<bool(int32_t)>& is_stop_tok,
                                  std::mt19937_64& rng,
                                  std::vector<int32_t>& accepted_nodes,
                                  int32_t& bonus_tok,
                                  float top_p,
                                  int top_k,
                                  float min_p) {
  accepted_nodes.clear();
  accepted_nodes.push_back(0);
  bonus_tok = -1;

  const int M = static_cast<int>(tree.tokens.size());
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<float> p_orig;
  std::vector<float> p_rem;

  int cur_node = 0;
  while (true) {
    softmax_sample_probs(target_logits + static_cast<size_t>(cur_node) * V, V, temperature,
                         top_p, top_k, min_p, p_orig);
    p_rem = p_orig;

    // Collect children of `cur_node`: at most 1 stochastic child tested first, followed by deterministic children.
    int stoch_child = -1;
    std::vector<int> det_children;
    for (int c = cur_node + 1; c < M; ++c) {
      if (tree.parent[static_cast<size_t>(c)] != cur_node) continue;
      if (node_stoch_step && node_stoch_step[c] >= 0 && stoch_child < 0) {
        stoch_child = c;
      } else {
        det_children.push_back(c);
      }
    }

    int accepted_child = -1;
    bool resid_valid = true;

    if (stoch_child >= 0) {
      const int step = node_stoch_step[stoch_child];
      const int32_t cand = tree.tokens[static_cast<size_t>(stoch_child)];
      const float pt = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
      float qd = 1.0f;
      if (sparse_ids && sparse_probs && sel_top_k > 0) {
        qd = 0.0f;
        const size_t sb = static_cast<size_t>(step) * sel_top_k;
        for (int j = 0; j < sel_top_k; ++j) {
          if (sparse_ids[sb + j] == cand) qd += sparse_probs[sb + j];
        }
      } else if (dense_chain_probs) {
        qd = (cand >= 0 && cand < V)
                 ? std::max(1e-12f, dense_chain_probs[static_cast<size_t>(step) * V + cand])
                 : 1e-12f;
      }

      if (qd <= 0.0f ? (pt > 0.0f) : (u01(rng) * static_cast<double>(qd) < static_cast<double>(pt))) {
        accepted_child = stoch_child;
      } else {
        if (sparse_ids && sparse_probs && sel_top_k > 0) {
          const size_t sb = static_cast<size_t>(step) * sel_top_k;
          resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
        } else if (dense_chain_probs) {
          resid_valid = subtract_dense_q_and_normalize(p_rem, dense_chain_probs + static_cast<size_t>(step) * V, V);
        } else {
          resid_valid = zero_point_and_normalize(p_rem, cand, V);
        }
      }
    }

    // SpecInfer Theorem 3.1 Stage 2..B: test deterministic point-mass backup children against normalized residual `p_rem`!
    if (accepted_child < 0 && resid_valid) {
      for (int dc : det_children) {
        const int32_t cand = tree.tokens[static_cast<size_t>(dc)];
        const float pr = (cand >= 0 && cand < V) ? p_rem[static_cast<size_t>(cand)] : 0.0f;
        if (pr > 0.0f && u01(rng) < static_cast<double>(pr)) {
          accepted_child = dc;
          break;
        }
        if (!zero_point_and_normalize(p_rem, cand, V)) {
          resid_valid = false;
          break;
        }
      }
    }

    if (accepted_child >= 0) {
      const int32_t cand = tree.tokens[static_cast<size_t>(accepted_child)];
      if (is_stop_tok(cand) || static_cast<int>(accepted_nodes.size()) > max_accept_draft) {
        bonus_tok = cand;
        return;
      }
      accepted_nodes.push_back(accepted_child);
      cur_node = accepted_child;
      continue;
    }

    // Leaf or all children rejected at `cur_node`:
    if (stoch_child < 0 && det_children.empty() &&
        early_reject_leaf_node == cur_node && early_reject_step >= 0 &&
        sparse_ids && sparse_probs && sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(early_reject_step) * sel_top_k;
      resid_valid = subtract_sparse_q_and_normalize(p_rem, sparse_ids + sb, sparse_probs + sb, sel_top_k, V);
    }
    bonus_tok = sample_categorical(resid_valid ? p_rem : p_orig, rng);
    return;
  }
}

void build_dflash_verification_tree(const DFlashProposal& df_prop,
                                    const DFlashTreeBuildInput& in,
                                    const std::function<bool(int32_t)>& is_stop_tok,
                                    const std::function<double(int)>& estimate_verify_ms,
                                    engine::TreeWindow& tree,
                                    std::vector<JsonGrammarState>& node_states,
                                    std::vector<int32_t>& node_stoch_step,
                                    int& primary_chain_len,
                                    int& dflash2_early_reject_leaf,
                                    int& dflash2_early_reject_step) {
  tree.tokens.clear();
  tree.parent.clear();
  node_states.clear();
  primary_chain_len = 0;
  dflash2_early_reject_leaf = -1;
  dflash2_early_reject_step = -1;

  const int win_budget = std::clamp(in.win_budget, 1, engine::kMaxSpecWindow);
  if (static_cast<int>(node_stoch_step.size()) < win_budget) {
    node_stoch_step.assign(static_cast<size_t>(win_budget), -1);
  } else {
    std::fill(node_stoch_step.begin(), node_stoch_step.end(), -1);
  }

  const bool greedy = in.greedy;
  const bool has_grammar = (in.grammar != nullptr);

  // Pairwise-Selector Best-First Dynamic Draft Tree (`DDTree` COLM 2026 + `DForkTree` arXiv:2611.12356):
  // Deterministic function of prefix + DFlash block output -> 100% lossless at BOTH `T=0.0` AND `T>0`!
  const bool ddtree_env_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_DDTREE", "VXD_DDTREE");
    return !s || std::atoi(s) != 0;
  }();
  if (ddtree_env_on && !in.force_full_chain && in.ddtree != nullptr &&
      in.ddtree->depth > 0 && in.ddtree->top_k > 0 && win_budget >= 2) {
    const auto& dd = *in.ddtree;
    const int max_depth = std::min(dd.depth, DFlashDdTreeCandidates::kMaxDepth);
    const int top_k = std::min(dd.top_k, DFlashDdTreeCandidates::kMaxTopK);
    const int parent_stride = top_k + 1;

    // TALON Entropy-Adaptive DDTree edge temperature:
    //   - Sampling (`T > 0`) uses wider `0.45` (scaled down for `T > 1`) to capture multi-modal target mass.
    //   - Greedy (`T == 0`) uses `0.60` when root hit rate is high (EN prose/code/structured -> deep + sharp),
    //     smoothly widening down to `0.45` on high-entropy regimes (e.g. KO prose `ema_true_hit0 <= 0.56`).
    float base_scale = greedy ? 0.60f : 0.45f;
    if (greedy && in.cal_obs >= 2 && in.ema_true_hit0 < 0.72) {
      const double t_ent = std::clamp((0.72 - in.ema_true_hit0) / 0.16, 0.0, 1.0);
      base_scale = static_cast<float>(0.60 - 0.15 * t_ent);
    }
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_SCALE", "VXD_DDTREE_SCALE")) {
      const float v = std::strtof(s, nullptr);
      if (std::isfinite(v) && v >= 0.05f && v <= 4.0f) base_scale = v;
    }
    const float eff_scale = (!greedy && in.temperature > 1.0f)
                                ? std::min(base_scale, base_scale / in.temperature)
                                : base_scale;

    float fork_penalty = 0.0f;
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_FORK_PENALTY", "VXD_DDTREE_FORK_PENALTY")) {
      const float v = std::strtof(s, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 4.0f) fork_penalty = v;
    }

    float pmi_bonus = 0.35f;
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_PMI_BONUS", "VXD_DDTREE_PMI_BONUS")) {
      const float v = std::strtof(s, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 4.0f) pmi_bonus = v;
    }

    float mass_w = 0.0f;
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_MASS_W", "VXD_DDTREE_MASS_W")) {
      const float v = std::strtof(s, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 2.0f) mass_w = v;
    }

    float compat_w = 0.80f;
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_COMPAT_W", "VXD_DDTREE_COMPAT_W")) {
      const float v = std::strtof(s, nullptr);
      if (std::isfinite(v) && v >= 0.0f && v <= 2.0f) compat_w = v;
    }

    int fixed_m = 0;
    if (const char* s = getenv_axd_or_vxd("AXD_DDTREE_FIXED_M", "VXD_DDTREE_FIXED_M")) {
      fixed_m = std::max(0, std::atoi(s));
    }

    struct DdNode {
      int32_t token = 0;
      int parent = -1;
      int depth = 0;
      int cand_idx = -1;  // Index in `dd.cand_ids[(depth-1)*top_k ..]` (`top_k` for root, `-1` for forced)
      float score = 0.0f;
      double ev_reach = 1.0;
      bool off_spine = false;
      JsonGrammarState gstate = {};
    };
    struct PoolEntry {
      int parent_nid = 0;
      int32_t tok = 0;
      int cand_idx = -1;
      float score = -1e30f;
      double ev_reach = 0.0;
      bool off_spine = false;
      bool active = false;
      JsonGrammarState gstate = {};
    };

    std::vector<DdNode> nodes;
    nodes.reserve(static_cast<size_t>(win_budget));
    nodes.push_back(DdNode{in.cur_tok, -1, 0, top_k, 0.0f, 1.0, false, has_grammar ? in.g_state : JsonGrammarState{}});

    std::vector<PoolEntry> pool;
    pool.reserve(static_cast<size_t>(win_budget) * static_cast<size_t>(top_k));

    // Online calibration exponent for greedy bucket-cost estimation:
    double cal_exp = 1.0;
    if (greedy && in.eff_relax_r <= 0.0f && in.cal_obs >= 2 && (in.ema_pred_p0 - in.ema_true_hit0) >= 0.08) {
      const double p_e = std::clamp(in.ema_pred_p0, 0.25, 0.90);
      const double h_e = std::clamp(in.ema_true_hit0, 0.12, p_e - 0.01);
      cal_exp = std::clamp(std::log(h_e) / std::log(p_e), 1.0, 2.2);
    }

    auto expand_node = [&](int nid) {
      const int d = nodes[static_cast<size_t>(nid)].depth;
      if (d >= max_depth) return;

      int p_idx = -1;
      if (d == 0) {
        p_idx = top_k;
      } else if (nodes[static_cast<size_t>(nid)].cand_idx >= 0 &&
                 nodes[static_cast<size_t>(nid)].cand_idx < top_k) {
        p_idx = nodes[static_cast<size_t>(nid)].cand_idx;
      } else {
        const int32_t ptok = nodes[static_cast<size_t>(nid)].token;
        const size_t prev_base = static_cast<size_t>(d - 1) * static_cast<size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
          if (dd.cand_ids[prev_base + static_cast<size_t>(k)] == ptok) {
            p_idx = k;
            break;
          }
        }
      }

      const size_t row_base = static_cast<size_t>(d) * static_cast<size_t>(top_k);
      const size_t compat_base =
          (dd.has_compat && p_idx >= 0)
              ? ((static_cast<size_t>(d) * static_cast<size_t>(parent_stride) + static_cast<size_t>(p_idx)) *
                 static_cast<size_t>(top_k))
              : 0;

      // Optional DForkTree PMI re-anchoring hint & UMiss rescue from TokenRecyclingCache / SuffixTreeDrafter:
      int32_t pmi_hint_tok = -1;
      int32_t rec_rescue_tok = -1;
      if (in.recycling != nullptr && !has_grammar) {
        const int p_nid = nodes[static_cast<size_t>(nid)].parent;
        const int32_t prev_t = (p_nid >= 0) ? nodes[static_cast<size_t>(p_nid)].token : in.prev_root_tok;
        const auto rec = in.recycling->propose_continuation(nodes[static_cast<size_t>(nid)].token, prev_t, 0.0f, -1, 0.45f);
        if (rec.source != TokenRecyclingCache::kNone && rec.top1 >= 0 && !is_stop_tok(rec.top1)) {
          rec_rescue_tok = rec.top1;
          if (nodes[static_cast<size_t>(nid)].off_spine && pmi_bonus > 0.0f) {
            pmi_hint_tok = rec.top1;
          }
        }
      }
      int32_t sfx_rescue_tok = -1;
      if (nid == 0 && in.suffix_drafter != nullptr && in.suffix_drafter->history().size() >= 4) {
        const auto& h = in.suffix_drafter->history();
        const size_t tail_n = std::min<size_t>(h.size(), 512);
        std::vector<int32_t> seq_buf;
        seq_buf.reserve(tail_n + 1);
        seq_buf.insert(seq_buf.end(), h.end() - static_cast<std::ptrdiff_t>(tail_n), h.end());
        seq_buf.push_back(in.cur_tok);
        int km = 0;
        const int jm = find_recent_kgram(seq_buf.data(), static_cast<int>(seq_buf.size()), /*min_k=*/2, km);
        if (jm >= 0 && jm + km < static_cast<int>(seq_buf.size()) - 1) {
          const int32_t nxt = seq_buf[static_cast<size_t>(jm + km)];
          if (nxt >= 0 && !is_stop_tok(nxt) &&
              (!has_grammar || in.grammar->is_token_allowed(nodes[0].gstate, nxt))) {
            sfx_rescue_tok = nxt;
          }
        }
      }

      int32_t valid_tok[DFlashDdTreeCandidates::kMaxTopK];
      int valid_cidx[DFlashDdTreeCandidates::kMaxTopK];
      float raw_s[DFlashDdTreeCandidates::kMaxTopK];
      float scaled_s[DFlashDdTreeCandidates::kMaxTopK];
      int n_valid = 0;
      int best_v = 0;
      float best_raw = -1e38f;
      float max_raw = -1e38f;
      float max_scaled = -1e38f;

      for (int c = 0; c < top_k; ++c) {
        const int32_t tok = dd.cand_ids[row_base + static_cast<size_t>(c)];
        const float u = dd.cand_unary[row_base + static_cast<size_t>(c)];
        if (tok < 0 || !std::isfinite(u) || is_stop_tok(tok)) continue;
        bool dup = false;
        for (int j = 0; j < n_valid; ++j) {
          if (valid_tok[j] == tok) { dup = true; break; }
        }
        if (dup) continue;
        if (has_grammar && !in.grammar->is_token_allowed(nodes[static_cast<size_t>(nid)].gstate, tok)) continue;

        float dot = (dd.has_compat && p_idx >= 0) ? dd.compat[compat_base + static_cast<size_t>(c)] : 0.0f;
        if (!std::isfinite(dot)) dot = 0.0f;
        float r = u + compat_w * dot;
        if (tok == pmi_hint_tok) r += pmi_bonus;
        const float sc = eff_scale * r;

        valid_tok[n_valid] = tok;
        valid_cidx[n_valid] = c;
        raw_s[n_valid] = r;
        scaled_s[n_valid] = sc;
        if (r > best_raw) {
          best_raw = r;
          best_v = n_valid;
        }
        if (r > max_raw) max_raw = r;
        if (sc > max_scaled) max_scaled = sc;
        ++n_valid;
      }

      if (n_valid == 0) {
        if (has_grammar && in.gram_jump_on) {
          const auto jf = in.grammar->forced_tokens(nodes[static_cast<size_t>(nid)].gstate, 1);
          if (!jf.empty() && !is_stop_tok(jf[0])) {
            const int32_t ft = jf[0];
            PoolEntry pe;
            pe.parent_nid = nid;
            pe.tok = ft;
            pe.cand_idx = -1;
            pe.score = nodes[static_cast<size_t>(nid)].score - 0.01f;
            pe.ev_reach = nodes[static_cast<size_t>(nid)].ev_reach * 0.99;
            pe.off_spine = nodes[static_cast<size_t>(nid)].off_spine;
            pe.active = true;
            pe.gstate = in.grammar->advance(nodes[static_cast<size_t>(nid)].gstate, ft);
            pool.push_back(pe);
          }
        }
        return;
      }

      double z_scaled = 0.0;
      double z_raw = 0.0;
      for (int j = 0; j < n_valid; ++j) {
        z_scaled += std::exp(static_cast<double>(scaled_s[j] - max_scaled));
        z_raw += std::exp(static_cast<double>(raw_s[j] - max_raw));
      }
      const float lse_scaled = (z_scaled > 0.0) ? (max_scaled + static_cast<float>(std::log(z_scaled))) : max_scaled;
      const double mass = std::isfinite(dd.row_mass[d]) ? std::clamp(static_cast<double>(dd.row_mass[d]), 0.05, 1.0) : 1.0;

      const float base_score = nodes[static_cast<size_t>(nid)].score;
      const double base_ev = nodes[static_cast<size_t>(nid)].ev_reach;
      const bool parent_off_spine = nodes[static_cast<size_t>(nid)].off_spine;
      const float log_mass_pen = (mass_w > 0.0f && mass < 0.9999)
                                     ? (mass_w * static_cast<float>(std::log(mass)))
                                     : 0.0f;

      for (int j = 0; j < n_valid; ++j) {
        const bool child_off = parent_off_spine || (j != best_v);
        const float fpen = (parent_off_spine && fork_penalty > 0.0f) ? (-fork_penalty) : 0.0f;
        const float edge_logp = (scaled_s[j] - lse_scaled) + log_mass_pen + fpen;
        const double raw_p = (z_raw > 0.0) ? (mass * std::exp(static_cast<double>(raw_s[j] - max_raw)) / z_raw) : 0.0;
        const double edge_ev = greedy ? std::clamp(std::pow(clamp_prob_d(raw_p), cal_exp), 1e-6, 0.995)
                                      : std::clamp(std::exp(static_cast<double>(scaled_s[j] - lse_scaled)) * mass, 1e-6, 0.995);

        PoolEntry pe;
        pe.parent_nid = nid;
        pe.tok = valid_tok[j];
        pe.cand_idx = valid_cidx[j];
        pe.score = base_score + edge_logp;
        pe.ev_reach = base_ev * edge_ev;
        pe.off_spine = child_off;
        pe.active = std::isfinite(pe.score);
        if (has_grammar) {
          pe.gstate = in.grammar->advance(nodes[static_cast<size_t>(nid)].gstate, pe.tok);
        }
        pool.push_back(pe);
      }

      // UMiss Rescue: when significant probability mass (`1 - mass >= 0.03`) lies outside DFlash top-K,
      // inject deterministic Suffix / TokenRecycling continuation(s) not already in `valid_tok`.
      if (mass < 0.97) {
        const int32_t ext_cands[2] = {sfx_rescue_tok, rec_rescue_tok};
        int32_t added_ext = -1;
        const double p_ext = std::clamp((1.0 - mass) * 0.60, 0.015, 0.28);
        const float fpen = (parent_off_spine && fork_penalty > 0.0f) ? (-fork_penalty) : 0.0f;
        const float ext_score = base_score + static_cast<float>(std::log(p_ext)) + fpen;
        for (int32_t tc : ext_cands) {
          if (tc < 0 || tc == added_ext || is_stop_tok(tc)) continue;
          bool exists = false;
          for (int j = 0; j < n_valid; ++j) {
            if (valid_tok[j] == tc) { exists = true; break; }
          }
          if (exists) continue;
          if (has_grammar && !in.grammar->is_token_allowed(nodes[static_cast<size_t>(nid)].gstate, tc)) continue;
          PoolEntry pe;
          pe.parent_nid = nid;
          pe.tok = tc;
          pe.cand_idx = -1;
          pe.score = ext_score;
          pe.ev_reach = base_ev * p_ext;
          pe.off_spine = true;
          pe.active = std::isfinite(pe.score);
          if (has_grammar) {
            pe.gstate = in.grammar->advance(nodes[static_cast<size_t>(nid)].gstate, tc);
          }
          pool.push_back(pe);
          added_ext = tc;
        }
      }
    };

    expand_node(0);
    while (static_cast<int>(nodes.size()) < win_budget) {
      int best_pi = -1;
      for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
        if (!pool[static_cast<size_t>(i)].active) continue;
        if (best_pi < 0 || pool[static_cast<size_t>(i)].score > pool[static_cast<size_t>(best_pi)].score) {
          best_pi = i;
        }
      }
      if (best_pi < 0) break;
      auto& picked = pool[static_cast<size_t>(best_pi)];
      picked.active = false;
      const int idx = static_cast<int>(nodes.size());
      const int p_nid = picked.parent_nid;
      nodes.push_back(DdNode{
          picked.tok,
          p_nid,
          nodes[static_cast<size_t>(p_nid)].depth + 1,
          picked.cand_idx,
          picked.score,
          picked.ev_reach,
          picked.off_spine,
          picked.gstate,
      });
      if (static_cast<int>(nodes.size()) < win_budget) {
        expand_node(idx);
      }
    }

    const int full_n = static_cast<int>(nodes.size());
    int best_B = full_n;
    if (fixed_m > 0) {
      best_B = std::clamp(fixed_m, 1, full_n);
    } else if (full_n > 2) {
      const double dms = std::max(0.5, in.dms);
      int cand_buckets[4];
      int n_cb = 0;
      if (in.is_target_offloading) {
        for (int raw_b : {8, 16, 24, 32}) {
          const int b = std::min(raw_b, full_n);
          if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) cand_buckets[n_cb++] = b;
        }
      } else {
        for (int raw_b : {16, 32}) {
          const int b = std::min(raw_b, full_n);
          if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) cand_buckets[n_cb++] = b;
        }
      }
      double best_score = -1.0;
      for (int bi = 0; bi < n_cb; ++bi) {
        const int B = cand_buckets[bi];
        double e_tau = 1.0;
        for (int i = 1; i < B; ++i) {
          e_tau += nodes[static_cast<size_t>(i)].ev_reach;
        }
        const double cost_ms = estimate_verify_ms(B) + dms + 0.20;
        const double sc = e_tau / cost_ms;
        if (sc > best_score) {
          best_score = sc;
          best_B = B;
        }
      }
    }

    int max_d = 0;
    for (int i = 0; i < best_B; ++i) {
      tree.tokens.push_back(nodes[static_cast<size_t>(i)].token);
      tree.parent.push_back(nodes[static_cast<size_t>(i)].parent);
      node_stoch_step[static_cast<size_t>(i)] = -1;
      if (has_grammar) node_states.push_back(nodes[static_cast<size_t>(i)].gstate);
      if (nodes[static_cast<size_t>(i)].depth > max_d) max_d = nodes[static_cast<size_t>(i)].depth;
    }
    primary_chain_len = max_d;
    return;
  }

  tree.tokens.push_back(in.cur_tok);
  tree.parent.push_back(-1);
  if (has_grammar) node_states.push_back(in.g_state);

  const int K_cap = std::min(win_budget - 1,
                             has_grammar && in.gram_jump_on ? (engine::kMaxSpecWindow - 1)
                                                            : static_cast<int>(df_prop.n_draft));
  std::array<JsonGrammarState, engine::kMaxSpecWindow> g_chain{};
  if (has_grammar) g_chain[0] = in.g_state;

  std::vector<int32_t> cand_toks;
  std::vector<float> cand_probs;
  std::vector<int32_t> cand_stoch;
  cand_toks.reserve(static_cast<size_t>(std::max(0, K_cap)));
  cand_probs.reserve(static_cast<size_t>(std::max(0, K_cap)));
  cand_stoch.reserve(static_cast<size_t>(std::max(0, K_cap)));

  int grammar_blocked_step = -1;
  bool chain_ends_with_stop = false;
  bool on_stoch_chain = !greedy;

  for (int step = 0; step < K_cap; ) {
    const bool have_df = (step < df_prop.n_draft);
    const int32_t d_out = have_df ? df_prop.toks[step] : -1;
    bool primary_ok = have_df;
    if (primary_ok && has_grammar) {
      primary_ok = is_stop_tok(d_out)
                       ? in.grammar->can_end(g_chain[static_cast<size_t>(step)])
                       : in.grammar->is_token_allowed(g_chain[static_cast<size_t>(step)], d_out);
    }
    if (primary_ok) {
      if (is_stop_tok(d_out)) {
        if (!greedy && on_stoch_chain) {
          cand_toks.push_back(d_out);
          cand_probs.push_back(df_prop.probs[step]);
          cand_stoch.push_back(step);
          chain_ends_with_stop = true;
          if (has_grammar) g_chain[static_cast<size_t>(step + 1)] = g_chain[static_cast<size_t>(step)];
        }
        break;
      }
      cand_toks.push_back(d_out);
      cand_probs.push_back(df_prop.probs[step]);
      cand_stoch.push_back(on_stoch_chain ? step : -1);
      if (has_grammar) {
        g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], d_out);
      }
      ++step;
      continue;
    }

    if (!has_grammar) break;

    // Grammar-guided rescue: (a) Full Top-16 DFlash candidate scan (greedy), then (b) Lossless Grammar Jump-Forward!
    int32_t rescued = -1;
    if (greedy && have_df && in.df_sparse_ids != nullptr && in.sel_top_k > 0) {
      const size_t sb = static_cast<size_t>(step) * static_cast<size_t>(in.sel_top_k);
      for (int j = 0; j < in.sel_top_k; ++j) {
        const int32_t cid = in.df_sparse_ids[sb + static_cast<size_t>(j)];
        if (cid >= 0 && !is_stop_tok(cid) &&
            in.grammar->is_token_allowed(g_chain[static_cast<size_t>(step)], cid)) {
          rescued = cid;
          break;
        }
      }
    }
    if (rescued >= 0) {
      cand_toks.push_back(rescued);
      cand_probs.push_back(0.72f);
      cand_stoch.push_back(-1);
      g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], rescued);
      on_stoch_chain = false;
      ++step;
      continue;
    }

    if (in.gram_jump_on && (greedy || !on_stoch_chain || !have_df)) {
      const auto jf = in.grammar->forced_tokens(g_chain[static_cast<size_t>(step)], K_cap - step);
      if (!jf.empty()) {
        on_stoch_chain = false;
        bool hit_stop = false;
        for (int32_t ft : jf) {
          if (step >= K_cap) break;
          if (is_stop_tok(ft)) {
            hit_stop = true;
            break;
          }
          cand_toks.push_back(ft);
          cand_probs.push_back(0.995f);
          cand_stoch.push_back(-1);
          g_chain[static_cast<size_t>(step + 1)] = in.grammar->advance(g_chain[static_cast<size_t>(step)], ft);
          ++step;
        }
        if (hit_stop) break;
        continue;
      }
    }

    if (on_stoch_chain && have_df) {
      grammar_blocked_step = step;
    }
    break;
  }

  const int K_valid = static_cast<int>(cand_toks.size());

  // CRITICAL (`T > 0` SpecInfer Unbiasedness):
  // At `!greedy` (`temperature > 0.0f`), `df_prop.probs[step]` and `df_prop.alt_prob[step]` depend on the realized
  // stochastic sample `chosen_k`. Pruning the primary chain based on a realized draw's probability selectively keeps
  // high-probability samples and drops low-probability samples before rejection sampling against unpruned `q`.
  // Therefore `!greedy` ALWAYS takes the unpruned linear chain path (`in.force_full_chain || !greedy`).
  if (K_valid == 0) {
    if (!greedy && grammar_blocked_step == 0) {
      dflash2_early_reject_step = 0;
    }
  } else if (in.force_full_chain || !greedy) {
    for (int step = 0; step < K_valid; ++step) {
      const int nid = static_cast<int>(tree.tokens.size());
      tree.parent.push_back(nid - 1);
      tree.tokens.push_back(cand_toks[static_cast<size_t>(step)]);
      node_stoch_step[static_cast<size_t>(nid)] = cand_stoch[static_cast<size_t>(step)];
      if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
    }
    primary_chain_len = K_valid;
    if (!greedy && grammar_blocked_step == K_valid) {
      dflash2_early_reject_leaf = K_valid;
      dflash2_early_reject_step = K_valid;
    }
  } else {
    // Greedy (`T == 0.0`) Bucket-Cost + Multi-Branch EV Optimizer:
    const double gamma = (in.eff_relax_r > 0.0f)
                             ? (in.prose_now ? 0.78 : 0.72)
                             : (in.prose_now ? 1.25 : 1.12);
    const double kMinBranchEv = (win_budget > 16) ? 0.00025 : 0.002;

    double cal_alpha = 1.0;
    double cal_exp = 1.0;
    double root_br_boost = 1.0;
    double step1_br_boost = 1.0;
    if (in.eff_relax_r <= 0.0f && in.cal_obs >= 2 && (in.ema_pred_p0 - in.ema_true_hit0) >= 0.08) {
      if (in.ema_pred_p0 >= 0.72) {
        const double raw_ratio = in.ema_true_hit0 / std::max(0.25, in.ema_pred_p0);
        cal_alpha = std::clamp(raw_ratio, 0.76, 1.0);
        const double p0_raw = clamp_prob_d(cand_probs[0]);
        const double p0_cal = std::clamp(p0_raw * cal_alpha, 0.25, 0.98);
        const double miss_cal = std::max(0.05, 1.0 - p0_cal);
        double sum_br_raw = 0.0;
        for (int rk = 1; rk < DFlashProposal::kRootTopK; ++rk) {
          if (df_prop.root_rank_tok[rk] < 0) break;
          sum_br_raw += std::pow(clamp_prob_d(df_prop.root_rank_prob[rk]), 0.70);
        }
        if (sum_br_raw > 1e-6) {
          root_br_boost = std::clamp((miss_cal * 0.75) / sum_br_raw, 1.0, 2.2);
        }
      } else if (in.ema_pred_p0 >= 0.40 && in.ema_true_hit0 < 0.54) {
        const double p_e = std::clamp(in.ema_pred_p0, 0.25, 0.72);
        const double h_e = std::clamp(in.ema_true_hit0, 0.12, p_e - 0.01);
        cal_exp = std::clamp(std::log(h_e) / std::log(p_e), 1.0, 2.2);
        const double p0_raw = clamp_prob_d(cand_probs[0]);
        const double p0_cal = std::clamp(std::pow(p0_raw, cal_exp), 0.15, 0.985);
        const double miss_cal = std::max(0.05, 1.0 - p0_cal);
        double sum_br_raw = 0.0;
        for (int rk = 1; rk < DFlashProposal::kRootTopK; ++rk) {
          if (df_prop.root_rank_tok[rk] < 0) break;
          sum_br_raw += std::pow(clamp_prob_d(df_prop.root_rank_prob[rk]), 0.70);
        }
        if (sum_br_raw > 1e-6) {
          root_br_boost = std::clamp((miss_cal * 0.90) / sum_br_raw, 1.0, 3.0);
        }
        step1_br_boost = std::clamp(1.0 + (cal_exp - 1.0) * 0.65, 1.0, 1.8);
      }
    }

    auto cal_prob = [&](float p_raw) -> double {
      const double p = clamp_prob_d(p_raw);
      return (cal_exp > 1.0) ? std::clamp(std::pow(p, cal_exp), 1e-6, 0.995)
                             : std::clamp(p * cal_alpha, 1e-6, 0.995);
    };

    std::array<double, engine::kMaxSpecWindow> reach{};
    reach[0] = 1.0;
    for (int s = 0; s < K_valid; ++s) {
      reach[static_cast<size_t>(s + 1)] = reach[static_cast<size_t>(s)] * cal_prob(cand_probs[static_cast<size_t>(s)]);
    }
    const int eff_win_budget =
        (win_budget > 16 && !in.prose_now && K_valid <= 15 && !in.is_target_offloading) ? 16 : win_budget;
    const double br_gamma =
        (cal_exp > 1.15) ? 1.0 : ((in.prose_now && eff_win_budget > 16 && in.eff_relax_r <= 0.0f) ? 1.0 : gamma);
    const double eff_min_branch_ev =
        (cal_exp > 1.15) ? 0.002 : ((eff_win_budget > 16) ? kMinBranchEv : 0.002);

    struct BranchFam {
      int parent_step = 0;
      int len = 0;
      int32_t tok[3] = {-1, -1, -1};
      double ev[3] = {0.0, 0.0, 0.0};
      JsonGrammarState gst[3] = {};
    };
    std::vector<BranchFam> fams;
    fams.reserve(32);

    auto fam_sib_exists = [&](int p_step, int32_t t0) -> bool {
      if (p_step < K_valid && cand_toks[static_cast<size_t>(p_step)] == t0) return true;
      for (const auto& ef : fams) {
        if (ef.parent_step == p_step && ef.tok[0] == t0) return true;
      }
      return false;
    };

    auto try_build_fam = [&](int p_step, int32_t t0, float p0,
                             int32_t t1, float p1, int32_t t2, float p2,
                             bool allow_low_ev = false) {
      if (t0 < 0 || is_stop_tok(t0) || fam_sib_exists(p_step, t0)) return;
      JsonGrammarState gs0 = has_grammar ? g_chain[static_cast<size_t>(p_step)] : JsonGrammarState{};
      if (has_grammar && !in.grammar->is_token_allowed(gs0, t0)) return;
      const double eff_p0 = (p_step == 0 && root_br_boost > 1.0)
                                ? std::min(0.85, std::pow(clamp_prob_d(p0), 0.70) * root_br_boost)
                                : ((p_step == 1 && step1_br_boost > 1.0)
                                       ? std::min(0.75, std::pow(clamp_prob_d(p0), 0.80) * step1_br_boost)
                                       : clamp_prob_d(p0));
      const double pq0 = reach[static_cast<size_t>(p_step)] * clamp_prob_d(eff_p0);
      const double ev0 = std::pow(pq0, br_gamma);
      if (!allow_low_ev && ev0 < eff_min_branch_ev) return;

      BranchFam bf;
      bf.parent_step = p_step;
      bf.tok[0] = t0;
      bf.ev[0] = ev0;
      if (has_grammar) bf.gst[0] = in.grammar->advance(gs0, t0);
      bf.len = 1;

      if (t1 >= 0 && !is_stop_tok(t1) &&
          (!has_grammar || in.grammar->is_token_allowed(bf.gst[0], t1))) {
        const double pq1 = pq0 * cal_prob(p1);
        const double ev1 = std::pow(pq1, br_gamma);
        if (allow_low_ev || ev1 >= eff_min_branch_ev) {
          bf.tok[1] = t1;
          bf.ev[1] = ev1;
          if (has_grammar) bf.gst[1] = in.grammar->advance(bf.gst[0], t1);
          bf.len = 2;

          if (t2 >= 0 && !is_stop_tok(t2) &&
              (!has_grammar || in.grammar->is_token_allowed(bf.gst[1], t2))) {
            const double pq2 = pq1 * cal_prob(p2);
            const double ev2 = std::pow(pq2, br_gamma);
            if (allow_low_ev || ev2 >= eff_min_branch_ev) {
              bf.tok[2] = t2;
              bf.ev[2] = ev2;
              if (has_grammar) bf.gst[2] = in.grammar->advance(bf.gst[1], t2);
              bf.len = 3;
            }
          }
        }
      }
      fams.push_back(bf);
    };

    const int max_fork_step = std::min({K_valid, static_cast<int>(df_prop.n_draft), (eff_win_budget > 16) ? 14 : 8});
    for (int p = 0; p < max_fork_step; ++p) {
      if (chain_ends_with_stop && p == K_valid - 1) break;
      if (has_grammar && cand_toks[static_cast<size_t>(p)] != df_prop.toks[p]) continue;
      try_build_fam(p, df_prop.alt_tok[p], df_prop.alt_prob[p],
                    df_prop.alt_cont1[p], df_prop.alt_cont1_prob[p],
                    df_prop.alt_cont2[p], df_prop.alt_cont2_prob[p],
                    /*allow_low_ev=*/(eff_win_budget > 16 ? (p <= 3) : (p <= 1)));
      if (p == 0) {
        for (int rk = 2; rk < DFlashProposal::kRootTopK; ++rk) {
          const int32_t rt = df_prop.root_rank_tok[rk];
          if (rt < 0) break;
          const int32_t rc1 = (rk < 12) ? df_prop.root_rank_cont1[rk] : -1;
          const float rp1 = (rk < 12) ? df_prop.root_rank_cont1_prob[rk] : 0.0f;
          const int32_t rc2 = (rk < 8) ? df_prop.root_rank_cont2[rk] : -1;
          const float rp2 = (rk < 8) ? df_prop.root_rank_cont2_prob[rk] : 0.0f;
          try_build_fam(0, rt, df_prop.root_rank_prob[rk], rc1, rp1, rc2, rp2, /*allow_low_ev=*/true);
        }
      } else if (p == 1) {
        for (int rk = 2; rk < DFlashProposal::kStep1TopK; ++rk) {
          const int32_t st = df_prop.step1_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(1, st, df_prop.step1_rank_prob[rk],
                        df_prop.step1_rank_cont1[rk], df_prop.step1_rank_cont1_prob[rk],
                        -1, 0.0f, /*allow_low_ev=*/true);
        }
      } else if (p == 2 && eff_win_budget > 16 && cal_exp <= 1.15) {
        for (int rk = 2; rk < DFlashProposal::kStep2TopK; ++rk) {
          const int32_t st = df_prop.step2_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(2, st, df_prop.step2_rank_prob[rk], -1, 0.0f, -1, 0.0f, /*allow_low_ev=*/false);
        }
      } else if (p == 3 && eff_win_budget > 16 && cal_exp <= 1.15) {
        for (int rk = 2; rk < DFlashProposal::kStep3TopK; ++rk) {
          const int32_t st = df_prop.step3_rank_tok[rk];
          if (st < 0) break;
          try_build_fam(3, st, df_prop.step3_rank_prob[rk], -1, 0.0f, -1, 0.0f, /*allow_low_ev=*/false);
        }
      }
    }

    const double dms = std::max(0.5, in.dms);
    int cand_buckets[4];
    int n_cb = 0;
    if (in.is_target_offloading) {
      for (int raw_b : {8, 16, 24, 32}) {
        const int b = std::min(raw_b, eff_win_budget);
        if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) {
          cand_buckets[n_cb++] = b;
        }
      }
    } else {
      for (int raw_b : {8, 16, 32}) {
        const int b = std::min(raw_b, eff_win_budget);
        if (b >= 2 && (n_cb == 0 || cand_buckets[n_cb - 1] != b)) {
          cand_buckets[n_cb++] = b;
        }
      }
    }

    double best_score = -1.0;
    int best_B = cand_buckets[std::max(0, n_cb - 1)];
    int best_L = std::min(K_valid, eff_win_budget - 1);
    std::vector<int> best_take(fams.size(), 0);
    std::vector<int> cur_take(fams.size(), 0);

    for (int bi = 0; bi < n_cb; ++bi) {
      const int B = cand_buckets[bi];
      const int L_max = std::min(K_valid, B - 1);
      const int L_min = (cal_exp > 1.15 && reach[2] < 0.25)
                            ? ((B >= 8 && L_max >= 2 && reach[1] >= 0.25) ? 2 : 1)
                            : ((B >= 8 && L_max >= 3 && reach[1] >= 0.25) ? 3 : 1);
      for (int L = L_min; L <= L_max; ++L) {
        double e_tau = 1.0;
        for (int s = 0; s < L; ++s) {
          e_tau += std::pow(reach[static_cast<size_t>(s + 1)], gamma);
        }
        std::fill(cur_take.begin(), cur_take.end(), 0);
        const int free_slots = (B - 1) - L;
        int used_extra = 0;
        for (int sl = 0; sl < free_slots; ++sl) {
          int best_f = -1;
          double best_ev = -1.0;
          for (size_t fi = 0; fi < fams.size(); ++fi) {
            if (fams[fi].parent_step >= L) continue;
            const int d = cur_take[fi];
            if (d < fams[fi].len && fams[fi].ev[d] > best_ev) {
              best_ev = fams[fi].ev[d];
              best_f = static_cast<int>(fi);
            }
          }
          if (best_f < 0) break;
          cur_take[static_cast<size_t>(best_f)] += 1;
          e_tau += best_ev;
          ++used_extra;
        }
        const int actual_rows = 1 + L + used_extra;
        const double cost_ms = estimate_verify_ms(actual_rows) + dms + 0.20;
        const double score = e_tau / cost_ms;
        if (score > best_score) {
          best_score = score;
          best_B = B;
          best_L = L;
          best_take = cur_take;
        }
      }
    }

    std::vector<int32_t> final_chain(cand_toks.begin(), cand_toks.begin() + best_L);
    int total_branch_nodes = 0;
    for (size_t fi = 0; fi < fams.size(); ++fi) {
      if (fams[fi].parent_step < best_L) total_branch_nodes += best_take[fi];
    }
    if (!has_grammar && in.dflash_suffix_on && in.suffix_drafter != nullptr && best_L >= 3) {
      const int max_sfx_cap = std::max(best_L, (eff_win_budget - 1) - total_branch_nodes);
      if (static_cast<int>(final_chain.size()) < max_sfx_cap) {
        apply_suffix_extend(in.suffix_drafter->history().data(),
                            static_cast<int>(in.suffix_drafter->history().size()),
                            in.cur_tok, is_stop_tok, max_sfx_cap, final_chain, best_B);
      }
    }

    const int final_L = static_cast<int>(final_chain.size());
    for (int step = 0; step < final_L; ++step) {
      const int nid = static_cast<int>(tree.tokens.size());
      tree.parent.push_back(nid - 1);
      tree.tokens.push_back(final_chain[static_cast<size_t>(step)]);
      node_stoch_step[static_cast<size_t>(nid)] = -1;
      if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(step + 1)]);
    }
    primary_chain_len = final_L;

    std::vector<int> fam_last_nid(fams.size(), -1);
    for (size_t fi = 0; fi < fams.size(); ++fi) {
      const int tk = best_take[fi];
      if (tk <= 0 || fams[fi].parent_step >= best_L) continue;
      int cur_p = fams[fi].parent_step;
      for (int d = 0; d < tk && static_cast<int>(tree.tokens.size()) < eff_win_budget; ++d) {
        const int nid = static_cast<int>(tree.tokens.size());
        tree.parent.push_back(cur_p);
        tree.tokens.push_back(fams[fi].tok[d]);
        node_stoch_step[static_cast<size_t>(nid)] = -1;
        if (has_grammar) node_states.push_back(fams[fi].gst[d]);
        cur_p = nid;
      }
      fam_last_nid[fi] = cur_p;
    }

    if (in.recycling != nullptr && !has_grammar && tree.tokens.size() >= 2) {
      const int cur_m = static_cast<int>(tree.tokens.size());
      const int hw_tile_cap = std::min(eff_win_budget, std::max(best_B, (cur_m <= 8) ? 8 : ((cur_m <= 16) ? 16 : 32)));
      auto has_child = [&](int p_nid, int32_t tk) -> bool {
        for (size_t i = static_cast<size_t>(p_nid + 1); i < tree.tokens.size(); ++i) {
          if (tree.parent[i] == p_nid && tree.tokens[i] == tk) return true;
        }
        return false;
      };
      for (int p = 0; p <= final_L && static_cast<int>(tree.tokens.size()) < hw_tile_cap; ++p) {
        const int32_t tok_p = tree.tokens[static_cast<size_t>(p)];
        const int32_t prev_p = (p == 0) ? in.prev_root_tok : tree.tokens[static_cast<size_t>(p - 1)];
        const auto prop = in.recycling->propose_continuation(tok_p, prev_p, 0.0f, -1, 0.45f);
        if (prop.source != TokenRecyclingCache::kNone && prop.top1 >= 0 &&
            !is_stop_tok(prop.top1) && !has_child(p, prop.top1)) {
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(p);
          tree.tokens.push_back(prop.top1);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (static_cast<int>(tree.tokens.size()) < hw_tile_cap &&
              (prop.source == TokenRecyclingCache::kCarryover || prop.source == TokenRecyclingCache::kTrigram)) {
            const auto prop2 = in.recycling->propose_continuation(prop.top1, tok_p, 0.0f, -1, 0.45f);
            if (prop2.source != TokenRecyclingCache::kNone && prop2.top1 >= 0 && !is_stop_tok(prop2.top1)) {
              const int nid2 = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid);
              tree.tokens.push_back(prop2.top1);
              node_stoch_step[static_cast<size_t>(nid2)] = -1;
            }
          }
        }
      }
    }

    if (tree.tokens.size() >= 2) {
      const int cur_m = static_cast<int>(tree.tokens.size());
      const int hw_tile_cap = std::min(eff_win_budget, std::max(best_B, (cur_m <= 8) ? 8 : ((cur_m <= 16) ? 16 : 32)));
      auto has_child = [&](int p_nid, int32_t tk) -> bool {
        for (size_t i = static_cast<size_t>(p_nid + 1); i < tree.tokens.size(); ++i) {
          if (tree.parent[i] == p_nid && tree.tokens[i] == tk) return true;
        }
        return false;
      };
      int chain_tail_step = (final_L == best_L) ? best_L : K_valid;
      int chain_tail_nid = final_L;
      while (static_cast<int>(tree.tokens.size()) < hw_tile_cap) {
        int best_f = -1;
        double best_ev = -1.0;
        for (size_t fi = 0; fi < fams.size(); ++fi) {
          if (fams[fi].parent_step >= best_L) continue;
          const int d = best_take[fi];
          if (d >= fams[fi].len) continue;
          const int parent_nid = (d == 0) ? fams[fi].parent_step : fam_last_nid[fi];
          if (parent_nid < 0 || has_child(parent_nid, fams[fi].tok[d])) {
            best_take[fi] = fams[fi].len;
            continue;
          }
          if (fams[fi].ev[d] > best_ev) {
            best_ev = fams[fi].ev[d];
            best_f = static_cast<int>(fi);
          }
        }
        if (chain_tail_step < K_valid && has_child(chain_tail_nid, cand_toks[static_cast<size_t>(chain_tail_step)])) {
          chain_tail_step = K_valid;
        }
        const double tail_ev = (chain_tail_step < K_valid)
                                   ? std::pow(reach[static_cast<size_t>(chain_tail_step + 1)], gamma)
                                   : -1.0;
        if (best_f < 0 && tail_ev < 0.0) break;
        if (tail_ev >= best_ev && chain_tail_step < K_valid) {
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(chain_tail_nid);
          tree.tokens.push_back(cand_toks[static_cast<size_t>(chain_tail_step)]);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (has_grammar) node_states.push_back(g_chain[static_cast<size_t>(chain_tail_step + 1)]);
          chain_tail_nid = nid;
          ++chain_tail_step;
          primary_chain_len = std::max(primary_chain_len, chain_tail_step);
        } else {
          const int d = best_take[static_cast<size_t>(best_f)];
          const int parent_nid = (d == 0) ? fams[static_cast<size_t>(best_f)].parent_step
                                          : fam_last_nid[static_cast<size_t>(best_f)];
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(parent_nid);
          tree.tokens.push_back(fams[static_cast<size_t>(best_f)].tok[d]);
          node_stoch_step[static_cast<size_t>(nid)] = -1;
          if (has_grammar) node_states.push_back(fams[static_cast<size_t>(best_f)].gst[d]);
          fam_last_nid[static_cast<size_t>(best_f)] = nid;
          best_take[static_cast<size_t>(best_f)] += 1;
        }
      }
    }
  }
}

SpecResult generate_speculative(engine::HybridDenseEngine& target,
                                engine::HybridDenseEngine* companion_drafter,
                                std::span<const int32_t> prompt,
                                int max_new_tokens,
                                int32_t eos_id,
                                const SpecConfig& cfg,
                                DFlashDrafter* dflash_drafter) {
  if (prompt.empty()) vx::fail("generate_speculative: empty prompt");
  SpecResult res;
  if (max_new_tokens <= 0) return res;

  int cand_reuse = cfg.reuse_prefix_len;
  if (cand_reuse > 0 && !cfg.mm_spans.empty()) {
    for (const auto& sp : cfg.mm_spans) {
      if (sp.num_tokens > 0 && sp.token_offset < cand_reuse && cand_reuse < sp.token_offset + sp.num_tokens) {
        cand_reuse = sp.token_offset;
      }
    }
  }
  int reuse_n = 0;
  const bool ok_t = (cand_reuse > 0 &&
                     cand_reuse < static_cast<int>(prompt.size()) &&
                     target.can_reuse_kv_prefix(cand_reuse) &&
                     (!companion_drafter || companion_drafter->can_reuse_kv_prefix(cand_reuse)));
  if (ok_t) {
    reuse_n = cand_reuse;
    target.truncate_kv(reuse_n);
    if (companion_drafter) companion_drafter->truncate_kv(reuse_n);
    if (dflash_drafter) {
      if (dflash_drafter->can_reuse_kv_prefix(reuse_n, static_cast<int>(prompt.size()))) {
        dflash_drafter->truncate_kv(reuse_n);
      } else {
        // VoltaXceed-Dense#10: decouple Target KV prefix reuse from DFlash SWA ring rollback.
        // Preserve Target KV up to `reuse_n` and re-warm only DFlash on the prefilled suffix `[reuse_n..prompt.size())`.
        dflash_drafter->reset_kv();
      }
    }
  } else {
    target.reset_kv();
    if (companion_drafter) companion_drafter->reset_kv();
    if (dflash_drafter) dflash_drafter->reset_kv();
  }

  if (dflash_drafter) {
    // When every DFlash layer is sliding-window (e.g. Muse-Glimmer 5/5 SWA), tokens strictly before
    // `prompt.size() - swa_ring_cap` would be overwritten inside the SWA ring before decoding begins:
    // skip their drafter tap packing & ingest (+12-28% long-context prefill speedup, 100% lossless!).
    const int swa_tail_keep = dflash_drafter->swa_tail_keep_tokens();
    const int min_tap_pos =
        (swa_tail_keep > 0 && static_cast<int>(prompt.size()) > swa_tail_keep)
            ? std::max(reuse_n, static_cast<int>(prompt.size()) - swa_tail_keep)
            : 0;
    target.configure_target_taps(
        dflash_drafter->spec().target_layer_ids,
        [dflash_drafter](const uint16_t* d_taps, int start_pos, int count) {
          dflash_drafter->ingest_contiguous_taps(d_taps, start_pos, count);
        },
        min_tap_pos);
  }
  struct TapCallbackCleanup {
    engine::HybridDenseEngine& tgt;
    DFlashDrafter* df;
    ~TapCallbackCleanup() {
      if (df) tgt.configure_target_taps(df->spec().target_layer_ids, {}, 0);
    }
  } tap_cleanup{target, dflash_drafter};

  const int V = target.spec().n_vocab;
  if (companion_drafter && companion_drafter->spec().n_vocab != V) {
    vx::fail("generate_speculative: companion drafter n_vocab ({}) != target n_vocab ({})",
             companion_drafter->spec().n_vocab, V);
  }
  const bool greedy = (cfg.temperature <= 0.0f || cfg.top_p <= 0.0f);
  const bool has_grammar = (cfg.grammar != nullptr);
  const bool use_logit_mods = has_logit_modifiers(cfg);
  const bool dflash2_sparse = (dflash_drafter != nullptr && dflash_drafter->supports_sparse_proposal());
  const bool use_dense_q = ((dflash_drafter != nullptr && !dflash2_sparse) || companion_drafter != nullptr);
  const bool drafter_need_logits = (!greedy) || has_grammar;
  const bool use_gpu_grammar_greedy = greedy && has_grammar && !use_logit_mods && (V <= 524288);
  const bool use_gpu_dense_dflash_grammar_greedy =
      use_gpu_grammar_greedy && (dflash_drafter != nullptr) && (!dflash2_sparse) &&
      (companion_drafter == nullptr) && (dflash_drafter->device_logits() != nullptr) &&
      (dflash_drafter->block_size() <= engine::kMaxSpecWindow);
  const bool use_gpu_dense_dflash =
      (!greedy) && (!use_logit_mods) &&
      (cfg.top_p >= 1.0f) &&
      (cfg.top_k <= 0 || cfg.top_k >= V) &&
      (cfg.min_p < 1.0f) &&
      (dflash_drafter != nullptr) && (!dflash2_sparse) && (companion_drafter == nullptr) &&
      (dflash_drafter->device_logits() != nullptr) &&
      (dflash_drafter->block_size() <= engine::kMaxSpecWindow) &&
      target.supports_gpu_dense_residual(dflash_drafter->device_ordinal());
  const bool use_gpu_spec_sample = (!greedy) && (!use_logit_mods) &&
                                   (cfg.top_p >= 1.0f) &&
                                   (cfg.top_k <= 0 || cfg.top_k >= V) &&
                                   (cfg.min_p < 1.0f) &&
                                   ((!use_dense_q) || use_gpu_dense_dflash);
  const bool need_host_logits = ((!greedy && !use_gpu_spec_sample) ||
                                 (has_grammar && !use_gpu_grammar_greedy && !use_gpu_spec_sample) ||
                                 use_logit_mods);
  const bool need_prefill_host_logits = need_host_logits || use_gpu_grammar_greedy;
  const int M_cap = std::clamp(cfg.window_size, 1, engine::kMaxSpecWindow);
  std::mt19937_64 rng(cfg.seed);
  std::unordered_map<int32_t, int> gen_counts;
  std::unordered_set<int32_t> seen_all;
  if (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f) {
    seen_all.reserve(prompt.size() + static_cast<size_t>(std::min(max_new_tokens, 4096)));
    for (int32_t t : prompt) seen_all.insert(t);
  }
  auto record_generated_tok = [&](int32_t tok) {
    if (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f) {
      gen_counts[tok] += 1;
    }
    if (std::abs(cfg.repetition_penalty - 1.0f) > 1e-6f) {
      seen_all.insert(tok);
    }
  };
  auto is_stop_tok = [&](int32_t t) -> bool {
    if (eos_id >= 0 && t == eos_id) return true;
    for (int32_t e : cfg.extra_eos_ids) if (e >= 0 && t == e) return true;
    return false;
  };
  auto is_protected_tok = [&](int32_t t) -> bool {
    if (is_stop_tok(t)) return true;
    if (cfg.tokenizer && cfg.tokenizer->is_special(t)) return true;
    return false;
  };

  ProseState prose_state(cfg.tokenizer ? ProseTable::from_tokenizer(*cfg.tokenizer) : nullptr);
  AdaptiveRelaxState adaptive_relax;
  const bool relax_eligible = greedy && !has_grammar && !use_logit_mods &&
                              (cfg.relax_r > 0.0f || cfg.relax_r_prose > 0.0f);
  const bool force_full_chain = []() {
    const char* s = getenv_axd_or_vxd("AXD_DFLASH_FULL_CHAIN", "VXD_DFLASH_FULL_CHAIN");
    return s && std::atoi(s) != 0;
  }();
  const bool pre_suffix_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_DFLASH2_PRE_SUFFIX", "VXD_DFLASH2_PRE_SUFFIX", "VX_DFLASH2_PRE_SUFFIX");
    return !s || std::atoi(s) != 0;
  }();
  const bool dflash_suffix_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_DFLASH2_SUFFIX", "VXD_DFLASH2_SUFFIX", "VX_DFLASH2_SUFFIX");
    return !s || std::atoi(s) != 0;
  }();
  const bool gram_jump_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_GRAMMAR_JUMP", "VXD_GRAMMAR_JUMP", "VX_GRAMMAR_JUMP");
    return !s || std::atoi(s) != 0;
  }();
  const bool dflash_chain2_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_DFLASH2_CHAIN2", "BXD_DFLASH2_CHAIN2", "VXD_DFLASH2_CHAIN2");
    return s && std::atoi(s) != 0;
  }();
  const bool ddtree_on = []() {
    const char* s = getenv_axd_or_vxd("AXD_DDTREE", "VXD_DDTREE");
    return !s || std::atoi(s) != 0;
  }();
  const bool spec_trace = []() {
    const char* s = getenv_axd_or_vxd("AXD_SPEC_TRACE", "VXD_SPEC_TRACE");
    return s && std::atoi(s) != 0;
  }();
  const int recycling_mode = env_token_recycling_mode();
  std::unique_ptr<TokenRecyclingCache> recycling;
  if (recycling_mode > 0 && !has_grammar) {
    recycling = std::make_unique<TokenRecyclingCache>();
    recycling->ingest_prompt(prompt.data(), prompt.size());
  }

  JsonGrammarState g_state = has_grammar ? cfg.grammar->start_state() : JsonGrammarState{};
  std::vector<float> p_buf;

  const auto tp0 = std::chrono::steady_clock::now();
  const auto pf_span = prompt.subspan(static_cast<size_t>(reuse_n));
  res.reused_prefix_tokens = reuse_n;
  res.prefilled_tokens = static_cast<int>(pf_span.size());
  std::vector<float> first_logits(need_prefill_host_logits ? static_cast<size_t>(V) : 0);
  std::vector<float> single_row_logits;
  std::vector<engine::MultimodalEmbedSpan> pf_mm_spans;
  if (!cfg.mm_spans.empty()) {
    const int pf_lo = reuse_n;
    const int pf_hi = static_cast<int>(prompt.size());
    const int embd = target.spec().n_embd;
    for (const auto& sp : cfg.mm_spans) {
      if (sp.num_tokens <= 0) continue;
      if (!sp.embeds_f32) {
        vx::fail("generate_speculative: null multimodal embeds_f32 span");
      }
      if (sp.hidden_size > 0 && sp.hidden_size != embd) {
        vx::fail("generate_speculative: multimodal hidden_size ({}) != target n_embd ({})",
                 sp.hidden_size, embd);
      }
      const size_t full_need = static_cast<size_t>(sp.num_tokens) * static_cast<size_t>(embd);
      if (sp.num_elems > 0 && sp.num_elems < full_need) {
        vx::fail("generate_speculative: multimodal embeds buffer too small ({} < {})",
                 sp.num_elems, full_need);
      }
      if (sp.token_offset < 0 ||
          static_cast<size_t>(sp.token_offset) + static_cast<size_t>(sp.num_tokens) > prompt.size()) {
        vx::fail("generate_speculative: multimodal span [{}, {}) out of prompt bounds ({})",
                 sp.token_offset, sp.token_offset + sp.num_tokens, prompt.size());
      }
      const int lo = std::max(pf_lo, sp.token_offset);
      const int hi = std::min(pf_hi, sp.token_offset + sp.num_tokens);
      if (lo < hi) {
        const size_t row_skip = static_cast<size_t>(lo - sp.token_offset);
        const size_t skip_elems = row_skip * static_cast<size_t>(embd);
        const size_t rem_elems = (sp.num_elems > 0)
                                     ? (sp.num_elems - skip_elems)
                                     : (static_cast<size_t>(hi - lo) * static_cast<size_t>(embd));
        pf_mm_spans.push_back(engine::MultimodalEmbedSpan{
            lo - pf_lo,
            hi - lo,
            sp.embeds_f32 + skip_elems,
            (sp.hidden_size > 0) ? sp.hidden_size : embd,
            rem_elems,
        });
      }
    }
  }
  int32_t cur_tok = target.prefill(pf_span,
                                   need_prefill_host_logits ? first_logits.data() : nullptr,
                                   pf_mm_spans,
                                   /*keep_device_logits=*/use_gpu_spec_sample);
  if (use_gpu_spec_sample) {
    std::shared_ptr<const std::vector<uint64_t>> gmask_owner;
    const uint64_t* gmask_ptr = nullptr;
    int gmask_words = 0;
    if (has_grammar) {
      gmask_owner = cfg.grammar->allowed_bitset_shared(g_state);
      gmask_ptr = gmask_owner->data();
      gmask_words = static_cast<int>(gmask_owner->size());
    }
    engine::GpuLogitQuery q_empty{};
    engine::GpuRowProbStats st0{};
    target.query_gpu_tree_probs(1, cfg.temperature, cfg.min_p, q_empty, st0,
                                has_grammar ? &gmask_ptr : nullptr, gmask_words);
    if (has_grammar && st0.row_Z[0] <= 1e-30) {
      if (single_row_logits.empty()) single_row_logits.resize(static_cast<size_t>(V));
      target.copy_logit_row(0, single_row_logits.data());
      (void)cfg.grammar->mask_logits(g_state, single_row_logits.data(), V);
      softmax_sample_probs(single_row_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
      cur_tok = sample_categorical(p_buf, rng);
    } else {
      engine::GpuSparseSub sub0{};
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      cur_tok = target.sample_gpu_residual_row(0, cfg.temperature, cfg.min_p,
                                               st0.row_max[0], st0.row_Z[0],
                                               sub0, u01(rng), gmask_ptr, gmask_words);
    }
  } else {
    if (use_logit_mods) {
      apply_logit_modifiers(first_logits.data(), V, cfg, gen_counts, seen_all);
      if (greedy && !has_grammar) cur_tok = argmax_logits(first_logits.data(), V);
    }
    if (has_grammar) {
      const int32_t g_top = cfg.grammar->mask_logits(g_state, first_logits.data(), V);
      if (greedy) cur_tok = g_top;
    }
    if (!greedy) {
      softmax_sample_probs(first_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
      cur_tok = sample_categorical(p_buf, rng);
    }
  }
  if (companion_drafter) {
    (void)companion_drafter->prefill(pf_span, nullptr);
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  SuffixTreeDrafter suffix_drafter;
  suffix_drafter.reset(prompt);

  res.tokens.push_back(cur_tok);
  record_generated_tok(cur_tok);
  prose_state.push(cur_tok);
  if (is_stop_tok(cur_tok)) {
    res.hit_stop_token = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (cfg.on_token && !cfg.on_token(cur_tok)) {
    res.stopped_by_callback = true;
    res.committed_kv_len = target.seq_len();
    return res;
  }
  if (has_grammar) {
    g_state = cfg.grammar->advance(g_state, cur_tok);
  }

  const auto tg0 = std::chrono::steady_clock::now();
  const double df_ms0 = dflash_drafter ? dflash_drafter->total_draft_ms() : 0.0;
  const int max_df_block = dflash_drafter ? dflash_drafter->block_size() : 0;
  const int sel_top_k = dflash2_sparse ? dflash_drafter->proposal_top_k() : 0;
  const bool is_target_offloading =
      (target.split_plan().host_pinned_dma_bytes + target.split_plan().host_avx2_ram_bytes) > 0;

  // Kick off Round-1 Layer-0 PCIe DMA immediately so it overlaps with Round-1 DFlash-2 drafting!
  target.prefetch_layer0_dma();

  TargetBucketEwma bucket_ewma = get_target_bucket_ewma(&target, is_target_offloading);

  std::vector<int32_t> node_argmax(static_cast<size_t>(M_cap));
  std::vector<engine::Top20Row> node_top20(static_cast<size_t>(M_cap));
  std::vector<int32_t> node_stoch_step(static_cast<size_t>(M_cap), -1);
  std::vector<float> target_logits(need_host_logits ? static_cast<size_t>(M_cap) * V : 0);
  std::vector<float> draft_chain_probs;
  std::vector<float> dl_buf((companion_drafter && drafter_need_logits) ? static_cast<size_t>(V) : 0);
  const int df_buf_cap = std::max(max_df_block, engine::kMaxSpecWindow);
  std::vector<int32_t> df_toks(dflash_drafter ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<float> df_logits((dflash_drafter && drafter_need_logits && !dflash2_sparse &&
                                !use_gpu_dense_dflash && !use_gpu_dense_dflash_grammar_greedy)
                                   ? static_cast<size_t>(df_buf_cap) * V : 0);
  std::vector<float> df_gpu_prob(use_gpu_dense_dflash ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<float> df_gpu_rmax(use_gpu_dense_dflash ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<double> df_gpu_rZ(use_gpu_dense_dflash ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<double> df_gpu_u(use_gpu_dense_dflash ? static_cast<size_t>(df_buf_cap) : 0);
  std::vector<int32_t> df_sparse_ids((dflash2_sparse && (!greedy || has_grammar || spec_trace)) ? static_cast<size_t>(df_buf_cap * sel_top_k) : 0);
  std::vector<float> df_sparse_probs((dflash2_sparse && !greedy) ? static_cast<size_t>(df_buf_cap * sel_top_k) : 0);
  DFlashProposal df_prop;
  DFlashDdTreeCandidates df_ddtree;
  bool dflash_ingest_pending = false;
  int32_t prev_root_tok = prompt.empty() ? -1 : prompt.back();
  double recent_tau_ema = 5.0;
  double ema_pred_p0 = 0.78;
  double ema_true_hit0 = 0.78;
  int cal_obs = 0;
  int prose_rounds_seen = 0;

  dflash2::AdaptiveDraftKController adaptive_k;
  {
    // B1: Dense target weight transfer is B-invariant for B <= 16, so AdaptiveDraftK defaults OFF
    // (full B=16) and is opt-in only via AXD_ADAPTIVE_DRAFT_K=1 with neutralized offload penalty.
    const bool adapt_k_on = dflash2::resolve_adaptive_draft_k_enabled(
        /*preset_default_or_lossless=*/true,
        /*require_batch_invariance=*/false,
        /*verify_mode=*/false,
        /*draft_explicitly_pinned=*/force_full_chain || (max_df_block > 0 && cfg.window_size < max_df_block),
        /*block_env_explicit=*/false,
        std::getenv("AXD_ADAPTIVE_DRAFT_K"));
    dflash2::AdaptiveDraftKConfig ak_cfg{};
    ak_cfg.enabled = adapt_k_on && (dflash_drafter != nullptr);
    ak_cfg.allow_b5 = true;
    ak_cfg.max_block_size = std::clamp(max_df_block > 0 ? max_df_block : 16, 2, 16);
    ak_cfg.min_block_size = 4;
    ak_cfg.weight_vram_residency = 1.0;  // B-invariant Dense weight transfer -> zero offload shrink penalty
    adaptive_k.configure(ak_cfg);
  }

  // Diagnostic Top-16 rank & tree utilization counters (`VXD_SPEC_TRACE=1`)
  struct SpecDiagStats {
    int rounds = 0;
    int r_hist[7] = {};      // R1, R2, R3, R4, R5..8, R9..16, Miss
    int u_hist[4] = {};      // Unary U1, U2..4, U5..16, UMiss
    int s1_total = 0;
    int s1_hist[5] = {};     // S1_R1, S1_R2, S1_R3..4, S1_R5..8, S1_Miss
    int m_le4 = 0, m_5_7 = 0, m_8 = 0, m_9_15 = 0, m_16 = 0;
    int cap_hits = 0;
    int branch_hits = 0;
    double sum_p0 = 0.0;
  } diag;

  while (static_cast<int>(res.tokens.size()) < max_new_tokens) {
    const int rem = max_new_tokens - static_cast<int>(res.tokens.size());
    const int win_budget = std::min(M_cap, rem + 1);
    const bool prose_now = (!has_grammar) && prose_state.prose();
    adaptive_k.note_slot_context(0, prose_now, has_grammar);
    const int adapt_target_B = adaptive_k.target_B(0, prose_now, has_grammar, force_full_chain);
    const float base_r = relax_eligible
                             ? ((prose_now && cfg.relax_r_prose > 0.0f) ? cfg.relax_r_prose : cfg.relax_r)
                             : 0.0f;
    const float eff_relax_r = (relax_eligible && cfg.adaptive_relax)
                                  ? adaptive_relax.effective_relax_r(base_r)
                                  : base_r;

    engine::TreeWindow tree;
    std::vector<JsonGrammarState> node_states;
    std::fill(node_stoch_step.begin(), node_stoch_step.end(), -1);
    const int target_base_seq = target.seq_len();
    const int drafter_base_seq = companion_drafter ? companion_drafter->seq_len() : 0;
    bool companion_ran = false;
    std::vector<int32_t> companion_kv_tokens;
    bool dflash_ran_this_round = false;
    int primary_chain_len = 0;
    int dflash2_early_reject_leaf = -1;
    int dflash2_early_reject_step = -1;

    if (win_budget > 1 && (dflash_drafter != nullptr || companion_drafter != nullptr || M_cap > 1)) {
      if (dflash_drafter && dflash2_sparse) {
        // 1) VoltaXceed Pre-DFlash2 CPU Suffix Bypass (~5 us, intra-request only, 100% lossless!):
        if (pre_suffix_on && !has_grammar && win_budget >= 5) {
          tree = try_pre_suffix_bypass(suffix_drafter.history(), cur_tok, win_budget - 1, greedy, prose_now, is_stop_tok);
          if (tree.tokens.size() > 1) {
            primary_chain_len = static_cast<int>(tree.tokens.size()) - 1;
            res.suffix_bypasses += 1;
          }
        }

        if (tree.tokens.size() <= 1) {
          tree.tokens.clear();
          tree.parent.clear();
          // Always run DFlash-2's 5 bidirectional layers at native `q_len = 16` (100% training parity!).
          // When `DDTree` is active, keep every draft depth the window can hold (even on prose) so Best-First can go
          // deep on easy streaks AND branch wide across depths 1..6 on uncertain prose tokens!
          const int df_run_sz = dflash_drafter->block_size();
          const bool use_ddtree_round = ddtree_on && !force_full_chain && (win_budget >= 2) &&
                                        (df_run_sz - 1 <= DFlashDdTreeCandidates::kMaxDepth) &&
                                        (sel_top_k <= DFlashDdTreeCandidates::kMaxTopK);
          const bool prose_fast_head =
              !use_ddtree_round && greedy && prose_now && !has_grammar && !force_full_chain &&
              (prose_rounds_seen >= 2) && (recent_tau_ema < 5.5);
          int df_head_cap = prose_fast_head ? std::min(8, df_run_sz - 1) : 0;
          if (!use_ddtree_round && adaptive_k.cfg.enabled && !force_full_chain && !has_grammar && adapt_target_B < df_run_sz) {
            const int ak_cap = std::max(1, adapt_target_B - 1);
            df_head_cap = (df_head_cap > 0) ? std::min(df_head_cap, ak_cap) : ak_cap;
          }
          if (use_ddtree_round) df_head_cap = dflash2::ddtree_draft_depths(df_run_sz, M_cap);
          df_ddtree.depth = 0;
          df_ddtree.top_k = 0;
          df_ddtree.has_compat = 0;
          target.prefetch_layer0_dma();
          dflash_drafter->propose_block(cur_tok, df_run_sz, df_toks.data(),
                                        /*logits_out=*/nullptr,
                                        use_ddtree_round ? 0.0f : cfg.temperature,
                                        (!greedy && !use_ddtree_round) ? rng() : 0ULL,
                                        ((!greedy && !use_ddtree_round) || has_grammar || spec_trace) ? df_sparse_ids.data() : nullptr,
                                        (!greedy && !use_ddtree_round) ? df_sparse_probs.data() : nullptr,
                                        &df_prop,
                                        df_head_cap,
                                        use_ddtree_round ? &df_ddtree : nullptr);
          adaptive_k.note_draft_emitted(0, df_prop.n_draft,
                                        std::min(df_run_sz, std::max(2, static_cast<int>(df_prop.n_draft) + 1)));
          dflash_ran_this_round = true;
          dflash_ingest_pending = false;

          // VoltaXceed PLD + DFlash2 tail stabilizer (100% lossless, preserves DFlash2 token as alt_tok!)
          if (greedy && !has_grammar && dflash_suffix_on && df_prop.n_draft >= 6 &&
              suffix_drafter.history().size() >= 10) {
            (void)stabilize_pld_tail(suffix_drafter.history().data(),
                                     static_cast<int>(suffix_drafter.history().size()),
                                     cur_tok, is_stop_tok,
                                     df_prop.n_draft, df_prop.toks, df_prop.probs,
                                     df_prop.alt_tok, df_prop.alt_prob);
          }

          // 2-Step Semi-Autoregressive Chained DFlash (`15 -> 30` draft tokens for single-read `M = 31..32`!):
          if (dflash_chain2_on && greedy && !has_grammar && !prose_now &&
              win_budget >= 22 && df_prop.n_draft == (df_run_sz - 1) && df_prop.n_draft >= 15) {
            bool pfx_all_ok = true;
            double pfx_reach12 = 1.0;
            for (int i = 0; i < df_prop.n_draft; ++i) {
              if (df_prop.toks[i] < 0 || is_stop_tok(df_prop.toks[i])) {
                pfx_all_ok = false;
                break;
              }
              if (i < 12) pfx_reach12 *= clamp_prob_d(df_prop.probs[i]);
            }
            if (pfx_all_ok && pfx_reach12 >= 0.42 && df_prop.probs[df_prop.n_draft - 1] >= 0.62f && recent_tau_ema < 15.2) {
              const int n_pfx = df_prop.n_draft;
              const int want_tail = std::min({8,
                                              df_run_sz - 1,
                                              win_budget - 1 - n_pfx,
                                              DFlashProposal::kMaxDraft - n_pfx});
              if (want_tail >= 4) {
                DFlashProposal tail_prop;
                int32_t tail_toks[DFlashProposal::kMaxDraft] = {};
                dflash_drafter->propose_chained_continuation(
                    cur_tok,
                    std::span<const int32_t>(df_prop.toks, static_cast<size_t>(n_pfx)),
                    want_tail, tail_toks, &tail_prop);
                const int got_tail = std::clamp(static_cast<int>(tail_prop.n_draft), 0, want_tail);
                for (int t = 0; t < got_tail; ++t) {
                  const int dst = n_pfx + t;
                  df_prop.toks[dst] = tail_prop.toks[t];
                  df_prop.probs[dst] = tail_prop.probs[t];
                  df_prop.alt_tok[dst] = tail_prop.alt_tok[t];
                  df_prop.alt_prob[dst] = tail_prop.alt_prob[t];
                  df_prop.alt_cont1[dst] = tail_prop.alt_cont1[t];
                  df_prop.alt_cont1_prob[dst] = tail_prop.alt_cont1_prob[t];
                  df_prop.alt_cont2[dst] = tail_prop.alt_cont2[t];
                  df_prop.alt_cont2_prob[dst] = tail_prop.alt_cont2_prob[t];
                  df_prop.alt2_tok[dst] = tail_prop.alt2_tok[t];
                  df_prop.alt2_prob[dst] = tail_prop.alt2_prob[t];
                  df_prop.alt3_tok[dst] = tail_prop.alt3_tok[t];
                  df_prop.alt3_prob[dst] = tail_prop.alt3_prob[t];
                }
                df_prop.n_draft = n_pfx + got_tail;
              }
            }
          }

          DFlashTreeBuildInput tbi;
          tbi.cur_tok = cur_tok;
          tbi.prev_root_tok = prev_root_tok;
          tbi.win_budget = win_budget;
          tbi.greedy = greedy;
          tbi.force_full_chain = force_full_chain;
          tbi.prose_now = prose_now;
          tbi.is_target_offloading = is_target_offloading;
          tbi.eff_relax_r = eff_relax_r;
          tbi.gram_jump_on = gram_jump_on;
          tbi.dflash_suffix_on = dflash_suffix_on;
          tbi.grammar = cfg.grammar;
          tbi.g_state = g_state;
          tbi.df_sparse_ids = df_sparse_ids.empty() ? nullptr : df_sparse_ids.data();
          tbi.sel_top_k = sel_top_k;
          tbi.suffix_drafter = &suffix_drafter;
          tbi.recycling = recycling.get();
          tbi.dms = dflash_drafter->last_propose_ms();
          tbi.ema_pred_p0 = ema_pred_p0;
          tbi.ema_true_hit0 = ema_true_hit0;
          tbi.cal_obs = cal_obs;
          tbi.ddtree = (use_ddtree_round && df_ddtree.depth > 0) ? &df_ddtree : nullptr;
          tbi.temperature = cfg.temperature;
          build_dflash_verification_tree(
              df_prop, tbi, is_stop_tok,
              [&](int actual_rows) { return bucket_ewma.estimate_ms(actual_rows); },
              tree, node_states, node_stoch_step,
              primary_chain_len, dflash2_early_reject_leaf, dflash2_early_reject_step);
        }
      } else if (dflash_drafter) {
        // DFlash v1 (`!dflash2_sparse`) path:
        const int eff_block_cap = adaptive_k.cfg.enabled ? std::min(dflash_drafter->block_size(), adapt_target_B)
                                                         : dflash_drafter->block_size();
        const int verify_sz = std::max(2, std::min(win_budget, eff_block_cap));
        const int K = verify_sz - 1;
        target.prefetch_layer0_dma();
        const bool df_want_host_logits =
            drafter_need_logits && !use_gpu_dense_dflash && !use_gpu_dense_dflash_grammar_greedy;
        dflash_drafter->propose_block(cur_tok, verify_sz, df_toks.data(),
                                      df_want_host_logits ? df_logits.data() : nullptr,
                                      0.0f, 0ULL, nullptr, nullptr, nullptr);
        adaptive_k.note_draft_emitted(0, K, verify_sz);
        dflash_ran_this_round = true;
        dflash_ingest_pending = false;

        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);

        if (use_gpu_dense_dflash) {
          std::uniform_real_distribution<double> u01_df(0.0, 1.0);
          if (!has_grammar) {
            for (int step = 0; step < K; ++step) df_gpu_u[static_cast<size_t>(step)] = u01_df(rng);
            dflash_drafter->sample_draft_rows_gpu(
                0, K, cfg.temperature, df_gpu_u.data(),
                df_toks.data(), df_gpu_prob.data(), df_gpu_rmax.data(), df_gpu_rZ.data());
            for (int step = 0; step < K; ++step) {
              const int32_t d_out = df_toks[static_cast<size_t>(step)];
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
              if (is_stop_tok(d_out)) break;
            }
          } else {
            JsonGrammarState d_gstate = g_state;
            for (int step = 0; step < K; ++step) {
              const auto bits = cfg.grammar->allowed_bitset_shared(d_gstate);
              const uint64_t* mptr = bits->data();
              const int mwords = static_cast<int>(bits->size());
              const double u_step = u01_df(rng);
              int32_t d_out = 0;
              dflash_drafter->sample_draft_rows_gpu(
                  step, 1, cfg.temperature, &u_step,
                  &d_out, &df_gpu_prob[static_cast<size_t>(step)],
                  &df_gpu_rmax[static_cast<size_t>(step)], &df_gpu_rZ[static_cast<size_t>(step)],
                  &mptr, mwords);
              if (df_gpu_rZ[static_cast<size_t>(step)] <= 1e-30) break;
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
              if (is_stop_tok(d_out)) {
                node_states.push_back(d_gstate);
                break;
              }
              d_gstate = cfg.grammar->advance(d_gstate, d_out);
              node_states.push_back(d_gstate);
            }
          }
        } else if (use_gpu_dense_dflash_grammar_greedy) {
          JsonGrammarState d_gstate = g_state;
          for (int step = 0; step < K; ++step) {
            int32_t d_out = df_toks[static_cast<size_t>(step)];
            const bool unc_ok = is_stop_tok(d_out)
                                    ? cfg.grammar->can_end(d_gstate)
                                    : cfg.grammar->is_token_allowed(d_gstate, d_out);
            if (!unc_ok) {
              const auto bits = cfg.grammar->allowed_bitset_shared(d_gstate);
              const uint64_t* mptr = bits->data();
              const int mwords = static_cast<int>(bits->size());
              const double u0 = 0.0;
              float rmax = -1e38f;
              double rZ = 0.0;
              dflash_drafter->sample_draft_rows_gpu(
                  step, 1, /*temperature=*/0.0f, &u0,
                  &d_out, nullptr, &rmax, &rZ, &mptr, mwords);
              if (rZ <= 0.5) {
                const auto& ends = cfg.grammar->end_tokens();
                d_out = (!ends.empty() && ends[0] >= 0 && ends[0] < V) ? ends[0] : 0;
              }
            }
            if (is_stop_tok(d_out)) break;
            const int nid = static_cast<int>(tree.tokens.size());
            tree.parent.push_back(nid - 1);
            tree.tokens.push_back(d_out);
            d_gstate = cfg.grammar->advance(d_gstate, d_out);
            node_states.push_back(d_gstate);
          }
        } else {
          draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

          JsonGrammarState d_gstate = g_state;
          for (int step = 0; step < K; ++step) {
            int32_t d_out = df_toks[static_cast<size_t>(step)];
            float* step_logits = drafter_need_logits ? (df_logits.data() + static_cast<size_t>(step) * V) : nullptr;
            if (has_grammar) {
              const int32_t dg_top = cfg.grammar->mask_logits(d_gstate, step_logits, V);
              if (greedy) d_out = dg_top;
            }
            if (!greedy) {
              softmax_temp(step_logits, V, cfg.temperature, p_buf);
              std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
              d_out = sample_categorical(p_buf, rng);
            }
            if (is_stop_tok(d_out)) {
              if (!greedy) {
                const int nid = static_cast<int>(tree.tokens.size());
                tree.parent.push_back(nid - 1);
                tree.tokens.push_back(d_out);
                node_stoch_step[static_cast<size_t>(nid)] = step;
                if (has_grammar) node_states.push_back(d_gstate);
              }
              break;
            }
            const int nid = static_cast<int>(tree.tokens.size());
            tree.parent.push_back(nid - 1);
            tree.tokens.push_back(d_out);
            if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
            if (has_grammar) {
              d_gstate = cfg.grammar->advance(d_gstate, d_out);
              node_states.push_back(d_gstate);
            }
          }
        }
      } else if (companion_drafter) {
        companion_ran = true;
        const int K = std::min(cfg.draft_chain_len, win_budget - 1);
        tree.tokens.push_back(cur_tok);
        tree.parent.push_back(-1);
        draft_chain_probs.assign(greedy ? 0 : static_cast<size_t>(K) * V, 0.0f);

        JsonGrammarState d_gstate = g_state;
        int32_t d_in = cur_tok;
        for (int step = 0; step < K; ++step) {
          companion_kv_tokens.push_back(d_in);
          int32_t d_out = companion_drafter->decode_one(d_in, drafter_need_logits ? dl_buf.data() : nullptr);
          if (has_grammar) {
            const int32_t dg_top = cfg.grammar->mask_logits(d_gstate, dl_buf.data(), V);
            if (greedy) d_out = dg_top;
          }
          if (!greedy) {
            softmax_temp(dl_buf.data(), V, cfg.temperature, p_buf);
            std::copy(p_buf.begin(), p_buf.end(), draft_chain_probs.begin() + static_cast<size_t>(step) * V);
            d_out = sample_categorical(p_buf, rng);
          }
          if (is_stop_tok(d_out)) {
            if (!greedy) {
              const int nid = static_cast<int>(tree.tokens.size());
              tree.parent.push_back(nid - 1);
              tree.tokens.push_back(d_out);
              node_stoch_step[static_cast<size_t>(nid)] = step;
            }
            break;
          }
          if (has_grammar) d_gstate = cfg.grammar->advance(d_gstate, d_out);
          const int nid = static_cast<int>(tree.tokens.size());
          tree.parent.push_back(nid - 1);
          tree.tokens.push_back(d_out);
          if (!greedy) node_stoch_step[static_cast<size_t>(nid)] = step;
          d_in = d_out;
        }

        if (greedy && static_cast<int>(tree.tokens.size()) < win_budget) {
          const auto sfx = suffix_drafter.draft_tree(
              cur_tok, win_budget - static_cast<int>(tree.tokens.size()) + 1, /*linear_only=*/false);
          const int32_t main_child = (tree.tokens.size() > 1) ? tree.tokens[1] : -1;
          std::vector<int32_t> remap(sfx.tokens.size(), -1);
          remap[0] = 0;
          for (size_t i = 1; i < sfx.tokens.size() && static_cast<int>(tree.tokens.size()) < win_budget; ++i) {
            const int sp = sfx.parent[i];
            if (sp == 0 && sfx.tokens[i] == main_child) continue;
            if (remap[static_cast<size_t>(sp)] < 0) continue;
            remap[i] = static_cast<int32_t>(tree.tokens.size());
            tree.parent.push_back(remap[static_cast<size_t>(sp)]);
            tree.tokens.push_back(sfx.tokens[i]);
          }
        }
      } else {
        // Adaptive Zero-VRAM Suffix/N-gram Tree Drafter (multi-branch tree at BOTH T=0 and T>0 via SpecInfer!).
        tree = suffix_drafter.draft_tree(cur_tok, win_budget, /*linear_only=*/false);
      }

      if (!dflash_drafter && tree.tokens.size() > 1) {
        engine::TreeWindow clean_tree;
        std::vector<int32_t> clean_stoch(static_cast<size_t>(M_cap), -1);
        clean_tree.tokens.push_back(cur_tok);
        clean_tree.parent.push_back(-1);
        if (has_grammar) node_states.push_back(g_state);

        std::vector<int32_t> remap(tree.tokens.size(), -1);
        remap[0] = 0;
        for (size_t i = 1; i < tree.tokens.size(); ++i) {
          const int rp = remap[static_cast<size_t>(tree.parent[i])];
          if (rp < 0) continue;
          const int32_t cand = tree.tokens[i];
          const bool cand_is_stop = is_stop_tok(cand);
          if (cand_is_stop && (greedy || node_stoch_step[i] < 0)) continue;
          if (has_grammar) {
            const bool ok = cand_is_stop
                                ? cfg.grammar->can_end(node_states[static_cast<size_t>(rp)])
                                : cfg.grammar->is_token_allowed(node_states[static_cast<size_t>(rp)], cand);
            if (!ok) continue;
          }
          const int new_id = static_cast<int>(clean_tree.tokens.size());
          remap[i] = new_id;
          clean_tree.parent.push_back(rp);
          clean_tree.tokens.push_back(cand);
          clean_stoch[static_cast<size_t>(new_id)] = node_stoch_step[i];
          if (has_grammar) {
            node_states.push_back(cand_is_stop ? node_states[static_cast<size_t>(rp)]
                                               : cfg.grammar->advance(node_states[static_cast<size_t>(rp)], cand));
          }
        }
        tree = std::move(clean_tree);
        node_stoch_step = std::move(clean_stoch);
      }
    }

    // Ensure any previous async DFlash tap ingestion finished reading `target.tap_buffer_bf16()`
    // before Target overwrites `d_tap_bf16` (only needed when `propose_block` was skipped this round!).
    if (dflash_drafter && dflash_ingest_pending && !dflash_ran_this_round) {
      dflash_drafter->sync_stream();
      dflash_ingest_pending = false;
    }

    // Fast M=1 direct decode path whenever no draft candidates survived!
    if (tree.tokens.size() <= 1) {
      int32_t nxt = target.decode_one(cur_tok,
                                      need_host_logits ? target_logits.data() : nullptr,
                                      /*keep_device_logits=*/(use_gpu_spec_sample || use_gpu_grammar_greedy));
      if (use_gpu_spec_sample) {
        std::shared_ptr<const std::vector<uint64_t>> gmask_owner;
        const uint64_t* gmask_ptr = nullptr;
        int gmask_words = 0;
        if (has_grammar) {
          gmask_owner = cfg.grammar->allowed_bitset_shared(g_state);
          gmask_ptr = gmask_owner->data();
          gmask_words = static_cast<int>(gmask_owner->size());
        }
        engine::GpuLogitQuery q_empty{};
        engine::GpuRowProbStats st1{};
        target.query_gpu_tree_probs(1, cfg.temperature, cfg.min_p, q_empty, st1,
                                    has_grammar ? &gmask_ptr : nullptr, gmask_words);
        if (has_grammar && st1.row_Z[0] <= 1e-30) {
          if (single_row_logits.empty()) single_row_logits.resize(static_cast<size_t>(V));
          target.copy_logit_row(0, single_row_logits.data());
          (void)cfg.grammar->mask_logits(g_state, single_row_logits.data(), V);
          softmax_sample_probs(single_row_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
          nxt = sample_categorical(p_buf, rng);
        } else {
          engine::GpuSparseSub sub1{};
          if (dflash2_sparse && dflash2_early_reject_step == 0) {
            build_dedup_sparse_sub(df_sparse_ids.data(), df_sparse_probs.data(), sel_top_k, V, sub1);
          }
          std::uniform_real_distribution<double> u01(0.0, 1.0);
          nxt = target.sample_gpu_residual_row(0, cfg.temperature, cfg.min_p,
                                               st1.row_max[0], st1.row_Z[0],
                                               sub1, u01(rng), gmask_ptr, gmask_words);
        }
      } else if (use_gpu_grammar_greedy) {
        if (!cfg.grammar->is_token_allowed(g_state, nxt)) {
          if (single_row_logits.empty()) single_row_logits.resize(static_cast<size_t>(V));
          target.copy_logit_row(0, single_row_logits.data());
          nxt = cfg.grammar->mask_logits(g_state, single_row_logits.data(), V);
        }
      } else {
        if (use_logit_mods) {
          apply_logit_modifiers(target_logits.data(), V, cfg, gen_counts, seen_all);
          if (greedy && !has_grammar) nxt = argmax_logits(target_logits.data(), V);
        }
        if (has_grammar) {
          const int32_t g_top = cfg.grammar->mask_logits(g_state, target_logits.data(), V);
          if (greedy) nxt = g_top;
        }
        if (!greedy) {
          softmax_sample_probs(target_logits.data(), V, cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, p_buf);
          if (dflash2_sparse && dflash2_early_reject_step == 0) {
            std::vector<float> p_rem = p_buf;
            if (subtract_sparse_q_and_normalize(p_rem, df_sparse_ids.data(), df_sparse_probs.data(), sel_top_k, V)) {
              p_buf.swap(p_rem);
            }
          }
          nxt = sample_categorical(p_buf, rng);
        }
      }
      if (companion_drafter) {
        if (companion_ran && !companion_kv_tokens.empty() && companion_kv_tokens[0] == cur_tok) {
          companion_drafter->truncate_kv(drafter_base_seq + 1);
        } else {
          companion_drafter->truncate_kv(drafter_base_seq);
          (void)companion_drafter->decode_one(cur_tok, nullptr);
        }
      }
      if (recycling) {
        recycling->record_transition(prev_root_tok, cur_tok, nxt, -1, true, false);
      }
      suffix_drafter.append(cur_tok);
      prev_root_tok = cur_tok;
      cur_tok = nxt;
      res.tokens.push_back(cur_tok);
      record_generated_tok(cur_tok);
      prose_state.push(cur_tok);
      res.rounds += 1;
      res.total_accepted += 1;
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (cfg.on_token && !cfg.on_token(cur_tok)) {
        res.stopped_by_callback = true;
      }
      const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                               static_cast<int>(res.tokens.size()) < max_new_tokens);
      if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
        dflash_drafter->ingest_contiguous_taps(target.tap_buffer_bf16(), target_base_seq, 1);
        dflash_ingest_pending = false;
      }
      if (!keep_going) break;
      if (has_grammar) g_state = cfg.grammar->advance(g_state, cur_tok);
      continue;
    }

    const int M = static_cast<int>(tree.tokens.size());
    const bool use_top20_relax = (eff_relax_r > 0.0f) && greedy && !has_grammar;
    const bool want_top20 = use_top20_relax || use_gpu_grammar_greedy;
    const bool keep_dev_logits = use_gpu_grammar_greedy || use_gpu_spec_sample;
    const bool need_argmax = greedy || need_host_logits || spec_trace;
    const auto tv0 = std::chrono::steady_clock::now();
    target.evaluate_tree(tree, need_argmax ? node_argmax.data() : nullptr,
                         need_host_logits ? target_logits.data() : nullptr,
                         want_top20 ? node_top20.data() : nullptr,
                         keep_dev_logits);
    const auto tv1 = std::chrono::steady_clock::now();
    bucket_ewma.observe(M, std::chrono::duration<double, std::milli>(tv1 - tv0).count());

    if (use_logit_mods) {
      std::vector<int32_t> path_toks;
      path_toks.reserve(static_cast<size_t>(M));
      for (int m = 0; m < M; ++m) {
        path_toks.clear();
        // Ancestors strictly after root (root = cur_tok is already in gen_counts / seen_all!)
        for (int anc = m; anc > 0; anc = tree.parent[static_cast<size_t>(anc)]) {
          path_toks.push_back(tree.tokens[static_cast<size_t>(anc)]);
        }
        float* row_logits = target_logits.data() + static_cast<size_t>(m) * V;
        apply_logit_modifiers(row_logits, V, cfg, gen_counts, seen_all, path_toks);
        if (greedy && !has_grammar) {
          node_argmax[static_cast<size_t>(m)] = argmax_logits(row_logits, V);
        }
      }
    }

    if (has_grammar && need_host_logits) {
      for (int m = 0; m < M; ++m) {
        node_argmax[static_cast<size_t>(m)] = cfg.grammar->mask_logits(
            node_states[static_cast<size_t>(m)],
            target_logits.data() + static_cast<size_t>(m) * V, V);
      }
    }

    std::vector<int32_t> accepted_nodes;
    int32_t bonus_tok = -1;
    int win_relaxed = 0;

    if (greedy) {
      const int max_accept_draft = std::max(0, max_new_tokens - static_cast<int>(res.tokens.size()) - 1);
      if (use_top20_relax) {
        win_relaxed = verify_relaxed_from_topk20(
            tree, node_top20.data(), static_cast<double>(eff_relax_r), max_accept_draft,
            is_stop_tok, is_protected_tok, accepted_nodes, bonus_tok);
      } else if (use_gpu_grammar_greedy) {
        accepted_nodes.push_back(0);
        int cur_node = 0;
        while (true) {
          int32_t want = -1;
          const auto& row20 = node_top20[static_cast<size_t>(cur_node)];
          for (int k = 0; k < engine::Top20Row::kK; ++k) {
            const int32_t cid = row20.ids[k];
            if (cid < 0) break;
            if (cfg.grammar->is_token_allowed(node_states[static_cast<size_t>(cur_node)], cid)) {
              want = cid;
              break;
            }
          }
          if (want < 0) {
            if (single_row_logits.empty()) single_row_logits.resize(static_cast<size_t>(V));
            target.copy_logit_row(cur_node, single_row_logits.data());
            want = cfg.grammar->mask_logits(node_states[static_cast<size_t>(cur_node)],
                                            single_row_logits.data(), V);
          }
          node_argmax[static_cast<size_t>(cur_node)] = want;

          int matched_child = -1;
          for (int c = cur_node + 1; c < M; ++c) {
            if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == want) {
              matched_child = c;
              break;
            }
          }
          if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
            if (is_stop_tok(want)) {
              bonus_tok = want;
              break;
            }
            accepted_nodes.push_back(matched_child);
            cur_node = matched_child;
          } else {
            bonus_tok = want;
            break;
          }
        }
      } else {
        accepted_nodes.push_back(0);
        int cur_node = 0;
        while (true) {
          const int32_t want = node_argmax[static_cast<size_t>(cur_node)];
          int matched_child = -1;
          for (int c = cur_node + 1; c < M; ++c) {
            if (tree.parent[static_cast<size_t>(c)] == cur_node && tree.tokens[static_cast<size_t>(c)] == want) {
              matched_child = c;
              break;
            }
          }
          if (matched_child >= 0 && static_cast<int>(accepted_nodes.size()) <= max_accept_draft) {
            if (is_stop_tok(want)) {
              bonus_tok = want;
              break;
            }
            accepted_nodes.push_back(matched_child);
            cur_node = matched_child;
          } else {
            bonus_tok = want;
            break;
          }
        }
      }
      if (relax_eligible && M > 1) {
        const int win_drafted = (primary_chain_len > 0) ? primary_chain_len : (M - 1);
        const int win_accepted = static_cast<int>(accepted_nodes.size()) - 1;
        adaptive_relax.observe(win_drafted, win_accepted, win_relaxed, eff_relax_r);
      }
      res.relaxed_accepts += static_cast<uint64_t>(win_relaxed);
    } else {
      const int max_accept_draft = std::max(0, max_new_tokens - static_cast<int>(res.tokens.size()) - 1);
      if (use_gpu_spec_sample) {
        GpuDenseDraftView dense_view{};
        if (use_gpu_dense_dflash) {
          dense_view.d_logits = dflash_drafter->device_logits();
          dense_view.mult = dflash_drafter->spec().output_multiplier;
          dense_view.softcap = dflash_drafter->spec().final_logit_softcap;
          dense_view.tok_prob = df_gpu_prob.data();
          dense_view.row_max = df_gpu_rmax.data();
          dense_view.row_Z = df_gpu_rZ.data();
        }
        verify_specinfer_tree_sample_gpu_impl(
            target,
            tree,
            V,
            cfg.temperature,
            cfg.min_p,
            node_stoch_step.data(),
            dflash2_sparse ? df_sparse_ids.data() : nullptr,
            dflash2_sparse ? df_sparse_probs.data() : nullptr,
            sel_top_k,
            dflash2_early_reject_leaf,
            dflash2_early_reject_step,
            max_accept_draft,
            cfg.grammar,
            has_grammar ? &node_states : nullptr,
            is_stop_tok,
            rng,
            single_row_logits,
            p_buf,
            accepted_nodes,
            bonus_tok,
            use_gpu_dense_dflash ? &dense_view : nullptr);
      } else {
        verify_specinfer_tree_sample(
            tree,
            target_logits.data(),
            V,
            cfg.temperature,
            node_stoch_step.data(),
            dflash2_sparse ? df_sparse_ids.data() : nullptr,
            dflash2_sparse ? df_sparse_probs.data() : nullptr,
            sel_top_k,
            use_dense_q ? draft_chain_probs.data() : nullptr,
            dflash2_early_reject_leaf,
            dflash2_early_reject_step,
            max_accept_draft,
            is_stop_tok,
            rng,
            accepted_nodes,
            bonus_tok,
            cfg.top_p,
            cfg.top_k,
            cfg.min_p);
      }
    }

    // Harvest verified transitions into TokenRecyclingCache!
    // At T==0 (greedy), harvest ALL M verified tree transitions (including rejected branches).
    // At T>0, harvest ONLY committed prefix transitions (strictly deterministic function of prefix -> 100% lossless!).
    if (recycling) {
      if (greedy) {
        uint8_t acc_flags[engine::kMaxSpecWindow] = {};
        for (int32_t nid : accepted_nodes) {
          if (nid >= 0 && nid < M) acc_flags[nid] = 1;
        }
        int32_t runner_up[engine::kMaxSpecWindow];
        if (use_top20_relax) {
          for (int m = 0; m < M; ++m) runner_up[m] = node_top20[static_cast<size_t>(m)].ids[1];
        }
        recycling->record_verified_window(tree.tokens.data(), tree.parent.data(),
                                          node_argmax.data(),
                                          use_top20_relax ? runner_up : nullptr,
                                          acc_flags, M, prev_root_tok);
      } else {
        int32_t pr = prev_root_tok;
        for (size_t i = 0; i < accepted_nodes.size(); ++i) {
          const int32_t cur_n = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
          const int32_t nxt_n = (i + 1 < accepted_nodes.size())
                                    ? tree.tokens[static_cast<size_t>(accepted_nodes[i + 1])]
                                    : bonus_tok;
          if (nxt_n >= 0 && !is_stop_tok(nxt_n)) {
            recycling->record_transition(pr, cur_n, nxt_n, -1, true, false);
          }
          pr = cur_n;
        }
      }
    }

    bool mid_tree_stop = false;
    for (size_t i = 1; i < accepted_nodes.size(); ++i) {
      const int32_t tok_i = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
      res.tokens.push_back(tok_i);
      record_generated_tok(tok_i);
      prose_state.push(tok_i);
      if (cfg.on_token && !cfg.on_token(tok_i)) {
        res.stopped_by_callback = true;
        accepted_nodes.resize(i);
        mid_tree_stop = true;
        break;
      }
    }

    target.commit_tree_path(accepted_nodes);

    for (size_t i = 0; i < accepted_nodes.size(); ++i) {
      const int32_t t_acc = tree.tokens[static_cast<size_t>(accepted_nodes[i])];
      suffix_drafter.append(t_acc);
      prev_root_tok = t_acc;
    }

    if (companion_drafter) {
      size_t match_prefix = 0;
      while (match_prefix < accepted_nodes.size() &&
             match_prefix < companion_kv_tokens.size() &&
             tree.tokens[static_cast<size_t>(accepted_nodes[match_prefix])] == companion_kv_tokens[match_prefix]) {
        ++match_prefix;
      }
      companion_drafter->truncate_kv(drafter_base_seq + static_cast<int>(match_prefix));
      if (match_prefix < accepted_nodes.size()) {
        std::vector<int32_t> tail;
        tail.reserve(accepted_nodes.size() - match_prefix);
        for (size_t i = match_prefix; i < accepted_nodes.size(); ++i) {
          tail.push_back(tree.tokens[static_cast<size_t>(accepted_nodes[i])]);
        }
        (void)companion_drafter->prefill(tail, nullptr);
      }
    }

    res.rounds += 1;
    res.total_accepted += accepted_nodes.size();
    if (spec_trace && dflash_ran_this_round && dflash2_sparse) {
      ++diag.rounds;
      diag.sum_p0 += df_prop.probs[0];
      if (M <= 4) ++diag.m_le4;
      else if (M < 8) ++diag.m_5_7;
      else if (M == 8) ++diag.m_8;
      else if (M < 16) ++diag.m_9_15;
      else ++diag.m_16;
      if (primary_chain_len > 0 && static_cast<int>(accepted_nodes.size()) - 1 >= primary_chain_len) ++diag.cap_hits;
      if (accepted_nodes.size() >= 2 && accepted_nodes[1] != 1) ++diag.branch_hits;
      const int32_t w0 = node_argmax[0];
      int rk0 = -1;
      for (int k = 0; k < DFlashProposal::kRootTopK; ++k) {
        if (df_prop.root_rank_tok[k] == w0) { rk0 = k; break; }
      }
      if (rk0 == 0) ++diag.r_hist[0];
      else if (rk0 == 1) ++diag.r_hist[1];
      else if (rk0 == 2) ++diag.r_hist[2];
      else if (rk0 == 3) ++diag.r_hist[3];
      else if (rk0 >= 4 && rk0 < 8) ++diag.r_hist[4];
      else if (rk0 >= 8) ++diag.r_hist[5];
      else ++diag.r_hist[6];
      if (!df_sparse_ids.empty()) {
        int urk = -1;
        for (int k = 0; k < sel_top_k; ++k) {
          if (df_sparse_ids[static_cast<size_t>(k)] == w0) { urk = k; break; }
        }
        if (urk == 0) ++diag.u_hist[0];
        else if (urk >= 1 && urk < 4) ++diag.u_hist[1];
        else if (urk >= 4) ++diag.u_hist[2];
        else ++diag.u_hist[3];
      }
      if (rk0 == 0 && M >= 2 && tree.tokens[1] == w0) {
        ++diag.s1_total;
        const int32_t w1 = node_argmax[1];
        int rk1 = -1;
        for (int k = 0; k < DFlashProposal::kStep1TopK; ++k) {
          if (df_prop.step1_rank_tok[k] == w1) { rk1 = k; break; }
        }
        if (rk1 == 0) ++diag.s1_hist[0];
        else if (rk1 == 1) ++diag.s1_hist[1];
        else if (rk1 >= 2 && rk1 < 4) ++diag.s1_hist[2];
        else if (rk1 >= 4) ++diag.s1_hist[3];
        else ++diag.s1_hist[4];
      }
    }
    if (spec_trace && res.rounds <= 12) {
      std::fprintf(stderr, "[SPEC_TRACE r=%llu M=%d primL=%d tau=%zu prose=%d t_ms=%.2f d_ms=%.2f nodes=",
                   static_cast<unsigned long long>(res.rounds), M, primary_chain_len,
                   accepted_nodes.size(), prose_now ? 1 : 0,
                   std::chrono::duration<double, std::milli>(tv1 - tv0).count(),
                   dflash_ran_this_round && dflash_drafter ? dflash_drafter->last_propose_ms() : 0.0);
      for (size_t i = 0; i < accepted_nodes.size(); ++i) {
        std::fprintf(stderr, "%s%d", i ? "," : "", accepted_nodes[i]);
      }
      std::fprintf(stderr, " root=%d want0=%d d0=%d]\n",
                   tree.tokens[0], node_argmax[0], (M > 1) ? tree.tokens[1] : -1);
    }
    recent_tau_ema = 0.65 * recent_tau_ema + 0.35 * static_cast<double>(accepted_nodes.size());
    if (dflash_ran_this_round) {
      adaptive_k.observe_commit(0, static_cast<int>(accepted_nodes.size()), prose_now, has_grammar);
    }
    if (dflash_ran_this_round && dflash2_sparse && greedy && M >= 2) {
      const double obs_p0 = clamp_prob_d(df_prop.probs[0]);
      const double obs_hit0 = (node_argmax[0] == df_prop.toks[0]) ? 1.0 : 0.0;
      const double a = (cal_obs == 0) ? 0.50 : ((cal_obs < 5) ? 0.35 : 0.18);
      ema_pred_p0 = (1.0 - a) * ema_pred_p0 + a * obs_p0;
      ema_true_hit0 = (1.0 - a) * ema_true_hit0 + a * obs_hit0;
      ++cal_obs;
    }
    if (prose_now) ++prose_rounds_seen;
    else prose_rounds_seen = 0;

    if (mid_tree_stop) {
      if (dflash_drafter && cfg.preserve_kv_on_exit) {
        dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq, /*sync_after=*/true);
      }
      break;
    }

    cur_tok = bonus_tok;
    if (static_cast<int>(res.tokens.size()) < max_new_tokens) {
      res.tokens.push_back(cur_tok);
      record_generated_tok(cur_tok);
      prose_state.push(cur_tok);
      if (is_stop_tok(cur_tok)) {
        res.hit_stop_token = true;
      } else if (cfg.on_token && !cfg.on_token(cur_tok)) {
        res.stopped_by_callback = true;
      }
    }
    const bool keep_going = (!res.hit_stop_token && !res.stopped_by_callback &&
                             static_cast<int>(res.tokens.size()) < max_new_tokens);
    if (keep_going) {
      // Overlap next round's Layer-0 PCIe DMA behind DFlash tap ingest + DFlash block drafting!
      target.prefetch_layer0_dma();
    }
    if (dflash_drafter && (keep_going || cfg.preserve_kv_on_exit)) {
      dflash_drafter->ingest_indexed_taps(target.tap_buffer_bf16(), accepted_nodes, target_base_seq,
                                          /*sync_after=*/!keep_going);
      dflash_ingest_pending = keep_going;
    }
    if (!keep_going) break;
    if (has_grammar) {
      const int last_acc = accepted_nodes.back();
      g_state = cfg.grammar->advance(node_states[static_cast<size_t>(last_acc)], cur_tok);
    }
  }

  if (spec_trace && diag.rounds > 0) {
    const double inv = 100.0 / static_cast<double>(diag.rounds);
    std::fprintf(stderr,
                 "[SPEC_HIST rnd=%d meanP0=%.2f | Sel R1=%d(%.1f%%) R2=%d(%.1f%%) R3=%d(%.1f%%) R4=%d(%.1f%%) R5-8=%d(%.1f%%) R9-16=%d(%.1f%%) Miss=%d(%.1f%%) | "
                 "Unary U1=%d U2-4=%d U5-16=%d UMiss=%d | S1(n=%d): R1=%d R2=%d R3-4=%d R5-8=%d Miss=%d | "
                 "M(<=4:%d,5-7:%d,8:%d,9-15:%d,16:%d) cap=%d brHit=%d]\n",
                 diag.rounds, diag.sum_p0 / diag.rounds,
                 diag.r_hist[0], diag.r_hist[0] * inv,
                 diag.r_hist[1], diag.r_hist[1] * inv,
                 diag.r_hist[2], diag.r_hist[2] * inv,
                 diag.r_hist[3], diag.r_hist[3] * inv,
                 diag.r_hist[4], diag.r_hist[4] * inv,
                 diag.r_hist[5], diag.r_hist[5] * inv,
                 diag.r_hist[6], diag.r_hist[6] * inv,
                 diag.u_hist[0], diag.u_hist[1], diag.u_hist[2], diag.u_hist[3],
                 diag.s1_total, diag.s1_hist[0], diag.s1_hist[1], diag.s1_hist[2], diag.s1_hist[3], diag.s1_hist[4],
                 diag.m_le4, diag.m_5_7, diag.m_8, diag.m_9_15, diag.m_16, diag.cap_hits, diag.branch_hits);
  }
  save_target_bucket_ewma(&target, bucket_ewma);
  const auto tg1 = std::chrono::steady_clock::now();
  res.gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
  res.committed_kv_len = target.seq_len();
  if (dflash_drafter) {
    res.draft_ms = std::max(0.0, dflash_drafter->total_draft_ms() - df_ms0);
  }
  return res;
}

void softmax_sample_probs_single_slot(const float* logits, int V, float temp,
                                      float top_p, int top_k, float min_p,
                                      std::vector<float>& probs) {
  softmax_sample_probs(logits, V, temp, top_p, top_k, min_p, probs);
}

}  // namespace axd::spec
