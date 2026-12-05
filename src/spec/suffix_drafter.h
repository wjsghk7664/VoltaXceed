#pragma once
// suffix_drafter.h - 0-ms Online Longest-Suffix + MTP Hybrid Speculative Drafter (Patch 10b-v2).
//
// 100% lossless: every proposed token is verified by the exact target model in verify().
// Automatically disabled in Exact / Reproducible / Sampled / Shaped / PP-L1-PW modes.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "spec/tree.h"

namespace vx::spec {

inline int env_suffix_draft_mode() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_DRAFT");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  return v;
}

inline int env_suffix_take_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_TAKE_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 999;
  }();
  return v;
}

inline int env_suffix_agree_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_AGREE_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 999;
  }();
  return v;
}

inline int env_suffix_pad_m() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_PAD_M");
    return (s && *s) ? std::max(2, std::atoi(s)) : 2;
  }();
  return v;
}

inline int env_suffix_burst16() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_BURST16");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  return v;
}

inline int env_suffix_min_burst() {
  static const int v = [] {
    const char* s = std::getenv("VX_SUFFIX_MIN_BURST");
    return (s && *s) ? std::max(8, std::atoi(s)) : 10;
  }();
  return v;
}

struct SuffixMatch {
  int m = 0;       // exact matched suffix length
  int hits = 0;    // occurrences matching at length == m
  int len = 0;     // continuation length emitted (<= 24)
  std::array<int32_t, 24> toks{};
};

inline SuffixMatch find_longest_suffix(const std::vector<int32_t>& hist, const int32_t* chain, int chain_len,
                                       int max_ext, int vocab, int32_t eos_tok, int min_m = 2) {
  SuffixMatch res;
  if (max_ext <= 0 || chain_len <= 0) return res;
  const int capped_ext = std::min(max_ext, static_cast<int>(res.toks.size()));
  constexpr int kMaxWin = 4096;
  const int h_total = static_cast<int>(hist.size());
  const int h_keep = std::min(h_total, std::max(0, kMaxWin - chain_len));
  const int h_off = h_total - h_keep;
  const int L = h_keep + chain_len;
  if (L < min_m + 1) return res;

  thread_local std::vector<int32_t> buf;
  buf.resize(static_cast<size_t>(L));
  if (h_keep > 0) std::copy(hist.begin() + h_off, hist.end(), buf.begin());
  for (int j = 0; j < chain_len; ++j) buf[static_cast<size_t>(h_keep + j)] = chain[j];

  const int32_t* s = buf.data();
  const int end = L - 1;
  const int32_t t0 = s[end];
  const int32_t t1 = s[end - 1];

  int best_m = min_m - 1;
  int best_p = -1;
  int best_hits = 0;

  for (int p = end - 1; p >= 1; --p) {
    if (s[p] != t0 || s[p - 1] != t1) continue;
    int m = 2;
    const int lim = std::min(32, p + 1);
    while (m < lim && s[p - m] == s[end - m]) ++m;
    if (m > best_m) {
      best_m = m;
      best_p = p;
      best_hits = 1;
    } else if (m == best_m) {
      ++best_hits;
    }
  }

  if (best_p < 0 || best_m < min_m) return res;

  res.m = best_m;
  res.hits = best_hits;
  const int period = end - best_p;
  int out_len = 0;
  for (int j = 0; j < capped_ext; ++j) {
    const int idx = (best_p + 1 + j <= end) ? (best_p + 1 + j) : (best_p + 1 + (j % period));
    const int32_t tk = s[idx];
    if (tk < 0 || tk >= vocab) break;
    res.toks[static_cast<size_t>(out_len++)] = tk;
    if (eos_tok >= 0 && tk == eos_tok) break;
  }
  res.len = out_len;
  return res;
}

// Finalize any pending pruned leaf on a linear chain DraftTree copied mid-build from TreeBuilder,
// then append `n_toks` deterministic chain nodes with exact TreeBuilder invariants:
//   - parent.children.push_back(idx)
//   - parent.order.push_back(idx)   (CHILD NODE INDEX, NOT token id!)
//   - node.id = idx, node.pruned = false, node.kind = Deterministic
//   - t.inclusion.push_back(idx)
inline int append_chain_suffix(DraftTree& t, const int32_t* toks, int n_toks, double step_q = 0.99) {
  if (t.nodes.empty()) return 0;
  // Walk the linear chain from root (0), unpruning any single pending TreeBuilder leaf along the chain.
  int32_t cur = 0;
  while (true) {
    int32_t next = -1;
    for (int32_t c : t.nodes[static_cast<size_t>(cur)].children) {
      if (c > 0 && static_cast<size_t>(c) < t.nodes.size()) {
        next = c;
        break;
      }
    }
    if (next < 0) break;
    auto& cn = t.nodes[static_cast<size_t>(next)];
    if (cn.pruned) {
      cn.pruned = false;
      cn.kind = ProposalMode::Deterministic;
      auto& par = t.nodes[static_cast<size_t>(cur)];
      par.kind = ProposalMode::Deterministic;
      if (std::find(par.order.begin(), par.order.end(), next) == par.order.end()) par.order.push_back(next);
      if (std::find(t.inclusion.begin(), t.inclusion.end(), next) == t.inclusion.end()) t.inclusion.push_back(next);
    }
    cur = next;
  }
  if (n_toks <= 0) return 0;

  int added = 0;
  for (int j = 0; j < n_toks; ++j) {
    const int32_t tk = toks[j];
    const int32_t idx = static_cast<int32_t>(t.nodes.size());
    const int32_t par_depth = t.nodes[static_cast<size_t>(cur)].depth;
    const double par_pq = t.nodes[static_cast<size_t>(cur)].path_q;
    t.nodes[static_cast<size_t>(cur)].expanded = true;
    t.nodes[static_cast<size_t>(cur)].kind = ProposalMode::Deterministic;
    t.nodes[static_cast<size_t>(cur)].children.push_back(idx);
    t.nodes[static_cast<size_t>(cur)].order.push_back(idx);  // child node index!

    DraftNode nd;
    nd.token = tk;
    nd.parent = cur;
    nd.depth = par_depth + 1;
    nd.id = idx;
    nd.path_q = par_pq * step_q;
    nd.kind = ProposalMode::Deterministic;
    nd.pruned = false;
    nd.expanded = false;
    t.nodes.push_back(std::move(nd));
    t.inclusion.push_back(idx);
    cur = idx;
    ++added;
  }
  return added;
}

// Extract the linear chain tokens from root (0) walking children[0] (including pending leaf if present).
inline int extract_chain_tokens(const DraftTree& t, std::array<int32_t, 48>& out_chain, bool include_pruned = true) {
  if (t.nodes.empty()) return 0;
  int n = 0;
  int32_t cur = 0;
  while (cur >= 0 && static_cast<size_t>(cur) < t.nodes.size() && n < static_cast<int>(out_chain.size())) {
    if (cur > 0 && !include_pruned && t.nodes[static_cast<size_t>(cur)].pruned) break;
    out_chain[static_cast<size_t>(n++)] = t.nodes[static_cast<size_t>(cur)].token;
    int32_t next = -1;
    for (int32_t c : t.nodes[static_cast<size_t>(cur)].children) {
      if (c > 0 && static_cast<size_t>(c) < t.nodes.size() && (include_pruned || !t.nodes[static_cast<size_t>(c)].pruned)) {
        next = c;
        break;
      }
    }
    cur = next;
  }
  return n;
}

inline int target_bucket_of_rows(int rows) {
  if (rows <= 1) return 1;
  if (rows <= 2) return 2;
  if (rows <= 3) return 3;
  if (rows <= 4) return 4;
  if (rows <= 8) return 8;
  return ((rows + 7) / 8) * 8;
}

}  // namespace vx::spec
