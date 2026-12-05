#pragma once
// token_recycling.h - Training-Free Hybrid Speculative Drafter Booster:
//   Token Recycling (ACL 2025) + Carryover Drafting (2025) + Prompt 2/3-gram Cache.
//
// Architecture & Cache Footprint:
//   - MTP remains the primary drafter whenever confidence is sufficient
//     (mtp_p_max >= p_thresh, default 0.45).
//   - During each S2 verify window of R rows, the target model computes exact
//     logits for all R draft tree nodes, including nodes on rejected branches.
//     Target-verified transitions (node_tok -> target_argmax_next) are captured
//     into an L2/L3-resident host cache (< 1.6 MB total: 1.00 MB 2-way adjacency
//     table, 0.50 MB trigram table, and 64-entry carryover ring) to extend
//     low-confidence chains without extra GPU passes while preserving exact S2
//     target verification.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vx::spec {

// Runtime switch: VX_TOKEN_RECYCLING
//   0 = disabled (default)
//   1 = enabled (Carryover + Trigram + Adjacency when mtp_p_max < 0.45)
//   2 = aggressive mode (threshold 0.52, fills aborted chain3c0.5 tails)
inline int env_token_recycling_mode() {
  static const int mode = [] {
    const char* s = std::getenv("VX_TOKEN_RECYCLING");
    return (s && *s) ? std::atoi(s) : 0;
  }();
  return mode;
}

class TokenRecyclingCache {
 public:
  static constexpr size_t kAdjTableBuckets = 32768;  // 2^15 buckets x 2 ways x 16 B = 1.00 MB
  static constexpr size_t kAdjWays = 2;
  static constexpr size_t kTrigramBuckets = 32768;   // 2^15 buckets x 16 B = 0.50 MB
  static constexpr size_t kCarryoverSize = 64;       // Recent rejected-branch target-verified pairs

  enum Source : uint8_t {
    kNone = 0,
    kCarryover = 1,  // Target-verified argmax from a rejected draft branch in recent window(s)
    kTrigram = 2,    // (prev_tok, cur_tok) -> next_tok from verified history or prompt
    kAdjacency = 3   // cur_tok -> (top1, top2) from Token Recycling adjacency matrix
  };

  struct Proposal {
    int32_t top1 = -1;
    int32_t top2 = -1;
    float synthetic_q = 0.0f;
    Source source = kNone;
  };

  struct alignas(8) AdjSlot {
    int32_t key_tok = -1;
    int32_t top1_next = -1;
    int32_t top2_next = -1;
    uint16_t hits = 0;
    uint8_t target_verified = 0;
    uint8_t age = 0;
  };

  struct TrigramSlot {
    int32_t prev_tok = -1;
    int32_t cur_tok = -1;
    int32_t next_tok = -1;
    uint16_t hits = 0;
    uint8_t target_verified = 0;
    uint8_t pad = 0;
  };

  struct CarryoverEntry {
    int32_t prev_tok = -1;
    int32_t branch_tok = -1;
    int32_t target_top1 = -1;
    int32_t target_top2 = -1;
  };

  TokenRecyclingCache() { clear(); }

  static constexpr size_t memory_bytes() noexcept {
    return sizeof(TokenRecyclingCache);
  }

  void clear() noexcept {
    for (auto& b : adj_) {
      for (auto& w : b) w = AdjSlot{};
    }
    for (auto& t : trigram_) t = TrigramSlot{};
    for (auto& c : carryover_) c = CarryoverEntry{};
    carryover_head_ = 0;
    carryover_count_ = 0;
    total_lookups_ = 0;
    carryover_hits_ = 0;
    trigram_hits_ = 0;
    adj_hits_ = 0;
  }

  // O(N) ingestion of prompt token IDs into the 2/3-gram & adjacency caches.
  void ingest_prompt(const int32_t* tokens, size_t n) noexcept {
    if (!tokens || n < 2) return;
    for (size_t i = 1; i < n; ++i) {
      const int32_t cur = tokens[i - 1];
      const int32_t next = tokens[i];
      const int32_t prev = (i >= 2) ? tokens[i - 2] : -1;
      update_adj(cur, next, -1, false);
      if (prev >= 0) update_trigram(prev, cur, next, false);
    }
  }

  // Record a single transition (prev_tok, cur_tok) -> target_next_tok.
  void record_transition(int32_t prev_tok, int32_t cur_tok, int32_t target_next_tok,
                         int32_t target_top2_tok = -1,
                         bool from_target_verify = true,
                         bool is_rejected_carryover = false) noexcept {
    if (cur_tok < 0 || target_next_tok < 0) return;
    update_adj(cur_tok, target_next_tok, target_top2_tok, from_target_verify);
    if (prev_tok >= 0) {
      update_trigram(prev_tok, cur_tok, target_next_tok, from_target_verify);
    }
    if (is_rejected_carryover) {
      push_carryover(prev_tok, cur_tok, target_next_tok, target_top2_tok);
    }
  }

  // Harvest all R nodes from a completed S2 target verification window.
  void record_verified_window(const int32_t* node_tokens,
                              const int32_t* parent_indices,
                              const int32_t* target_argmax,
                              const int32_t* target_runner_up,
                              const uint8_t* node_accepted,
                              int n_nodes,
                              int32_t prev_root_tok = -1) noexcept {
    if (!node_tokens || !target_argmax || n_nodes <= 0) return;
    for (int u = 0; u < n_nodes; ++u) {
      const int32_t cur = node_tokens[u];
      const int32_t next1 = target_argmax[u];
      const int32_t next2 = target_runner_up ? target_runner_up[u] : -1;
      if (cur < 0 || next1 < 0) continue;

      int32_t prev = -1;
      if (u == 0) {
        prev = prev_root_tok;
      } else if (parent_indices && parent_indices[u] >= 0 && parent_indices[u] < n_nodes) {
        prev = node_tokens[parent_indices[u]];
      }

      const bool rejected = node_accepted ? (node_accepted[u] == 0) : false;
      record_transition(prev, cur, next1, next2, /*from_target_verify=*/true,
                        /*is_rejected_carryover=*/rejected);
    }
  }

  // Query the hybrid cache for a draft continuation after (prev_tok, cur_tok).
  Proposal propose_continuation(int32_t cur_tok,
                                int32_t prev_tok,
                                float mtp_p_max,
                                int32_t mtp_top1,
                                float p_thresh = 0.45f) noexcept {
    ++total_lookups_;
    if (cur_tok < 0) return {mtp_top1, -1, mtp_p_max, kNone};

    const size_t n_co = std::min(carryover_count_, kCarryoverSize);
    int32_t co_loose_top1 = -1;
    int32_t co_loose_top2 = -1;
    for (size_t i = 0; i < n_co; ++i) {
      const size_t idx = (carryover_head_ + kCarryoverSize - 1 - i) & (kCarryoverSize - 1);
      const auto& e = carryover_[idx];
      if (e.branch_tok == cur_tok && e.target_top1 >= 0) {
        if (prev_tok >= 0 && e.prev_tok == prev_tok) {
          ++carryover_hits_;
          const int32_t t2 = (mtp_top1 >= 0 && mtp_top1 != e.target_top1) ? mtp_top1 : e.target_top2;
          return {e.target_top1, t2, std::max(mtp_p_max, 0.70f), kCarryover};
        }
        if (co_loose_top1 < 0) {
          co_loose_top1 = e.target_top1;
          co_loose_top2 = e.target_top2;
        }
      }
    }

    if (mtp_p_max >= p_thresh && mtp_top1 >= 0) {
      int32_t alt = co_loose_top1;
      if (alt < 0 || alt == mtp_top1) {
        const int32_t tri = lookup_trigram(prev_tok, cur_tok);
        if (tri >= 0 && tri != mtp_top1) alt = tri;
      }
      return {mtp_top1, alt, mtp_p_max, kNone};
    }

    if (co_loose_top1 >= 0) {
      ++carryover_hits_;
      const int32_t t2 = (mtp_top1 >= 0 && mtp_top1 != co_loose_top1) ? mtp_top1 : co_loose_top2;
      return {co_loose_top1, t2, std::max(mtp_p_max, 0.60f), kCarryover};
    }

    if (prev_tok >= 0) {
      const int32_t tri_next = lookup_trigram(prev_tok, cur_tok);
      if (tri_next >= 0) {
        ++trigram_hits_;
        const int32_t t2 = (mtp_top1 >= 0 && mtp_top1 != tri_next) ? mtp_top1 : -1;
        return {tri_next, t2, std::max(mtp_p_max, 0.56f), kTrigram};
      }
    }

    int32_t adj1 = -1, adj2 = -1;
    if (lookup_adj(cur_tok, adj1, adj2)) {
      ++adj_hits_;
      const int32_t t2 = (mtp_top1 >= 0 && mtp_top1 != adj1) ? mtp_top1 : adj2;
      return {adj1, t2, std::max(mtp_p_max, 0.52f), kAdjacency};
    }

    return {mtp_top1, -1, mtp_p_max, kNone};
  }

  int fill_chain_tail(int32_t start_tok, int32_t prev_tok, int max_steps, int32_t* out_tokens) noexcept {
    if (!out_tokens || max_steps <= 0 || start_tok < 0) return 0;
    int written = 0;
    int32_t p = prev_tok;
    int32_t c = start_tok;
    for (int s = 0; s < max_steps; ++s) {
      const Proposal prop = propose_continuation(c, p, /*mtp_p_max=*/0.0f, /*mtp_top1=*/-1, /*p_thresh=*/0.45f);
      if (prop.top1 < 0 || prop.source == kNone) break;
      out_tokens[written++] = prop.top1;
      p = c;
      c = prop.top1;
    }
    return written;
  }

  uint64_t total_lookups() const noexcept { return total_lookups_; }
  uint64_t carryover_hits() const noexcept { return carryover_hits_; }
  uint64_t trigram_hits() const noexcept { return trigram_hits_; }
  uint64_t adj_hits() const noexcept { return adj_hits_; }

 private:
  static constexpr uint32_t hash1(int32_t k) noexcept {
    uint32_t x = static_cast<uint32_t>(k);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x & static_cast<uint32_t>(kAdjTableBuckets - 1);
  }

  static constexpr uint32_t hash2(int32_t prev, int32_t cur) noexcept {
    uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(prev)) << 32) |
                 static_cast<uint32_t>(cur);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x) & static_cast<uint32_t>(kTrigramBuckets - 1);
  }

  void push_carryover(int32_t prev_tok, int32_t branch_tok, int32_t top1, int32_t top2) noexcept {
    if (carryover_count_ > 0) {
      const size_t last = (carryover_head_ + kCarryoverSize - 1) & (kCarryoverSize - 1);
      if (carryover_[last].branch_tok == branch_tok && carryover_[last].prev_tok == prev_tok) {
        carryover_[last].target_top1 = top1;
        if (top2 >= 0) carryover_[last].target_top2 = top2;
        return;
      }
    }
    carryover_[carryover_head_] = {prev_tok, branch_tok, top1, top2};
    carryover_head_ = (carryover_head_ + 1) & (kCarryoverSize - 1);
    if (carryover_count_ < kCarryoverSize) ++carryover_count_;
  }

  void update_adj(int32_t cur_tok, int32_t next1, int32_t next2, bool verified) noexcept {
    auto& bucket = adj_[hash1(cur_tok)];
    for (size_t w = 0; w < kAdjWays; ++w) {
      auto& s = bucket[w];
      if (s.key_tok == cur_tok) {
        if (verified || !s.target_verified) {
          if (s.top1_next != next1) {
            s.top2_next = (next2 >= 0) ? next2 : s.top1_next;
            s.top1_next = next1;
          } else if (next2 >= 0) {
            s.top2_next = next2;
          }
          if (verified) s.target_verified = 1;
        }
        if (s.hits < 65535u) ++s.hits;
        s.age = 0;
        bucket[w ^ 1].age = static_cast<uint8_t>(std::min<int>(255, bucket[w ^ 1].age + 1));
        return;
      }
    }
    size_t victim = 0;
    if (bucket[0].key_tok >= 0 && bucket[1].key_tok < 0) {
      victim = 1;
    } else if (bucket[0].key_tok >= 0 && bucket[1].key_tok >= 0) {
      if (bucket[0].target_verified != bucket[1].target_verified) {
        victim = bucket[0].target_verified ? 1 : 0;
      } else {
        victim = (bucket[1].age >= bucket[0].age) ? 1 : 0;
      }
    }
    bucket[victim] = {cur_tok, next1, next2, 1, static_cast<uint8_t>(verified ? 1 : 0), 0};
  }

  bool lookup_adj(int32_t cur_tok, int32_t& out_top1, int32_t& out_top2) const noexcept {
    const auto& bucket = adj_[hash1(cur_tok)];
    for (size_t w = 0; w < kAdjWays; ++w) {
      if (bucket[w].key_tok == cur_tok && bucket[w].top1_next >= 0) {
        out_top1 = bucket[w].top1_next;
        out_top2 = bucket[w].top2_next;
        return true;
      }
    }
    return false;
  }

  void update_trigram(int32_t prev_tok, int32_t cur_tok, int32_t next_tok, bool verified) noexcept {
    const uint32_t h = hash2(prev_tok, cur_tok);
    auto& s = trigram_[h];
    if (s.prev_tok == prev_tok && s.cur_tok == cur_tok) {
      if (verified || !s.target_verified) {
        s.next_tok = next_tok;
        if (verified) s.target_verified = 1;
      }
      if (s.hits < 65535u) ++s.hits;
      return;
    }
    if (s.cur_tok < 0 || verified || !s.target_verified || s.hits <= 1) {
      s = {prev_tok, cur_tok, next_tok, 1, static_cast<uint8_t>(verified ? 1 : 0), 0};
    }
  }

  int32_t lookup_trigram(int32_t prev_tok, int32_t cur_tok) const noexcept {
    if (prev_tok < 0 || cur_tok < 0) return -1;
    const auto& s = trigram_[hash2(prev_tok, cur_tok)];
    if (s.prev_tok == prev_tok && s.cur_tok == cur_tok) return s.next_tok;
    return -1;
  }

  std::array<std::array<AdjSlot, kAdjWays>, kAdjTableBuckets> adj_{};
  std::array<TrigramSlot, kTrigramBuckets> trigram_{};
  std::array<CarryoverEntry, kCarryoverSize> carryover_{};
  size_t carryover_head_ = 0;
  size_t carryover_count_ = 0;
  uint64_t total_lookups_ = 0;
  uint64_t carryover_hits_ = 0;
  uint64_t trigram_hits_ = 0;
  uint64_t adj_hits_ = 0;
};

static_assert(TokenRecyclingCache::memory_bytes() < 2u * 1024u * 1024u,
              "TokenRecyclingCache must stay strictly below 2 MB");

}  // namespace vx::spec
