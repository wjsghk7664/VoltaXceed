#pragma once
// Wave 3B (Pillar 3C) — Clean-Room Bounded Top-64 + Online Exact LSE LM-Head Policy & Merger.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).
//
// Shared contract between single-GPU LM-Head Top-64+LSE kernels and multi-GPU TP `tp_push_topk64_lse`
// across world in {2, 3, 4} (~8.4 KB vs 15.9 MB full logits gather = ~1,900x less interconnect traffic):
//   - Per-row per-shard payload: 64 sorted (score_key, ~tok_id) uint64_t keys +
//     (mx_s << 32 | nfin_s) uint64_t + double sum_s (66 * 8 B = 528 B/row -> 8,448 B for R=16).
//   - Exact online LSE reduction across arbitrary shard counts (NvLinkMesh, PcieP2P, HostMailbox).
//   - Exact O(1) top_p / min_p mass-sufficiency boundary check with automatic full-vocab fallback.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "multi/exec_topology.h"

namespace axd::spec::ds {

inline constexpr int kTopK64MaxK = 64;
inline constexpr int kTopK64MaxRows = 64;
inline constexpr int kTopK64ShardStrideU64 = kTopK64MaxK + 2;  // [0..63]: keys, [64]: (mx<<32)|nfin, [65]: double sum_s
inline constexpr size_t kTopK64ShardBytesPerRow = static_cast<size_t>(kTopK64ShardStrideU64) * sizeof(uint64_t);  // 528 B

enum class TopKLseMode : uint8_t {
  Disabled = 0,
  TopK = 1,      // top_k in [1..64]
  PureTemp = 2,  // top_k == 0, top_p >= 1, eff_min_p <= 0 -> exact wide sampling
  TopPMinP = 3   // top_k == 0, (top_p < 1 || eff_min_p > 0) -> exact Top-64 list when mass suffices
};

struct TopKLseStats {
  float max_sc = -std::numeric_limits<float>::infinity();
  uint32_t nfin = 0;
  double sum_exp = 0.0;
};

struct TopKLsePlan {
  bool eligible = false;
  bool use_tp_push = false;
  size_t wire_bytes_per_rank = 0;
  int max_shards = 1;
};

inline TopKLseMode classify_topk_lse_job(float temperature,
                                         int top_k,
                                         float top_p,
                                         float min_p,
                                         float q_min_p,
                                         bool is_drafter,
                                         int eff_cap,
                                         bool has_mask,
                                         int pen_n,
                                         bool want_logprobs = false) noexcept {
  if (has_mask || pen_n > 0 || want_logprobs) return TopKLseMode::Disabled;
  if (!(temperature > 0.0f) || !std::isfinite(temperature)) return TopKLseMode::Disabled;
  if (min_p > 1.0f || (is_drafter && q_min_p > 1.0f)) return TopKLseMode::Disabled;
  if (top_k > 0) {
    if (top_k > kTopK64MaxK || top_k > eff_cap) return TopKLseMode::Disabled;
    return TopKLseMode::TopK;
  }
  const float eff_emin = (is_drafter && q_min_p > min_p) ? q_min_p : min_p;
  if (top_p >= 1.0f && !(eff_emin > 0.0f)) return TopKLseMode::PureTemp;
  if (eff_cap >= kTopK64MaxK) return TopKLseMode::TopPMinP;
  return TopKLseMode::Disabled;
}

inline TopKLsePlan plan_topk_lse_dispatch(const axd::multi::ExecTopologyDesc& topo,
                                          int R,
                                          int n_jobs,
                                          bool all_jobs_eligible,
                                          bool default_mode,
                                          bool require_batch_invariance,
                                          bool want_logprobs,
                                          bool has_lang_guard,
                                          bool env_enabled = true) noexcept {
  TopKLsePlan p{};
  if (!env_enabled || !default_mode || require_batch_invariance || want_logprobs || has_lang_guard ||
      !all_jobs_eligible || R < 1 || R > kTopK64MaxRows || n_jobs <= 0 || n_jobs > kTopK64MaxRows) {
    return p;
  }
  p.eligible = true;
  if (topo.world >= 2 && topo.link_kind != axd::multi::CommLinkKind::SingleGpu &&
      topo.link_kind != axd::multi::CommLinkKind::UnifiedMemory &&
      topo.link_kind != axd::multi::CommLinkKind::PipelineHop) {
    p.use_tp_push = true;
    p.max_shards = topo.world;
    p.wire_bytes_per_rank = static_cast<size_t>(n_jobs) * kTopK64ShardBytesPerRow;
  } else {
    p.use_tp_push = false;
    p.max_shards = 32;
    p.wire_bytes_per_rank = 0;
  }
  return p;
}

inline TopKLseStats merge_online_lse_shards(const TopKLseStats* shards, int n_shards) noexcept {
  TopKLseStats out{};
  if (!shards || n_shards <= 0) return out;
  uint32_t nfin = 0;
  float mx = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n_shards; ++i) {
    if (shards[i].nfin > 0u && std::isfinite(shards[i].max_sc)) {
      if (nfin == 0u || shards[i].max_sc > mx) mx = shards[i].max_sc;
      nfin += shards[i].nfin;
    }
  }
  if (nfin == 0u || !std::isfinite(mx)) return out;
  double S = 0.0;
  for (int i = 0; i < n_shards; ++i) {
    if (shards[i].nfin > 0u && std::isfinite(shards[i].max_sc)) {
      S += shards[i].sum_exp * std::exp(static_cast<double>(shards[i].max_sc) - static_cast<double>(mx));
    }
  }
  out.max_sc = mx;
  out.nfin = nfin;
  out.sum_exp = S;
  return out;
}

inline bool topk64_mass_sufficient(TopKLseMode mode,
                                   double sum_top_exp,
                                   double sum_glob_exp,
                                   float top_p,
                                   double eff_min_p,
                                   int n_valid,
                                   uint32_t nfin_glob,
                                   double e_last) noexcept {
  if (mode == TopKLseMode::Disabled) return false;
  if (mode == TopKLseMode::TopK) return n_valid > 0;
  if (mode == TopKLseMode::PureTemp) {
    return nfin_glob > 0u && std::isfinite(sum_glob_exp) && sum_glob_exp > 0.0;
  }
  if (nfin_glob == 0u || !std::isfinite(sum_glob_exp) || !(sum_glob_exp > 0.0)) return false;
  if (top_p < 1.0f) {
    const double threshold = static_cast<double>(top_p) * sum_glob_exp;
    return (sum_top_exp >= threshold) || (static_cast<uint32_t>(n_valid) == nfin_glob);
  }
  return (static_cast<uint32_t>(n_valid) == nfin_glob) ||
         (n_valid == kTopK64MaxK && e_last < eff_min_p);
}

inline uint32_t topk_float_sort_key(float x) noexcept {
  uint32_t u = 0;
  static_assert(sizeof(u) == sizeof(x));
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}

inline float topk_sort_key_to_float(uint32_t key) noexcept {
  const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  const uint32_t u = key ^ mask;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline uint64_t topk_pack_key(float score, int32_t tok_id) noexcept {
  return (static_cast<uint64_t>(topk_float_sort_key(score)) << 32) |
         static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(tok_id));
}

inline int32_t topk_unpack_tok_id(uint64_t packed) noexcept {
  return static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(packed & 0xffffffffull));
}

inline float topk_unpack_score(uint64_t packed) noexcept {
  return topk_sort_key_to_float(static_cast<uint32_t>(packed >> 32));
}

}  // namespace axd::spec::ds
