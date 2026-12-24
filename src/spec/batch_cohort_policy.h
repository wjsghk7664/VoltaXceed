#pragma once
// Wave 2 (Pillar 5D) — Continuous Batching VRAM-aware CUDA Graph bucket policy &
// heterogeneous per-slot adaptive-K micro-cohort partitioner.
// Pure C++20 header with zero CUDA runtime dependency (compiles cleanly under -DVX_CUDA=OFF).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace vx::spec {

inline constexpr uint64_t kVramRichGraphBucketThresholdBytes = 1024ull * 1024ull * 1024ull;  // 1 GiB

// Build VRAM-aware CUDA Graph decode/verify bucket set up to `max_r`:
//   - Rich continuous-batching mode (`max_slots >= 4 && free_vram_bytes > 1 GiB`):
//       {1, 2, [3], 4, 5, 8, 12, 16, 24, 32, 40, 64, 96, 128, ...}
//     (dense C=4/8/16 & mixed-K buckets eliminate wasted verify padding!)
//   - Tight 12-16 GB VRAM mode (`free_vram_bytes <= 1 GiB` or `max_slots < 4`):
//       {1, 2, [3], 4, [5], 8, 16, 32, 64, ...}
inline std::vector<int> build_vram_aware_graph_buckets(int max_r,
                                                       int max_slots,
                                                       uint64_t free_vram_bytes,
                                                       bool pow2_above_16 = false,
                                                       bool include_r3 = false,
                                                       bool include_r5 = true) {
  std::vector<int> out;
  if (max_r <= 0) return out;
  const bool rich_cb = (max_slots >= 4) && (free_vram_bytes > kVramRichGraphBucketThresholdBytes) && !pow2_above_16;
  auto add_b = [&](int r) {
    if (r >= 1 && r <= max_r) {
      if (out.empty() || out.back() != r) out.push_back(r);
    }
  };

  if (rich_cb) {
    const int kRich[] = {1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 40, 64, 96, 128};
    for (int r : kRich) {
      if (r == 3 && !include_r3) continue;
      if (r == 5 && !include_r5) continue;
      add_b(r);
    }
    for (int r = 160; r <= max_r; r += 32) add_b(r);
    if (out.empty() || out.back() < max_r) add_b(max_r);
    return out;
  }

  // Compact / tight-VRAM bucket set (preserves 12-16 GB card graph memory headroom).
  add_b(1);
  add_b(2);
  if (include_r3) add_b(3);
  add_b(4);
  if (include_r5) add_b(5);
  add_b(8);
  if (max_slots < 4 && !pow2_above_16 && free_vram_bytes > kVramRichGraphBucketThresholdBytes) {
    add_b(12);
  }
  add_b(16);
  for (int r = 32; r <= max_r; r *= 2) add_b(r);
  if (out.empty() || out.back() < max_r) add_b(max_r);
  return out;
}

// Compute the exact sorted intersection of CUDA Graph row buckets across all ranks in a TP/EP group.
// Guarantees that heterogeneous free-VRAM measurements across ranks (e.g., one GPU <= 1 GiB vs peers > 1 GiB)
// NEVER select different graph buckets (e.g., R=40 ThreePeer vs R=64 RSAG) and deadlock collectives.
inline std::vector<int> intersect_sorted_buckets(const std::vector<std::vector<int>>& per_rank_buckets) {
  if (per_rank_buckets.empty()) return {};
  auto normalize = [](std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  };
  std::vector<int> acc = normalize(per_rank_buckets[0]);
  for (size_t i = 1; i < per_rank_buckets.size(); ++i) {
    const std::vector<int> cur = normalize(per_rank_buckets[i]);
    std::vector<int> next;
    next.reserve(std::min(acc.size(), cur.size()));
    std::set_intersection(acc.begin(), acc.end(), cur.begin(), cur.end(), std::back_inserter(next));
    acc = std::move(next);
  }
  return acc;
}

// Return true iff every rank in `per_rank_buckets` has the exact same bucket list.
inline bool buckets_identical_across_ranks(const std::vector<std::vector<int>>& per_rank_buckets) noexcept {
  for (size_t i = 1; i < per_rank_buckets.size(); ++i) {
    if (per_rank_buckets[i] != per_rank_buckets[0]) return false;
  }
  return true;
}

// Per-slot input for heterogeneous adaptive-K micro-cohort partitioning.
struct SlotDraftBudget {
  int slot_idx = 0;        // Caller's index into active batch array
  int target_block_b = 16; // Desired draft block size B = K + 1 in [2, 16] (e.g. 5/8 prose vs 16 code)
};

// One micro-cohort dispatched together with a uniform block size `block_b`.
struct DraftMicroCohort {
  int block_b = 16;
  std::vector<int> slot_indices;  // Original slot_idx values preserving relative order
};

// Partition concurrent active slots with divergent adaptive draft sizes into at most 2 micro-cohorts:
//   - When all slots are close (max_B - min_B < min_spread, default 4) or cohorting is disabled
//     or n_slots <= 1: returns 1 unified cohort using max_B.
//   - When divergent (e.g. prose slots at B=5/8 alongside code slots at B=16): splits at the
//     midpoint threshold `mid = (min_B + max_B) / 2` into:
//       Cohort 0 (low-B / prose): slots with target_block_b <= mid, dispatched at max(low cohort B)
//       Cohort 1 (high-B / code): slots with target_block_b > mid, dispatched at max(high cohort B)
//     so prose slots never drag code slots down and code slots never waste verify rows on prose!
inline std::vector<DraftMicroCohort> partition_mixed_k_cohorts(
    const std::vector<SlotDraftBudget>& slots,
    bool enable_cohorting = true,
    int min_spread = 4) {
  std::vector<DraftMicroCohort> out;
  if (slots.empty()) return out;

  int min_b = slots[0].target_block_b;
  int max_b = slots[0].target_block_b;
  for (const auto& s : slots) {
    const int b = std::clamp(s.target_block_b, 2, 16);
    if (b < min_b) min_b = b;
    if (b > max_b) max_b = b;
  }

  if (!enable_cohorting || slots.size() <= 1 || (max_b - min_b) < std::max(1, min_spread)) {
    DraftMicroCohort c;
    c.block_b = std::clamp(max_b, 2, 16);
    c.slot_indices.reserve(slots.size());
    for (const auto& s : slots) c.slot_indices.push_back(s.slot_idx);
    out.push_back(std::move(c));
    return out;
  }

  const int mid = (min_b + max_b) / 2;
  DraftMicroCohort low_c{};
  low_c.block_b = 2;
  DraftMicroCohort high_c{};
  high_c.block_b = 2;
  for (const auto& s : slots) {
    const int b = std::clamp(s.target_block_b, 2, 16);
    if (b <= mid) {
      low_c.slot_indices.push_back(s.slot_idx);
      if (b > low_c.block_b) low_c.block_b = b;
    } else {
      high_c.slot_indices.push_back(s.slot_idx);
      if (b > high_c.block_b) high_c.block_b = b;
    }
  }
  if (!low_c.slot_indices.empty()) out.push_back(std::move(low_c));
  if (!high_c.slot_indices.empty()) out.push_back(std::move(high_c));
  return out;
}

}  // namespace vx::spec
