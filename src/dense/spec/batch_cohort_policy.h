#pragma once
// Wave 3B (Pillar 5D) — Continuous Batching VRAM-Aware CUDA Graph Bucket Policy &
// Heterogeneous Per-Slot Adaptive-K Micro-Cohort Partitioner.
// Pure C++20 header with zero CUDA runtime dependency (builds cleanly under *_CUDA=OFF).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace axd::spec {

inline constexpr uint64_t kVramRichGraphBucketThresholdBytes = 1024ull * 1024ull * 1024ull;  // 1 GiB

// Build VRAM-aware CUDA Graph decode/verify bucket set up to `max_r`:
//   - Rich continuous-batching mode (`max_slots >= 4 && free_vram_bytes > 1 GiB`):
//       {1, 2, [3], 4, 5, 8, 12, 16, 24, 32, 40, 64, 96, 128, ...}
//   - Tight 8-16 GB VRAM mode (`free_vram_bytes <= 1 GiB` or `max_slots < 4`):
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

struct SlotDraftBudget {
  int slot_idx = 0;        // Caller's index into active batch array
  int target_block_b = 16; // Desired draft block size B = K + 1 in [2, 16] (e.g. 5/8 prose vs 16 code)
};

struct DraftMicroCohort {
  int block_b = 16;
  std::vector<int> slot_indices;  // Original slot_idx values preserving relative order
};

// Partition concurrent active slots with divergent adaptive draft sizes into at most 2 micro-cohorts:
//   - Homogeneous (max_B - min_B < min_spread, default 4) or cohorting disabled: 1 unified cohort at max_B.
//   - Mixed prose (B=4/5/8) + code (B=16): splits at midpoint into low-B prose cohort & high-B code cohort.
inline std::vector<DraftMicroCohort> partition_mixed_k_cohorts(
    const std::vector<SlotDraftBudget>& slots,
    bool enable_cohorting = true,
    int min_spread = 4) {
  std::vector<DraftMicroCohort> out;
  if (slots.empty()) return out;

  int min_b = std::clamp(slots[0].target_block_b, 2, 16);
  int max_b = min_b;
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

}  // namespace axd::spec
