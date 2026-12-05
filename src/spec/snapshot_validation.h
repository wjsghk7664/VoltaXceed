#pragma once
// Host-only preflight for S2's in-memory slot snapshot. No request state is changed here.
// Payload bytes are opaque: shape/length corruption is rejected; this is not a checksum or a portable file format.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/error.h"

namespace vx::spec::detail {

struct SlotRegion {
  void* data;
  size_t bytes;
};

inline size_t slot_region_bytes(const std::vector<SlotRegion>& regions) {
  size_t total = 0;
  for (const auto& region : regions) {
    if (region.bytes > std::numeric_limits<size_t>::max() - total) fail("spec: slot snapshot byte count overflows size_t");
    total += region.bytes;
  }
  return total;
}

template <class Snapshot>
void validate_slot_snapshot(const Snapshot& s, int max_context, int vocab, bool mtp, int max_pending_row) {
  if (s.position < 0 || s.position >= max_context || s.history.size() != static_cast<size_t>(s.position))
    fail("spec: slot snapshot position {} (history {}) does not fit context {}", s.position, s.history.size(), max_context);
  for (int32_t token : s.history)
    if (token < 0 || token >= vocab) fail("spec: slot snapshot history token {} outside vocabulary {}", token, vocab);
  if (!mtp) {
    if (s.n_mtp != 0 || !s.pend.empty()) fail("spec: slot snapshot carries drafter state, this engine has no drafter");
    return;
  }
  if (s.n_mtp < 0 || s.n_mtp > s.position || s.pend.size() != static_cast<size_t>(s.position - s.n_mtp))
    fail("spec: slot snapshot MTP prefix {} and {} pending steps do not cover {} positions", s.n_mtp, s.pend.size(), s.position);
  if (s.pend.size() > static_cast<size_t>(max_pending_row) + 1)
    fail("spec: slot snapshot has too many pending MTP steps ({})", s.pend.size());
  for (size_t i = 0; i < s.pend.size(); ++i) {
    const auto& p = s.pend[i];
    if (p[0] != s.n_mtp + static_cast<int>(i) || p[2] < 0 || p[2] > max_pending_row)
      fail("spec: slot snapshot pending step {} has invalid position {} or hidden row {}", i, p[0], p[2]);
    if (p[1] < -1 || p[1] >= vocab || (p[1] < 0 && p[0] != s.position - 1))
      fail("spec: slot snapshot pending token {} at position {} is invalid", p[1], p[0]);
    if (p[0] + 1 < s.position && p[1] != s.history[static_cast<size_t>(p[0] + 1)])
      fail("spec: slot snapshot pending token does not match history at {}", p[0] + 1);
    for (size_t j = 0; j < i; ++j)
      if (s.pend[j][2] == p[2]) fail("spec: slot snapshot repeats pending hidden row {}", p[2]);
  }
}

}  // namespace vx::spec::detail
