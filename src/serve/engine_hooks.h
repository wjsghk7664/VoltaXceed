#pragma once
// S6 snapshot adapter over S2's public slot API. State serialization, MTP pending steps and KV int8 scales belong to
// S2; S6 keeps its SlotSnapshot unchanged. The engine TU includes engine_track.cuh for S1 pool-size metadata only.
//   save / load : the whole engine slot at a committed boundary, including MTP when enabled. The caller must drain
//                 all work touching the slot first. The RAM object is valid only for the same engine configuration.
//   continue_with : before a prefill continues a slot that stopped after a decode window, the MTP step waiting for its
//                 root gets the first forced token (S2 waits for a sampled root otherwise).
// Tier movement of these snapshots (VRAM / RAM / SSD) is S5's: this keeps them in host RAM.
#include <cstdint>
#include <memory>
#include <vector>

#include "spec/spec_engine.h"

namespace vx::serve::eng {

using SlotState = spec::SpecEngine::SlotSnapshot;

inline bool can_snapshot(spec::SpecEngine&) { return true; }
inline std::unique_ptr<SlotState> save(spec::SpecEngine& se, int slot) {
  return std::make_unique<SlotState>(se.save_slot(slot));
}
inline bool load(spec::SpecEngine& se, const SlotState& s, int slot) {
  se.load_slot(slot, s);  // rejection propagates; never turn a partial/failed restore into a cache hit
  return true;
}
inline void continue_with(spec::SpecEngine& se, int slot, int32_t first_token) { se.continue_slot(slot, first_token); }
// Base-model sizing metadata only (not an admission budget): excludes MTP's variable pending hidden rows/pages.
// Actual serialized payload, including MTP, is SlotState::bytes.size() and is reported by GpuBackend::status_json.
uint64_t dense_bytes(spec::SpecEngine& se);
uint64_t kv_bytes_per_token(spec::SpecEngine& se);  // base K + V + int8 scales when present + pooled keys

}  // namespace vx::serve::eng
