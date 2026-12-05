#pragma once
// S5 storage for S2's existing same-configuration SlotSnapshot. No engine save, close, restore, or sampler policy here.
// The image object retains the original host metadata; its raw SSD file has only S2's unchanged opaque bytes.
#include "spec/spec_engine.h"
#include "tier/state_api.h"

namespace vx::tier {

struct SlotStateImage {
  spec::SpecEngine::SlotSnapshot host;  // position/history/n_mtp/pend unchanged; bytes are in payload instead
  StateImage payload;
};

// storage is aligned pinned RAM allocated for exactly snapshot.bytes.size() via state_image_allocate. The separate
// overload allows the same storage code to be checked with host-owned aligned memory without inventing CUDA results.
SlotStateImage store_slot_snapshot(const spec::SpecEngine::SlotSnapshot& snapshot, StateImage storage,
                                   bool to_ssd = false, const std::filesystem::path& file = {});
spec::SpecEngine::SlotSnapshot load_slot_snapshot(const SlotStateImage& image, StateImage scratch = {});

inline SlotStateImage store_slot_snapshot(gpu::Engine& engine, const spec::SpecEngine::SlotSnapshot& snapshot,
                                          bool to_ssd = false, const std::filesystem::path& file = {}) {
  return store_slot_snapshot(snapshot, state_image_allocate(engine, snapshot.bytes.size()), to_ssd, file);
}
inline spec::SpecEngine::SlotSnapshot load_slot_snapshot(gpu::Engine& engine, const SlotStateImage& image) {
  StateImage scratch;
  if (!image.payload.ram) scratch = state_image_allocate(engine, image.payload.bytes);
  return load_slot_snapshot(image, std::move(scratch));
}

}  // namespace vx::tier
