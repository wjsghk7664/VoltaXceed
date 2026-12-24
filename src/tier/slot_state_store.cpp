#include "tier/slot_state_store.h"
#include "core/error.h"
#include <cstring>

namespace vx::tier {

SlotStateImage store_slot_snapshot(const spec::SpecEngine::SlotSnapshot& snapshot, StateImage storage,
                                   bool to_ssd, const std::filesystem::path& file) {
  const uint64_t bytes = static_cast<uint64_t>(snapshot.bytes.size());
  const uint64_t padded = state_image_storage_bytes(bytes);
  if (!storage.ram || storage.bytes != bytes)
    fail("tier: SlotSnapshot storage byte count differs from the opaque payload");
  SlotStateImage image;
  image.host.position = snapshot.position;
  image.host.mrope_delta = snapshot.mrope_delta;
  image.host.history = snapshot.history;
  image.host.n_mtp = snapshot.n_mtp;
  image.host.pend = snapshot.pend;
  // No interpretation, conversion, padding within, or reordering of the S2 payload.
  std::memcpy(storage.ram.get(), snapshot.bytes.data(), snapshot.bytes.size());
  std::memset(storage.ram.get() + bytes, 0, static_cast<size_t>(padded - bytes));
  if (to_ssd) state_image_spill(storage, file);
  image.payload = std::move(storage);
  return image;
}

spec::SpecEngine::SlotSnapshot load_slot_snapshot(const SlotStateImage& image, StateImage scratch) {
  const uint64_t padded = state_image_storage_bytes(image.payload.bytes);
  if (!image.host.bytes.empty()) fail("tier: SlotStateImage duplicates the opaque payload in host metadata");
  auto snapshot = image.host;
  const uint8_t* source = image.payload.ram.get();
  if (!source) {
    if (!scratch.ram || scratch.bytes != image.payload.bytes)
      fail("tier: SlotSnapshot SSD read needs aligned scratch of the original payload size");
    state_image_read(image.payload, scratch.ram.get(), padded);
    source = scratch.ram.get();
  }
  snapshot.bytes.assign(source, source + static_cast<size_t>(image.payload.bytes));
  return snapshot;  // S6 then calls S2 load_slot; storage failure has changed no live request.
}

}  // namespace vx::tier
