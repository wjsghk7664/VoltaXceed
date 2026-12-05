#pragma once
#include "exec/layer_drain.h"

namespace vx::offload {
// One per local layer, reused only after the previous window's CPU publications drain.
// GPU prepares token/ready/close_request and owns publisher_fault. CPU owns claimed/retired/fault.
// GPU caches the observed fin before area reuse; host cache writes require stopped GPU publishers.
// Reinitialization requires the preceding window CPU/GPU/S5 references to be drained by S1.
struct alignas(64) LayerDrainRecord {
  exec::LayerDrainToken token;
  uint32_t ready = 0;
  uint32_t close_request = 0;  // GPU final choices exist; CPU0 also posts this explicitly
  uint32_t claimed = 0;
  uint32_t retired = 0;
  uint32_t finished = 0;      // snapshot of the existing fin, NOT an independent progress counter
  uint32_t fault = 0;
  uint64_t completed_generation = 0;  // release after the final access to this publication's area
  uint32_t publisher_fault = 0;  // GPU-only writer; duplicate publication must not replace its receipt
  uint64_t gpu_read_generation = 0;  // system-release after main layer readers and the preceding side-reader join
  uint8_t padding[32] = {};
};
static_assert(sizeof(LayerDrainRecord) == 128);
// Host opens an epoch only after its preceding owner close. GPU records its own
// begin/end; host_closed is set only after all layer GPU receipts AND CPU drain.
struct alignas(64) LayerSourceWindow {
  uint64_t opened_key = 0;     // host release, uint64(epoch)+1 so epoch0 is representable
  uint64_t device_key = 0;     // GPU window_begin, 0 when unarmed
  uint64_t gpu_done_key = 0;   // GPU after window_end and the tail-side join
  uint64_t host_closed_key = 0;
  uint8_t padding[32] = {};
};
static_assert(sizeof(LayerSourceWindow) == 64);

enum : uint32_t { kDrainBadShape = 1, kDrainStaleFin = 2, kDrainOvercount = 4, kDrainBadAccounting = 8, kDrainDuplicatePublication = 16 };
VX_HD constexpr bool duplicate_layer_publication(uint32_t ready, const exec::LayerDrainToken& previous, uint32_t epoch, int32_t global_layer) {
  return ready == 1 && previous.id.epoch == epoch && previous.id.global_layer == global_layer;
}
}  // namespace vx::offload
