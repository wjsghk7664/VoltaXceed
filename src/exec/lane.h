#pragma once
// Lane interface: every hardware resource through which work flows is modeled as a lane —
// GPU SMs, a card's link (SM pull / copy engine), CPU P and E cores, RAM bandwidth, SSD, and card-to-card sync. The
// scheduler queries each lane for its capacity, current shadow price, and queued work, and enqueues work descriptors.
// Each lane has a kind and an instance id (card, link, NUMA node, core pool, or storage device); one piece of work can
// load multiple lanes simultaneously (e.g., a pull loads both the card's link and the source RAM node). Platform
// capabilities are queried at start-up before the planner selects execution paths.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "exec/work.h"

namespace vx::exec {

struct LaneRef {
  LaneId kind = LaneId::None;
  uint16_t inst = 0;  // card index for Gpu / LinkPull / LinkCe / Sync, NUMA node for RamBw / CpuP / CpuE, device for Ssd
  bool operator==(const LaneRef& o) const { return kind == o.kind && inst == o.inst; }
};

struct LaneState {
  double capacity = 0;    // throughput estimate in the lane's unit per microsecond (bytes/us for links, RAM and HBM)
  double price = 0;       // shadow price per unit of lane capacity (0 when static scheduling is active)
  double queued_us = 0;   // work already queued, in microseconds of this lane
  bool measured = false;  // capacity from a measurement (probe / calibration) rather than an assumption
  int numa_node = -1;     // where the lane's host side sits (-1 = no NUMA / not a host lane)
};

// What one piece of work costs on each lane it loads (a pull: link bytes + RAM bytes on the source node + a little GPU).
struct LaneUse {
  LaneRef lane;
  double amount = 0;  // in the lane's unit (bytes, microseconds)
};

// Platform capabilities measured or queried at start-up; the planner never assumes them.
struct Caps {
  bool can_map_host = false;        // cudaDevAttrCanMapHostMemory
  bool host_register = false;       // HOST_REGISTER_SUPPORTED (99) and a real cudaHostRegister of a large THP region worked
  bool host_native_atomics = false; // cudaDevAttrHostNativeAtomicSupported (V100 + x86 PCIe: false)
  bool stream_memops = false;       // 32-bit cuStreamWaitValue32 / WriteValue32: confirmed by a real call at start-up (the
                                    // CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 attribute, 92, is deprecated in CUDA 12.9)
  bool stream_memops64 = false;     // 64-bit memops: CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS (122)
  bool unified_addressing = false;
  std::vector<std::vector<uint8_t>> peer;  // peer[a][b] = 1 if card a can access card b directly
  std::string driver_model;         // "TCC", "WDDM", "MCDM" (Windows) or "" (Linux)
  // Fallback path when host_register or can_map_host is missing: a small pinned ring (cudaHostAlloc of a few MB) with a
  // copy-completion event per slot; the producer writes into the ring, the copy engine moves it, the event orders it.
  bool needs_bounce_ring() const { return !(can_map_host && host_register); }
};

class Lane {
 public:
  virtual ~Lane() = default;
  virtual LaneRef ref() const = 0;
  virtual std::string name() const = 0;
  virtual LaneState state() const = 0;
  // Hand work to the lane. Returns false if the lane cannot take it now (full, or not this lane's kind).
  // GPU-driven lanes consume work descriptors from device lists written by kernels rather than through this call.
  virtual bool enqueue(const WorkDesc& w) = 0;
};

// A lane whose queue lives on the device (the plan kernel writes descriptors, a lane kernel drains them). The host
// side keeps only the estimates the planner and the report need.
class DeviceLane final : public Lane {
 public:
  DeviceLane(LaneRef ref, std::string name, LaneState s) : ref_(ref), name_(std::move(name)), st_(s) {}
  LaneRef ref() const override { return ref_; }
  std::string name() const override { return name_; }
  LaneState state() const override { return st_; }
  bool enqueue(const WorkDesc&) override { return false; }
  void set_state(const LaneState& s) { st_ = s; }

 private:
  LaneRef ref_;
  std::string name_;
  LaneState st_;
};

}  // namespace vx::exec
