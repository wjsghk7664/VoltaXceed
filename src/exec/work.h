#pragma once
// Work descriptor: unified 128-byte record for every piece of work the
// scheduler hands to a lane - an expert chunk to fetch or compute, a KV block to move, a background job. Prefetch,
// CPU compute, SSD reads and the fallback path all use this one record. 128 bytes, in pinned memory when GPU and CPU
// share it, in device memory when only the GPU uses it.
//
// Exactly-once coordination without cross-device atomics. Atomics on mapped
// page-locked memory are not atomic between host and GPU (x86 + PCIe V100: cudaDevAttrHostNativeAtomicSupported = 0), so
// every shared word has one writer.
//  1. One comparison rule for every progress word: vx_reached(word, target) = (int32)(word - target) >= 0. Words start at
//     (first target - 1) and grow by one per use.
//     Tickets: a ticket counts the uses of one result slot *handed to one lane kind* - (result slot, lane) pairs each
//     have their own counter - so a lane is never more than one use behind its own word and an idle lane's old word can
//     never look "reached" after a wrap. Epochs grow by one per window; a daemon running for years stays far below 2^31
//     windows outstanding.
//  2. A result slot serves one ticket at a time. The producer writes its result into its own result slot, then its own
//     WorkDone word = ticket ("this lane is finished with the slot up to ticket": completed, or skipped after a take).
//     Aggregation inside a producer: GPU - every CTA writes its data, __threadfence(), atomicAdd on a device-memory
//     counter; the last CTA does __threadfence_system(), writes the WorkDone word and resets the counter to 0. CPU - every
//     worker fetch_add(acq_rel) on a host counter; the last one stores the WorkDone word with release. No atomic crosses PCIe.
//  3. The consumer decides once per work item and writes a WorkChoice (single writer: the layer's join leader, before any
//     summing CTA starts - a kernel boundary orders it); every summing CTA reads that choice, so all add the same source.
//     Rule: only the lane the work was handed to (lane, lane_inst) counts; if its WorkDone word reached the ticket at
//     decision time its result is used, otherwise the consumer writes take = ticket first (a cancel hint for a producer
//     that has not started - not an acknowledgement) and computes the work itself. A decision is final: after the
//     choice or the take the consumer never looks at the done word again for that ticket.
//  4. Order: writer = data -> fence (GPU __threadfence_system / CPU release) -> word; reader = word (GPU ld.acquire.sys or
//     volatile + __threadfence_system / CPU acquire) -> data. GPU-scope fences are insufficient across PCIe.
//     A CUDA stream wait on a host word (cuStreamWaitValue32, default GEQ) uses the same >= rule; where CUDA cannot see the
//     order, an event or a kernel boundary carries it.
//  5. Reuse: a result slot, a staging slot, a pinned item or a request slot is reused, unpinned or put to sleep only after
//     the lane that was handed the work has reached the ticket in WorkDone (drain). A late producer therefore never writes
//     into a reused slot; the take only shortens the drain. Work that cannot be interrupted (a DMA, an O_DIRECT read, a
//     running kernel) keeps its buffers until it ends (io_uring: wait for the completion after a cancel); CPU workers check
//     take between chunks.
//  6. Summation: a row adds its routed experts in rank order whatever lane computed each one (CPU, GPU, fallback).
#include <cstdint>

#include "exec/window.h"

namespace vx::exec {

VX_HD inline bool vx_reached(uint32_t word, uint32_t target) { return static_cast<int32_t>(word - target) >= 0; }

// What the work is.
enum class WorkKind : uint8_t {
  ExpertFetch = 0,    // bring expert chunk(s) to VRAM (staging or cache slot)
  ExpertCompute = 1,  // compute the expert chunk for its exact row list (CPU worker or GPU fallback)
  KvMove = 2,         // move a KV block between tiers
  StateMove = 3,      // move a request state object (GDN state, MTP state) between tiers
  Background = 4,     // drafts, predictor updates, timetable refresh
};

// Deadline priority grade: lanes serve the lowest numeric grade first, breaking ties by highest value.
enum class Deadline : uint8_t {
  ThisLayer = 0,   // needed by this layer's join (misses), and every demand read (kWorkDemand)
  NextLayers = 1,  // l+1 / l+2 prefetch, due right after that layer's router
  Windows = 2,     // a few windows ahead (refill, KV moves) - predictions only
  Idle = 3,        // background, whenever a lane is idle - predictions only
};

// Lane kinds (lane.h). A lane instance is (kind, inst): inst = card for Gpu / Link* / Sync, NUMA node or core pool for
// Cpu*, RAM node for RamBw, device for Ssd.
enum class LaneId : uint8_t {
  None = 0,
  Gpu = 1,       // SM compute
  LinkPull = 2,  // SM pull over PCIe (default copy path)
  LinkCe = 3,    // copy engine (fallback copy path)
  CpuP = 4,      // performance cores
  CpuE = 5,      // efficiency cores
  Ssd = 6,
  Sync = 7,      // card-to-card synchronisation
  RamBw = 8,     // host RAM bandwidth shared by H2D, CPU compute, SSD writes, drafts, and RAM KV
};

// Work flags.
inline constexpr uint8_t kWorkDemand = 1u << 0;   // demanded now (a miss the layer waits for, an SSD expert of a cold
                                                  // start, a KV / state swap-in): grade 0, runs whatever its value, its
                                                  // buffers are reserved; merging with a background read of the same
                                                  // item lifts that read to grade 0 (the earliest deadline is inherited)
inline constexpr uint8_t kWorkLossySkip = 1u << 1;  // eligible for skipping only when an active lossy skip policy permits it

inline constexpr int kMaskWords = kMaxGroups / 64;

struct alignas(64) WorkDesc {
  // what
  WorkKind kind;
  Deadline deadline;
  LaneId lane;        // lane kind the scheduler assigned (the consumer may still compute it itself, rule 3)
  uint8_t flags;      // kWork*
  int16_t layer;
  uint16_t chunk;     // chunk index of the item, 0 .. n_chunks - 1
  int32_t item;       // expert id (Expert*), KV block id, state object id ...
  uint16_t n_chunks;  // chunks of the item (1 = the whole item)
  uint16_t lane_inst; // lane instance (card / NUMA node / device), see LaneId
  // worth: estimated critical-path time saved (us) if completed by the deadline (equals link time saved in static markets)
  float value_us;
  // tickets (rule 1-5)
  uint32_t epoch;     // window epoch it belongs to (WindowHeader::epoch)
  uint32_t ticket;    // use count of (result slot, lane) - rule 1; the lane's WorkDone word is compared with it
  uint32_t take;      // written by the consumer only: reached(take, ticket) = it computes the work itself (cancel hint)
  // where
  uint32_t dst;       // destination slot (staging slot, cache slot, buffer index)
  uint32_t result;    // producers' result slot index
  // for whom, exactly: ExpertCompute uses the row list, never the group mask
  uint32_t rows_off;  // first WorkRow of this work in the window's row-list array
  uint16_t rows_n;    // number of WorkRows (0 for fetch / move work)
  uint16_t route;     // routing table of the window that the rows refer to (layer's chosen / weights arrays)
  uint8_t ram_node;   // host RAM node the work reads or writes (RamBw instance), 0xff = none
  uint8_t reserved0[3];
  uint32_t reserved1[3];
  // for whom, coarsely: bit g = row group g of the window. A fetch serves every row that routed to the item;
  // the mask is a filter for fetch / placement decisions only.
  uint64_t groups[kMaskWords];
};
static_assert(sizeof(WorkDesc) == 128, "WorkDesc is two cache lines, shared by host and device code");

// One row of an ExpertCompute: which row, its routing rank and its weight (copied from the routing table `route`).
struct WorkRow {
  int32_t row;
  int16_t rank;
  uint16_t reserved;
  float weight;
};
static_assert(sizeof(WorkRow) == 12, "WorkRow is shared with device code");

// Done words of one result slot, one writer each (the lane kind named by the field): value = last ticket the lane is
// finished with (rule 2).
struct alignas(16) WorkDone {
  uint32_t by_gpu, by_link, by_cpu, by_ssd;
};

// The consumer's one decision for a work item (rule 3): written once by the join leader, read by every summing CTA.
struct WorkChoice {
  uint32_t ticket;  // the ticket decided
  LaneId source;    // whose result is added (Gpu = the consumer computed it itself)
  uint8_t reserved[3];
};

VX_HD inline void groups_set(WorkDesc& w, int g) { w.groups[g >> 6] |= 1ull << (g & 63); }
VX_HD inline bool groups_test(const WorkDesc& w, int g) { return (w.groups[g >> 6] >> (g & 63)) & 1ull; }

// Header of a work list (the array the plan kernel fills and the lanes drain).
struct WorkList {
  uint32_t n;         // descriptors written
  uint32_t capacity;
  uint32_t bytes;     // payload bytes of the listed work (fetch: bytes to move)
  uint32_t epoch;
};

}  // namespace vx::exec
