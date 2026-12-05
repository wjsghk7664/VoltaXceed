#pragma once
// Ph1 CPU source/work-area completion ABI. S3 is the publication/completion owner;
// S5 consumes a matching token before reclaiming its source. This is not a GPU,
// SSD, PP, Ready, or whole-engine completion certificate.
#include <cstdint>
#include <type_traits>

#include "exec/window.h"

namespace vx::exec {

inline constexpr uint32_t kLayerDrainAbi = 1;
inline constexpr uint32_t kClaimClosed = 0x80000000u;
inline constexpr uint32_t kClaimCountMask = kClaimClosed - 1u;

struct LayerDrainIdentity {
  uint64_t engine = 0;             // S1: unique live Engine instance, never a device ordinal
  uint64_t owner_generation = 0;   // S3: stage/lane-owner lifetime; changes on replacement
  uint64_t area_generation = 0;    // S3: changes on every publication, including CPU0
  uint32_t lane = 0;               // lane 0 only in the serialized Ph1 implementation
  uint32_t epoch = 0;
  int32_t global_layer = -1;       // S7 supplies the local-to-global layer offset
  uint32_t publication = 0;        // existing S3 pub_of value, insufficient as identity alone
};

struct LayerDrainToken {
  LayerDrainIdentity id;
  uint32_t area = 0;
  uint32_t expected_units = 0;
};

enum class DrainState : uint32_t { Missing, Pending, Complete, Stale, Failed };

struct LayerDrainPoll {
  DrainState state = DrainState::Missing;
  uint32_t claimed = 0;   // count preserved when the host wins the Closed-bit CAS
  uint32_t retired = 0;   // unclaimed units skipped through existing done/agg/fin
  uint32_t finished = 0;  // acquire observation of the matching existing fin word
};

VX_HD constexpr bool same_identity(const LayerDrainIdentity& a, const LayerDrainIdentity& b) {
  return a.engine == b.engine && a.owner_generation == b.owner_generation &&
         a.area_generation == b.area_generation && a.lane == b.lane && a.epoch == b.epoch &&
         a.global_layer == b.global_layer && a.publication == b.publication;
}

VX_HD constexpr bool valid_identity(const LayerDrainIdentity& id) {
  return id.engine != 0 && id.owner_generation != 0 && id.area_generation != 0 && id.global_layer >= 0;
}

// The producer sets Complete only after close_request, claim closure and the
// acquire matching-fin check. These count checks reject malformed certificates;
// calling this function does not observe the worker or confer completion itself.
VX_HD constexpr bool cpu_drained(const LayerDrainToken& token, const LayerDrainPoll& poll) {
  return valid_identity(token.id) && poll.state == DrainState::Complete &&
         token.expected_units < kClaimClosed && poll.claimed <= token.expected_units &&
         poll.retired == token.expected_units - poll.claimed && poll.finished == token.expected_units;
}

// Borrowed owner endpoint; its context and pinned metadata must outlive every
// bound transient and callback. Return Missing/Stale/Failed rather than blessing
// a replaced owner. Callers serialize bind/unbind against outstanding consumers.
struct LayerDrainSource {
  void* context = nullptr;
  bool (*capture)(void*, uint32_t epoch, int32_t global_layer, LayerDrainToken&) = nullptr;
  LayerDrainPoll (*poll)(void*, const LayerDrainToken&) = nullptr;
};

// A completed SSD read into one S5 transient source. This identity is published
// BEFORE either the host pointer or a successful device GateAck becomes visible.
// It is not the later CPU work-area publication and does not confer completion.
struct LayerSourcePublication {
  uint64_t engine = 0, owner_generation = 0, slot_generation = 0;
  uint64_t host_ptr = 0, device_ptr = 0, bytes = 0;
  uint32_t lane = 0, epoch = 0;
  int32_t global_layer = -1, expert = -1;
};

VX_HD constexpr bool valid_source_publication(const LayerSourcePublication& p) {
  return p.engine != 0 && p.owner_generation != 0 && p.slot_generation != 0 &&
         p.host_ptr != 0 && p.device_ptr != 0 && p.bytes != 0 &&
         p.global_layer >= 0 && p.expert >= 0;
}

VX_HD constexpr bool same_source_publication(const LayerSourcePublication& a,
                                            const LayerSourcePublication& b) {
  return a.engine == b.engine && a.owner_generation == b.owner_generation &&
         a.slot_generation == b.slot_generation && a.host_ptr == b.host_ptr &&
         a.device_ptr == b.device_ptr && a.bytes == b.bytes && a.lane == b.lane &&
         a.epoch == b.epoch && a.global_layer == b.global_layer && a.expert == b.expert;
}

// Real S3 owner endpoint, retained by the same alias owner as LayerDrainSource.
// context MUST equal LayerDrainSource.context. All calls are bounded, nonblocking,
// never reenter ExpertTier and never close the CPU claim word. A false publish
// leaves the source unpublished and causes the existing failed-read ACK path.
// readers_done requires the exact source AND CPU token identities plus completion
// of every GPU/side reader that may have captured that source generation. A
// whole-window event alone cannot retire an earlier layer's in-window transient.
// quiescent is the owner's observation after all streams and CPU readers drain;
// no later submission for that epoch may begin after it returns true.
struct LayerSourceEndpoint {
  void* context = nullptr;
  bool (*publish)(void*, const LayerSourcePublication&) = nullptr;
  bool (*readers_done)(void*, const LayerDrainToken&, const LayerSourcePublication&) = nullptr;
  bool (*quiescent)(void*, uint32_t epoch) = nullptr;
};

static_assert(std::is_trivially_copyable_v<LayerSourcePublication>);
static_assert(sizeof(LayerSourcePublication) == 64);

static_assert(std::is_trivially_copyable_v<LayerDrainIdentity>);
static_assert(std::is_trivially_copyable_v<LayerDrainToken>);
static_assert(sizeof(LayerDrainIdentity) == 40);
static_assert(sizeof(LayerDrainToken) == 48);
static_assert(sizeof(LayerDrainPoll) == 16);

}  // namespace vx::exec
