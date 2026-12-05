#pragma once
// Conservative gate admission contract. No loss policy is evaluated by
// this helper. Capability fields describe stage integration, not a user option.
// Missing integration fails admission; CUDA/engine correctness is not implied.
#include <cstdint>
#if defined(__CUDACC__)
#define VX_S5_GATE_HD __host__ __device__
#else
#define VX_S5_GATE_HD
#endif
namespace vx::tier::conservative_gate {
enum class Cell : uint8_t { Padding, InvalidRequest, InvalidExpert, Valid };
VX_S5_GATE_HD constexpr Cell classify(bool active, int request, int requests, int expert, int experts) {
  if (!active) return Cell::Padding;
  if (request < 0 || request >= requests) return Cell::InvalidRequest;
  if (expert < 0 || expert >= experts) return Cell::InvalidExpert;
  return Cell::Valid;
}
// Table entries are Ready and held through all consumers by the integration.
// Rank, liveSSD bitmap, pruning and Q2/tail/P3 are deliberately not inputs.
VX_S5_GATE_HD constexpr bool needs_read(uint64_t ready_vram, uint64_t ready_ram) {
  return ready_vram == 0 && ready_ram == 0;
}
// Acquire of a matching seq is necessary but does not validate its payload.
// Epoch/generation lifetime is a separate prerequisite. An error must prevent
// ALL later dispatch/consumers via the companion S3 readiness guard.
VX_S5_GATE_HD constexpr bool ack_payload_valid(uint32_t flags, uint64_t ptr, int clear, int table_items, int target) {
  return flags == 0 && ptr != 0 && clear >= -1 && clear < table_items && clear != target;
}
inline constexpr uint32_t kVersion = 1;
enum Capability : uint32_t {
  FixedLossMasks = 1u << 0,
  DispatchReadyGuard = 1u << 1,
  LayerReaderDrain = 1u << 2,
  WindowLifetime = 1u << 3,
  ExactRowMapping = 1u << 4,
};
inline constexpr uint32_t kRequired = FixedLossMasks | DispatchReadyGuard | LayerReaderDrain | WindowLifetime | ExactRowMapping;
struct Integration { uint32_t version = 0, capabilities = 0; };
template <class Config>
constexpr Integration integration_of(const Config& cfg) {
  if constexpr (requires { cfg.tier_contract_version; cfg.tier_contract_caps; })
    return {static_cast<uint32_t>(cfg.tier_contract_version), static_cast<uint32_t>(cfg.tier_contract_caps)};
  else
    return {};  // legacy StageConfig cannot silently enable this candidate
}
struct Policies {
  int q2_rank = -1;
  bool q2_mask_present = false;
  int tail_rank = -1, tail_mode = 0, tail_where = 0;
  int p1_rank = -1;
  bool exact = false, other_lossy = false;
};
// Policy rejection precedes placement. Runtime admission follows the real
// owner/source binding; creating an owner is not proof that it was connected.
constexpr const char* policy_error(Policies p) {
  if (p.exact && (p.q2_rank >= 0 || p.tail_rank >= 0 || p.p1_rank >= 0 || p.other_lossy))
    return "lossy policy requested in exact mode";
  if (p.p1_rank >= 0)
    return "P1+tier unavailable until final chosen IDs and new-resident leases are integrated";
  if (p.tail_rank >= 0 && ((p.tail_mode == 0 && p.tail_rank != 7) ||
                           (p.tail_mode == 2 && (p.tail_rank < 1 || p.tail_rank > 8)) ||
                           (p.tail_mode != 0 && p.tail_mode != 2) || p.tail_where != 0))
    return "this candidate supports tail off, static/any/rank7, or window/any/rank7..8 only";
  // rank 7 is a separate lossy opt-in (q2-skip-r7); the gate evaluates it identically to rank 8 (decide_static)
  if (p.q2_rank >= 0 && ((p.q2_rank != 8 && p.q2_rank != 7) || !p.q2_mask_present))
    return "Q2 requires rank8 (or the rank7 ruler diagnostic) and a fixed validated Q2LossTargets mask; liveSSD is not that mask";
  return nullptr;
}
constexpr const char* admission_error(Integration integration, Policies p) {
  if (const char* error = policy_error(p)) return error;
  if (integration.version != kVersion || (integration.capabilities & kRequired) != kRequired)
    return "S3 tier contract v1 unavailable: fixed masks, dispatch readiness, layer reader drain, window lifetime and exact row mapping required";
  return nullptr;
}
}  // namespace vx::tier::conservative_gate
#undef VX_S5_GATE_HD
