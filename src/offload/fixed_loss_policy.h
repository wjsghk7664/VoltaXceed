#pragma once
// Sealed SHA-256 plan-identity masks and static lossy-routing rules for S3 offloading. No live-tier pointer belongs here.
// Hashing is injected by the integration owner; no new crypto implementation.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define VX_LOSS_HD __host__ __device__
#else
#define VX_LOSS_HD
#endif

namespace vx::offload::loss {
enum class MaskKind : uint8_t { ProtectedVramAtPlan, Q2LossTargets };
using DigestFn = std::string (*)(const void*, size_t);

inline bool is_sha256(const std::string& s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}
struct StagePlanRecord {
  int device = -1, layer_begin = 0, layer_end = 0;
  uint64_t dense_bytes = 0, state_bytes = 0, kv_bytes = 0, mtp_bytes = 0, workspace_bytes = 0;
  uint64_t prefill_reserve_bytes = 0, placement_budget_bytes = 0, ram_budget_bytes = 0;
  std::vector<size_t> planned_global_ids;  // original placement order, before cold clear; full-model GLOBAL ids
  bool operator==(const StagePlanRecord&) const = default;
};
struct PlanIdentity {
  std::vector<std::string> model_shard_sha256;
  std::string format_table_sha256, plan_sha256;
  int model_layers = 0, experts = 0;
  uint64_t placement_budget_bytes = 0, mtp_bytes = 0, workspace_bytes = 0, kv_bytes = 0;
  std::vector<StagePlanRecord> stage_records;  // empty for the original singleton v1 identity
  bool operator==(const PlanIdentity&) const = default;
  void validate() const {
    if (model_layers <= 0 || experts <= 0 || model_shard_sha256.empty() ||
        !is_sha256(format_table_sha256) || !is_sha256(plan_sha256))
      throw std::invalid_argument("S3 fixed-loss policy: model/format/plan identity unavailable");
    for (const auto& s : model_shard_sha256)
      if (!is_sha256(s)) throw std::invalid_argument("S3 fixed-loss policy: invalid model shard SHA-256");
  }
};

// Distinct C++ types prevent the old D.q2_bits = liveSSD alias.
template <MaskKind K> struct MaskView {
  const uint32_t* words = nullptr;
  int first_layer = 0, layers = 0, experts = 0;
};
using ProtectedView = MaskView<MaskKind::ProtectedVramAtPlan>;
using Q2View = MaskView<MaskKind::Q2LossTargets>;
template <MaskKind K>
VX_LOSS_HD inline bool covers(MaskView<K> v, int global_layer, int experts) {
  return v.words && v.experts == experts && global_layer >= v.first_layer &&
         global_layer - v.first_layer < v.layers;
}
template <MaskKind K>
VX_LOSS_HD inline bool contains(MaskView<K> v, int global_layer, int expert) {
  if (!v.words || global_layer < v.first_layer || global_layer - v.first_layer >= v.layers ||
      expert < 0 || expert >= v.experts) return false;
  const size_t stride = (static_cast<size_t>(v.experts) + 31) / 32;
  return (v.words[static_cast<size_t>(global_layer - v.first_layer) * stride + static_cast<size_t>(expert) / 32]
          >> (expert % 32)) & 1u;
}

template <MaskKind K> class FrozenMask {
 public:
  static FrozenMask from_indices(const PlanIdentity& id, std::span<const size_t> indices, DigestFn hash) {
    id.validate();
    FrozenMask m;
    m.id_ = id;
    m.first_ = 0; m.layers_ = id.model_layers;
    const size_t stride = (static_cast<size_t>(id.experts) + 31) / 32;
    m.words_.assign(static_cast<size_t>(id.model_layers) * stride, 0);
    for (size_t i : indices) {
      if (i >= static_cast<size_t>(id.model_layers) * static_cast<size_t>(id.experts))
        throw std::out_of_range("S3 fixed-loss mask: expert index out of model range");
      const size_t l = i / static_cast<size_t>(id.experts), e = i % static_cast<size_t>(id.experts);
      m.words_[l * stride + e / 32] |= 1u << (e % 32);
    }
    m.seal(hash);
    m.parent_sha_ = m.sha_;
    return m;
  }
  FrozenMask slice(int first, int count, DigestFn hash) const {
    if (count <= 0 || first < first_ || first - first_ > layers_ - count)
      throw std::out_of_range("S3 fixed-loss mask: invalid global layer slice");
    FrozenMask m;
    m.id_ = id_; m.first_ = first; m.layers_ = count; m.parent_sha_ = parent_sha_;
    const size_t stride = (static_cast<size_t>(id_.experts) + 31) / 32;
    const size_t offset = static_cast<size_t>(first - first_) * stride;
    m.words_.assign(words_.begin() + static_cast<std::ptrdiff_t>(offset),
                    words_.begin() + static_cast<std::ptrdiff_t>(offset + static_cast<size_t>(count) * stride));
    m.seal(hash);
    return m;
  }
  MaskView<K> view() const { return {words_.data(), first_, layers_, id_.experts}; }
  MaskView<K> device_view(const uint32_t* uploaded) const { return {uploaded, first_, layers_, id_.experts}; }
  const std::vector<uint32_t>& words() const { return words_; }
  const PlanIdentity& identity() const { return id_; }
  const std::string& sha256() const { return sha_; }
  const std::string& parent_sha256() const { return parent_sha_; }
  int first_layer() const { return first_; }
  int layers() const { return layers_; }
  std::vector<uint8_t> canonical_payload() const {
    std::vector<uint8_t> b;
    b.reserve(words_.size() * 4);
    for (uint32_t w : words_) for (unsigned shift = 0; shift < 32; shift += 8) b.push_back(static_cast<uint8_t>(w >> shift));
    return b;  // little endian, unused upper bits are zero by construction
  }
 private:
  FrozenMask() = default;
  void seal(DigestFn hash) {
    if (!hash) throw std::invalid_argument("S3 fixed-loss mask: SHA-256 provider unavailable");
    const auto b = canonical_payload();
    sha_ = hash(b.data(), b.size());
    if (!is_sha256(sha_)) throw std::invalid_argument("S3 fixed-loss mask: invalid SHA-256 provider result");
  }
  PlanIdentity id_;
  int first_ = 0, layers_ = 0;
  std::vector<uint32_t> words_;
  std::string sha_, parent_sha_;
};
using ProtectedMask = FrozenMask<MaskKind::ProtectedVramAtPlan>;
using Q2Mask = FrozenMask<MaskKind::Q2LossTargets>;

enum class Reason : uint8_t { Compute, Padding, Pruned, Invalid, P3, Q2, Tail, Depth, Union, Mass };
// Input is AFTER P1. rank and weight remain in the original routed slot.
VX_LOSS_HD inline Reason decide_static(bool valid_row, bool pruned, int global_layer, int expert, int rank,
                                      int experts, int topk, int q2_rank, int tail_rank,
                                      Q2View q2, ProtectedView protected_set) {
  if (!valid_row) return Reason::Padding;
  if (expert < 0 || expert >= experts || rank < 0) return Reason::Invalid;
  if ((q2_rank >= 0 && !covers(q2, global_layer, experts)) ||
      (tail_rank >= 0 && !covers(protected_set, global_layer, experts))) return Reason::Invalid;
  if (pruned) return Reason::Pruned;
  if (topk >= 0 && rank >= topk) return Reason::P3;
  if (q2_rank >= 0 && rank >= q2_rank && contains(q2, global_layer, expert)) return Reason::Q2;
  if (tail_rank >= 0 && rank >= tail_rank && !contains(protected_set, global_layer, expert)) return Reason::Tail;
  return Reason::Compute;
}

template <MaskKind K>
inline void require_slice(MaskView<K> v, int first, int layers, int experts) {
  if (!v.words || v.first_layer != first || v.layers != layers || v.experts != experts)
    throw std::invalid_argument("S3 fixed-loss mask: missing or mismatched global layer slice");
}

inline void require_supported(bool tier_active, int tail_rank, int tail_mode, int tail_where, int p1_rank, bool gate_elide = false) {
  if (tail_mode < 0 || tail_mode > 2 || tail_where < 0 || tail_where > 2)
    throw std::invalid_argument("S3: invalid tail mode/where");
  if (tail_rank >= 0 && tail_mode == 0 && tail_where != 0)
    throw std::invalid_argument("S3: static tail requires where=any in the first fixed-target candidate; ram/ssd remain separate candidates");
  (void)gate_elide;
  const char* s_wt = std::getenv("VX_S5_WINDOW_TAIL");
  const int wt_val = (s_wt && *s_wt) ? std::atoi(s_wt) : 0;
  const bool allow_s5_window_tail =
      tail_mode == 2 && tail_where == 0 &&
      (wt_val >= 1 && (wt_val == 1 ? tail_rank >= 7 : tail_rank >= wt_val));
  if (tier_active && tail_rank >= 0 && tail_mode != 0 && !allow_s5_window_tail)
    throw std::invalid_argument("S3: request/window tail+tier has no validated ready-view lifetime in this candidate");
  if (tier_active && p1_rank >= 0)
    throw std::invalid_argument("S3: P1+tier requires ready replacement leases; this candidate supports P1 leased resident VRAM only without tier");
}

// Non-tier P1 uses the stage-owned Ready snapshot and the existing GPU/side drain boundary.
// S1/S5 must wire actual completion tickets before lifting the separate tier guard.
inline void require_stage_supported(bool tier_active, int tail_rank, int tail_mode, int tail_where, int p1_rank) {
  require_supported(tier_active, tail_rank, tail_mode, tail_where, p1_rank);
  if (tier_active)
    throw std::invalid_argument("S3: tier transient reuse/unload lacks CPU and SSD drain capability; integration rejected");
}
}  // namespace vx::offload::loss
#undef VX_LOSS_HD
