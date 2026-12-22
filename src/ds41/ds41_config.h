#pragma once
// DeepSeek-V4.1-Flash (deepseek_v41) architectural constants for VoltaXceed (Volta sm_70).
// Supports both VTQ GGUF v3 (VTQ_T2..T5 + Q8_0/BF16) and unmodified HuggingFace safetensors (MXFP4 + FP8 E4M3/UE8M0)
// as well as pre-packed .vxds/.vxengram/.vxvis shards.
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace vx::ds41 {

struct Config {
  // Core text backbone (40L Causal Encoder-Decoder: L0..19 Encoder, L20..39 Decoder)
  static constexpr int kVocabSize = 129280;
  static constexpr int kDim = 5120;
  static constexpr int kMoeInterDim = 2304;
  static constexpr int kNumLayers = 40;
  static constexpr int kEncLayers = 20;
  static constexpr int kDecLayers = 20;
  static constexpr int kNumHeads = 64;
  static constexpr int kNumKvHeads = 1;
  static constexpr int kHeadDim = 512;
  static constexpr int kRopeHeadDim = 64;
  static constexpr int kNopeHeadDim = kHeadDim - kRopeHeadDim;  // 448
  static constexpr int kQLoraRank = 1280;
  static constexpr int kOLoraRank = 1024;
  static constexpr int kOGroups = 8;
  static constexpr int kHeadsPerOGroup = kNumHeads / kOGroups;  // 8
  static constexpr float kSwigluLimit = 10.0f;
  static constexpr float kRmsNormEps = 1e-20f;
  static constexpr int kMaxPosEmbed = 1048576;

  // RoPE & YaRN
  static constexpr float kRopeTheta = 10000.0f;
  static constexpr float kCompressRopeTheta = 160000.0f;
  static constexpr float kYarnFactor = 16.0f;
  static constexpr float kYarnBetaFast = 32.0f;
  static constexpr float kYarnBetaSlow = 1.0f;
  static constexpr int kYarnOrigMaxPos = 65536;

  // MoE routing
  static constexpr int kNumRoutedExperts = 384;
  static constexpr int kNumSharedExperts = 1;
  static constexpr int kNumExpertsPerTok = 6;
  static constexpr float kRoutedScalingFactor = 1.5f;

  // CSA2 (Compressed Sparse Attention 2)
  static constexpr int kSlidingWindow = 128;
  static constexpr int kIndexNumHeads = 32;
  static constexpr int kIndexHeadDim = 128;
  static constexpr int kIndexTopK = 512;
  static constexpr int kCandidateSourceLayer = 20;
  static constexpr int kCandidateTopKBlocks = 2048;
  static constexpr int kCandidateBlockSize = 8;

  // Manifold-Constrained Hyper-Connections (mHC)
  static constexpr int kHcMult = 4;
  static constexpr int kHcMixDim = (2 + kHcMult) * kHcMult;  // 24
  static constexpr int kHcSinkhornIters = 20;
  static constexpr float kHcEps = 1e-6f;

  // Engram conditional memory (0 VRAM: host DDR4 RAM mmap or NVMe direct pread)
  static constexpr int kNumEngramLayers = 2;
  static constexpr std::array<int, kNumEngramLayers> kEngramLayerIds = {1, 14};
  static constexpr std::array<int64_t, kNumEngramLayers> kEngramNumEmbeddings = {384006168LL, 384016682LL};
  static constexpr int kEngramMaxNgram = 4;        // 2-gram, 3-gram, 4-gram -> 3 orders
  static constexpr int kEngramVocabBucket = 16000000;
  static constexpr int kEngramNumHeads = 8;
  static constexpr int kEngramHashCols = (kEngramMaxNgram - 1) * kEngramNumHeads;  // 24
  static constexpr int kEngramHeadDim = 256;
  static constexpr int kEngramPadTokenId = 2;
  static constexpr int kEngramCompressedVocab = 99092;
  static constexpr float kEngramClampVal = 1e-6f;

  // DSpark 3-layer speculative drafter (L40..42)
  static constexpr int kNumMtpLayers = 3;
  static constexpr int kTotalLayers = kNumLayers + kNumMtpLayers;  // 43
  static constexpr int kDsparkBlockSize = 5;
  static constexpr int kMaxDsparkBlock = 10;
  static constexpr int kMaxSpecWindow = 16;
  static constexpr int kDsparkNoiseTokenId = 128799;
  static constexpr std::array<int, 3> kDsparkTargetLayers = {37, 38, 39};
  static constexpr int kDsparkMarkovRank = 256;
  static constexpr int kDsparkRoutedExperts = 128;
  static constexpr int kDsparkExpertsPerTok = 3;

  // Native Vision Tower (32L ViT + 3x3 Aligner)
  static constexpr int kVisionLayers = 32;
  static constexpr int kVisionDim = 1024;
  static constexpr int kVisionHeads = 16;
  static constexpr int kVisionHeadDim = kVisionDim / kVisionHeads;  // 64
  static constexpr int kVisionInterDim = 2816;
  static constexpr int kVisionPatchSize = 14;
  static constexpr float kVisionRopeTheta = 10000.0f;
  static constexpr int kVisionDownsample = 3;
  static constexpr int kVisionMaxTokens = 1024;
  static constexpr int kVisionMinPixels = 295936;
  static constexpr int kImageTokenId = 129264;
  // Peak temporary activation workspace for VisionEngine::encode_image() across all plan_image_grid()
  // aspect ratios up to kVisionMaxTokens=1024 plus alignment and cuBLAS headroom. Shared between
  // VisionEngine, Ds41StagePipeline PP weighted layer splitting, and `vx plan`.
  static constexpr uint64_t kVisionRuntimeWorkspaceReserveBytes = 384ULL << 20;

  // Quantization block sizes (native FP8 E4M3 / Q8P + MXFP4 E2M1 / VTQ 128-elem)
  static constexpr int kFp8BlockSize = 32;
  static constexpr int kFp4BlockSize = 32;
  static constexpr int kVtqBlockSize = 128;
  static constexpr int kCompressKvGroupSize = 16;  // FP4 compressed KV uses group-16 E4M3 scales

  // Special token IDs
  static constexpr int kBosTokenId = 0;
  static constexpr int kEosTokenId = 1;
  static constexpr int kPadTokenId = 2;

  static constexpr int compress_ratio(int layer_id) {
    if (layer_id < 2 || layer_id >= kNumLayers) return 0;
    return (layer_id < kEncLayers) ? 2 : 1;
  }

  static constexpr bool is_kv_source(int layer_id) {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20;
  }

  static constexpr int kv_source_of(int layer_id) {
    if (layer_id < 2 || layer_id >= kNumLayers) return -1;
    if (layer_id < 8) return 2;
    if (layer_id < 14) return 8;
    if (layer_id < 20) return 14;
    return 20;
  }

  static constexpr int kv_source_slot(int layer_id) {
    switch (layer_id) {
      case 2: return 0;
      case 8: return 1;
      case 14: return 2;
      case 20: return 3;
      default: return -1;
    }
  }

  static constexpr bool is_index_source(int layer_id) {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
           layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
  }

  static constexpr int engram_index(int layer_id) {
    if (layer_id == 1) return 0;
    if (layer_id == 14) return 1;
    return -1;
  }

  static constexpr int num_routed_experts(int layer_id) {
    return (layer_id < kNumLayers) ? kNumRoutedExperts : kDsparkRoutedExperts;
  }

  static constexpr int num_experts_per_tok(int layer_id) {
    return (layer_id < kNumLayers) ? kNumExpertsPerTok : kDsparkExpertsPerTok;
  }
};

// Shared canonical boolean parser for DeepSeek-V4.1 env/CLI flags across engine, serve backend, prefill CLI, and RemoteAux.
// Recognizes 1/true/yes/on -> true, 0/false/no/off -> false (case-insensitive, ASCII-trimmed), with numeric fallback.
inline std::optional<bool> parse_bool_str(std::string_view raw) {
  size_t b = 0;
  size_t e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  if (b >= e) return std::nullopt;
  std::string lo;
  lo.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  if (lo == "1" || lo == "true" || lo == "yes" || lo == "on") return true;
  if (lo == "0" || lo == "false" || lo == "no" || lo == "off") return false;
  char* endp = nullptr;
  const long v = std::strtol(lo.c_str(), &endp, 10);
  if (endp != lo.c_str() && *endp == '\0') return v != 0;
  return std::nullopt;
}

inline std::optional<bool> parse_env_bool(const char* name) {
  if (!name || !*name) return std::nullopt;
  const char* raw = std::getenv(name);
  if (!raw || !*raw) return std::nullopt;
  return parse_bool_str(raw);
}

// 3-state cuBLAS single-expert VTQ execution status (Codex R3 P0-03):
//   - Unavailable: pre-execution setup unavailable (zero y_accum writes occurred); HMMA fallback is safe.
//   - Success:     all token slices succeeded and accumulated into y_accum.
//   - Failed:      runtime GEMM/CUDA error (possibly after partial y_accum accumulation); MUST propagate error,
//                  NEVER fall back to full-token HMMA (which would double-accumulate completed slices).
enum class VtqCublasStatus : uint8_t {
  Unavailable = 0,
  Success = 1,
  Failed = 2,
};

inline bool ds41_vtq_cublas_should_continue(VtqCublasStatus st, bool* out_fallback_to_hmma) {
  if (st == VtqCublasStatus::Success) {
    if (out_fallback_to_hmma) *out_fallback_to_hmma = false;
    return true;
  }
  if (st == VtqCublasStatus::Unavailable) {
    if (out_fallback_to_hmma) *out_fallback_to_hmma = true;
    return true;
  }
  if (out_fallback_to_hmma) *out_fallback_to_hmma = false;
  return false;
}

// Single authoritative per-layer LocalAux route for super-chunk prefill (Codex R3 P0-02):
// Decided ONCE per layer and shared across X input copy, D2H return, balancer, host accumulation, P2P pull, and profiling.
struct Ds41LocalAuxSuperRoute {
  // Return destination for aux.d_y: -2 = inactive, -1 = Host D2H + h_y_cold sum, 0..tp_n-1 = P2P pull into stp[dst].
  int y_dst_rank = -2;
  // Input source for aux.d_x: -1 = Host H2D from h_x_cpu, 0..tp_n-1 = P2P copy from stp[src]->d_x_sup.
  int x_src_rank = -1;
  // True when P2P return records/waits `p2p_sup_read_ev` (distributed rank > 0) instead of rank-0 `p2p_read_ev`.
  bool use_sup_read_ev = false;
};

inline Ds41LocalAuxSuperRoute ds41_resolve_local_aux_super_route(
    bool active, bool aux_p2p_enabled, int tp_n,
    bool p2p_from_st0, bool p2p_to_st0, bool has_p2p_read_ev,
    int p2p_sup_rank, bool p2p_from_sup_rank, bool has_p2p_sup_read_ev) {
  Ds41LocalAuxSuperRoute rt{};
  if (!active) return rt;
  rt.y_dst_rank = -1;
  rt.x_src_rank = -1;
  if (!aux_p2p_enabled || tp_n <= 0) return rt;
  const bool valid_sup_r = (p2p_sup_rank > 0 && p2p_sup_rank < tp_n && has_p2p_sup_read_ev);
  if (valid_sup_r) {
    rt.y_dst_rank = p2p_sup_rank;
    rt.use_sup_read_ev = true;
    if (p2p_from_sup_rank) rt.x_src_rank = p2p_sup_rank;
    else if (p2p_from_st0) rt.x_src_rank = 0;
  } else {
    if (p2p_to_st0 && has_p2p_read_ev) {
      rt.y_dst_rank = 0;
      rt.use_sup_read_ev = false;
    }
    if (p2p_from_st0) rt.x_src_rank = 0;
  }
  return rt;
}

// Cgroup- and sibling-mandatory-aware auto Vtq2Fast40 / Vtq3Fast RAM budget gate (Codex R3 P1-03).
struct Ds41VtqFastBudgetInput {
  uint64_t effective_avail_bytes = 0;       // Cgroup-capped available RAM (`vx::platform::ram_probe().avail`)
  uint64_t self_canon_cold_bytes = 0;       // Mandatory canonical cold arena bytes for this pool
  uint64_t other_pending_canon_bytes = 0;   // Mandatory canonical cold arena bytes for still-unallocated sibling pools
  uint64_t vtq2_fast_extra_bytes = 0;       // Extra RAM delta (Vtq2Fast40 - canonical) for this pool's VTQ_T2 cold experts
  uint64_t vtq3_fast_extra_bytes = 0;       // Extra RAM delta (Vtq3Fast - canonical) for this pool's VTQ_T3 cold experts
  bool vtq2_eligible = false;
  bool vtq3_eligible = false;
  int vtq2_env_override = -1;               // -1 = auto, 0 = force off, 1 = force on
  int vtq3_env_override = -1;               // -1 = auto, 0 = force off, 1 = force on
  uint64_t vtq2_margin_bytes = 32ULL << 30;
  uint64_t vtq3_margin_bytes = 48ULL << 30;
};

struct Ds41VtqFastDecision {
  bool use_vtq2_fast = false;
  bool use_vtq3_fast = false;
};

inline Ds41VtqFastDecision ds41_decide_vtq_fast_auto(const Ds41VtqFastBudgetInput& in) {
  Ds41VtqFastDecision out{};
  auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
  };
  const uint64_t total_mandatory = sat_add(in.self_canon_cold_bytes, in.other_pending_canon_bytes);
  uint64_t extra_committed = 0ULL;
  if (in.vtq2_eligible) {
    if (in.vtq2_env_override >= 0) {
      out.use_vtq2_fast = (in.vtq2_env_override != 0);
    } else {
      const uint64_t req = sat_add(sat_add(total_mandatory, in.vtq2_fast_extra_bytes), in.vtq2_margin_bytes);
      out.use_vtq2_fast = (in.effective_avail_bytes >= req);
    }
    if (out.use_vtq2_fast) extra_committed = sat_add(extra_committed, in.vtq2_fast_extra_bytes);
  }
  if (in.vtq3_eligible) {
    if (in.vtq3_env_override >= 0) {
      out.use_vtq3_fast = (in.vtq3_env_override != 0);
    } else {
      const uint64_t req =
          sat_add(sat_add(sat_add(total_mandatory, extra_committed), in.vtq3_fast_extra_bytes), in.vtq3_margin_bytes);
      out.use_vtq3_fast = (in.effective_avail_bytes >= req);
    }
  }
  return out;
}

// 3-state KV snapshot outcome (Codex R4 P0-02):
//   - Ok:               snapshot succeeded cleanly.
//   - FailedUnmutated:  D2H/sync failed WITHOUT mutating or resetting active GPU KV (active slot remains intact).
//   - FailedKvMutated:  pending prefill flush failed AFTER removing pending tokens / mutating or resetting GPU KV;
//                       active slot's live KV is lost and MUST be invalidated before returning.
enum class Ds41SnapshotKvStatus : uint8_t {
  Ok = 0,
  FailedUnmutated = 1,
  FailedKvMutated = 2,
};

// Atomic hardware-slot ownership transitions (Codex R3 P0-04 + Codex R4 P0-01/P0-02):
//   1. Always reject invalidated slots (`kv_invalidated == true`) and inactive slots with `pos > 0 && !has_saved_kv`.
//   2. Save the previous active slot via 3-state `Ds41SnapshotKvStatus`:
//        - `FailedUnmutated`: keep `active_hw_slot` and previous slot intact.
//        - `FailedKvMutated`: set `active_hw_slot = -1` and explicitly invalidate the previous slot.
//   3. Invalidate `active_hw_slot = -1` BEFORE mutating GPU KV / metadata / Engram.
//   4. On same-slot restore failure with `target_pos > 0` (or positive `target_pos` without backup), explicitly
//      invalidate `target_slot` so follow-up prefill/decode NEVER resumes at stale `pos` with empty GPU KV.
//   5. Publish `active_hw_slot = target_slot` ONLY AFTER restore/reset completes successfully.
enum class Ds41SlotOpFailure : uint8_t {
  None = 0,
  TargetInvalidated,
  TargetMissingSavedKv,
  SnapshotPrevUnmutated,
  SnapshotPrevMutated,
  RestoreTargetFailed,
};

template <typename SavePrevFn, typename InvalidateSlotFn, typename RestoreTargetFn, typename ResetHwFn>
inline Ds41SlotOpFailure ds41_transition_hw_slot_switch(int& active_hw_slot,
                                                        int target_slot,
                                                        bool target_kv_invalidated,
                                                        int target_pos,
                                                        bool target_has_saved,
                                                        bool prev_needs_save,
                                                        SavePrevFn&& save_prev,
                                                        InvalidateSlotFn&& invalidate_slot,
                                                        RestoreTargetFn&& restore_target,
                                                        ResetHwFn&& reset_hw) {
  if (target_kv_invalidated) return Ds41SlotOpFailure::TargetInvalidated;
  if (active_hw_slot == target_slot) return Ds41SlotOpFailure::None;
  if (target_pos > 0 && !target_has_saved) return Ds41SlotOpFailure::TargetMissingSavedKv;
  if (prev_needs_save) {
    const int prev_slot = active_hw_slot;
    const Ds41SnapshotKvStatus st = save_prev(prev_slot);
    if (st != Ds41SnapshotKvStatus::Ok) {
      if (st == Ds41SnapshotKvStatus::FailedKvMutated) {
        active_hw_slot = -1;
        invalidate_slot(prev_slot);
        return Ds41SlotOpFailure::SnapshotPrevMutated;
      }
      return Ds41SlotOpFailure::SnapshotPrevUnmutated;
    }
  }
  active_hw_slot = -1;
  if (target_has_saved) {
    if (!restore_target(target_slot)) {
      return Ds41SlotOpFailure::RestoreTargetFailed;
    }
  } else {
    reset_hw();
  }
  active_hw_slot = target_slot;
  return Ds41SlotOpFailure::None;
}

template <typename SavePrevFn, typename InvalidateSlotFn, typename RestoreSnapFn>
inline Ds41SlotOpFailure ds41_transition_hw_slot_restore_snapshot(int& active_hw_slot,
                                                                  int target_slot,
                                                                  int target_pos,
                                                                  bool target_has_saved,
                                                                  bool prev_needs_save,
                                                                  SavePrevFn&& save_prev,
                                                                  InvalidateSlotFn&& invalidate_slot,
                                                                  RestoreSnapFn&& restore_snap) {
  const bool same_slot = (active_hw_slot == target_slot);
  if (!same_slot && prev_needs_save) {
    const int prev_slot = active_hw_slot;
    const Ds41SnapshotKvStatus st = save_prev(prev_slot);
    if (st != Ds41SnapshotKvStatus::Ok) {
      if (st == Ds41SnapshotKvStatus::FailedKvMutated) {
        active_hw_slot = -1;
        invalidate_slot(prev_slot);
        return Ds41SlotOpFailure::SnapshotPrevMutated;
      }
      return Ds41SlotOpFailure::SnapshotPrevUnmutated;
    }
  }
  active_hw_slot = -1;
  if (!restore_snap()) {
    if ((same_slot && target_pos > 0) || (target_pos > 0 && !target_has_saved)) {
      invalidate_slot(target_slot);
    }
    return Ds41SlotOpFailure::RestoreTargetFailed;
  }
  active_hw_slot = target_slot;
  return Ds41SlotOpFailure::None;
}

template <typename SavePrevFn, typename InvalidateSlotFn, typename ResetHwFn, typename CaptureEmptyFn>
inline Ds41SlotOpFailure ds41_transition_hw_slot_capture_empty(int& active_hw_slot,
                                                               int target_slot,
                                                               bool prev_needs_save,
                                                               SavePrevFn&& save_prev,
                                                               InvalidateSlotFn&& invalidate_slot,
                                                               ResetHwFn&& reset_hw,
                                                               CaptureEmptyFn&& capture_empty) {
  if (prev_needs_save) {
    const int prev_slot = active_hw_slot;
    const Ds41SnapshotKvStatus st = save_prev(prev_slot);
    if (st != Ds41SnapshotKvStatus::Ok) {
      if (st == Ds41SnapshotKvStatus::FailedKvMutated) {
        active_hw_slot = -1;
        invalidate_slot(prev_slot);
        return Ds41SlotOpFailure::SnapshotPrevMutated;
      }
      return Ds41SlotOpFailure::SnapshotPrevUnmutated;
    }
  }
  active_hw_slot = -1;
  reset_hw();
  if (capture_empty() != Ds41SnapshotKvStatus::Ok) {
    return Ds41SlotOpFailure::RestoreTargetFailed;
  }
  active_hw_slot = target_slot;
  return Ds41SlotOpFailure::None;
}

}  // namespace vx::ds41
