#pragma once
// DeepSeek-V4.1-Flash (deepseek_v41) architectural constants for VoltaXceed (Volta sm_70).
// Supports both VTQ GGUF v3 (VTQ_T2..T5 + Q8_0/BF16) and unmodified HuggingFace safetensors (MXFP4 + FP8 E4M3/UE8M0)
// as well as pre-packed .vxds/.vxengram/.vxvis shards.
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#ifdef __linux__
#include <dirent.h>
#include <fstream>
#endif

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

// =================================================================================================
// Extreme Squeeze Policy Helpers (Pure C++ — shared by engine, RemoteAux, and host CTests!)
// =================================================================================================

// 1. Lossless-safe fast collective selection:
//    - P2pPull:    standard P2P pull AllReduce (used for M > 16 prefill or when VXDS_LL8=0)
//    - Ll8:        legacy 64-bit inline-flag Direct-PUSH (100% flag overhead on FP32)
//    - Ll16:       128-bit Tile-Release-Acquire FP32/FP16 Direct-PUSH using `st.global.wt.v4.u32` +
//                  `fence.acq_rel.sys` + `st.release.sys` / `ld.acquire.sys` + canonical r=0..3 FP32 sum.
//                  100% bit-exact lossless (0 ULP), enabled by default in `--mode lossless`!
//    - Ll128Bf16:  lossy BF16-compressed 128B line collective (strictly forbidden in `--mode lossless`).
enum class Ds41CollectiveMode : uint8_t {
  P2pPull = 0,
  Ll8 = 1,
  Ll16 = 2,
  Ll128Bf16 = 3,
};

inline Ds41CollectiveMode ds41_resolve_collective_mode(bool strict_lossless,
                                                       bool ll8_enabled,
                                                       bool ll16_enabled,
                                                       bool ll128_requested) {
  if (!ll8_enabled) return Ds41CollectiveMode::P2pPull;
  if (!strict_lossless && ll128_requested) return Ds41CollectiveMode::Ll128Bf16;
  if (ll16_enabled) return Ds41CollectiveMode::Ll16;
  return Ds41CollectiveMode::Ll8;
}

// 1b. PTX-Formal Dual-u64 LL16/LL128 Collective Tag & Lossless Packing Helpers (0 MEMBAR / 0 ERRBAR):
//     Bijective 16-bit non-zero sequence tag over 65,280 consecutive collectives (255 epochs x 256 slots,
//     divisible by kLl8Slots=4). Any zero-initialized peer buffer (seq16 == 0) can NEVER alias a valid flag!
inline constexpr uint32_t kDs41Ll16MaxFlag = 65280u;  // 255 * 256 (multiple of 4)

#ifdef __CUDACC__
#define VXDS_HD __host__ __device__ __forceinline__
#else
#define VXDS_HD inline
#endif

VXDS_HD uint16_t ds41_ll16_seq16(uint32_t flag_val) {
  // Valid for flag_val in [1..kDs41Ll16MaxFlag]; maps bijectively onto [0x0100..0xFFFF] (never 0).
  const uint32_t idx = (flag_val > 0u) ? ((flag_val <= kDs41Ll16MaxFlag)
                                              ? (flag_val - 1u)
                                              : ((flag_val - 1u) % kDs41Ll16MaxFlag))
                                       : 0u;
  const uint32_t ep8 = (idx >> 8) + 1u;  // 1..255
  const uint32_t lo8 = idx & 0xFFu;      // 0..255
  return static_cast<uint16_t>((ep8 << 8) | lo8);
}

// Dual-u64 6x16-bit (FP16 or BF16) packet: 96 payload bits + 2 independent 16-bit seq16 tags = 128 bits.
VXDS_HD void ds41_ll16_pack_u16x6(const uint16_t h[6], uint16_t seq16, uint64_t* lo, uint64_t* hi) {
  const uint64_t tag = static_cast<uint64_t>(seq16) << 48;
  *lo = static_cast<uint64_t>(h[0]) |
        (static_cast<uint64_t>(h[1]) << 16) |
        (static_cast<uint64_t>(h[2]) << 32) | tag;
  *hi = static_cast<uint64_t>(h[3]) |
        (static_cast<uint64_t>(h[4]) << 16) |
        (static_cast<uint64_t>(h[5]) << 32) | tag;
}

VXDS_HD void ds41_ll16_unpack_u16x6(uint64_t lo, uint64_t hi, uint16_t h[6]) {
  h[0] = static_cast<uint16_t>(lo & 0xFFFFULL);
  h[1] = static_cast<uint16_t>((lo >> 16) & 0xFFFFULL);
  h[2] = static_cast<uint16_t>((lo >> 32) & 0xFFFFULL);
  h[3] = static_cast<uint16_t>(hi & 0xFFFFULL);
  h[4] = static_cast<uint16_t>((hi >> 16) & 0xFFFFULL);
  h[5] = static_cast<uint16_t>((hi >> 32) & 0xFFFFULL);
}

// Dual-u64 3x32-bit (IEEE-754 FP32) packet: 96 payload bits + 2 independent 16-bit seq16 tags = 128 bits.
// 0-ULP bit-exact across ALL 2^96 FP32 triples (normals, subnormals, -0.0f, +/-Inf, distinct NaN payloads)!
VXDS_HD void ds41_ll16_pack_u32x3(uint32_t u0, uint32_t u1, uint32_t u2,
                                   uint16_t seq16, uint64_t* lo, uint64_t* hi) {
  const uint64_t tag = static_cast<uint64_t>(seq16) << 48;
  *lo = static_cast<uint64_t>(u0) |
        (static_cast<uint64_t>(u1 & 0xFFFFu) << 32) | tag;
  *hi = static_cast<uint64_t>(u1 >> 16) |
        (static_cast<uint64_t>(u2) << 16) | tag;
}

VXDS_HD void ds41_ll16_unpack_u32x3(uint64_t lo, uint64_t hi,
                                     uint32_t* u0, uint32_t* u1, uint32_t* u2) {
  *u0 = static_cast<uint32_t>(lo & 0xFFFFFFFFULL);
  *u1 = static_cast<uint32_t>(((lo >> 32) & 0xFFFFULL) | ((hi & 0xFFFFULL) << 16));
  *u2 = static_cast<uint32_t>((hi >> 16) & 0xFFFFFFFFULL);
}

#undef VXDS_HD

// 2. Heterogeneous RemoteAux GPU Waterfill Selector:
//    Prevents 32 GB cards (e.g. epyc2 GPU2) from absorbing 2x as many HOT remote experts per layer while
//    16 GB peer cards (GPU0/GPU1) still have free VRAM. When `layer_load != nullptr`, uses compute-weighted
//    LPT load balancing (min layer_load -> min layer_cnt -> tighter capacity on ties) so 16G+16G+32G equalize
//    both expert count and hot-token compute before spilling the coldest overflow tail onto the 32G card!
inline int ds41_select_balanced_remote_gpu(int n_gpus,
                                           const uint64_t* rem_bytes,
                                           const uint64_t* cap_bytes,
                                           const int* layer_cnt,
                                           uint64_t need_b,
                                           const double* layer_load = nullptr) {
  if (n_gpus <= 0 || !rem_bytes || !cap_bytes || !layer_cnt) return -1;
  int best_g = -1;
  double best_load = 0.0;
  int best_cnt = 0;
  double best_rem_frac = -1.0;
  for (int g = 0; g < n_gpus; ++g) {
    if (rem_bytes[g] < need_b || cap_bytes[g] == 0ULL) continue;
    const double load = (layer_load != nullptr) ? layer_load[g] : static_cast<double>(layer_cnt[g]);
    const int cnt = layer_cnt[g];
    const double rf = static_cast<double>(rem_bytes[g]) / static_cast<double>(cap_bytes[g]);
    const bool better_load = (best_g < 0) || (load + 1e-12 < best_load);
    const bool tie_load = (best_g >= 0) && (std::abs(load - best_load) <= 1e-12);
    const bool better_cnt = tie_load && (cnt < best_cnt);
    const bool tie_cnt = tie_load && (cnt == best_cnt);
    const bool better_tie = tie_cnt && ((layer_load != nullptr) ? (rf + 1e-12 < best_rem_frac)
                                                                : (rf > best_rem_frac + 1e-12));
    if (better_load || better_cnt || better_tie) {
      best_g = g;
      best_load = load;
      best_cnt = cnt;
      best_rem_frac = rf;
    }
  }
  return best_g;
}

// 3. Calibrated 4-Way Super-Chunk Prefill Cost-Equilibrium `dyn_cpu_nt` Solver:
//    Solves for `t in [4, kMaxBal]` minimizing wall = max(cpu_ms(t), remote_floor_ms, max_r gpu_ms(r, t)),
//    explicitly modeling pipelined RemoteAux X-preload + max-remote-GPU compute + FP32/FP16 return.
inline constexpr int kSuperBalMaxNt = 256;

struct Ds41SuperBalInput {
  int cur_len = 0;
  int tp_n = 4;
  bool any_remote = false;
  bool remote_strict_fp32 = true;
  double remote_preloaded_frac = 0.0;  // [0..1] fraction of X already streamed during Phase 1
  int remote_max_gpu_experts = 0;      // heaviest remote GPU expert count on this layer
  int remote_max_gpu_toks = 0;         // heaviest remote GPU token-expert pairs on this layer
  double t_hot_rank[4] = {};           // hot NVLink4 + LocalAux P2P pull floor per rank (ms)
  double cpu_bin[kSuperBalMaxNt + 2] = {};
  double gpu_bin[4][kSuperBalMaxNt + 2] = {};
};

struct Ds41SuperBalExpertCost {
  double cpu_ms = 0.0;
  double gpu_ms = 0.0;
};

// Live 9x V100 Opt265 (16K, M=2048, Pillar-2 fused VTQ HMMA) calibrated cold-expert cost model:
//   - Reference slab = 13.824 MB (`VTQ_T2` ~6.27 MB -> 0.453, `VTQ_T3` ~9.22 MB -> 0.667, `VTQ_T4/MXFP4` ~12.17 MB -> 0.880).
//   - Dual-EPYC 64-core 16-ch DDR4 NUMA-striped AVX2 (live OOB 17.32 ms/L, NT=24 8.53 ms/L):
//       fast (`Vtq2Fast40`/`Vtq3Fast`): `0.055 * slab_scale + 0.016 * nt`
//       canonical non-fast:             `0.160 * slab_scale + 0.024 * nt`
//   - NVLink4 PCIe Gen3 H2D + Pillar-2 VTQ fused HMMA (per rank; live NT=0 +16.76 ms/L -> ~0.63 ms/exp, NT=24 +0.95 ms/L):
//       `1.10 * slab_scale + 0.0020 * nt`
//   With dual-socket PCIe concurrency weight (`0.60 * sum_r gpu_cold[r]` for TP4), the efficiency crossover lands
//   squarely at `nt* ~ 20..28` (~24 for mixed VTQ_T2/T3 Opt265) while scaling cleanly across slabs & topologies.
inline Ds41SuperBalExpertCost ds41_super_bal_expert_cost(size_t exp_slab_bytes, int nt, bool has_vtq_fast,
                                                         int cc_major = 7, int cpu_threads = 64,
                                                         int cc_minor = 0, double gpu_h2d_ref = 1.10,
                                                         bool has_pinned_zc_cold = false) {
  const double slab_scale = std::max(0.40, static_cast<double>(exp_slab_bytes) / 13824000.0);
  const double ntd = static_cast<double>(std::max(0, nt));
  double cpu_base = (has_vtq_fast ? 0.055 : 0.160) * slab_scale;
  double cpu_slope = has_vtq_fast ? 0.016 : 0.024;
  double gpu_h2d = gpu_h2d_ref * slab_scale;
  double gpu_slope = 0.0020;
  if (cc_major >= 8) {
    // Ampere/Ada PCIe Gen4 (~26 GB/s H2D + 312+ TFLOPS TC), Hopper Gen5 (~55 GB/s zero-copy pinned H2D),
    // or Blackwell Gen5 (~56 GB/s H2D): scale CPU cost inversely under reduced core/cgroup quotas (<64 threads).
    const bool is_ada = (cc_major == 8 && cc_minor >= 9);
    const bool hopper_zc = has_pinned_zc_cold && (cc_major >= 9);
    const double cpu_scale =
        (cpu_threads > 0 && cpu_threads < 64) ? std::min(3.2, 64.0 / static_cast<double>(cpu_threads)) : 1.0;
    cpu_base = (has_vtq_fast ? 0.080 : 0.190) * slab_scale * cpu_scale;
    cpu_slope = (has_vtq_fast ? 0.020 : 0.028) * cpu_scale;
    gpu_h2d = (hopper_zc ? 0.26 : ((cc_major >= 12) ? 0.30 : (is_ada ? 0.24 : 0.46))) * slab_scale;
    gpu_slope = (cc_major >= 12 || hopper_zc) ? 0.0008 : 0.0010;
  }
  return {cpu_base + cpu_slope * ntd, gpu_h2d + gpu_slope * ntd};
}

// Live-calibrated NVLink4 hot-floor estimator (`Shared FFN + Hot VRAM MoE + LocalAux P2P pull`).
inline double ds41_super_bal_hot_rank_ms(int cur_len, int hot_cnt, int hot_toks, int n_local_aux_p2p_dst,
                                         int cc_major = 7) {
  const double m = static_cast<double>(std::max(0, cur_len));
  const double arch_scale = (cc_major >= 8) ? 0.55 : 1.0;
  const double sh_ffn_ms = 0.0009 * arch_scale * m;
  const double hot_vram_ms = arch_scale * (0.07 * static_cast<double>(std::max(0, hot_cnt)) +
                                           0.0042 * static_cast<double>(std::max(0, hot_toks)));
  const double laux_p2p_ms = static_cast<double>(std::max(0, n_local_aux_p2p_dst)) * (0.0018 * m);
  return sh_ffn_ms + hot_vram_ms + laux_p2p_ms;
}

inline double ds41_estimate_remote_floor_ms(const Ds41SuperBalInput& in) {
  if (!in.any_remote || in.cur_len <= 0) return 0.0;
  // Live 9x V100 RoCEv2 40GbE (~4.0 GB/s bulk): 20.97 MiB FP16 X takes ~5.3 ms (`0.0026 * M`,
  // 90% Phase-1 X-preload hides ~4.79 ms > 4.0 ms), 41.94 MiB FP32 Y takes ~10.2 ms (`0.0050 * M`),
  // and 3x V100 worker compute measures ~8.6..9.1 ms/layer (`0.10 * E + 0.0055 * T`).
  const double m = static_cast<double>(in.cur_len);
  const double preload = std::clamp(in.remote_preloaded_frac, 0.0, 1.0);
  const double x_tx_ms = (1.0 - preload) * (0.0026 * m);
  const double y_rx_ms = (in.remote_strict_fp32 ? 0.0050 : 0.0026) * m;
  const double comp_ms = (in.remote_max_gpu_experts > 0)
                             ? (0.10 * static_cast<double>(in.remote_max_gpu_experts) +
                                0.0055 * static_cast<double>(in.remote_max_gpu_toks))
                             : (0.0044 * m);
  return 0.4 + x_tx_ms + comp_ms + y_rx_ms;
}

inline int ds41_solve_super_chunk_cpu_nt(const Ds41SuperBalInput& in, double* out_wall_ms = nullptr) {
  const int tp_n = std::clamp(in.tp_n, 1, 4);
  const double remote_floor_ms = ds41_estimate_remote_floor_ms(in);
  double cpu_pref[kSuperBalMaxNt + 2] = {};
  for (int b = 1; b <= kSuperBalMaxNt; ++b) {
    cpu_pref[b] = cpu_pref[b - 1] + in.cpu_bin[b];
  }
  double gpu_suff[4][kSuperBalMaxNt + 3] = {};
  for (int r = 0; r < tp_n; ++r) {
    for (int b = kSuperBalMaxNt + 1; b >= 1; --b) {
      gpu_suff[r][b] = gpu_suff[r][b + 1] + in.gpu_bin[r][b];
    }
  }
  int best_t = 4;
  double best_wall = 1e30;
  double best_total_work = 1e30;
  double best_local_wall = 1e30;
  double best_gap = 1e30;
  for (int t = 4; t <= kSuperBalMaxNt; ++t) {
    const double c_ms = cpu_pref[t];
    double g_ms = 0.0;
    double g_cold_sum = 0.0;
    for (int r = 0; r < tp_n; ++r) {
      const double gc = gpu_suff[r][t + 1];
      g_cold_sum += gc;
      const double rg = in.t_hot_rank[r] + gc;
      if (rg > g_ms) g_ms = rg;
    }
    const double local_wall = std::max(c_ms, g_ms);
    const double wall = std::max(local_wall, remote_floor_ms);
    // When RemoteAux sets a flat `wall == remote_floor_ms` plateau, minimize dual-socket host-bus-weighted
    // local work (`c_ms + g_weight * sum_r gpu_cold[r]`, `g_weight = 0.60` for 4-GPU dual-socket PCIe concurrency,
    // `1.0` for <=2 GPUs) instead of `g_ms` alone: keeps cheap low-`nt` experts on CPU and shifts heavy `nt >= 25`
    // experts onto Pillar-2 GPU cold rather than pinning `dyn_cpu_nt` up at 64..159 against `remote_floor_ms`!
    const double g_weight = (tp_n >= 4) ? 0.60 : 1.0;
    const double total_work = c_ms + g_weight * g_cold_sum;
    const double gap = std::abs(c_ms - g_ms);
    const bool better_wall = (wall + 1e-6 < best_wall);
    const bool tie_wall = (std::abs(wall - best_wall) <= 1e-6);
    const bool better_work = tie_wall && (total_work + 1e-6 < best_total_work);
    const bool tie_work = tie_wall && (std::abs(total_work - best_total_work) <= 1e-6);
    const bool better_tie = tie_work && (local_wall + 1e-6 < best_local_wall ||
                                         (std::abs(local_wall - best_local_wall) <= 1e-6 && gap < best_gap));
    if (better_wall || better_work || better_tie) {
      best_wall = wall;
      best_total_work = total_work;
      best_local_wall = local_wall;
      best_gap = gap;
      best_t = t;
    }
  }
  if (out_wall_ms) *out_wall_ms = best_wall;
  return best_t;
}

// 4. CUDA Graph Bucket & Eligibility Invariants (Backbone + DSpark):
inline constexpr int kDs41GraphPrimaryBuckets[6] = {1, 2, 4, 8, 12, 16};

inline int ds41_graph_bucket_for_rows(int R) {
  if (R <= 0 || R > Config::kMaxSpecWindow) return 0;
  for (int b : kDs41GraphPrimaryBuckets) {
    if (R <= b) return b;
  }
  return Config::kMaxSpecWindow;
}

// Wave 6B P0-2: Two-regime fixed CUDA Graph Split-K for decode (`M <= 16`) with at most 2 graph keys
// across 0..32K context:
//   - Short context (`total_topk < 192`): cap `sk` at 1 when `base_blocks >= 32` (eliminating `attn_part_o` +
//     merge overhead on TP=1 `M>=4` and TP=2 `M>=8`) and at 2 otherwise.
//   - Long context (`total_topk >= 192`): full Volta SM fill up to `has_comp ? 8 : 4`.
inline constexpr int ds41_graph_attn_splitk(int M, int H, bool has_comp, int total_topk = 512) {
  if (M <= 0 || (H & 7) != 0) return 1;
  const int base_blocks = M * (H >> 3);
  if (base_blocks >= 160) return 1;
  if (total_topk < 192) {
    if (base_blocks >= 32) return 1;
    int sk = 160 / base_blocks;
    if (sk > 2) sk = 2;
    if (sk < 1) sk = 1;
    return sk;
  }
  int sk = 160 / base_blocks;
  const int cap = has_comp ? 8 : 4;
  if (sk > cap) sk = cap;
  if (sk < 1) sk = 1;
  return sk;
}

// Wave 6A: Bucket TreeSpark decode trees into `{1, 4, 8, 12, 16}` (opt-in via `VXDS_GRAPH_TREE_BUCKET=1`).
// Wave 6B P0-2: Default OFF (`0`) so exact `M in {1..8}` runs with zero dummy MoE/attention padding waste.
inline constexpr int ds41_graph_tree_bucket_m(int M) {
  if (M <= 1) return 1;
  if (M <= 4) return 4;
  if (M <= 8) return 8;
  if (M <= 12) return 12;
  return Config::kMaxSpecWindow;
}

inline bool ds41_graph_tree_bucket_enabled(const char* env_val) {
  if (env_val != nullptr && *env_val != '\0') return std::atoi(env_val) != 0;
  return false;
}

// Wave 6B P1-1: Effective TreeSpark draft block width `B` clamped to `min(req_b, M_budget - 1, 8, pos_rem)`.
// Eliminates unreachable rows beyond tree depth `M_budget - 1` and keeps `B <= 8` (`NP = 1` lm_head occupancy
// + VtqAct128 decode path in DSpark MoE).
inline constexpr int ds41_dspark_tree_eff_block(int req_b, int m_budget, int pos_rem) {
  if (req_b <= 0 || pos_rem <= 0) return 0;
  int eff = req_b;
  if (eff > pos_rem) eff = pos_rem;
  if (m_budget >= 2) {
    const int depth_cap = m_budget - 1;
    if (eff > depth_cap) eff = depth_cap;
  }
  if (eff > 8) eff = 8;
  return eff;
}

// Wave 6B P1-1 + Wave 6C Fix 2A: Drafter-only private FP8 `lm_head` (~632 MiB) quantized from target FP16 `lm_head`
// (or shard `head.weight` when 3-GPU sharded PP head is active) while keeping target model verification `lm_head`
// 100% untouched FP16 (`--mode lossless`).
// Auto mode enforces a ZERO-EVICT gate (`free_bytes >= min_reserve + main_stage_full_need + 660 MiB`) when unsharded
// so DSpark's private FP8 head NEVER evicts main-model experts into CPU-cold; explicit `VXDS_DSPARK_FP8_HEAD=1`
// overrides zero-evict (still requiring `min_reserve + 660 MiB`), and `sharded_pp_head_active=true` already freed
// >660 MiB on the terminal GPU so it requires only `min_reserve + 660 MiB`.
inline bool ds41_dspark_fp8_head_enabled(const char* env_val, bool has_f16_head, bool already_has_fp8,
                                         uint64_t free_bytes, uint64_t min_reserve_bytes,
                                         uint64_t main_stage_full_need_bytes = 0ULL,
                                         bool sharded_pp_head_active = false) {
  if ((!has_f16_head && !sharded_pp_head_active) || already_has_fp8) return false;
  bool explicit_on = false;
  if (env_val != nullptr && *env_val != '\0') {
    if (std::atoi(env_val) == 0) return false;
    explicit_on = true;
  }
  constexpr uint64_t kDsparkFp8HeadNeedBytes = 660ULL << 20;  // 631.9 MiB FP8 W+S + 28 MiB margin
  const uint64_t extra_main_need =
      (explicit_on || sharded_pp_head_active) ? 0ULL : main_stage_full_need_bytes;
  return free_bytes >= (min_reserve_bytes + extra_main_need + kDsparkFp8HeadNeedBytes);
}

// Wave 6B P1-2 + Wave 6C.1: Per-stage VRAM requirement & eligibility gate for opt-in `MB = 1024` Super-Batched MoE
// inside `run_pp_pipelined_prefill`. Defaults OFF (`VXDS_PP_SUPER_MB=0`) because `MB = 512` already fills Volta
// HMMA.884 tiles (`512*6/384 = 8.0` tok/expert) with half the pipeline fill/drain bubble, zero per-prefill
// `super_mb_bufs` cudaMalloc/cudaFree, and full Path B async `cand_raw` overlap on 32K Hybrid / PRE_TP2=0.
// When explicitly opted in (`VXDS_PP_SUPER_MB=1`), strictly requires `1 <= n_master_stages <= 3 && m_tot >= 16*super_mb`.
inline bool ds41_pp_super_mb_default_enabled(const char* env_val) {
  if (env_val != nullptr && *env_val != '\0') return std::atoi(env_val) != 0;
  return false;
}

inline constexpr uint64_t ds41_pp_super_mb_stage_need_bytes(int super_mb, int tp_size, bool strict_det_slots) {
  const uint64_t m = (super_mb > 0) ? static_cast<uint64_t>(super_mb) : 0ULL;
  const uint64_t tp = (tp_size > 1) ? static_cast<uint64_t>(tp_size) : 1ULL;
  // Stage super buffers (d_h4 40K + d_x 10K + d_y 20K + d_pre/post/comb/topk 4K) + x_rot_f16 growth (10K)
  const uint64_t stage_bufs = m * (84ULL << 10);
  // Compacted deterministic prefill MoE slots (`total_pairs * 5120 * 4 B`), with 16 MiB slack for TP>1 imbalance.
  const uint64_t det_slots =
      strict_det_slots
          ? ((m * static_cast<uint64_t>(Config::kNumExpertsPerTok) * static_cast<uint64_t>(Config::kDim) * 4ULL) / tp +
             ((tp > 1ULL) ? (16ULL << 20) : 0ULL))
          : 0ULL;
  return stage_bufs + det_slots + (48ULL << 20);
}

inline constexpr bool ds41_pp_super_mb_vram_eligible(uint64_t stage_free_bytes, int super_mb, int tp_size,
                                                     int m_tot, bool env_enabled, bool strict_det_slots,
                                                     int n_master_stages = 2) {
  if (!env_enabled || super_mb < 1024 || n_master_stages <= 0 || n_master_stages > 3) return false;
  if (m_tot < super_mb * 16) return false;
  return stage_free_bytes >= ds41_pp_super_mb_stage_need_bytes(super_mb, tp_size, strict_det_slots);
}

// Wave 6C Fix 1C-1: Default PP pipelined wave window (`32768`, clamped to `max_ctx`) eliminating mid-32K drain bubble.
inline constexpr int ds41_default_pp_pipe_window(int max_ctx) {
  return (max_ctx < 32768) ? max_ctx : 32768;
}

// Wave 6C Lever 3: Native Q8P block-diagonal `attn.wo_a` toggle (100% lossless on GGUF Q8_0 checkpoints; default ON).
inline bool ds41_woa_q8p_enabled(const char* env_val) {
  if (env_val != nullptr && *env_val != '\0') return std::atoi(env_val) != 0;
  return true;
}

// Wave 6C Lever 4: Multi-layer stage-level CUDA Graph toggle (`L0..7` + `L8..23` + Worker `L24..27`/`L28..31`; default ON).
inline bool ds41_stage_graph_enabled(const char* env_val) {
  if (env_val != nullptr && *env_val != '\0') return std::atoi(env_val) != 0;
  return true;
}

// Wave 6C.2: Bound multi-layer Stage CUDA Graph cache entries & enforce a live free-VRAM floor before
// capturing a new multi-layer Stage Graph (~300-650 nodes each) so Stage Graphs NEVER starve runtime
// cuBLAS / lazy CUDA 12 cubin loads / deterministic prefill scratch on 16 GiB V100s!
inline size_t ds41_stage_graph_max_entries(const char* env_val, int tp_size) {
  int def_lim = (tp_size >= 2) ? 32 : 48;
  if (env_val != nullptr && *env_val != '\0') {
    const int parsed = std::atoi(env_val);
    if (parsed > 0) def_lim = parsed;
  }
  if (def_lim < 4) def_lim = 4;
  if (def_lim > 128) def_lim = 128;
  return static_cast<size_t>(def_lim);
}

inline constexpr uint64_t ds41_stage_graph_min_free_bytes(int tp_size) {
  return (tp_size >= 4) ? (96ULL << 20) : (64ULL << 20);
}

inline constexpr bool ds41_stage_graph_capture_vram_ok(uint64_t free_bytes, int tp_size) {
  return free_bytes >= ds41_stage_graph_min_free_bytes(tp_size);
}

// Wave 6C.2: Number of contiguous `attn.wo_a` groups batched into a single Q8P->FP16 dequant launch
// inside `w_f16` scratch before dispatching standard non-overlapping per-group `cublasGemmEx`.
inline constexpr int ds41_woa_q8p_group_tile(int max_n_tile, int n_groups, int o_lora_rank) {
  if (max_n_tile <= 0 || n_groups <= 0 || o_lora_rank <= 0 || max_n_tile < o_lora_rank) return 0;
  const int fit = max_n_tile / o_lora_rank;
  return (fit < n_groups) ? fit : n_groups;
}

// Wave 6C Fix 2B: 2..4 GPU serial-PP Sharded Target FP16 `lm_head` planner (ZERO P2P, 100% bit-exact lossless!).
// Partitions `Config::kVocabSize` (129,280) into 32-row-aligned contiguous shards across serial PP stages
// (e.g., epyc2 3-GPU: 43,104 + 43,104 + 43,072 -> ~421 MiB/GPU, freeing +842 MiB on GPU 2 and cutting Worker_Head ~3x).
struct Ds41ShardedLmHeadPlan {
  bool enabled = false;
  int n_stages = 0;
  int row_begin[4] = {0, 0, 0, 0};
  int vocab_rows[4] = {0, 0, 0, 0};
};

inline Ds41ShardedLmHeadPlan ds41_plan_pp_sharded_lm_head(int n_stages,
                                                          const int* stage_layer_counts,
                                                          const uint64_t* stage_free_bytes,
                                                          uint64_t est_expert_bytes_per_layer,
                                                          uint64_t est_dense_kv_bytes_per_layer,
                                                          bool is_exact_f16_head,
                                                          bool has_dspark,
                                                          const char* env_sharded_head,
                                                          const char* env_dspark_fp8_head) {
  Ds41ShardedLmHeadPlan plan{};
  if (n_stages < 2 || n_stages > 4 || !is_exact_f16_head ||
      stage_layer_counts == nullptr || stage_free_bytes == nullptr) {
    return plan;
  }
  if (env_sharded_head != nullptr && *env_sharded_head != '\0' && std::atoi(env_sharded_head) == 0) {
    return plan;
  }
  // When DSpark is enabled, terminal stage holds only 1/S of FP16 lm_head, so DSpark requires its private FP8 head.
  // If user explicitly disabled `VXDS_DSPARK_FP8_HEAD=0`, keep unsharded FP16 lm_head on terminal so DSpark works.
  if (has_dspark && env_dspark_fp8_head != nullptr && *env_dspark_fp8_head != '\0' &&
      std::atoi(env_dspark_fp8_head) == 0) {
    return plan;
  }
  constexpr int kV = Config::kVocabSize;
  const int base_rows = (((kV + n_stages - 1) / n_stages) + 31) & ~31;
  int off = 0;
  for (int i = 0; i < n_stages; ++i) {
    const int rem = kV - off;
    const int rows = (i + 1 == n_stages) ? rem : std::min(base_rows, rem);
    if (rows <= 0 || (rows & 31) != 0) return Ds41ShardedLmHeadPlan{};
    plan.row_begin[i] = off;
    plan.vocab_rows[i] = rows;
    off += rows;
  }
  if (off != kV) return Ds41ShardedLmHeadPlan{};

  // Verify every non-terminal stage has comfortable VRAM headroom for all of its base experts + dense/KV + shard head
  // + runtime prewarm & margin so sharding NEVER evicts a single base expert on non-terminal GPUs!
  for (int i = 0; i + 1 < n_stages; ++i) {
    const uint64_t nl = (stage_layer_counts[i] > 0) ? static_cast<uint64_t>(stage_layer_counts[i]) : 0ULL;
    const uint64_t shard_w = static_cast<uint64_t>(plan.vocab_rows[i]) * static_cast<uint64_t>(Config::kDim) * sizeof(uint16_t);
    const uint64_t shard_logits = static_cast<uint64_t>(Config::kMaxSpecWindow) * static_cast<uint64_t>(plan.vocab_rows[i]) * sizeof(float);
    const uint64_t stage_need =
        nl * (est_expert_bytes_per_layer + est_dense_kv_bytes_per_layer) + (448ULL << 20);
    if (stage_free_bytes[i] < stage_need + shard_w + shard_logits) {
      return Ds41ShardedLmHeadPlan{};
    }
  }
  plan.n_stages = n_stages;
  plan.enabled = true;
  return plan;
}

// Wave 6C: Deterministic CPU merge for non-P2P sharded FP32 argmax (exact tie-break: higher value, then smaller index).
struct Ds41ShardedArgmaxPart {
  float max_val = -1e38f;
  int32_t max_idx = 0;
};

inline Ds41ShardedArgmaxPart ds41_merge_sharded_argmax_parts(const Ds41ShardedArgmaxPart* parts, int n_shards) {
  Ds41ShardedArgmaxPart best{};
  if (parts == nullptr || n_shards <= 0) return best;
  best = parts[0];
  for (int i = 1; i < n_shards; ++i) {
    if (parts[i].max_val > best.max_val ||
        (parts[i].max_val == best.max_val && parts[i].max_idx < best.max_idx)) {
      best = parts[i];
    }
  }
  return best;
}

// Wave 6A P0-1: Split post-prewarm `overlay_headroom` from `base_reserve` so HotT3/overlay upgrades never
// consume cuBLAS/CUDA Graph runtime workspace headroom while still allowing 100% base VTQ_T2 residency.
inline constexpr uint64_t ds41_compute_overlay_usable_vram(uint64_t live_free_bytes,
                                                           uint64_t overlay_headroom_bytes) {
  return (live_free_bytes > overlay_headroom_bytes) ? (live_free_bytes - overlay_headroom_bytes) : 0ULL;
}

// Wave 6A P1-2 + Wave 6B P1-1: Default S3-FIFO background promotion policy when `VXDS_S3_PROMO` env is unset.
// When popularity-sorted static VRAM coverage is already >= 82% (yielding >= 95% runtime VRAM hit rate,
// e.g. epyc2 GPU 2 with ~2,646-2,716/3,072 experts even with 632 MiB drafter-only FP8 lm_head), disable dynamic
// S3-FIFO evictions by default so decode stays 100% deterministic (`det=True`) and keeps static `d_expert_ptrs` valid.
inline constexpr bool ds41_default_s3_promo_enabled(int vram_slots, int total_experts, bool has_popularity_order) {
  if (total_experts <= 0 || vram_slots <= 0 || vram_slots >= total_experts) return false;
  if (has_popularity_order && static_cast<uint64_t>(vram_slots) * 100ULL >= static_cast<uint64_t>(total_experts) * 82ULL) {
    return false;
  }
  return true;
}

struct Ds41BackboneGraphEligibilityInput {
  bool graph_enabled = true;
  int tp_n = 4;
  bool use_ll_collective = true;
  int layer_id = 0;
  int seqlen = 1;
  int start_pos = 1;
  int comp_len = 0;
  bool has_img_mask = false;
  bool collect_imatrix = false;
  bool has_engram_on_layer = false;
  bool is_ced_active = false;
  bool skip_kv_source = false;
  bool is_profiling = false;
  bool engram_pinned_ready = false;  // Pillar 3: Phase A async H2D from pinned h_engram_pin_ -> d_eng_in
  bool is_tree = false;              // Pillar 3: Index-source tree vs linear prefill TC threshold
};

// Pillar 3: Power-of-2 bucketed grid capacity for device-arg Index-Source CUDA Graph layers (L24, L28, L32, L36).
// Returns 0 when comp_len <= 0, 255 for comp_len < 256 (scalar warp-indexer path), else next power of 2 in [256..65536].
inline constexpr int ds41_indexer_comp_cap_bucket(int comp_len) {
  if (comp_len <= 0) return 0;
  if (comp_len < 256) return 255;
  int cap = 256;
  while (cap < comp_len && cap < 65536) cap <<= 1;
  return (comp_len <= cap) ? cap : 0;
}

inline bool ds41_is_backbone_graph_eligible(const Ds41BackboneGraphEligibilityInput& in) {
  if (!in.graph_enabled || (in.tp_n != 2 && in.tp_n != 4) || !in.use_ll_collective) return false;
  if (in.seqlen < 1 || in.seqlen > Config::kMaxSpecWindow) return false;
  if (in.start_pos <= 0) return false;  // Ensures win_backup_kv / comp_kv_hist pointers are fixed non-null
  if (in.has_img_mask || in.collect_imatrix || in.is_ced_active || in.skip_kv_source || in.is_profiling) {
    return false;
  }
  // Pillar 3: Engram (L1) is graph-eligible when pinned host buffer is pre-uploaded in Phase A into static `d_eng_in`.
  if (in.has_engram_on_layer && !in.engram_pinned_ready) return false;
  // Wave 6A: KV-source layers (L2, L8, L14, L20) are now graph-eligible via `_dev` compress_r2 / copy_rows_dst_off
  // kernels (raising Pre-MoE Graph coverage to 40/40 = 100% across PreTp2 L0..7 + NVLink4 L8..23 + L24..39!).
  // Exclude linear M>=16 on index-source layers where eager uses k_csa2_indexer_score_prefill_tc_sm70,
  // or comp_len > 65536 beyond bucket cap.
  if (Config::is_index_source(in.layer_id) && in.comp_len > 0) {
    if (!in.is_tree && in.seqlen >= 16) return false;
    if (ds41_indexer_comp_cap_bucket(in.comp_len) <= 0) return false;
  }
  return true;
}

// Extreme Squeeze Wave 1 + Pillar 3: Single-source default VTQ cuBLAS crossover threshold (48 matches live Volta
// silicon optimum and keeps fused batched/single VTQ HMMA at MAX_NTILES <= 4 with regs <= 128 & 0 B spills!).
inline constexpr int kDs41DefaultVtqCublasMinNt = 48;

inline bool ds41_is_moe_vram_graph_eligible(bool graph_enabled,
                                            int tp_n,
                                            bool use_ll_collective,
                                            int seqlen,
                                            bool collect_imatrix,
                                            bool is_profiling,
                                            bool all_gpu_tables_ready,
                                            int cold_count,
                                            bool any_local_aux,
                                            bool any_remote,
                                            uint64_t current_s3_gen,
                                            uint64_t captured_s3_gen,
                                            bool has_vtq_tier = false,
                                            bool vtq_prefill_f16_enabled = true,
                                            int vtq_cublas_min_nt = kDs41DefaultVtqCublasMinNt) {
  if (!graph_enabled || (tp_n != 2 && tp_n != 4) || !use_ll_collective) return false;
  if (seqlen < 1 || seqlen > Config::kMaxSpecWindow) return false;
  if (collect_imatrix || is_profiling || !all_gpu_tables_ready) return false;
  if (cold_count != 0 || any_local_aux || any_remote) return false;
  // P0-7: When VTQ FP16 prefill is enabled and seqlen > 8, eager GpuExpertPool selects FP16 vs VtqAct128
  // per expert using actual sb.max_m (<=8 -> VtqAct128, >8 -> FP16), whereas GPU task-builder passes seqlen.
  // Exclude seqlen > 8 VTQ layers from Zero-Cold graph so Graph ON and Graph OFF compute identical precision.
  if (has_vtq_tier && vtq_prefill_f16_enabled && seqlen > 8) return false;
  // Codex R3 P0-3: If VXDS_VTQ_CUBLAS_MIN_NT is lowered to <= seqlen, eager GpuExpertPool routes experts with
  // nt >= vtq_cublas_min_nt to the single-expert / cuBLAS path while Zero-Cold Graph uses batched HMMA.
  // Exclude those VTQ shapes from Zero-Cold Graph so Graph ON and Graph OFF remain 100% bit-identical!
  if (has_vtq_tier && vtq_cublas_min_nt > 0 && seqlen >= vtq_cublas_min_nt) return false;
  return (captured_s3_gen == 0ULL) || (current_s3_gen == captured_s3_gen);
}

// P0-4: Monotonic combined scratch-allocation generation across 4 TP ranks (invalidates captured graphs on realloc).
inline uint64_t ds41_combine_ranks_scratch_gen(const uint64_t q8_gen[4], const uint64_t vtq_gen[4]) {
  uint64_t h = 0x517cc1b727220a95ULL;
  for (int r = 0; r < 4; ++r) {
    h = (h * 1315423911ULL) ^ (q8_gen[r] + 0x9e3779b97f4a7c15ULL);
    h = (h * 1315423911ULL) ^ (vtq_gen[r] + 0xbf58476d1ce4e5b9ULL);
  }
  return (h == 0ULL) ? 1ULL : h;
}

inline bool ds41_graph_needs_scratch_invalidation(uint64_t captured_scratch_gen, uint64_t current_scratch_gen) {
  return (captured_scratch_gen == 0ULL) || (captured_scratch_gen != current_scratch_gen);
}

// P0-8: Two-phase rank error barrier (all ranks MUST prepare/launch cleanly before collectives or state commits).
inline bool ds41_all_ranks_ok(const int rank_codes[4], int n_ranks, int* first_fail_rank = nullptr) {
  const int n = std::clamp(n_ranks, 1, 4);
  for (int r = 0; r < n; ++r) {
    if (rank_codes[r] != 0) {
      if (first_fail_rank) *first_fail_rank = r;
      return false;
    }
  }
  if (first_fail_rank) *first_fail_rank = -1;
  return true;
}

// Codex R2 P0-A: Canonical VTQ W2 Split-K4 predicate shared by BOTH eager GpuExpertPool AND Zero-Cold Graph.
// When `layer_M > 0` (known layer token count B/M), selection depends ONLY on `(layer_M <= 2, max_n_tok <= 2, nb_dn >= 4)`
// — independent of per-rank padded vs actual `n_tasks` — so Graph ON (n_tasks=B*K) and Graph OFF (per-rank sb.cnt)
// ALWAYS execute the exact same W2 accumulation kernel for every routing (including M=1,2 uneven 2/2/1/1 and M=3..8)!
inline bool ds41_vtq_w2_use_split_k(int n_tasks, int max_n_tok, int nb_dn, int layer_M = 0) {
  if (nb_dn < 4 || max_n_tok > 2) return false;
  if (layer_M > 0) return (layer_M <= 2);
  return (n_tasks <= 4);
}

// Codex R2 P0-B + Codex R3 P0-1/P0-2: Single-atomic 64-bit generation-based collective launch gate in
// host-mapped pinned memory (`lo32 = commit_gen`, `hi32 = abort_gen`).
// Packing `(abort_gen, commit_gen)` into ONE 64-bit word guarantees GPU `ld.acquire.sys.global.u64` ALWAYS
// observes a consistent snapshot — eliminating torn-read races where pipelined `gen=1` could observe
// `commit_gen=0` before `abort_gen=2`. Host always preserves `commit_gen` when raising `abort_gen`!
struct alignas(64) Ds41CollLaunchGate {
  uint64_t state = 0ULL;  // lo32 = commit_gen, hi32 = abort_gen
  uint64_t pad[7] = {};
};
static_assert(sizeof(Ds41CollLaunchGate) == 64, "Ds41CollLaunchGate must occupy one cache line");

inline constexpr uint64_t ds41_coll_gate_pack(uint32_t commit_gen, uint32_t abort_gen) {
  return static_cast<uint64_t>(commit_gen) | (static_cast<uint64_t>(abort_gen) << 32);
}
inline constexpr uint32_t ds41_coll_gate_commit_of(uint64_t packed_state) {
  return static_cast<uint32_t>(packed_state & 0xFFFFFFFFULL);
}
inline constexpr uint32_t ds41_coll_gate_abort_of(uint64_t packed_state) {
  return static_cast<uint32_t>(packed_state >> 32);
}

enum class Ds41CollGateState : uint8_t {
  Pending = 0,
  Committed = 1,
  Aborted = 2,
  TimeoutTrap = 3,
};

inline Ds41CollGateState ds41_coll_gate_eval(uint64_t packed_state, uint32_t my_gen) {
  if (my_gen == 0u) return Ds41CollGateState::Committed;
  const uint32_t commit_gen = ds41_coll_gate_commit_of(packed_state);
  const uint32_t abort_gen = ds41_coll_gate_abort_of(packed_state);
  // Checked from ONE atomic 64-bit snapshot: an already-committed gen (commit_gen >= my_gen) can NEVER be aborted!
  if (static_cast<int32_t>(commit_gen - my_gen) >= 0) return Ds41CollGateState::Committed;
  if (static_cast<int32_t>(abort_gen - my_gen) >= 0) return Ds41CollGateState::Aborted;
  return Ds41CollGateState::Pending;
}

inline Ds41CollGateState ds41_coll_gate_eval_wait(uint64_t packed_state, uint32_t my_gen, bool timed_out) {
  const Ds41CollGateState st = ds41_coll_gate_eval(packed_state, my_gen);
  if (st == Ds41CollGateState::Pending && timed_out) return Ds41CollGateState::TimeoutTrap;
  return st;
}

inline uint64_t ds41_coll_gate_load_relaxed(const uint64_t* src) {
  if (!src) return 0ULL;
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_load_n(src, __ATOMIC_RELAXED);
#else
  return *reinterpret_cast<const volatile uint64_t*>(src);
#endif
}

inline void ds41_coll_gate_store_release(uint64_t* dst, uint64_t val) {
  if (!dst) return;
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(dst, val, __ATOMIC_RELEASE);
#else
  std::atomic_thread_fence(std::memory_order_release);
  *reinterpret_cast<volatile uint64_t*>(dst) = val;
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void ds41_coll_gate_raise_abort(Ds41CollLaunchGate* gate, uint32_t abort_gen) {
  if (!gate || abort_gen == 0u) return;
  const uint64_t cur = ds41_coll_gate_load_relaxed(&gate->state);
  const uint32_t cur_commit = ds41_coll_gate_commit_of(cur);
  const uint32_t cur_abort = ds41_coll_gate_abort_of(cur);
  const uint32_t new_abort = (static_cast<int32_t>(abort_gen - cur_abort) > 0) ? abort_gen : cur_abort;
  ds41_coll_gate_store_release(&gate->state, ds41_coll_gate_pack(cur_commit, new_abort));
}

inline bool ds41_coll_gate_resolve_launch(Ds41CollLaunchGate* gate, uint32_t launch_gen,
                                          const int launch_codes[4], int n_ranks,
                                          int* out_first_fail_rank = nullptr) {
  const bool ok = ds41_all_ranks_ok(launch_codes, n_ranks, out_first_fail_rank);
  if (gate != nullptr && launch_gen != 0u) {
    const uint64_t cur = ds41_coll_gate_load_relaxed(&gate->state);
    const uint32_t cur_commit = ds41_coll_gate_commit_of(cur);
    const uint32_t cur_abort = ds41_coll_gate_abort_of(cur);
    if (ok) {
      const uint32_t new_commit = (static_cast<int32_t>(launch_gen - cur_commit) > 0) ? launch_gen : cur_commit;
      ds41_coll_gate_store_release(&gate->state, ds41_coll_gate_pack(new_commit, cur_abort));
    } else {
      const uint32_t new_abort = (static_cast<int32_t>(launch_gen - cur_abort) > 0) ? launch_gen : cur_abort;
      ds41_coll_gate_store_release(&gate->state, ds41_coll_gate_pack(cur_commit, new_abort));
    }
  }
  return ok;
}

// Codex R4 P1-1: Classify DSpark failure phases so callers accurately track KV mutation & pipeline poisoning:
//   None          - no failure (or cleanly recovered)
//   PreLaunch     - failed before any KV-mutating GPU kernel launched (KV untouched unless sticky CUDA fault)
//   PartialLaunch - partial TP4 rank launch failure (collective gate aborted; dedicated recovery drains & resets KV)
//   AsyncExec     - failed during/after GPU launch or stream sync (e.g., gate watchdog trap / illegal instruction /
//                   launch failure); MTP KV may already be mutated AND unrecoverable CUDA errors poison pipeline!
enum class DsparkFailKind : uint8_t {
  None = 0,
  PreLaunch = 1,
  PartialLaunch = 2,
  AsyncExec = 3,
};

struct DsparkFailureState {
  DsparkFailKind kind = DsparkFailKind::None;
  bool kv_possibly_mutated = false;
  bool unrecoverable = false;
  int cuda_err = 0;
};

inline constexpr bool ds41_cuda_error_is_unrecoverable(int cuda_err_code) {
  // Codex R5 P1-1: Official CUDA 12.9 Runtime API sticky device/context fault codes:
  //   700=cudaErrorIllegalAddress, 702=cudaErrorLaunchTimeout, 710=cudaErrorAssert,
  //   714=cudaErrorHardwareStackError, 715=cudaErrorIllegalInstruction (gate watchdog trap!),
  //   716=cudaErrorMisalignedAddress, 717=cudaErrorInvalidAddressSpace,
  //   718=cudaErrorInvalidPc, 719=cudaErrorLaunchFailure, 999=cudaErrorUnknown.
  // Note: 712 is cudaErrorHostMemoryAlreadyRegistered (host pin state, NOT a sticky device fault).
  return cuda_err_code == 700 || cuda_err_code == 702 || cuda_err_code == 710 ||
         cuda_err_code == 714 || cuda_err_code == 715 || cuda_err_code == 716 ||
         cuda_err_code == 717 || cuda_err_code == 718 || cuda_err_code == 719 ||
         cuda_err_code == 999;
}

inline constexpr DsparkFailureState ds41_classify_dspark_failure(DsparkFailKind kind,
                                                                 bool kv_launched,
                                                                 int cuda_err_code) {
  DsparkFailureState st{};
  st.kind = kind;
  st.cuda_err = cuda_err_code;
  st.unrecoverable = (kind != DsparkFailKind::None) && ds41_cuda_error_is_unrecoverable(cuda_err_code);
  st.kv_possibly_mutated = (kind == DsparkFailKind::PartialLaunch) ||
                           (kind == DsparkFailKind::AsyncExec && kv_launched) ||
                           st.unrecoverable;
  return st;
}

// Codex R5 P1-3: Recovery state invariant — failure/abort flags MUST stay armed until EVERY stream drain,
// async KV zeroing on consumer streams, and post-zeroing stream synchronization returns cudaSuccess.
inline constexpr bool ds41_recovery_should_clear_failure(bool already_unrecoverable,
                                                         bool all_streams_drained,
                                                         bool all_kv_zeroed_and_synced) {
  return (!already_unrecoverable) && all_streams_drained && all_kv_zeroed_and_synced;
}

// Codex R5 P0-2 / R6 P0-2: Pure-host VTQ FP16 rotated-activation path predicate & strict OOM guard.
// When `strict_lossless` is active and FP16 rotated activations are selected (`want_f16 == true`),
// an OOM allocating `x_rot_f16`/`mid_rot_f16` MUST fail instead of silently degrading to VtqAct128!
inline constexpr bool ds41_vtq_single_uses_f16(bool vtq_prefill_f16, int layer_M, int n_tok) {
  return vtq_prefill_f16 && (layer_M >= 8) && (n_tok >= 4);
}
inline constexpr bool ds41_vtq_batched_uses_f16(bool vtq_prefill_f16, int layer_M, int max_n_tok) {
  return vtq_prefill_f16 && (layer_M >= 8) &&
         (max_n_tok > 8 || (max_n_tok >= 2 && layer_M >= 32));
}
inline constexpr bool ds41_vtq_f16_scratch_fallback_allowed(bool strict_lossless,
                                                            bool want_f16,
                                                            bool f16_scratch_ok) {
  if (!want_f16 || f16_scratch_ok) return true;
  return !strict_lossless;
}

// Codex R7 P1-2: Exact check of whether ANY scheduled VTQ expert on a GPU actually selects FP16
// rotated activations. Shared between prequant and every batched/single/cold dispatcher so prequant
// NEVER allocates (or strictly aborts on) `x_rot_f16` when all scheduled experts use `VtqAct128`.
inline constexpr bool ds41_vtq_plan_requires_f16_scratch(bool vtq_prefill_f16,
                                                         int layer_M,
                                                         int max_batched_max_m,
                                                         int max_single_or_cold_nt) {
  if (!vtq_prefill_f16 || layer_M < 8) return false;
  const bool batched_need = (max_batched_max_m > 0) &&
                            ds41_vtq_batched_uses_f16(vtq_prefill_f16, layer_M, max_batched_max_m);
  const bool single_need = (max_single_or_cold_nt > 0) &&
                           ds41_vtq_single_uses_f16(vtq_prefill_f16, layer_M, max_single_or_cold_nt);
  return batched_need || single_need;
}

// Codex R6 P1-1: Context-limit draft eligibility check shared between callers and early-return tests.
inline constexpr bool ds41_dspark_can_draft_at_pos(int last_pos, int pos_limit, bool tree_mode) {
  if (last_pos < 0 || pos_limit <= 0) return false;
  return tree_mode ? ((last_pos + 2) < pos_limit) : ((last_pos + 1) < pos_limit);
}

// Codex R6 P1-2: Pre-existing CUDA error triage before reset_kv() launches cudaMemsetAsync().
// Sticky device faults (e.g. 715 IllegalInstruction) remain fatal; recoverable errors (e.g. 2 OOM, 712)
// are drained BEFORE cudaMemsetAsync so clean KV zeroing + sync does not falsely poison the pipeline.
inline constexpr bool ds41_reset_kv_preexisting_err_is_fatal(int prev_cuda_err) {
  return (prev_cuda_err != 0) && ds41_cuda_error_is_unrecoverable(prev_cuda_err);
}

// Codex R7 P1-1: RemoteAux worker error triage — recoverable errors (e.g. OOM=2) with clean stream
// drain + cudaGetLastError() clear allow the session to serve subsequent RPCs; sticky device faults
// (700/714/715/717/719/...) or stream-drain failure poison & close the session immediately.
inline constexpr bool ds41_aux_worker_err_poisons_session(int cuda_err_code, bool drain_ok) {
  return (!drain_ok) || ds41_reset_kv_preexisting_err_is_fatal(cuda_err_code);
}

// Codex R8 P0-1: Under an active uncommitted TP4 collective launch gate, NEITHER cudaDeviceSynchronize()
// NOR cudaMalloc() may run on that device (either can deadlock against the spinning gated collective!).
inline constexpr bool ds41_scratch_alloc_allowed(bool need_alloc_or_grow, bool coll_gate_active) {
  return !(need_alloc_or_grow && coll_gate_active);
}

// Codex R9 P0-2: Under an active uncommitted TP4 collective launch gate, cuBLAS MUST NEVER call
// cublasCreate(), cublasDestroy(), cudaMalloc(), or cudaEventCreate() (all may synchronize/deadlock!).
inline constexpr bool ds41_cublas_alloc_allowed(bool need_init_or_alloc, bool coll_gate_active) {
  return !(need_init_or_alloc && coll_gate_active);
}

// Codex R10 P1-3 + R11 P1-1: Exact per-layer, per-stream cuBLAS pre-warming plan matching exact kernel thresholds:
//   - F32 compressor linear: compress_ratio > 0 && is_kv_source && !skip_kv_source && M >= 8
//   - MoE router SGEMM:      rank_runs_router && M >= 16 && n_routed_experts in (0, 384]
//   - FP8 linear:            per-stream (main vs aux when use_dual_qkv) && M > 16
//   - Q8P linear:            per-stream (main vs aux when use_dual_qkv) && M >= 64
//   - Blockdiag WOA:         M >= 64 on main stream (no weight scratch)
// Avoids wasting VRAM on unused streams (e.g. L0 M=9 = 0 bytes; dual-QKV M=32 with FP8 aux wkv & Q8P main = aux ONLY!).
struct Ds41CublasPrewarmPlan {
  bool need_stream = false;
  bool need_stream_w_scratch = false;
  bool need_aux_stream = false;
  bool need_aux_w_scratch = false;
  bool router_may_use_cublas = false;
  bool f32_comp_may_use_cublas = false;
  bool main_dense_may_use_cublas = false;
  bool aux_dense_may_use_cublas = false;
};

inline constexpr Ds41CublasPrewarmPlan ds41_layer_needs_cublas_prewarm(
    int M,
    int compress_ratio,
    bool is_kv_source,
    bool skip_kv_source,
    bool use_dual_qkv,
    bool main_has_fp8_linear,
    bool main_has_q8p_linear,
    bool aux_has_fp8_linear,
    bool aux_has_q8p_linear,
    int n_routed_experts,
    bool rank_runs_router) {
  Ds41CublasPrewarmPlan p{};
  if (M <= 0) return p;
  if (compress_ratio > 0 && is_kv_source && !skip_kv_source && M >= 8) {
    p.f32_comp_may_use_cublas = true;
    if (use_dual_qkv) {
      p.need_aux_stream = true;
      p.need_aux_w_scratch = true;
    } else {
      p.need_stream = true;
      p.need_stream_w_scratch = true;
    }
  }
  if (rank_runs_router && M >= 16 && n_routed_experts > 0 && n_routed_experts <= 384) {
    p.router_may_use_cublas = true;
    p.need_aux_stream = true;
    p.need_aux_w_scratch = true;
  }
  // Codex R11 P1-1: Split FP8 (M > 16) and Q8P (M >= 64) per stream!
  // When use_dual_qkv == false, aux projections run on main stream so union onto main stream only.
  const bool eff_main_fp8 = main_has_fp8_linear || (!use_dual_qkv && aux_has_fp8_linear);
  const bool eff_main_q8p = main_has_q8p_linear || (!use_dual_qkv && aux_has_q8p_linear);
  const bool eff_aux_fp8 = use_dual_qkv && aux_has_fp8_linear;
  const bool eff_aux_q8p = use_dual_qkv && aux_has_q8p_linear;
  if ((eff_main_fp8 && M > 16) || (eff_main_q8p && M >= 64)) {
    p.need_stream = true;
    p.need_stream_w_scratch = true;
    p.main_dense_may_use_cublas = true;
  }
  if ((eff_aux_fp8 && M > 16) || (eff_aux_q8p && M >= 64)) {
    p.need_aux_stream = true;
    p.need_aux_w_scratch = true;
    p.aux_dense_may_use_cublas = true;
  }
  if (M >= 64) {
    p.need_stream = true;
    p.main_dense_may_use_cublas = true;
  }
  return p;
}

// Codex R10 P0-1: All-rank cuBLAS consensus for TP4 router, F32 compressor, & dense linears so all 4 ranks
// ALWAYS select the exact same GEMM implementation (zero cross-rank Top-6 routing or KV divergence!).
// Under strict_lossless, if libcublas is available (or some ranks succeeded) and any rank's pre-warm
// failed (e.g. OOM), fail cleanly before opening any gate rather than silently degrading implementation.
struct Ds41CublasConsensus {
  bool ok = true;
  bool allow_cublas = false;
};

inline constexpr Ds41CublasConsensus ds41_resolve_tp4_cublas_consensus(
    bool op_may_use_cublas,
    bool strict_lossless,
    bool cublas_available,
    const bool* rank_cublas_ok,
    int n_ranks) {
  Ds41CublasConsensus out{};
  if (!op_may_use_cublas || n_ranks <= 0) {
    out.ok = true;
    out.allow_cublas = false;
    return out;
  }
  bool all_ok = true;
  bool any_ok = false;
  for (int r = 0; r < n_ranks; ++r) {
    all_ok = all_ok && rank_cublas_ok[r];
    any_ok = any_ok || rank_cublas_ok[r];
  }
  if (all_ok) {
    out.ok = true;
    out.allow_cublas = true;
    return out;
  }
  if (strict_lossless && (cublas_available || any_ok)) {
    out.ok = false;
    out.allow_cublas = false;
    return out;
  }
  out.ok = true;
  out.allow_cublas = false;
  return out;
}

// Codex R11 P0-1: Runtime GEMM failure consensus when an agreed TP4 cuBLAS call returns rc != 0 on >=1 rank!
// Prevents silent per-rank fallback to custom kernels (and discards mixed-path CUDA Graph captures).
enum class Ds41CublasRuntimeAction : uint8_t {
  Proceed = 0,         // All ranks succeeded
  RetryAllNative = 1,  // Non-strict: >=1 rank failed -> re-run ALL ranks identically with allow_cublas=false
  FailStrict = 2,      // strict_lossless: >=1 rank failed -> fail explicitly (never mix SGEMM + custom kernel!)
};

inline constexpr Ds41CublasRuntimeAction ds41_resolve_tp4_cublas_runtime_failure(
    const bool* rank_failed, int n_ranks, bool strict_lossless) {
  bool any_fail = false;
  for (int r = 0; r < n_ranks; ++r) {
    if (rank_failed && rank_failed[r]) any_fail = true;
  }
  if (!any_fail) return Ds41CublasRuntimeAction::Proceed;
  return strict_lossless ? Ds41CublasRuntimeAction::FailStrict
                         : Ds41CublasRuntimeAction::RetryAllNative;
}

// Codex R9 P0-3: Exact CSA2 attention total_topk shared between pre-step Split-K scratch reservation,
// graph eligibility keys, and do_attn() so profiling ON/OFF ALWAYS reserve identical Split-K rows!
inline constexpr int ds41_compute_exact_attn_total_topk(int compress_ratio,
                                                        bool is_index_source,
                                                        int win_cols,
                                                        int comp_len,
                                                        int active_topk_k,
                                                        int index_topk_cap) {
  if (compress_ratio <= 0 || comp_len <= 0) return win_cols;
  const int eff_topk_k = is_index_source
                             ? ((comp_len < index_topk_cap) ? comp_len : index_topk_cap)
                             : active_topk_k;
  return (eff_topk_k > 0) ? (win_cols + eff_topk_k) : win_cols;
}

// Codex R9 P1-3: Only pre-reserve worst-case seqlen-based VTQ/Q8 MoE scratch before an uncommitted TP4
// collective gate when the gate-internal `all_vram_gpu` MoE path will actually execute!
// General GpuExpertPool (e.g. VXDS_ALL_VRAM_GPU=0 or ep_aux_mode) runs AFTER the AR1 gate commits and
// uses exact per-expert `ds41_vtq_plan_requires_f16_scratch(...)` without over-allocating FP16 scratch.
inline constexpr bool ds41_tp4_needs_gated_all_vram_moe_prealloc(bool all_vram_gpu) {
  return all_vram_gpu;
}

// Codex R8 P1-1: Severity-preserving CUDA error combiner for multi-GPU / preload-DMA drain & teardown.
// Ranking: sticky/unrecoverable fault (700/714/715/717/719/999) > recoverable non-zero error > cudaSuccess (0).
inline constexpr int ds41_merge_most_severe_cuda_err(int current_err, int new_err) {
  if (new_err == 0) return current_err;
  if (current_err == 0) return new_err;
  if (!ds41_reset_kv_preexisting_err_is_fatal(current_err) &&
      ds41_reset_kv_preexisting_err_is_fatal(new_err)) {
    return new_err;
  }
  return current_err;
}

inline constexpr uint64_t kDs41EngramAutoSsdRamThresholdBytes = 192ULL << 30;

// Pure-host Engram IO mode selector shared by EngramHostRuntime and unit tests:
// Honors explicit env overrides (`ssd`/`pread`/`uring`/`io_uring`/`direct`/`1` vs `ram`/`mmap`/`0`),
// and otherwise uses a 192 GiB threshold so 256 GB physical-RAM servers (whose Linux `sysconf(_SC_PHYS_PAGES)`
// reports ~250..255 GiB usable pages after BIOS/ACPI/kernel holes) ALWAYS stay in fast DDR4 mmap RAM mode
// instead of calling `MADV_DONTNEED` + random SATA SSD I/O!
inline bool ds41_engram_should_use_ssd_mode(bool has_valid_fds,
                                            const char* env_mode,
                                            uint64_t host_ram_bytes) {
  if (!has_valid_fds) return false;
  if (env_mode != nullptr && *env_mode != '\0') {
    if (std::strcmp(env_mode, "ssd") == 0 || std::strcmp(env_mode, "pread") == 0 ||
        std::strcmp(env_mode, "uring") == 0 || std::strcmp(env_mode, "io_uring") == 0 ||
        std::strcmp(env_mode, "direct") == 0 || std::strcmp(env_mode, "1") == 0) {
      return true;
    }
    if (std::strcmp(env_mode, "ram") == 0 || std::strcmp(env_mode, "mmap") == 0 ||
        std::strcmp(env_mode, "0") == 0) {
      return false;
    }
  }
  return host_ram_bytes < kDs41EngramAutoSsdRamThresholdBytes;
}

// 5. Strict-Lossless Adaptive TreeSpark Draft Budget (`VXDS_ADAPTIVE_TREE=1` default ON):
//    Shrinks draft tree size M on low-acceptance Prose (E[tau] ~ 3.2..3.7 -> M=6) to reduce unique cold
//    expert misses & Markov sweeps per step while keeping high-acceptance Code/Structured at full base_max_m!
//    Target verification remains 100% exact & strictly lossless!
inline int ds41_adaptive_tree_max_m(int base_max_m,
                                    double acc_ema,
                                    uint64_t decode_steps,
                                    bool adaptive_enabled,
                                    bool explicit_override) {
  const int base_clamped = std::clamp(base_max_m, 4, Config::kMaxSpecWindow);
  if (!adaptive_enabled || explicit_override || decode_steps < 4ULL || base_clamped <= 5) {
    return base_clamped;
  }
  if (acc_ema < 2.6) return std::min(base_clamped, 5);
  if (acc_ema < 3.8) return std::min(base_clamped, 6);
  if (acc_ema < 4.4) return std::min(base_clamped, 7);
  return base_clamped;
}

// 6. Zero-Overhead Microsecond Per-Phase Profiler (`VXDS_PROFILE=1`):
//    When VXDS_PROFILE is unset or 0, `vxds_profile_enabled()` caches `false` -> zero overhead!
inline bool vxds_profile_enabled() {
  static const bool kEnabled = []() {
    if (const auto b = parse_env_bool("VXDS_PROFILE"); b.has_value()) return *b;
    return false;
  }();
  return kEnabled;
}

struct Ds41PhaseCounters {
  uint64_t steps = 0;
  uint64_t layers = 0;
  uint64_t tokens = 0;
  uint64_t accepted_tokens = 0;
  uint64_t vram_hits = 0;
  uint64_t total_lookups = 0;
  uint64_t graph_hits = 0;
  uint64_t graph_misses = 0;
  uint64_t worker_graph_hits = 0;
  uint64_t worker_graph_misses = 0;

  double csa2_attn_us = 0.0;
  double dense_mhc_us = 0.0;
  double nvlink_ar_us = 0.0;
  double vram_moe_us = 0.0;
  double local_aux_p2p_us = 0.0;
  double remote_aux_rdma_send_us = 0.0;
  double remote_aux_rdma_wait_us = 0.0;
  double remote_aux_worker_us = 0.0;
  double worker_head_us = 0.0;
  double cpu_cold_avx2_us = 0.0;
  double engram_us = 0.0;
  double dspark_treespark_us = 0.0;
  double host_launch_sync_us = 0.0;
  double wall_us = 0.0;

  double vram_hit_rate_pct() const {
    return (total_lookups > 0ULL)
               ? (100.0 * static_cast<double>(vram_hits) / static_cast<double>(total_lookups))
               : 0.0;
  }
};

struct Ds41MicroProfiler {
  bool enabled = false;
  Ds41PhaseCounters decode;
  Ds41PhaseCounters prefill;

  void reset(bool en) {
    enabled = en;
    decode = Ds41PhaseCounters{};
    prefill = Ds41PhaseCounters{};
  }

  static std::string format_bucket(const char* tag, const Ds41PhaseCounters& c) {
    if (c.steps == 0ULL && c.layers == 0ULL) return {};
    const double div = (c.steps > 0ULL) ? static_cast<double>(c.steps) : 1.0;
    const double accounted = c.csa2_attn_us + c.dense_mhc_us + c.nvlink_ar_us + c.vram_moe_us +
                             c.local_aux_p2p_us + c.remote_aux_rdma_send_us + c.remote_aux_rdma_wait_us +
                             c.worker_head_us + c.cpu_cold_avx2_us + c.engram_us +
                             c.dspark_treespark_us + c.host_launch_sync_us;
    const double denom_pct = std::max(1.0, (c.wall_us > accounted) ? c.wall_us : accounted);
    char wgraph_buf[64] = {};
    if (c.worker_graph_hits + c.worker_graph_misses > 0ULL) {
      std::snprintf(wgraph_buf, sizeof(wgraph_buf), " worker_graph=%llu/%llu",
                    static_cast<unsigned long long>(c.worker_graph_hits),
                    static_cast<unsigned long long>(c.worker_graph_hits + c.worker_graph_misses));
    }
    char buf[2048];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "[VXDS_PROFILE][%s] steps=%llu layers=%llu toks=%llu acc=%llu graph=%llu/%llu%s VRAM_Hit_Rate=%.2f%% (%llu/%llu)\n"
        "  per-step avg (us) | total (ms) | share:\n"
        "    CSA2_Attn=%8.1f us (%7.2f ms, %4.1f%%) | Dense_mHC=%8.1f us (%7.2f ms, %4.1f%%) | NVLink_AR=%8.1f us (%7.2f ms, %4.1f%%)\n"
        "    VRAM_MoE =%8.1f us (%7.2f ms, %4.1f%%) | LocalAux_P2P=%7.1f us (%7.2f ms, %4.1f%%) | CPU_Cold_AVX2=%8.1f us (%7.2f ms, %4.1f%%)\n"
        "    RemoteAux_RDMA_Send=%7.1f us (%6.2f ms) | RemoteAux_RDMA_Wait=%8.1f us (%7.2f ms, %4.1f%%) | RemoteAux_Worker=%8.1f us (%7.2f ms)\n"
        "    Worker_Head=%7.1f us (%6.2f ms, %4.1f%%) | Engram=%7.1f us (%6.2f ms, %4.1f%%) | DSpark_TreeSpark=%8.1f us (%7.2f ms, %4.1f%%) | Host_Launch_Sync=%8.1f us (%7.2f ms, %4.1f%%)\n",
        tag,
        static_cast<unsigned long long>(c.steps),
        static_cast<unsigned long long>(c.layers),
        static_cast<unsigned long long>(c.tokens),
        static_cast<unsigned long long>(c.accepted_tokens),
        static_cast<unsigned long long>(c.graph_hits),
        static_cast<unsigned long long>(c.graph_hits + c.graph_misses),
        wgraph_buf,
        c.vram_hit_rate_pct(),
        static_cast<unsigned long long>(c.vram_hits),
        static_cast<unsigned long long>(c.total_lookups),
        c.csa2_attn_us / div, c.csa2_attn_us * 1e-3, 100.0 * c.csa2_attn_us / denom_pct,
        c.dense_mhc_us / div, c.dense_mhc_us * 1e-3, 100.0 * c.dense_mhc_us / denom_pct,
        c.nvlink_ar_us / div, c.nvlink_ar_us * 1e-3, 100.0 * c.nvlink_ar_us / denom_pct,
        c.vram_moe_us / div, c.vram_moe_us * 1e-3, 100.0 * c.vram_moe_us / denom_pct,
        c.local_aux_p2p_us / div, c.local_aux_p2p_us * 1e-3, 100.0 * c.local_aux_p2p_us / denom_pct,
        c.cpu_cold_avx2_us / div, c.cpu_cold_avx2_us * 1e-3, 100.0 * c.cpu_cold_avx2_us / denom_pct,
        c.remote_aux_rdma_send_us / div, c.remote_aux_rdma_send_us * 1e-3,
        c.remote_aux_rdma_wait_us / div, c.remote_aux_rdma_wait_us * 1e-3, 100.0 * c.remote_aux_rdma_wait_us / denom_pct,
        c.remote_aux_worker_us / div, c.remote_aux_worker_us * 1e-3,
        c.worker_head_us / div, c.worker_head_us * 1e-3, 100.0 * c.worker_head_us / denom_pct,
        c.engram_us / div, c.engram_us * 1e-3, 100.0 * c.engram_us / denom_pct,
        c.dspark_treespark_us / div, c.dspark_treespark_us * 1e-3, 100.0 * c.dspark_treespark_us / denom_pct,
        c.host_launch_sync_us / div, c.host_launch_sync_us * 1e-3, 100.0 * c.host_launch_sync_us / denom_pct);
    return (n > 0) ? std::string(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1)))) : std::string{};
  }

  std::string format_report() const {
    if (!enabled) return {};
    std::string out;
    out += format_bucket("PREFILL", prefill);
    out += format_bucket("DECODE", decode);
    return out;
  }
};

// ============================================================================================================
// Extreme Squeeze Pillar 3: Pure-Host Decision, Mask-Slicing, Split-Graph Eligibility, & TreeSpark Prune Helpers
// ============================================================================================================

// 1. 4x-Smaller Shard-Sliced Vocabulary Bitmask Slicer (V=129280, n_shards=4, v_loc=32320 -> 1010 u32 = 4,040 B/row).
//    Returns true iff shard slicing was applied (`n_shards > 1 && v_loc > 0 && (v_loc & 31) == 0`), else copies full mask.
inline bool ds41_slice_vocab_bitmask_words(const uint32_t* src_global_words,
                                           int total_vocab,
                                           int n_shards,
                                           int v_loc,
                                           int shard_rank,
                                           uint32_t* dst_shard_words,
                                           int* out_shard_words = nullptr) {
  if (total_vocab <= 0) {
    if (out_shard_words) *out_shard_words = 0;
    return false;
  }
  const int total_words = (total_vocab + 31) / 32;
  const bool slice = (n_shards > 1) && (v_loc > 0) && ((v_loc & 31) == 0);
  const int rank_words = slice ? (v_loc / 32) : total_words;
  if (out_shard_words) *out_shard_words = rank_words;
  if (!src_global_words || !dst_shard_words || rank_words <= 0) return slice;
  if (slice) {
    const int src_off = (shard_rank >= 0) ? (shard_rank * rank_words) : total_words;
    const int avail = (src_off < total_words) ? std::min(rank_words, total_words - src_off) : 0;
    if (avail > 0) {
      std::memcpy(dst_shard_words, src_global_words + src_off, static_cast<size_t>(avail) * sizeof(uint32_t));
    }
    if (avail < rank_words) {
      std::memset(dst_shard_words + avail, 0, static_cast<size_t>(rank_words - avail) * sizeof(uint32_t));
    }
    return true;
  }
  std::memcpy(dst_shard_words, src_global_words, static_cast<size_t>(rank_words) * sizeof(uint32_t));
  return false;
}

// 2. Walk-Only + Per-Row (517 KB) Fallback Decision for GPU Speculative Verification (`k_verify_walk_sm70`).
//    Ignores overflowing unvisited branches completely; when a visited node `v` overflows Top-K=128, preserves
//    already-verified accepted prefix [0..prefix_acc-1] and requests ONLY single-row D2H starting at `fallback_node=v`!
struct Ds41WalkFallbackDecision {
  bool need_fallback = false;
  int fallback_node = -1;
  int prefix_acc = 0;
};

inline Ds41WalkFallbackDecision ds41_eval_walk_fallback(int n_eval,
                                                        const uint8_t* row_fallback_flags,
                                                        const int* visited_walk_nodes,
                                                        int n_visited) {
  Ds41WalkFallbackDecision dec{};
  if (n_eval <= 0 || !row_fallback_flags || !visited_walk_nodes || n_visited <= 0) return dec;
  for (int i = 0; i < n_visited; ++i) {
    const int v = visited_walk_nodes[i];
    if (v < 0 || v >= n_eval) {
      dec.need_fallback = true;
      dec.fallback_node = -1;
      dec.prefix_acc = 0;
      return dec;
    }
    if (row_fallback_flags[v] != 0u) {
      dec.need_fallback = true;
      dec.fallback_node = v;
      dec.prefix_acc = i;
      return dec;
    }
  }
  dec.need_fallback = false;
  dec.fallback_node = -1;
  dec.prefix_acc = n_visited;
  return dec;
}

// 3. Split 4+2 / 4+2+3R CUDA Graphs Eligibility Helpers (`VXDS_SPLIT_GRAPHS`, default ON, `0` opt-out):
//    - Graph 2A: NVLink4 local VRAM MoE (`k_dspark_build_moe_tasks` skipping `d_expert_ptrs == nullptr`) runs in
//      parallel with LocalAux P2P, RemoteAux RDMA, and EPYC AVX2 CPU-cold MoE for M=1..16 (including M>8 VTQ when
//      non-strict, while preserving 0-ULP strict_lossless parity!).
//    - Graph 2B: Fused Extra-Aux + Dual-u64 LL16/LL128/LL8 AR2 + mHC Post graph keyed by `(have_extra_host, aux_ptrs)`.
inline constexpr bool ds41_is_split_moe_graph_eligible(bool graph_enabled,
                                                       bool split_graphs_enabled,
                                                       int tp_n,
                                                       bool ep_aux_mode,
                                                       int seqlen,
                                                       bool collect_imatrix,
                                                       bool is_profiling,
                                                       bool all_gpu_tables_ready,
                                                       bool defer_gpu_cold_layer,
                                                       bool router_weights_unmodified,
                                                       bool cold_already_handled,
                                                       bool has_vtq_tier,
                                                       bool vtq_prefill_f16_enabled,
                                                       int vtq_cublas_min_nt,
                                                       bool strict_lossless) {
  if (!graph_enabled || !split_graphs_enabled || (tp_n != 2 && tp_n != 4) || (tp_n == 4 && !ep_aux_mode)) return false;
  if (seqlen < 1 || seqlen > Config::kMaxSpecWindow) return false;
  if (collect_imatrix || is_profiling || !all_gpu_tables_ready) return false;
  if (defer_gpu_cold_layer || !router_weights_unmodified || !cold_already_handled) return false;
  // In strict_lossless mode preserve exact P0-7 parity with eager `GpuExpertPool` (which uses per-rank sb.max_m).
  // In non-strict mode, unlock M = 9..16 VTQ Graph 2A via FP16 HMMA!
  if (strict_lossless && has_vtq_tier && vtq_prefill_f16_enabled && seqlen > 8) return false;
  if (has_vtq_tier && vtq_cublas_min_nt > 0 && seqlen >= vtq_cublas_min_nt) return false;
  return true;
}

inline constexpr bool ds41_is_ar2_graph_eligible(bool graph_enabled,
                                                 bool split_graphs_enabled,
                                                 int tp_n,
                                                 bool use_ll_collective,
                                                 int seqlen,
                                                 bool is_profiling,
                                                 bool has_coll_gate,
                                                 int n_folded_aux_ptrs,
                                                 int max_folded_aux = 4) {
  if (!graph_enabled || !split_graphs_enabled || (tp_n != 2 && tp_n != 4) || !use_ll_collective) return false;
  if (seqlen < 1 || seqlen > Config::kMaxSpecWindow) return false;
  if (is_profiling || !has_coll_gate) return false;
  if (n_folded_aux_ptrs < 0 || n_folded_aux_ptrs > max_folded_aux) return false;
  return true;
}

// 4. Lossless Confidence-Gated TreeSpark Pruning (`VXDS_TREE_PRUNE`, default ON, `0` opt-out):
//    Trims low-confidence TreeSpark branches to M=4..6 when EMA E[tau] < 3.8 or cumulative branch confidence
//    drops below `min_cum_conf`, stopping branches at EOS/stop tokens and compacting parent links topologically.
//    100% mathematically lossless (verification always checks target model distribution on surviving nodes).
struct Ds41TreePruneConfig {
  bool enabled = true;
  int max_win = Config::kMaxSpecWindow;
  int min_keep_m = 4;
  int low_ema_cap_m = 6;
  double ema_threshold = 3.8;
  float min_cum_conf = 0.12f;
  float relax_r = 0.0f;
};

template <typename IsStopFn>
inline int ds41_prune_treespark_by_confidence(int32_t tok[Config::kMaxSpecWindow],
                                              int8_t parent[Config::kMaxSpecWindow],
                                              float draft_conf[Config::kMaxSpecWindow],
                                              int& M,
                                              bool& is_tree,
                                              double acc_ema,
                                              uint64_t acc_steps,
                                              const Ds41TreePruneConfig& cfg,
                                              IsStopFn&& is_stop) {
  if (M <= 1) return M;
  const int clamped_win = std::clamp(cfg.max_win, 1, Config::kMaxSpecWindow);
  if (!cfg.enabled || !is_tree) {
    if (M > clamped_win) M = clamped_win;
    return M;
  }

  const int min_keep = std::clamp(cfg.min_keep_m, 1, clamped_win);
  int target_cap = std::min(M, clamped_win);
  if (acc_steps >= 2ULL && acc_ema < cfg.ema_threshold) {
    const int low_cap = (acc_ema < 2.8)
                            ? std::max(min_keep, std::min(4, clamped_win))
                            : std::clamp(cfg.low_ema_cap_m, min_keep, std::min(6, clamped_win));
    target_cap = std::min(target_cap, low_cap);
  }

  float cum_conf[Config::kMaxSpecWindow] = {};
  cum_conf[0] = 1.0f;
  int8_t remap[Config::kMaxSpecWindow];
  for (int i = 0; i < Config::kMaxSpecWindow; ++i) remap[i] = -1;
  bool node_is_stop[Config::kMaxSpecWindow] = {};

  int32_t out_tok[Config::kMaxSpecWindow] = {};
  int8_t out_parent[Config::kMaxSpecWindow] = {};
  float out_conf[Config::kMaxSpecWindow] = {};

  remap[0] = 0;
  out_tok[0] = tok[0];
  out_parent[0] = -1;
  node_is_stop[0] = false;
  int out_m = 1;

  for (int u = 1; u < M && out_m < target_cap; ++u) {
    const int p = static_cast<int>(parent[u]);
    if (p < 0 || p >= u || remap[p] < 0) continue;
    if (node_is_stop[p]) continue;

    const float raw_c = (u - 1 < Config::kMaxSpecWindow) ? draft_conf[u - 1] : 0.0f;
    const float p_raw = 1.0f / (1.0f + std::exp(-raw_c));
    const float p_eff = std::min(1.0f, p_raw + (1.0f - p_raw) * std::max(0.0f, cfg.relax_r));
    cum_conf[u] = cum_conf[p] * p_eff;

    if (out_m >= min_keep && cfg.min_cum_conf > 0.0f && cum_conf[u] < cfg.min_cum_conf) {
      continue;
    }

    const int nid = out_m++;
    remap[u] = static_cast<int8_t>(nid);
    out_tok[nid] = tok[u];
    out_parent[nid] = remap[p];
    out_conf[nid - 1] = raw_c;
    node_is_stop[u] = is_stop(tok[u]);
  }

  bool still_tree = false;
  for (int i = 0; i < out_m; ++i) {
    tok[i] = out_tok[i];
    parent[i] = out_parent[i];
    if (i > 0) {
      draft_conf[i - 1] = out_conf[i - 1];
      if (out_parent[i] != static_cast<int8_t>(i - 1)) still_tree = true;
    }
  }
  M = out_m;
  is_tree = still_tree && (out_m > 1);
  return out_m;
}

// ============================================================================================================
// 2-Node PP / All-VRAM Phase 1 Pure-Host Helpers (Overlay Budget, Majority Dtype, Bit-Packed CSA2 cand_mask)
// ============================================================================================================

struct Ds41OverlayBudgetResult {
  int accepted_upgrades = 0;
  int skipped_upgrades = 0;
  uint64_t final_vram_bytes = 0;
};

// Popularity-greedy per-stage overlay selector generalized to any `(ov_slab - base_slab)` delta!
// - `order_hottest_first`: local expert indices in [0, N) ordered hottest-first by popularity.
// - `base_al[i]`: 256B-aligned base slab bytes for expert `i`.
// - `ov_al[i]`: 256B-aligned overlay slab bytes for expert `i` (0 if expert `i` has no overlay tensor).
// - When `fit_all_vram == true`:
//     * If `sum(base_al) <= usable_vram`, accepts top-popularity overlay upgrades strictly while
//       `cur_bytes + (ov_al - base_al) <= usable_vram`, preserving `vram_slots == total_experts` (100% All-VRAM!).
//     * If `sum(base_al) > usable_vram`, never lets larger overlay slabs displace base experts from VRAM
//       (only accepts upgrades with `ov_al <= base_al`).
// - When `fit_all_vram == false` (`VXDS_OVERLAY_FIT_VRAM=0`): accepts all available overlay tensors unconditionally.
inline Ds41OverlayBudgetResult ds41_select_overlay_upgrades(const std::vector<int>& order_hottest_first,
                                                            const std::vector<uint64_t>& base_al,
                                                            const std::vector<uint64_t>& ov_al,
                                                            uint64_t usable_vram,
                                                            bool fit_all_vram,
                                                            std::vector<uint8_t>* out_use_overlay) {
  Ds41OverlayBudgetResult res{};
  const size_t n = std::min(base_al.size(), ov_al.size());
  if (out_use_overlay) out_use_overlay->assign(n, 0u);
  uint64_t cur_bytes = 0ULL;
  for (size_t i = 0; i < n; ++i) cur_bytes += base_al[i];
  const bool base_fits = (cur_bytes <= usable_vram);

  std::vector<uint8_t> visited(n, 0u);
  auto consider = [&](size_t idx) {
    if (idx >= n || visited[idx]) return;
    visited[idx] = 1u;
    if (ov_al[idx] == 0ULL) return;
    if (!fit_all_vram) {
      if (out_use_overlay) (*out_use_overlay)[idx] = 1u;
      if (ov_al[idx] >= base_al[idx]) cur_bytes += (ov_al[idx] - base_al[idx]);
      else cur_bytes -= (base_al[idx] - ov_al[idx]);
      ++res.accepted_upgrades;
      return;
    }
    if (ov_al[idx] <= base_al[idx]) {
      if (out_use_overlay) (*out_use_overlay)[idx] = 1u;
      cur_bytes -= (base_al[idx] - ov_al[idx]);
      ++res.accepted_upgrades;
      return;
    }
    const uint64_t delta = ov_al[idx] - base_al[idx];
    if (base_fits && delta <= usable_vram && cur_bytes <= usable_vram - delta) {
      if (out_use_overlay) (*out_use_overlay)[idx] = 1u;
      cur_bytes += delta;
      ++res.accepted_upgrades;
    } else {
      ++res.skipped_upgrades;
    }
  };

  for (int raw_idx : order_hottest_first) {
    if (raw_idx >= 0) consider(static_cast<size_t>(raw_idx));
  }
  for (size_t idx = 0; idx < n; ++idx) {
    consider(idx);
  }
  res.final_vram_bytes = cur_bytes;
  return res;
}

// Majority expert dtype selector (deterministic tie-break: smallest dtype code wins).
inline bool ds41_majority_dtype_u32(const uint32_t* dtypes, size_t count, uint32_t* out_dt) {
  if (!dtypes || count == 0 || !out_dt) return false;
  struct Bucket {
    uint32_t dt = 0;
    size_t cnt = 0;
  };
  std::vector<Bucket> buckets;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t dt = dtypes[i];
    bool found = false;
    for (auto& b : buckets) {
      if (b.dt == dt) {
        ++b.cnt;
        found = true;
        break;
      }
    }
    if (!found) buckets.push_back({dt, 1u});
  }
  if (buckets.empty()) return false;
  Bucket best = buckets[0];
  for (size_t i = 1; i < buckets.size(); ++i) {
    if (buckets[i].cnt > best.cnt || (buckets[i].cnt == best.cnt && buckets[i].dt < best.dt)) {
      best = buckets[i];
    }
  }
  *out_dt = best.dt;
  return true;
}

// 8x-smaller bit-packed CSA2 candidate mask serializer for cross-node PP handoff (`<= 128 KB` at 32x32K, `0 B` at <= 16K).
inline size_t ds41_cand_mask_packed_bytes(size_t n_elems) {
  return (n_elems + 7ULL) >> 3;
}

inline void ds41_pack_cand_mask_bits(const uint8_t* src_bytes, size_t n_elems, std::vector<uint8_t>* out_packed) {
  if (!out_packed) return;
  const size_t n_bytes = ds41_cand_mask_packed_bytes(n_elems);
  out_packed->assign(n_bytes, 0u);
  if (!src_bytes || n_elems == 0) return;
  uint8_t* dst = out_packed->data();
  for (size_t i = 0; i < n_elems; ++i) {
    if (src_bytes[i] != 0u) {
      dst[i >> 3] = static_cast<uint8_t>(dst[i >> 3] | static_cast<uint8_t>(1u << (i & 7u)));
    }
  }
}

inline bool ds41_unpack_cand_mask_bits(const uint8_t* src_packed, size_t packed_bytes,
                                       size_t n_elems, std::vector<uint8_t>* out_bytes) {
  if (!out_bytes) return false;
  const size_t need_bytes = ds41_cand_mask_packed_bytes(n_elems);
  if (n_elems == 0) {
    out_bytes->clear();
    return true;
  }
  if (!src_packed || packed_bytes < need_bytes) return false;
  out_bytes->resize(n_elems);
  uint8_t* dst = out_bytes->data();
  for (size_t i = 0; i < n_elems; ++i) {
    dst[i] = ((src_packed[i >> 3] >> (i & 7u)) & 1u) ? 1u : 0u;
  }
  return true;
}

// Phase 3 + Wave 6A: Pure-host CUDA Graph eligibility predicates for TP=1 PP stages & single-GPU DSpark.
// Full-layer TP=1 graph runs on All-VRAM stages (`stage_all_vram_gpu == true`); split Pre-MoE + Zero-Cold
// MoE+Post graph runs on partial-VRAM stages (`allow_partial_vram_pre_moe == true`, e.g. epyc2 GPU 2 L32..39).
inline constexpr bool ds41_tp1_stage_graph_eligible(bool cuda_graph_enabled,
                                                    bool stage_all_vram_gpu,
                                                    bool collect_imatrix,
                                                    bool has_img_mask,
                                                    bool ced_active,
                                                    bool is_kv_source,
                                                    bool has_engram_on_layer,
                                                    int seqlen,
                                                    int start_pos,
                                                    bool has_graph_args,
                                                    bool allow_partial_vram_pre_moe = false) {
  (void)is_kv_source;  // Wave 6A: KV-source layers are now graph-eligible via `_dev` compress_r2 kernels.
  return cuda_graph_enabled && (stage_all_vram_gpu || allow_partial_vram_pre_moe) &&
         !collect_imatrix && !has_img_mask && !ced_active && !has_engram_on_layer &&
         (seqlen > 0 && seqlen <= Config::kMaxSpecWindow) &&
         (start_pos > 0) && has_graph_args;
}

inline constexpr bool ds41_single_dspark_graph_eligible(bool cuda_graph_enabled,
                                                        bool all_vram_gpu_moe,
                                                        int seed_take,
                                                        int n_seed,
                                                        int last_pos,
                                                        int B,
                                                        bool has_graph_args) {
  return cuda_graph_enabled && all_vram_gpu_moe &&
         (seed_take > 0 && seed_take <= Config::kMaxSpecWindow && n_seed == seed_take) &&
         (last_pos >= 0) &&
         (B >= 1 && B <= Config::kMaxDsparkBlock) &&
         has_graph_args;
}

// ============================================================================================================
// Gate 2A P0-1: Strict Linux IOMMU P2P Guard & `VXDS_P2P=auto|0|1` Policy (Pure-Host, Testable)
// ============================================================================================================
// On Linux systems with strict IOMMU translation enabled (AMD-Vi / Intel VT-d without `iommu=pt` / `iommu=off`),
// NVIDIA's driver may still report `cudaDeviceCanAccessPeer == 1` across separate PCIe root complexes (`NODE`),
// causing fatal `AMD-Vi: IO_PAGE_FAULT` + `Xid 31 (CE6)` + `Xid 154` on the first `cudaMemcpyPeerAsync` or
// peer BAR1 access. Under `Auto` + strict IOMMU, allow P2P ONLY on links with hardware native atomics
// (NVLink 2.0) and cleanly bounce all non-NVLink PCIe transfers via pinned host memory.
enum class Ds41P2pPolicy : uint8_t {
  Auto = 0,
  ForceOff = 1,
  ForceOn = 2,
};

inline bool ds41_cmdline_has_iommu_passthrough(std::string_view cmdline) {
  size_t i = 0;
  const size_t n = cmdline.size();
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(cmdline[i]))) ++i;
    if (i >= n) break;
    const size_t start = i;
    while (i < n && !std::isspace(static_cast<unsigned char>(cmdline[i]))) ++i;
    const std::string_view tok = cmdline.substr(start, i - start);
    if (tok == "iommu=pt" || tok == "iommu.passthrough=1" || tok == "iommu=off" ||
        tok == "amd_iommu=off" || tok == "intel_iommu=off") {
      return true;
    }
  }
  return false;
}

inline Ds41P2pPolicy ds41_parse_p2p_policy(const char* vxds_p2p_env,
                                           const char* legacy_disable_handoff_env = nullptr) {
  if (vxds_p2p_env && *vxds_p2p_env) {
    std::string s;
    for (const char* p = vxds_p2p_env; *p; ++p) {
      if (!std::isspace(static_cast<unsigned char>(*p))) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
      }
    }
    if (s == "0" || s == "off" || s == "false" || s == "no") return Ds41P2pPolicy::ForceOff;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return Ds41P2pPolicy::ForceOn;
    if (s == "auto") return Ds41P2pPolicy::Auto;
  }
  if (legacy_disable_handoff_env && *legacy_disable_handoff_env) {
    std::string s;
    for (const char* p = legacy_disable_handoff_env; *p; ++p) {
      if (!std::isspace(static_cast<unsigned char>(*p))) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
      }
    }
    if (s != "0" && s != "false" && s != "off" && s != "no") {
      return Ds41P2pPolicy::ForceOff;
    }
  }
  return Ds41P2pPolicy::Auto;
}

inline constexpr bool ds41_p2p_pair_allowed(Ds41P2pPolicy policy,
                                            bool strict_iommu,
                                            bool same_dev,
                                            bool driver_can_peer,
                                            bool native_atomic_supported) {
  if (same_dev) return true;
  if (!driver_can_peer) return false;
  if (policy == Ds41P2pPolicy::ForceOff) return false;
  if (policy == Ds41P2pPolicy::ForceOn) return true;
  return strict_iommu ? native_atomic_supported : true;
}

inline bool ds41_host_iommu_strict_pcie() {
#ifdef __linux__
  static const bool strict = []() -> bool {
    auto dir_has_entries = [](const char* path) -> bool {
      DIR* d = opendir(path);
      if (!d) return false;
      bool found = false;
      while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] != '.') {
          found = true;
          break;
        }
      }
      closedir(d);
      return found;
    };
    const bool has_iommu = dir_has_entries("/sys/class/iommu") || dir_has_entries("/sys/kernel/iommu_groups");
    if (!has_iommu) return false;
    std::ifstream f("/proc/cmdline");
    if (!f) return true;
    std::string line;
    std::getline(f, line);
    return !ds41_cmdline_has_iommu_passthrough(line);
  }();
  return strict;
#else
  return false;
#endif
}

inline Ds41P2pPolicy ds41_runtime_p2p_policy(bool is_handoff = false) {
  return ds41_parse_p2p_policy(std::getenv("VXDS_P2P"),
                               is_handoff ? std::getenv("VXDS_DISABLE_P2P_HANDOFF") : nullptr);
}

// ============================================================================================================
// Hopper 1x H100 Roofline: Zero-Copy Pinned Cold Arena, Decode GPU-Cold Steal, Super-Chunk & S3-FIFO Policies
// ============================================================================================================

struct Ds41PinColdArenaInput {
  int env_override = -1;                 // VXDS_PIN_COLD_ARENA: -1 = auto, 0 = off, 1 = force on
  int n_numa = 1;
  bool use_vtq3_fast = false;
  bool use_vtq2_fast = false;
  bool striped_done = false;
  int cc_major = 0;
  uint64_t shard_bytes = 0ULL;
  uint64_t live_mem_avail_bytes = 0ULL;
  uint64_t other_pending_canon_bytes = 0ULL;
  uint64_t min_unpinned_reserve_bytes = 48ULL << 30;
};

// Decide whether to chunk-register the single-NUMA canonical cold arena via `cudaHostRegisterReadOnly`
// for zero-copy PCIe DMA directly from host DDR5 (eliminating ColdCopyPool host-to-host double copy).
// Keeps at least `min_unpinned_reserve_bytes` (default 48 GiB) unpinned for OS + Engram mmap page cache.
inline constexpr bool ds41_decide_pin_cold_arena(const Ds41PinColdArenaInput& in) {
  if (in.env_override == 0) return false;
  if (in.n_numa != 1 || in.use_vtq3_fast || in.use_vtq2_fast || in.striped_done || in.shard_bytes == 0ULL) {
    return false;
  }
  if (in.env_override > 0) return true;
  if (in.cc_major < 8) return false;
  const uint64_t total_cold =
      (in.shard_bytes > UINT64_MAX - in.other_pending_canon_bytes)
          ? UINT64_MAX
          : (in.shard_bytes + in.other_pending_canon_bytes);
  const uint64_t req =
      (total_cold > UINT64_MAX - in.min_unpinned_reserve_bytes)
          ? UINT64_MAX
          : (total_cold + in.min_unpinned_reserve_bytes);
  return in.live_mem_avail_bytes >= req;
}

struct Ds41HopperDecStealInput {
  int dec_gpu_cold_env = -1;      // VXDS_DECODE_GPU_COLD: -1 = auto, 0 = off, >0 = on
  int dec_gpu_min_cold_env = -1;  // VXDS_DECODE_GPU_MIN_COLD / VXDS_DEC_GPU_MIN_COLD: <0 = unset
  int cc_major = 0;
  int ep_size = 1;
  int M = 1;
  bool has_vtq3_fast = false;
  bool has_pinned_zc_cold = false;
  int cpu_threads = 1;
};

struct Ds41HopperDecStealPolicy {
  bool auto_hopper_dec_steal = false;
  int min_cold_experts = 4;
  double default_gpu_dec_ref_ms = 0.55;
  double default_gpu_pf_ref_ms = 0.55;
};

// Hopper+ zero-copy PCIe Gen5 GPU-cold stealing & prefill calibration policy:
//   - When `has_pinned_zc_cold` is true on `cc_major >= 9` (ep_size == 1, !has_vtq3_fast, cpu_threads <= 32),
//     unlocks M >= 1 (`RAW`, `M=2`, `DSpark`, `C=8/16`), lowers `min_cold_experts` to 1, and calibrates
//     zero-copy H2D latency (`gpu_dec_ref_ms = 0.27`, `gpu_pf_ref_ms = 0.26`).
//   - When `!has_pinned_zc_cold`, preserves legacy M >= 3, min_cold=4, and `0.68 / 0.48` ms defaults.
inline constexpr Ds41HopperDecStealPolicy ds41_default_hopper_zc_steal(const Ds41HopperDecStealInput& in) {
  Ds41HopperDecStealPolicy out{};
  const bool hopper_zc = in.has_pinned_zc_cold && (in.cc_major >= 9);
  const int min_m = hopper_zc ? 1 : 3;
  out.auto_hopper_dec_steal =
      (in.dec_gpu_cold_env < 0) && (in.cc_major >= 9) && (in.ep_size == 1) &&
      (in.M >= min_m) && !in.has_vtq3_fast && (in.cpu_threads <= 32);
  if (in.dec_gpu_min_cold_env > 0) {
    out.min_cold_experts = in.dec_gpu_min_cold_env;
  } else {
    out.min_cold_experts = in.has_pinned_zc_cold ? 1 : 4;
  }
  if (hopper_zc) {
    out.default_gpu_dec_ref_ms = 0.27;
    out.default_gpu_pf_ref_ms = 0.26;
  } else if (in.cc_major >= 12) {
    out.default_gpu_dec_ref_ms = 0.45;
    out.default_gpu_pf_ref_ms = 0.30;
  } else if (in.cc_major >= 9) {
    out.default_gpu_dec_ref_ms = 0.68;
    out.default_gpu_pf_ref_ms = 0.48;
  } else {
    out.default_gpu_dec_ref_ms = 0.55;
    out.default_gpu_pf_ref_ms = 0.55;
  }
  return out;
}

inline constexpr int ds41_default_s3_cooldown(bool has_pinned_zc_cold) {
  return has_pinned_zc_cold ? 4 : 32;
}

inline constexpr int ds41_default_s3_spec_rows(bool has_pinned_zc_cold) {
  return has_pinned_zc_cold ? 2 : 1;
}

// Promote Hopper sm_90 (`>= 70 GiB` total VRAM: both H100 80GB and H200 141GB) super-chunk prefill to 16384
// (clamped to `[max_chunk, min(max_ctx, super_hard_cap)]`): costs only ~0.90 GiB extra super-chunk reserve
// (~67-100 tail experts, ~1.3% of H100 resident slots) while cutting 16K/32K cold sweeps by 2.67x-3x.
inline constexpr int ds41_hopper_promote_super_chunk(int planned_chunk,
                                                     int cc_major,
                                                     int cc_minor,
                                                     uint64_t vram_total_bytes,
                                                     uint64_t vram_free_bytes,
                                                     int max_ctx,
                                                     int max_chunk,
                                                     int super_hard_cap) {
  if (cc_major == 9 && cc_minor == 0 &&
      vram_total_bytes >= (70ULL << 30) && vram_free_bytes >= (16ULL << 30)) {
    const int target = (max_ctx < 16384) ? max_ctx : 16384;
    const int lo = (max_chunk > 0) ? max_chunk : 1;
    const int hi = (super_hard_cap >= lo) ? super_hard_cap : lo;
    const int clamped = (target < lo) ? lo : ((target > hi) ? hi : target);
    return (clamped > planned_chunk) ? clamped : planned_chunk;
  }
  return planned_chunk;
}

}  // namespace vx::ds41
