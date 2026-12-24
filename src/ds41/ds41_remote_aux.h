#pragma once
// Wave 2: 2-Server 40GbE QSFP Distributed Remote EP-Aux (`epyc-server` <-> `epyc2` 2x V100-16G + 1x V100-32G).
// - Worker daemon (`vx ds41-aux-worker`): probes local GPUs, streams canonical VTQ/MXFP4 expert slabs directly
//   over 40GbE into HBM2 VRAM (zero disk needed on remote server!), and serves parallel multi-GPU MoE requests.
// - Master client (`RemoteAuxClient`): connects during `Ds41StagePipeline::init`, joins Global Top-K Waterfill,
//   streams assigned slabs concurrently with local GPU loading, and runs per-layer async RPC on a persistent I/O thread.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#include <immintrin.h>
#endif

#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"

namespace vx::ds41 {

inline constexpr int kMaxRemoteAuxGpus = 16;

struct RemoteAuxCaps {
  int n_gpus = 0;
  int sm_arch[kMaxRemoteAuxGpus] = {};
  uint64_t free_bytes[kMaxRemoteAuxGpus] = {};
  uint64_t total_bytes[kMaxRemoteAuxGpus] = {};
  int max_slots[kMaxRemoteAuxGpus] = {};
  uint32_t cap_flags = 0u;  // Negotiated worker capabilities (kAuxCap*)
  int negotiated_vtq_cublas_min = -1;  // Worker-echoed vtq_cublas_min_nt when kAuxCapVtqLayerMSplitK is set
  int negotiated_vtq_prefill_f16 = -1; // Worker-echoed vtq_prefill_f16 (0/1) when kAuxCapVtqPrefillF16Policy is set
};

struct RemoteExpertAssign {
  int32_t expert = 0;
  int32_t n_inline = 0;
  int32_t s_toks[16] = {};
  float s_wts[16] = {};
  std::vector<int32_t> toks;
  std::vector<float> wts;

  void reset(int32_t e) {
    expert = e;
    n_inline = 0;
    toks.clear();
    wts.clear();
  }
  void push(int32_t t, float w) {
    if (toks.empty()) {
      if (n_inline < 16) {
        s_toks[n_inline] = t;
        s_wts[n_inline] = w;
        ++n_inline;
        return;
      }
      toks.assign(s_toks, s_toks + 16);
      wts.assign(s_wts, s_wts + 16);
    }
    toks.push_back(t);
    wts.push_back(w);
  }
  int n_tok() const { return toks.empty() ? n_inline : static_cast<int>(toks.size()); }
  const int32_t* tok_data() const { return toks.empty() ? s_toks : toks.data(); }
  const float* wt_data() const { return wts.empty() ? s_wts : wts.data(); }
};

struct RemoteAuxStats {
  uint64_t lookups = 0;
  uint64_t exec_calls = 0;
  uint64_t tx_bytes = 0;
  uint64_t rx_bytes = 0;
  uint64_t fp16_overflow_fallbacks = 0;
  double total_wait_ms = 0.0;
  std::string transport_name = "TCP";
};

namespace detail {

inline constexpr uint32_t kFp16SafeMaxBits = 0x47000000u;  // +32768.0f in IEEE-754 binary32

inline bool fp32_safe_for_fp16_scalar(const float* src, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, src + i, sizeof(u));
    if ((u & 0x7FFFFFFFu) > kFp16SafeMaxBits) return false;
  }
  return true;
}

#if defined(__AVX2__)
inline bool fp32_safe_for_fp16_avx2(const float* src, size_t n) {
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline bool fp32_safe_for_fp16_avx2(const float* src, size_t n) {
#endif
#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
  const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i limit = _mm256_set1_epi32(static_cast<int>(kFp16SafeMaxBits));
  __m256i max_v = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0)), abs_mask);
    const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8)), abs_mask);
    const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16)), abs_mask);
    const __m256i v3 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 24)), abs_mask);
    const __m256i m01 = _mm256_max_epi32(v0, v1);
    const __m256i m23 = _mm256_max_epi32(v2, v3);
    max_v = _mm256_max_epi32(max_v, _mm256_max_epi32(m01, m23));
    if (((i + 32) & 1023u) == 0u) {
      if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
    }
  }
  for (; i + 8 <= n; i += 8) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), abs_mask);
    max_v = _mm256_max_epi32(max_v, v0);
  }
  if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
  for (; i < n; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, src + i, sizeof(u));
    if ((u & 0x7FFFFFFFu) > kFp16SafeMaxBits) return false;
  }
  return true;
}
#endif

}  // namespace detail

// Overflow-proof AVX2 finiteness & magnitude guard:
// Returns true iff every element in src[0..n-1] satisfies std::isfinite(v) && std::fabs(v) <= 32768.0f.
inline bool fp32_safe_for_fp16(const float* src, size_t n) {
  if (!src || n == 0) return true;
#if defined(__AVX2__)
  return detail::fp32_safe_for_fp16_avx2(src, n);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
  static const bool kHasAvx2 = (__builtin_cpu_supports("avx2") != 0);
  if (kHasAvx2) return detail::fp32_safe_for_fp16_avx2(src, n);
  return detail::fp32_safe_for_fp16_scalar(src, n);
#else
  return detail::fp32_safe_for_fp16_scalar(src, n);
#endif
}

// Env override VXDS_REMOTE_AUX_FP32=1|true|on forces exact FP32 return for debugging/parity tests.
inline bool remote_aux_force_fp32_env() {
  if (const auto b = parse_env_bool("VXDS_REMOTE_AUX_FP32"); b.has_value()) return *b;
  return false;
}

// Wire protocol version & bidirectional session/capability flags (protocol v2, backward-compatible with 1ba8914 & 725139f):
inline constexpr uint32_t kAuxProtocolVer              = 2u;
inline constexpr uint32_t kAuxHelloFlagStrictLossless  = 1u << 0;
inline constexpr uint32_t kAuxHelloFlagQueryCaps       = 1u << 1;  // Master requests 400B AuxCapsRespMsgExt
inline constexpr uint32_t kAuxHelloFlagHasVtqCublasMin = 1u << 2;  // bits 16..31 carry uint16_t vtq_cublas_min_nt
inline constexpr uint32_t kAuxHelloFlagHasVtqModel     = 1u << 3;  // Model contains VTQ experts even if expert_dtype is non-VTQ
inline constexpr uint32_t kAuxHelloFlagHasVtqPrefillF16 = 1u << 4; // bit 5 carries negotiated vtq_prefill_f16 policy
inline constexpr uint32_t kAuxHelloFlagVtqPrefillF16On  = 1u << 5; // 1 = FP16 rotated activation enabled, 0 = disabled
inline constexpr uint32_t kAuxCapPreloadX              = 1u << 0;  // Worker supports MsgType::AuxPreloadX + UsePreloadedX
inline constexpr uint32_t kAuxCapSafeMixedQ8           = 1u << 1;  // Worker separates MXFP4 & NVFP3 Q8 prequant across passes
inline constexpr uint32_t kAuxCapMixedVtqStaging       = 1u << 2;  // Worker honors kAuxLoadFlagHasVtq & fails fast if VTQ lacks d_load_raw
inline constexpr uint32_t kAuxCapVtqLayerMSplitK       = 1u << 3;  // Worker uses layer_M Split-K4 & negotiated vtq_cublas_min_nt
inline constexpr uint32_t kAuxCapVtqPrefillF16Policy   = 1u << 4;  // Worker honors & echoes negotiated vtq_prefill_f16 policy
inline constexpr uint32_t kAuxCapStrictVtqF16OOM       = 1u << 5;  // Worker enforces strict_lossless VTQ FP16 scratch OOM parity
inline constexpr uint32_t kAuxWorkerCapMask            =
    kAuxCapPreloadX | kAuxCapSafeMixedQ8 | kAuxCapMixedVtqStaging | kAuxCapVtqLayerMSplitK |
    kAuxCapVtqPrefillF16Policy | kAuxCapStrictVtqF16OOM;
inline constexpr uint32_t kAuxCapsEchoVtqPrefillF16On  = 1u << 16; // AuxCapsRespMsgExt::reserved0 bit 16 echoes vtq_prefill_f16
inline constexpr uint32_t kAuxLoadFlagHasVtq           = 1u << 0;  // AuxLoadBeginMsg::reserved0: assigned list contains >=1 VTQ expert
inline constexpr uint32_t kAuxExecFlagReturnFp16       = 1u << 0;
inline constexpr uint32_t kAuxExecFlagAllowW2Q8        = 1u << 1;
inline constexpr uint32_t kAuxExecFlagStrictLossless   = 1u << 2;
inline constexpr uint32_t kAuxExecFlagUsePreloadedX    = 1u << 3;

inline constexpr uint32_t ds41_aux_hello_encode_vtq_cublas_min(int vtq_cublas_min_nt) {
  const int clamped = (vtq_cublas_min_nt < 0) ? 0 : ((vtq_cublas_min_nt > 65535) ? 65535 : vtq_cublas_min_nt);
  return kAuxHelloFlagHasVtqCublasMin | (static_cast<uint32_t>(clamped) << 16);
}
inline constexpr int ds41_aux_hello_decode_vtq_cublas_min(uint32_t session_flags) {
  return static_cast<int>((session_flags >> 16) & 0xFFFFu);
}
inline constexpr uint32_t ds41_aux_hello_encode_vtq_prefill_f16(bool enabled) {
  return kAuxHelloFlagHasVtqPrefillF16 | (enabled ? kAuxHelloFlagVtqPrefillF16On : 0u);
}
inline constexpr int ds41_aux_hello_decode_vtq_prefill_f16(uint32_t session_flags) {
  if ((session_flags & kAuxHelloFlagHasVtqPrefillF16) == 0u) return -1;
  return ((session_flags & kAuxHelloFlagVtqPrefillF16On) != 0u) ? 1 : 0;
}
inline constexpr bool ds41_aux_load_needs_vtq_staging(DType session_expert_dtype, uint32_t load_flags) {
  return is_vtq_dtype(session_expert_dtype) || ((load_flags & kAuxLoadFlagHasVtq) != 0u);
}

// Codex R5 P0-1: Strict worker AuxLoadSlab validation BEFORE receiving payload or launching VTQ conversion.
inline constexpr bool ds41_aux_load_slab_is_valid(DType slab_dt, uint64_t slab_bytes,
                                                  int dim, int inter_dim,
                                                  uint64_t max_slab_bytes,
                                                  bool has_vtq_staging,
                                                  uint64_t arena_used, uint64_t arena_cap) {
  const size_t expected = ds41_expected_expert_slab_bytes(slab_dt, dim, inter_dim);
  if (expected == 0 || slab_bytes != static_cast<uint64_t>(expected) || slab_bytes > max_slab_bytes) {
    return false;
  }
  if (is_vtq_dtype(slab_dt) && !has_vtq_staging) {
    return false;
  }
  const uint64_t sb_al = (slab_bytes + 255ULL) & ~255ULL;
  if (sb_al < slab_bytes || arena_used > arena_cap || sb_al > (arena_cap - arena_used)) {
    return false;
  }
  return true;
}

struct alignas(8) AuxHelloReq {
  uint32_t protocol_ver;
  uint32_t expert_dtype;
  int32_t dim;
  int32_t inter_dim;
  int32_t max_chunk;
  uint32_t session_flags;  // bit 0: StrictLossless, bit 1: QueryCaps
};
static_assert(sizeof(AuxHelloReq) == 24, "AuxHelloReq must be 24 bytes");

struct alignas(8) AuxCapsRespMsg {
  int32_t status;
  int32_t n_gpus;
  int32_t sm_arch[kMaxRemoteAuxGpus];
  uint64_t free_bytes[kMaxRemoteAuxGpus];
  uint64_t total_bytes[kMaxRemoteAuxGpus];
  int32_t max_slots[kMaxRemoteAuxGpus];
};
static_assert(sizeof(AuxCapsRespMsg) == 392, "AuxCapsRespMsg must be 392 bytes");

struct alignas(8) AuxCapsRespMsgExt {
  AuxCapsRespMsg base;
  uint32_t cap_flags;  // bit 0: kAuxCapPreloadX
  uint32_t reserved0;
};
static_assert(sizeof(AuxCapsRespMsgExt) == 400, "AuxCapsRespMsgExt must be 400 bytes");

struct alignas(8) AuxLoadBeginMsg {
  uint32_t expert_dtype;
  int32_t dim;
  int32_t inter_dim;
  int32_t n_layers;
  int32_t n_experts;
  int32_t max_chunk;
  int32_t total_assigned;
  int32_t reserved0;
  int32_t assigned_per_gpu[kMaxRemoteAuxGpus];
  uint64_t arena_bytes_per_gpu[kMaxRemoteAuxGpus];
  uint64_t max_slab_bytes;
};

struct alignas(8) AuxLoadBeginAckMsg {
  int32_t status;
  int32_t reserved0;
};
static_assert(sizeof(AuxLoadBeginAckMsg) == 8, "AuxLoadBeginAckMsg must be 8 bytes");

struct alignas(8) AuxLoadSlabMeta {
  int32_t gpu_idx;
  int32_t layer;
  int32_t expert;
  uint32_t slab_dtype;
  uint64_t slab_bytes;
};
static_assert(sizeof(AuxLoadSlabMeta) == 24, "AuxLoadSlabMeta must be 24 bytes");

struct alignas(8) AuxLoadAckMsg {
  int32_t status;
  int32_t loaded_experts;
  int32_t n_gpus;
  int32_t reserved0;
};
static_assert(sizeof(AuxLoadAckMsg) == 16, "AuxLoadAckMsg must be 16 bytes");

struct alignas(8) AuxExecReqMeta {
  int32_t layer;
  int32_t M;
  int32_t n_assigns;
  int32_t total_pairs;
  uint32_t flags;  // bit 0: return_fp16, bit 1: allow_w2_q8, bit 2: strict_lossless, bit 3: use_preloaded_x
  uint32_t reserved0;
};
static_assert(sizeof(AuxExecReqMeta) == 24, "AuxExecReqMeta must be 24 bytes");

struct alignas(8) AuxAssignDesc {
  int32_t expert;
  int32_t tok_off;
  int32_t n_tok;
  int32_t reserved;
};
static_assert(sizeof(AuxAssignDesc) == 16, "AuxAssignDesc must be 16 bytes");

struct alignas(8) AuxExecRespMeta {
  int32_t status;
  int32_t M;
  uint32_t flags;      // bit 0: is_fp16
  uint32_t reserved0;  // Worker execution time in microseconds (for VXDS_PROFILE=1)
};
static_assert(sizeof(AuxExecRespMeta) == 16, "AuxExecRespMeta must be 16 bytes");

struct alignas(8) AuxPreloadXMeta {
  int32_t layer;
  int32_t row_off;
  int32_t n_rows;
  int32_t total_M;
};
static_assert(sizeof(AuxPreloadXMeta) == 16, "AuxPreloadXMeta must be 16 bytes");

// Parse either legacy 392-byte AuxCapsRespMsg (old v2 worker -> cap_flags=0) or 400-byte AuxCapsRespMsgExt.
inline bool ds41_parse_aux_caps_resp(const void* data, size_t nbytes, RemoteAuxCaps* out_caps,
                                     int32_t* out_status = nullptr) {
  if (!data || !out_caps) return false;
  AuxCapsRespMsg base{};
  uint32_t cap_flags = 0u;
  int negotiated_vtq_cublas_min = -1;
  int negotiated_vtq_prefill_f16 = -1;
  if (nbytes == sizeof(AuxCapsRespMsg)) {
    std::memcpy(&base, data, sizeof(base));
  } else if (nbytes == sizeof(AuxCapsRespMsgExt)) {
    AuxCapsRespMsgExt ext{};
    std::memcpy(&ext, data, sizeof(ext));
    base = ext.base;
    cap_flags = ext.cap_flags;
    if ((cap_flags & kAuxCapVtqLayerMSplitK) != 0u) {
      negotiated_vtq_cublas_min = static_cast<int>(ext.reserved0 & 0xFFFFu);
    }
    if ((cap_flags & kAuxCapVtqPrefillF16Policy) != 0u) {
      negotiated_vtq_prefill_f16 = ((ext.reserved0 & kAuxCapsEchoVtqPrefillF16On) != 0u) ? 1 : 0;
    }
  } else {
    return false;
  }
  if (out_status) *out_status = base.status;
  if (base.status != 0 || base.n_gpus <= 0 || base.n_gpus > kMaxRemoteAuxGpus) return false;
  *out_caps = RemoteAuxCaps{};
  out_caps->n_gpus = base.n_gpus;
  out_caps->cap_flags = cap_flags;
  out_caps->negotiated_vtq_cublas_min = negotiated_vtq_cublas_min;
  out_caps->negotiated_vtq_prefill_f16 = negotiated_vtq_prefill_f16;
  for (int i = 0; i < base.n_gpus; ++i) {
    out_caps->sm_arch[i] = base.sm_arch[i];
    out_caps->free_bytes[i] = base.free_bytes[i];
    out_caps->total_bytes[i] = base.total_bytes[i];
    out_caps->max_slots[i] = base.max_slots[i];
  }
  return true;
}

// Codex R2 P1-C: Canonical wire payload byte-size helpers shared between production worker/client and tests.
inline uint64_t ds41_aux_preload_x_payload_bytes(int n_rows, int dim) {
  return sizeof(AuxPreloadXMeta) +
         static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(dim) * sizeof(uint16_t);
}
inline uint64_t ds41_aux_exec_req_payload_bytes(int M, int dim, int n_assigns, int total_pairs,
                                                bool use_preloaded_x) {
  const uint64_t xb = use_preloaded_x
                          ? 0ULL
                          : (static_cast<uint64_t>(M) * static_cast<uint64_t>(dim) * sizeof(uint16_t));
  return sizeof(AuxExecReqMeta) + xb +
         static_cast<uint64_t>(n_assigns) * sizeof(AuxAssignDesc) +
         static_cast<uint64_t>(total_pairs) * (sizeof(int32_t) + sizeof(float));
}
inline uint64_t ds41_aux_exec_resp_payload_bytes(int M, int dim, bool is_fp16) {
  return sizeof(AuxExecRespMeta) +
         static_cast<uint64_t>(M) * static_cast<uint64_t>(dim) * (is_fp16 ? sizeof(uint16_t) : sizeof(float));
}

// Codex R3 P0-4: Non-VTQ Q8 packing incompatibility bitmask (bit 0 = MXFP4_BLK32, bit 1 = NVFP3_BLK32).
// In `strict_lossless` mode on a legacy worker lacking `kAuxCapSafeMixedQ8`, splitting MXFP4 & NVFP3 into
// two separate RPCs changes FP32 summation order `(A+B)+C` vs `A+(B+C)`. Instead, prevent placing both
// incompatible non-VTQ dtypes on the same legacy remote worker GPU per layer!
inline constexpr uint8_t ds41_non_vtq_q8_bit(DType dt) {
  if (dt == DType::MXFP4_BLK32) return 1u;
  if (dt == DType::NVFP3_BLK32) return 2u;
  return 0u;
}

inline constexpr bool ds41_remote_worker_allows_vtq(DType session_max_dtype,
                                                    uint32_t worker_cap_flags,
                                                    bool strict_lossless,
                                                    bool vtq_prefill_f16_enabled = true) {
  // Codex R4 P0-2: Legacy worker without kAuxCapMixedVtqStaging allocates d_load_raw ONLY when
  // session_max_dtype is VTQ; assigning VTQ experts when session_max_dtype is non-VTQ would skip
  // canonical->QP swizzling and corrupt weights!
  if (!is_vtq_dtype(session_max_dtype) && ((worker_cap_flags & kAuxCapMixedVtqStaging) == 0u)) {
    return false;
  }
  // Codex R4 P0-3 + Codex R5 P0-2 + Codex R7 P0-2: Legacy worker without kAuxCapVtqLayerMSplitK,
  // kAuxCapVtqPrefillF16Policy, or (when FP16 prefill activations are enabled) kAuxCapStrictVtqF16OOM
  // can diverge Split-K4 rounding, FP16 vs VtqAct128 policy, or silently degrade on FP16 scratch OOM!
  if (strict_lossless) {
    if (((worker_cap_flags & kAuxCapVtqLayerMSplitK) == 0u) ||
        ((worker_cap_flags & kAuxCapVtqPrefillF16Policy) == 0u)) {
      return false;
    }
    if (vtq_prefill_f16_enabled && ((worker_cap_flags & kAuxCapStrictVtqF16OOM) == 0u)) {
      return false;
    }
  }
  return true;
}

inline constexpr bool ds41_remote_gpu_accepts_dtype(uint8_t existing_layer_mask,
                                                    DType candidate_dt,
                                                    DType session_max_dtype,
                                                    uint32_t worker_cap_flags,
                                                    bool strict_lossless,
                                                    bool vtq_prefill_f16_enabled = true) {
  if (is_vtq_dtype(candidate_dt)) {
    return ds41_remote_worker_allows_vtq(session_max_dtype, worker_cap_flags, strict_lossless, vtq_prefill_f16_enabled);
  }
  if (((worker_cap_flags & kAuxCapSafeMixedQ8) != 0u) || !strict_lossless) return true;
  const uint8_t bit = ds41_non_vtq_q8_bit(candidate_dt);
  if (bit == 0u) return true;
  return ((existing_layer_mask | bit) != 3u);
}

inline constexpr bool ds41_remote_gpu_accepts_dtype_on_legacy(uint8_t existing_layer_mask,
                                                              DType candidate_dt,
                                                              bool worker_supports_safe_mixed_q8,
                                                              bool strict_lossless) {
  if (worker_supports_safe_mixed_q8 || !strict_lossless) return true;
  const uint8_t bit = ds41_non_vtq_q8_bit(candidate_dt);
  if (bit == 0u) return true;  // VTQ uses dedicated VtqAct128 scratch; never collides with MXFP4/NVFP3.
  return ((existing_layer_mask | bit) != 3u);
}

// Validate a complete remote placement map: returns true iff any (layer, remote_gpu) holds BOTH
// MXFP4_BLK32 and NVFP3_BLK32 (which is forbidden on legacy workers in `strict_lossless` mode).
inline bool ds41_remote_aux_has_mixed_q8_conflict(int n_layers, int n_experts,
                                                  const std::vector<int8_t>& expert_gpu,
                                                  const std::vector<DType>& expert_dt,
                                                  int* out_layer = nullptr,
                                                  int* out_gpu = nullptr) {
  if (n_layers <= 0 || n_experts <= 0) return false;
  const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
  if (expert_gpu.size() < total || expert_dt.size() < total) return false;
  for (int l = 0; l < n_layers; ++l) {
    uint8_t mask[kMaxRemoteAuxGpus] = {};
    const size_t loff = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
    for (int e = 0; e < n_experts; ++e) {
      const int rg = static_cast<int>(expert_gpu[loff + static_cast<size_t>(e)]);
      if (rg < 0 || rg >= kMaxRemoteAuxGpus) continue;
      mask[rg] |= ds41_non_vtq_q8_bit(expert_dt[loff + static_cast<size_t>(e)]);
      if (mask[rg] == 3u) {
        if (out_layer) *out_layer = l;
        if (out_gpu) *out_gpu = rg;
        return true;
      }
    }
  }
  return false;
}

// Codex R2 P0-C: Detect when a request to a legacy worker (`!supports_safe_mixed_q8()`) would assign
// BOTH MXFP4_BLK32 and NVFP3_BLK32 experts onto the same remote GPU (which collides in old Pass-1 Q8 scratch).
// In non-strict mode this triggers a safe 2-RPC dtype-pure split; in `strict_lossless` mode mixed assignment
// on the same legacy remote GPU is forbidden at waterfill/load time to preserve exact `(A+B)+C` FP32 order.
inline bool ds41_remote_aux_needs_legacy_q8_split(int layer, int n_experts,
                                                  const std::vector<RemoteExpertAssign>& assigns,
                                                  const std::vector<int8_t>& expert_gpu,
                                                  const std::vector<DType>& expert_dt,
                                                  bool worker_supports_safe_mixed_q8) {
  if (worker_supports_safe_mixed_q8 || layer < 0 || n_experts <= 0 || assigns.empty()) return false;
  const size_t loff = static_cast<size_t>(layer) * static_cast<size_t>(n_experts);
  if (loff + static_cast<size_t>(n_experts) > expert_gpu.size() ||
      loff + static_cast<size_t>(n_experts) > expert_dt.size()) {
    return false;
  }
  uint8_t gpu_mask[kMaxRemoteAuxGpus] = {};  // bit 0: MXFP4_BLK32, bit 1: NVFP3_BLK32
  for (const auto& a : assigns) {
    if (a.n_tok() <= 0 || a.expert < 0 || a.expert >= n_experts) continue;
    const size_t key = loff + static_cast<size_t>(a.expert);
    const int g = static_cast<int>(expert_gpu[key]);
    if (g < 0 || g >= kMaxRemoteAuxGpus) continue;
    const DType dt = expert_dt[key];
    if (dt == DType::MXFP4_BLK32) gpu_mask[g] |= 1u;
    else if (dt == DType::NVFP3_BLK32) gpu_mask[g] |= 2u;
    if ((gpu_mask[g] & 3u) == 3u) return true;
  }
  return false;
}

// P0-1: Worker 2-pass prequant scheduling rule:
// - Pass 1 prequants ONLY VTQ (all VTQ_T2..T5 tiers share identical x_vtq / x_rot_f16 layout).
// - Pass 2 prequants each non-VTQ dtype (MXFP4_BLK32 [0,1,2,3], NVFP3_BLK32 [0,2,4,6]) right before
//   launching its own experts so incompatible Q8 packing layouts NEVER overwrite each other!
inline bool ds41_remote_aux_pass1_should_prequant(DType dt) {
  return is_vtq_dtype(dt);
}
inline bool ds41_remote_aux_pass2_should_prequant(DType dt) {
  return !is_vtq_dtype(dt);
}

// P1-1: Strict contiguous sequential row-range tracker for AuxPreloadX (rejects overlaps, gaps, non-zero starts).
struct AuxPreloadTracker {
  int layer = -1;
  int total_M = 0;
  int next_row = 0;
  bool valid = false;

  void reset() {
    layer = -1;
    total_M = 0;
    next_row = 0;
    valid = false;
  }

  bool can_accept_slice(int l, int row_off, int n_rows, int M) const {
    if (l < 0 || row_off < 0 || n_rows <= 0 || M <= 0 || row_off > M - n_rows) {
      return false;
    }
    if (row_off == 0) return true;
    return valid && layer == l && total_M == M && row_off == next_row;
  }

  bool accept_slice(int l, int row_off, int n_rows, int M) {
    if (!can_accept_slice(l, row_off, n_rows, M)) {
      reset();
      return false;
    }
    if (row_off == 0) {
      layer = l;
      total_M = M;
      next_row = n_rows;
      valid = true;
      return true;
    }
    next_row += n_rows;
    return true;
  }

  bool is_complete_for(int l, int M) const {
    return valid && layer == l && total_M == M && next_row == M && M > 0;
  }
};

struct RemoteAuxRpcTiming {
  double send_us = 0.0;
  double wait_us = 0.0;
  double worker_us = 0.0;
};

// P1-3: Session-scoped I/O error & timing state reset cleanly when starting a new session after prior thread join.
// Codex R8 P0-2: Immutable per-session precision policy locked at AuxHello completion.
// Prevents post-connect mutators (e.g. set_vtq_prefill_f16(false) after connecting to an R6 worker with
// vtq_prefill_f16=true) from bypassing capability checks while the worker's live session still uses FP16!
struct RemoteAuxSessionPolicy {
  bool locked = false;
  bool stale = false;
  bool strict_lossless = false;
  bool vtq_prefill_f16 = true;
  int vtq_cublas_min = 24;

  void reset() {
    locked = false;
    stale = false;
    strict_lossless = false;
    vtq_prefill_f16 = true;
    vtq_cublas_min = 24;
  }
  void lock_on_hello(bool strict_val, bool vtq_pf16_val, int vtq_min_val, int worker_echo_pf16) {
    locked = true;
    stale = false;
    strict_lossless = strict_val;
    // Conservative: if worker echoed vtq_prefill_f16=1, treat session FP16 as active even if client mismatches!
    vtq_prefill_f16 = vtq_pf16_val || (worker_echo_pf16 == 1);
    vtq_cublas_min = vtq_min_val;
  }
  bool invalidate_if_strict_changed(bool new_strict) {
    if (locked && new_strict != strict_lossless) {
      stale = true;
      return true;
    }
    return false;
  }
  bool invalidate_if_vtq_pf16_changed(bool new_pf16) {
    if (locked && new_pf16 != vtq_prefill_f16) {
      stale = true;
      return true;
    }
    return false;
  }
  bool invalidate_if_vtq_min_changed(int new_min_clamped) {
    if (locked && new_min_clamped != vtq_cublas_min) {
      stale = true;
      return true;
    }
    return false;
  }
  bool is_valid() const { return locked && !stale; }
};

// Codex R9 P1-1: Verify queued/in-flight RemoteAux command generation still matches live session policy.
inline constexpr bool ds41_remote_aux_cmd_gen_valid(bool session_policy_valid,
                                                    uint64_t live_policy_gen,
                                                    uint64_t cmd_policy_gen) {
  return session_policy_valid && (live_policy_gen == cmd_policy_gen);
}

// Codex R10 P1-1: Verify no policy setter mutated RemoteAuxClient while connect_and_probe() was mid-AuxHello.
inline constexpr bool ds41_remote_aux_connect_gen_valid(uint64_t live_policy_gen,
                                                        uint64_t connect_start_gen) {
  return live_policy_gen == connect_start_gen;
}

// Codex R11 P1-2: Normalize effective VTQ policy overrides (raw override vs default) BEFORE comparing
// for policy_gen bumps, so idempotent calls (e.g. set_vtq_cublas_min_nt(24) when default is already 24,
// or set_vtq_prefill_f16(true) when default is already true) NEVER spuriously invalidate in-flight RPCs!
inline constexpr int ds41_remote_aux_effective_vtq_min_nt(int raw_override, int default_min_nt) {
  const int v = (raw_override >= 0) ? raw_override : default_min_nt;
  return (v < 0) ? 0 : ((v > 65535) ? 65535 : v);
}

inline constexpr bool ds41_remote_aux_effective_vtq_prefill_f16(int raw_override, bool default_pf16) {
  return (raw_override >= 0) ? (raw_override != 0) : default_pf16;
}

// Codex R10 P1-2 + R11 P1-3: Unconditional preload drain predicate — MUST keep waiting until either
// `done_ep >= preload_enqueued_ep` OR `io_thread_exited == true` (NEVER wake up early on `stop == true`
// before io_thread has actually exited / finished touching caller `x_fp16`!).
inline constexpr bool ds41_remote_aux_needs_preload_drain(uint64_t preload_enqueued_ep,
                                                          uint64_t done_ep,
                                                          bool io_thread_exited) {
  return (!io_thread_exited) && (preload_enqueued_ep > 0ULL) && (done_ep < preload_enqueued_ep);
}

struct RemoteAuxIoSessionState {
  bool io_ok = true;
  std::string io_err;
  double pending_preload_send_us = 0.0;
  RemoteAuxRpcTiming last_timing{};

  void reset_for_new_session() {
    io_ok = true;
    io_err.clear();
    pending_preload_send_us = 0.0;
    last_timing = RemoteAuxRpcTiming{};
  }
  void fail(const std::string& msg) {
    io_ok = false;
    io_err = msg;
  }
};

// Canonical RemoteAux FP16 return policy: strict_lossless ALWAYS requires exact FP32 (never FP16 rounding).
inline bool remote_aux_should_return_fp16(bool strict_lossless, bool force_fp32, int M) {
  return (!strict_lossless) && (!force_fp32) && (M >= 64);
}

// Build authoritative per-request RemoteAux execution flags sent from primary to worker.
// Strict/lossless sessions ALWAYS clear ReturnFp16 and AllowW2Q8 and assert StrictLossless.
inline uint32_t remote_aux_build_exec_flags(bool strict_lossless, bool force_fp32,
                                            bool allow_w2_q8, int M) {
  uint32_t flags = 0u;
  if (remote_aux_should_return_fp16(strict_lossless, force_fp32, M)) {
    flags |= kAuxExecFlagReturnFp16;
  }
  if (strict_lossless) {
    flags |= kAuxExecFlagStrictLossless;
  } else if (allow_w2_q8) {
    flags |= kAuxExecFlagAllowW2Q8;
  }
  return flags;
}

// Resolve effective worker W2-Q8 compute policy strictly from primary's session + request flags.
// Worker-local `VXDS_W2_Q8` env MUST NEVER override the primary's precision mode (especially `--mode lossless`).
inline bool remote_aux_worker_effective_w2_q8(bool session_strict_lossless,
                                              uint32_t req_flags,
                                              bool worker_env_w2_q8) {
  (void)worker_env_w2_q8;
  if (session_strict_lossless || ((req_flags & kAuxExecFlagStrictLossless) != 0u)) {
    return false;
  }
  return (req_flags & kAuxExecFlagAllowW2Q8) != 0u;
}

// Authoritative per-GPU VRAM reserve on RemoteAux workers (shared by worker probe & master waterfill!).
// Covers d_x/d_y for max_chunk (up to super-chunk M=2048+), bounded scratch_inter (<= 2048 rows = 18 MiB),
// DevVtqScratch (x_vtq + x_rot_f16 + mid_rot_f16 + mid_vtq), load staging, and cuBLAS/runtime margin.
inline uint64_t remote_aux_gpu_reserve_bytes(DType max_dt, int dim, int inter_dim, int max_chunk,
                                             uint64_t max_slab_bytes, bool has_vtq_experts = false) {
  const uint64_t m_cap = static_cast<uint64_t>((max_chunk > 64) ? max_chunk : 64);
  const uint64_t xy_bytes = m_cap * static_cast<uint64_t>(dim) * (sizeof(uint16_t) + sizeof(float));
  const uint64_t raw_pairs = m_cap * static_cast<uint64_t>(Config::kNumExpertsPerTok);
  const uint64_t scr_rows = (raw_pairs < 2048ULL) ? raw_pairs : 2048ULL;
  const uint64_t inter_scratch = scr_rows * static_cast<uint64_t>(inter_dim) * sizeof(float);
  const bool need_vtq = is_vtq_dtype(max_dt) || has_vtq_experts;
  const uint64_t vtq_scratch = need_vtq
                                   ? (m_cap * static_cast<uint64_t>(dim) * 4ULL +
                                      scr_rows * static_cast<uint64_t>(inter_dim) * 4ULL)
                                   : 0ULL;
  const uint64_t load_stage_b = need_vtq ? (2ULL * max_slab_bytes) : 0ULL;
  return (192ULL << 20) + xy_bytes + inter_scratch + vtq_scratch + load_stage_b;
}

// Per-RPC timeout in ms (default 30000 ms, overridable via VXDS_REMOTE_AUX_TIMEOUT_MS).
inline int remote_aux_timeout_ms_env() {
  if (const char* env = std::getenv("VXDS_REMOTE_AUX_TIMEOUT_MS"); env != nullptr && env[0] != '\0') {
    char* endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp != env && *endp == '\0' && v > 0 && v <= 3600000L) {
      return static_cast<int>(v);
    }
  }
  return 30000;
}

struct RemoteAuxWorkerConfig {
  std::string bind_ip = "0.0.0.0";
  uint16_t port = 29410;
  std::vector<int> gpu_ids;  // empty = auto-detect all sm_70+ GPUs
  bool once = false;         // true = exit after first client disconnects
};

// Parse "HOST:PORT" or "HOST" (default port 29410).
bool parse_aux_peer_spec(const std::string& spec, std::string* out_host, uint16_t* out_port);

// Persistent worker daemon entry point (`vx ds41-aux-worker`).
bool run_remote_aux_worker(const RemoteAuxWorkerConfig& cfg, std::string* err = nullptr);

class RemoteAuxClient {
 public:
  RemoteAuxClient();
  ~RemoteAuxClient();
  RemoteAuxClient(const RemoteAuxClient&) = delete;
  RemoteAuxClient& operator=(const RemoteAuxClient&) = delete;

  // Connect to remote worker over 40GbE QSFP and query per-GPU HBM2 capacities.
  bool connect_and_probe(const std::string& host, uint16_t port,
                         DType expert_dtype, int dim, int inter_dim, int max_chunk,
                         std::string* err = nullptr);

  // Stream assigned experts (`remote_gpu_of_expert[(l - l_begin) * 384 + e] >= 0`) over 40GbE into worker HBM2 VRAM
  // and launch persistent async I/O thread.
  bool load_experts(const VxdsShard& shard, int l_begin, int l_end,
                    DType expert_dtype, const std::vector<int8_t>& remote_gpu_of_expert,
                    std::string* err = nullptr);

  // Pipelined async activation slice preload during Phase-1 prefill: streams [row_off .. row_off + n_rows)
  // straight into remote worker pinned RAM + GPU HBM2 VRAM while Attention runs on primary!
  // Caller MUST keep `x_slice_fp16` valid until `wait_and_accumulate` or `flush_preloads` completes.
  void preload_x_slice_async(int layer, int row_off, int n_rows, int total_M, const uint16_t* x_slice_fp16);

  // Wait for any queued `preload_x_slice_async` frames to finish transmitting (safe no-op if none pending).
  bool flush_preloads(std::string* err = nullptr);

  // Non-blocking async dispatch: wakes persistent I/O thread to scatter-send `AuxExecReq` and await `AuxExecResp`.
  // When `preloaded_rows == M`, sends only routing descriptors (`kAuxExecFlagUsePreloadedX`, 0 activation wire bytes!).
  // Caller MUST keep `x_fp16` valid until `wait_and_accumulate` returns!
  void dispatch_async(int layer, int M, const uint16_t* x_fp16,
                      const std::vector<RemoteExpertAssign>& assigns,
                      int preloaded_rows = 0);

  // Wait for `AuxExecResp` and AVX2-accumulate (or copy if `!accumulate`) into `dst_f32[0..n_elems-1]`.
  bool wait_and_accumulate(float* dst_f32, size_t n_elems, bool accumulate, std::string* err = nullptr);

  // Exact per-RPC timing of the most recent completed RemoteAux call (for VXDS_PROFILE=1).
  RemoteAuxRpcTiming last_rpc_timing() const;

  void shutdown();

  void set_rpc_timeout_ms(int timeout_ms);
  int rpc_timeout_ms() const;
  void set_strict_lossless(bool strict);
  bool strict_lossless() const;
  void set_allow_w2_q8(bool allow);
  bool allow_w2_q8() const;
  void set_has_vtq_model(bool has_vtq);
  void set_vtq_cublas_min_nt(int min_nt);
  void set_vtq_prefill_f16(bool enabled);

  bool is_connected() const;
  bool is_ready() const;
  bool is_rdma() const;
  bool supports_preload_x() const;
  bool supports_safe_mixed_q8() const;
  bool supports_mixed_vtq_staging() const;
  bool supports_vtq_layer_m_split_k() const;
  bool supports_vtq_prefill_f16_policy() const;
  bool supports_strict_vtq_f16_oom() const;
  const char* transport_name() const;
  const RemoteAuxCaps& caps() const;
  int loaded_experts() const;
  const std::string& peer_label() const;
  const RemoteAuxStats& stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::ds41
