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

// Wire session & execution policy flags (protocol v2+):
inline constexpr uint32_t kAuxHelloFlagStrictLossless = 1u << 0;
inline constexpr uint32_t kAuxExecFlagReturnFp16      = 1u << 0;
inline constexpr uint32_t kAuxExecFlagAllowW2Q8       = 1u << 1;
inline constexpr uint32_t kAuxExecFlagStrictLossless  = 1u << 2;
inline constexpr uint32_t kAuxExecFlagUsePreloadedX   = 1u << 3;

struct RemoteAuxRpcTiming {
  double send_us = 0.0;
  double wait_us = 0.0;
  double worker_us = 0.0;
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
                                             uint64_t max_slab_bytes) {
  const uint64_t m_cap = static_cast<uint64_t>((max_chunk > 64) ? max_chunk : 64);
  const uint64_t xy_bytes = m_cap * static_cast<uint64_t>(dim) * (sizeof(uint16_t) + sizeof(float));
  const uint64_t raw_pairs = m_cap * static_cast<uint64_t>(Config::kNumExpertsPerTok);
  const uint64_t scr_rows = (raw_pairs < 2048ULL) ? raw_pairs : 2048ULL;
  const uint64_t inter_scratch = scr_rows * static_cast<uint64_t>(inter_dim) * sizeof(float);
  const uint64_t vtq_scratch = is_vtq_dtype(max_dt)
                                   ? (m_cap * static_cast<uint64_t>(dim) * 4ULL +
                                      scr_rows * static_cast<uint64_t>(inter_dim) * 4ULL)
                                   : 0ULL;
  const uint64_t load_stage_b = is_vtq_dtype(max_dt) ? (2ULL * max_slab_bytes) : 0ULL;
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

  bool is_connected() const;
  bool is_ready() const;
  bool is_rdma() const;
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
