#pragma once
// Pure host-side DFlash2 / DMTP tap configuration and discrete bucket-aware cutoff policy.
// Compiled into vxspec (host library) so both the CUDA runtime (`src/spec/dflash2_cuda.cu`)
// and host-only CI / ASan unit tests exercise the exact same policy math.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "platform/platform.h"

namespace vx::spec::dflash2 {

inline constexpr int kNumTapLayers = 5;
inline constexpr uint64_t kMaxKvCacheBudgetBytes = 4ULL << 30;      // 4 GiB KV budget cap matching dflash2_engine.cuh
inline constexpr uint64_t kPrefer128kVramBytes = 10ULL << 30;       // < 10 GiB uses 64K vocab + auto Q4=2
inline constexpr uint64_t kAutoQ4MaxVramBytes = kPrefer128kVramBytes;
inline constexpr uint64_t kAutoHostEmbMaxVramBytes = 13'500'000'000ULL;  // <= 13.5 GB keeps token_embd/codebooks in mapped RAM
inline constexpr int kHeadInitChunkRows = 4096;  // streaming chunk size (multiple of 16) for output head dequant+pack

// Dynamic model-footprint context for model-aware VRAM tiering (zero hardcoded GPU-size walls).
// When `total_model_vram_bytes > 0`, drafter memory policies (host_emb, host_cb, q4, 128k vs 64k)
// derive purely from available VRAM vs actual loaded model footprint + overhead:
//   - Surplus (avail >= total_model + overhead + draft_full): keeps everything in GPU HBM/VRAM.
//   - Offloading/Tight (avail < total_full): moves zero-loss tables (emb + codebooks) to mapped RAM.
//   - Critically squeezed (avail for experts < 25% of routed experts, or non-expert overflows):
//     enables Q4 drafter + 64K compact head (target verification stays strictly lossless).
struct ModelFootprintHint {
  uint64_t total_model_vram_bytes = 0;   // dense + routed_expert on this rank/stage (0 = unknown/standalone)
  uint64_t dense_bytes = 0;              // fixed dense + head weights on this rank/stage
  uint64_t routed_expert_bytes = 0;      // routed MoE experts on this rank/stage (0 for dense models)
  uint64_t non_draft_overhead_bytes = 0; // KV + recurrent state + prefill WS + runtime (0 = default estimate)
};

// Sliding-window ring-buffer capacity for DFlash2/DMTP KV cache:
// When `sliding_window > 0`, caps physical KV storage to the smallest power-of-2 >= sliding_window + 512
// (e.g. 4096 for window=2048, giving 2048 tokens of rollback cushion while saving 63-315 MB/slot at 16K-64K).
inline int kv_ring_capacity(int max_ctx, int sliding_window = 2048) {
  const int eff_ctx = std::max(1, max_ctx);
  if (sliding_window <= 0) return eff_ctx;
  const int need = sliding_window + 512;
  int ring = 1;
  while (ring < need && ring < (1 << 20)) ring <<= 1;
  return (eff_ctx > ring) ? ring : eff_ctx;
}

// Exact per-slot fp16 KV cache footprint of a DFlash2 / DMTP draft engine.
// Pass `sliding_window > 0` to apply ring-buffer clamping; 0 = full `max_ctx`.
inline uint64_t kv_bytes_per_slot(int layers, int kv_heads, int head_dim, int max_ctx, int sliding_window = 0) {
  const uint64_t l = static_cast<uint64_t>(std::max(1, layers));
  const uint64_t kv_dim = static_cast<uint64_t>(std::max(1, kv_heads)) *
                          static_cast<uint64_t>(std::max(1, head_dim));
  const uint64_t ctx = static_cast<uint64_t>(kv_ring_capacity(max_ctx, sliding_window));
  return l * 2ull * ctx * kv_dim * 2ull;
}

inline bool iequals_ascii(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
    if (la != lb) return false;
  }
  return true;
}

// Effective draft-device VRAM honoring VX_SIM_STAGE_VRAM_GB / VX_SIM_VRAM_GB.
inline uint64_t effective_draft_vram_bytes(int dev_idx, uint64_t phys_vram_b) {
  const char* sv = std::getenv("VX_SIM_STAGE_VRAM_GB");
  if (!sv || !*sv) sv = std::getenv("VX_SIM_VRAM_GB");
  if (!sv || !*sv) return phys_vram_b;
  std::vector<double> vals;
  const char* p = sv;
  while (*p) {
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    if (end == p) { ++p; continue; }
    vals.push_back(v);
    p = end;
    while (*p == ',' || *p == ';' || *p == '/' || *p == ' ') ++p;
  }
  if (vals.empty()) return phys_vram_b;
  const size_t idx = (dev_idx >= 0 && static_cast<size_t>(dev_idx) < vals.size())
                         ? static_cast<size_t>(dev_idx)
                         : vals.size() - 1;
  if (!std::isfinite(vals[idx]) || vals[idx] <= 0.0) return phys_vram_b;
  const double scaled = std::min(vals[idx] * 1073741824.0, static_cast<double>(1ULL << 52));
  const uint64_t sim_b = static_cast<uint64_t>(scaled);
  return phys_vram_b > 0 ? std::min(phys_vram_b, sim_b) : sim_b;
}

// Shared Q4 activation gate between host planner and CUDA loader (`dflash2_engine.cuh`):
// Q4 requires Volta+ (`cc_major >= 7`); Pascal `sm_61` (`cc_major < 7`) falls back to Q8/FP16.
inline int resolve_q4_mode(int req_q4_mode, int cc_major) {
  return (cc_major > 0 && cc_major < 7) ? 0 : req_q4_mode;
}

// Dynamic model-aware VRAM pressure predicates.
inline bool auto_offload_draft_tables(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  if (draft_vram_bytes == 0) return false;
  if (hint.total_model_vram_bytes > 0) {
    const uint64_t overhead = hint.non_draft_overhead_bytes > 0 ? hint.non_draft_overhead_bytes : 2'200'000'000ULL;
    const uint64_t draft_full_est = 1'600'000'000ULL;
    const uint64_t full_need = hint.total_model_vram_bytes + overhead + draft_full_est;
    return draft_vram_bytes < full_need;
  }
  return draft_vram_bytes <= kAutoHostEmbMaxVramBytes;
}

inline bool auto_compact_draft_weights(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  if (draft_vram_bytes == 0) return false;
  if (hint.total_model_vram_bytes > 0) {
    const uint64_t overhead = hint.non_draft_overhead_bytes > 0 ? hint.non_draft_overhead_bytes : 2'200'000'000ULL;
    const uint64_t draft_after_host_tables = 600'000'000ULL;
    const uint64_t non_expert = hint.dense_bytes + overhead + draft_after_host_tables;
    if (draft_vram_bytes <= non_expert) return true;
    if (hint.routed_expert_bytes == 0) return false;  // dense model fits with headroom
    const uint64_t exp_avail = draft_vram_bytes - non_expert;
    return static_cast<double>(exp_avail) < 0.25 * static_cast<double>(hint.routed_expert_bytes);
  }
  return draft_vram_bytes < kAutoQ4MaxVramBytes;
}

inline bool auto_prefer_128k_vocab(uint64_t draft_vram_bytes, const ModelFootprintHint& hint = {}) {
  return !auto_compact_draft_weights(draft_vram_bytes, hint);
}

// Runtime Q4 mode (`VX_DFLASH2_Q4`): explicit integer always overrides; when unset or "auto",
// auto-selects Q4=2 on Volta+ when the loaded model + overhead leaves tight VRAM headroom (unless Q8 is disabled).
// Also promotes lossless Q4=2 under MoE offload when expert coverage < 75% (or < 95% for DMTP).
inline int env_q4_mode(int cc_major = 8, uint64_t draft_vram_bytes = 0, bool allow_auto_q4 = true,
                       const ModelFootprintHint& hint = {}, bool is_dmtp = false) {
  int q4_mode = 0;
  bool auto_q4 = allow_auto_q4 && auto_compact_draft_weights(draft_vram_bytes, hint);
  if (!auto_q4 && allow_auto_q4 && draft_vram_bytes > 0 && hint.routed_expert_bytes > 0) {
    const uint64_t overhead = hint.non_draft_overhead_bytes > 0 ? hint.non_draft_overhead_bytes : 2'200'000'000ULL;
    const uint64_t draft_est = is_dmtp ? 1'200'000'000ULL : 700'000'000ULL;
    const uint64_t non_expert = hint.dense_bytes + overhead + draft_est;
    const uint64_t exp_avail = (draft_vram_bytes > non_expert) ? (draft_vram_bytes - non_expert) : 0ULL;
    const double cov = static_cast<double>(exp_avail) / static_cast<double>(hint.routed_expert_bytes);
    const double q4_thr = is_dmtp ? 0.95 : 0.75;
    if (cov < q4_thr) auto_q4 = true;
  }
  if (const char* q4 = std::getenv("VX_DFLASH2_Q4"); q4 && *q4) {
    if (iequals_ascii(q4, "auto")) {
      q4_mode = auto_q4 ? 2 : 0;
    } else {
      q4_mode = std::atoi(q4);
    }
  } else if (auto_q4) {
    q4_mode = 2;
  }
  return resolve_q4_mode(q4_mode, cc_major);
}

// Zero-copy pinned-host input embedding table (`VX_DFLASH2_HOST_EMB`):
// Each draft round reads only 2-3 rows (~4-6 KB) from token_embd; keeping the 540-675 MB table in mapped
// pinned RAM frees VRAM whenever the loaded model exceeds available VRAM, while surplus GPUs keep it in HBM.
inline bool env_host_emb(uint64_t draft_vram_bytes = 0, const ModelFootprintHint& hint = {}) {
  if (const char* he = std::getenv("VX_DFLASH2_HOST_EMB"); he && *he) {
    if (iequals_ascii(he, "auto")) {
      return auto_offload_draft_tables(draft_vram_bytes, hint);
    }
    if (iequals_ascii(he, "0") || iequals_ascii(he, "off") || iequals_ascii(he, "false") || iequals_ascii(he, "no")) {
      return false;
    }
    if (iequals_ascii(he, "1") || iequals_ascii(he, "on") || iequals_ascii(he, "true") || iequals_ascii(he, "yes")) {
      return true;
    }
    return std::atoi(he) != 0;
  }
  return auto_offload_draft_tables(draft_vram_bytes, hint);
}

// Zero-copy pinned-host candidate selector codebooks (`VX_DFLASH2_HOST_CB`):
// pred_cb + succ_cb (254 MB) read at most ~131 KB per B=16 round; keeping them in mapped pinned RAM
// frees 254 MB bit-identically whenever the loaded model exceeds available VRAM, while surplus GPUs keep them in HBM.
inline bool env_host_cb(uint64_t draft_vram_bytes = 0, const ModelFootprintHint& hint = {}) {
  if (const char* hc = std::getenv("VX_DFLASH2_HOST_CB"); hc && *hc) {
    if (iequals_ascii(hc, "auto")) {
      return auto_offload_draft_tables(draft_vram_bytes, hint);
    }
    if (iequals_ascii(hc, "0") || iequals_ascii(hc, "off") || iequals_ascii(hc, "false") || iequals_ascii(hc, "no")) {
      return false;
    }
    if (iequals_ascii(hc, "1") || iequals_ascii(hc, "on") || iequals_ascii(hc, "true") || iequals_ascii(hc, "yes")) {
      return true;
    }
    return std::atoi(hc) != 0;
  }
  return auto_offload_draft_tables(draft_vram_bytes, hint);
}

// Lossless DMTP Native MTP diet activation predicate (M6.2):
// Activates on single-GPU MoE offload (expert coverage < 95%) when co-resident DMTP + embedded MTP compete for VRAM,
// sharing target lm_head + compact mtp_rows + 3/8 LRU mtp_resident (~850-950 MB reclaimed for S3 experts).
// Never activates on All-VRAM GPUs (coverage >= 95%) or dense models.
inline bool should_enable_dmtp_diet(uint64_t eff_vram_bytes, uint64_t dense_bytes,
                                    uint64_t routed_expert_bytes, uint64_t mtp_bytes,
                                    uint64_t non_expert_overhead_bytes) {
  if (eff_vram_bytes == 0 || routed_expert_bytes == 0 || mtp_bytes == 0) return false;
  const uint64_t fixed = dense_bytes + mtp_bytes + non_expert_overhead_bytes;
  if (eff_vram_bytes <= fixed) return true;
  const double cov = static_cast<double>(eff_vram_bytes - fixed) / static_cast<double>(routed_expert_bytes);
  return cov < 0.95;
}

struct TapConfig {
  std::array<int, kNumTapLayers> layers = {5, 15, 25, 35, 45};
  bool attn_mix = false;

  int slot_for_layer(int layer) const {
    for (int i = 0; i < kNumTapLayers; ++i)
      if (layers[static_cast<size_t>(i)] == layer) return i;
    return -1;
  }
  bool is_tap_layer(int layer) const { return slot_for_layer(layer) >= 0; }
  bool is_last_tap_layer(int layer) const { return layers[kNumTapLayers - 1] == layer; }
};

struct TapConfigInputs {
  int hidden_size = 0;
  int target_body_layers = 0;
  std::string env_tap_mode;
  std::string env_tap_layers;
  bool have_model_cfg = false;
  bool cfg_has_tap_attn_mix = false;
  bool cfg_tap_attn_mix = false;
  std::array<int, kNumTapLayers> cfg_tap_layers = {5, 15, 25, 35, 45};
};

// Resolves tap mode (attn_mix vs hc4_mean) and the 5 tap layer indices from env overrides,
// checkpoint config.json metadata, and model-architecture defaults; throws std::runtime_error
// on malformed env values, out-of-range layer indices, or non-strictly-ascending layers.
TapConfig resolve_tap_config_from_inputs(const TapConfigInputs& in);

struct DmtpBucketCostParams {
  bool dmtp_full = false;
  int cutoff_mode = 2;  // 2 = discrete bucket expected-tok/ms optimizer, else cumulative cutoff
  bool dmtp_bucket_cost = true;
  bool legacy_cost = false;
  bool b12_on = false;
  bool offload_mode = false;  // true under S3 PCIe offload (exp_cov < 0.85): piecewise-linear per live row
  float r2_ms = 12.1f;
  float r3_ms = 0.0f;   // 0 = fall back to r4_ms (legacy callers without R=3 bucket)
  float r4_ms = 14.3f;
  float r8_ms = 17.6f;
  float r12_ms = 0.0f;  // 0 = fall back to r16_ms (legacy callers without R=12 bucket)
  float r16_ms = 23.8f;
  float t0_ms = 9.0f;
  float trow_ms = 0.85f;
  float gamma = 1.0f;
  float cutoff = 0.05f;
  double draft_wait_ms = 1.0;
};

// Online EWMA tracker for target verify bucket latencies {R<=2, R=3, R=4, R<=8, R<=12, R>12}.
// Respects explicit env overrides (env_locked[i]).
// - When offload_mode == false (All-VRAM 4x/6x V100): smooth spike-winsorized EWMA (zero 2-sample snapping or rescaling).
// - When offload_mode == true (S3 PCIe offload, exp_cov < 0.85): 2-sample spike-safe snap, proportional unobserved
//   bucket rescaling, and piecewise-linear per-live-row cost interpolation.
struct DmtpBucketEwma {
  static constexpr int kNumBuckets = 6;  // 0: R<=2, 1: R=3, 2: R=4, 3: R<=8, 4: R<=12, 5: R>12
  float r_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  float prior_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  float first_obs[kNumBuckets] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t count[kNumBuckets] = {0, 0, 0, 0, 0, 0};
  bool env_locked[kNumBuckets] = {false, false, false, false, false, false};
  bool offload_mode = false;
  double offload_cov = 1.0;
  float alpha = 0.08f;

  static int bucket_index(int r_rows) {
    if (r_rows <= 2) return 0;
    if (r_rows == 3) return 1;
    if (r_rows <= 4) return 2;
    if (r_rows <= 8) return 3;
    if (r_rows <= 12) return 4;
    return 5;
  }

  static int bucket_index_offload(int live_rows) {
    if (live_rows <= 2) return 0;
    if (live_rows == 3) return 1;
    if (live_rows <= 5) return 2;
    if (live_rows <= 9) return 3;
    if (live_rows <= 13) return 4;
    return 5;
  }

  void init(float r2, float r3, float r4, float r8, float r16,
            bool lock2 = false, bool lock3 = false, bool lock4 = false,
            bool lock8 = false, bool lock16 = false,
            float r12 = 0.0f, bool lock12 = false);
  void configure_offload(double exp_cov, bool force_enable = false, bool force_disable = false);
  void observe(int r_bucket, double verify_ms, int live_rows = 0);
  void fill_params(DmtpBucketCostParams& p) const;
  double estimate_rows_ms(int rows) const;
};

double eval_bucket_cost_ms(const DmtpBucketCostParams& p, int rows);

// Computes the optimal number of DMTP continuation tokens (0..lim) to append after MTP T1.
// `raw_toks` and `raw_probs` must each have at least `lim` elements.
int choose_dmtp_ext_len(const DmtpBucketCostParams& p,
                        float t1_prob,
                        const int32_t* raw_toks,
                        const float* raw_probs,
                        int lim,
                        int32_t eos_token);

// A zero-extra-latency sibling branch placed in an unused slot of the already-chosen verify bucket.
// `chain_ext_idx` in [0, n_ext): attaches `token` as a rank-2 sibling of `ext[chain_ext_idx]`
// (i.e. child of chain node `1 + chain_ext_idx`, where node 0=root, node 1=T1, node 2=ext[0], ...).
struct DmtpFreeSlotBranch {
  int chain_ext_idx = 0;
  int32_t token = -1;
  float path_q = 0.0f;
  float ev = 0.0f;
};

// Selects up to `min(free_slots, max_branches)` highest-EV rank-2 sibling branches that fit
// inside the chosen verify bucket `verify_bucket_rows` without crossing to a larger bucket.
std::vector<DmtpFreeSlotBranch> choose_dmtp_free_slot_branches(
    float t1_prob,
    const int32_t* ext_toks,
    const float* ext_probs,
    const int32_t* alt_toks,
    const float* alt_probs,
    int n_ext,
    int verify_bucket_rows,
    int max_branches,
    float gamma,
    float min_branch_ev,
    int32_t eos_token);

struct DmtpBatchItemPolicy {
  float t1_prob = 0.0f;
  const int32_t* raw_toks = nullptr;
  const float* raw_probs = nullptr;
  int lim = 0;
  int32_t eos_token = -1;
  float gamma = 1.0f;
};

// Jointly optimizes per-request continuation lengths across N concurrent requests sharing ONE
// target verify bucket R in {2..max_total_rows} (exact globally optimal greedy knapsack per bucket).
std::vector<int> choose_dmtp_batch_ext_lens(
    const std::vector<DmtpBatchItemPolicy>& items,
    const DmtpBucketEwma& batch_ewma,
    int max_total_rows,
    double draft_exec_ms,
    bool dmtp_full,
    int cutoff_mode,
    float cutoff);

struct DeviceAssignment {
  int dev1 = -1;  // >= 0 explicit VX_DFLASH2_DEVICE (first entry when comma-separated), else -1 (= target_dev)
  int dev2 = -1;  // >= 0 explicit VX_DFLASH2_DEVICE2 when worker && async && !tap_dir, else -1
  std::vector<int> dev1_list;     // active primary drafter device(s) for this query (single pinned GPU inside replica scope)
  std::vector<int> pool_devices;  // full comma-separated VX_DFLASH2_DEVICE pool so dev2 never overlaps another replica's primary GPU

  int resolved_dev1(int target_dev) const { return (dev1 >= 0) ? dev1 : target_dev; }
  bool primary_on(int dev, int target_dev) const {
    if (!dev1_list.empty()) {
      return std::find(dev1_list.begin(), dev1_list.end(), dev) != dev1_list.end();
    }
    return dev == resolved_dev1(target_dev);
  }
  int resolved_dev2(int target_dev) const {
    const int d1 = resolved_dev1(target_dev);
    const bool in_pool = std::find(pool_devices.begin(), pool_devices.end(), dev2) != pool_devices.end();
    return (dev2 >= 0 && dev2 != d1 && dev2 != target_dev && !in_pool && !primary_on(dev2, target_dev)) ? dev2 : -1;
  }
  bool secondary_on(int dev, int target_dev) const {
    const int d2 = resolved_dev2(target_dev);
    return d2 >= 0 && dev == d2;
  }
};

// Thread-local pinned drafter GPU ID active during a replica's GpuBackend constructor and wake() so VRAM planners
// and dflash2_cuda::create_session agree on the exact replica GPU.
inline int& tls_pinned_draft_device() noexcept {
  thread_local int dev = -1;
  return dev;
}

inline bool parse_device_id_list(const char* s, std::vector<int>& out_list, int max_exclusive = 1024) {
  out_list.clear();
  if (!s || !*s) return false;
  const char* p = s;
  while (true) {
    while (*p == ' ' || *p == '\t') ++p;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || errno == ERANGE || v < 0 || v >= static_cast<long>(max_exclusive)) {
      out_list.clear();
      return false;
    }
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' && *end != ',') {
      out_list.clear();
      return false;
    }
    out_list.push_back(static_cast<int>(v));
    if (*end == '\0') break;
    p = end + 1;
  }
  return !out_list.empty();
}

inline DeviceAssignment parse_device_assignment_strs(const char* dev1_str, const char* dev2_str, bool allow_dev2 = true) {
  DeviceAssignment out;
  std::vector<int> list1;
  if (parse_device_id_list(dev1_str, list1)) {
    out.pool_devices = list1;
    out.dev1_list = std::move(list1);
    out.dev1 = out.dev1_list.front();
  }
  if (allow_dev2 && dev2_str && *dev2_str) {
    std::vector<int> list2;
    if (parse_device_id_list(dev2_str, list2) && list2.size() == 1 &&
        std::find(out.pool_devices.begin(), out.pool_devices.end(), list2[0]) == out.pool_devices.end()) {
      out.dev2 = list2[0];
    }
  }
  return out;
}

// Shared device placement resolver matching dflash2_cuda.cu (single ID, comma-separated pool, or replica-pinned GPU).
inline DeviceAssignment resolve_env_device_assignment() {
  const auto tap_dir = vx::platform::env_utf8("VX_DFLASH2_TAP_DIR");
  const char* wk_env = std::getenv("VX_DFLASH2_WORKER");
  const char* ap_env = std::getenv("VX_DFLASH2_ASYNC");
  const bool worker_on = (!wk_env || !*wk_env) ? true : (std::atoi(wk_env) != 0);
  const bool async_on = (!ap_env || !*ap_env) ? true : (std::atoi(ap_env) != 0);
  const bool tap_off = (!tap_dir || tap_dir->empty());
  auto out = parse_device_assignment_strs(std::getenv("VX_DFLASH2_DEVICE"),
                                          std::getenv("VX_DFLASH2_DEVICE2"),
                                          worker_on && async_on && tap_off);
  const int pinned = tls_pinned_draft_device();
  if (pinned >= 0) {
    out.dev1 = pinned;
    out.dev1_list = {pinned};
  }
  return out;
}

}  // namespace vx::spec::dflash2
