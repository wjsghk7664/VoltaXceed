#pragma once
// Pure host-side DFlash2 / DMTP tap configuration and discrete bucket-aware cutoff policy.
// Compiled into vxspec (host library) so both the CUDA runtime (`src/spec/dflash2_cuda.cu`)
// and host-only CI / ASan unit tests exercise the exact same policy math.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "platform/platform.h"

namespace vx::spec::dflash2 {

inline constexpr int kNumTapLayers = 5;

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
// Respects explicit env overrides (env_locked[i]) and rejects startup/GC spike outliers.
struct DmtpBucketEwma {
  static constexpr int kNumBuckets = 6;  // 0: R<=2, 1: R=3, 2: R=4, 3: R<=8, 4: R<=12, 5: R>12
  float r_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  uint32_t count[kNumBuckets] = {0, 0, 0, 0, 0, 0};
  bool env_locked[kNumBuckets] = {false, false, false, false, false, false};
  float alpha = 0.08f;

  static int bucket_index(int r_rows) {
    if (r_rows <= 2) return 0;
    if (r_rows == 3) return 1;
    if (r_rows == 4) return 2;
    if (r_rows <= 8) return 3;
    if (r_rows <= 12) return 4;
    return 5;
  }

  void init(float r2, float r3, float r4, float r8, float r16,
            bool lock2 = false, bool lock3 = false, bool lock4 = false,
            bool lock8 = false, bool lock16 = false,
            float r12 = 0.0f, bool lock12 = false);
  void observe(int r_bucket, double verify_ms);
  void fill_params(DmtpBucketCostParams& p) const;
  double estimate_rows_ms(int rows) const;
};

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
