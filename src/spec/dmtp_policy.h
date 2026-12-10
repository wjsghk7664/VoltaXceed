#pragma once
// Pure host-side DFlash2 / DMTP tap configuration and discrete bucket-aware cutoff policy.
// Compiled into vxspec (host library) so both the CUDA runtime (`src/spec/dflash2_cuda.cu`)
// and host-only CI / ASan unit tests exercise the exact same policy math.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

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
  bool b12_on = true;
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

}  // namespace vx::spec::dflash2
