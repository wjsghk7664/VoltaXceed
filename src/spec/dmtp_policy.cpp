#include "spec/dmtp_policy.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vx::spec::dflash2 {

TapConfig resolve_tap_config_from_inputs(const TapConfigInputs& in) {
  TapConfig out;
  bool attn_mix = false;
  bool attn_mix_explicit = false;
  if (!in.env_tap_mode.empty()) {
    if (in.env_tap_mode == "attn_mix" || in.env_tap_mode == "mixed" || in.env_tap_mode == "1") {
      attn_mix = true;
      attn_mix_explicit = true;
    } else if (in.env_tap_mode == "hc4_mean" || in.env_tap_mode == "hc4" || in.env_tap_mode == "0") {
      attn_mix = false;
      attn_mix_explicit = true;
    } else {
      throw std::runtime_error("dflash2: unsupported VX_DFLASH2_TAP_MODE='" + in.env_tap_mode + "'");
    }
  }

  if (in.have_model_cfg && !attn_mix_explicit && in.cfg_has_tap_attn_mix) {
    attn_mix = in.cfg_tap_attn_mix;
    attn_mix_explicit = true;
  }
  if (!attn_mix_explicit && in.hidden_size == 2048) {
    attn_mix = true;
  }

  std::array<int, kNumTapLayers> layers = {5, 15, 25, 35, 45};
  if (!in.env_tap_layers.empty()) {
    std::vector<int> parsed;
    const char* p = in.env_tap_layers.c_str();
    while (*p) {
      while (*p == ' ' || *p == ',' || *p == ';') ++p;
      if (!*p) break;
      errno = 0;
      char* end = nullptr;
      const long long lv = std::strtoll(p, &end, 10);
      if (end == p || errno == ERANGE || lv < 0 || lv > std::numeric_limits<int>::max() ||
          (*end != '\0' && *end != ',' && *end != ' ' && *end != ';')) {
        throw std::runtime_error("dflash2: malformed or out-of-range VX_DFLASH2_TAP_LAYERS='" + in.env_tap_layers + "'");
      }
      parsed.push_back(static_cast<int>(lv));
      p = end;
    }
    if (parsed.size() != kNumTapLayers) {
      throw std::runtime_error("dflash2: VX_DFLASH2_TAP_LAYERS must contain exactly 5 layer indices");
    }
    for (int i = 0; i < kNumTapLayers; ++i) layers[static_cast<size_t>(i)] = parsed[static_cast<size_t>(i)];
  } else if (in.have_model_cfg) {
    layers = in.cfg_tap_layers;
    if (attn_mix) {
      for (int i = 0; i < kNumTapLayers; ++i) {
        if (layers[static_cast<size_t>(i)] < 0 ||
            layers[static_cast<size_t>(i)] >= std::numeric_limits<int>::max()) {
          throw std::runtime_error("dflash2: tap layer index overflow when applying attn_mix offset");
        }
        layers[static_cast<size_t>(i)] += 1;
      }
    }
  } else if (in.hidden_size == 2048) {
    layers = attn_mix ? std::array<int, kNumTapLayers>{20, 24, 28, 32, 36}
                      : std::array<int, kNumTapLayers>{19, 23, 27, 31, 35};
  }

  if (in.target_body_layers > 0) {
    for (int i = 0; i < kNumTapLayers; ++i) {
      const int l = layers[static_cast<size_t>(i)];
      if (l < 0 || l >= in.target_body_layers) {
        throw std::runtime_error("dflash2: tap layer " + std::to_string(l) +
                                 " out of range [0, " + std::to_string(in.target_body_layers) +
                                 ") for target model body layers (tap_mode=" + (attn_mix ? "attn_mix" : "hc4_mean") + ")");
      }
      if (i > 0 && l <= layers[static_cast<size_t>(i - 1)]) {
        throw std::runtime_error("dflash2: tap layers must be unique and strictly ascending (got " +
                                 std::to_string(layers[static_cast<size_t>(i - 1)]) + " then " +
                                 std::to_string(l) + ")");
      }
    }
  }

  out.layers = layers;
  out.attn_mix = attn_mix;
  return out;
}

int choose_dmtp_ext_len(const DmtpBucketCostParams& p,
                        float t1_prob,
                        const int32_t* raw_toks,
                        const float* raw_probs,
                        int lim,
                        int32_t eos_token) {
  if (lim <= 0 || !raw_toks || !raw_probs) return 0;
  if (p.dmtp_full) {
    int n_ext = 0;
    for (int k = 0; k < lim; ++k) {
      ++n_ext;
      if (eos_token >= 0 && raw_toks[k] == eos_token) break;
    }
    return n_ext;
  }
  if (p.cutoff_mode == 2) {
    auto target_ms_est = [&](int rows) -> double {
      if (p.dmtp_bucket_cost) {
        if (rows <= 2) return static_cast<double>(p.r2_ms) + 0.04 * static_cast<double>(rows);
        if (rows <= 4) return static_cast<double>(p.r4_ms) + 0.04 * static_cast<double>(rows - 2);
        if (rows <= 8) return static_cast<double>(p.r8_ms) + 0.05 * static_cast<double>(rows - 4);
        return static_cast<double>(p.r16_ms) + 0.05 * static_cast<double>(rows - 8);
      }
      if (p.legacy_cost) {
        if (rows <= 4) return 8.20 + 0.90 * rows;
        if (rows <= 8) return 12.20 + 0.52 * rows;
        return 16.50 + 0.42 * rows;
      }
      return static_cast<double>(p.t0_ms) + static_cast<double>(p.trow_ms) * static_cast<double>(rows);
    };
    const double dms_est = std::max(0.0, p.draft_wait_ms);
    const double g = static_cast<double>(p.gamma);
    double pq = static_cast<double>(std::clamp(t1_prob, 1e-6f, 1.0f));
    double e_tau = 1.0 + std::pow(pq, g);
    double best_score = e_tau / (target_ms_est(2) + dms_est + 0.30);
    int best_k = 0;
    for (int k = 1; k <= lim; ++k) {
      pq *= static_cast<double>(std::clamp(raw_probs[k - 1], 1e-6f, 1.0f));
      e_tau += std::pow(pq, g);
      const double score = e_tau / (target_ms_est(k + 2) + dms_est + 0.30);
      if (score > best_score) {
        best_score = score;
        best_k = k;
      }
      if (eos_token >= 0 && raw_toks[k - 1] == eos_token) break;
    }
    return best_k;
  }
  int n_ext = 0;
  float pq = std::clamp(t1_prob, 1e-6f, 1.0f);
  for (int k = 0; k < lim; ++k) {
    pq *= std::clamp(raw_probs[k], 1e-6f, 1.0f);
    if (pq < p.cutoff) break;
    ++n_ext;
    if (eos_token >= 0 && raw_toks[k] == eos_token) break;
  }
  return n_ext;
}

}  // namespace vx::spec::dflash2
