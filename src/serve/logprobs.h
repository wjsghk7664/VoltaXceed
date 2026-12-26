#pragma once
// Per-token log-probability helper (OpenAI `logprobs` / `top_logprobs` for `/v1/chat/completions` & `/v1/completions`).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "serve/backend.h"

namespace vx::serve {

inline constexpr int kMaxTopLogprobs = 20;
inline constexpr float kLogprobFloor = -9999.0f;

inline TokenLogprob token_logprob(const float* z, size_t n, int32_t token, int top_n) {
  TokenLogprob out;
  out.token = token;
  if (n == 0 || z == nullptr) {
    out.logprob = kLogprobFloor;
    return out;
  }
  double m = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(z[i])) {
      const double v = static_cast<double>(z[i]);
      if (v > m) m = v;
    }
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (std::isfinite(z[i])) {
      sum += std::exp(static_cast<double>(z[i]) - m);
    }
  }
  const double lse = (sum > 0.0 && std::isfinite(m)) ? (m + std::log(sum)) : std::numeric_limits<double>::quiet_NaN();
  auto lp = [&](int32_t i) -> float {
    if (i < 0 || static_cast<size_t>(i) >= n) return kLogprobFloor;
    if (!std::isfinite(z[i]) || !std::isfinite(lse)) return kLogprobFloor;
    const float v = static_cast<float>(static_cast<double>(z[i]) - lse);
    return v > kLogprobFloor ? v : kLogprobFloor;
  };
  out.logprob = lp(token);
  int k = std::min(std::max(top_n, 0), kMaxTopLogprobs);
  k = std::min(k, static_cast<int>(n));
  if (k > 0) {
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    auto logit_val = [&](int32_t i) -> double {
      return std::isfinite(z[i]) ? static_cast<double>(z[i]) : -std::numeric_limits<double>::infinity();
    };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) {
                        const double va = logit_val(a), vb = logit_val(b);
                        if (va != vb) return va > vb;
                        return a < b;
                      });
    out.top.reserve(static_cast<size_t>(k));
    for (int j = 0; j < k; ++j) {
      out.top.emplace_back(idx[static_cast<size_t>(j)], lp(idx[static_cast<size_t>(j)]));
    }
  }
  return out;
}

}  // namespace vx::serve
