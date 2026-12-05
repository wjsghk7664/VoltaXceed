#pragma once
// Candidate identity p1_source=leased_resident_v1. No same-window landing.
// The caller holds P1WindowLease until the GPU and side stream have drained.
#include <cstdint>
#include <cmath>
#if defined(__CUDACC__)
#define VX_P1_HD __host__ __device__
#else
#define VX_P1_HD
#endif
namespace vx::offload {
// Weight is deliberately not an argument: routed slots are never reordered or renormalized.
VX_P1_HD inline uint32_t p1_replace_leased_row(int32_t* chosen, int used, int experts, const float* logits,
                                             int first_rank, float delta, const uint64_t* leased_ready) {
  uint32_t swaps = 0;
  for (int k = first_rank; k >= 0 && k < used; ++k) {
    const int ex = chosen[k];
    if (ex < 0 || ex >= experts || leased_ready[ex]) continue;
    const float floor = logits[ex] - delta;
    int best = -1;
    float best_logit = -INFINITY;
    for (int x = 0; x < experts; ++x) {
      if (logits[x] < floor || logits[x] <= best_logit) continue;
      bool routed = false;
      for (int q = 0; q < used; ++q) routed |= chosen[q] == x;
      if (!routed && leased_ready[x]) best = x, best_logit = logits[x];
    }
    if (best >= 0) chosen[k] = best, ++swaps;
  }
  return swaps;
}
}  // namespace vx::offload
#undef VX_P1_HD
