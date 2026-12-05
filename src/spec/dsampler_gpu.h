#pragma once
// device sampler GPU self-check (vx-spec dsampler): the device kernels (dsampler_dev.cuh) against the same code
// run on the host (dsampler.h + HostExec), then kernel times at the model vocabulary. Defined in the engine TU.
#include <cstdint>
#include <vector>

namespace vx::spec {

struct DsCheckArgs {
  int vocab = 248320;   // vocabulary of the timing part (and of a share of the checked rows)
  int rows = 600;       // random rows checked (build)
  int walks = 400;      // random trees checked (walk)
  int reps = 30;        // timing repeats
  uint64_t seed = 1;
};

// Returns the number of mismatches (0 = pass). Prints the report.
int dsampler_gpu_check(const DsCheckArgs& a);

// Target-distribution test on the device: one position of a real model - target row p and drafter row q at the same node - sampled
// `samples` times with seeds seed, seed + 1, ...: k drafts drawn from q' on the device (or the given deterministic
// candidates), the walk, and the first token out (the accepted draft or the residual token). Returns those tokens; the
// caller compares their histogram with the exact p (chi-square).
struct DsChiArgs {
  std::vector<float> target, drafter;   // logits rows (vocabulary)
  float temperature = 1.f, top_p = 1.f, min_p = 0.f, q_min_p = 0.f;
  int32_t top_k = 0;
  float rep = 1.f, pres = 0.f, freq = 0.f;
  std::vector<int32_t> pen_tok, pen_cnt;  // the node's penalty list (empty = off)
  int draws = 2;                          // sampled drafts per sample (0 = deterministic candidates)
  std::vector<int32_t> det;               // deterministic candidates in test order
  int64_t samples = 100000;
  uint64_t seed = 1;
  int root_pos = 0;
};
std::vector<int32_t> dsampler_chi_tokens(const DsChiArgs& a);

}  // namespace vx::spec
