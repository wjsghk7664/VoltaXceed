#pragma once
// Exact enumeration of a randomised procedure (speculative distribution tests): the procedure draws through a
// Decider; ScriptDecider replays a script of choices and throws Branch at the first choice past the script, so
// enumerate() can run every complete script once and weight it by the product of its choices' probabilities.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::spec {

struct Branch {
  std::vector<double> probs;
};

class ScriptDecider final : public Decider {
 public:
  std::vector<int32_t> script;
  size_t at = 0;
  double prob = 1.0;
  bool coin(double a, int32_t, int32_t, int32_t) override { return next({a, 1.0 - a}) == 0; }
  int32_t pick(const Dist& d, int32_t, int32_t, int32_t, Draw) override { return next(d.p); }

 private:
  int32_t next(const std::vector<double>& probs) {
    if (at < script.size()) {
      const int32_t c = script[at++];
      prob *= probs[static_cast<size_t>(c)];
      return c;
    }
    throw Branch{probs};
  }
};

// Runs `run` once per complete choice script; `leaf(prob)` sees every completed run with its probability.
inline void enumerate(const std::function<void(Decider&)>& run, const std::function<void(double)>& leaf, std::vector<int32_t>& script,
                      int64_t& leaves) {
  ScriptDecider d;
  d.script = script;
  try {
    run(d);
  } catch (const Branch& b) {
    for (size_t c = 0; c < b.probs.size(); ++c) {
      if (b.probs[c] <= 0) continue;
      script.push_back(static_cast<int32_t>(c));
      enumerate(run, leaf, script, leaves);
      script.pop_back();
    }
    return;
  }
  ++leaves;
  leaf(d.prob);
}

}  // namespace vx::spec
