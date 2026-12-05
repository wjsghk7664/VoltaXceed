#pragma once
// relaxed acceptance (lossy opt-in, greedy / deterministic mode only): the prose rule that
// picks R per window - on prose, in code / structured text.
// The token class table is built from the model's byte-level BPE vocabulary at start-up.
#include <cstdint>
#include <memory>
#include <vector>

#include "gguf/gguf.h"

namespace vx::spec {

// Per token: character-class counts of its bytes (letters, non-space, code symbols + quotes, pipes) and its backtick
// shape (leading / trailing run, backticks only, runs of >= 3 inside) for the code-fence state.
struct ProseTable {
  int n = 64, min_ans = 16, let = 50, sym = 8, pipe = 1;  // window N, answer tokens before the test, 100 x LET, 100 x SYM, PIPE
  std::vector<int16_t> v;                                 // [V][4] letters, nonspace, symq, pipe
  std::vector<uint8_t> f;                                 // [V][4] lead_bt, trail_bt, all_bt, inner_fence
  std::vector<int8_t> br;                                 // [V] net {/[ minus }/] count
  static std::shared_ptr<const ProseTable> from_model(const gguf::ModelFiles& mf);
};

// One request's answer so far (the prompt is not read): the class sums over the last N committed tokens (code-fence
// contents stay out) and the fence state. prose() = outside a fence and the window letter-rich, symbol-poor, no pipe.
struct ProseState {
  std::shared_ptr<const ProseTable> tab;
  int run = 0, in_fence = 0, brace_depth = 0, n_ans = 0, head = 0, sum[4] = {0, 0, 0, 0};
  std::vector<int16_t> ring;  // [N][4]
  explicit ProseState(std::shared_ptr<const ProseTable> t = nullptr);
  void push(int32_t token);
  bool prose() const;
};

}  // namespace vx::spec
