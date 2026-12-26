#pragma once
// Token-stream prose vs code/JSON/table regime detector ported from VoltaXceed (`vx::spec::ProseState`).
// Works universally across both GPT-2 byte-level BPE (Muse-Glimmer o200k) and SentencePiece (Gemma-4 262K)
// via `axd::tok::Tokenizer::token_to_bytes`.
#include <cstdint>
#include <memory>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace axd::spec {

struct ProseTable {
  int n = 64, min_ans = 16, let = 50, sym = 8, pipe = 1;  // window N, min answer tokens, 100*LET, 100*SYM, PIPE
  std::vector<int16_t> v;                                 // [V][4] letters, nonspace, symq, pipe
  std::vector<uint8_t> f;                                 // [V][4] lead_bt, trail_bt, all_bt, inner_fence
  std::vector<int8_t> br;                                 // [V] net {/[ minus }/] count

  static std::shared_ptr<const ProseTable> from_tokenizer(const tok::Tokenizer& tok);
};

// Sliding-window classifier over the last N committed answer tokens (prompt tokens excluded; fenced code blocks
// and active JSON/array brace scopes excluded). `prose() == true` when outside code fences/braces and letter-rich,
// symbol-poor, pipe-free.
struct ProseState {
  std::shared_ptr<const ProseTable> tab;
  int run = 0, in_fence = 0, brace_depth = 0, n_ans = 0, head = 0, sum[4] = {0, 0, 0, 0};
  std::vector<int16_t> ring;  // [N][4]

  explicit ProseState(std::shared_ptr<const ProseTable> t = nullptr);
  void push(int32_t token);
  bool prose() const;
};

}  // namespace axd::spec
