#pragma once
// Constrained-decoding grammar engine (adapted from llama.cpp GBNF, MIT, third_party/llama/llama-grammar.cpp): structured
// output (JSON schema, json_object, forced tool calls) exposed as a token mask applied first in the sampling pipeline
// (grammar mask -> penalties -> temperature -> top-k -> top-p -> min-p). Implements spec::Grammar for both the host
// reference sampler (src/spec/sampler.cpp) and the GPU device sampler (which uploads the mask as a bitmask):
//   start()            -> state id
//   allowed(state, m)  -> m[t] = 1 for every token whose bytes the grammar accepts from `state` (whole token, UTF-8
//                         across token boundaries handled), and for the end-of-generation tokens iff the grammar can end
//   advance(state, t)  -> state after token t (end-of-generation tokens leave it unchanged)
// States are interned (a set of parser stacks + a partial UTF-8 sequence -> id), so tree nodes of a speculative window
// can hold private copies cheaply (rule 7) and the mask of a state is computed once (cached).
// Masks walk a byte trie of the vocabulary and prune every subtree the grammar rejects at its first byte.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "spec/sampler.h"

namespace vx::serve {

// Byte trie of the vocabulary (token id -> raw bytes, Tokenizer::token_bytes), built once per model and shared by every
// grammar. Tokens with empty bytes are never allowed by an active grammar (except end tokens).
// special_tokens (CONTROL / USER_DEFINED / UNUSED ids, bytes = their text): allowed only where the grammar spells the
// whole text with literal chars ("<tool_call>" in a GBNF string literal), never through a char class (a JSON string's
// [^"\\] does not admit <|im_start|>). Without the list every token is matched by its bytes (llama.cpp behaviour).
class VocabTrie;
std::shared_ptr<const VocabTrie> build_vocab_trie(const std::vector<std::string>& token_bytes,
                                                  const std::vector<int32_t>& special_tokens = {});

struct GrammarSpec {
  std::string gbnf;               // GBNF source (llama.cpp grammars/README.md)
  std::string root = "root";
  // Lazy grammar: while waiting, every token is allowed and the grammar is not applied; the first `trigger` token starts
  // it (that token itself is allowed and is not matched by the grammar). Used for reasoning models: the grammar starts
  // after </think>. -1 = active from the start.
  int32_t trigger = -1;
  // Optional reasoning block guard for lazy non-think triggers (e.g. Mistral [TOOL_CALLS] under tool_choice=auto):
  // suppresses `trigger` while inside [THINK]...[/THINK] so mentioning [TOOL_CALLS] inside reasoning never activates
  // the strict tool grammar early and blocks [/THINK].
  int32_t think_open = -1;
  int32_t think_close = -1;
  bool start_in_think = false;
  std::vector<int32_t> end_tokens;  // tokens that end the generation (EOS): allowed only where the grammar may end
};

// Compile (throws std::runtime_error with the parser's message on a bad grammar or an unknown root).
std::shared_ptr<const spec::Grammar> make_grammar(const GrammarSpec& g, std::shared_ptr<const VocabTrie> vocab);

// llama.cpp common/json-schema-to-grammar.cpp (MIT): a JSON schema (as JSON text) -> GBNF with root rule "root".
std::string json_schema_to_gbnf(const std::string& schema_json);
// Any JSON object (OpenAI response_format {"type": "json_object"}).
std::string json_object_gbnf();

// Statistics of a compiled grammar (tests, the status endpoint).
struct GrammarStats {
  uint64_t states = 0, mask_computed = 0, mask_cached = 0;
  double mask_ms = 0;  // total time computing masks
};
GrammarStats grammar_stats(const spec::Grammar& g);

}  // namespace vx::serve
