#pragma once
// GBNF grammar core adapted for VoltaXceed (src/serve/grammar.cpp).
// Origin: llama.cpp src/llama-grammar.h / llama-grammar.cpp (anyei/llamacpp-v100 commit d6c02899, pristine copies in
// third_party/llama/llama-grammar.*), MIT License, Copyright (c) 2023-2026 The ggml authors (third_party/llama/LICENSE).
// Changes from the original:
//   - namespace vx::gbnf, llama_ prefixes dropped (llama_grammar_element -> element, llama_grammar_advance_stack ->
//     advance_stack, ...); no llama_vocab / sampler / trigger coupling (the token mask lives in grammar.cpp)
//   - rules are flattened into one block (compiled::elems), so a stack element is also an index (state interning)
//   - the parser reports errors through `error` instead of stderr; `<text>` tokens resolve through a callback
//   - GGML_ASSERT / GGML_ABORT -> std::logic_error
//   - classify_partial_char (new): exact "none / some / all completions match" for a partial UTF-8 sequence, also for
//     negated sets (llama's match_partial_char rejects [^x] when x lies in the completion range); ignores inverted [hi-lo] ranges
//   - hardening bounds: parser nesting cap (kMaxParseDepth = 64), rule/element budgets (kMaxGrammarRules = 16384,
//     kMaxGrammarElements = 262144, cross-frame pending_elements tracking and pre-allocation checks in
//     handle_repetitions/compile), monotonic collision-free rule ID generation (next_rule_id), full symbol_ids
//     definition validation (catching undefined rules elided by `{0,0}`), empty character class rejection (`[]`/`[^]`),
//     per-class element cap (kMaxCharClassElements = 4096) with parse-time range sort+coalesce normalization,
//     precomputed per-rule CSR alternate offsets (rule_alt_beg/alt_off) and per-element satisfiability (char_sat)
//     for O(#alternates) rule expansion and O(1) satisfiability checks,
//     stack expansion/depth caps (kMaxSeenStacks = 8192, kMaxExpansionSteps = 65536 across batch stack_set,
//     kMaxStackDepth = 256, O(1) pre-enqueue hash dedup), linear-time worklist indirect nullable-rule computation (compute_nullable_rules) and left-recursion detection depth
//     cap (256), reversed repetition-range rejection ({min,max} with max < min), repetition-count overflow guard, and
//     uint32_t token-ID bounds check
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vx::gbnf {

// grammar element type (llama_gretype)
enum gretype : uint32_t {
  GRETYPE_END = 0,             // end of rule definition
  GRETYPE_ALT = 1,             // start of alternate definition for rule
  GRETYPE_RULE_REF = 2,        // non-terminal element: reference to rule
  GRETYPE_CHAR = 3,            // terminal element: character (code point)
  GRETYPE_CHAR_NOT = 4,        // inverse char(s) ([^a], [^a-b] [^abc])
  GRETYPE_CHAR_RNG_UPPER = 5,  // modifies a preceding CHAR or CHAR_ALT to be an inclusive range ([a-z])
  GRETYPE_CHAR_ALT = 6,        // modifies a preceding CHAR or CHAR_RNG_UPPER to add an alternate char ([ab], [a-zA])
  GRETYPE_CHAR_ANY = 7,        // any character (.)
  GRETYPE_TOKEN = 8,           // terminal element: token (<[token-id]>)
  GRETYPE_TOKEN_NOT = 9,       // inverse token (!<[token-id]>)
};

struct element {
  gretype type;
  uint32_t value;  // Unicode code point, rule ID, or token ID
};

struct partial_utf8 {
  uint32_t value;  // bit value so far (unshifted)
  int n_remain;    // num bytes remaining; -1 indicates invalid sequence
};

using rule = std::vector<element>;
using stack = std::vector<const element*>;
using rules = std::vector<rule>;
using stacks = std::vector<stack>;

// `<text>` token elements: text -> token id (-1 = unknown). Null resolver: only `<[id]>` is accepted.
using token_resolver = std::function<int32_t(const std::string&)>;

struct parser {
  token_resolver resolve_token;
  std::map<std::string, uint32_t> symbol_ids;
  rules rules_;
  std::string error;  // set when parse() returns false
  int parse_depth = 0;
  uint32_t next_rule_id = 0;
  size_t total_elements = 0;
  size_t pending_elements = 0;
  static constexpr int kMaxParseDepth = 64;
  static constexpr size_t kMaxGrammarRules = 16384;
  static constexpr size_t kMaxGrammarElements = 262144;
  static constexpr size_t kMaxCharClassElements = 4096;

  uint32_t get_symbol_id(const char* src, size_t len);
  uint32_t generate_symbol_id(const std::string& base_name);
  void add_rule(uint32_t rule_id, const rule& r);
  const char* parse_alternates(const char* src, const std::string& rule_name, uint32_t rule_id, bool is_nested);
  const char* parse_sequence(const char* src, const std::string& rule_name, rule& r, bool is_nested);
  const char* parse_rule(const char* src);
  bool parse(const char* src);
  void print(std::FILE* file) const;
};

// A compiled grammar: every rule in one contiguous block (each ends with END), the root's initial stacks.
// Not copyable: stacks point into `elems`.
struct compiled {
  std::vector<element> elems;
  std::vector<uint32_t> rule_off;      // rule id -> offset of its first element in elems
  std::vector<uint32_t> rule_alt_beg;  // CSR index into alt_off (size = rule_off.size() + 1)
  std::vector<uint32_t> alt_off;       // element offset in elems of the start of each rule alternate
  std::vector<uint8_t> char_sat;       // indexed by element offset: 1 iff CHAR/CHAR_NOT at i is satisfiable
  std::vector<uint32_t> char_end;      // indexed by element offset: offset past the CHAR/CHAR_NOT/CHAR_ANY span
  std::vector<uint32_t> char_rng_beg;  // CSR index into char_rng_lo/char_rng_hi (size = elems.size() + 1)
  std::vector<uint32_t> char_rng_lo;   // parse-time sorted disjoint inclusive range starts
  std::vector<uint32_t> char_rng_hi;   // parse-time sorted disjoint inclusive range ends
  std::map<std::string, uint32_t> symbol_ids;
  uint32_t root = 0;
  stacks start;

  compiled() = default;
  compiled(const compiled&) = delete;
  compiled& operator=(const compiled&) = delete;
  const element* rule_start(uint32_t id) const { return elems.data() + rule_off[id]; }
  uint32_t index(const element* p) const { return static_cast<uint32_t>(p - elems.data()); }
  const element* at(uint32_t i) const { return elems.data() + i; }
  uint32_t char_class_len(const element* p) const {
    const uint32_t i = index(p);
    return (i < char_end.size() && char_end[i] > i) ? (char_end[i] - i) : 1u;
  }
};

// Parse + validate (undefined rules, left recursion) + initial stacks (llama_grammar_init_impl).
// Throws std::runtime_error with the parser's message.
std::unique_ptr<compiled> compile(const std::string& src, const std::string& root, const token_resolver& resolve = {});

// UTF-8 helpers (llama-grammar.cpp)
std::pair<uint32_t, const char*> decode_utf8(const char* src);
std::pair<std::vector<uint32_t>, partial_utf8> decode_utf8(const std::string& src, partial_utf8 partial_start);

bool is_end_of_sequence(const element* pos);
// true iff chr satisfies the char range at pos (regular or inverse range); second = element after the range
std::pair<bool, const element*> match_char(const element* pos, uint32_t chr);
// true iff some continuation of the partial UTF-8 sequence could satisfy the char range at pos (llama's version)
bool match_partial_char(const element* pos, partial_utf8 partial);
// VoltaXceed: how many completions of the partial sequence satisfy the char range at pos
enum class partial_match { none, some, all };
partial_match classify_partial_char(const element* pos, partial_utf8 partial);
bool match_token(const element* pos, int32_t token);

// Bounded, O(1)-deduplicating stack accumulator shared across a batch of advance_stack / accept_chr calls.
struct stack_hash {
  size_t operator()(const stack& s) const noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(s.size());
    for (const element* p : s) {
      h = (h ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p))) * 0xBF58476D1CE4E5B9ull;
      h ^= h >> 31;
    }
    return static_cast<size_t>(h);
  }
};
struct stack_set {
  static constexpr size_t kMaxStacks = 8192;
  static constexpr size_t kMaxExpansionSteps = 65536;
  static constexpr size_t kMaxElemWork = 2000000;
  stacks out;
  std::unordered_set<stack, stack_hash> visited;
  size_t steps = 0;
  size_t elem_work = 0;
};

// transforms a pushdown stack into the N possible stacks, all ending at a terminal element (or empty)
void advance_stack(const compiled& g, const stack& st, stack_set& acc);
void advance_stack(const compiled& g, const stack& st, stacks& new_stacks);
// the stacks after `chr` is accepted at the top of `st` (appended to acc / new_stacks)
void accept_chr(const compiled& g, const stack& st, uint32_t chr, stack_set& acc);
void accept_chr(const compiled& g, const stack& st, uint32_t chr, stacks& new_stacks);
// as accept_chr for a char known to match the top of `st` (no test)
void accept_matched_chr(const compiled& g, const stack& st, stack_set& acc);
void accept_matched_chr(const compiled& g, const stack& st, stacks& new_stacks);

}  // namespace vx::gbnf
