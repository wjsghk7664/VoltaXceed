#pragma once
// Zero-dependency Byte-Trie JSON Schema Constrained-Decoding Engine for AmpereXceed-Dense.
//
// Compiles a JSON Schema (`type`: array, object, string, integer, number, boolean, null;
// `items`, `properties`, `required`, `additionalProperties`) into a compact byte-level pushdown
// automaton (`JsonGrammarState`, copyable per speculative tree node in < 50 ns) paired with a
// flat preorder Vocabulary Byte-Trie (`VocabByteTrie`) and bitset mask cache.
//
// Guarantees:
//   - 100% RFC 8259 JSON & Unicode Table 3-7 UTF-8 validity across arbitrary token byte splits
//     (including SentencePiece multi-byte Hangul / `<0xXX>` byte fallback tokens).
//   - Lossless compatibility with both Greedy (`T = 0.0`) and Rejection-Sampled (`T > 0`)
//     Speculative Tree Decoding (`node 0 .. M-1`).
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace axd::spec {

struct JsonGrammarFrame {
  int16_t node_idx = 0;
  uint8_t phase = 0;
  uint8_t sub = 0;
  uint16_t key_pos = 0;
  uint16_t aux = 0;  // explicit field eliminates 2-byte uninitialized struct padding
  uint64_t seen_mask = 0;
  uint64_t cand_mask = 0;

  bool operator==(const JsonGrammarFrame& o) const {
    return node_idx == o.node_idx && phase == o.phase && sub == o.sub &&
           key_pos == o.key_pos && aux == o.aux && seen_mask == o.seen_mask &&
           cand_mask == o.cand_mask;
  }
};
static_assert(sizeof(JsonGrammarFrame) == 24, "JsonGrammarFrame must have zero uninitialized padding");

struct JsonGrammarState {
  std::vector<JsonGrammarFrame> frames;
  uint16_t key_hi_surr = 0;  // Pending UTF-16 high surrogate (0xD800..0xDBFF) inside escaped JSON object key
  uint8_t utf8_rem = 0;
  uint8_t utf8_min = 0x80;
  uint8_t utf8_max = 0xBF;
  uint8_t ws_run = 0;
  bool dead = false;

  bool operator==(const JsonGrammarState& o) const {
    return dead == o.dead && key_hi_surr == o.key_hi_surr && utf8_rem == o.utf8_rem &&
           utf8_min == o.utf8_min && utf8_max == o.utf8_max && ws_run == o.ws_run &&
           frames == o.frames;
  }
};

class VocabByteTrie {
 public:
  struct Node {
    uint8_t byte = 0;
    uint16_t depth = 0;     // 1 = child of root
    uint32_t skip = 0;      // index of first node after this subtree
    uint32_t tok_beg = 0;   // range in `tok_ids[tok_beg .. tok_end)` ending at this node
    uint32_t tok_end = 0;
  };

  static std::shared_ptr<const VocabByteTrie> build(const tok::Tokenizer& tokenizer);

  int32_t vocab_size() const { return n_vocab_; }
  uint32_t max_depth() const { return max_depth_; }
  const std::vector<Node>& nodes() const { return nodes_; }
  const std::vector<int32_t>& tok_ids() const { return tok_ids_; }
  std::string_view token_bytes(int32_t token_id) const;
  bool is_special(int32_t token_id) const;

 private:
  int32_t n_vocab_ = 0;
  uint32_t max_depth_ = 0;
  std::vector<Node> nodes_;
  std::vector<int32_t> tok_ids_;
  std::string blob_;
  std::vector<uint32_t> offsets_;
  std::vector<uint8_t> special_;
};

class JsonSchemaGrammar {
 public:
  JsonSchemaGrammar(std::string_view schema_json,
                    std::shared_ptr<const VocabByteTrie> trie,
                    std::vector<int32_t> end_token_ids);

  JsonGrammarState start_state() const;
  bool step_byte(JsonGrammarState& st, uint8_t b) const;
  bool step_bytes(JsonGrammarState& st, std::string_view bytes) const;
  bool can_end(const JsonGrammarState& st) const;

  bool is_token_allowed(const JsonGrammarState& st, int32_t token_id) const;
  JsonGrammarState advance(const JsonGrammarState& st, int32_t token_id) const;

  // Returns the unique allowed token ID if `popcount(allowed_bitset) == 1`, else `-1`.
  int32_t single_allowed_token(const JsonGrammarState& st) const;

  // Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`): returns up to `max_tokens` deterministic
  // draft tokens for mandatory literal spans (unique JSON property keys, `:`, `true`/`false`/`null`,
  // or single-allowed states). Always verified by the target model (`100%` strict lossless).
  std::vector<int32_t> forced_tokens(const JsonGrammarState& st, int max_tokens) const;

  // Masks disallowed tokens in `logits[0 .. V-1]` to `-1e38f` and returns the argmax valid token ID.
  int32_t mask_logits(const JsonGrammarState& st, float* logits, int V) const;

  // Cached per-state allowed token bitset (`ceil(vocab_size / 64)` uint64 words, includes `end_tokens` when `can_end`).
  std::shared_ptr<const std::vector<uint64_t>> allowed_bitset_shared(const JsonGrammarState& st) const;
  const std::vector<uint64_t>& allowed_bitset(const JsonGrammarState& st) const;
  int32_t vocab_size() const { return trie_ ? trie_->vocab_size() : 0; }
  const std::vector<int32_t>& end_tokens() const { return end_tokens_; }

  // Validates a complete UTF-8 JSON string against the compiled schema (`step_bytes` + `can_end`).
  bool validate_complete_json(std::string_view json_text) const;

 private:
  struct Prop {
    std::string name;
    int schema_idx = 0;
    bool required = false;
  };
  enum class Kind : uint8_t {
    Array,
    Object,
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Literal,
    Union,
    Any,
  };
  struct SchemaNode {
    Kind kind = Kind::Any;
    int items_idx = 0;
    int add_props_schema_idx = 0;
    std::vector<Prop> props;
    std::vector<std::string> literals;
    std::vector<int> alts;
    uint64_t required_mask = 0;
    std::vector<uint64_t> required_any_of;  // For object schemas with sibling `anyOf`/`oneOf` required refinements
    bool required_one_of = false;
    bool additional_props = true;
    bool exclusive_union = false;  // true for `oneOf` (branches must be mutually exclusive), false for `anyOf`
  };

  void push_node(JsonGrammarState& st, int idx) const;
  bool node_accepts_first_byte(int idx, uint8_t b, int depth = 0) const;
  static size_t count_req_any_matched(const SchemaNode& sn, uint64_t seen_mask);
  static bool obj_required_satisfied(const SchemaNode& sn, uint64_t seen_mask);
  static bool can_complete_one_of(const SchemaNode& sn, uint64_t next_seen);
  static uint64_t valid_next_key_mask(const SchemaNode& sn, uint64_t seen_mask);
  static bool has_any_valid_next_key(const SchemaNode& sn, uint64_t seen_mask);
  static std::string serialize_state(const JsonGrammarState& st);

  std::shared_ptr<const VocabByteTrie> trie_;
  std::vector<int32_t> end_tokens_;
  std::vector<SchemaNode> nodes_;
  int root_idx_ = 0;
  int any_val_idx_ = 0;
  int any_arr_idx_ = 0;
  int any_obj_idx_ = 0;

  mutable std::unordered_map<std::string, std::shared_ptr<const std::vector<uint64_t>>> mask_cache_;
};

// Extracts `"json_schema": { ... }` raw JSON substring from a sparkDash prompt file if present, or returns `""`.
std::string extract_json_schema_field(std::string_view raw_prompt_json);

}  // namespace axd::spec
