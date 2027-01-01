#include "spec/json_grammar.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "core/error.h"

namespace axd::spec {

namespace {

enum Phase : uint8_t {
  kArrOpen = 1,
  kArrFirstOrEnd,
  kArrAfterElem,
  kArrNextElem,

  kObjOpen,
  kObjFirstKeyOrEnd,
  kObjInKey,
  kObjKeyEsc,
  kObjKeyHex,
  kObjKeyAfterHiSurr,
  kObjKeyAfterHiEsc,
  kObjKeyAfterHiHex,
  kObjColon,
  kObjVal,
  kObjAfterVal,
  kObjNextKey,

  kStrOpen,
  kStrBody,
  kStrEsc,
  kStrHex,

  kIntStart,
  kIntAfterSign,
  kIntZeroDone,
  kIntDigits,

  kNumStart,
  kNumAfterSign,
  kNumIntZero,
  kNumIntDigits,
  kNumDot,
  kNumFracDigits,
  kNumExpSign,
  kNumExpAfterSign,
  kNumExpDigits,

  kBoolOpen,
  kBoolTrue,
  kBoolFalse,

  kNullOpen,
  kNullBody,

  kLitOpen,
  kLitMatch,
  kUnionOpen,

  kAnyStart,
};

constexpr uint8_t kMaxWsRun = 64;
constexpr uint16_t kMaxObjKeyBytes = 256;
constexpr size_t kMaxMaskCacheEntries = 4096;
constexpr size_t kMaxNestDepth = 64;

inline bool is_json_ws(uint8_t b) {
  return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}

inline bool is_hex_digit(uint8_t b) {
  return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline int hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

inline bool decode_utf8_at(std::string_view s, size_t pos, uint32_t& cp_out) {
  if (pos >= s.size()) return false;
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80u) {
    cp_out = b0;
    return true;
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x1Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu);
    return true;
  }
  if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x0Fu) << 12) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu);
    return true;
  }
  if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < s.size()) {
    cp_out = ((static_cast<uint32_t>(b0) & 0x07u) << 18) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 12) |
             ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu) << 6) |
             (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3])) & 0x3Fu);
    return true;
  }
  return false;
}

inline bool is_structural_schema_keyword(std::string_view k) {
  return k == "$ref" || k == "const" || k == "enum" || k == "type" ||
         k == "properties" || k == "required" || k == "additionalProperties" ||
         k == "items" || k == "anyOf" || k == "oneOf" || k == "allOf" || k == "not";
}

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
  append_utf8_codepoint(out, cp);
}

inline std::string quote_json_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20u) {
          static constexpr char kHex[] = "0123456789abcdef";
          out.append("\\u00");
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0xFu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

// Minimal recursive JSON DOM used solely for compiling `json_schema` objects at prompt load time.
struct MiniJson {
  enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bval = false;
  double nval = 0.0;
  std::string sval;
  std::string raw_num;
  std::vector<MiniJson> arr;
  std::vector<std::pair<std::string, MiniJson>> obj;

  const MiniJson* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }

  std::string dump_canonical() const {
    switch (type) {
      case Type::Null: return "null";
      case Type::Bool: return bval ? "true" : "false";
      case Type::Number: return raw_num.empty() ? "0" : raw_num;
      case Type::String: return quote_json_string(sval);
      case Type::Array: {
        std::string o = "[";
        for (size_t i = 0; i < arr.size(); ++i) {
          if (i > 0) o.push_back(',');
          o += arr[i].dump_canonical();
        }
        o.push_back(']');
        return o;
      }
      case Type::Object: {
        std::string o = "{";
        for (size_t i = 0; i < obj.size(); ++i) {
          if (i > 0) o.push_back(',');
          o += quote_json_string(obj[i].first);
          o.push_back(':');
          o += obj[i].second.dump_canonical();
        }
        o.push_back('}');
        return o;
      }
    }
    return "null";
  }
};

inline bool serialize_scalar_literal(const MiniJson& v, std::string& out) {
  switch (v.type) {
    case MiniJson::Type::Null:
      out = "null";
      return true;
    case MiniJson::Type::Bool:
      out = v.bval ? "true" : "false";
      return true;
    case MiniJson::Type::Number:
      if (v.raw_num.empty()) return false;
      out = v.raw_num;
      return true;
    case MiniJson::Type::String:
      out = quote_json_string(v.sval);
      return true;
    default:
      return false;
  }
}

inline const MiniJson* resolve_json_pointer(const MiniJson& root, std::string_view ref) {
  if (ref == "#") return &root;
  if (!ref.starts_with("#/")) return nullptr;
  const MiniJson* cur = &root;
  size_t pos = 2;
  while (pos <= ref.size()) {
    const size_t slash = ref.find('/', pos);
    const std::string_view raw_seg =
        (slash == std::string_view::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
    std::string seg;
    seg.reserve(raw_seg.size());
    for (size_t i = 0; i < raw_seg.size(); ++i) {
      if (raw_seg[i] == '~' && i + 1 < raw_seg.size()) {
        if (raw_seg[i + 1] == '1') { seg.push_back('/'); ++i; continue; }
        if (raw_seg[i + 1] == '0') { seg.push_back('~'); ++i; continue; }
      }
      seg.push_back(raw_seg[i]);
    }
    if (cur->type != MiniJson::Type::Object) return nullptr;
    cur = cur->find(seg);
    if (!cur) return nullptr;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return cur;
}

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view src) : s_(src) {}

  MiniJson parse() {
    skip_ws();
    MiniJson v = parse_val();
    skip_ws();
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && is_json_ws(static_cast<uint8_t>(s_[pos_]))) ++pos_;
  }

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
  char get() {
    if (pos_ >= s_.size()) vx::fail("json_schema parser: unexpected EOF");
    return s_[pos_++];
  }

  std::string parse_str() {
    if (get() != '"') vx::fail("json_schema parser: expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      const char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        const char e = get();
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            auto parse_hex4 = [&]() -> uint32_t {
              if (pos_ + 4 > s_.size()) vx::fail("json_schema parser: truncated \\u escape");
              uint32_t val = 0;
              for (int k = 0; k < 4; ++k) {
                const int d = hex_nibble(s_[pos_ + k]);
                if (d < 0) vx::fail("json_schema parser: invalid hex in \\u escape");
                val = (val << 4) | static_cast<uint32_t>(d);
              }
              pos_ += 4;
              return val;
            };
            uint32_t cp = parse_hex4();
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                pos_ += 2;
                const uint32_t lo = parse_hex4();
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                  cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                } else {
                  cp = 0xFFFDu;
                }
              } else {
                cp = 0xFFFDu;
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              cp = 0xFFFDu;
            }
            append_utf8_cp(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    vx::fail("json_schema parser: unterminated string");
  }

  MiniJson parse_val() {
    skip_ws();
    const char c = peek();
    if (c == '"') {
      MiniJson v;
      v.type = MiniJson::Type::String;
      v.sval = parse_str();
      return v;
    }
    if (c == '{') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Object;
      skip_ws();
      if (peek() == '}') {
        get();
        return v;
      }
      while (true) {
        skip_ws();
        std::string k = parse_str();
        skip_ws();
        if (get() != ':') vx::fail("json_schema parser: expected ':'");
        MiniJson child = parse_val();
        v.obj.emplace_back(std::move(k), std::move(child));
        skip_ws();
        const char sep = get();
        if (sep == '}') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or '}}'");
      }
      return v;
    }
    if (c == '[') {
      get();
      MiniJson v;
      v.type = MiniJson::Type::Array;
      skip_ws();
      if (peek() == ']') {
        get();
        return v;
      }
      while (true) {
        v.arr.push_back(parse_val());
        skip_ws();
        const char sep = get();
        if (sep == ']') break;
        if (sep != ',') vx::fail("json_schema parser: expected ',' or ']'");
      }
      return v;
    }
    if (s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = true;
      return v;
    }
    if (s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      MiniJson v;
      v.type = MiniJson::Type::Bool;
      v.bval = false;
      return v;
    }
    if (s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return MiniJson{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const size_t start = pos_;
      if (peek() == '-') ++pos_;
      while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' ||
                                  s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
        ++pos_;
      }
      MiniJson v;
      v.type = MiniJson::Type::Number;
      v.raw_num = std::string(s_.substr(start, pos_ - start));
      try {
        v.nval = std::stod(v.raw_num);
      } catch (...) {
        v.nval = 0.0;
      }
      return v;
    }
    vx::fail("json_schema parser: unexpected character '{}'", c);
  }

  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

std::shared_ptr<const VocabByteTrie> VocabByteTrie::build(const tok::Tokenizer& tokenizer) {
  auto tr = std::make_shared<VocabByteTrie>();
  const int32_t V = tokenizer.vocab_size();
  tr->n_vocab_ = V;
  tr->offsets_.resize(static_cast<size_t>(V) + 1, 0);
  tr->special_.resize(static_cast<size_t>(V), 0);

  std::vector<std::string> raw_bytes(static_cast<size_t>(V));
  size_t total_blob = 0;
  for (int32_t id = 0; id < V; ++id) {
    const bool sp = tokenizer.is_special(id);
    tr->special_[static_cast<size_t>(id)] = sp ? 1 : 0;
    if (!sp) {
      raw_bytes[static_cast<size_t>(id)] = tokenizer.token_to_bytes(id);
      total_blob += raw_bytes[static_cast<size_t>(id)].size();
    }
  }

  tr->blob_.reserve(total_blob);
  std::vector<int32_t> sorted_ids;
  sorted_ids.reserve(static_cast<size_t>(V));
  for (int32_t id = 0; id < V; ++id) {
    tr->offsets_[static_cast<size_t>(id)] = static_cast<uint32_t>(tr->blob_.size());
    const auto& s = raw_bytes[static_cast<size_t>(id)];
    tr->blob_.append(s);
    if (!tr->special_[static_cast<size_t>(id)] && !s.empty()) {
      sorted_ids.push_back(id);
      tr->max_depth_ = std::max<uint32_t>(tr->max_depth_, static_cast<uint32_t>(s.size()));
    }
  }
  tr->offsets_[static_cast<size_t>(V)] = static_cast<uint32_t>(tr->blob_.size());

  std::sort(sorted_ids.begin(), sorted_ids.end(), [&](int32_t a, int32_t b) {
    const auto sa = tr->token_bytes(a);
    const auto sb = tr->token_bytes(b);
    if (sa != sb) return sa < sb;
    return a < b;
  });

  // Build flat preorder trie from lexicographically sorted byte strings.
  std::vector<uint32_t> open_stack;  // node indices at depths `1 .. cur_depth`
  open_stack.reserve(tr->max_depth_ + 1);

  for (int32_t id : sorted_ids) {
    const std::string_view s = tr->token_bytes(id);
    size_t lcp = 0;
    while (lcp < open_stack.size() && lcp < s.size() &&
           tr->nodes_[open_stack[lcp]].byte == static_cast<uint8_t>(s[lcp])) {
      ++lcp;
    }
    while (open_stack.size() > lcp) {
      const uint32_t closed_idx = open_stack.back();
      open_stack.pop_back();
      tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
    }
    for (size_t d = lcp; d < s.size(); ++d) {
      const uint32_t new_idx = static_cast<uint32_t>(tr->nodes_.size());
      Node nd{};
      nd.byte = static_cast<uint8_t>(s[d]);
      nd.depth = static_cast<uint16_t>(d + 1);
      nd.tok_beg = static_cast<uint32_t>(tr->tok_ids_.size());
      nd.tok_end = nd.tok_beg;
      tr->nodes_.push_back(nd);
      open_stack.push_back(new_idx);
    }
    if (!open_stack.empty()) {
      Node& leaf = tr->nodes_[open_stack.back()];
      tr->tok_ids_.push_back(id);
      leaf.tok_end = static_cast<uint32_t>(tr->tok_ids_.size());
    }
  }
  while (!open_stack.empty()) {
    const uint32_t closed_idx = open_stack.back();
    open_stack.pop_back();
    tr->nodes_[closed_idx].skip = static_cast<uint32_t>(tr->nodes_.size());
  }

  return tr;
}

std::string_view VocabByteTrie::token_bytes(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return {};
  const uint32_t b = offsets_[static_cast<size_t>(token_id)];
  const uint32_t e = offsets_[static_cast<size_t>(token_id) + 1];
  return std::string_view(blob_).substr(b, e - b);
}

bool VocabByteTrie::is_special(int32_t token_id) const {
  if (token_id < 0 || token_id >= n_vocab_) return true;
  return special_[static_cast<size_t>(token_id)] != 0;
}

JsonSchemaGrammar::JsonSchemaGrammar(std::string_view schema_json,
                                     std::shared_ptr<const VocabByteTrie> trie,
                                     std::vector<int32_t> end_token_ids)
    : trie_(std::move(trie)), end_tokens_(std::move(end_token_ids)) {
  if (!trie_) vx::fail("JsonSchemaGrammar: null VocabByteTrie");

  // Reserve shared generic fallback nodes (`Any`, `Array[Any]`, `Object[Any]`).
  SchemaNode any_nd{};
  any_nd.kind = Kind::Any;
  any_val_idx_ = 0;
  nodes_.push_back(any_nd);

  SchemaNode any_arr{};
  any_arr.kind = Kind::Array;
  any_arr.items_idx = any_val_idx_;
  any_arr_idx_ = static_cast<int>(nodes_.size());
  nodes_.push_back(any_arr);

  SchemaNode any_obj{};
  any_obj.kind = Kind::Object;
  any_obj.additional_props = true;
  any_obj.add_props_schema_idx = any_val_idx_;
  any_obj_idx_ = static_cast<int>(nodes_.size());
  nodes_.push_back(any_obj);

  MiniJsonParser parser(schema_json);
  const MiniJson root_dom = parser.parse();
  std::unordered_map<std::string, int> ref_cache;

  auto compile_primitive = [&](std::string_view tname) -> int {
    const int idx = static_cast<int>(nodes_.size());
    SchemaNode nd{};
    if (tname == "string") nd.kind = Kind::String;
    else if (tname == "integer") nd.kind = Kind::Integer;
    else if (tname == "number") nd.kind = Kind::Number;
    else if (tname == "boolean") nd.kind = Kind::Boolean;
    else if (tname == "null") nd.kind = Kind::Null;
    else if (tname == "array") { nd.kind = Kind::Array; nd.items_idx = any_val_idx_; }
    else if (tname == "object") { nd.kind = Kind::Object; nd.additional_props = true; nd.add_props_schema_idx = any_val_idx_; }
    else return any_val_idx_;
    nodes_.push_back(std::move(nd));
    return idx;
  };

  auto compile_into = [&](auto& self, const MiniJson& dom, int target_idx, int depth) -> int {
    if (depth > 32) {
      if (target_idx >= 0) nodes_[static_cast<size_t>(target_idx)].kind = Kind::Any;
      return (target_idx >= 0) ? target_idx : any_val_idx_;
    }
    if (dom.type != MiniJson::Type::Object) {
      if (target_idx >= 0) nodes_[static_cast<size_t>(target_idx)].kind = Kind::Any;
      return (target_idx >= 0) ? target_idx : any_val_idx_;
    }

    // 1) Resolve local JSON Pointer `$ref` (e.g. `#/$defs/Address`, `#/definitions/Item`), supporting recursive schemas!
    if (const MiniJson* rf = dom.find("$ref"); rf && rf->type == MiniJson::Type::String) {
      if (auto it = ref_cache.find(rf->sval); it != ref_cache.end()) {
        if (target_idx >= 0) {
          if (target_idx == it->second) {
            vx::fail("JsonSchemaGrammar: cyclic empty $ref '{}'", rf->sval);
          }
          // Preserve live indirection via 1-branch Union so forward/recursive refs do not copy incomplete nodes.
          auto& dst = nodes_[static_cast<size_t>(target_idx)];
          dst.kind = Kind::Union;
          dst.alts = {it->second};
          return target_idx;
        }
        return it->second;
      }
      if (const MiniJson* resolved = resolve_json_pointer(root_dom, rf->sval)) {
        const int slot = (target_idx >= 0) ? target_idx : static_cast<int>(nodes_.size());
        if (target_idx < 0) nodes_.push_back(SchemaNode{});
        ref_cache[rf->sval] = slot;
        return self(self, *resolved, slot, depth + 1);
      }
      vx::fail("JsonSchemaGrammar: unresolved $ref '{}'", rf->sval);
    }

    const int my_idx = (target_idx >= 0) ? target_idx : static_cast<int>(nodes_.size());
    if (target_idx < 0) nodes_.push_back(SchemaNode{});

    // 2) Exact `const` scalar literal
    if (const MiniJson* cnode = dom.find("const")) {
      std::string lit;
      if (serialize_scalar_literal(*cnode, lit)) {
        auto& dst = nodes_[static_cast<size_t>(my_idx)];
        dst.kind = Kind::Literal;
        dst.literals = {std::move(lit)};
        return my_idx;
      }
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Any;
      return my_idx;
    }

    // 3) Scalar `enum` list (up to 64 distinct literals)
    if (const MiniJson* enode = dom.find("enum"); enode && enode->type == MiniJson::Type::Array && !enode->arr.empty()) {
      std::vector<std::string> lits;
      bool all_scalar = (enode->arr.size() <= 64);
      bool all_strings = true;
      for (const auto& elem : enode->arr) {
        if (elem.type != MiniJson::Type::String) all_strings = false;
        std::string lit;
        if (all_scalar && serialize_scalar_literal(elem, lit)) {
          if (std::find(lits.begin(), lits.end(), lit) == lits.end()) {
            lits.push_back(std::move(lit));
          }
        } else {
          all_scalar = false;
        }
      }
      if (all_scalar && !lits.empty()) {
        auto& dst = nodes_[static_cast<size_t>(my_idx)];
        dst.kind = Kind::Literal;
        dst.literals = std::move(lits);
        return my_idx;
      }
      nodes_[static_cast<size_t>(my_idx)].kind = all_strings ? Kind::String : Kind::Any;
      return my_idx;
    }

    // 4) `oneOf` (mutually exclusive) / `anyOf` (disjunctive) union, including sibling object `required` refinements
    //    such as `{type:object, properties:..., required:[id], anyOf/oneOf:[{required:[email]},{required:[phone]}]}`.
    const MiniJson* one_of_node = dom.find("oneOf");
    const MiniJson* any_of_node = dom.find("anyOf");
    if (one_of_node && any_of_node) {
      vx::fail("JsonSchemaGrammar: combining oneOf and anyOf in the same schema node is unsupported");
    }
    const MiniJson* unode = one_of_node ? one_of_node : any_of_node;
    const bool is_one_of = (one_of_node != nullptr);
    const std::string_view union_kw_name = is_one_of ? "oneOf" : "anyOf";
    std::vector<std::vector<std::string>> obj_branch_required_lists;
    bool obj_branch_one_of = false;
    if (unode) {
      if (unode->type != MiniJson::Type::Array || unode->arr.empty()) {
        vx::fail("JsonSchemaGrammar: '{}' must be a non-empty array", union_kw_name);
      }
      bool has_sibling_constraints = false;
      for (const auto& kv : dom.obj) {
        if (kv.first != union_kw_name && is_structural_schema_keyword(kv.first)) {
          has_sibling_constraints = true;
          break;
        }
      }
      if (!has_sibling_constraints) {
        std::vector<int> alts;
        alts.reserve(unode->arr.size());
        for (const auto& br : unode->arr) {
          alts.push_back(self(self, br, -1, depth + 1));
        }
        auto& dst = nodes_[static_cast<size_t>(my_idx)];
        dst.kind = Kind::Union;
        dst.exclusive_union = is_one_of;
        dst.alts = std::move(alts);
        return my_idx;
      }

      const MiniJson* p_type = dom.find("type");
      const bool parent_is_object =
          (p_type && p_type->type == MiniJson::Type::String && p_type->sval == "object") ||
          (!p_type && (dom.find("properties") != nullptr || dom.find("required") != nullptr ||
                       dom.find("additionalProperties") != nullptr));
      if (!parent_is_object || dom.find("items") != nullptr) {
        vx::fail("JsonSchemaGrammar: unsupported sibling constraints combined with '{}'", union_kw_name);
      }
      const MiniJson* parent_props = dom.find("properties");
      auto resolve_branch_ref = [&](const MiniJson* node) -> const MiniJson* {
        int hops = 0;
        while (node && node->type == MiniJson::Type::Object) {
          const MiniJson* rn = node->find("$ref");
          if (!rn) return node;
          if (++hops > 16 || rn->type != MiniJson::Type::String) {
            vx::fail("JsonSchemaGrammar: invalid or cyclic '$ref' inside '{}' branch", union_kw_name);
          }
          for (const auto& kv : node->obj) {
            if (kv.first != "$ref" && is_structural_schema_keyword(kv.first)) {
              vx::fail("JsonSchemaGrammar: sibling constraint alongside '$ref' inside '{}' branch", union_kw_name);
            }
          }
          node = resolve_json_pointer(root_dom, rn->sval);
          if (!node) vx::fail("JsonSchemaGrammar: unresolved '$ref' '{}' inside '{}'", rn->sval, union_kw_name);
        }
        return node;
      };

      obj_branch_required_lists.reserve(unode->arr.size());
      for (const auto& raw_sub : unode->arr) {
        const MiniJson* sub = resolve_branch_ref(&raw_sub);
        if (!sub || sub->type != MiniJson::Type::Object) {
          vx::fail("JsonSchemaGrammar: '{}' branch alongside object constraints must be a schema object", union_kw_name);
        }
        std::vector<std::string> breq;
        for (const auto& kv : sub->obj) {
          if (!is_structural_schema_keyword(kv.first)) continue;
          if (kv.first == "type") {
            if (kv.second.type != MiniJson::Type::String || kv.second.sval != "object") {
              vx::fail("JsonSchemaGrammar: incompatible '{}' branch type alongside object schema", union_kw_name);
            }
          } else if (kv.first == "required") {
            if (kv.second.type != MiniJson::Type::Array) {
              vx::fail("JsonSchemaGrammar: 'required' inside '{}' branch must be an array", union_kw_name);
            }
            for (const auto& elem : kv.second.arr) {
              if (elem.type != MiniJson::Type::String) {
                vx::fail("JsonSchemaGrammar: entries in 'required' must be strings");
              }
              breq.push_back(elem.sval);
            }
          } else if (kv.first == "properties") {
            if (kv.second.type != MiniJson::Type::Object || !parent_props ||
                parent_props->type != MiniJson::Type::Object) {
              vx::fail("JsonSchemaGrammar: unsupported divergent 'properties' in '{}' branch alongside parent object schema",
                       union_kw_name);
            }
            for (const auto& pkv : kv.second.obj) {
              const MiniJson* ppv = parent_props->find(pkv.first);
              if (!ppv || ppv->dump_canonical() != pkv.second.dump_canonical()) {
                vx::fail("JsonSchemaGrammar: unsupported divergent property '{}' in '{}' branch alongside parent object schema",
                         pkv.first, union_kw_name);
              }
            }
          } else {
            vx::fail("JsonSchemaGrammar: unsupported keyword '{}' in '{}' branch alongside parent object schema",
                     kv.first, union_kw_name);
          }
        }
        obj_branch_required_lists.push_back(std::move(breq));
      }
      obj_branch_one_of = is_one_of;
    }

    // 5) Nullable / multi-type array `type: ["string", "null"]`
    const MiniJson* tnode = dom.find("type");
    if (tnode && tnode->type == MiniJson::Type::Array && !tnode->arr.empty()) {
      std::vector<int> alts;
      for (const auto& te : tnode->arr) {
        if (te.type != MiniJson::Type::String) continue;
        if (te.sval == "object" && (dom.find("properties") != nullptr || dom.find("additionalProperties") != nullptr)) {
          MiniJson obj_copy = dom;
          for (auto& kv : obj_copy.obj) {
            if (kv.first == "type") {
              kv.second.type = MiniJson::Type::String;
              kv.second.sval = "object";
              kv.second.arr.clear();
            }
          }
          alts.push_back(self(self, obj_copy, -1, depth + 1));
        } else if (te.sval == "array" && dom.find("items") != nullptr) {
          MiniJson arr_copy = dom;
          for (auto& kv : arr_copy.obj) {
            if (kv.first == "type") {
              kv.second.type = MiniJson::Type::String;
              kv.second.sval = "array";
              kv.second.arr.clear();
            }
          }
          alts.push_back(self(self, arr_copy, -1, depth + 1));
        } else {
          alts.push_back(compile_primitive(te.sval));
        }
      }
      if (alts.empty()) {
        nodes_[static_cast<size_t>(my_idx)].kind = Kind::Any;
      } else if (alts.size() == 1) {
        nodes_[static_cast<size_t>(my_idx)] = nodes_[static_cast<size_t>(alts[0])];
      } else {
        auto& dst = nodes_[static_cast<size_t>(my_idx)];
        dst.kind = Kind::Union;
        dst.alts = std::move(alts);
      }
      return my_idx;
    }

    const std::string tstr = (tnode && tnode->type == MiniJson::Type::String) ? tnode->sval : "";

    if (tstr == "array") {
      int item_idx = any_val_idx_;
      if (const MiniJson* it = dom.find("items")) {
        item_idx = self(self, *it, -1, depth + 1);
      }
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Array;
      nodes_[static_cast<size_t>(my_idx)].items_idx = item_idx;
      return my_idx;
    }
    if (tstr == "object" || dom.find("properties") != nullptr ||
        (tstr.empty() && (dom.find("required") != nullptr || dom.find("additionalProperties") != nullptr))) {
      std::vector<std::string> req_names;
      if (const MiniJson* req = dom.find("required"); req && req->type == MiniJson::Type::Array) {
        for (const auto& elem : req->arr) {
          if (elem.type == MiniJson::Type::String) req_names.push_back(elem.sval);
        }
      }
      bool add_props = true;
      int add_props_schema = any_val_idx_;
      if (const MiniJson* ap = dom.find("additionalProperties")) {
        if (ap->type == MiniJson::Type::Bool) {
          add_props = ap->bval;
        } else if (ap->type == MiniJson::Type::Object) {
          add_props = true;
          add_props_schema = self(self, *ap, -1, depth + 1);
        }
      }

      std::vector<Prop> props;
      uint64_t req_mask = 0;
      if (const MiniJson* pr = dom.find("properties"); pr && pr->type == MiniJson::Type::Object) {
        for (const auto& kv : pr->obj) {
          if (props.size() >= 64) break;
          Prop p;
          p.name = kv.first;
          p.schema_idx = self(self, kv.second, -1, depth + 1);
          p.required = std::find(req_names.begin(), req_names.end(), p.name) != req_names.end();
          if (p.required) req_mask |= (1ull << props.size());
          props.push_back(std::move(p));
        }
      }
      for (const auto& rname : req_names) {
        const bool exists = std::any_of(props.begin(), props.end(),
                                        [&](const Prop& p) { return p.name == rname; });
        if (!exists && props.size() < 64) {
          Prop p;
          p.name = rname;
          p.schema_idx = add_props_schema;
          p.required = true;
          req_mask |= (1ull << props.size());
          props.push_back(std::move(p));
        }
      }

      std::vector<uint64_t> req_any_of;
      if (!obj_branch_required_lists.empty()) {
        req_any_of.reserve(obj_branch_required_lists.size());
        for (const auto& breq : obj_branch_required_lists) {
          uint64_t bmask = 0;
          bool branch_possible = true;
          for (const auto& rname : breq) {
            size_t found_idx = props.size();
            for (size_t i = 0; i < props.size(); ++i) {
              if (props[i].name == rname) {
                found_idx = i;
                break;
              }
            }
            if (found_idx == props.size()) {
              if (!add_props) {
                branch_possible = false;
                break;
              }
              if (props.size() >= 64) {
                vx::fail("JsonSchemaGrammar: object schema required+properties exceeds 64 keys");
              }
              Prop p;
              p.name = rname;
              p.schema_idx = add_props_schema;
              p.required = false;
              props.push_back(std::move(p));
            }
            bmask |= (1ull << found_idx);
          }
          if (branch_possible) {
            req_any_of.push_back(bmask);
          }
        }
        if (req_any_of.empty()) {
          vx::fail("JsonSchemaGrammar: unsatisfiable object 'anyOf'/'oneOf' required constraints");
        }
      }

      auto& dst = nodes_[static_cast<size_t>(my_idx)];
      dst.kind = Kind::Object;
      dst.props = std::move(props);
      dst.required_mask = req_mask;
      dst.required_any_of = std::move(req_any_of);
      dst.required_one_of = obj_branch_one_of;
      dst.additional_props = add_props;
      dst.add_props_schema_idx = add_props_schema;
      return my_idx;
    }
    if (tstr == "string") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::String;
      return my_idx;
    }
    if (tstr == "integer") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Integer;
      return my_idx;
    }
    if (tstr == "number") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Number;
      return my_idx;
    }
    if (tstr == "boolean") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Boolean;
      return my_idx;
    }
    if (tstr == "null") {
      nodes_[static_cast<size_t>(my_idx)].kind = Kind::Null;
      return my_idx;
    }
    nodes_[static_cast<size_t>(my_idx)].kind = Kind::Any;
    return my_idx;
  };

  root_idx_ = compile_into(compile_into, root_dom, -1, 0);

  // Post-compile Union finalization & strict disjointness/exclusivity validation (now all recursive $ref targets have final Kinds!):
  const size_t n_compiled = nodes_.size();
  for (size_t ni = 0; ni < n_compiled; ++ni) {
    if (nodes_[ni].kind != Kind::Union) continue;
    const bool is_excl = nodes_[ni].exclusive_union;
    std::vector<int> flat_alts;
    std::vector<std::string> merged_lits;
    std::vector<uint8_t> vis_union(nodes_.size(), 0);
    bool has_any = false;
    int any_count = 0;
    int non_empty_branch_count = 0;
    auto collect_alts = [&](auto& self_c, int cur_idx, bool top_level) -> void {
      if (cur_idx < 0 || static_cast<size_t>(cur_idx) >= nodes_.size()) return;
      const auto& cn = nodes_[static_cast<size_t>(cur_idx)];
      if (cn.kind == Kind::Any) {
        has_any = true;
        ++any_count;
      } else if (cn.kind == Kind::Union && (!is_excl || top_level || cn.alts.size() == 1)) {
        if (vis_union[static_cast<size_t>(cur_idx)]) return;
        vis_union[static_cast<size_t>(cur_idx)] = 1;
        for (int sub_a : cn.alts) self_c(self_c, sub_a, false);
        vis_union[static_cast<size_t>(cur_idx)] = 0;
      } else if (cn.kind == Kind::Literal) {
        ++non_empty_branch_count;
        for (const auto& lit : cn.literals) {
          const bool dup = (std::find(merged_lits.begin(), merged_lits.end(), lit) != merged_lits.end());
          if (dup && is_excl) {
            vx::fail("JsonSchemaGrammar: oneOf branches overlap on duplicate literal {}", lit);
          }
          if (!dup) merged_lits.push_back(lit);
        }
      } else {
        ++non_empty_branch_count;
        if (std::find(flat_alts.begin(), flat_alts.end(), cur_idx) != flat_alts.end()) {
          if (is_excl) {
            vx::fail("JsonSchemaGrammar: oneOf contains duplicate identical branch");
          }
        } else {
          flat_alts.push_back(cur_idx);
        }
      }
    };
    collect_alts(collect_alts, static_cast<int>(ni), true);
    if (has_any) {
      if (is_excl && (any_count > 1 || non_empty_branch_count > 0)) {
        vx::fail("JsonSchemaGrammar: oneOf cannot combine unrestricted schema with other branches");
      }
      nodes_[ni].kind = Kind::Any;
      nodes_[ni].alts.clear();
      continue;
    }
    if (!merged_lits.empty()) {
      if (merged_lits.size() > 64) {
        vx::fail("JsonSchemaGrammar: union combines {} distinct literals (limit 64)", merged_lits.size());
      }
      const int lidx = static_cast<int>(nodes_.size());
      SchemaNode lnd{};
      lnd.kind = Kind::Literal;
      lnd.literals = std::move(merged_lits);
      nodes_.push_back(std::move(lnd));
      flat_alts.push_back(lidx);
    }
    if (flat_alts.empty()) {
      vx::fail("JsonSchemaGrammar: empty or vacuous cyclic oneOf/anyOf union");
    }
    nodes_[ni].alts = std::move(flat_alts);
  }

  // Validate that every multi-branch Union has unambiguous first-byte dispatch AND preserves `oneOf` exclusivity:
  static constexpr uint8_t kStartBytes[] = {
      '"', '{', '[', 't', 'f', 'n', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
  for (size_t ni = 0; ni < nodes_.size(); ++ni) {
    if (nodes_[ni].kind != Kind::Union || nodes_[ni].alts.size() <= 1) continue;
    const bool is_excl = nodes_[ni].exclusive_union;
    const auto& alts = nodes_[ni].alts;
    for (uint8_t sb : kStartBytes) {
      std::vector<int> matched;
      for (int a : alts) {
        if (node_accepts_first_byte(a, sb)) matched.push_back(a);
      }
      if (matched.size() <= 1) continue;
      if (is_excl) {
        // Under `oneOf`, ANY overlap between two branches (including number vs integer or string vs const literal)
        // violates mutual exclusivity and cannot be flattened to a superset.
        vx::fail("JsonSchemaGrammar: unsupported overlapping oneOf branches for starting byte '{}'",
                 static_cast<char>(sb));
      }
      // Under `anyOf`, permit unambiguous primitive supersets (String > str Literal, Number > Integer/num Literal, Bool/Null > Literal).
      int superset = -1;
      for (int a : matched) {
        const Kind ka = nodes_[static_cast<size_t>(a)].kind;
        if ((sb == '"' && ka == Kind::String) ||
            ((sb == '-' || (sb >= '0' && sb <= '9')) && ka == Kind::Number) ||
            ((sb == 't' || sb == 'f') && ka == Kind::Boolean) ||
            (sb == 'n' && ka == Kind::Null)) {
          superset = a;
          break;
        }
      }
      bool ok = (superset >= 0);
      if (ok) {
        for (int a : matched) {
          if (a == superset) continue;
          const Kind ka = nodes_[static_cast<size_t>(a)].kind;
          const Kind ks = nodes_[static_cast<size_t>(superset)].kind;
          if (ks == Kind::Number && (ka == Kind::Integer || ka == Kind::Literal)) continue;
          if ((ks == Kind::String || ks == Kind::Boolean || ks == Kind::Null) && ka == Kind::Literal) continue;
          ok = false;
          break;
        }
      }
      if (!ok) {
        vx::fail("JsonSchemaGrammar: unsupported ambiguous anyOf union with overlapping branches for starting byte '{}'",
                 static_cast<char>(sb));
      }
    }
  }
}

void JsonSchemaGrammar::push_node(JsonGrammarState& st, int idx) const {
  if (st.frames.size() >= kMaxNestDepth) {
    st.dead = true;
    return;
  }
  const auto& sn = nodes_[static_cast<size_t>(idx)];
  JsonGrammarFrame f{};
  f.node_idx = static_cast<int16_t>(idx);
  switch (sn.kind) {
    case Kind::Array:   f.phase = kArrOpen; break;
    case Kind::Object:  f.phase = kObjOpen; break;
    case Kind::String:  f.phase = kStrOpen; break;
    case Kind::Integer: f.phase = kIntStart; break;
    case Kind::Number:  f.phase = kNumStart; break;
    case Kind::Boolean: f.phase = kBoolOpen; break;
    case Kind::Null:    f.phase = kNullOpen; break;
    case Kind::Literal: f.phase = kLitOpen; break;
    case Kind::Union:   f.phase = kUnionOpen; break;
    case Kind::Any:     f.phase = kAnyStart; break;
  }
  st.frames.push_back(f);
}

bool JsonSchemaGrammar::node_accepts_first_byte(int idx, uint8_t b, int depth) const {
  if (depth > 32 || idx < 0 || static_cast<size_t>(idx) >= nodes_.size()) return false;
  const auto& sn = nodes_[static_cast<size_t>(idx)];
  switch (sn.kind) {
    case Kind::Array:   return b == '[';
    case Kind::Object:  return b == '{';
    case Kind::String:  return b == '"';
    case Kind::Integer:
    case Kind::Number:  return b == '-' || (b >= '0' && b <= '9');
    case Kind::Boolean: return b == 't' || b == 'f';
    case Kind::Null:    return b == 'n';
    case Kind::Literal:
      for (const auto& lit : sn.literals) {
        if (!lit.empty() && static_cast<uint8_t>(lit[0]) == b) return true;
      }
      return false;
    case Kind::Union:
      for (int a : sn.alts) {
        if (node_accepts_first_byte(a, b, depth + 1)) return true;
      }
      return false;
    case Kind::Any:
      return b == '"' || b == '{' || b == '[' || b == 't' || b == 'f' || b == 'n' ||
             b == '-' || (b >= '0' && b <= '9');
  }
  return false;
}

JsonGrammarState JsonSchemaGrammar::start_state() const {
  JsonGrammarState st{};
  push_node(st, root_idx_);
  return st;
}

size_t JsonSchemaGrammar::count_req_any_matched(const SchemaNode& sn, uint64_t seen_mask) {
  size_t matched = 0;
  for (uint64_t rm : sn.required_any_of) {
    if ((seen_mask & rm) == rm) ++matched;
  }
  return matched;
}

bool JsonSchemaGrammar::obj_required_satisfied(const SchemaNode& sn, uint64_t seen_mask) {
  if ((seen_mask & sn.required_mask) != sn.required_mask) return false;
  if (sn.required_any_of.empty()) return true;
  const size_t matched = count_req_any_matched(sn, seen_mask);
  return sn.required_one_of ? (matched == 1) : (matched >= 1);
}

bool JsonSchemaGrammar::can_complete_one_of(const SchemaNode& sn, uint64_t next_seen) {
  if (!sn.required_one_of || sn.required_any_of.empty()) return true;
  const uint64_t must_have = next_seen | sn.required_mask;
  const size_t matched = count_req_any_matched(sn, must_have);
  if (matched > 1) return false;
  if (matched == 1) return true;
  for (uint64_t rm : sn.required_any_of) {
    if (count_req_any_matched(sn, must_have | rm) == 1) return true;
  }
  return false;
}

uint64_t JsonSchemaGrammar::valid_next_key_mask(const SchemaNode& sn, uint64_t seen_mask) {
  const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
  const uint64_t avail = all_p & ~seen_mask;
  if (avail == 0 || !sn.required_one_of || sn.required_any_of.empty()) return avail;
  uint64_t valid = 0;
  for (size_t p = 0; p < sn.props.size(); ++p) {
    const uint64_t bit = 1ull << p;
    if ((avail & bit) && can_complete_one_of(sn, seen_mask | bit)) {
      valid |= bit;
    }
  }
  return valid;
}

bool JsonSchemaGrammar::has_any_valid_next_key(const SchemaNode& sn, uint64_t seen_mask) {
  if (sn.additional_props) return true;
  return valid_next_key_mask(sn, seen_mask) != 0;
}

bool JsonSchemaGrammar::step_byte(JsonGrammarState& st, uint8_t b) const {
  if (st.dead) return false;
  auto fail = [&]() -> bool {
    st.dead = true;
    return false;
  };
  auto accept_ws = [&]() -> bool {
    if (st.ws_run >= kMaxWsRun) return fail();
    ++st.ws_run;
    return true;
  };
  auto feed_key_semantic_byte = [](const SchemaNode& sn, JsonGrammarFrame& f, uint8_t sb) -> bool {
    if (f.key_pos >= kMaxObjKeyBytes) return false;
    uint64_t next_cand = 0;
    for (size_t p = 0; p < sn.props.size(); ++p) {
      if ((f.cand_mask & (1ull << p)) &&
          f.key_pos < sn.props[p].name.size() &&
          static_cast<uint8_t>(sn.props[p].name[f.key_pos]) == sb) {
        next_cand |= (1ull << p);
      }
    }
    if (!sn.additional_props && next_cand == 0) return false;
    f.cand_mask = next_cand;
    ++f.key_pos;
    return true;
  };
  auto feed_key_codepoint = [&](const SchemaNode& sn, JsonGrammarFrame& f, uint32_t cp) -> bool {
    std::string utf8;
    append_utf8_codepoint(utf8, cp);
    for (char c : utf8) {
      if (!feed_key_semantic_byte(sn, f, static_cast<uint8_t>(c))) return false;
    }
    return true;
  };
  auto cand_matches_hex_prefix = [](const SchemaNode& sn, uint64_t cand_mask, uint16_t key_pos,
                                    uint16_t partial_val, uint8_t nibbles_done, uint16_t hi_surr) -> bool {
    if (sn.additional_props) return true;
    const unsigned shift = static_cast<unsigned>(4 * (4 - nibbles_done));
    const uint32_t range_lo = static_cast<uint32_t>(partial_val) << shift;
    const uint32_t range_hi = range_lo | ((shift == 0) ? 0u : ((1u << shift) - 1u));
    for (size_t p = 0; p < sn.props.size(); ++p) {
      if ((cand_mask & (1ull << p)) == 0) continue;
      uint32_t cp = 0;
      if (!decode_utf8_at(sn.props[p].name, key_pos, cp)) continue;
      if (hi_surr == 0) {
        if (cp <= 0xFFFFu) {
          if ((static_cast<uint16_t>(cp) >> shift) == partial_val) return true;
          if (cp == 0xFFFDu && range_lo <= 0xDFFFu && range_hi >= 0xD800u) return true;
        } else {
          const uint16_t target_hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
          if ((target_hi >> shift) == partial_val) return true;
        }
      } else {
        if (cp >= 0x10000u) {
          const uint16_t target_hi = static_cast<uint16_t>(0xD800u + ((cp - 0x10000u) >> 10));
          const uint16_t target_lo = static_cast<uint16_t>(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
          if (target_hi == hi_surr && (target_lo >> shift) == partial_val) return true;
        } else if (cp == 0xFFFDu) {
          uint32_t next_cp = 0;
          if (decode_utf8_at(sn.props[p].name, static_cast<size_t>(key_pos) + 3u, next_cp)) {
            if (next_cp <= 0xFFFFu) {
              if ((static_cast<uint16_t>(next_cp) >> shift) == partial_val) return true;
            } else {
              const uint16_t next_hi = static_cast<uint16_t>(0xD800u + ((next_cp - 0x10000u) >> 10));
              if ((next_hi >> shift) == partial_val) return true;
            }
          }
        }
      }
    }
    return false;
  };

  for (int hop = 0; hop < 24; ++hop) {
    if (st.dead) return false;
    if (st.frames.empty()) {
      if (is_json_ws(b)) return accept_ws();
      return fail();
    }

    JsonGrammarFrame& f = st.frames.back();
    const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];

    switch (f.phase) {
      case kArrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '[') {
          st.ws_run = 0;
          f.phase = kArrFirstOrEnd;
          return true;
        }
        return fail();
      }
      case kArrFirstOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }
      case kArrAfterElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == ',') {
          f.phase = kArrNextElem;
          return true;
        }
        if (b == ']') {
          st.frames.pop_back();
          return true;
        }
        return fail();
      }
      case kArrNextElem: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        f.phase = kArrAfterElem;
        push_node(st, sn.items_idx);
        continue;
      }

      case kObjOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '{') {
          st.ws_run = 0;
          f.phase = kObjFirstKeyOrEnd;
          return true;
        }
        return fail();
      }
      case kObjFirstKeyOrEnd: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if (!obj_required_satisfied(sn, f.seen_mask)) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          f.cand_mask = sn.additional_props ? avail : valid_next_key_mask(sn, f.seen_mask);
          f.key_pos = 0;
          f.aux = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          st.utf8_rem = 0;
          st.key_hi_surr = 0;
          return true;
        }
        return fail();
      }
      case kObjAfterVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '}') {
          if (!obj_required_satisfied(sn, f.seen_mask)) return fail();
          st.frames.pop_back();
          return true;
        }
        if (b == ',') {
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          f.phase = kObjNextKey;
          return true;
        }
        return fail();
      }
      case kObjNextKey: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') {
          const uint64_t all_p = (sn.props.size() >= 64) ? ~0ull : ((1ull << sn.props.size()) - 1ull);
          const uint64_t avail = all_p & ~f.seen_mask;
          if (!has_any_valid_next_key(sn, f.seen_mask)) return fail();
          f.cand_mask = sn.additional_props ? avail : valid_next_key_mask(sn, f.seen_mask);
          f.key_pos = 0;
          f.aux = 0;
          f.sub = 0xFF;
          f.phase = kObjInKey;
          st.utf8_rem = 0;
          st.key_hi_surr = 0;
          return true;
        }
        return fail();
      }
      case kObjInKey: {
        if (st.utf8_rem > 0) {
          if (b < st.utf8_min || b > st.utf8_max) return fail();
          if (!feed_key_semantic_byte(sn, f, b)) return fail();
          --st.utf8_rem;
          st.utf8_min = 0x80;
          st.utf8_max = 0xBF;
          return true;
        }
        if (b == '"') {
          for (size_t p = 0; p < sn.props.size(); ++p) {
            if ((f.cand_mask & (1ull << p)) && sn.props[p].name.size() == f.key_pos) {
              if (!can_complete_one_of(sn, f.seen_mask | (1ull << p))) {
                return fail();
              }
              f.sub = static_cast<uint8_t>(p);
              f.phase = kObjColon;
              return true;
            }
          }
          if (sn.additional_props && f.key_pos <= kMaxObjKeyBytes) {
            f.sub = 0xFF;
            f.phase = kObjColon;
            return true;
          }
          return fail();
        }
        if (b < 0x20 || f.key_pos >= kMaxObjKeyBytes) return fail();
        if (b == '\\') {
          if (!sn.additional_props) {
            bool any_longer = false;
            for (size_t p = 0; p < sn.props.size(); ++p) {
              if ((f.cand_mask & (1ull << p)) && f.key_pos < sn.props[p].name.size()) {
                any_longer = true;
                break;
              }
            }
            if (!any_longer) return fail();
          }
          f.phase = kObjKeyEsc;
          return true;
        }
        if (b >= 0x80) {
          if (b >= 0xC2 && b <= 0xDF) {
            st.utf8_rem = 1; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xE0) {
            st.utf8_rem = 2; st.utf8_min = 0xA0; st.utf8_max = 0xBF;
          } else if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
            st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xED) {
            st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0x9F;
          } else if (b == 0xF0) {
            st.utf8_rem = 3; st.utf8_min = 0x90; st.utf8_max = 0xBF;
          } else if (b >= 0xF1 && b <= 0xF3) {
            st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0xBF;
          } else if (b == 0xF4) {
            st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0x8F;
          } else {
            return fail();
          }
          if (static_cast<uint16_t>(f.key_pos + st.utf8_rem) >= kMaxObjKeyBytes) return fail();
        }
        if (!feed_key_semantic_byte(sn, f, b)) return fail();
        return true;
      }
      case kObjKeyEsc: {
        uint8_t dec = 0;
        bool simple = true;
        switch (b) {
          case '"': dec = '"'; break;
          case '\\': dec = '\\'; break;
          case '/': dec = '/'; break;
          case 'b': dec = '\b'; break;
          case 'f': dec = '\f'; break;
          case 'n': dec = '\n'; break;
          case 'r': dec = '\r'; break;
          case 't': dec = '\t'; break;
          default: simple = false; break;
        }
        if (simple) {
          if (!feed_key_semantic_byte(sn, f, dec)) return fail();
          f.phase = kObjInKey;
          return true;
        }
        if (b == 'u') {
          f.aux = 0;
          f.sub = 0;
          f.phase = kObjKeyHex;
          return true;
        }
        return fail();
      }
      case kObjKeyHex: {
        if (!is_hex_digit(b)) return fail();
        f.aux = static_cast<uint16_t>((f.aux << 4) | static_cast<uint16_t>(hex_nibble(static_cast<char>(b))));
        ++f.sub;
        if (!cand_matches_hex_prefix(sn, f.cand_mask, f.key_pos, f.aux, f.sub, /*hi_surr=*/0)) {
          return fail();
        }
        if (f.sub >= 4) {
          const uint16_t u16 = f.aux;
          f.aux = 0;
          f.sub = 0xFF;
          if (u16 >= 0xD800u && u16 <= 0xDBFFu) {
            st.key_hi_surr = u16;
            f.phase = kObjKeyAfterHiSurr;
          } else if (u16 >= 0xDC00u && u16 <= 0xDFFFu) {
            if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
            f.phase = kObjInKey;
          } else {
            if (!feed_key_codepoint(sn, f, u16)) return fail();
            f.phase = kObjInKey;
          }
        }
        return true;
      }
      case kObjKeyAfterHiSurr: {
        if (b == '\\') {
          f.phase = kObjKeyAfterHiEsc;
          return true;
        }
        st.key_hi_surr = 0;
        if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
        f.phase = kObjInKey;
        continue;
      }
      case kObjKeyAfterHiEsc: {
        if (b == 'u') {
          f.aux = 0;
          f.sub = 0;
          f.phase = kObjKeyAfterHiHex;
          return true;
        }
        st.key_hi_surr = 0;
        if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
        f.phase = kObjKeyEsc;
        continue;
      }
      case kObjKeyAfterHiHex: {
        if (!is_hex_digit(b)) return fail();
        f.aux = static_cast<uint16_t>((f.aux << 4) | static_cast<uint16_t>(hex_nibble(static_cast<char>(b))));
        ++f.sub;
        if (!cand_matches_hex_prefix(sn, f.cand_mask, f.key_pos, f.aux, f.sub, st.key_hi_surr)) {
          return fail();
        }
        if (f.sub >= 4) {
          const uint16_t hi = st.key_hi_surr;
          const uint16_t lo = f.aux;
          st.key_hi_surr = 0;
          f.aux = 0;
          f.sub = 0xFF;
          if (lo >= 0xDC00u && lo <= 0xDFFFu) {
            const uint32_t cp = 0x10000u +
                                (((static_cast<uint32_t>(hi) - 0xD800u) << 10) |
                                 (static_cast<uint32_t>(lo) - 0xDC00u));
            if (!feed_key_codepoint(sn, f, cp)) return fail();
            f.phase = kObjInKey;
          } else {
            if (!feed_key_codepoint(sn, f, 0xFFFDu)) return fail();
            if (lo >= 0xD800u && lo <= 0xDBFFu) {
              st.key_hi_surr = lo;
              f.phase = kObjKeyAfterHiSurr;
            } else {
              if (!feed_key_codepoint(sn, f, lo)) return fail();
              f.phase = kObjInKey;
            }
          }
        }
        return true;
      }
      case kObjColon: {
        if (is_json_ws(b)) return accept_ws();
        if (b == ':') {
          st.ws_run = 0;
          f.phase = kObjVal;
          return true;
        }
        return fail();
      }
      case kObjVal: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        int child_idx = sn.add_props_schema_idx;
        if (f.sub != 0xFF && f.sub < sn.props.size()) {
          f.seen_mask |= (1ull << f.sub);
          child_idx = sn.props[f.sub].schema_idx;
        }
        f.phase = kObjAfterVal;
        push_node(st, child_idx);
        if (st.dead) return false;
        continue;
      }

      case kStrOpen: {
        if (is_json_ws(b)) return accept_ws();
        if (b == '"') {
          st.ws_run = 0;
          st.utf8_rem = 0;
          f.phase = kStrBody;
          return true;
        }
        return fail();
      }
      case kStrBody: {
        if (st.utf8_rem > 0) {
          if (b < st.utf8_min || b > st.utf8_max) return fail();
          --st.utf8_rem;
          st.utf8_min = 0x80;
          st.utf8_max = 0xBF;
          return true;
        }
        if (b == '"') {
          st.frames.pop_back();
          return true;
        }
        if (b == '\\') {
          f.phase = kStrEsc;
          return true;
        }
        if (b >= 0x20 && b <= 0x7F) return true;
        if (b >= 0xC2 && b <= 0xDF) {
          st.utf8_rem = 1; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xE0) {
          st.utf8_rem = 2; st.utf8_min = 0xA0; st.utf8_max = 0xBF; return true;
        }
        if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xED) {
          st.utf8_rem = 2; st.utf8_min = 0x80; st.utf8_max = 0x9F; return true;
        }
        if (b == 0xF0) {
          st.utf8_rem = 3; st.utf8_min = 0x90; st.utf8_max = 0xBF; return true;
        }
        if (b >= 0xF1 && b <= 0xF3) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0xBF; return true;
        }
        if (b == 0xF4) {
          st.utf8_rem = 3; st.utf8_min = 0x80; st.utf8_max = 0x8F; return true;
        }
        return fail();
      }
      case kStrEsc: {
        if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
          f.phase = kStrBody;
          return true;
        }
        if (b == 'u') {
          f.phase = kStrHex;
          f.sub = 0;
          return true;
        }
        return fail();
      }
      case kStrHex: {
        if (!is_hex_digit(b)) return fail();
        if (++f.sub >= 4) f.phase = kStrBody;
        return true;
      }

      case kIntStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kIntAfterSign; return true; }
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntAfterSign: {
        if (b == '0') { f.phase = kIntZeroDone; return true; }
        if (b >= '1' && b <= '9') { f.phase = kIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kIntZeroDone: {
        if ((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }
      case kIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 32) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.' || b == 'e' || b == 'E') return fail();
        st.frames.pop_back();
        continue;
      }

      case kNumStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '-') { f.phase = kNumAfterSign; return true; }
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumAfterSign: {
        if (b == '0') { f.phase = kNumIntZero; return true; }
        if (b >= '1' && b <= '9') { f.phase = kNumIntDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumIntZero: {
        if (b >= '0' && b <= '9') return fail();
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumIntDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 32) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == '.') { f.phase = kNumDot; return true; }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumDot: {
        if (b >= '0' && b <= '9') { f.phase = kNumFracDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumFracDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 32) return fail();
          ++f.key_pos;
          return true;
        }
        if (b == 'e' || b == 'E') { f.phase = kNumExpSign; return true; }
        st.frames.pop_back();
        continue;
      }
      case kNumExpSign: {
        if (b == '+' || b == '-') { f.phase = kNumExpAfterSign; return true; }
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpAfterSign: {
        if (b >= '0' && b <= '9') { f.phase = kNumExpDigits; f.key_pos = 1; return true; }
        return fail();
      }
      case kNumExpDigits: {
        if (b >= '0' && b <= '9') {
          if (f.key_pos >= 6) return fail();
          ++f.key_pos;
          return true;
        }
        st.frames.pop_back();
        continue;
      }

      case kBoolOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        return fail();
      }
      case kBoolTrue: {
        constexpr char kLit[5] = "true";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }
      case kBoolFalse: {
        constexpr char kLit[6] = "false";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 5) st.frames.pop_back();
        return true;
      }

      case kNullOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        return fail();
      }
      case kNullBody: {
        constexpr char kLit[5] = "null";
        if (b != static_cast<uint8_t>(kLit[f.sub])) return fail();
        if (++f.sub == 4) st.frames.pop_back();
        return true;
      }

      case kLitOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        const size_t nlit = std::min<size_t>(64, sn.literals.size());
        if (nlit == 0) return fail();
        f.cand_mask = (nlit >= 64) ? ~0ull : ((1ull << nlit) - 1ull);
        f.key_pos = 0;
        f.phase = kLitMatch;
        continue;
      }
      case kLitMatch: {
        uint64_t next_cand = 0;
        bool has_exact_done = false;
        bool exact_is_num = false;
        for (size_t p = 0; p < sn.literals.size() && p < 64; ++p) {
          if (!(f.cand_mask & (1ull << p))) continue;
          const std::string& lit = sn.literals[p];
          if (f.key_pos < lit.size() && static_cast<uint8_t>(lit[f.key_pos]) == b) {
            next_cand |= (1ull << p);
          } else if (f.key_pos == lit.size()) {
            has_exact_done = true;
            if (!lit.empty() && (lit[0] == '-' || (lit[0] >= '0' && lit[0] <= '9'))) {
              exact_is_num = true;
            }
          }
        }
        if (next_cand != 0) {
          f.cand_mask = next_cand;
          ++f.key_pos;
          // Pop immediately if all remaining candidates are complete AND non-extendable (e.g. quoted strings, bool, null)
          bool any_longer = false;
          for (size_t p = 0; p < sn.literals.size() && p < 64; ++p) {
            if ((f.cand_mask & (1ull << p)) && f.key_pos < sn.literals[p].size()) {
              any_longer = true;
              break;
            }
          }
          if (!any_longer) {
            st.frames.pop_back();
          }
          return true;
        }
        if (has_exact_done) {
          if (exact_is_num && ((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E')) {
            return fail();
          }
          st.frames.pop_back();
          continue;
        }
        return fail();
      }

      case kUnionOpen: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        int chosen = -1;
        for (int a : sn.alts) {
          if (!node_accepts_first_byte(a, b)) continue;
          if (chosen < 0) {
            chosen = a;
          } else {
            const Kind kc = nodes_[static_cast<size_t>(chosen)].kind;
            const Kind ka = nodes_[static_cast<size_t>(a)].kind;
            if (ka == Kind::String && kc == Kind::Literal) chosen = a;
            else if (ka == Kind::Number && (kc == Kind::Integer || kc == Kind::Literal)) chosen = a;
            else if (ka == Kind::Boolean && kc == Kind::Literal) chosen = a;
            else if (ka == Kind::Null && kc == Kind::Literal) chosen = a;
          }
        }
        if (chosen < 0) return fail();
        st.frames.pop_back();
        push_node(st, chosen);
        if (st.dead) return false;
        continue;
      }

      case kAnyStart: {
        if (is_json_ws(b)) return accept_ws();
        st.ws_run = 0;
        if (b == '"') { f.phase = kStrBody; st.utf8_rem = 0; return true; }
        if (b == 't') { f.phase = kBoolTrue; f.sub = 1; return true; }
        if (b == 'f') { f.phase = kBoolFalse; f.sub = 1; return true; }
        if (b == 'n') { f.phase = kNullBody; f.sub = 1; return true; }
        if (b == '-' || (b >= '0' && b <= '9')) { f.phase = kNumStart; continue; }
        if (b == '[') {
          st.frames.pop_back();
          push_node(st, any_arr_idx_);
          if (st.dead) return false;
          st.frames.back().phase = kArrFirstOrEnd;
          return true;
        }
        if (b == '{') {
          st.frames.pop_back();
          push_node(st, any_obj_idx_);
          if (st.dead) return false;
          st.frames.back().phase = kObjFirstKeyOrEnd;
          return true;
        }
        return fail();
      }
      default:
        return fail();
    }
  }
  return fail();
}

bool JsonSchemaGrammar::step_bytes(JsonGrammarState& st, std::string_view bytes) const {
  for (char c : bytes) {
    if (!step_byte(st, static_cast<uint8_t>(c))) return false;
  }
  return true;
}

bool JsonSchemaGrammar::can_end(const JsonGrammarState& st) const {
  if (st.dead || st.utf8_rem != 0 || st.key_hi_surr != 0) return false;
  if (st.frames.empty()) return true;
  if (st.frames.size() == 1) {
    const JsonGrammarFrame& f = st.frames[0];
    const uint8_t ph = f.phase;
    if (ph == kLitMatch) {
      const auto& sn = nodes_[static_cast<size_t>(f.node_idx)];
      for (size_t p = 0; p < sn.literals.size() && p < 64; ++p) {
        if ((f.cand_mask & (1ull << p)) && sn.literals[p].size() == f.key_pos) return true;
      }
      return false;
    }
    return ph == kIntZeroDone || ph == kIntDigits ||
           ph == kNumIntZero  || ph == kNumIntDigits ||
           ph == kNumFracDigits || ph == kNumExpDigits;
  }
  return false;
}

bool JsonSchemaGrammar::is_token_allowed(const JsonGrammarState& st, int32_t token_id) const {
  if (st.dead || token_id < 0 || token_id >= trie_->vocab_size()) return false;
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return can_end(st);
  }
  if (trie_->is_special(token_id)) return false;
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty()) return false;
  JsonGrammarState copy = st;
  return step_bytes(copy, bytes);
}

JsonGrammarState JsonSchemaGrammar::advance(const JsonGrammarState& st, int32_t token_id) const {
  if (std::find(end_tokens_.begin(), end_tokens_.end(), token_id) != end_tokens_.end()) {
    return st;
  }
  JsonGrammarState nxt = st;
  if (trie_->is_special(token_id)) {
    nxt.dead = true;
    return nxt;
  }
  const std::string_view bytes = trie_->token_bytes(token_id);
  if (bytes.empty() || !step_bytes(nxt, bytes)) {
    nxt.dead = true;
  }
  return nxt;
}

std::string JsonSchemaGrammar::serialize_state(const JsonGrammarState& st) {
  constexpr size_t kFrameBytes = 24;
  std::string key;
  key.resize(7 + st.frames.size() * kFrameBytes);
  key[0] = st.dead ? 1 : 0;
  key[1] = static_cast<char>(st.utf8_rem);
  key[2] = static_cast<char>(st.utf8_min);
  key[3] = static_cast<char>(st.utf8_max);
  key[4] = static_cast<char>(st.ws_run);
  std::memcpy(key.data() + 5, &st.key_hi_surr, 2);
  char* dst = key.data() + 7;
  for (const auto& f : st.frames) {
    std::memcpy(dst + 0, &f.node_idx, 2);
    dst[2] = static_cast<char>(f.phase);
    dst[3] = static_cast<char>(f.sub);
    std::memcpy(dst + 4, &f.key_pos, 2);
    std::memcpy(dst + 6, &f.aux, 2);
    std::memcpy(dst + 8, &f.seen_mask, 8);
    std::memcpy(dst + 16, &f.cand_mask, 8);
    dst += kFrameBytes;
  }
  return key;
}

std::shared_ptr<const std::vector<uint64_t>> JsonSchemaGrammar::allowed_bitset_shared(const JsonGrammarState& st) const {
  const std::string key = serialize_state(st);
  if (auto it = mask_cache_.find(key); it != mask_cache_.end()) {
    return it->second;
  }

  const int32_t V = trie_->vocab_size();
  auto bits_mut = std::make_shared<std::vector<uint64_t>>(static_cast<size_t>((V + 63) / 64), 0ull);
  auto& bits = *bits_mut;

  if (!st.dead) {
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    std::vector<JsonGrammarState> depth_states(trie_->max_depth() + 1);
    depth_states[0] = st;

    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    while (idx < n) {
      const auto& nd = nodes[idx];
      JsonGrammarState cur = depth_states[nd.depth - 1];
      if (!step_byte(cur, nd.byte)) {
        idx = nd.skip;
        continue;
      }
      depth_states[nd.depth] = std::move(cur);
      for (uint32_t k = nd.tok_beg; k < nd.tok_end; ++k) {
        const int32_t tid = tids[k];
        bits[static_cast<size_t>(tid >> 6)] |= (1ull << (tid & 63));
      }
      ++idx;
    }

    if (can_end(st)) {
      for (int32_t eid : end_tokens_) {
        if (eid >= 0 && eid < V) {
          bits[static_cast<size_t>(eid >> 6)] |= (1ull << (eid & 63));
        }
      }
    }
  }

  if (mask_cache_.size() >= kMaxMaskCacheEntries) {
    mask_cache_.clear();
  }
  std::shared_ptr<const std::vector<uint64_t>> entry = std::move(bits_mut);
  auto [ins, _] = mask_cache_.emplace(key, std::move(entry));
  return ins->second;
}

const std::vector<uint64_t>& JsonSchemaGrammar::allowed_bitset(const JsonGrammarState& st) const {
  return *allowed_bitset_shared(st);
}

int32_t JsonSchemaGrammar::mask_logits(const JsonGrammarState& st, float* logits, int V) const {
  const auto bits_sp = allowed_bitset_shared(st);
  const auto& bits = *bits_sp;
  const int lim = std::min(V, trie_->vocab_size());
  int32_t best_id = 0;
  float best_val = -1e38f;
  bool any_allowed = false;

  for (int i = 0; i < lim; ++i) {
    const bool ok = (bits[static_cast<size_t>(i >> 6)] & (1ull << (i & 63))) != 0;
    if (!ok) {
      logits[i] = -1e38f;
    } else if (!any_allowed || logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
      any_allowed = true;
    }
  }
  for (int i = lim; i < V; ++i) logits[i] = -1e38f;

  if (!any_allowed && !end_tokens_.empty() && end_tokens_[0] >= 0 && end_tokens_[0] < V) {
    best_id = end_tokens_[0];
    logits[best_id] = 0.0f;
  }
  return best_id;
}

int32_t JsonSchemaGrammar::single_allowed_token(const JsonGrammarState& st) const {
  if (st.dead) return -1;
  const auto bits_sp = allowed_bitset_shared(st);
  const auto& bits = *bits_sp;
  int32_t found = -1;
  for (size_t w = 0; w < bits.size(); ++w) {
    uint64_t m = bits[w];
    if (m == 0) continue;
    if (found >= 0 || (m & (m - 1)) != 0) return -1;
    int bit = 0;
    while (((m >> bit) & 1ull) == 0) ++bit;
    found = static_cast<int32_t>(w * 64 + static_cast<size_t>(bit));
  }
  return found;
}

std::vector<int32_t> JsonSchemaGrammar::forced_tokens(const JsonGrammarState& st, int max_tokens) const {
  std::vector<int32_t> out;
  if (st.dead || max_tokens <= 0) return out;

  auto match_longest_trie_tok = [&](std::string_view lit) -> int32_t {
    if (lit.empty()) return -1;
    const auto& nodes = trie_->nodes();
    const auto& tids = trie_->tok_ids();
    uint32_t idx = 0;
    const uint32_t n = static_cast<uint32_t>(nodes.size());
    uint32_t cur_end = n;
    int32_t best_tok = -1;
    for (size_t d = 0; d < lit.size(); ++d) {
      const uint8_t want = static_cast<uint8_t>(lit[d]);
      bool found_child = false;
      while (idx < cur_end) {
        const auto& nd = nodes[idx];
        if (nd.depth != d + 1) {
          idx = nd.skip;
          continue;
        }
        if (nd.byte == want) {
          if (nd.tok_beg < nd.tok_end) {
            best_tok = tids[nd.tok_beg];
          }
          cur_end = nd.skip;
          idx = idx + 1;
          found_child = true;
          break;
        }
        if (nd.byte > want) break;
        idx = nd.skip;
      }
      if (!found_child) break;
    }
    return best_tok;
  };

  JsonGrammarState cur = st;
  while (static_cast<int>(out.size()) < max_tokens && !cur.dead) {
    // 1) Check mandatory deterministic literal byte suffix from current PDA state (O(1)):
    std::string literal;
    if (!cur.frames.empty()) {
      const JsonGrammarFrame& f = cur.frames.back();
      const SchemaNode& sn = nodes_[static_cast<size_t>(f.node_idx)];
      if (f.phase == kObjInKey && cur.utf8_rem == 0 && cur.key_hi_surr == 0 && !sn.additional_props &&
          f.cand_mask != 0 && (f.cand_mask & (f.cand_mask - 1)) == 0) {
        int p = 0;
        while (((f.cand_mask >> p) & 1ull) == 0) ++p;
        if (static_cast<size_t>(p) < sn.props.size() && f.key_pos <= sn.props[static_cast<size_t>(p)].name.size()) {
          literal = sn.props[static_cast<size_t>(p)].name.substr(f.key_pos);
          literal.push_back('"');
          literal.push_back(':');
        }
      } else if (f.phase == kBoolTrue && f.sub < 4) {
        literal = std::string("true").substr(f.sub);
      } else if (f.phase == kBoolFalse && f.sub < 5) {
        literal = std::string("false").substr(f.sub);
      } else if (f.phase == kNullBody && f.sub < 4) {
        literal = std::string("null").substr(f.sub);
      } else if ((f.phase == kObjFirstKeyOrEnd || f.phase == kObjNextKey) && !sn.additional_props) {
        const uint64_t avail = valid_next_key_mask(sn, f.seen_mask);
        const bool req_ok = obj_required_satisfied(sn, f.seen_mask);
        const bool must_add_key = (f.phase == kObjNextKey) || !req_ok;
        if (must_add_key && avail != 0 && (avail & (avail - 1)) == 0) {
          int p = 0;
          while (((avail >> p) & 1ull) == 0) ++p;
          if (static_cast<size_t>(p) < sn.props.size()) {
            literal.push_back('"');
            literal += sn.props[static_cast<size_t>(p)].name;
            literal.push_back('"');
            literal.push_back(':');
          }
        }
      } else if (f.phase == kObjColon) {
        literal = ":";
      } else if (f.phase == kLitOpen && sn.literals.size() == 1) {
        literal = sn.literals[0];
      } else if (f.phase == kLitMatch && f.cand_mask != 0 && (f.cand_mask & (f.cand_mask - 1)) == 0) {
        int p = 0;
        while (((f.cand_mask >> p) & 1ull) == 0) ++p;
        if (static_cast<size_t>(p) < sn.literals.size() && f.key_pos < sn.literals[static_cast<size_t>(p)].size()) {
          literal = sn.literals[static_cast<size_t>(p)].substr(f.key_pos);
        }
      }
    }

    int32_t next_tok = -1;
    if (!literal.empty()) {
      const int32_t mt = match_longest_trie_tok(literal);
      if (mt >= 0 && is_token_allowed(cur, mt)) {
        next_tok = mt;
      }
    }
    if (next_tok < 0) {
      next_tok = single_allowed_token(cur);
    }
    if (next_tok < 0) break;

    out.push_back(next_tok);
    if (std::find(end_tokens_.begin(), end_tokens_.end(), next_tok) != end_tokens_.end()) {
      break;
    }
    cur = advance(cur, next_tok);
  }
  return out;
}

bool JsonSchemaGrammar::validate_complete_json(std::string_view json_text) const {
  JsonGrammarState st = start_state();
  if (!step_bytes(st, json_text)) return false;
  return can_end(st);
}

std::string extract_json_schema_field(std::string_view raw_prompt_json) {
  const size_t key_pos = raw_prompt_json.find("\"json_schema\"");
  if (key_pos == std::string_view::npos) return {};
  const size_t colon = raw_prompt_json.find(':', key_pos + 13);
  if (colon == std::string_view::npos) return {};
  size_t brace = colon + 1;
  while (brace < raw_prompt_json.size() && is_json_ws(static_cast<uint8_t>(raw_prompt_json[brace]))) {
    ++brace;
  }
  if (brace >= raw_prompt_json.size() || raw_prompt_json[brace] != '{') return {};

  int depth = 0;
  bool in_str = false;
  for (size_t i = brace; i < raw_prompt_json.size(); ++i) {
    const char c = raw_prompt_json[i];
    if (in_str) {
      if (c == '\\') {
        ++i;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      if (--depth == 0) {
        return std::string(raw_prompt_json.substr(brace, i - brace + 1));
      }
    }
  }
  return {};
}

}  // namespace axd::spec
