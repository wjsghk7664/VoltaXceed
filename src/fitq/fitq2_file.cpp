#include "fitq/fitq2_file.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/sha256.h"

namespace fs = std::filesystem;

namespace vx::fitq2 {
namespace {

using json = nlohmann::json;

constexpr bool is_pow2_i64(int64_t x) { return x >= 1 && (x & (x - 1)) == 0; }

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool is_hex64_lower(std::string_view s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_plain_safe_filename(std::string_view fn) {
  if (fn.empty() || fn == "." || fn == "..") return false;
  for (char c : fn) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '-';
    if (!ok) return false;
  }
  return true;
}

bool is_valid_shard_filename(std::string_view fn) {
  return is_plain_safe_filename(fn) && ends_with(fn, ".safetensors");
}

bool is_valid_source_filename_v2(std::string_view fn) {
  if (!is_plain_safe_filename(fn)) return false;
  if (fn == kFitq2ManifestName) return false;
  if (ends_with(fn, ".fitq") || ends_with(fn, ".fitq.shard")) return false;
  if (ends_with(fn, ".safetensors") || ends_with(fn, ".safetensors.index.json")) return false;
  return true;
}

bool is_pad_st_name(std::string_view name) {
  return name == "__fitq_shard_pad" || starts_with(name, "__fitq_pad_");
}

bool is_aligned_part_st_name(std::string_view name) {
  return ends_with(name, ".streams") || ends_with(name, ".q") ||
         ends_with(name, ".s_row") || ends_with(name, ".scales");
}

std::string index_filename_for_shards(const std::vector<ShardDescriptor>& shards) {
  if (shards.empty()) return "model.safetensors.index.json";
  const std::string& fn = shards[0].file;
  // Match ^(.+?)-\d{5}-of-\d{5}\.safetensors$
  constexpr std::string_view kExt = ".safetensors";
  if (fn.size() > kExt.size() + 15 && ends_with(fn, kExt)) {
    const size_t suf_pos = fn.size() - kExt.size() - 15;
    const std::string_view suf(fn.data() + suf_pos, 15);
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    if (suf[0] == '-' && is_digit(suf[1]) && is_digit(suf[2]) && is_digit(suf[3]) &&
        is_digit(suf[4]) && is_digit(suf[5]) && suf.substr(6, 4) == "-of-" &&
        is_digit(suf[10]) && is_digit(suf[11]) && is_digit(suf[12]) &&
        is_digit(suf[13]) && is_digit(suf[14])) {
      return fn.substr(0, suf_pos) + ".safetensors.index.json";
    }
  }
  if (ends_with(fn, kExt)) {
    return fn.substr(0, fn.size() - kExt.size()) + ".safetensors.index.json";
  }
  return "model.safetensors.index.json";
}

bool validate_utf8(std::string_view s) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const uint8_t b = p[i];
    if (b < 0x80u) {
      ++i;
      continue;
    }
    size_t need = 0;
    uint8_t lo = 0x80u, hi = 0xBFu;
    if (b >= 0xC2u && b <= 0xDFu) {
      need = 2;
    } else if (b >= 0xE0u && b <= 0xEFu) {
      need = 3;
      if (b == 0xE0u) lo = 0xA0u;
      if (b == 0xEDu) hi = 0x9Fu;
    } else if (b >= 0xF0u && b <= 0xF4u) {
      need = 4;
      if (b == 0xF0u) lo = 0x90u;
      if (b == 0xF4u) hi = 0x8Fu;
    } else {
      return false;
    }
    if (i + need > n) return false;
    for (size_t k = 1; k < need; ++k) {
      const uint8_t c = p[i + k];
      if (c < lo || c > hi) return false;
      lo = 0x80u;
      hi = 0xBFu;
    }
    i += need;
  }
  return true;
}

inline uint16_t read_u16_le(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t read_u32_le(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline float read_f32_le(const uint8_t* p) {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

struct JsonSpan {
  size_t start = 0;
  size_t end = 0;
};

// Strict RFC 8259 scanner rejecting duplicate keys at every nesting depth and recording
// exact top-level and meta value byte spans for signature verification without re-encoding.
struct StrictJsonScanner {
  std::string_view s;
  size_t i = 0;
  std::map<std::string, JsonSpan> top_spans;
  std::map<std::string, JsonSpan> meta_spans;
  std::string error;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }

  bool parse_string(std::string* decoded_out) {
    if (i >= s.size() || s[i] != '"') {
      error = "expected '\"'";
      return false;
    }
    ++i;
    if (decoded_out) decoded_out->clear();
    while (i < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20u) {
        error = "unescaped control character in JSON string";
        return false;
      }
      if (c == '\\') {
        if (i >= s.size()) {
          error = "unterminated escape in JSON string";
          return false;
        }
        const char e = s[i++];
        switch (e) {
          case '"': if (decoded_out) decoded_out->push_back('"'); break;
          case '\\': if (decoded_out) decoded_out->push_back('\\'); break;
          case '/': if (decoded_out) decoded_out->push_back('/'); break;
          case 'b': if (decoded_out) decoded_out->push_back('\b'); break;
          case 'f': if (decoded_out) decoded_out->push_back('\f'); break;
          case 'n': if (decoded_out) decoded_out->push_back('\n'); break;
          case 'r': if (decoded_out) decoded_out->push_back('\r'); break;
          case 't': if (decoded_out) decoded_out->push_back('\t'); break;
          case 'u': {
            if (i + 4 > s.size()) {
              error = "short \\u escape in JSON string";
              return false;
            }
            uint32_t cp = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = s[i++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
              else {
                error = "invalid hex digit in \\u escape";
                return false;
              }
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                i += 2;
                uint32_t lo = 0;
                for (int k = 0; k < 4; ++k) {
                  const char h = s[i++];
                  lo <<= 4;
                  if (h >= '0' && h <= '9') lo |= static_cast<uint32_t>(h - '0');
                  else if (h >= 'a' && h <= 'f') lo |= static_cast<uint32_t>(h - 'a' + 10);
                  else if (h >= 'A' && h <= 'F') lo |= static_cast<uint32_t>(h - 'A' + 10);
                  else {
                    error = "invalid hex digit in surrogate \\u escape";
                    return false;
                  }
                }
                if (lo < 0xDC00u || lo > 0xDFFFu) {
                  error = "invalid low surrogate in JSON string";
                  return false;
                }
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                error = "unpaired high surrogate in JSON string";
                return false;
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              error = "unpaired low surrogate in JSON string";
              return false;
            }
            if (decoded_out) {
              if (cp < 0x80u) {
                decoded_out->push_back(static_cast<char>(cp));
              } else if (cp < 0x800u) {
                decoded_out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              } else if (cp < 0x10000u) {
                decoded_out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              } else {
                decoded_out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                decoded_out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
              }
            }
            break;
          }
          default:
            error = "invalid escape sequence in JSON string";
            return false;
        }
      } else {
        if (decoded_out) decoded_out->push_back(static_cast<char>(c));
      }
    }
    error = "unterminated JSON string";
    return false;
  }

  bool parse_number() {
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) {
      error = "unexpected EOF in number";
      return false;
    }
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
      error = "invalid number";
      return false;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') {
        error = "invalid fractional number";
        return false;
      }
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') {
        error = "invalid exponent in number";
        return false;
      }
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return true;
  }

  bool parse_object(int depth, bool is_meta) {
    if (depth > 64) {
      error = "JSON nesting too deep";
      return false;
    }
    ++i;  // '{'
    skip_ws();
    if (i < s.size() && s[i] == '}') {
      ++i;
      return true;
    }
    std::set<std::string> seen;
    std::string key;
    for (;;) {
      skip_ws();
      if (!parse_string(&key)) return false;
      if (!seen.insert(key).second) {
        error = std::format("duplicate key '{}'", key);
        return false;
      }
      skip_ws();
      if (i >= s.size() || s[i] != ':') {
        error = "expected ':' after object key";
        return false;
      }
      ++i;
      skip_ws();
      const size_t val_start = i;
      const bool child_is_meta = (depth == 0 && key == "meta");
      if (!parse_value(depth + 1, child_is_meta)) return false;
      const size_t val_end = i;
      if (depth == 0) {
        top_spans.emplace(key, JsonSpan{val_start, val_end});
      } else if (is_meta) {
        meta_spans.emplace(key, JsonSpan{val_start, val_end});
      }
      skip_ws();
      if (i >= s.size()) {
        error = "unterminated JSON object";
        return false;
      }
      if (s[i] == '}') {
        ++i;
        return true;
      }
      if (s[i] != ',') {
        error = "expected ',' or '}' in JSON object";
        return false;
      }
      ++i;
    }
  }

  bool parse_array(int depth) {
    if (depth > 64) {
      error = "JSON nesting too deep";
      return false;
    }
    ++i;  // '['
    skip_ws();
    if (i < s.size() && s[i] == ']') {
      ++i;
      return true;
    }
    for (;;) {
      skip_ws();
      if (!parse_value(depth + 1, false)) return false;
      skip_ws();
      if (i >= s.size()) {
        error = "unterminated JSON array";
        return false;
      }
      if (s[i] == ']') {
        ++i;
        return true;
      }
      if (s[i] != ',') {
        error = "expected ',' or ']' in JSON array";
        return false;
      }
      ++i;
    }
  }

  bool parse_value(int depth, bool is_meta) {
    skip_ws();
    if (i >= s.size()) {
      error = "unexpected EOF in JSON value";
      return false;
    }
    const char c = s[i];
    if (c == '{') return parse_object(depth, is_meta);
    if (c == '[') return parse_array(depth);
    if (c == '"') return parse_string(nullptr);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    if (s.substr(i, 4) == "true") {
      i += 4;
      return true;
    }
    if (s.substr(i, 5) == "false") {
      i += 5;
      return true;
    }
    if (s.substr(i, 4) == "null") {
      i += 4;
      return true;
    }
    error = std::format("unexpected JSON token starting at byte {}", i);
    return false;
  }

  bool scan_root_object() {
    skip_ws();
    if (i >= s.size() || s[i] != '{') {
      error = "JSON root is not an object";
      return false;
    }
    if (!parse_object(0, false)) return false;
    skip_ws();
    if (i != s.size()) {
      error = "trailing bytes after JSON object";
      return false;
    }
    return true;
  }
};

bool is_json_int(const json& v) {
  return !v.is_boolean() && (v.is_number_integer() || v.is_number_unsigned());
}

int64_t get_json_int(const json& v, const std::string& field) {
  if (!is_json_int(v)) fail("fitq2: {}: not an integer", field);
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      fail("fitq2: {}: integer {} overflows int64", field, u);
    }
    return static_cast<int64_t>(u);
  }
  return v.get<int64_t>();
}

double get_json_real(const json& v, const std::string& field) {
  if (!v.is_number_float()) fail("fitq2: {}: not a real", field);
  return v.get<double>();
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const std::string& what) {
  if (b != 0ULL && a > (std::numeric_limits<uint64_t>::max() / b)) {
    fail("fitq2: {} size overflows uint64", what);
  }
  return a * b;
}

// Canonical ASCII JSON serializer matching FORMAT.md §1.2 (sorted keys by Unicode code point,
// separators "," and ":", ensure_ascii=True, base-10 integer literals only — no float literals).
void append_canon_ascii_string(std::string_view s, std::string& out) {
  out.push_back('"');
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const uint8_t b = p[i];
    if (b < 0x80u) {
      ++i;
      switch (b) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case 0x08: out.append("\\b"); break;
        case 0x09: out.append("\\t"); break;
        case 0x0A: out.append("\\n"); break;
        case 0x0C: out.append("\\f"); break;
        case 0x0D: out.append("\\r"); break;
        default:
          if (b >= 0x20u && b <= 0x7Eu) {
            out.push_back(static_cast<char>(b));
          } else {
            out.append(std::format("\\u{:04x}", static_cast<unsigned>(b)));
          }
          break;
      }
      continue;
    }
    uint32_t cp = 0;
    size_t len = 1;
    if ((b & 0xE0u) == 0xC0u && i + 2 <= n) {
      cp = (static_cast<uint32_t>(b & 0x1Fu) << 6) | static_cast<uint32_t>(p[i + 1] & 0x3Fu);
      len = 2;
    } else if ((b & 0xF0u) == 0xE0u && i + 3 <= n) {
      cp = (static_cast<uint32_t>(b & 0x0Fu) << 12) |
           (static_cast<uint32_t>(p[i + 1] & 0x3Fu) << 6) |
           static_cast<uint32_t>(p[i + 2] & 0x3Fu);
      len = 3;
    } else if ((b & 0xF8u) == 0xF0u && i + 4 <= n) {
      cp = (static_cast<uint32_t>(b & 0x07u) << 18) |
           (static_cast<uint32_t>(p[i + 1] & 0x3Fu) << 12) |
           (static_cast<uint32_t>(p[i + 2] & 0x3Fu) << 6) |
           static_cast<uint32_t>(p[i + 3] & 0x3Fu);
      len = 4;
    } else {
      fail("fitq2: invalid UTF-8 byte in canonical JSON string");
    }
    i += len;
    if (cp <= 0xFFFFu) {
      out.append(std::format("\\u{:04x}", cp));
    } else {
      const uint32_t u = cp - 0x10000u;
      const uint32_t hi = 0xD800u | (u >> 10);
      const uint32_t lo = 0xDC00u | (u & 0x3FFu);
      out.append(std::format("\\u{:04x}\\u{:04x}", hi, lo));
    }
  }
  out.push_back('"');
}

void append_canon_ascii_value(const json& v, std::string& out) {
  if (v.is_null()) {
    out.append("null");
  } else if (v.is_boolean()) {
    out.append(v.get<bool>() ? "true" : "false");
  } else if (v.is_number_integer()) {
    out.append(std::to_string(v.get<int64_t>()));
  } else if (v.is_number_unsigned()) {
    out.append(std::to_string(v.get<uint64_t>()));
  } else if (v.is_string()) {
    append_canon_ascii_string(v.get_ref<const std::string&>(), out);
  } else if (v.is_array()) {
    out.push_back('[');
    for (size_t idx = 0; idx < v.size(); ++idx) {
      if (idx > 0) out.push_back(',');
      append_canon_ascii_value(v[idx], out);
    }
    out.push_back(']');
  } else if (v.is_object()) {
    out.push_back('{');
    // nlohmann::json object uses std::map<std::string, json>, which orders keys by UTF-8 byte order
    // (identical to Unicode code point order for valid UTF-8).
    bool first = true;
    for (auto it = v.begin(); it != v.end(); ++it) {
      if (!first) out.push_back(',');
      first = false;
      append_canon_ascii_string(it.key(), out);
      out.push_back(':');
      append_canon_ascii_value(it.value(), out);
    }
    out.push_back('}');
  } else {
    fail("fitq2: unexpected floating-point or non-canonical value in float-free v2 weights_sha256 preimage");
  }
}

std::string build_weights_preimage_v2_json(const json& tensor_sha256, const json& tensors) {
  if (!tensor_sha256.is_object()) fail("fitq2: meta.tensor_sha256: not a JSON object");
  if (!tensors.is_object()) fail("fitq2: tensors: not a JSON object");
  json logical = json::object();
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    if (!it.value().is_object()) fail("fitq2: tensors['{}']: not a JSON object", it.key());
    json ent = json::object();
    for (auto kit = it.value().begin(); kit != it.value().end(); ++kit) {
      if (kit.key() == "parts" || kit.key() == "shard") continue;
      if (kit.key() == "unit" && kit.value().is_number() && !kit.value().is_boolean()) {
        const double dv = kit.value().get<double>();
        if (!std::isfinite(dv)) fail("fitq2: tensors['{}'].unit: non-finite unit", it.key());
        const float fv = static_cast<float>(dv);
        if (!std::isfinite(fv)) fail("fitq2: tensors['{}'].unit: overflows binary32", it.key());
        const uint32_t bits = f32_to_u32_bits(fv);
        ent[kit.key()] = std::format("{:08x}", bits);
      } else {
        ent[kit.key()] = kit.value();
      }
    }
    logical[it.key()] = std::move(ent);
  }
  std::string out;
  out.reserve(4096);
  out.append("{\"tensor_sha256\":");
  append_canon_ascii_value(tensor_sha256, out);
  out.append(",\"tensors\":");
  append_canon_ascii_value(logical, out);
  out.push_back('}');
  return out;
}

struct ExpectedPartSpec {
  std::string st_name;
  ExactDtype dtype = ExactDtype::Unknown;
  std::vector<int64_t> shape;
  uint64_t nbytes = 0;
};

ExpectedPartSpec expected_v2_part_spec(const TensorRecord& rec, const std::string& pn) {
  const std::string& name = rec.name;
  switch (rec.kind) {
    case StorageKind::Exact:
      if (pn == "data") {
        const uint64_t eb = exact_dtype_bytes(rec.dtype);
        uint64_t elems = 1;
        for (int64_t dim : rec.shape) {
          elems = checked_mul_u64(elems, static_cast<uint64_t>(dim), "tensors['" + name + "'].shape");
        }
        return {name, rec.dtype, rec.shape, checked_mul_u64(elems, eb, "tensors['" + name + "'].data")};
      }
      break;
    case StorageKind::Signs:
      if (pn == "bits") {
        const uint64_t nw = (static_cast<uint64_t>(rec.n) + 31ULL) / 32ULL;
        return {name + ".signs", ExactDtype::U32, {static_cast<int64_t>(nw)},
                checked_mul_u64(4ULL, nw, "tensors['" + name + "'].bits")};
      }
      break;
    case StorageKind::Packed: {
      const int64_t N = rec.shape[0];
      const int64_t K = rec.shape[1];
      if (pn == "streams") {
        const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
        if (!sp) fail("fitq2: tensors['{}']: invalid code", name);
        const uint64_t nt = checked_mul_u64(static_cast<uint64_t>(K / 16), static_cast<uint64_t>(N / 16),
                                            "tensors['" + name + "'].streams");
        const uint64_t nb = checked_mul_u64(nt, checked_mul_u64(static_cast<uint64_t>(sp->W), 4ULL, "streams"),
                                            "tensors['" + name + "'].streams");
        return {name + ".streams", ExactDtype::U32, {K / 16, N / 16, sp->W}, nb};
      }
      if (pn == "s_row") {
        return {name + ".s_row", ExactDtype::F32, {N},
                checked_mul_u64(4ULL, static_cast<uint64_t>(N), "tensors['" + name + "'].s_row")};
      }
      if (pn == "out_signs" && rec.rot_out > 1) {
        const uint64_t nw = (static_cast<uint64_t>(N) + 31ULL) / 32ULL;
        return {name + ".out_signs", ExactDtype::U32, {static_cast<int64_t>(nw)},
                checked_mul_u64(4ULL, nw, "tensors['" + name + "'].out_signs")};
      }
      break;
    }
    case StorageKind::Plain8: {
      const int64_t N = rec.shape[0];
      const int64_t K = rec.shape[1];
      if (pn == "u8") {
        return {name + ".q", ExactDtype::U8, {N, K},
                checked_mul_u64(static_cast<uint64_t>(N), static_cast<uint64_t>(K), "tensors['" + name + "'].u8")};
      }
      if (pn == "s_row") {
        return {name + ".s_row", ExactDtype::F32, {N},
                checked_mul_u64(4ULL, static_cast<uint64_t>(N), "tensors['" + name + "'].s_row")};
      }
      if (pn == "out_signs" && rec.rot_out > 1) {
        const uint64_t nw = (static_cast<uint64_t>(N) + 31ULL) / 32ULL;
        return {name + ".out_signs", ExactDtype::U32, {static_cast<int64_t>(nw)},
                checked_mul_u64(4ULL, nw, "tensors['" + name + "'].out_signs")};
      }
      break;
    }
    case StorageKind::Int8Row: {
      const int64_t R = rec.shape[0];
      const int64_t d = rec.shape[1];
      if (pn == "u8") {
        return {name + ".q", ExactDtype::U8, {R, d},
                checked_mul_u64(static_cast<uint64_t>(R), static_cast<uint64_t>(d), "tensors['" + name + "'].u8")};
      }
      if (pn == "scale") {
        return {name + ".scales", ExactDtype::F16, {R},
                checked_mul_u64(2ULL, static_cast<uint64_t>(R), "tensors['" + name + "'].scale")};
      }
      break;
    }
    case StorageKind::PackedRow: {
      const int64_t R = rec.shape[0];
      const int64_t d = rec.shape[1];
      if (pn == "streams") {
        const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
        if (!sp) fail("fitq2: tensors['{}']: invalid code", name);
        if (d > std::numeric_limits<int>::max()) {
          fail("fitq2: tensors['{}'].shape overflows packedrow width", name);
        }
        const int rw = row_words(static_cast<int>(d), *sp);
        const uint64_t nb = checked_mul_u64(
            checked_mul_u64(4ULL, static_cast<uint64_t>(R), "tensors['" + name + "'].streams"),
            static_cast<uint64_t>(rw), "tensors['" + name + "'].streams");
        return {name + ".streams", ExactDtype::U32, {R, rw}, nb};
      }
      if (pn == "scale") {
        return {name + ".scales", ExactDtype::F16, {R},
                checked_mul_u64(2ULL, static_cast<uint64_t>(R), "tensors['" + name + "'].scale")};
      }
      break;
    }
    default:
      break;
  }
  fail("fitq2: tensors['{}'].parts['{}']: unknown v2 part for kind '{}'",
       name, pn, storage_kind_name(rec.kind));
}

std::set<std::string> expected_part_names(const TensorRecord& rec) {
  switch (rec.kind) {
    case StorageKind::Packed:
      if (rec.rot_out > 1) return {"streams", "s_row", "out_signs"};
      return {"streams", "s_row"};
    case StorageKind::Plain8:
      if (rec.rot_out > 1) return {"u8", "s_row", "out_signs"};
      return {"u8", "s_row"};
    case StorageKind::Int8Row:
      return {"scale", "u8"};
    case StorageKind::PackedRow:
      return {"scale", "streams"};
    case StorageKind::Exact:
      return {"data"};
    case StorageKind::Signs:
      return {"bits"};
    default:
      return {};
  }
}

void bind_fast_part_locs(TensorRecord& rec) {
  auto grab = [&](const char* key, bool& has, PartLocation& dst) {
    auto it = rec.parts.find(key);
    if (it != rec.parts.end()) {
      has = true;
      dst = it->second;
    }
  };
  grab("streams", rec.has_streams, rec.streams);
  grab("u8", rec.has_u8, rec.u8);
  grab("s_row", rec.has_s_row, rec.s_row);
  grab("scale", rec.has_scale, rec.scale);
  grab("out_signs", rec.has_out_signs, rec.out_signs);
  grab("data", rec.has_data, rec.data);
  grab("bits", rec.has_bits, rec.bits);
}

struct SafetensorsEntry {
  ExactDtype dtype = ExactDtype::Unknown;
  std::vector<int64_t> shape;
  uint64_t s0 = 0;
  uint64_t s1 = 0;
};

struct ParsedShardHeader {
  uint64_t data_offset = 0;
  std::map<std::string, SafetensorsEntry> entries;
  struct LocalPad {
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
    std::string name;
  };
  std::vector<LocalPad> pads;
};

ParsedShardHeader parse_safetensors_shard_header(
    const platform::MappedFile& map, const std::string& label) {
  const uint64_t sz = map.size();
  const uint8_t* raw = map.data();
  if (sz < 8ULL) {
    fail("fitq2: meta.shards: shard '{}' shorter than 8 bytes", label);
  }
  if ((sz % kFitq2ShardAlignBytes) != 0ULL) {
    fail("fitq2: meta.shards: shard '{}' size {} is not a multiple of {}", label, sz, kFitq2ShardAlignBytes);
  }
  const uint64_t hlen = read_u64_le(raw);
  if (hlen == 0ULL || hlen > sz - 8ULL) {
    fail("fitq2: meta.shards: shard '{}' invalid safetensors header length {}", label, hlen);
  }
  const uint64_t doff = 8ULL + hlen;
  if ((doff % kFitq2AlignBytes) != 0ULL) {
    fail("fitq2: meta.shards: shard '{}' data_offset {} is not {}-byte aligned", label, doff, kFitq2AlignBytes);
  }

  const std::string_view hdr_sv(reinterpret_cast<const char*>(raw + 8ULL), static_cast<size_t>(hlen));
  if (!validate_utf8(hdr_sv)) {
    fail("fitq2: meta.shards: shard '{}' safetensors header is not valid UTF-8", label);
  }
  StrictJsonScanner sc;
  sc.s = hdr_sv;
  if (!sc.scan_root_object()) {
    fail("fitq2: meta.shards: shard '{}' invalid safetensors header JSON: {}", label, sc.error);
  }

  json st_hdr;
  try {
    st_hdr = json::parse(hdr_sv);
  } catch (const std::exception& e) {
    fail("fitq2: meta.shards: shard '{}' invalid safetensors header JSON: {}", label, e.what());
  }
  if (!st_hdr.is_object()) {
    fail("fitq2: meta.shards: shard '{}' safetensors header not an object", label);
  }
  if (!st_hdr.contains("__metadata__") || !st_hdr["__metadata__"].is_object()) {
    fail("fitq2: meta.shards: shard '{}' missing FITQ 2.0 __metadata__", label);
  }
  const json& smeta = st_hdr["__metadata__"];
  if (!smeta.contains("format") || !smeta["format"].is_string() ||
      smeta["format"].get<std::string>() != "fitq" ||
      !smeta.contains("tile_order") || !smeta["tile_order"].is_string() ||
      smeta["tile_order"].get<std::string>() != kFitq2TileOrder) {
    fail("fitq2: meta.shards: shard '{}' missing FITQ 2.0 __metadata__ (format='fitq', tile_order='input_major')",
         label);
  }

  const uint64_t data_len = sz - doff;
  ParsedShardHeader parsed;
  parsed.data_offset = doff;

  struct SpanRec {
    uint64_t s0 = 0;
    uint64_t s1 = 0;
    std::string name;
  };
  std::vector<SpanRec> spans;
  spans.reserve(st_hdr.size());

  for (auto it = st_hdr.begin(); it != st_hdr.end(); ++it) {
    const std::string& k = it.key();
    if (k == "__metadata__") continue;
    const json& v = it.value();
    if (!v.is_object()) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' not an object", label, k);
    }
    if (!v.contains("dtype") || !v["dtype"].is_string()) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' invalid dtype", label, k);
    }
    const ExactDtype dt = parse_exact_dtype(v["dtype"].get<std::string>());
    if (dt == ExactDtype::Unknown) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' unsupported dtype '{}'",
           label, k, v["dtype"].get<std::string>());
    }
    if (!v.contains("shape") || !v["shape"].is_array()) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' invalid shape", label, k);
    }
    std::vector<int64_t> sh;
    sh.reserve(v["shape"].size());
    uint64_t prod = 1;
    for (const auto& el : v["shape"]) {
      const int64_t dim = get_json_int(el, "shard[" + label + "][" + k + "].shape");
      if (dim < 0) fail("fitq2: meta.shards: shard '{}' entry '{}' negative shape dim {}", label, k, dim);
      sh.push_back(dim);
      prod = checked_mul_u64(prod, static_cast<uint64_t>(dim), "shard[" + label + "][" + k + "].shape");
    }
    if (!v.contains("data_offsets") || !v["data_offsets"].is_array() || v["data_offsets"].size() != 2) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' invalid data_offsets", label, k);
    }
    const int64_t o0 = get_json_int(v["data_offsets"][0], "shard[" + label + "][" + k + "].data_offsets[0]");
    const int64_t o1 = get_json_int(v["data_offsets"][1], "shard[" + label + "][" + k + "].data_offsets[1]");
    if (o0 < 0 || o1 < o0 || static_cast<uint64_t>(o1) > data_len) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' out-of-range data_offsets [{}, {}]", label, k, o0, o1);
    }
    const uint64_t s0 = static_cast<uint64_t>(o0);
    const uint64_t s1 = static_cast<uint64_t>(o1);
    const uint64_t nb = s1 - s0;
    const uint64_t expect_nb = checked_mul_u64(prod, static_cast<uint64_t>(exact_dtype_bytes(dt)),
                                               "shard[" + label + "][" + k + "]");
    if (nb != expect_nb) {
      fail("fitq2: meta.shards: shard '{}' entry '{}' byte span {} != shape*itemsize {}",
           label, k, nb, expect_nb);
    }
    if (is_pad_st_name(k)) {
      if (dt != ExactDtype::U8 || sh.size() != 1) {
        fail("fitq2: meta.shards: shard '{}' pad tensor '{}' must be 1D U8", label, k);
      }
      parsed.pads.push_back({doff + s0, nb, k});
    } else {
      if ((nb >= kFitq2AlignBytes || is_aligned_part_st_name(k)) && (s0 % kFitq2AlignBytes) != 0ULL) {
        fail("fitq2: meta.shards: shard '{}' tensor '{}' offset {} not {}-byte aligned",
             label, k, s0, kFitq2AlignBytes);
      }
    }
    spans.push_back({s0, s1, k});
    parsed.entries.emplace(k, SafetensorsEntry{dt, std::move(sh), s0, s1});
  }

  std::sort(spans.begin(), spans.end(), [](const SpanRec& a, const SpanRec& b) {
    if (a.s0 != b.s0) return a.s0 < b.s0;
    return a.s1 < b.s1;
  });
  uint64_t pos = 0;
  for (const auto& sp : spans) {
    if (sp.s0 != pos) {
      fail("fitq2: meta.shards: shard '{}' tensor '{}' offset {} != contiguous {}", label, sp.name, sp.s0, pos);
    }
    pos = sp.s1;
  }
  if (pos != data_len) {
    fail("fitq2: meta.shards: shard '{}' tensors end at {} != data_len {}", label, pos, data_len);
  }
  return parsed;
}

std::vector<uint32_t> read_u32_words_safe(const uint8_t* p, size_t n_words) {
  std::vector<uint32_t> out(n_words);
  for (size_t i = 0; i < n_words; ++i) {
    out[i] = read_u32_le(p + 4 * i);
  }
  return out;
}

}  // namespace

const char* storage_kind_name(StorageKind k) {
  switch (k) {
    case StorageKind::Packed: return "packed";
    case StorageKind::Plain8: return "plain8";
    case StorageKind::Int8Row: return "int8row";
    case StorageKind::PackedRow: return "packedrow";
    case StorageKind::Exact: return "exact";
    case StorageKind::Signs: return "signs";
    default: return "unknown";
  }
}

bool is_retired_storage_kind(std::string_view kind_name) {
  return kind_name == "plain6" || kind_name == "int6row" || kind_name == "packed4row" ||
         kind_name == "nvfp4" || kind_name == "mxfp8";
}

const char* exact_dtype_name(ExactDtype d) {
  switch (d) {
    case ExactDtype::BOOL: return "BOOL";
    case ExactDtype::U8: return "U8";
    case ExactDtype::I8: return "I8";
    case ExactDtype::U16: return "U16";
    case ExactDtype::I16: return "I16";
    case ExactDtype::U32: return "U32";
    case ExactDtype::I32: return "I32";
    case ExactDtype::U64: return "U64";
    case ExactDtype::I64: return "I64";
    case ExactDtype::F16: return "F16";
    case ExactDtype::BF16: return "BF16";
    case ExactDtype::F32: return "F32";
    case ExactDtype::F64: return "F64";
    case ExactDtype::F8_E4M3: return "F8_E4M3";
    case ExactDtype::F8_E5M2: return "F8_E5M2";
    default: return "UNKNOWN";
  }
}

ExactDtype parse_exact_dtype(std::string_view name) {
  if (name == "BOOL") return ExactDtype::BOOL;
  if (name == "U8") return ExactDtype::U8;
  if (name == "I8") return ExactDtype::I8;
  if (name == "U16") return ExactDtype::U16;
  if (name == "I16") return ExactDtype::I16;
  if (name == "U32") return ExactDtype::U32;
  if (name == "I32") return ExactDtype::I32;
  if (name == "U64") return ExactDtype::U64;
  if (name == "I64") return ExactDtype::I64;
  if (name == "F16") return ExactDtype::F16;
  if (name == "BF16") return ExactDtype::BF16;
  if (name == "F32") return ExactDtype::F32;
  if (name == "F64") return ExactDtype::F64;
  if (name == "F8_E4M3") return ExactDtype::F8_E4M3;
  if (name == "F8_E5M2") return ExactDtype::F8_E5M2;
  return ExactDtype::Unknown;
}

size_t exact_dtype_bytes(ExactDtype d) {
  switch (d) {
    case ExactDtype::BOOL:
    case ExactDtype::U8:
    case ExactDtype::I8:
    case ExactDtype::F8_E4M3:
    case ExactDtype::F8_E5M2: return 1;
    case ExactDtype::U16:
    case ExactDtype::I16:
    case ExactDtype::F16:
    case ExactDtype::BF16: return 2;
    case ExactDtype::U32:
    case ExactDtype::I32:
    case ExactDtype::F32: return 4;
    case ExactDtype::U64:
    case ExactDtype::I64:
    case ExactDtype::F64: return 8;
    default: return 0;
  }
}

float f16_bits_to_f32(uint16_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  return u32_bits_to_f32(out);
}

float bf16_bits_to_f32(uint16_t bits) {
  return u32_bits_to_f32(static_cast<uint32_t>(bits) << 16);
}

float f8_e4m3_to_f32(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 3) & 0x0F;
  const int m = v & 0x07;
  if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
  if (e == 0) return sign * static_cast<float>(m) * std::ldexp(1.0f, 1 - 7 - 3);
  return sign * (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
}

float f8_e5m2_to_f32(uint8_t v) {
  const float sign = (v & 0x80u) ? -1.0f : 1.0f;
  const int e = (v >> 2) & 0x1F;
  const int m = v & 0x03;
  if (e == 31) {
    return (m == 0) ? (sign * std::numeric_limits<float>::infinity())
                    : std::numeric_limits<float>::quiet_NaN();
  }
  if (e == 0) return sign * static_cast<float>(m) * std::ldexp(1.0f, 1 - 15 - 2);
  return sign * (1.0f + static_cast<float>(m) / 4.0f) * std::ldexp(1.0f, e - 15);
}

std::string canonical_weights_preimage_v2(std::string_view tensor_sha256_json,
                                          std::string_view tensors_json) {
  json ts;
  json tr;
  try {
    ts = json::parse(tensor_sha256_json);
    tr = json::parse(tensors_json);
  } catch (const std::exception& e) {
    fail("fitq2: canonical_weights_preimage_v2 JSON parse error: {}", e.what());
  }
  return build_weights_preimage_v2_json(ts, tr);
}

std::string compute_weights_sha256_v2(std::string_view tensor_sha256_json,
                                      std::string_view tensors_json) {
  const std::string pre = canonical_weights_preimage_v2(tensor_sha256_json, tensors_json);
  return core::sha256_hex(pre.data(), pre.size());
}

namespace {

bool is_fitq2_manifest_file(const fs::path& man) {
  std::error_code ec;
  if (!fs::is_regular_file(man, ec)) return false;
  try {
    std::ifstream in(man, std::ios::binary);
    if (!in) return false;
    json j = json::parse(in);
    if (!j.is_object()) return false;
    if (!j.contains("format") || !j["format"].is_string() || j["format"].get<std::string>() != "FITQ") {
      return false;
    }
    if (!j.contains("version") || !is_json_int(j["version"])) return false;
    return j["version"].get<int64_t>() == 2;
  } catch (...) {
    return false;
  }
}

}  // namespace

bool is_fitq2_dir(const fs::path& path) {
  std::error_code ec;
  if (!fs::is_directory(path, ec)) return false;
  return is_fitq2_manifest_file(path / kFitq2ManifestName);
}

bool is_fitq2_path(const fs::path& path) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    return is_fitq2_manifest_file(path / kFitq2ManifestName);
  }
  if (fs::is_regular_file(path, ec) && platform::path_to_utf8(path.filename()) == kFitq2ManifestName) {
    return is_fitq2_manifest_file(path);
  }
  return false;
}

bool Fitq2Model::is_fitq2_dir(const fs::path& path) {
  return vx::fitq2::is_fitq2_dir(path);
}

bool Fitq2Model::is_fitq2_path(const fs::path& path) {
  return vx::fitq2::is_fitq2_path(path);
}

Fitq2Model Fitq2Model::open(const fs::path& input_path, const OpenOptions& opt) {
  Fitq2Model m;
  std::error_code ec;
  if (fs::is_directory(input_path, ec)) {
    m.folder_ = fs::absolute(input_path, ec);
    if (ec) m.folder_ = input_path;
    const fs::path man = m.folder_ / kFitq2ManifestName;
    std::vector<std::string> legacy_fitqs;
    for (const auto& ent : fs::directory_iterator(m.folder_, ec)) {
      if (ent.is_regular_file(ec) && ent.path().extension() == ".fitq") {
        legacy_fitqs.push_back(platform::path_to_utf8(ent.path().filename()));
      }
    }
    std::sort(legacy_fitqs.begin(), legacy_fitqs.end());
    const bool has_man = fs::is_regular_file(man, ec);
    if (has_man && !legacy_fitqs.empty()) {
      fail("fitq2: folder: ambiguous FITQ folder '{}' contains both {} and legacy '{}'",
           platform::path_to_utf8(m.folder_), kFitq2ManifestName, legacy_fitqs[0]);
    }
    if (!has_man && !legacy_fitqs.empty()) {
      fail("fitq2: format: legacy FITQ 1.0 binary file '{}' is not supported by FITQ 2.0 reader",
           legacy_fitqs[0]);
    }
    if (!has_man) {
      fail("fitq2: folder: no {} in '{}'", kFitq2ManifestName, platform::path_to_utf8(m.folder_));
    }
    m.manifest_path_ = man;
  } else {
    const fs::path abs_p = fs::absolute(input_path, ec);
    const fs::path p = ec ? input_path : abs_p;
    m.folder_ = p.parent_path();
    const std::string fname = platform::path_to_utf8(p.filename());
    if (ends_with(fname, ".fitq") || ends_with(fname, ".fitq.shard")) {
      fail("fitq2: format: legacy FITQ 1.0 binary '{}' is not supported by FITQ 2.0 reader",
           platform::path_to_utf8(p));
    }
    if (ends_with(fname, ".safetensors") && fs::is_regular_file(m.folder_ / kFitq2ManifestName, ec)) {
      m.manifest_path_ = m.folder_ / kFitq2ManifestName;
    } else if (fname == kFitq2ManifestName || ends_with(fname, ".json")) {
      m.manifest_path_ = p;
    } else {
      fail("fitq2: format: expected a FITQ 2.0 folder or {} (got '{}')",
           kFitq2ManifestName, platform::path_to_utf8(p));
    }
  }

  // Read fitq_manifest.json raw bytes.
  {
    std::ifstream in(m.manifest_path_, std::ios::binary | std::ios::ate);
    if (!in) {
      fail("fitq2: manifest: cannot open '{}'", platform::path_to_utf8(m.manifest_path_));
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0) {
      fail("fitq2: manifest: empty or unreadable '{}'", platform::path_to_utf8(m.manifest_path_));
    }
    m.manifest_text_.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(m.manifest_text_.data(), sz)) {
      fail("fitq2: manifest: failed reading '{}'", platform::path_to_utf8(m.manifest_path_));
    }
  }

  if (!validate_utf8(m.manifest_text_)) {
    fail("fitq2: manifest JSON: invalid UTF-8");
  }

  StrictJsonScanner sc;
  sc.s = m.manifest_text_;
  if (!sc.scan_root_object()) {
    fail("fitq2: manifest JSON: {}", sc.error);
  }

  json hdr;
  try {
    hdr = json::parse(m.manifest_text_);
  } catch (const std::exception& e) {
    fail("fitq2: manifest JSON: {}", e.what());
  }
  if (!hdr.is_object()) fail("fitq2: manifest: not a JSON object");

  // Exact top-level keys: {"format", "meta", "tensors", "tile_order", "version"} (FORMAT.md §1.1).
  if (hdr.size() != 5 || !hdr.contains("format") || !hdr.contains("meta") ||
      !hdr.contains("tensors") || !hdr.contains("tile_order") || !hdr.contains("version")) {
    fail("fitq2: manifest keys: must be exactly ['format', 'meta', 'tensors', 'tile_order', 'version']");
  }
  if (!hdr["format"].is_string() || hdr["format"].get<std::string>() != "FITQ") {
    fail("fitq2: format: must be 'FITQ'");
  }
  if (!is_json_int(hdr["version"]) || get_json_int(hdr["version"], "version") != 2) {
    fail("fitq2: version: must be integer 2");
  }
  if (!hdr["tile_order"].is_string() || hdr["tile_order"].get<std::string>() != kFitq2TileOrder) {
    fail("fitq2: tile_order: must be 'input_major'");
  }
  m.tile_order_ = kFitq2TileOrder;

  const json& meta = hdr["meta"];
  const json& tensors = hdr["tensors"];
  if (!meta.is_object()) fail("fitq2: meta: not an object");
  if (!tensors.is_object() || tensors.empty()) fail("fitq2: tensors: missing, not an object, or empty");

  // ---- meta validation (FORMAT.md §1.2) ----
  if (meta.contains("snapshot")) {
    if (!meta["snapshot"].is_string()) fail("fitq2: meta.snapshot: not a string");
    m.snapshot_ = meta["snapshot"].get<std::string>();
  } else {
    m.snapshot_ = "2.0";
  }
  if (m.snapshot_ != "2.0" && m.snapshot_ != "2.0-dev") {
    fail("fitq2: meta.snapshot: unsupported snapshot '{}' (expected '2.0' or '2.0-dev')", m.snapshot_);
  }

  // meta.names (REQUIRED, explicit)
  if (!meta.contains("names") || !meta["names"].is_object()) {
    fail("fitq2: meta.names: missing or not an object");
  }
  const json& mn = meta["names"];
  if (mn.size() != 4 || !mn.contains("embedding") || !mn.contains("experts") ||
      !mn.contains("head") || !mn.contains("layers")) {
    fail("fitq2: meta.names: must have exactly keys embedding, experts, head, layers");
  }
  auto req_nonempty_str = [&](const json& obj, const char* k) -> std::string {
    if (!obj[k].is_string() || obj[k].get<std::string>().empty()) {
      fail("fitq2: meta.names.{}: non-empty string required", k);
    }
    return obj[k].get<std::string>();
  };
  m.names_.embedding = req_nonempty_str(mn, "embedding");
  m.names_.experts = req_nonempty_str(mn, "experts");
  m.names_.head = req_nonempty_str(mn, "head");
  m.names_.layers = req_nonempty_str(mn, "layers");

  // meta.optional_extensions (optional JSON object, safe to ignore)
  if (meta.contains("optional_extensions") && !meta["optional_extensions"].is_object()) {
    fail("fitq2: meta.optional_extensions: must be a JSON object when present");
  }

  // meta.required_features (hard fail on ANY unknown feature; KNOWN_REQUIRED_FEATURES_V2 = {})
  if (meta.contains("required_features")) {
    const json& rf = meta["required_features"];
    if (!rf.is_array()) fail("fitq2: meta.required_features: must be an array");
    std::vector<std::string> feats;
    feats.reserve(rf.size());
    for (const auto& el : rf) {
      if (!el.is_string() || el.get<std::string>().empty()) {
        fail("fitq2: meta.required_features: entries must be non-empty strings");
      }
      feats.push_back(el.get<std::string>());
    }
    std::vector<std::string> sorted_uniq = feats;
    std::sort(sorted_uniq.begin(), sorted_uniq.end());
    sorted_uniq.erase(std::unique(sorted_uniq.begin(), sorted_uniq.end()), sorted_uniq.end());
    if (feats != sorted_uniq) {
      fail("fitq2: meta.required_features: must be sorted and distinct");
    }
    if (!feats.empty()) {
      fail("fitq2: meta.required_features: unsupported required feature '{}' for container version 2", feats[0]);
    }
  }

  // meta.partial (REQUIRED: null or {"layers": [...], optional "ends": true})
  if (!meta.contains("partial")) {
    fail("fitq2: meta.partial: missing (required in container version 2)");
  }
  const json& mp = meta["partial"];
  if (!mp.is_null()) {
    if (!mp.is_object()) fail("fitq2: meta.partial: must be null or object");
    const bool valid_keys =
        (mp.size() == 1 && mp.contains("layers")) ||
        (mp.size() == 2 && mp.contains("layers") && mp.contains("ends"));
    if (!valid_keys || !mp["layers"].is_array() || mp["layers"].empty()) {
      fail("fitq2: meta.partial: malformed partial descriptor");
    }
    if (mp.contains("ends")) {
      if (!mp["ends"].is_boolean() || !mp["ends"].get<bool>()) {
        fail("fitq2: meta.partial.ends: must be true when present");
      }
      m.partial_ends_ = true;
    }
    std::set<int> layer_set;
    int prev = -1;
    for (const auto& el : mp["layers"]) {
      const int64_t lv = get_json_int(el, "meta.partial.layers");
      if (lv < 0 || lv > std::numeric_limits<int>::max() || static_cast<int>(lv) <= prev) {
        fail("fitq2: meta.partial.layers: must be sorted distinct non-negative integers");
      }
      prev = static_cast<int>(lv);
      m.partial_layers_.push_back(prev);
      layer_set.insert(prev);
    }
    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
      if (!it.value().is_object() || !it.value().contains("layer") || !is_json_int(it.value()["layer"])) continue;
      const int64_t tl = get_json_int(it.value()["layer"], "tensors['" + it.key() + "'].layer");
      const std::string role = (it.value().contains("role") && it.value()["role"].is_string())
                                   ? it.value()["role"].get<std::string>()
                                   : std::string();
      const bool ok_layer = (tl >= 0 && tl <= std::numeric_limits<int>::max() &&
                             layer_set.count(static_cast<int>(tl)) > 0);
      const bool ok_ends = m.partial_ends_ && (tl == -1 || role == "table" || role == "table_const");
      if (!ok_layer && !ok_ends) {
        fail("fitq2: meta.partial: tensor '{}' (layer {}) is outside partial layers", it.key(), tl);
      }
    }
    m.is_partial_ = true;
    if (!opt.allow_partial) {
      fail("fitq2: meta.partial: partial checkpoint is not a complete model (set allow_partial=true to open)");
    }
  }

  // meta.trim (optional non-complete marker; fail-closed unless allow_trim == true)
  if (meta.contains("trim") && !meta["trim"].is_null()) {
    if (!meta["trim"].is_object()) {
      fail("fitq2: meta.trim: must be null or a JSON object");
    }
    m.is_trimmed_ = true;
    if (!opt.allow_trim) {
      fail("fitq2: meta.trim: trimmed checkpoint is not a complete model (set allow_trim=true to open)");
    }
  }

  // meta.a8_block_size (optional, default 128; valid: null or power-of-2 >= 16)
  if (meta.contains("a8_block_size")) {
    const json& a8 = meta["a8_block_size"];
    if (a8.is_null()) {
      m.a8_block_size_ = std::nullopt;
    } else {
      const int64_t bv = get_json_int(a8, "meta.a8_block_size");
      if (!is_pow2_i64(bv) || bv < 16 || bv > std::numeric_limits<int>::max()) {
        fail("fitq2: meta.a8_block_size: must be null or power of 2 >= 16, got {}", bv);
      }
      m.a8_block_size_ = static_cast<int>(bv);
    }
  } else {
    m.a8_block_size_ = 128;
  }

  // Forbidden meta keys (FORMAT.md §1.2(8))
  if (meta.contains("sizes")) fail("fitq2: meta.sizes: forbidden in FITQ 2.0 manifest");
  if (meta.contains("stats")) fail("fitq2: meta.stats: forbidden in FITQ 2.0 manifest");

  // Optional provenance metadata (model, drafter)
  if (meta.contains("model") && meta["model"].is_object()) {
    m.meta_model_json_ = meta["model"].dump();
    if (meta["model"].contains("model_type") && meta["model"]["model_type"].is_string()) {
      m.model_type_ = meta["model"]["model_type"].get<std::string>();
    }
    if (meta["model"].contains("config_sha256") && meta["model"]["config_sha256"].is_string()) {
      m.config_sha256_ = meta["model"]["config_sha256"].get<std::string>();
    }
  }
  if (meta.contains("drafter") && meta["drafter"].is_object()) {
    m.meta_drafter_json_ = meta["drafter"].dump();
  }

  // meta.shards (REQUIRED, non-empty list)
  if (!meta.contains("shards") || !meta["shards"].is_array() || meta["shards"].empty()) {
    fail("fitq2: meta.shards: missing or not a non-empty list");
  }
  const json& shards_j = meta["shards"];
  std::set<std::string> seen_shard_files;
  m.shards_.reserve(shards_j.size());
  for (size_t idx = 0; idx < shards_j.size(); ++idx) {
    const std::string f = std::format("meta.shards[{}]", idx);
    const json& sm = shards_j[idx];
    if (!sm.is_object()) fail("fitq2: {}: must be an object", f);
    for (auto kit = sm.begin(); kit != sm.end(); ++kit) {
      const std::string& k = kit.key();
      if (k != "file" && k != "bytes" && k != "data_offset" && k != "sha256" && k != "group") {
        fail("fitq2: {}: unknown key '{}'", f, k);
      }
    }
    if (!sm.contains("file") || !sm["file"].is_string() ||
        !is_valid_shard_filename(sm["file"].get<std::string>())) {
      fail("fitq2: {}.file: must be a plain filename ending in '.safetensors'", f);
    }
    const std::string fn = sm["file"].get<std::string>();
    if (!seen_shard_files.insert(fn).second) {
      fail("fitq2: {}.file: duplicate shard filename '{}'", f, fn);
    }
    if (!sm.contains("bytes")) fail("fitq2: {}.bytes: missing", f);
    const int64_t nb = get_json_int(sm["bytes"], f + ".bytes");
    if (nb <= 0 || (static_cast<uint64_t>(nb) % kFitq2ShardAlignBytes) != 0ULL) {
      fail("fitq2: {}.bytes: must be > 0 and multiple of {}, got {}", f, kFitq2ShardAlignBytes, nb);
    }
    if (!sm.contains("data_offset")) fail("fitq2: {}.data_offset: missing", f);
    const int64_t doff = get_json_int(sm["data_offset"], f + ".data_offset");
    if (doff <= 0 || (static_cast<uint64_t>(doff) % kFitq2AlignBytes) != 0ULL || doff >= nb) {
      fail("fitq2: {}.data_offset: must be {}-aligned int in (0, bytes), got {}", f, kFitq2AlignBytes, doff);
    }
    if (!sm.contains("sha256") || !sm["sha256"].is_string() ||
        !is_hex64_lower(sm["sha256"].get<std::string>())) {
      fail("fitq2: {}.sha256: must be 64 lowercase hex digits", f);
    }
    std::string grp;
    if (sm.contains("group") && !sm["group"].is_null()) {
      if (!sm["group"].is_string() || sm["group"].get<std::string>().empty()) {
        fail("fitq2: {}.group: must be a non-empty string when present", f);
      }
      grp = sm["group"].get<std::string>();
    }
    m.shards_.push_back({fn, static_cast<uint64_t>(nb), static_cast<uint64_t>(doff),
                         sm["sha256"].get<std::string>(), std::move(grp)});
  }

  // Zero-copy mmap every shard and strictly validate its safetensors header & alignment.
  m.shard_maps_.reserve(m.shards_.size());
  std::vector<ParsedShardHeader> parsed_shards;
  parsed_shards.reserve(m.shards_.size());
  for (size_t si = 0; si < m.shards_.size(); ++si) {
    const auto& sd = m.shards_[si];
    const fs::path sp = m.folder_ / platform::utf8_path(sd.file);
    std::error_code sec;
    if (!fs::is_regular_file(sp, sec)) {
      fail("fitq2: meta.shards: missing shard file '{}'", sd.file);
    }
    const uint64_t actual_sz = fs::file_size(sp, sec);
    if (sec || actual_sz != sd.bytes) {
      fail("fitq2: meta.shards: shard '{}' is {} bytes, manifest declares {}", sd.file, actual_sz, sd.bytes);
    }
    m.shard_maps_.emplace_back(sp);
    auto ph = parse_safetensors_shard_header(m.shard_maps_.back(), sd.file);
    if (ph.data_offset != sd.data_offset) {
      fail("fitq2: meta.shards: shard '{}' data_offset {} != manifest {}", sd.file, ph.data_offset, sd.data_offset);
    }
    const uint8_t* base = m.shard_maps_.back().data();
    for (const auto& pad : ph.pads) {
      if (opt.verify_pad_zeros) {
        const uint8_t* p = base + pad.file_offset;
        for (uint64_t k = 0; k < pad.nbytes; ++k) {
          if (p[k] != 0u) {
            fail("fitq2: meta.shards: non-zero padding byte in '{}' ({})", sd.file, pad.name);
          }
        }
      }
      m.pad_spans_.push_back({si, pad.file_offset, pad.nbytes, pad.name});
    }
    parsed_shards.push_back(std::move(ph));
  }

  // Required integrity keys in meta
  for (const char* ik : {"tensor_sha256", "weights_sha256", "signature"}) {
    if (!meta.contains(ik)) fail("fitq2: meta.{}: missing integrity key", ik);
  }
  if (!meta["signature"].is_string() || !is_hex64_lower(meta["signature"].get<std::string>())) {
    fail("fitq2: meta.signature: not 64 lowercase hex digits");
  }
  if (!meta["weights_sha256"].is_string() || !is_hex64_lower(meta["weights_sha256"].get<std::string>())) {
    fail("fitq2: meta.weights_sha256: not 64 lowercase hex digits");
  }
  m.signature_ = meta["signature"].get<std::string>();
  m.weights_sha256_ = meta["weights_sha256"].get<std::string>();

  const json& tsha = meta["tensor_sha256"];
  if (!tsha.is_object() || tsha.size() != tensors.size()) {
    fail("fitq2: meta.tensor_sha256: must be an object with exactly the names of tensors");
  }
  for (auto it = tensors.begin(); it != tensors.end(); ++it) {
    auto tit = tsha.find(it.key());
    if (tit == tsha.end() || !tit.value().is_string() || !is_hex64_lower(tit.value().get<std::string>())) {
      fail("fitq2: meta.tensor_sha256['{}']: missing or not 64 lowercase hex digits", it.key());
    }
  }

  // Verify meta.signature over stored canonical manifest bytes (no re-encoding).
  {
    const auto it_sg = sc.meta_spans.find("signature");
    if (it_sg == sc.meta_spans.end()) fail("fitq2: manifest JSON: internal signature span missing");
    const JsonSpan sp_sg = it_sg->second;
    if (sp_sg.end - sp_sg.start != 66 || m.manifest_text_[sp_sg.start] != '"' ||
        m.manifest_text_[sp_sg.end - 1] != '"') {
      fail("fitq2: meta.signature: stored span is not a 64-char quoted hex string");
    }
    const std::string_view sig_raw(m.manifest_text_.data() + sp_sg.start + 1, 64);
    if (!is_hex64_lower(sig_raw)) {
      fail("fitq2: meta.signature: stored span is not 64 lowercase hex digits");
    }
    core::Sha256 ss;
    static constexpr char kZeros64[65] =
        "0000000000000000000000000000000000000000000000000000000000000000";
    ss.update(m.manifest_text_.data(), sp_sg.start + 1);
    ss.update(kZeros64, 64);
    ss.update(m.manifest_text_.data() + (sp_sg.end - 1), m.manifest_text_.size() - (sp_sg.end - 1));
    const std::string got_sig = ss.hex();
    if (got_sig != m.signature_) {
      fail("fitq2: meta.signature: mismatch (manifest '{}', computed '{}')", m.signature_, got_sig);
    }
  }

  // Verify normative float-free meta.weights_sha256.
  {
    const std::string pre = build_weights_preimage_v2_json(tsha, tensors);
    const std::string got_w = core::sha256_hex(pre.data(), pre.size());
    if (got_w != m.weights_sha256_) {
      fail("fitq2: meta.weights_sha256: mismatch (manifest '{}', computed '{}')", m.weights_sha256_, got_w);
    }
  }

  // ---- Parse & strictly validate all tensor records ----
  std::vector<std::string> sorted_names;
  sorted_names.reserve(tensors.size());
  for (auto it = tensors.begin(); it != tensors.end(); ++it) sorted_names.push_back(it.key());
  std::sort(sorted_names.begin(), sorted_names.end());

  m.records_.reserve(sorted_names.size());
  m.by_name_.reserve(sorted_names.size());
  std::vector<size_t> shard_tensor_counts(m.shards_.size(), 0);

  static const std::set<std::string> kCommonV2 = {"kind", "layer", "role", "shape", "parts", "shard"};
  static const std::map<StorageKind, std::set<std::string>> kKindExtraV2 = {
      {StorageKind::Packed, {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"}},
      {StorageKind::Plain8, {"rot_in", "rot_out", "sign_in"}},
      {StorageKind::Int8Row, {}},
      {StorageKind::PackedRow, {"code", "effort", "unit"}},
      {StorageKind::Exact, {"dtype"}},
      {StorageKind::Signs, {"n", "block"}},
  };

  for (const std::string& name : sorted_names) {
    const json& rj = tensors.at(name);
    const std::string f = std::format("tensors['{}']", name);
    if (!rj.is_object()) fail("fitq2: {}: record is not an object", f);
    if (!rj.contains("kind") || !rj["kind"].is_string()) fail("fitq2: {}.kind: not a string", f);
    for (const std::string& ck : kCommonV2) {
      if (!rj.contains(ck)) fail("fitq2: {}: common key '{}' missing", f, ck);
    }

    TensorRecord rec;
    rec.name = name;
    rec.tensor_sha256 = tsha.at(name).get<std::string>();

    const int64_t lyr = get_json_int(rj["layer"], f + ".layer");
    if (lyr < std::numeric_limits<int>::min() || lyr > std::numeric_limits<int>::max()) {
      fail("fitq2: {}.layer: out of int range", f);
    }
    rec.layer = static_cast<int>(lyr);

    if (!rj["role"].is_string()) fail("fitq2: {}.role: not a string", f);
    rec.role = rj["role"].get<std::string>();

    const int64_t si = get_json_int(rj["shard"], f + ".shard");
    if (si < 0 || static_cast<size_t>(si) >= m.shards_.size()) {
      fail("fitq2: {}.shard: {} out of range [0..{})", f, si, m.shards_.size());
    }
    rec.shard = static_cast<int>(si);
    shard_tensor_counts[static_cast<size_t>(si)] += 1;

    if (!rj["shape"].is_array()) fail("fitq2: {}.shape: not a list", f);
    rec.shape.reserve(rj["shape"].size());
    for (const auto& s_el : rj["shape"]) {
      const int64_t d = get_json_int(s_el, f + ".shape");
      if (d < 0) fail("fitq2: {}.shape: negative entry {}", f, d);
      rec.shape.push_back(d);
    }

    if (!rj["parts"].is_object()) fail("fitq2: {}.parts: not an object", f);
    for (auto pit = rj["parts"].begin(); pit != rj["parts"].end(); ++pit) {
      if (!pit.value().is_string() || pit.value().get<std::string>().empty()) {
        fail("fitq2: {}.parts['{}']: not a non-empty safetensors tensor name", f, pit.key());
      }
      rec.parts.emplace(pit.key(), PartLocation{pit.value().get<std::string>(), 0ULL, 0ULL});
    }

    const std::string kind_s = rj["kind"].get<std::string>();
    if (is_retired_storage_kind(kind_s)) {
      fail("fitq2: {}.kind: retired storage kind '{}' is refused in container version 2", f, kind_s);
    }
    if (kind_s == "packed") rec.kind = StorageKind::Packed;
    else if (kind_s == "plain8") rec.kind = StorageKind::Plain8;
    else if (kind_s == "int8row") rec.kind = StorageKind::Int8Row;
    else if (kind_s == "packedrow") rec.kind = StorageKind::PackedRow;
    else if (kind_s == "exact") rec.kind = StorageKind::Exact;
    else if (kind_s == "signs") rec.kind = StorageKind::Signs;
    else {
      fail("fitq2: {}.kind: unknown storage kind '{}' in container version 2", f, kind_s);
    }

    // Exact v2 key set check (also catches forbidden legacy keys L, kS, V, centre, s_row_dtype).
    const auto& extra = kKindExtraV2.at(rec.kind);
    for (const std::string& req_k : extra) {
      if (!rj.contains(req_k)) fail("fitq2: {}: missing required key '{}'", f, req_k);
    }
    for (auto kit = rj.begin(); kit != rj.end(); ++kit) {
      if (!kCommonV2.count(kit.key()) && !extra.count(kit.key())) {
        fail("fitq2: {}.{}: key not allowed for v2 kind '{}'", f, kit.key(), kind_s);
      }
    }

    if (rec.kind == StorageKind::Packed) {
      if (!rj["tile_order"].is_string() || rj["tile_order"].get<std::string>() != kFitq2TileOrder) {
        fail("fitq2: {}.tile_order: must be '{}'", f, kFitq2TileOrder);
      }
      rec.tile_order = kFitq2TileOrder;
    }

    if (rec.kind == StorageKind::Packed || rec.kind == StorageKind::PackedRow) {
      if (!rj["code"].is_string()) fail("fitq2: {}.code: not a string", f);
      const std::string cname = rj["code"].get<std::string>();
      if (is_legacy_fitq1_code_name(cname)) {
        fail("fitq2: {}.code: legacy FITQ 1.0 code '{}' is illegal in container version 2", f, cname);
      }
      const Fitq2Code code = fitq2_code_from_name(cname);
      if (code == Fitq2Code::None) {
        fail("fitq2: {}.code: unknown FITQ 2.0 code '{}' (expected fq0p5..fq6)", f, cname);
      }
      rec.code = code;

      if (!rj["effort"].is_string()) fail("fitq2: {}.effort: not a string", f);
      rec.effort = rj["effort"].get<std::string>();

      const double ju = get_json_real(rj["unit"], f + ".unit");
      if (!std::isfinite(ju) || ju <= 0.0) {
        fail("fitq2: {}.unit: {} is not finite and positive", f, ju);
      }
      const float uf = static_cast<float>(ju);
      if (static_cast<double>(uf) != ju) {
        fail("fitq2: {}.unit: {:.17g} is not exactly an fp32 value", f, ju);
      }
      rec.unit = uf;
    }

    if (rec.kind == StorageKind::Exact) {
      if (!rj["dtype"].is_string()) fail("fitq2: {}.dtype: not a string", f);
      const std::string dt_s = rj["dtype"].get<std::string>();
      rec.dtype = parse_exact_dtype(dt_s);
      if (rec.dtype == ExactDtype::Unknown) {
        fail("fitq2: {}.dtype: unknown exact dtype '{}'", f, dt_s);
      }
      uint64_t elems = 1;
      for (int64_t dim : rec.shape) {
        if (dim < 1) fail("fitq2: {}.shape: exact tensor has non-positive dimension {}", f, dim);
        elems = checked_mul_u64(elems, static_cast<uint64_t>(dim), f + ".shape");
      }
      (void)checked_mul_u64(elems, static_cast<uint64_t>(exact_dtype_bytes(rec.dtype)), f + ".data");
    }

    if (rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8) {
      if (rec.shape.size() != 2 || rec.shape[0] < 16 || rec.shape[1] < 16 ||
          (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
        fail("fitq2: {}.shape: must be [N, K] with N, K positive multiples of 16", f);
      }
      const int64_t N = rec.shape[0];
      const int64_t K = rec.shape[1];
      const int64_t ri = get_json_int(rj["rot_in"], f + ".rot_in");
      const int64_t ro = get_json_int(rj["rot_out"], f + ".rot_out");
      if (!is_pow2_i64(ri) || (K % ri) != 0 || ri > std::numeric_limits<int>::max()) {
        fail("fitq2: {}.rot_in: {} is not a power of two dividing K={}", f, ri, K);
      }
      if (!is_pow2_i64(ro) || (N % ro) != 0 || ro > std::numeric_limits<int>::max()) {
        fail("fitq2: {}.rot_out: {} is not a power of two dividing N={}", f, ro, N);
      }
      rec.rot_in = static_cast<int>(ri);
      rec.rot_out = static_cast<int>(ro);
      const json& si_j = rj["sign_in"];
      if (!si_j.is_null() && !si_j.is_string()) fail("fitq2: {}.sign_in: not a string or null", f);
      if (si_j.is_null() != (rec.rot_in == 1)) {
        fail("fitq2: {}.sign_in: mismatch with rot_in={}", f, rec.rot_in);
      }
      if (si_j.is_string()) rec.sign_in = si_j.get<std::string>();
    }

    if (rec.kind == StorageKind::Int8Row || rec.kind == StorageKind::PackedRow) {
      if (rec.shape.size() != 2 || rec.shape[0] < 1 || rec.shape[1] < 1) {
        fail("fitq2: {}.shape: must be [R, d] with R, d >= 1", f);
      }
      if (rec.kind == StorageKind::PackedRow) {
        const int64_t d = rec.shape[1];
        if ((d % 32) != 0) {
          fail("fitq2: {}.shape: packedrow width d={} is not a multiple of 32", f, d);
        }
        const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
        if (sp->V == 16 && (d % 64) != 0) {
          fail("fitq2: {}.shape: V=16 code '{}' requires d={} divisible by 64", f, sp->name, d);
        }
        const int64_t r = d % 256;
        if (r != 0) {
          const int64_t ns = r / sp->V;
          if (ns * sp->kS_c < sp->L) {
            fail("fitq2: {}.shape: tail of {} values has {} coarse bits < L={}",
                 f, r, ns * sp->kS_c, sp->L);
          }
          if ((ns % 4) != 0) {
            fail("fitq2: {}.shape: tail of {} values ({} steps) is not a multiple of 4", f, r, ns);
          }
        }
      }
    }

    if (rec.kind == StorageKind::Signs) {
      const int64_t n = get_json_int(rj["n"], f + ".n");
      const int64_t b = get_json_int(rj["block"], f + ".block");
      if (n < 1 || rec.shape.size() != 1 || rec.shape[0] != n) {
        fail("fitq2: {}.n: n={} does not match 1D shape", f, n);
      }
      if (!is_pow2_i64(b) || (n % b) != 0 || b > std::numeric_limits<int>::max()) {
        fail("fitq2: {}.block: {} is not a power of two dividing n={}", f, b, n);
      }
      rec.n = n;
      rec.block = static_cast<int>(b);
    }

    // Verify exact part names set
    const std::set<std::string> want_p = expected_part_names(rec);
    if (rec.parts.size() != want_p.size()) {
      fail("fitq2: {}.parts: part count {} != expected {}", f, rec.parts.size(), want_p.size());
    }
    for (const std::string& pn : want_p) {
      if (!rec.parts.count(pn)) fail("fitq2: {}.parts: missing required part '{}'", f, pn);
    }

    m.by_name_.emplace(name, m.records_.size());
    m.records_.push_back(std::move(rec));
  }

  for (size_t si = 0; si < shard_tensor_counts.size(); ++si) {
    if (shard_tensor_counts[si] == 0) {
      fail("fitq2: meta.shards: shard {} ('{}') has zero assigned tensors", si, m.shards_[si].file);
    }
  }

  // Cross-reference sign_in -> signs records
  for (const auto& rec : m.records_) {
    if ((rec.kind == StorageKind::Packed || rec.kind == StorageKind::Plain8) && rec.rot_in > 1) {
      const TensorRecord* sr = m.find(rec.sign_in);
      if (!sr || sr->kind != StorageKind::Signs) {
        fail("fitq2: tensors['{}'].sign_in: '{}' names no signs record", rec.name, rec.sign_in);
      }
      if (sr->n != rec.shape[1] || sr->block != rec.rot_in) {
        fail("fitq2: tensors['{}'].sign_in: '{}' has n={}, block={}, expected n={}, block={}",
             rec.name, rec.sign_in, sr->n, sr->block, rec.shape[1], rec.rot_in);
      }
    }
  }

  // Cross-check every tensor part against its shard's safetensors header & build expected weight_map.
  std::vector<std::set<std::string>> per_shard_keys(m.shards_.size());
  std::map<std::string, std::string> expected_wm;
  std::map<std::string, std::string> st_owner;

  for (auto& rec : m.records_) {
    const size_t si = static_cast<size_t>(rec.shard);
    const auto& ph = parsed_shards[si];
    const std::string& fname = m.shards_[si].file;
    for (auto& [pn, loc] : rec.parts) {
      const ExpectedPartSpec want = expected_v2_part_spec(rec, pn);
      if (loc.st_name != want.st_name) {
        fail("fitq2: tensors['{}'].parts['{}']: safetensors name '{}' != '{}'",
             rec.name, pn, loc.st_name, want.st_name);
      }
      if (is_pad_st_name(loc.st_name)) {
        fail("fitq2: tensors['{}'].parts['{}']: cannot reference pad tensor '{}'",
             rec.name, pn, loc.st_name);
      }
      auto eit = ph.entries.find(loc.st_name);
      if (eit == ph.entries.end()) {
        fail("fitq2: tensors['{}'].parts['{}']: missing safetensors tensor '{}' in '{}'",
             rec.name, pn, loc.st_name, fname);
      }
      const SafetensorsEntry& ent = eit->second;
      const uint64_t nb = ent.s1 - ent.s0;
      if (ent.dtype != want.dtype || ent.shape != want.shape || nb != want.nbytes) {
        fail("fitq2: tensors['{}'].parts['{}']: shard entry mismatch (dtype '{}' vs '{}', bytes {} vs {})",
             rec.name, pn, exact_dtype_name(ent.dtype), exact_dtype_name(want.dtype), nb, want.nbytes);
      }
      if (expected_wm.count(loc.st_name)) {
        fail("fitq2: tensors['{}'].parts['{}']: duplicate safetensors tensor '{}' (already claimed by '{}')",
             rec.name, pn, loc.st_name, st_owner[loc.st_name]);
      }
      loc.file_offset = ph.data_offset + ent.s0;
      loc.nbytes = nb;
      per_shard_keys[si].insert(loc.st_name);
      expected_wm.emplace(loc.st_name, fname);
      st_owner.emplace(loc.st_name, rec.name + "." + pn);
    }
    bind_fast_part_locs(rec);
  }

  // Ensure every non-pad key in every shard's safetensors header is accounted for in manifest.
  for (size_t si = 0; si < m.shards_.size(); ++si) {
    for (const auto& [k, _] : parsed_shards[si].entries) {
      if (is_pad_st_name(k)) continue;
      if (!per_shard_keys[si].count(k)) {
        fail("fitq2: meta.shards: shard '{}' has unlisted safetensors tensor '{}'", m.shards_[si].file, k);
      }
    }
  }

  // Verify standard Hugging Face safetensors index weight_map matches manifest.
  {
    const std::string idx_fn = index_filename_for_shards(m.shards_);
    const fs::path idx_p = m.folder_ / platform::utf8_path(idx_fn);
    std::error_code iec;
    if (!fs::is_regular_file(idx_p, iec)) {
      fail("fitq2: index: missing '{}'", idx_fn);
    }
    std::ifstream in(idx_p, std::ios::binary | std::ios::ate);
    if (!in) fail("fitq2: index: cannot open '{}'", idx_fn);
    const std::streamoff isz = in.tellg();
    if (isz <= 0) fail("fitq2: index: empty '{}'", idx_fn);
    std::string itext(static_cast<size_t>(isz), '\0');
    in.seekg(0, std::ios::beg);
    if (!in.read(itext.data(), isz)) fail("fitq2: index: failed reading '{}'", idx_fn);
    if (!validate_utf8(itext)) fail("fitq2: index: '{}' is not valid UTF-8", idx_fn);
    StrictJsonScanner isc;
    isc.s = itext;
    if (!isc.scan_root_object()) fail("fitq2: index: invalid JSON in '{}': {}", idx_fn, isc.error);
    json idx_doc;
    try {
      idx_doc = json::parse(itext);
    } catch (const std::exception& e) {
      fail("fitq2: index: invalid JSON in '{}': {}", idx_fn, e.what());
    }
    if (!idx_doc.is_object() || !idx_doc.contains("weight_map") || !idx_doc["weight_map"].is_object()) {
      fail("fitq2: index: '{}' missing weight_map object", idx_fn);
    }
    const json& wm = idx_doc["weight_map"];
    if (wm.size() != expected_wm.size()) {
      fail("fitq2: index: weight_map size {} != manifest expected {}", wm.size(), expected_wm.size());
    }
    for (const auto& [st_k, shard_f] : expected_wm) {
      auto wit = wm.find(st_k);
      if (wit == wm.end() || !wit.value().is_string() || wit.value().get<std::string>() != shard_f) {
        fail("fitq2: index: weight_map mismatch for '{}'", st_k);
      }
    }
  }

  // ---- meta.source_files schema & optional byte-exact verification ----
  if (meta.contains("source_files") && !meta["source_files"].is_null()) {
    const json& sf = meta["source_files"];
    if (!sf.is_object()) fail("fitq2: meta.source_files: not an object");
    for (auto it = sf.begin(); it != sf.end(); ++it) {
      const std::string& fn = it.key();
      const std::string f = std::format("meta.source_files['{}']", fn);
      if (!is_valid_source_filename_v2(fn)) {
        fail("fitq2: {}: not a plain non-weights filename", f);
      }
      const json& ent = it.value();
      if (!ent.is_object() || ent.size() != 2 || !ent.contains("bytes") || !ent.contains("sha256")) {
        fail("fitq2: {}: must be {{'bytes': integer, 'sha256': 64 lowercase hex}}", f);
      }
      const int64_t nb = get_json_int(ent["bytes"], f + ".bytes");
      if (nb < 0) fail("fitq2: {}.bytes: negative", f);
      if (!ent["sha256"].is_string() || !is_hex64_lower(ent["sha256"].get<std::string>())) {
        fail("fitq2: {}.sha256: not 64 lowercase hex digits", f);
      }
      m.source_files_.emplace(fn, SourceFileEntry{static_cast<uint64_t>(nb), ent["sha256"].get<std::string>()});
    }
    if (opt.verify_source_files) {
      for (const auto& [fn, _] : m.source_files_) {
        m.verify_source_file(fn);
      }
    }
  }

  // Optional full shard / tensor / value verification on open().
  if (opt.verify_shard_hashes) {
    for (size_t si = 0; si < m.shards_.size(); ++si) {
      m.verify_shard_sha256(si);
    }
  }
  if (opt.verify_tensor_hashes) {
    for (const auto& rec : m.records_) {
      m.verify_tensor_sha256(rec);
    }
  }
  if (opt.verify_values) {
    for (const auto& rec : m.records_) {
      m.check_record_values(rec);
    }
  }

  return m;
}

const TensorRecord* Fitq2Model::find(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  if (it == by_name_.end()) return nullptr;
  return &records_[it->second];
}

const TensorRecord& Fitq2Model::require(std::string_view name) const {
  const TensorRecord* r = find(name);
  if (!r) fail("fitq2: missing required tensor '{}'", name);
  return *r;
}

const platform::MappedFile& Fitq2Model::shard_mapping(size_t shard_idx) const {
  if (shard_idx >= shard_maps_.size()) {
    fail("fitq2: shard index {} out of range [0..{})", shard_idx, shard_maps_.size());
  }
  return shard_maps_[shard_idx];
}

const uint8_t* Fitq2Model::part_bytes(const TensorRecord& rec, const PartLocation& loc) const {
  return shard_maps_[static_cast<size_t>(rec.shard)].data() + loc.file_offset;
}

const uint8_t* Fitq2Model::part_bytes(const TensorRecord& rec, std::string_view part_name,
                                      uint64_t* out_nbytes) const {
  auto it = rec.parts.find(std::string(part_name));
  if (it == rec.parts.end()) {
    fail("fitq2: tensors['{}']: missing part '{}'", rec.name, part_name);
  }
  if (out_nbytes) *out_nbytes = it->second.nbytes;
  return part_bytes(rec, it->second);
}

const uint32_t* Fitq2Model::streams_ptr(const TensorRecord& rec) const {
  if (!rec.has_streams) fail("fitq2: tensors['{}']: has no streams part", rec.name);
  return reinterpret_cast<const uint32_t*>(part_bytes(rec, rec.streams));
}

const float* Fitq2Model::s_row_ptr(const TensorRecord& rec) const {
  if (!rec.has_s_row) fail("fitq2: tensors['{}']: has no s_row part", rec.name);
  return reinterpret_cast<const float*>(part_bytes(rec, rec.s_row));
}

const uint32_t* Fitq2Model::out_signs_ptr(const TensorRecord& rec) const {
  if (!rec.has_out_signs) return nullptr;
  return reinterpret_cast<const uint32_t*>(part_bytes(rec, rec.out_signs));
}

const uint8_t* Fitq2Model::out_signs_bytes(const TensorRecord& rec) const {
  if (!rec.has_out_signs) return nullptr;
  return part_bytes(rec, rec.out_signs);
}

const uint8_t* Fitq2Model::u8_ptr(const TensorRecord& rec) const {
  if (!rec.has_u8) fail("fitq2: tensors['{}']: has no u8 part", rec.name);
  return part_bytes(rec, rec.u8);
}

const uint16_t* Fitq2Model::scales_ptr(const TensorRecord& rec) const {
  if (!rec.has_scale) fail("fitq2: tensors['{}']: has no scale part", rec.name);
  return reinterpret_cast<const uint16_t*>(part_bytes(rec, rec.scale));
}

const uint8_t* Fitq2Model::data_ptr(const TensorRecord& rec) const {
  if (!rec.has_data) fail("fitq2: tensors['{}']: has no data part", rec.name);
  return part_bytes(rec, rec.data);
}

const uint32_t* Fitq2Model::signs_bits_ptr(const TensorRecord& rec) const {
  if (!rec.has_bits) fail("fitq2: tensors['{}']: has no bits part", rec.name);
  return reinterpret_cast<const uint32_t*>(part_bytes(rec, rec.bits));
}

const uint8_t* Fitq2Model::signs_bits_bytes(const TensorRecord& rec) const {
  if (!rec.has_bits) fail("fitq2: tensors['{}']: has no bits part", rec.name);
  return part_bytes(rec, rec.bits);
}

void Fitq2Model::verify_tensor_sha256(std::string_view name) const {
  verify_tensor_sha256(require(name));
}

void Fitq2Model::verify_tensor_sha256(const TensorRecord& rec) const {
  core::Sha256 h;
  const uint8_t* base = shard_maps_[static_cast<size_t>(rec.shard)].data();
  // rec.parts is std::map, so iteration is strictly in sorted part-name order.
  for (const auto& [pn, loc] : rec.parts) {
    (void)pn;
    h.update(base + loc.file_offset, static_cast<size_t>(loc.nbytes));
  }
  const std::string got = h.hex();
  if (got != rec.tensor_sha256) {
    fail("fitq2: meta.tensor_sha256['{}']: expected '{}', got '{}'", rec.name, rec.tensor_sha256, got);
  }
}

void Fitq2Model::verify_shard_sha256(size_t shard_idx) const {
  if (shard_idx >= shards_.size()) {
    fail("fitq2: shard index {} out of range", shard_idx);
  }
  const auto& sd = shards_[shard_idx];
  const auto& map = shard_maps_[shard_idx];
  const std::string got = core::sha256_hex(map.data(), static_cast<size_t>(map.size()));
  if (got != sd.sha256) {
    fail("fitq2: meta.shards['{}'].sha256: expected '{}', got '{}'", sd.file, sd.sha256, got);
  }
}

void Fitq2Model::verify_source_file(std::string_view filename) const {
  auto it = source_files_.find(std::string(filename));
  if (it == source_files_.end()) return;
  const fs::path fp = folder_ / platform::utf8_path(filename);
  std::error_code ec;
  if (!fs::is_regular_file(fp, ec)) {
    fail("fitq2: meta.source_files['{}']: file missing in '{}'", filename, platform::path_to_utf8(folder_));
  }
  const uint64_t actual_sz = fs::file_size(fp, ec);
  if (ec || actual_sz != it->second.bytes) {
    fail("fitq2: meta.source_files['{}']: {} bytes != expected {}", filename, actual_sz, it->second.bytes);
  }
  const std::string actual_sha = core::sha256_file(fp);
  if (actual_sha != it->second.sha256) {
    fail("fitq2: meta.source_files['{}']: sha256 mismatch (expected '{}', got '{}')",
         filename, it->second.sha256, actual_sha);
  }
}

void Fitq2Model::check_record_values(const TensorRecord& rec) const {
  if (rec.has_s_row) {
    // Container v2 linear s_row MUST be finite normal FP32 (|s| >= 2^-126, i.e. exp in [1..254]).
    const uint8_t* p = part_bytes(rec, rec.s_row);
    const size_t n = static_cast<size_t>(rec.s_row.nbytes / 4ULL);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t u = read_u32_le(p + 4 * i);
      const uint32_t exp = (u >> 23) & 0xFFu;
      if (exp == 0xFFu) {
        fail("fitq2: tensors['{}'].parts['s_row']: fp32 row scale not finite at index {}", rec.name, i);
      }
      if (exp == 0u) {
        fail("fitq2: tensors['{}'].parts['s_row']: fp32 row scale zero or subnormal at index {}", rec.name, i);
      }
    }
  }
  if (rec.has_scale) {
    // Container v2 lookup table scale MUST be finite non-zero FP16.
    const uint8_t* p = part_bytes(rec, rec.scale);
    const size_t n = static_cast<size_t>(rec.scale.nbytes / 2ULL);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t b = read_u16_le(p + 2 * i);
      if ((b & 0x7C00u) == 0x7C00u) {
        fail("fitq2: tensors['{}'].parts['scale']: fp16 row scale not finite at index {}", rec.name, i);
      }
      if ((b & 0x7FFFu) == 0u) {
        fail("fitq2: tensors['{}'].parts['scale']: fp16 row scale zero at index {}", rec.name, i);
      }
    }
  }
  auto check_unused_sign_bits = [&](const PartLocation& loc, int64_t nbits, const char* pname) {
    const int rem = static_cast<int>(nbits & 31);
    if (rem == 0) return;
    const uint32_t last = read_u32_le(part_bytes(rec, loc) + loc.nbytes - 4ULL);
    if ((last >> rem) != 0u) {
      fail("fitq2: tensors['{}'].parts['{}']: non-zero unused sign bits", rec.name, pname);
    }
  };
  if (rec.has_out_signs) check_unused_sign_bits(rec.out_signs, rec.shape[0], "out_signs");
  if (rec.has_bits) check_unused_sign_bits(rec.bits, rec.n, "bits");

  if (rec.kind == StorageKind::PackedRow) {
    const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
    const int64_t R = rec.shape[0];
    const int d = static_cast<int>(rec.shape[1]);
    const int nfull = d / 256;
    const int rem = d % 256;
    if (rem > 0) {
      const int rw = row_words(d, *sp);
      const int tail_off = nfull * sp->W;
      const uint32_t* words = streams_ptr(rec);
      for (int64_t r = 0; r < R; ++r) {
        if (!check_ring_pad_bits(words + r * rw + tail_off, 1, rem, *sp)) {
          fail("fitq2: tensors['{}'].parts['streams']: non-zero pad bits in tail piece (row {}, r={}, code={})",
               rec.name, r, rem, sp->name);
        }
      }
    }
  }

  if (rec.kind == StorageKind::Exact && rec.dtype == ExactDtype::BOOL) {
    const uint8_t* p = part_bytes(rec, rec.data);
    for (uint64_t i = 0; i < rec.data.nbytes; ++i) {
      if (p[i] > 1u) {
        fail("fitq2: tensors['{}'].parts['data']: BOOL byte {} > 1 at offset {}", rec.name, p[i], i);
      }
    }
  }
}

void Fitq2Model::verify_all() const {
  for (size_t si = 0; si < shards_.size(); ++si) {
    verify_shard_sha256(si);
  }
  for (const auto& pad : pad_spans_) {
    const uint8_t* p = shard_maps_[pad.shard_idx].data() + pad.file_offset;
    for (uint64_t k = 0; k < pad.nbytes; ++k) {
      if (p[k] != 0u) {
        fail("fitq2: meta.shards: non-zero padding byte in '{}' ({})",
             shards_[pad.shard_idx].file, pad.name);
      }
    }
  }
  for (const auto& rec : records_) {
    verify_tensor_sha256(rec);
    check_record_values(rec);
  }
  for (const auto& [fn, _] : source_files_) {
    verify_source_file(fn);
  }
}

// ---- Reference Decoders ----

void Fitq2Model::decode_packed_q_u8(const TensorRecord& rec, std::vector<uint8_t>& out_q) const {
  if (rec.kind != StorageKind::Packed) fail("fitq2: '{}' is not packed", rec.name);
  const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
  const int64_t N = rec.shape[0];
  const int64_t K = rec.shape[1];
  const int64_t tr_n = N / 16;
  const int64_t tc_n = K / 16;
  const uint32_t* streams = streams_ptr(rec);

  out_q.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
  uint8_t q[256];
  // FITQ 2.0 input-major outer tile order: streams[tc][tr][word] with shape [K/16, N/16, W].
  for (int64_t tc = 0; tc < tc_n; ++tc) {
    for (int64_t tr = 0; tr < tr_n; ++tr) {
      const uint32_t* tile_w = streams + (tc * tr_n + tr) * sp->W;
      decode_ring(tile_w, 256, *sp, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int64_t r = tr * 16 + lr;
        std::memcpy(out_q.data() + r * K + tc * 16, q + lr * 16, 16);
      }
    }
  }
}

void Fitq2Model::decode_packed_rotated_f32(const TensorRecord& rec, float* out_f32) const {
  if (rec.kind != StorageKind::Packed) fail("fitq2: '{}' is not packed", rec.name);
  const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
  const int64_t N = rec.shape[0];
  const int64_t K = rec.shape[1];
  const int64_t tr_n = N / 16;
  const int64_t tc_n = K / 16;
  const uint32_t* streams = streams_ptr(rec);
  const float* srow = s_row_ptr(rec);

  uint8_t q[256];
  // Input-major outer tile order [K/16, N/16, W] (FORMAT.md §3).
  for (int64_t tc = 0; tc < tc_n; ++tc) {
    for (int64_t tr = 0; tr < tr_n; ++tr) {
      const uint32_t* tile_w = streams + (tc * tr_n + tr) * sp->W;
      decode_ring(tile_w, 256, *sp, q);
      for (int lr = 0; lr < 16; ++lr) {
        const int64_t r = tr * 16 + lr;
        const float sr = srow[r];
        float* dst = out_f32 + r * K + tc * 16;
        for (int lc = 0; lc < 16; ++lc) {
          dst[lc] = dequant_q_f32(q[lr * 16 + lc], *sp, rec.unit, sr);
        }
      }
    }
  }
}

void Fitq2Model::decode_plain8_rotated_f32(const TensorRecord& rec, float* out_f32) const {
  if (rec.kind != StorageKind::Plain8) fail("fitq2: '{}' is not plain8", rec.name);
  const int64_t N = rec.shape[0];
  const int64_t K = rec.shape[1];
  const uint8_t* u8 = u8_ptr(rec);
  const float* srow = s_row_ptr(rec);
  for (int64_t r = 0; r < N; ++r) {
    const float sr = srow[r];
    const uint8_t* src = u8 + r * K;
    float* dst = out_f32 + r * K;
    for (int64_t c = 0; c < K; ++c) {
      dst[c] = sr * (static_cast<float>(src[c]) - 128.0f);
    }
  }
}

void Fitq2Model::decode_int8row_row_f32(const TensorRecord& rec, int64_t row_idx, float* out_f32) const {
  if (rec.kind != StorageKind::Int8Row) fail("fitq2: '{}' is not int8row", rec.name);
  if (row_idx < 0 || row_idx >= rec.shape[0]) {
    fail("fitq2: '{}': row {} out of range [0..{})", rec.name, row_idx, rec.shape[0]);
  }
  const int64_t d = rec.shape[1];
  const float sc = f16_bits_to_f32(scales_ptr(rec)[row_idx]);
  const uint8_t* src = u8_ptr(rec) + row_idx * d;
  for (int64_t c = 0; c < d; ++c) {
    out_f32[c] = sc * (static_cast<float>(src[c]) - 128.0f);
  }
}

void Fitq2Model::decode_packedrow_row_f32(const TensorRecord& rec, int64_t row_idx, float* out_f32) const {
  if (rec.kind != StorageKind::PackedRow) fail("fitq2: '{}' is not packedrow", rec.name);
  if (row_idx < 0 || row_idx >= rec.shape[0]) {
    fail("fitq2: '{}': row {} out of range [0..{})", rec.name, row_idx, rec.shape[0]);
  }
  const Fitq2CodeSpec* sp = fitq2_code_spec(rec.code);
  const int d = static_cast<int>(rec.shape[1]);
  const int rw = row_words(d, *sp);
  const float sc = f16_bits_to_f32(scales_ptr(rec)[row_idx]);
  const uint32_t* w = streams_ptr(rec) + row_idx * rw;
  const int nfull = d / 256;
  const int rem = d % 256;
  std::vector<uint8_t> q(static_cast<size_t>(d));
  if (nfull > 0) {
    decode_rings(w, static_cast<size_t>(nfull), 256, *sp, q.data());
  }
  if (rem > 0) {
    decode_ring(w + nfull * sp->W, rem, *sp, q.data() + nfull * 256);
  }
  for (int c = 0; c < d; ++c) {
    out_f32[c] = dequant_q_f32(q[static_cast<size_t>(c)], *sp, rec.unit, sc);
  }
}

void Fitq2Model::decode_tensor_to_fp32(const TensorRecord& rec, std::vector<float>& out_f32, bool unrotate) const {
  switch (rec.kind) {
    case StorageKind::Packed:
    case StorageKind::Plain8: {
      const int64_t N = rec.shape[0];
      const int64_t K = rec.shape[1];
      std::vector<float> rot(static_cast<size_t>(N) * static_cast<size_t>(K));
      if (rec.kind == StorageKind::Packed) {
        decode_packed_rotated_f32(rec, rot.data());
      } else {
        decode_plain8_rotated_f32(rec, rot.data());
      }
      if (!unrotate || (rec.rot_in == 1 && rec.rot_out == 1)) {
        out_f32 = std::move(rot);
        return;
      }
      std::vector<uint32_t> sig_in_words;
      if (rec.rot_in > 1) {
        const TensorRecord& sr = require(rec.sign_in);
        sig_in_words = read_u32_words_safe(signs_bits_bytes(sr), static_cast<size_t>(sr.bits.nbytes / 4ULL));
      }
      std::vector<uint32_t> sig_out_words;
      if (rec.rot_out > 1) {
        sig_out_words = read_u32_words_safe(out_signs_bytes(rec), static_cast<size_t>(rec.out_signs.nbytes / 4ULL));
      }
      out_f32.resize(rot.size());
      unrotate_matrix_fp64_to_fp32(
          rot.data(), N, K,
          sig_in_words.empty() ? nullptr : sig_in_words.data(), rec.rot_in,
          sig_out_words.empty() ? nullptr : sig_out_words.data(), rec.rot_out,
          out_f32.data());
      return;
    }
    case StorageKind::Int8Row: {
      const int64_t R = rec.shape[0];
      const int64_t d = rec.shape[1];
      out_f32.resize(static_cast<size_t>(R) * static_cast<size_t>(d));
      for (int64_t r = 0; r < R; ++r) decode_int8row_row_f32(rec, r, out_f32.data() + r * d);
      return;
    }
    case StorageKind::PackedRow: {
      const int64_t R = rec.shape[0];
      const int64_t d = rec.shape[1];
      out_f32.resize(static_cast<size_t>(R) * static_cast<size_t>(d));
      for (int64_t r = 0; r < R; ++r) decode_packedrow_row_f32(rec, r, out_f32.data() + r * d);
      return;
    }
    case StorageKind::Exact: {
      size_t elems = 1;
      for (int64_t dim : rec.shape) elems *= static_cast<size_t>(dim);
      out_f32.resize(elems);
      const uint8_t* p = data_ptr(rec);
      switch (rec.dtype) {
        case ExactDtype::BOOL:
        case ExactDtype::U8:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(p[i]);
          return;
        case ExactDtype::I8:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(static_cast<int8_t>(p[i]));
          return;
        case ExactDtype::U16:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u16_le(p + 2 * i));
          return;
        case ExactDtype::I16:
          for (size_t i = 0; i < elems; ++i) {
            out_f32[i] = static_cast<float>(static_cast<int16_t>(read_u16_le(p + 2 * i)));
          }
          return;
        case ExactDtype::U32:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u32_le(p + 4 * i));
          return;
        case ExactDtype::I32:
          for (size_t i = 0; i < elems; ++i) {
            out_f32[i] = static_cast<float>(static_cast<int32_t>(read_u32_le(p + 4 * i)));
          }
          return;
        case ExactDtype::U64:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = static_cast<float>(read_u64_le(p + 8 * i));
          return;
        case ExactDtype::I64:
          for (size_t i = 0; i < elems; ++i) {
            out_f32[i] = static_cast<float>(static_cast<int64_t>(read_u64_le(p + 8 * i)));
          }
          return;
        case ExactDtype::F16:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = f16_bits_to_f32(read_u16_le(p + 2 * i));
          return;
        case ExactDtype::BF16:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = bf16_bits_to_f32(read_u16_le(p + 2 * i));
          return;
        case ExactDtype::F32:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = read_f32_le(p + 4 * i);
          return;
        case ExactDtype::F64:
          for (size_t i = 0; i < elems; ++i) {
            double v = 0.0;
            std::memcpy(&v, p + 8 * i, sizeof(v));
            out_f32[i] = static_cast<float>(v);
          }
          return;
        case ExactDtype::F8_E4M3:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = f8_e4m3_to_f32(p[i]);
          return;
        case ExactDtype::F8_E5M2:
          for (size_t i = 0; i < elems; ++i) out_f32[i] = f8_e5m2_to_f32(p[i]);
          return;
        default:
          fail("fitq2: '{}': unsupported exact dtype", rec.name);
      }
    }
    case StorageKind::Signs: {
      const size_t n = static_cast<size_t>(rec.n);
      out_f32.resize(n);
      const uint8_t* bytes = signs_bits_bytes(rec);
      for (size_t i = 0; i < n; ++i) {
        const bool neg = ((bytes[i >> 3] >> (i & 7)) & 1u) != 0u;
        out_f32[i] = neg ? -1.0f : 1.0f;
      }
      return;
    }
    default:
      fail("fitq2: '{}': unsupported storage kind", rec.name);
  }
}

}  // namespace vx::fitq2
