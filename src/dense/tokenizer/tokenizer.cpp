#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "gguf/gguf.h"
#include "platform/platform.h"

namespace axd::tok {

namespace {

constexpr std::string_view kSpmSpace = "\xE2\x96\x81";  // U+2581 '▁'

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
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

bool next_utf8_cp(std::string_view s, size_t& pos, uint32_t& cp) {
  if (pos >= s.size()) return false;
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80u) {
    cp = b0;
    ++pos;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      pos += 2;
      return true;
    }
  } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      pos += 3;
      return true;
    }
  } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      pos += 4;
      return true;
    }
  }
  cp = 0xFFFDu;
  ++pos;
  return true;
}

struct Gpt2ByteTables {
  std::array<std::string, 256> b2u;
  std::unordered_map<uint32_t, uint8_t> u2b;

  Gpt2ByteTables() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
      std::string s;
      append_utf8(s, cp);
      b2u[b] = s;
      u2b[cp] = static_cast<uint8_t>(b);
    }
  }
};

const Gpt2ByteTables& gpt2_tables() {
  static const Gpt2ByteTables t;
  return t;
}

std::string extract_sanitized_utf8(std::string& pending, bool flush_all, bool drop_incomplete_utf8 = false) {
  static constexpr std::string_view kReplacement = "\xEF\xBF\xBD";  // U+FFFD
  std::string out;
  out.reserve(pending.size());
  const size_t n = pending.size();
  size_t i = 0;
  while (i < n) {
    const uint8_t b0 = static_cast<uint8_t>(pending[i]);
    if (b0 < 0x80u) {
      out.push_back(static_cast<char>(b0));
      ++i;
      continue;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        ++i;
        continue;
      }
      const uint8_t b1 = static_cast<uint8_t>(pending[i + 1]);
      if ((b1 & 0xC0u) == 0x80u) {
        out.append(pending.data() + i, 2);
        i += 2;
      } else {
        out.append(kReplacement);
        ++i;
      }
      continue;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
      const uint8_t min1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
      const uint8_t max1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
      if (i + 1 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        ++i;
        continue;
      }
      const uint8_t b1 = static_cast<uint8_t>(pending[i + 1]);
      if (b1 < min1 || b1 > max1) {
        out.append(kReplacement);
        ++i;
        continue;
      }
      if (i + 2 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        i = n;
        continue;
      }
      const uint8_t b2 = static_cast<uint8_t>(pending[i + 2]);
      if ((b2 & 0xC0u) == 0x80u) {
        out.append(pending.data() + i, 3);
        i += 3;
      } else {
        out.append(kReplacement);
        i += 2;
      }
      continue;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
      const uint8_t min1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
      const uint8_t max1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
      if (i + 1 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        ++i;
        continue;
      }
      const uint8_t b1 = static_cast<uint8_t>(pending[i + 1]);
      if (b1 < min1 || b1 > max1) {
        out.append(kReplacement);
        ++i;
        continue;
      }
      if (i + 2 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        i = n;
        continue;
      }
      const uint8_t b2 = static_cast<uint8_t>(pending[i + 2]);
      if ((b2 & 0xC0u) != 0x80u) {
        out.append(kReplacement);
        i += 2;
        continue;
      }
      if (i + 3 >= n) {
        if (!flush_all) break;
        if (drop_incomplete_utf8) {
          i = n;
          break;
        }
        out.append(kReplacement);
        i = n;
        continue;
      }
      const uint8_t b3 = static_cast<uint8_t>(pending[i + 3]);
      if ((b3 & 0xC0u) == 0x80u) {
        out.append(pending.data() + i, 4);
        i += 4;
      } else {
        out.append(kReplacement);
        i += 3;
      }
      continue;
    }
    out.append(kReplacement);
    ++i;
  }
  pending.erase(0, i);
  return out;
}

int parse_hex_byte_token(std::string_view tok) {
  // Matches "<0xXX>" SentencePiece byte token.
  if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && (tok[2] == 'x' || tok[2] == 'X') && tok[5] == '>') {
    auto hex_val = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
      if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
      return -1;
    };
    const int hi = hex_val(tok[3]);
    const int lo = hex_val(tok[4]);
    if (hi >= 0 && lo >= 0) return (hi << 4) | lo;
  }
  return -1;
}

}  // namespace

VocabConfig load_vocab_from_gguf(const vx::gguf::ModelFiles& mf) {
  VocabConfig cfg;
  if (const auto* v = mf.kv("tokenizer.ggml.model")) cfg.model = v->as_string();
  if (const auto* v = mf.kv("tokenizer.ggml.tokens")) {
    cfg.tokens = v->strings;
  } else {
    vx::fail("tokenizer: missing tokenizer.ggml.tokens in GGUF");
  }
  if (const auto* v = mf.kv("tokenizer.ggml.scores")) {
    cfg.scores.resize(v->floats.size());
    for (size_t i = 0; i < v->floats.size(); ++i) cfg.scores[i] = static_cast<float>(v->floats[i]);
  }
  if (const auto* v = mf.kv("tokenizer.ggml.token_type")) {
    cfg.types.resize(v->ints.size());
    for (size_t i = 0; i < v->ints.size(); ++i) cfg.types[i] = static_cast<int32_t>(v->ints[i]);
  } else {
    cfg.types.assign(cfg.tokens.size(), kTokNormal);
  }
  if (const auto* v = mf.kv("tokenizer.ggml.merges")) {
    cfg.merges = v->strings;
  }
  if (const auto* v = mf.kv("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int32_t>(v->as_int());
  if (const auto* v = mf.kv("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int32_t>(v->as_int());
  if (const auto* v = mf.kv("tokenizer.ggml.padding_token_id")) cfg.pad_id = static_cast<int32_t>(v->as_int());
  if (const auto* v = mf.kv("tokenizer.ggml.unknown_token_id")) cfg.unk_id = static_cast<int32_t>(v->as_int());
  if (const auto* v = mf.kv("tokenizer.ggml.add_bos_token")) cfg.add_bos = (v->as_int() != 0);
  if (const auto* v = mf.kv("tokenizer.ggml.add_space_prefix")) {
    cfg.add_space_prefix = (v->as_int() != 0);
  } else {
    std::string arch;
    if (const auto* av = mf.kv("general.architecture")) arch = av->as_string();
    cfg.add_space_prefix = (cfg.model == "llama" && arch.find("gemma") == std::string::npos);
  }
  return cfg;
}

VocabConfig load_vocab_from_hf_tokenizer_json(const std::filesystem::path& tokenizer_json_path,
                                              int32_t bos_id,
                                              int32_t eos_id,
                                              int32_t pad_id,
                                              int32_t unk_id) {
  std::ifstream in(tokenizer_json_path, std::ios::binary);
  if (!in) {
    vx::fail("tokenizer: cannot open HuggingFace tokenizer.json '{}'", vx::platform::path_to_utf8(tokenizer_json_path));
  }
  nlohmann::json j;
  try {
    in >> j;
  } catch (const std::exception& e) {
    vx::fail("tokenizer: failed to parse '{}': {}", vx::platform::path_to_utf8(tokenizer_json_path), e.what());
  }

  VocabConfig cfg;
  const auto& model = j.at("model");
  const std::string mtype = model.value("type", "BPE");

  bool is_byte_level = false;
  if (j.contains("decoder") && j["decoder"].is_object()) {
    const std::string dtype = j["decoder"].value("type", "");
    if (dtype == "ByteLevel") is_byte_level = true;
    else if (dtype == "Sequence" && j["decoder"].contains("decoders") && j["decoder"]["decoders"].is_array()) {
      for (const auto& d : j["decoder"]["decoders"]) {
        if (d.is_object() && d.value("type", "") == "ByteLevel") is_byte_level = true;
      }
    }
  }
  if (!is_byte_level && j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object()) {
    const std::string ptype = j["pre_tokenizer"].value("type", "");
    if (ptype == "ByteLevel") is_byte_level = true;
    else if (ptype == "Sequence" && j["pre_tokenizer"].contains("pretokenizers") &&
             j["pre_tokenizer"]["pretokenizers"].is_array()) {
      for (const auto& pt : j["pre_tokenizer"]["pretokenizers"]) {
        if (pt.is_object() && pt.value("type", "") == "ByteLevel") is_byte_level = true;
      }
    }
  }

  cfg.model = (mtype == "BPE" && is_byte_level) ? "gpt2" : "llama";
  cfg.add_space_prefix = false;
  if (j.contains("pre_tokenizer") && j["pre_tokenizer"].is_object() &&
      j["pre_tokenizer"].value("type", "") == "Metaspace") {
    cfg.add_space_prefix = j["pre_tokenizer"].value("add_prefix_space", false);
  }

  size_t max_id = 0;
  const bool vocab_is_obj = model.contains("vocab") && model["vocab"].is_object();
  const bool vocab_is_arr = model.contains("vocab") && model["vocab"].is_array();
  if (vocab_is_obj) {
    for (auto it = model["vocab"].begin(); it != model["vocab"].end(); ++it) {
      const int64_t id = it.value().get<int64_t>();
      if (id >= 0 && static_cast<size_t>(id) >= max_id) max_id = static_cast<size_t>(id) + 1;
    }
  } else if (vocab_is_arr) {
    max_id = model["vocab"].size();
  } else {
    vx::fail("tokenizer: missing model.vocab in '{}'", vx::platform::path_to_utf8(tokenizer_json_path));
  }

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& at : j["added_tokens"]) {
      if (!at.is_object() || !at.contains("id")) continue;
      const int64_t id = at["id"].get<int64_t>();
      if (id >= 0 && static_cast<size_t>(id) >= max_id) max_id = static_cast<size_t>(id) + 1;
    }
  }

  cfg.tokens.resize(max_id);
  cfg.scores.assign(max_id, 0.0f);
  cfg.types.assign(max_id, kTokNormal);

  if (vocab_is_obj) {
    for (auto it = model["vocab"].begin(); it != model["vocab"].end(); ++it) {
      const int64_t id = it.value().get<int64_t>();
      if (id >= 0 && static_cast<size_t>(id) < max_id) {
        cfg.tokens[static_cast<size_t>(id)] = it.key();
      }
    }
  } else if (vocab_is_arr) {
    const auto& arr = model["vocab"];
    for (size_t i = 0; i < arr.size(); ++i) {
      if (arr[i].is_array() && arr[i].size() >= 2) {
        cfg.tokens[i] = arr[i][0].get<std::string>();
        cfg.scores[i] = arr[i][1].get<float>();
      }
    }
  }

  if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
    for (const auto& at : j["added_tokens"]) {
      if (!at.is_object() || !at.contains("id") || !at.contains("content")) continue;
      const int64_t id = at["id"].get<int64_t>();
      if (id < 0 || static_cast<size_t>(id) >= max_id) continue;
      cfg.tokens[static_cast<size_t>(id)] = at["content"].get<std::string>();
      const bool sp = at.value("special", false);
      cfg.types[static_cast<size_t>(id)] = sp ? kTokControl : kTokUserDefined;
    }
  }

  if (model.contains("merges") && model["merges"].is_array()) {
    const auto& ma = model["merges"];
    cfg.merges.reserve(ma.size());
    for (const auto& item : ma) {
      if (item.is_string()) {
        cfg.merges.push_back(item.get<std::string>());
      } else if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
        std::string pair = item[0].get<std::string>();
        pair.push_back(' ');
        pair += item[1].get<std::string>();
        cfg.merges.push_back(std::move(pair));
      }
    }
  }

  // Detect BOS / add_bos from post_processor if available.
  cfg.add_bos = false;
  int32_t detected_bos = -1;
  if (j.contains("post_processor") && j["post_processor"].is_object()) {
    const auto& pp = j["post_processor"];
    auto inspect_template = [&](const nlohmann::json& tp) {
      if (!tp.is_object() || tp.value("type", "") != "TemplateProcessing") return;
      if (tp.contains("single") && tp["single"].is_array() && !tp["single"].empty() &&
          tp["single"][0].is_object() && tp["single"][0].contains("SpecialToken")) {
        const std::string sp_key = tp["single"][0]["SpecialToken"].value("id", "");
        cfg.add_bos = true;
        if (tp.contains("special_tokens") && tp["special_tokens"].is_object() &&
            tp["special_tokens"].contains(sp_key)) {
          const auto& st = tp["special_tokens"][sp_key];
          if (st.contains("ids") && st["ids"].is_array() && !st["ids"].empty()) {
            detected_bos = st["ids"][0].get<int32_t>();
          }
        }
      }
    };
    inspect_template(pp);
    if (pp.value("type", "") == "Sequence" && pp.contains("processors") && pp["processors"].is_array()) {
      for (const auto& sub : pp["processors"]) inspect_template(sub);
    }
  }

  if (bos_id >= 0) cfg.bos_id = bos_id;
  else if (detected_bos >= 0) cfg.bos_id = detected_bos;
  if (eos_id >= 0) cfg.eos_id = eos_id;
  if (pad_id >= 0) cfg.pad_id = pad_id;
  if (unk_id >= 0) cfg.unk_id = unk_id;
  if (cfg.bos_id >= 0 && !cfg.add_bos) {
    // Muse-Glimmer / Llama / Gemma all expect BOS when bos_id is explicitly specified & TemplateProcessing absent.
    if (!j.contains("post_processor") || j["post_processor"].is_null()) cfg.add_bos = true;
  }
  return cfg;
}

struct Tokenizer::Impl {
  VocabConfig cfg;
  bool is_gpt2 = false;
  bool is_o200k = false;  // Llama-4 / Muse-Glimmer 200K+ Byte-BPE (`\p{N}{1,3}` + `\s+(?!\S)` pre-tokenizer)
  std::unordered_map<std::string, int32_t> tok2id;
  std::unordered_map<std::string, int32_t> merge_rank;
  std::array<int32_t, 256> byte_tok_id;
  std::vector<std::string> decoded_bytes;
  std::vector<std::pair<std::string, int32_t>> specials;  // sorted longest-first
  std::array<std::vector<size_t>, 256> specials_by_first_byte;

  explicit Impl(VocabConfig c) : cfg(std::move(c)) {
    is_gpt2 = (cfg.model == "gpt2");
    is_o200k = is_gpt2 && (cfg.tokens.size() >= 195000);
    byte_tok_id.fill(-1);
    if (cfg.types.size() < cfg.tokens.size()) {
      cfg.types.resize(cfg.tokens.size(), kTokNormal);
    }
    if (cfg.scores.size() < cfg.tokens.size()) {
      cfg.scores.resize(cfg.tokens.size(), 0.0f);
    }
    decoded_bytes.resize(cfg.tokens.size());

    const auto& gt = gpt2_tables();
    for (size_t i = 0; i < cfg.tokens.size(); ++i) {
      const int32_t id = static_cast<int32_t>(i);
      const std::string& t = cfg.tokens[i];
      if (!tok2id.count(t)) tok2id[t] = id;

      const int32_t tp = cfg.types[i];
      const int hb = (!is_gpt2 || tp == kTokByte) ? parse_hex_byte_token(t) : -1;
      if (hb >= 0) {
        byte_tok_id[hb] = id;
        decoded_bytes[i].assign(1, static_cast<char>(static_cast<uint8_t>(hb)));
        continue;
      }

      if (tp == kTokControl || tp == kTokUserDefined) {
        if (!t.empty()) specials.emplace_back(t, id);
        decoded_bytes[i] = t;
        continue;
      }
      if (tp == kTokUnused || tp == kTokUnknown) {
        decoded_bytes[i] = t;
        continue;
      }

      if (is_gpt2) {
        std::string raw;
        size_t p = 0;
        uint32_t cp = 0;
        while (next_utf8_cp(t, p, cp)) {
          auto it = gt.u2b.find(cp);
          if (it != gt.u2b.end()) {
            raw.push_back(static_cast<char>(it->second));
          } else {
            append_utf8(raw, cp);
          }
        }
        if (raw.size() == 1) {
          const uint8_t b = static_cast<uint8_t>(raw[0]);
          if (byte_tok_id[b] < 0) byte_tok_id[b] = id;
        }
        decoded_bytes[i] = std::move(raw);
      } else {
        // SentencePiece: replace U+2581 '▁' with ASCII space ' '.
        std::string raw;
        for (size_t p = 0; p < t.size();) {
          if (p + kSpmSpace.size() <= t.size() &&
              std::memcmp(t.data() + p, kSpmSpace.data(), kSpmSpace.size()) == 0) {
            raw.push_back(' ');
            p += kSpmSpace.size();
          } else {
            raw.push_back(t[p++]);
          }
        }
        if (t.size() == 1) {
          const uint8_t b = static_cast<uint8_t>(t[0]);
          if (byte_tok_id[b] < 0) byte_tok_id[b] = id;
        }
        decoded_bytes[i] = std::move(raw);
      }
    }

    for (size_t r = 0; r < cfg.merges.size(); ++r) {
      merge_rank.emplace(cfg.merges[r], static_cast<int32_t>(r));
    }

    std::sort(specials.begin(), specials.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (size_t idx = 0; idx < specials.size(); ++idx) {
      const std::string& sp = specials[idx].first;
      if (sp.empty()) continue;
      if (sp.starts_with("<unused") || sp.starts_with("<|reserved_special_token_")) continue;
      specials_by_first_byte[static_cast<uint8_t>(sp[0])].push_back(idx);
    }
  }

  void encode_spm_segment(std::string_view seg, bool prepend_space, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    std::string norm;
    norm.reserve(seg.size() + 8);
    if (prepend_space) norm.append(kSpmSpace);
    for (char c : seg) {
      if (c == ' ') norm.append(kSpmSpace);
      else norm.push_back(c);
    }

    struct Sym {
      size_t pos;
      size_t len;
      int prev;
      int next;
    };
    std::vector<Sym> syms;
    for (size_t p = 0; p < norm.size();) {
      const size_t start = p;
      uint32_t cp = 0;
      next_utf8_cp(norm, p, cp);
      const int idx = static_cast<int>(syms.size());
      syms.push_back(Sym{start, p - start, idx - 1, idx + 1});
    }
    if (syms.empty()) return;
    syms.back().next = -1;

    struct MergeCand {
      float score;
      int left;
      int right;
      size_t combined_len;
      bool operator<(const MergeCand& o) const {
        if (score != o.score) return score < o.score;
        return left > o.left;  // leftmost tie-breaker
      }
    };
    std::priority_queue<MergeCand> pq;

    auto try_push = [&](int l, int r) {
      if (l < 0 || r < 0) return;
      if (syms[l].len == 0 || syms[r].len == 0) return;
      if (!merge_rank.empty()) {
        std::string key;
        key.reserve(syms[l].len + 1 + syms[r].len);
        key.append(norm.data() + syms[l].pos, syms[l].len);
        key.push_back(' ');
        key.append(norm.data() + syms[r].pos, syms[r].len);
        auto mit = merge_rank.find(key);
        if (mit != merge_rank.end()) {
          pq.push(MergeCand{-static_cast<float>(mit->second), l, r, syms[l].len + syms[r].len});
        }
        return;
      }
      std::string merged(norm.data() + syms[l].pos, syms[l].len + syms[r].len);
      auto it = tok2id.find(merged);
      if (it != tok2id.end()) {
        pq.push(MergeCand{cfg.scores[it->second], l, r, syms[l].len + syms[r].len});
      }
    };

    for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) {
      try_push(i, i + 1);
    }

    while (!pq.empty()) {
      const MergeCand top = pq.top();
      pq.pop();
      if (syms[top.left].len == 0 || syms[top.right].len == 0) continue;
      if (syms[top.left].next != top.right) continue;
      if (syms[top.left].len + syms[top.right].len != top.combined_len) continue;

      syms[top.left].len += syms[top.right].len;
      syms[top.right].len = 0;
      const int nxt = syms[top.right].next;
      syms[top.left].next = nxt;
      if (nxt >= 0) syms[nxt].prev = top.left;

      try_push(syms[top.left].prev, top.left);
      try_push(top.left, syms[top.left].next);
    }

    for (int cur = 0; cur >= 0; cur = syms[cur].next) {
      if (syms[cur].len == 0) continue;
      std::string piece(norm.data() + syms[cur].pos, syms[cur].len);
      auto it = tok2id.find(piece);
      if (it != tok2id.end()) {
        out.push_back(it->second);
      } else {
        for (char ch : piece) {
          const uint8_t b = static_cast<uint8_t>(ch);
          if (byte_tok_id[b] >= 0) out.push_back(byte_tok_id[b]);
          else if (cfg.unk_id >= 0) out.push_back(cfg.unk_id);
        }
      }
    }
  }

  void encode_gpt2_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    const auto& gt = gpt2_tables();
    struct Sym {
      size_t pos;
      size_t len;
      size_t orig_pos;
      size_t orig_len;
      int prev;
      int next;
    };
    std::string buf;
    buf.reserve(piece.size() * 2);
    std::vector<Sym> syms;
    syms.reserve(piece.size());
    for (size_t idx = 0; idx < piece.size(); ++idx) {
      const std::string& u = gt.b2u[static_cast<uint8_t>(piece[idx])];
      const size_t pos = buf.size();
      buf.append(u);
      const int i = static_cast<int>(idx);
      syms.push_back(Sym{pos, u.size(), idx, 1, i - 1, i + 1});
    }
    syms.back().next = -1;

    struct MergeCand {
      int32_t rank;
      int left;
      int right;
      size_t combined_len;
      bool operator<(const MergeCand& o) const {
        if (rank != o.rank) return rank > o.rank;  // min-rank on top
        return left > o.left;                      // leftmost tie-breaker
      }
    };
    std::priority_queue<MergeCand> pq;
    std::string key;
    auto try_push = [&](int l, int r) {
      if (l < 0 || r < 0) return;
      if (syms[l].len == 0 || syms[r].len == 0) return;
      key.clear();
      key.reserve(syms[l].len + 1 + syms[r].len);
      key.append(buf.data() + syms[l].pos, syms[l].len);
      key.push_back(' ');
      key.append(buf.data() + syms[r].pos, syms[r].len);
      auto it = merge_rank.find(key);
      if (it != merge_rank.end()) {
        pq.push(MergeCand{it->second, l, r, syms[l].len + syms[r].len});
      }
    };

    for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) {
      try_push(i, i + 1);
    }

    while (!pq.empty()) {
      const MergeCand top = pq.top();
      pq.pop();
      if (syms[top.left].len == 0 || syms[top.right].len == 0) continue;
      if (syms[top.left].next != top.right) continue;
      if (syms[top.left].len + syms[top.right].len != top.combined_len) continue;

      syms[top.left].len += syms[top.right].len;
      syms[top.left].orig_len += syms[top.right].orig_len;
      syms[top.right].len = 0;
      const int nxt = syms[top.right].next;
      syms[top.left].next = nxt;
      if (nxt >= 0) syms[nxt].prev = top.left;

      try_push(syms[top.left].prev, top.left);
      try_push(top.left, syms[top.left].next);
    }

    for (int cur = 0; cur >= 0; cur = syms[cur].next) {
      if (syms[cur].len == 0) continue;
      std::string w(buf.data() + syms[cur].pos, syms[cur].len);
      auto it = tok2id.find(w);
      if (it != tok2id.end()) {
        out.push_back(it->second);
      } else {
        const std::string_view raw_sub = piece.substr(syms[cur].orig_pos, syms[cur].orig_len);
        for (char ch : raw_sub) {
          const uint8_t b = static_cast<uint8_t>(ch);
          if (byte_tok_id[b] >= 0) out.push_back(byte_tok_id[b]);
          else if (cfg.unk_id >= 0) out.push_back(cfg.unk_id);
        }
      }
    }
  }

  static bool is_o200k_letter_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if (cp >= 0x0080u && cp <= 0x00BFu) return false;
    if (cp == 0x00D7u || cp == 0x00F7u) return false;
    if (cp >= 0x2000u && cp <= 0x2BFFu) return false;
    if (cp >= 0x2E00u && cp <= 0x2E7Fu) return false;
    if (cp >= 0x3000u && cp <= 0x303Fu) return false;
    if (cp >= 0xD800u && cp <= 0xF8FFu) return false;
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return false;
    if (cp >= 0xFE30u && cp <= 0xFE6Fu) return false;
    if (cp == 0xFEFFu) return false;
    if (cp >= 0xFF01u && cp <= 0xFF20u) return false;  // Fullwidth punct + fullwidth digits 0xFF10..0xFF19
    if (cp >= 0xFF3Bu && cp <= 0xFF40u) return false;
    if (cp >= 0xFF5Bu && cp <= 0xFF65u) return false;
    if (cp >= 0xFFE0u && cp <= 0xFFFFu) return false;  // Fullwidth symbols + specials (U+FFFD)
    if (cp >= 0x1F000u && cp <= 0x1FFFFu) return false;  // Emojis, pictographs, symbols, flags
    return true;
  }

  static bool is_o200k_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
  }

  static bool is_o200k_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0x00A0u || cp == 0x3000u;
  }

  void encode_o200k_segment(std::string_view seg, std::vector<int32_t>& out) const {
    auto ascii_lo = [](char c) -> char { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; };
    size_t i = 0;
    while (i < seg.size()) {
      const size_t start = i;
      size_t p0 = i;
      uint32_t cp0 = 0;
      next_utf8_cp(seg, p0, cp0);

      bool start_letter = is_o200k_letter_cp(cp0);
      size_t p_let = i;
      if (!start_letter && cp0 != '\r' && cp0 != '\n' && !is_o200k_digit_cp(cp0) && p0 < seg.size()) {
        size_t p1 = p0;
        uint32_t cp1 = 0;
        next_utf8_cp(seg, p1, cp1);
        if (is_o200k_letter_cp(cp1)) {
          start_letter = true;
          p_let = p0;  // consume 1-codepoint prefix `[^\r\n\p{L}\p{N}]?`
        }
      }

      if (start_letter) {
        i = p_let;
        bool seen_lower = false;
        while (i < seg.size()) {
          size_t pn = i;
          uint32_t cpn = 0;
          next_utf8_cp(seg, pn, cpn);
          if (!is_o200k_letter_cp(cpn)) break;
          if ((cpn >= 'A' && cpn <= 'Z') && seen_lower) break;
          if (cpn >= 'a' && cpn <= 'z') seen_lower = true;
          i = pn;
        }
        // Optional contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
        if (i + 1 < seg.size() && seg[i] == '\'') {
          const char c1 = ascii_lo(seg[i + 1]);
          if (i + 2 < seg.size()) {
            const char c2 = ascii_lo(seg[i + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
              i += 3;
              encode_gpt2_piece(seg.substr(start, i - start), out);
              continue;
            }
          }
          if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            i += 2;
          }
        }
        encode_gpt2_piece(seg.substr(start, i - start), out);
        continue;
      }

      // `\p{N}{1,3}`
      if (is_o200k_digit_cp(cp0)) {
        i = p0;
        int dcnt = 1;
        while (dcnt < 3 && i < seg.size()) {
          size_t pn = i;
          uint32_t cpn = 0;
          next_utf8_cp(seg, pn, cpn);
          if (!is_o200k_digit_cp(cpn)) break;
          i = pn;
          ++dcnt;
        }
        encode_gpt2_piece(seg.substr(start, i - start), out);
        continue;
      }

      // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
      bool start_punct = (!is_o200k_ws_cp(cp0) && !is_o200k_letter_cp(cp0) && !is_o200k_digit_cp(cp0));
      size_t p_punc = i;
      if (!start_punct && cp0 == ' ' && p0 < seg.size()) {
        size_t p1 = p0;
        uint32_t cp1 = 0;
        next_utf8_cp(seg, p1, cp1);
        if (!is_o200k_ws_cp(cp1) && !is_o200k_letter_cp(cp1) && !is_o200k_digit_cp(cp1)) {
          start_punct = true;
          p_punc = p0;
        }
      }
      if (start_punct) {
        i = p_punc;
        while (i < seg.size()) {
          size_t pn = i;
          uint32_t cpn = 0;
          next_utf8_cp(seg, pn, cpn);
          if (is_o200k_ws_cp(cpn) || is_o200k_letter_cp(cpn) || is_o200k_digit_cp(cpn)) break;
          i = pn;
        }
        while (i < seg.size() && (seg[i] == '\r' || seg[i] == '\n' || seg[i] == '/')) ++i;
        encode_gpt2_piece(seg.substr(start, i - start), out);
        continue;
      }

      // `\s*[\r\n]+ | \s+(?!\S) | \s+`
      if (is_o200k_ws_cp(cp0)) {
        size_t cur = i;
        size_t prev_ws_pos = i;
        int ws_cnt = 0;
        bool hit_nl = false;
        while (cur < seg.size()) {
          size_t pn = cur;
          uint32_t cpn = 0;
          next_utf8_cp(seg, pn, cpn);
          if (!is_o200k_ws_cp(cpn)) break;
          if (cpn == '\r' || cpn == '\n') {
            hit_nl = true;
            cur = pn;
            while (cur < seg.size() && (seg[cur] == '\r' || seg[cur] == '\n')) ++cur;
            break;
          }
          prev_ws_pos = cur;
          cur = pn;
          ++ws_cnt;
        }
        if (hit_nl || cur == seg.size() || ws_cnt <= 1) {
          i = cur;
        } else {
          // `\s+(?!\S)`: consume `ws_cnt - 1` spaces so final space attaches to following word/punct!
          i = prev_ws_pos;
        }
        encode_gpt2_piece(seg.substr(start, i - start), out);
        continue;
      }

      i = p0;
      encode_gpt2_piece(seg.substr(start, i - start), out);
    }
  }

  void encode_gpt2_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (is_o200k) {
      encode_o200k_segment(seg, out);
      return;
    }
    // Pre-split into whitespace+word chunks so BPE merges do not cross word boundaries.
    size_t i = 0;
    while (i < seg.size()) {
      const size_t start = i;
      if (seg[i] == '\r' || seg[i] == '\n') {
        while (i < seg.size() && (seg[i] == '\r' || seg[i] == '\n')) ++i;
      } else {
        if (seg[i] == ' ' && i + 1 < seg.size() && seg[i + 1] != ' ' && seg[i + 1] != '\r' && seg[i + 1] != '\n') {
          ++i;
        }
        const bool is_space = (seg[i] == ' ' || seg[i] == '\t');
        const bool is_digit = (seg[i] >= '0' && seg[i] <= '9');
        if (is_space) {
          while (i < seg.size() && (seg[i] == ' ' || seg[i] == '\t')) ++i;
        } else if (is_digit) {
          ++i;  // single-digit split like Llama-3 / Qwen3
        } else {
          auto is_word_byte = [](char c) {
            const uint8_t u = static_cast<uint8_t>(c);
            return u >= 0x80u || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
          };
          if (is_word_byte(seg[i])) {
            while (i < seg.size() && is_word_byte(seg[i])) ++i;
          } else {
            ++i;
          }
        }
      }
      encode_gpt2_piece(seg.substr(start, i - start), out);
    }
  }
};

Tokenizer::Tokenizer(VocabConfig cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<int32_t> Tokenizer::encode(std::string_view text,
                                       std::optional<bool> add_bos_override,
                                       bool parse_special) const {
  std::vector<int32_t> ids;
  const bool emit_bos = add_bos_override.value_or(impl_->cfg.add_bos);
  if (emit_bos && impl_->cfg.bos_id >= 0) {
    ids.push_back(impl_->cfg.bos_id);
  }
  if (text.empty()) return ids;

  bool first_segment = true;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_pos = std::string_view::npos;
    size_t best_len = 0;
    int32_t best_id = -1;
    if (parse_special && !impl_->specials.empty()) {
      for (size_t scan = pos; scan < text.size(); ++scan) {
        const auto& bucket = impl_->specials_by_first_byte[static_cast<uint8_t>(text[scan])];
        if (bucket.empty()) continue;
        const std::string_view tail = text.substr(scan);
        for (size_t sidx : bucket) {
          const auto& [sp, sid] = impl_->specials[sidx];
          if (tail.size() >= sp.size() && std::memcmp(tail.data(), sp.data(), sp.size()) == 0) {
            best_pos = scan;
            best_len = sp.size();
            best_id = sid;
            break;
          }
        }
        if (best_pos != std::string_view::npos) break;
      }
    }

    const size_t seg_end = (best_pos == std::string_view::npos) ? text.size() : best_pos;
    if (seg_end > pos) {
      const std::string_view seg = text.substr(pos, seg_end - pos);
      if (impl_->is_gpt2) {
        impl_->encode_gpt2_segment(seg, ids);
      } else {
        impl_->encode_spm_segment(seg, first_segment && impl_->cfg.add_space_prefix, ids);
      }
      first_segment = false;
    }
    if (best_pos != std::string_view::npos) {
      // Avoid duplicate BOS if text explicitly starts with <bos>.
      if (!(best_pos == 0 && best_id == impl_->cfg.bos_id && !ids.empty() && ids[0] == impl_->cfg.bos_id)) {
        ids.push_back(best_id);
      }
      pos = best_pos + best_len;
      first_segment = false;
    } else {
      break;
    }
  }
  return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  std::string out;
  for (int32_t id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= impl_->decoded_bytes.size()) continue;
    if (skip_special && is_special(id)) continue;
    out.append(impl_->decoded_bytes[id]);
  }
  return out;
}

std::string Tokenizer::token_to_bytes(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= impl_->decoded_bytes.size()) return {};
  return impl_->decoded_bytes[id];
}

int32_t Tokenizer::vocab_size() const { return static_cast<int32_t>(impl_->cfg.tokens.size()); }
int32_t Tokenizer::bos_id() const { return impl_->cfg.bos_id; }
int32_t Tokenizer::eos_id() const { return impl_->cfg.eos_id; }
bool Tokenizer::add_bos_default() const { return impl_->cfg.add_bos; }
bool Tokenizer::is_special(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= impl_->cfg.types.size()) return false;
  const int32_t tp = impl_->cfg.types[id];
  return tp == kTokControl || tp == kTokUserDefined || tp == kTokUnused || tp == kTokUnknown;
}
int32_t Tokenizer::find_token_id(std::string_view token) const {
  auto it = impl_->tok2id.find(std::string(token));
  return (it != impl_->tok2id.end()) ? it->second : -1;
}
const VocabConfig& Tokenizer::config() const { return impl_->cfg; }

std::string StreamDecoder::push(int32_t id, bool skip_special) {
  if (skip_special && tok_.is_special(id)) return {};
  pending_.append(tok_.token_to_bytes(id));
  return extract_sanitized_utf8(pending_, /*flush_all=*/false);
}

std::string StreamDecoder::flush(bool truncated) {
  // push() already emitted complete characters and replaced invalid bytes.
  // A token limit can leave a valid but incomplete prefix of the next character.
  if (truncated) {
    pending_.clear();
    return {};
  }
  return extract_sanitized_utf8(pending_, /*flush_all=*/true);
}

}  // namespace axd::tok
