#include "spec/lang_guard.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

#include "core/error.h"
#include "gguf/gguf.h"
#include "platform/platform.h"

namespace vx::spec {
namespace {

// Exact GPT-2 byte-level BPE unicode->byte inverse map (matches HF tokenizers & Qwen4 tiktoken/BPE).
const std::unordered_map<uint32_t, uint8_t>& gpt2_unicode_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> map = [] {
    std::unordered_map<uint32_t, uint8_t> m;
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      if (direct[static_cast<size_t>(b)]) {
        m[static_cast<uint32_t>(b)] = static_cast<uint8_t>(b);
      } else {
        m[next_cp++] = static_cast<uint8_t>(b);
      }
    }
    return m;
  }();
  return map;
}

// Decode one UTF-8 codepoint from s[pos..s.size()); returns false on invalid/truncated sequence (advances pos by 1).
bool next_utf8_cp(const uint8_t* data, size_t len, size_t& pos, uint32_t& cp) {
  const uint8_t b0 = data[pos];
  if (b0 < 0x80u) {
    cp = b0;
    pos += 1;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u) {
    if (pos + 1 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1];
    if ((b1 & 0xC0u) != 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x1Fu)) << 6) | static_cast<uint32_t>(b1 & 0x3Fu);
    if (v < 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 2;
    return true;
  }
  if ((b0 & 0xF0u) == 0xE0u) {
    if (pos + 2 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1], b2 = data[pos + 2];
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) { pos += 1; cp = 0xFFFDu; return false; }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x0Fu)) << 12) |
                       ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
                       static_cast<uint32_t>(b2 & 0x3Fu);
    if (v < 0x800u || (v >= 0xD800u && v <= 0xDFFFu)) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 3;
    return true;
  }
  if ((b0 & 0xF8u) == 0xF0u) {
    if (pos + 3 >= len) { pos += 1; cp = 0xFFFDu; return false; }
    const uint8_t b1 = data[pos + 1], b2 = data[pos + 2], b3 = data[pos + 3];
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
      pos += 1; cp = 0xFFFDu; return false;
    }
    const uint32_t v = ((static_cast<uint32_t>(b0 & 0x07u)) << 18) |
                       ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                       ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
                       static_cast<uint32_t>(b3 & 0x3Fu);
    if (v < 0x10000u || v > 0x10FFFFu) { pos += 1; cp = 0xFFFDu; return false; }
    cp = v;
    pos += 4;
    return true;
  }
  pos += 1;
  cp = 0xFFFDu;
  return false;
}

// Recover raw UTF-8 token bytes from a GPT-2 byte-level BPE token string.
// Returns true iff every unicode codepoint in `tok_str` maps through GPT-2's byte-BPE alphabet.
bool recover_gpt2_raw_bytes(const std::string& tok_str, std::vector<uint8_t>& out) {
  out.clear();
  const auto& u2b = gpt2_unicode_to_byte();
  const auto* p = reinterpret_cast<const uint8_t*>(tok_str.data());
  const size_t n = tok_str.size();
  size_t pos = 0;
  while (pos < n) {
    uint32_t cp = 0;
    if (!next_utf8_cp(p, n, pos, cp)) return false;
    const auto it = u2b.find(cp);
    if (it == u2b.end()) return false;
    out.push_back(it->second);
  }
  return true;
}

bool is_banned_foreign_punct_cp(uint32_t cp) {
  switch (cp) {
    case 0x3001u: case 0x3002u: case 0x300Au: case 0x300Bu:
    case 0x3010u: case 0x3011u: case 0xFF0Cu: case 0xFF1Au: case 0xFF1Bu:
      return true;  // Chinese-only fullwidth punctuation (banned in output, does NOT disarm --lang-guard auto)
    default:
      return false;
  }
}

bool is_banned_script_cp(uint32_t cp) {
  if (cp >= 0x2E80u && cp <= 0x2FFFu) return true;  // CJK Radicals / Kangxi
  if (cp >= 0x3040u && cp <= 0x30FFu) return true;  // Hiragana / Katakana
  if (cp >= 0x3100u && cp <= 0x312Fu) return true;  // Bopomofo
  if (cp >= 0x31A0u && cp <= 0x31EFu) return true;  // Bopomofo Extended / CJK Strokes
  if (cp >= 0x3200u && cp <= 0x33FFu) return true;  // Enclosed CJK / CJK Compatibility
  if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  // CJK Unified Ideographs Extension A
  if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  // CJK Unified Ideographs
  if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  // CJK Compatibility Ideographs
  if (cp >= 0x0400u && cp <= 0x04FFu) return true;  // Cyrillic
  if (cp >= 0x0600u && cp <= 0x06FFu) return true;  // Arabic
  if (cp >= 0x0750u && cp <= 0x077Fu) return true;  // Arabic Supplement
  if (cp >= 0x0E00u && cp <= 0x0E7Fu) return true;  // Thai
  if (cp >= 0x0900u && cp <= 0x097Fu) return true;  // Devanagari
  if (cp >= 0x0980u && cp <= 0x09FFu) return true;  // Bengali
  if (cp >= 0x0A00u && cp <= 0x0D7Fu) return true;  // Other Indic scripts
  if (cp >= 0x0590u && cp <= 0x05FFu) return true;  // Hebrew
  if (cp >= 0x1E00u && cp <= 0x1EFFu) return true;  // Vietnamese Latin Extended Additional
  if (cp >= 0x0300u && cp <= 0x036Fu) return true;  // Combining Diacritical Marks
  return false;
}

bool is_hangul_cp(uint32_t cp) {
  return (cp >= 0xAC00u && cp <= 0xD7AFu) ||
         (cp >= 0x1100u && cp <= 0x11FFu) ||
         (cp >= 0x3130u && cp <= 0x318Fu);
}

bool is_ascii_letter_cp(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool is_extended_latin_letter_cp(uint32_t cp) {
  // European accented/extended Latin letters (keep math operators × U+00D7 and ÷ U+00F7).
  return (cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u);
}

bool is_chat_role_header_bytes(const uint8_t* bytes, size_t len) {
  size_t b = 0, e = len;
  while (b < e && (bytes[b] == ' ' || bytes[b] == '\t' || bytes[b] == '\n' || bytes[b] == '\r')) ++b;
  while (e > b && (bytes[e - 1] == ' ' || bytes[e - 1] == '\t' || bytes[e - 1] == '\n' || bytes[e - 1] == '\r')) --e;
  if (e <= b || (e - b) > 16) return false;
  std::string s;
  s.reserve(e - b);
  for (size_t i = b; i < e; ++i) s.push_back(static_cast<char>(std::tolower(bytes[i])));
  return s == "system" || s == "user" || s == "assistant" || s == "tool" || s == "developer";
}

bool looks_like_special_token(const std::string& s) {
  return s.size() >= 4 && s.front() == '<' && s.back() == '>' &&
         (s[1] == '|' || s.rfind("<|", 0) == 0);
}

}  // namespace

LangGuardMode parse_lang_guard_mode(std::string_view s) {
  LangGuardMode m = LangGuardMode::Off;
  LangGuardProfile p = LangGuardProfile::KoEn;
  parse_lang_guard_spec(s, "", m, p);
  return m;
}

const char* lang_guard_mode_name(LangGuardMode m) {
  switch (m) {
    case LangGuardMode::Off: return "off";
    case LangGuardMode::Auto: return "auto";
    case LangGuardMode::Force: return "force";
  }
  return "off";
}

LangGuardProfile parse_lang_guard_profile(std::string_view s) {
  std::string lv;
  lv.reserve(s.size());
  for (char ch : s) lv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  if (lv.empty() || lv == "ko-en" || lv == "ko_en" || lv == "default") return LangGuardProfile::KoEn;
  if (lv == "ko" || lv == "ko-only" || lv == "ko_only" || lv == "korean") return LangGuardProfile::KoOnly;
  if (lv == "en" || lv == "en-only" || lv == "en_only" || lv == "english") return LangGuardProfile::En;
  if (lv == "latin" || lv == "western" || lv == "global") return LangGuardProfile::Latin;
  fail("--lang-profile: invalid profile '{}' (expected ko-en|ko|en|latin)", s);
}

const char* lang_guard_profile_name(LangGuardProfile p) {
  switch (p) {
    case LangGuardProfile::KoEn: return "ko-en";
    case LangGuardProfile::En: return "en";
    case LangGuardProfile::Latin: return "latin";
    case LangGuardProfile::KoOnly: return "ko";
  }
  return "ko-en";
}

void parse_lang_guard_spec(std::string_view mode_str, std::string_view profile_str,
                           LangGuardMode& out_mode, LangGuardProfile& out_profile) {
  std::string lv;
  lv.reserve(mode_str.size());
  for (char ch : mode_str) lv.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  LangGuardProfile inferred = LangGuardProfile::KoEn;
  if (lv.empty() || lv == "off" || lv == "0" || lv == "false" || lv == "none") {
    out_mode = LangGuardMode::Off;
  } else if (lv == "auto" || lv == "1" || lv == "true" || lv == "on" || lv == "auto-ko-en") {
    out_mode = LangGuardMode::Auto;
  } else if (lv == "force" || lv == "always" || lv == "force-ko-en") {
    out_mode = LangGuardMode::Force;
  } else if (lv == "auto-ko" || lv == "auto-ko-only" || lv == "auto_ko_only") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::KoOnly;
  } else if (lv == "force-ko" || lv == "force-ko-only" || lv == "force_ko_only") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::KoOnly;
  } else if (lv == "auto-en" || lv == "auto_en") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::En;
  } else if (lv == "force-en" || lv == "force_en") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::En;
  } else if (lv == "auto-latin" || lv == "auto_latin" || lv == "auto-global") {
    out_mode = LangGuardMode::Auto;
    inferred = LangGuardProfile::Latin;
  } else if (lv == "force-latin" || lv == "force_latin" || lv == "force-global") {
    out_mode = LangGuardMode::Force;
    inferred = LangGuardProfile::Latin;
  } else {
    fail("--lang-guard: invalid mode '{}' (expected off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin)",
         mode_str);
  }
  out_profile = profile_str.empty() ? inferred : parse_lang_guard_profile(profile_str);
}

LangGuardMask build_lang_guard_mask_from_tokens(const std::vector<std::string>& tokens,
                                                const std::vector<int32_t>& token_types,
                                                int32_t special_floor,
                                                LangGuardProfile profile) {
  LangGuardMask out;
  out.vocab = static_cast<int32_t>(tokens.size());
  out.profile = profile;
  if (out.vocab <= 0) return out;
  const size_t n_words = static_cast<size_t>((out.vocab + 31) / 32);
  out.ban_bits.assign(n_words, 0u);
  out.trigger_ban_bits.assign(n_words, 0u);
  out.control_bits.assign(n_words, 0u);
  out.role_bits.assign(n_words, 0u);
  out.hangul_bits.assign(n_words, 0u);
  if (special_floor < 0 && out.vocab >= 248320) special_floor = 248000;
  const bool ban_hangul = (profile == LangGuardProfile::En || profile == LangGuardProfile::Latin);
  const bool ban_ext_latin = (profile == LangGuardProfile::En || profile == LangGuardProfile::KoOnly);
  const bool ban_ascii_latin = (profile == LangGuardProfile::KoOnly);

  std::vector<uint8_t> raw;
  raw.reserve(64);
  for (int32_t tid = 0; tid < out.vocab; ++tid) {
    const bool is_ctrl = (special_floor >= 0 && tid >= special_floor) ||
                         (static_cast<size_t>(tid) < token_types.size() && token_types[static_cast<size_t>(tid)] == 3) ||
                         looks_like_special_token(tokens[static_cast<size_t>(tid)]);
    if (is_ctrl) {
      out.control_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      continue;
    }
    const std::string& tok_s = tokens[static_cast<size_t>(tid)];
    if (tok_s.empty()) continue;

    const bool is_gpt2_raw = recover_gpt2_raw_bytes(tok_s, raw);
    const uint8_t* bytes = is_gpt2_raw ? raw.data() : reinterpret_cast<const uint8_t*>(tok_s.data());
    const size_t blen = is_gpt2_raw ? raw.size() : tok_s.size();
    if (is_chat_role_header_bytes(bytes, blen)) {
      out.role_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
    }

    bool ban_script = false;
    bool ban_punct = false;
    bool has_invalid_utf8 = false;
    bool has_hangul = false;
    size_t pos = 0;
    while (pos < blen) {
      uint32_t cp = 0;
      if (!next_utf8_cp(bytes, blen, pos, cp)) {
        has_invalid_utf8 = true;
        continue;
      }
      if (cp == 0xFFFDu) has_invalid_utf8 = true;
      if (is_banned_script_cp(cp)) {
        ban_script = true;
        break;
      }
      if (is_hangul_cp(cp)) {
        has_hangul = true;
        if (ban_hangul) {
          ban_script = true;
          break;
        }
      }
      if (ban_ascii_latin && is_ascii_letter_cp(cp)) {
        ban_script = true;
        break;
      }
      if (ban_ext_latin && is_extended_latin_letter_cp(cp)) {
        ban_script = true;
        break;
      }
      if (is_banned_foreign_punct_cp(cp)) ban_punct = true;
    }
    if (has_hangul) {
      out.hangul_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
    }
    if (ban_script) {
      out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      out.trigger_ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_banned;
      ++out.n_banned_script;
      continue;
    }
    if (ban_punct) {
      out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
      ++out.n_banned;
      ++out.n_banned_punct;
      continue;
    }
    if (has_invalid_utf8 && is_gpt2_raw) {
      // UTF-8 3-byte lead bytes: CJK Hanzi = 0xE4..0xE9, Korean Hangul = 0xEA..0xED (100% disjoint).
      bool has_cjk_lead = false;
      bool has_hangul_lead = false;
      for (uint8_t b : raw) {
        if (b >= 0xE4u && b <= 0xE9u) has_cjk_lead = true;
        if (b >= 0xEAu && b <= 0xEDu) has_hangul_lead = true;
      }
      if ((has_cjk_lead && (!has_hangul_lead || ban_hangul)) || (ban_hangul && has_hangul_lead)) {
        out.ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        out.trigger_ban_bits[static_cast<size_t>(tid >> 5)] |= (1u << (tid & 31));
        ++out.n_banned;
        ++out.n_banned_cjk_byte;
        continue;
      }
    }
    if (has_hangul) ++out.n_hangul;
  }
  if (out.vocab > 0 && out.n_banned >= out.vocab) {
    fail("lang-guard: ban mask bans every token in vocabulary ({}/{})", out.n_banned, out.vocab);
  }
  return out;
}

LangGuardMask build_lang_guard_mask_from_gguf(const gguf::ModelFiles& mf, int32_t vocab_size,
                                              LangGuardProfile profile) {
  const auto* tv = mf.kv("tokenizer.ggml.tokens");
  if (!tv || tv->type != gguf::ValueType::ARRAY || tv->elem != gguf::ValueType::STRING || tv->strings.empty()) {
    fail("lang-guard: GGUF missing tokenizer.ggml.tokens string array (pass --ban-mask <file.bin> instead)");
  }
  const auto& toks = tv->strings;
  std::vector<int32_t> ttypes;
  if (const auto* ttv = mf.kv("tokenizer.ggml.token_type");
      ttv && ttv->type == gguf::ValueType::ARRAY && !ttv->ints.empty()) {
    ttypes.reserve(ttv->ints.size());
    for (int64_t v : ttv->ints) ttypes.push_back(static_cast<int32_t>(v));
  }
  LangGuardMask m = build_lang_guard_mask_from_tokens(toks, ttypes, -1, profile);
  if (vocab_size > 0 && m.vocab != vocab_size) {
    m.vocab = vocab_size;
    m.ban_bits.resize(static_cast<size_t>((vocab_size + 31) / 32), 0u);
    auto resize_aux = [&](std::vector<uint32_t>& bv) {
      if (!bv.empty()) bv.resize(m.ban_bits.size(), 0u);
    };
    resize_aux(m.trigger_ban_bits);
    resize_aux(m.control_bits);
    resize_aux(m.role_bits);
    resize_aux(m.hangul_bits);
    const int rem = vocab_size & 31;
    if (rem != 0 && !m.ban_bits.empty()) {
      const uint32_t tail_mask = (1u << rem) - 1u;
      m.ban_bits.back() &= tail_mask;
      if (!m.trigger_ban_bits.empty()) m.trigger_ban_bits.back() &= tail_mask;
      if (!m.control_bits.empty()) m.control_bits.back() &= tail_mask;
      if (!m.role_bits.empty()) m.role_bits.back() &= tail_mask;
      if (!m.hangul_bits.empty()) m.hangul_bits.back() &= tail_mask;
    }
    int32_t cnt = 0;
    for (int32_t t = 0; t < vocab_size; ++t) {
      if (m.is_banned(t)) ++cnt;
    }
    m.n_banned = cnt;
    if (m.n_banned >= vocab_size) {
      fail("lang-guard: ban mask bans every token in vocabulary ({}/{})", m.n_banned, vocab_size);
    }
  }
  return m;
}

LangGuardMask load_lang_guard_mask_file(const std::filesystem::path& path, int32_t vocab_size) {
  if (vocab_size <= 0) fail("lang-guard: invalid vocab size {}", vocab_size);
  const std::string path_u8 = platform::path_to_utf8(path);
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail("lang-guard: cannot open --ban-mask file {}", path_u8);
  const std::streamoff sz = f.tellg();
  if (sz <= 0 || (sz % 4) != 0) fail("lang-guard: invalid --ban-mask byte size {} in {}", static_cast<long long>(sz), path_u8);
  const size_t n_words = static_cast<size_t>(sz / 4);
  const size_t need_words = static_cast<size_t>((vocab_size + 31) / 32);
  if (n_words < need_words) {
    fail("lang-guard: --ban-mask has {} words, need >= {} for vocab {}", n_words, need_words, vocab_size);
  }
  f.seekg(0, std::ios::beg);
  LangGuardMask out;
  out.vocab = vocab_size;
  out.ban_bits.resize(need_words, 0u);
  f.read(reinterpret_cast<char*>(out.ban_bits.data()), static_cast<std::streamsize>(need_words * sizeof(uint32_t)));
  if (!f) fail("lang-guard: short read from --ban-mask {}", path_u8);
  // Clear any trailing bits beyond vocab_size.
  const int rem = vocab_size & 31;
  if (rem != 0) {
    out.ban_bits.back() &= (1u << rem) - 1u;
  }
  int32_t cnt = 0;
  for (int32_t t = 0; t < vocab_size; ++t) {
    if (out.is_banned(t)) ++cnt;
  }
  if (cnt >= vocab_size) {
    fail("lang-guard: --ban-mask {} bans every token in vocabulary ({}/{})", path_u8, cnt, vocab_size);
  }
  out.n_banned = cnt;
  return out;
}

bool should_enable_lang_guard(LangGuardMode mode, const LangGuardMask& mask,
                              const std::vector<int32_t>& prompt_tokens) {
  if (mode == LangGuardMode::Off || mask.empty()) return false;
  if (mode == LangGuardMode::Force) return true;
  // Auto mode: enable iff prompt contains ZERO foreign-script trigger tokens
  // (pasted fullwidth CJK punctuation such as 【 】 ， 。 stays banned in output without disarming auto mode).
  // For opt-in pure-Korean (`KoOnly`), ignore chat-template role header tokens (`user`/`assistant`/`system`)
  // immediately following a control token (`<|im_start|>`), and require at least one Hangul token in the prompt.
  bool seen_hangul = false;
  for (size_t i = 0; i < prompt_tokens.size(); ++i) {
    const int32_t tok = prompt_tokens[i];
    if (mask.profile == LangGuardProfile::KoOnly) {
      if (mask.is_hangul(tok)) seen_hangul = true;
      if (i > 0 && mask.is_control(prompt_tokens[i - 1]) && mask.is_role(tok)) continue;
    }
    if (mask.is_trigger_banned(tok)) return false;
  }
  if (mask.profile == LangGuardProfile::KoOnly && !seen_hangul) return false;
  return true;
}

void apply_lang_guard_logits(float* logits, size_t n, const std::vector<uint32_t>& ban_bits) {
  if (!logits || n == 0 || ban_bits.empty()) return;
  const size_t lim = std::min(n, ban_bits.size() * 32u);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (size_t t = 0; t < lim; ++t) {
    if (((ban_bits[t >> 5] >> (t & 31)) & 1u) != 0u) logits[t] = neg_inf;
  }
}

void apply_lang_guard_logits(std::vector<float>& logits, const LangGuardMask& mask) {
  if (mask.empty()) return;
  const size_t n = std::min<size_t>(logits.size(), static_cast<size_t>(std::max<int32_t>(0, mask.vocab)));
  apply_lang_guard_logits(logits.data(), n, mask.ban_bits);
}

}  // namespace vx::spec
