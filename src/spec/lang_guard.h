#pragma once
// Zero-overhead foreign-script language guard (`--lang-guard off|auto|force`) for Korean/English/Code/Math decoding.
// Builds a compact 1-bit vocabulary mask directly from GGUF tokenizer metadata (or loads a precomputed `.bin` bitmask)
// that blocks foreign-script tokens (CJK Hanzi, Kana, Bopomofo, Cyrillic, Arabic, Thai, Indic, Hebrew, Vietnamese
// extended Latin, combining marks, CJK-only fullwidth punctuation, and incomplete CJK UTF-8 lead-byte fragments
// 0xE4..0xE9) while preserving 100% of Hangul (syllables, Jamo, and 0xEA..0xED Hangul UTF-8 lead fragments),
// ASCII, code, math, Greek, emoji, and all special/control tokens.
//
// In `auto` mode, the guard is enabled per request iff the prompt contains zero banned tokens, so intentional
// CJK/multilingual prompts pass through completely unmasked.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}

namespace vx::spec {

enum class LangGuardMode : uint8_t {
  Off = 0,
  Auto = 1,
  Force = 2,
};

enum class LangGuardProfile : uint8_t {
  KoEn = 0,   // Korean + English + Latin + code/math/Greek/emoji (default; bans CJK/Kana/Cyrillic/Arabic/etc.)
  En = 1,     // Strict English + ASCII + code/math/Greek/emoji (also bans Hangul & accented Latin letters)
  Latin = 2,  // Global Western/European Latin + English + code/math/Greek/emoji (bans Hangul/CJK/Kana/Cyrillic/etc.)
};

LangGuardMode parse_lang_guard_mode(std::string_view s);
const char* lang_guard_mode_name(LangGuardMode m);
LangGuardProfile parse_lang_guard_profile(std::string_view s);
const char* lang_guard_profile_name(LangGuardProfile p);
// Parse `--lang-guard` string supporting both plain modes (`off|auto|force`) and profile shorthand
// (`auto-en|force-en|auto-latin|force-latin|auto-ko|force-ko`). Explicit `--lang-profile` overrides shorthand.
void parse_lang_guard_spec(std::string_view mode_str, std::string_view profile_str,
                           LangGuardMode& out_mode, LangGuardProfile& out_profile);

struct LangGuardMask {
  int32_t vocab = 0;
  std::vector<uint32_t> ban_bits;          // (vocab + 31) / 32 words; bit = 1 => banned in output
  std::vector<uint32_t> trigger_ban_bits;  // subset of ban_bits (true foreign scripts, excl. fullwidth punct) used by Auto mode
  int32_t n_banned = 0;
  int32_t n_banned_script = 0;
  int32_t n_banned_punct = 0;
  int32_t n_banned_cjk_byte = 0;
  int32_t n_hangul = 0;

  bool empty() const { return ban_bits.empty() || n_banned <= 0; }
  bool is_banned(int32_t tid) const {
    if (tid < 0 || tid >= vocab) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= ban_bits.size()) return false;
    return ((ban_bits[w] >> (tid & 31)) & 1u) != 0u;
  }
  bool is_trigger_banned(int32_t tid) const {
    if (trigger_ban_bits.empty()) return is_banned(tid);
    if (tid < 0 || tid >= vocab) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= trigger_ban_bits.size()) return false;
    return ((trigger_ban_bits[w] >> (tid & 31)) & 1u) != 0u;
  }
};

// Build the language-guard bitmask from GPT-2 byte-level BPE token strings and optional GGUF token types
// (`token_type == 3` marks control/special tokens). Never bans control tokens or IDs >= special_floor.
LangGuardMask build_lang_guard_mask_from_tokens(const std::vector<std::string>& tokens,
                                                const std::vector<int32_t>& token_types = {},
                                                int32_t special_floor = -1,
                                                LangGuardProfile profile = LangGuardProfile::KoEn);

// Build directly from an open GGUF model (`tokenizer.ggml.tokens` + optional `tokenizer.ggml.token_type`).
LangGuardMask build_lang_guard_mask_from_gguf(const gguf::ModelFiles& mf, int32_t vocab_size,
                                              LangGuardProfile profile = LangGuardProfile::KoEn);

// Load a precomputed raw little-endian uint32_t[(vocab+31)/32] bitmask file (e.g. ban_mask_248k.bin).
LangGuardMask load_lang_guard_mask_file(const std::filesystem::path& path, int32_t vocab_size);

// Decide whether a request with `prompt_tokens` should activate the guard under `mode`.
bool should_enable_lang_guard(LangGuardMode mode, const LangGuardMask& mask,
                              const std::vector<int32_t>& prompt_tokens);

// Apply the language-guard bitmask to a host logits buffer (sets banned entries to -infinity).
void apply_lang_guard_logits(float* logits, size_t n, const std::vector<uint32_t>& ban_bits);
void apply_lang_guard_logits(std::vector<float>& logits, const LangGuardMask& mask);

}  // namespace vx::spec
