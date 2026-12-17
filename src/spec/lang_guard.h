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
  KoEn = 0,    // Korean + English + Latin + code/math/Greek/emoji (default; bans CJK/Kana/Cyrillic/Arabic/etc.)
  En = 1,      // Strict English + ASCII + code/math/Greek/emoji (also bans Hangul & accented Latin letters)
  Latin = 2,   // Global Western/European Latin + English + code/math/Greek/emoji (bans Hangul/CJK/Kana/Cyrillic/etc.)
  KoOnly = 3,  // Opt-in pure Korean chat (Hangul + digits + punct + emoji; also bans English/Latin alphabet letters)
};

LangGuardMode parse_lang_guard_mode(std::string_view s);
const char* lang_guard_mode_name(LangGuardMode m);
LangGuardProfile parse_lang_guard_profile(std::string_view s);
const char* lang_guard_profile_name(LangGuardProfile p);
// Parse `--lang-guard` string supporting both plain modes (`off|auto|force`) and profile shorthand
// (`auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`). Explicit `--lang-profile` overrides shorthand.
void parse_lang_guard_spec(std::string_view mode_str, std::string_view profile_str,
                           LangGuardMode& out_mode, LangGuardProfile& out_profile);

struct LangGuardMask {
  int32_t vocab = 0;
  LangGuardProfile profile = LangGuardProfile::KoEn;
  std::vector<uint32_t> ban_bits;          // (vocab + 31) / 32 words; bit = 1 => banned in output
  std::vector<uint32_t> trigger_ban_bits;  // subset of ban_bits (true foreign scripts, excl. fullwidth punct) used by Auto mode
  std::vector<uint32_t> control_bits;      // bit = 1 => control/special token (skipped as chat template marker)
  std::vector<uint32_t> role_bits;         // bit = 1 => chat role header token (system/user/assistant/tool/developer)
  std::vector<uint32_t> hangul_bits;       // bit = 1 => token contains Hangul syllable/Jamo
  int32_t n_banned = 0;
  int32_t n_banned_script = 0;
  int32_t n_banned_punct = 0;
  int32_t n_banned_cjk_byte = 0;
  int32_t n_hangul = 0;

  bool empty() const { return ban_bits.empty() || n_banned <= 0; }
  static bool test_bit(const std::vector<uint32_t>& bits, int32_t vocab_lim, int32_t tid) {
    if (tid < 0 || tid >= vocab_lim) return false;
    const size_t w = static_cast<size_t>(tid >> 5);
    if (w >= bits.size()) return false;
    return ((bits[w] >> (tid & 31)) & 1u) != 0u;
  }
  bool is_banned(int32_t tid) const { return test_bit(ban_bits, vocab, tid); }
  bool is_trigger_banned(int32_t tid) const {
    return trigger_ban_bits.empty() ? is_banned(tid) : test_bit(trigger_ban_bits, vocab, tid);
  }
  bool is_control(int32_t tid) const { return test_bit(control_bits, vocab, tid); }
  bool is_role(int32_t tid) const { return test_bit(role_bits, vocab, tid); }
  bool is_hangul(int32_t tid) const { return test_bit(hangul_bits, vocab, tid); }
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
