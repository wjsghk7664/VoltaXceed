#pragma once
// Dual-mode GGUF Tokenizer for AmpereXceed-Dense:
//   1. SentencePiece ("llama"): Gemma 2 / Gemma 3 / Gemma 4 (262K vocab), U+2581 space normalization,
//      priority-score merge queue, and <0xXX> byte fallback.
//   2. Byte-level BPE ("gpt2"): Llama 3/4, Qwen 2.5/3/3.5, Mistral, using GPT-2 byte->unicode mapping
//      and rank-ordered merge table.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}

namespace axd::tok {

enum TokenType : int32_t {
  kTokUndefined = 0,
  kTokNormal = 1,
  kTokUnknown = 2,
  kTokControl = 3,
  kTokUserDefined = 4,
  kTokUnused = 5,
  kTokByte = 6,
};

struct VocabConfig {
  std::string model = "llama";  // "llama" (SentencePiece) or "gpt2" (Byte-BPE)
  std::vector<std::string> tokens;
  std::vector<float> scores;
  std::vector<int32_t> types;
  std::vector<std::string> merges;
  int32_t bos_id = 1;
  int32_t eos_id = 2;
  int32_t pad_id = 0;
  int32_t unk_id = 3;
  bool add_bos = true;
  bool add_space_prefix = false;  // Gemma SPM does not prepend leading space by default; Llama 1/2 does
};

VocabConfig load_vocab_from_gguf(const vx::gguf::ModelFiles& mf);
VocabConfig load_vocab_from_hf_tokenizer_json(const std::filesystem::path& tokenizer_json_path,
                                              int32_t bos_id = -1,
                                              int32_t eos_id = -1,
                                              int32_t pad_id = -1,
                                              int32_t unk_id = -1);

class Tokenizer {
 public:
  explicit Tokenizer(VocabConfig cfg);
  ~Tokenizer();
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  std::vector<int32_t> encode(std::string_view text,
                              std::optional<bool> add_bos_override = std::nullopt,
                              bool parse_special = true) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
  std::string token_to_bytes(int32_t id) const;

  int32_t vocab_size() const;
  int32_t bos_id() const;
  int32_t eos_id() const;
  bool add_bos_default() const;
  bool is_special(int32_t id) const;
  int32_t find_token_id(std::string_view token) const;
  const VocabConfig& config() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer& tok) : tok_(tok) {}
  std::string push(int32_t id, bool skip_special = true);
  std::string flush(bool truncated = false);

 private:
  const Tokenizer& tok_;
  std::string pending_;
};

}  // namespace axd::tok
