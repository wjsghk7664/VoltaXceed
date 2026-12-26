#pragma once
// Serving tokenizer: byte-level BPE over the model's GGUF metadata (tokenizer.ggml.model = gpt2,
// pre = qwen35), so the daemon turns text into the token ids the engine reads and back.
//   pre-tokenizer : the qwen35 pattern (llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35; Strata
//                   tools/strata_tokenizer.py QWEN35_PATTERN), written as a hand state machine over code points with
//                   Unicode categories from llama.cpp's unicode-data.cpp (MIT, third_party/llama)
//   specials      : USER_DEFINED tokens (type 4: <think>, <tool_call>, ...) always match as one token; CONTROL tokens
//                   (type 3: <|im_start|>, <|im_end|>, ...) only with parse_special (llama.cpp / Strata behaviour)
//   BPE           : merges by rank over the GPT-2 byte -> unicode mapping
// Validated for exact token-level parity against Strata's Python tokenizer on the same vocabulary files.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vx::gguf {
class ModelFiles;
}

namespace vx::serve {

class ChatTemplate;

// Token types of GGUF tokenizer.ggml.token_type (llama.cpp llama_token_type).
enum TokenType : int32_t { kTokUndefined = 0, kTokNormal = 1, kTokUnknown = 2, kTokControl = 3, kTokUserDefined = 4, kTokUnused = 5, kTokByte = 6 };

// What the tokenizer and the chat template need from the model. From the GGUF (tokenizer.ggml.*, tokenizer.chat_template)
// or from a tokenizer directory in Strata's pack layout (vocab.json, merges.txt, token_type.json, tokenizer.json,
// chat_template.jinja) - the PC tests use the latter, the daemon the former.
struct VocabData {
  std::string model = "gpt2";
  std::string pre = "qwen35";
  std::vector<std::string> tokens;  // token strings in the byte-level alphabet (or SentencePiece pieces)
  std::vector<float> scores;        // SentencePiece piece scores (used when merges is empty)
  std::vector<int32_t> types;       // TokenType per token
  std::vector<std::string> merges;  // "left right", rank = index
  int32_t bos = -1, eos = -1, pad = -1, unk = -1;
  bool add_bos = false;
  bool add_space_prefix = false;
  bool ignore_merges = false;
  std::string chat_template;        // Jinja source ("" = none)
};
VocabData load_vocab_gguf(const gguf::ModelFiles& mf);
VocabData load_vocab_dir(const std::filesystem::path& dir);
VocabData load_vocab_tekken_json(const std::filesystem::path& tekken_path, const std::filesystem::path& folder_dir = {});
VocabData load_vocab_hf_tokenizer_json(const std::filesystem::path& tok_json_path, const std::filesystem::path& folder_dir = {});

// Undoes GPT-2 byte-level alphabet encoding on a single vocab token string into raw UTF-8/bytes
// (control and user-defined specials are returned verbatim). Matches Tokenizer::token_bytes().
std::string decode_token_bytes(std::string_view token, int32_t token_type = kTokNormal);
std::string decode_spm_token_bytes(std::string_view token, int32_t token_type = kTokNormal);

class Tokenizer {
 public:
  explicit Tokenizer(VocabData v);
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // Text (UTF-8) -> ids. parse_special: CONTROL tokens written in the text become their ids (chat prompts rendered by
  // the template); USER_DEFINED tokens always do. Invalid UTF-8 bytes are tokenized as their bytes (lossless).
  std::vector<int32_t> encode(std::string_view text, bool parse_special) const;
  // Literal BPE tokenization: encodes text without matching CONTROL or USER_DEFINED special tokens (for untrusted message content).
  std::vector<int32_t> encode_literal(std::string_view text) const;
  // Byte ranges [begin, end) of CONTROL or USER_DEFINED special token strings (or trailing '<') inside `text`.
  std::vector<std::pair<size_t, size_t>> find_special_spans(std::string_view text) const;
  // Encodes `text` like encode(text, parse_special), except any special token overlapping sorted `literal_spans`
  // ([begin, end) byte ranges) is encoded as literal BPE text rather than a special token id.
  std::vector<int32_t> encode_with_literal_spans(
      std::string_view text, bool parse_special,
      const std::vector<std::pair<size_t, size_t>>& literal_spans) const;
  // Ids -> bytes. Special tokens give their text. Concatenating token_bytes() of every id gives the same bytes.
  std::string decode(const std::vector<int32_t>& ids) const;
  const std::string& token_bytes(int32_t id) const;  // raw bytes of one token (the byte-level alphabet undone)
  int32_t n_vocab() const;
  int32_t find(std::string_view token_text) const;   // exact token string (as in the vocabulary) -> id, -1 if none
  int32_t type(int32_t id) const;
  bool is_special(int32_t id) const;                 // CONTROL or USER_DEFINED
  const VocabData& data() const;

  // Diagnosis and tests: the pre-tokenizer's pieces of a text without specials.
  std::vector<std::string> pre_split(std::string_view text) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Incremental detokenizer for streaming: bytes of each pushed token are appended; push() returns the longest prefix that
// is complete UTF-8 (an incomplete multi-byte sequence is held back until the next token completes it). flush() returns
// the rest (invalid tails as U+FFFD).
class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer& t) : t_(t) {}
  std::string push(int32_t id);
  std::string flush();

 private:
  const Tokenizer& t_;
  std::string pending_;
};

// Length of the longest prefix of s that does not end inside a UTF-8 sequence (complete or invalid bytes count).
size_t utf8_complete_prefix(std::string_view s);

// Built-in fallback chat template for models whose GGUF metadata omits `tokenizer.chat_template`.
std::unique_ptr<ChatTemplate> make_fallback_chat_template(
    const Tokenizer& tok, bool is_mistral5 = false, bool is_gemma4 = false, bool is_hy4 = false);

struct CliPromptSeq {
  std::string name;
  std::vector<int32_t> tokens;
};

// Loads one or more tokenized prompts from a CLI `--prompts` file:
//   - Plain text (.tok / comma- or whitespace-separated token IDs): returns 1 sequence.
//   - JSON (.json): supports `{"items":[...]}`, `{"prompts":[...]}`, `[...]`:
//       * int array `[t0, t1, ...]` -> 1 sequence
//       * array of int arrays / strings / objects `{id?, file? | tokens? | p? | prompt?}` -> N sequences
//         (string prompts are rendered via the GGUF chat template unless `raw=true`, then tokenized via `mf`).
std::vector<CliPromptSeq> load_cli_prompt_file(
    const std::string& path, const gguf::ModelFiles* mf = nullptr, bool raw = false, bool think = false,
    int32_t max_vocab = 0, bool is_mistral5 = false, bool is_gemma4 = false, bool is_hy4 = false);

}  // namespace vx::serve
