#pragma once
// Zero-dependency OpenAI-Compatible Local HTTP/1.1 + SSE Inference Server for AmpereXceed-Dense (`axd serve`).
//
// Features:
//   - Endpoints:
//       * `GET /`                    : Built-in zero-dependency Dark-Mode Browser Chat Playground (live SSE + telemetry)
//       * `GET|HEAD /health`         : Health & engine status JSON
//       * `GET /v1/models`           : OpenAI-compatible model listing
//       * `GET /v1/models/{id}`      : OpenAI-compatible single model metadata
//       * `POST /v1/chat/completions`: Non-streaming & SSE streaming, Tool Calling (`tools` / `tool_choice`),
//                                      Multi-segment Reasoning separation, Vision (`image_url`), Structured Outputs
//       * `POST /v1/completions`     : Classic OpenAI text completions (non-streaming & SSE streaming)
//       * `OPTIONS *`                : CORS preflight (`204 No Content`)
//   - Multi-Turn Zero-Reprefill KV Prefix Cache Reuse:
//       * Computes Longest-Common-Prefix (`LCP`) against the synchronized target + DFlash KV cache state,
//         safely rewinding/reusing SWA circular ring + global KV slots and reporting `cached_tokens`.
//   - OpenAI Structured Outputs (`response_format`):
//       * Compiles `response_format.json_schema.schema` (or `json_object`) into `axd::spec::JsonSchemaGrammar`
//         for 100% lossless speculative Byte-Trie constrained decoding.
//   - Multi-family Chat Templates (Muse-Glimmer 1.5 with official `<atem:function_calls>` tools & multi-segment
//     `to=self`/`to=commentary`/`to=<tool>`/`to=user`, Gemma 4, Gemma 2/3, Qwen ChatML, Llama 3).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model/dense_model.h"
#include "spec/json_grammar.h"
#include "tokenizer/tokenizer.h"

#if defined(AXD_HAVE_CUDA)
#include "engine/hybrid_engine.h"
#include "spec/batch_scheduler.h"
#include "spec/dflash_drafter.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace axd::server {

// Minimal RFC 8259 JSON DOM value + serializer (`parse` & `dump`) for HTTP request bodies and nested JSON Schemas.
struct JsonValue {
  enum class Kind : uint8_t {
    Null = 0,
    Bool = 1,
    Number = 2,
    String = 3,
    Array = 4,
    Object = 5,
  };

  Kind kind = Kind::Null;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  bool is_int = false;
  std::string str;
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;

  bool is_null() const { return kind == Kind::Null; }
  bool is_bool() const { return kind == Kind::Bool; }
  bool is_number() const { return kind == Kind::Number; }
  bool is_string() const { return kind == Kind::String; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_object() const { return kind == Kind::Object; }

  const JsonValue* find(std::string_view key) const;
  std::string as_string(std::string_view def = "") const;
  double as_double(double def = 0.0) const;
  int64_t as_int64(int64_t def = 0) const;
  bool as_bool(bool def = false) const;

  std::string dump() const;
  static JsonValue parse(std::string_view src);
};

inline constexpr std::string_view kImagePlaceholderSentinel = "\x1F<VXD_IMG>\x1F";

struct ToolDef {
  std::string name;
  std::string description;
  JsonValue parameters;         // JSON Schema object for function parameters
  std::string namespace_name;   // Optional namespace grouping
  bool defer_loading = false;
};

enum class ToolChoiceMode : uint8_t {
  Auto = 0,
  None = 1,
  Required = 2,
  Named = 3,
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;  // Compact JSON object string per OpenAI specification
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::string name;                  // Optional tool/participant name (used by `role: "tool"`)
  std::string tool_call_id;          // Tool call ID correlating `role: "tool"` with prior assistant `tool_calls`
  std::vector<ToolCall> tool_calls;  // Assistant-emitted tool invocations
  std::vector<std::string> images;
};

struct ChatFormatOptions {
  bool enable_thinking = false;
  std::string reasoning_effort;       // `"auto"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"none"`
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;       // Used when `tool_choice == ToolChoiceMode::Named`
  bool parallel_tool_calls = true;
  std::string response_schema_json;   // Non-empty for `response_format.type == "json_schema"`
  model::ChatTemplateKind template_hint = model::ChatTemplateKind::Auto;
};

enum class MuseInitialChannel : uint8_t {
  Header = 0,  // Prompt ended with `<|start|>assistant` (model emits ` to=<recipient><|message|>`)
  Self = 1,    // Prompt ended with `<|start|>assistant to=self<|message|>`
  User = 2,    // Prompt ended with `<|start|>assistant to=user<|message|>`
  Tool = 3,    // Prompt ended with `<|start|>assistant to=<tool><|message|>`
};

// Automatic domain router for `MuseGlimmer` (`--reasoning-effort auto`):
// Returns `false` (`to=user` direct output) for strict JSON Schema, raw/code-only/no-preamble format requests,
// and structured enumerations; returns `true` (`to=self` official reasoning) for prose, explanations, and Q&A.
bool should_use_muse_thinking_auto(const std::vector<ChatMessage>& messages,
                                   bool has_json_schema = false);

// Formats multi-turn chat messages according to the target model family (`MuseGlimmer`, `Gemma4`, `Gemma2/3`, `Qwen`, `Llama`, etc.).
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 const ChatFormatOptions& opts,
                                 MuseInitialChannel* out_muse_channel = nullptr,
                                 bool* out_gemma4_in_thought = nullptr);

// Convenience overload preserving the 4-argument call signature.
std::string format_chat_messages(model::Family family,
                                 const std::vector<ChatMessage>& messages,
                                 bool enable_thinking = false,
                                 std::string_view reasoning_effort = "");

// Parses Muse-Glimmer 1.5 `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
// blocks into OpenAI-compatible `ToolCall` structs with JSON-Schema-aware parameter type coercion.
std::vector<ToolCall> parse_atem_function_calls(std::string_view text,
                                                const std::vector<ToolDef>& tools = {},
                                                std::string_view fallback_tool_name = "");

// Builds a JSON Schema string constraining forced tool arguments:
//   - `ToolChoiceMode::Named`: returns the forced tool's parameter JSON Schema object.
//   - `ToolChoiceMode::Required`: returns a `oneOf` JSON Schema over all declared `{name, arguments}` tool objects.
// Returns empty string when unconstrained (`Auto`/`None` or empty `tools`).
std::string build_constrained_tool_schema(const std::vector<ToolDef>& tools,
                                          ToolChoiceMode choice,
                                          std::string_view forced_tool_name = "");

// Parses generic/non-Muse tool calls (`<tool_call>{...}</tool_call>`, forced `Named` raw JSON arguments,
// or forced `Required` `{"name": "...", "arguments": {...}}` objects).
std::vector<ToolCall> parse_generic_tool_calls(std::string_view text,
                                               const std::vector<ToolDef>& tools,
                                               ToolChoiceMode choice,
                                               std::string_view forced_tool_name = "");

// Multi-segment streaming parser for Muse-Glimmer 1.5 (`<|start|>`, `<|eom|>`, `<|message|>`).
// Re-arms cleanly on EVERY `<|eom|>` / `<|start|>` segment boundary so multiple `to=self` reasoning blocks
// NEVER leak into `content` and every `to=<tool>` / `<atem:function_calls>` segment is parsed into `ToolCall`s.
struct MuseParsedChunk {
  std::string reasoning_delta;
  std::string content_delta;
  std::vector<ToolCall> tool_calls;
};

class MuseOutputStreamParser {
 public:
  MuseOutputStreamParser(const tok::Tokenizer& tok,
                         int32_t start_tok_id,
                         int32_t eom_tok_id,
                         int32_t msg_tok_id,
                         MuseInitialChannel init_channel,
                         std::string init_tool_name = "",
                         std::vector<ToolDef> tools = {},
                         bool tools_enabled = false,
                         ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                         std::string forced_tool_name = "",
                         bool parallel_tool_calls = true);

  void push_token(int32_t tok_id, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out, bool truncated = false);

 private:
  enum class Mode : uint8_t { Header, BodySelf, BodyUser, BodyTool, Discard };

  void flush_segment_body(MuseParsedChunk& out, bool truncated = false);
  void emit_user_text(std::string_view text, MuseParsedChunk& out, bool final_flush);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);
  void apply_header(std::string_view hdr);

  const tok::Tokenizer& tok_;
  tok::StreamDecoder dec_;
  int32_t start_tok_id_ = -1;
  int32_t eom_tok_id_ = -1;
  int32_t msg_tok_id_ = -1;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  Mode mode_ = Mode::Header;
  std::string header_buf_;
  std::string tool_name_;
  std::string tool_body_;
  std::string atem_hold_;
  bool in_inline_atem_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
  bool has_emitted_content_ = false;
  bool content_seg_started_ = false;
};

// Parses Hermes / Qwen / Llama / Mistral / Phi JSON `<tool_call>` payloads (`{"name": ..., "arguments": ...}`
// or array of tool calls) into OpenAI-compatible `ToolCall` structs.
std::vector<ToolCall> parse_json_tool_calls(std::string_view text);

// Parses a native Gemma 4 `<|tool_call>call:name{k:<|"|>v<|"|>,n:42}<tool_call|>` payload (recursive-descent
// parser converting Gemma 4's unquoted keys and `<|"|>`-delimited strings into strict RFC 8259 JSON `arguments`).
// Falls back to `parse_json_tool_calls` if a fine-tuned Gemma 4 variant emits JSON inside `<|tool_call>`.
// Returns empty vector on malformed or truncated payloads (e.g. hit `max_tokens`).
std::vector<ToolCall> parse_gemma4_tool_calls(std::string_view text);

struct Gemma4ControlTokens {
  int32_t channel_open_id = -1;     // `<|channel>`
  int32_t channel_close_id = -1;    // `<channel|>`
  int32_t tool_call_open_id = -1;   // `<|tool_call>`
  int32_t tool_call_close_id = -1;  // `<tool_call|>`
  int32_t tool_resp_open_id = -1;   // `<|tool_response>`
  int32_t tool_resp_close_id = -1;  // `<tool_response|>`
  int32_t quote_escape_id = -1;     // `<|"|>`
};

// Native streaming output parser for Gemma 4 (`<|channel>thought\n...<channel|>`, `<|tool_call>call:...<tool_call|>`,
// `<|"|>`, and `<|tool_response>...<tool_response|>`).
// Handles BOTH special-token-ID streaming (`push_token`) AND raw text streaming (`push_text`).
class Gemma4OutputStreamParser {
 public:
  Gemma4OutputStreamParser(const tok::Tokenizer* tok,
                           Gemma4ControlTokens ctrl = {},
                           bool parse_channels = true,
                           bool initial_in_thought = false,
                           std::vector<ToolDef> tools = {},
                           bool tools_enabled = false,
                           ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                           std::string forced_tool_name = "",
                           bool parallel_tool_calls = true);

  void push_token(int32_t tok_id, MuseParsedChunk& out);
  void push_text(std::string_view text, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out, bool truncated = false);

 private:
  enum class State : uint8_t { Content, ChannelName, Thought, ChannelOther, ToolCall, DiscardToolResp };

  void process(MuseParsedChunk& out, bool final_flush);
  void emit_content(std::string_view s, MuseParsedChunk& out);
  void emit_reasoning(std::string_view s, MuseParsedChunk& out);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);

  std::unique_ptr<tok::StreamDecoder> dec_;
  Gemma4ControlTokens ctrl_;
  bool parse_channels_ = true;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  State state_ = State::Content;
  std::string buf_;
  bool trim_leading_content_nl_ = false;
  bool has_emitted_content_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
};

// Universal streaming output parser for non-Muse/non-Gemma4 Dense models (Qwen, DeepSeek, Llama, Mistral, Phi, EXAONE):
//   - Separates `<think>...</think>` and `<thought>...</thought>` into `reasoning_delta` with prefix holdback.
//   - Parses `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls` with `tool_choice`/`parallel_tool_calls`.
class TagOutputStreamParser {
 public:
  TagOutputStreamParser(bool parse_think_tags = true,
                        bool initial_in_think = false,
                        std::vector<ToolDef> tools = {},
                        bool tools_enabled = false,
                        ToolChoiceMode tool_choice = ToolChoiceMode::Auto,
                        std::string forced_tool_name = "",
                        bool parallel_tool_calls = true);

  void push_text(std::string_view text, MuseParsedChunk& out);
  void push_token(int32_t tok_id, const struct ThinkSpecialIds& ids, tok::StreamDecoder& dec, MuseParsedChunk& out);
  void finish(MuseParsedChunk& out);

 private:
  enum class State : uint8_t { Content, Think, ToolCall };

  void process(MuseParsedChunk& out, bool final_flush);
  void emit_content(std::string_view s, MuseParsedChunk& out);
  void emit_reasoning(std::string_view s, MuseParsedChunk& out);
  void emit_parsed_tool_calls(std::vector<ToolCall>& parsed, MuseParsedChunk& out);

  bool parse_think_tags_ = true;
  std::vector<ToolDef> tools_;
  bool tools_enabled_ = false;
  ToolChoiceMode tool_choice_ = ToolChoiceMode::Auto;
  std::string forced_tool_name_;
  bool parallel_tool_calls_ = true;
  size_t emitted_tool_calls_ = 0;

  State state_ = State::Content;
  std::string think_close_tag_ = "</think>";
  std::string buf_;
  bool trim_leading_content_nl_ = false;
  bool has_emitted_content_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
};

// Resolves effective chat template kind from model family + optional jinja-detected hint.
model::ChatTemplateKind resolve_chat_template(model::Family family,
                                              model::ChatTemplateKind hint = model::ChatTemplateKind::Auto);

// Collects model-appropriate extra EOS/turn-stop token IDs (never registering intra-turn segment tokens like `<|eom|>`).
std::vector<int32_t> collect_model_extra_eos(const model::DenseModelSpec& spec, const tok::Tokenizer& tok);

struct ThinkSpecialIds {
  int32_t think_open = -1;
  int32_t think_close = -1;
  int32_t thought_open = -1;
  int32_t thought_close = -1;
  int32_t tool_call_open = -1;
  int32_t tool_call_close = -1;
  int32_t tool_call_pipe_open = -1;   // "<|tool_call|>"
  int32_t tool_call_pipe_close = -1;  // "<|/tool_call|>"
  int32_t tool_call_start = -1;       // "<|tool_call_start|>"
  int32_t tool_call_end = -1;         // "<|tool_call_end|>"

  static ThinkSpecialIds resolve(const tok::Tokenizer& tok) {
    ThinkSpecialIds ids;
    ids.think_open = tok.find_token_id("<think>");
    ids.think_close = tok.find_token_id("</think>");
    ids.thought_open = tok.find_token_id("<thought>");
    ids.thought_close = tok.find_token_id("</thought>");
    ids.tool_call_open = tok.find_token_id("<tool_call>");
    ids.tool_call_close = tok.find_token_id("</tool_call>");
    ids.tool_call_pipe_open = tok.find_token_id("<|tool_call|>");
    ids.tool_call_pipe_close = tok.find_token_id("<|/tool_call|>");
    ids.tool_call_start = tok.find_token_id("<|tool_call_start|>");
    ids.tool_call_end = tok.find_token_id("<|tool_call_end|>");
    return ids;
  }
};

// Streaming `<think>...</think>` and `<thought>...</thought>` tag separator for Qwen3 / DeepSeek-R1 / EXAONE-Deep / Phi-4.
// Holds back only the shortest trailing partial-tag suffix (<= 9 bytes) so tags split across tokens never leak,
// AND intercepts special/control `<think>` / `</think>` token IDs before `StreamDecoder(skip_special=true)` strips them.
class ThinkTagStreamParser {
 public:
  explicit ThinkTagStreamParser(bool start_inside_think = false);

  void push(std::string_view chunk, std::string& reasoning_out, std::string& content_out);
  void push_token(int32_t tok_id, const ThinkSpecialIds& ids, tok::StreamDecoder& dec,
                  std::string& reasoning_out, std::string& content_out);
  void finish(std::string& reasoning_out, std::string& content_out);

 private:
  void append_content(std::string_view sv, std::string& content_out);
  void append_reasoning(std::string_view sv, std::string& reasoning_out);

  bool in_think_ = false;
  std::string close_tag_ = "</think>";
  std::string pending_;
  bool strip_post_think_nl_ = false;
  bool strip_open_think_nl_ = false;
  bool has_emitted_reasoning_ = false;
  bool reasoning_seg_started_ = false;
};

// Streaming string stop-sequence holdback filter:
// Buffers only the shortest trailing suffix that is a proper prefix of any configured `stop` string,
// flushing safe bytes immediately and returning `true` the instant any stop sequence matches.
class StopSequenceFilter {
 public:
  explicit StopSequenceFilter(std::vector<std::string> stops);

  // Appends `chunk`, writes safe non-matching prefix bytes to `emit_out`, and returns `true` if a stop string matched.
  bool push(std::string_view chunk, std::string& emit_out);

  // Flushes any remaining held-back partial prefix when generation ends naturally without hitting a stop string.
  std::string flush();

  bool hit_stop() const { return hit_; }
  const std::string& matched_stop() const { return matched_stop_; }

 private:
  std::vector<std::string> stops_;
  std::string pending_;
  std::string matched_stop_;
  bool hit_ = false;
};

// Exact emitted token ID tracker for `vx_return_token_ids` supporting multi-byte UTF-8 pieces,
// stop-sequence holdback/trimming, reasoning/tool-call channels, and streaming `delta_token_ids`.
struct TokenIdTracker {
  struct TokOff {
    int32_t id = 0;
    size_t byte_off = 0;
    bool direct = false;
  };
  bool enabled = false;
  bool has_stops = false;
  bool stopped = false;
  size_t fed_bytes = 0;
  size_t emitted_bytes = 0;
  std::deque<TokOff> pending_offsets;
  std::vector<int32_t> pending_utf8;
  std::vector<int32_t> acc_ids;

  TokenIdTracker(bool en, bool stops_active) : enabled(en), has_stops(stops_active) {}

  void note_direct_token(int32_t tid) {
    if (!enabled || stopped) return;
    for (int32_t pid : pending_utf8) {
      pending_offsets.push_back(TokOff{pid, emitted_bytes, true});
    }
    pending_utf8.clear();
    pending_offsets.push_back(TokOff{tid, emitted_bytes, true});
  }

  void note_pending_piece_token(int32_t tid) {
    if (!enabled || stopped) return;
    pending_utf8.push_back(tid);
  }

  void note_fed_text_token(int32_t tid, size_t piece_bytes) {
    if (!enabled || stopped) return;
    const size_t off = fed_bytes;
    for (int32_t pid : pending_utf8) {
      pending_offsets.push_back(TokOff{pid, off, false});
    }
    pending_utf8.clear();
    pending_offsets.push_back(TokOff{tid, off, false});
    fed_bytes += piece_bytes;
  }

  void note_flushed_utf8_fed(size_t piece_bytes) {
    if (!enabled || stopped) return;
    const size_t off = fed_bytes;
    for (int32_t pid : pending_utf8) {
      pending_offsets.push_back(TokOff{pid, off, false});
    }
    pending_utf8.clear();
    fed_bytes += piece_bytes;
  }

  void advance_emitted(size_t n_bytes) {
    if (!enabled) return;
    emitted_bytes += n_bytes;
  }

  void mark_stopped() {
    if (!enabled) return;
    stopped = true;
    while (!pending_offsets.empty() && !pending_offsets.back().direct &&
           pending_offsets.back().byte_off >= emitted_bytes) {
      pending_offsets.pop_back();
    }
    pending_utf8.clear();
  }

  std::vector<int32_t> drain_confirmed(bool include_unrouted_tail = false) {
    std::vector<int32_t> out;
    if (!enabled) return out;
    while (!pending_offsets.empty() &&
           (pending_offsets.front().direct ||
            pending_offsets.front().byte_off < emitted_bytes ||
            (!has_stops && !stopped) ||
            (include_unrouted_tail && !stopped))) {
      const int32_t tid = pending_offsets.front().id;
      pending_offsets.pop_front();
      acc_ids.push_back(tid);
      out.push_back(tid);
    }
    if (include_unrouted_tail && !stopped && !pending_utf8.empty()) {
      for (int32_t pid : pending_utf8) {
        acc_ids.push_back(pid);
        out.push_back(pid);
      }
      pending_utf8.clear();
    }
    return out;
  }
};

template <typename LogprobInfoT>
struct TrackedLogprobT {
  LogprobInfoT info;
  int text_offset = 0;
};

// Synchronizes per-token logprobs with `StopSequenceFilter` holdback & multi-byte UTF-8 pieces so:
//   - Non-streaming responses omit logprobs belonging to stripped stop-sequence tokens.
//   - Streaming responses emit token IDs and logprobs in lockstep, including unrouted tail tokens on finish.
template <typename LogprobInfoT>
struct LogprobTrackerT {
  using Item = TrackedLogprobT<LogprobInfoT>;
  struct PendingItem {
    LogprobInfoT info;
    size_t byte_off = 0;
  };
  bool enabled = false;
  bool has_stops = false;
  bool stopped = false;
  size_t fed_bytes = 0;
  size_t emitted_bytes = 0;
  std::deque<PendingItem> pending_content;
  std::deque<Item> direct_ready;
  std::vector<LogprobInfoT> pending_utf8;
  std::vector<Item> acc;

  LogprobTrackerT(bool en, bool stops_active) : enabled(en), has_stops(stops_active) {}

  void note_direct(const LogprobInfoT* lp) {
    if (!enabled || stopped) return;
    for (auto& plp : pending_utf8) {
      direct_ready.push_back(Item{std::move(plp), static_cast<int>(emitted_bytes)});
    }
    pending_utf8.clear();
    if (lp) direct_ready.push_back(Item{*lp, static_cast<int>(emitted_bytes)});
  }

  void note_pending_piece(const LogprobInfoT* lp) {
    if (!enabled || stopped || !lp) return;
    pending_utf8.push_back(*lp);
  }

  void note_fed_text(const LogprobInfoT* lp, size_t piece_bytes) {
    if (!enabled || stopped) return;
    const size_t off = fed_bytes;
    for (auto& plp : pending_utf8) {
      pending_content.push_back(PendingItem{std::move(plp), off});
    }
    pending_utf8.clear();
    if (lp) pending_content.push_back(PendingItem{*lp, off});
    fed_bytes += piece_bytes;
  }

  void note_flushed_utf8_fed(size_t piece_bytes) {
    if (!enabled || stopped) return;
    const size_t off = fed_bytes;
    for (auto& plp : pending_utf8) {
      pending_content.push_back(PendingItem{std::move(plp), off});
    }
    pending_utf8.clear();
    fed_bytes += piece_bytes;
  }

  void advance_emitted(size_t n_bytes) {
    if (!enabled) return;
    emitted_bytes += n_bytes;
  }

  void mark_stopped() {
    if (!enabled) return;
    stopped = true;
    while (!pending_content.empty() && pending_content.back().byte_off >= emitted_bytes) {
      pending_content.pop_back();
    }
    pending_utf8.clear();
  }

  std::vector<Item> drain_direct() {
    std::vector<Item> out;
    if (!enabled) return out;
    while (!direct_ready.empty()) {
      out.push_back(direct_ready.front());
      acc.push_back(std::move(direct_ready.front()));
      direct_ready.pop_front();
    }
    return out;
  }

  std::vector<Item> drain_confirmed_content() {
    std::vector<Item> out;
    if (!enabled) return out;
    while (!pending_content.empty() &&
           (pending_content.front().byte_off < emitted_bytes || (!has_stops && !stopped))) {
      Item item{std::move(pending_content.front().info),
                static_cast<int>(pending_content.front().byte_off)};
      pending_content.pop_front();
      acc.push_back(item);
      out.push_back(std::move(item));
    }
    return out;
  }

  std::vector<Item> drain_unrouted_tail() {
    std::vector<Item> out;
    if (!enabled) return out;
    auto d = drain_direct();
    out.insert(out.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
    if (!stopped) {
      while (!pending_content.empty()) {
        Item item{std::move(pending_content.front().info),
                  static_cast<int>(pending_content.front().byte_off)};
        pending_content.pop_front();
        acc.push_back(item);
        out.push_back(std::move(item));
      }
      for (auto& plp : pending_utf8) {
        Item item{std::move(plp), static_cast<int>(emitted_bytes)};
        acc.push_back(item);
        out.push_back(std::move(item));
      }
      pending_utf8.clear();
    }
    return out;
  }
};

struct ModelCatalogInfo {
  std::string id;
  std::string path;
  std::string drafter_path;
  std::string vision_path;
  uint64_t size_bytes = 0;
  std::string quantization;
  std::string family;
  int n_layer = 0;
  int n_embd = 0;
  int context_length = 0;
  bool loaded = false;
};

// Bounded per-request byte queue decoupling GPU scheduler token callbacks from blocking socket ::send().
// Producer (GPU worker thread) NEVER blocks on network I/O: push() briefly locks and fails fast
// (cancelling ONLY this request) if queued bytes exceed `max_queued_bytes` or the client disconnected.
class BoundedStreamQueue {
 public:
  static constexpr size_t kDefaultMaxQueuedBytes = 4u * 1024u * 1024u;

  enum class PopStatus : uint8_t { Chunk = 0, Timeout = 1, Closed = 2, Cancelled = 3 };

  explicit BoundedStreamQueue(size_t max_queued_bytes = kDefaultMaxQueuedBytes)
      : max_queued_bytes_(max_queued_bytes > 0 ? max_queued_bytes : kDefaultMaxQueuedBytes) {}

  bool push(std::string chunk) {
    if (chunk.empty()) return !cancelled_.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_ || cancelled_.load(std::memory_order_relaxed)) return false;
    if (queued_bytes_ + chunk.size() > max_queued_bytes_) {
      overflowed_.store(true, std::memory_order_release);
      cancelled_.store(true, std::memory_order_release);
      cv_.notify_all();
      return false;
    }
    queued_bytes_ += chunk.size();
    chunks_.push_back(std::move(chunk));
    cv_.notify_one();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  void cancel() {
    cancelled_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      chunks_.clear();
      queued_bytes_ = 0;
    }
    cv_.notify_all();
  }

  bool is_cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }
  bool overflowed() const noexcept { return overflowed_.load(std::memory_order_acquire); }
  size_t queued_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return queued_bytes_;
  }

  PopStatus pop_wait_for(int timeout_ms, std::string& out) {
    std::unique_lock<std::mutex> lk(mu_);
    auto pred = [&]() {
      return !chunks_.empty() || closed_ || cancelled_.load(std::memory_order_acquire);
    };
    if (!pred()) {
      cv_.wait_for(lk, std::chrono::milliseconds(std::max(1, timeout_ms)), pred);
    }
    if (cancelled_.load(std::memory_order_acquire)) return PopStatus::Cancelled;
    if (!chunks_.empty()) {
      out = std::move(chunks_.front());
      chunks_.pop_front();
      queued_bytes_ -= out.size();
      return PopStatus::Chunk;
    }
    if (closed_) return PopStatus::Closed;
    return PopStatus::Timeout;
  }

  bool try_pop(std::string& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cancelled_.load(std::memory_order_acquire) || chunks_.empty()) return false;
    out = std::move(chunks_.front());
    chunks_.pop_front();
    queued_bytes_ -= out.size();
    return true;
  }

 private:
  size_t max_queued_bytes_ = kDefaultMaxQueuedBytes;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> chunks_;
  size_t queued_bytes_ = 0;
  bool closed_ = false;
  std::atomic<bool> cancelled_{false};
  std::atomic<bool> overflowed_{false};
};

#if defined(AXD_HAVE_CUDA)

class ResponseStateStore;
struct CanonicalChatRequest;
struct CanonicalChatResult;

// Expands each single `vision_spec.image_token_id` (`<|patch|>`) placeholder in `raw_prompt_ids` into
// `[image_start_token_id, N_merged x image_token_id, image_end_token_id]` and emits matching `MultimodalEmbedSpan`s.
void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<vision::VisionEncodeResult>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

void expand_vision_placeholders(std::span<const int32_t> raw_prompt_ids,
                                const std::vector<std::shared_ptr<const vision::VisionEncodeResult>>& encoded_images,
                                const vision::VisionSpec& vspec,
                                std::vector<int32_t>& expanded_ids_out,
                                std::vector<engine::MultimodalEmbedSpan>& mm_spans_out);

struct ServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8080;
  std::string model_id = "cudaxceed-dense";
  int default_spec_window = 16;
  int max_context = 4096;
  int prefill_chunk_size = 0;          // 0 = auto (target.max_batch_tokens()); >0 = explicit chunk cap
  int default_max_tokens = 0;          // 0 = auto (min(4096, max_context/2))
  float default_relax_r = 0.0f;        // Default 100% strict lossless serving
  float default_relax_r_prose = 0.0f;  // Default 100% strict lossless serving
  std::string api_key;
  bool allow_unauthenticated = false;  // explicit opt-in to bind non-loopback host without --api-key
  std::string cors_origin = "";        // opt-in CORS Access-Control-Allow-Origin (empty by default per SECURITY.md)
  size_t max_http_body_bytes = 64u << 20;  // maximum HTTP request body size in bytes (default 64 MiB)
  size_t max_pending_jobs = 0;         // 0 = auto max(1024, max_slots * 16)
  std::string reasoning_replay = "auto";  // VoltaXceed-Dense#10: auto|all|last-turn|none
  bool allow_local_images = false;     // Security default: disable server-side local file reads unless opted in
  bool allow_remote_images = false;    // Security default: disable remote HTTP(S) image fetching unless opted in
  bool router_mode = false;            // Multi-model --models-dir router mode (/v1/models/load & /unload)
  int models_max = 1;

  int resolve_default_max_tokens(int active_ctx) const {
    if (default_max_tokens > 0) return std::min(default_max_tokens, std::max(64, active_ctx));
    return std::clamp(active_ctx / 2, 256, 4096);
  }
};

struct LoadedModelRuntime {
  std::string model_id;
  std::string model_path;
  std::string quant_tag;
  std::string family;
  uint64_t size_bytes = 0;
  uint64_t vram_bytes = 0;
  int max_context = 4096;
  int default_spec_window = 0;  // 0 = inherit ServerConfig::default_spec_window
  int auto_verify_rows = 0;     // > 0: --spec-m was automatic, active requests share this many rows per step

  // Owned engine objects (populated by async/router loaders).
  // Declaration order ensures reverse destruction frees vision -> dflash -> companion -> target -> tokenizer cleanly!
  std::unique_ptr<tok::Tokenizer> tokenizer;
  std::unique_ptr<engine::HybridDenseEngine> target;
  std::unique_ptr<engine::HybridDenseEngine> companion_drafter;
  std::unique_ptr<spec::DFlashDrafter> dflash_drafter;
  std::unique_ptr<vision::VisionEncoder> vision_encoder;

  // Raw accessors (populated from owned unique_ptrs OR non-owning synchronous constructor)
  engine::HybridDenseEngine* target_ptr = nullptr;
  engine::HybridDenseEngine* companion_ptr = nullptr;
  spec::DFlashDrafter* dflash_ptr = nullptr;
  vision::VisionEncoder* vision_ptr = nullptr;
  const tok::Tokenizer* tok_ptr = nullptr;

  void sync_raw_ptrs() {
    if (target) target_ptr = target.get();
    if (companion_drafter) companion_ptr = companion_drafter.get();
    if (dflash_drafter) dflash_ptr = dflash_drafter.get();
    if (vision_encoder) vision_ptr = vision_encoder.get();
    if (tokenizer) tok_ptr = tokenizer.get();
  }
};

using RouterModelLoader =
    std::function<std::unique_ptr<LoadedModelRuntime>(const std::string& model_id, std::string& err_out)>;

class OpenAIServer {
 public:
  // Classic synchronous constructor (backwards-compatible)
  OpenAIServer(engine::HybridDenseEngine& target,
               engine::HybridDenseEngine* companion_drafter,
               spec::DFlashDrafter* dflash_drafter,
               const tok::Tokenizer& tokenizer,
               ServerConfig cfg,
               vision::VisionEncoder* vision_encoder = nullptr);

  // Async startup / Router Mode constructor (bind socket immediately, install runtime later)
  explicit OpenAIServer(ServerConfig cfg);
  ~OpenAIServer();

  OpenAIServer(const OpenAIServer&) = delete;
  OpenAIServer& operator=(const OpenAIServer&) = delete;

    // Early TCP bind so `/health` immediately serves `503 {"status":"loading"}` while weights load.
  bool bind_listening_socket();
  void set_loading_state(bool loading, std::string pending_model = {}, std::string load_error = {});
  // Runs initial startup loading serialized under `swap_mu_` so Router Mode requests never overlap GPU load.
  bool load_initial_runtime(const std::string& model_id,
                            std::function<std::unique_ptr<LoadedModelRuntime>()> loader,
                            std::string& err_out);
  void install_runtime(std::unique_ptr<LoadedModelRuntime> rt);
  void unload_runtime();
  void set_model_catalog(std::vector<ModelCatalogInfo> catalog);
  void set_model_loader(RouterModelLoader loader);
  std::string active_model_id() const;

  // Binds listening TCP socket (if not already bound) and serves HTTP/1.1 Keep-Alive + SSE requests until stopped.
  void serve_forever();
  void request_stop();

 private:
  struct ActiveRuntime {
    // Declared FIRST so `scheduler` is destroyed BEFORE `owned` engines/tokenizer!
    std::unique_ptr<LoadedModelRuntime> owned;
    std::unique_ptr<spec::ContinuousBatchScheduler> scheduler;
    std::vector<int32_t> extra_eos_ids;
    std::vector<int32_t> all_end_toks;
    int32_t start_tok_id = -1;
    int32_t thought_end_tok_id = -1;
    int32_t content_start_tok_id = -1;
    Gemma4ControlTokens gemma4_ctrl;
    ThinkSpecialIds think_ids;
    std::mutex trie_mu;
    std::shared_ptr<const spec::VocabByteTrie> vocab_trie;
    std::mutex vision_mu;
    std::vector<uint64_t> cached_img_hashes;
    std::vector<std::shared_ptr<const vision::VisionEncodeResult>> cached_img_results;

    engine::HybridDenseEngine& target() const { return *owned->target_ptr; }
    engine::HybridDenseEngine* companion() const { return owned->companion_ptr; }
    spec::DFlashDrafter* dflash() const { return owned->dflash_ptr; }
    vision::VisionEncoder* vision() const { return owned->vision_ptr; }
    const tok::Tokenizer& tok() const { return *owned->tok_ptr; }
    const std::string& model_id() const { return owned->model_id; }
    int max_context() const { return owned->max_context; }
  };

  std::unique_ptr<ActiveRuntime> build_active_runtime(std::unique_ptr<LoadedModelRuntime> rt);
  bool catalog_contains(const std::string& model_id) const;
  bool acquire_model_runtime(const std::string& requested_model,
                             std::shared_lock<std::shared_mutex>& rlk_out,
                             std::string& err_out,
                             int& http_status_out);
  std::string cors_headers_block() const;
  bool send_http_response_impl(uintptr_t sock_handle, int status_code, std::string_view status_text,
                               std::string_view content_type, std::string_view body,
                               bool head_only, bool keep_alive,
                               std::string_view extra_headers = "") const;
  bool send_json_error_impl(uintptr_t sock_handle, int status_code, std::string_view status_text,
                            std::string_view message, bool keep_alive,
                            std::string_view err_type = "invalid_request_error",
                            std::string_view err_code = "",
                            std::string_view extra_headers = "") const;

  void handle_client(uintptr_t sock_handle);
  bool handle_chat_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_text_completions(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_anthropic_messages(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_anthropic_count_tokens(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_openai_responses_create(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_openai_responses_get(uintptr_t sock_handle, const std::string& resp_id, bool head_only, bool keep_alive);
  bool handle_openai_responses_delete(uintptr_t sock_handle, const std::string& resp_id, bool keep_alive);
  bool handle_ollama_chat(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_ollama_generate(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_ollama_embed(uintptr_t sock_handle, const std::string& body_str, bool legacy_embeddings, bool keep_alive);
  bool handle_ollama_show(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_models_load(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_models_unload(uintptr_t sock_handle, bool keep_alive);
  bool handle_props(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_tokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_detokenize(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);
  bool handle_slots(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_metrics(uintptr_t sock_handle, bool head_only, bool keep_alive);
  bool handle_embeddings(uintptr_t sock_handle, const std::string& body_str, bool keep_alive);

  struct PreparedCanonicalPrompt;
  bool prepare_canonical_prompt(ActiveRuntime& rt,
                                const CanonicalChatRequest& creq,
                                PreparedCanonicalPrompt& out,
                                std::string& err_out);

  bool run_canonical_chat(ActiveRuntime& rt,
                          uintptr_t sock_handle,
                          const CanonicalChatRequest& creq,
                          const std::function<bool(std::string_view content_delta, std::string_view reasoning_delta)>& on_delta,
                          CanonicalChatResult& out_res,
                          std::string& err_out,
                          const std::function<bool(const ToolCall&)>& on_tool_call = {},
                          int* http_status_out = nullptr,
                          const PreparedCanonicalPrompt* preprepared = nullptr,
                          const std::function<void(int prompt_tokens, int reused_prefix_tokens)>& on_admit = {},
                          const std::function<bool()>& on_idle_tick = {},
                          std::string* err_code_out = nullptr,
                          BoundedStreamQueue* stream_q = nullptr);

  ServerConfig cfg_;
  mutable std::shared_mutex runtime_mu_;
  std::unique_ptr<ActiveRuntime> active_rt_;
  std::mutex swap_mu_;
  RouterModelLoader model_loader_;

  mutable std::mutex catalog_mu_;
  std::vector<ModelCatalogInfo> catalog_;
  std::atomic<bool> loading_{false};
  std::string pending_model_;
  std::string load_error_;

  std::unique_ptr<ResponseStateStore> response_store_;
  std::atomic<uint64_t> req_seq_{0};

  std::atomic<bool> stop_requested_{false};
  std::atomic<uintptr_t> listen_sock_{~static_cast<uintptr_t>(0)};
  std::atomic<int> active_clients_{0};
  std::mutex clients_mu_;
  std::condition_variable clients_cv_;
};

#endif  // AXD_HAVE_CUDA

}  // namespace axd::server
