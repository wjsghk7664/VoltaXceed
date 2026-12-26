#pragma once
// Protocol Adapters for CUDAXceed Dense OpenAIServer:
//   1. Anthropic Messages API (/v1/messages, /v1/messages/count_tokens, SSE)
//   2. OpenAI Responses API (/v1/responses, GET/DELETE /v1/responses/{id}, previous_response_id LRU, SSE)
//   3. Ollama Compatibility API (/api/version, /api/tags, /api/ps, /api/show, /api/chat, /api/generate)

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "server/openai_server.h"

namespace axd::server {

struct CanonicalChatRequest {
  std::string model;
  std::vector<ChatMessage> messages;
  std::vector<ToolDef> tools;
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string forced_tool_name;
  bool parallel_tool_calls = true;
  std::string json_schema_str;
  std::vector<std::string> stop_sequences;
  bool stream = false;
  bool raw_prompt = false;
  std::string raw_prompt_text;
  bool has_temperature = false;
  float temperature = 0.7f;
  bool has_top_p = false;
  float top_p = 0.95f;
  bool has_top_k = false;
  int top_k = 40;
  bool has_min_p = false;
  float min_p = 0.05f;
  bool has_repeat_penalty = false;
  float repeat_penalty = 1.0f;
  bool has_presence_penalty = false;
  float presence_penalty = 0.0f;
  bool has_frequency_penalty = false;
  float frequency_penalty = 0.0f;
  bool has_max_tokens = false;
  int max_tokens = 2048;
  bool has_seed = false;
  uint64_t seed = 0;
  bool has_enable_thinking = false;
  bool enable_thinking = true;
  int max_think_tokens = 0;  // 0 = unlimited; >0 enforces Anthropic thinking.budget_tokens
  std::string reasoning_effort;  // empty = auto (matches Dense /v1/chat/completions default)
  std::string previous_response_id;
  std::string metadata_json;  // optional JSON object string from Responses API `metadata`
  bool store_response = true;
};

struct CanonicalChatResult {
  std::string content;
  std::string reasoning;
  std::vector<ToolCall> tool_calls;
  std::string finish_reason = "stop";  // "stop", "length", "tool_calls"
  bool hit_max_tokens = false;         // Preserved even when tool_calls is non-empty!
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int reasoning_tokens = 0;
  int reused_prefix_tokens = 0;
  std::string matched_stop;
  int64_t total_duration_ns = 0;
  int64_t prompt_eval_duration_ns = 0;
  int64_t eval_duration_ns = 0;
};

// Bounded thread-safe LRU store for OpenAI Responses API `previous_response_id` + GET/DELETE.
struct StoredResponse {
  std::string id;
  std::string model;
  int64_t created_at = 0;
  std::string response_json;
  std::vector<ChatMessage> history;
};

class ResponseStateStore {
 public:
  explicit ResponseStateStore(size_t max_entries = 256);
  void put(StoredResponse rec);
  std::optional<StoredResponse> get(std::string_view id) const;
  bool erase(std::string_view id);
  size_t size() const;

 private:
  size_t max_entries_ = 256;
  mutable std::mutex mu_;
  std::unordered_map<std::string, StoredResponse> map_;
  std::deque<std::string> order_;
};

// ---- 1. Anthropic Messages API ----
bool parse_anthropic_messages_request(const JsonValue& body,
                                      CanonicalChatRequest& out,
                                      std::string& err_out,
                                      bool require_max_tokens = true);
struct AnthropicUsageSplit {
  int input_tokens = 0;
  int output_tokens = 0;
  int cache_creation_input_tokens = 0;
  int cache_read_input_tokens = 0;
};
AnthropicUsageSplit split_anthropic_usage(int prompt_tokens, int reused_prefix_tokens, int completion_tokens);

std::string make_anthropic_thinking_signature(std::string_view msg_id, int block_idx, std::string_view thinking);
std::string format_anthropic_messages_response(const std::string& msg_id,
                                               const std::string& model,
                                               const CanonicalChatResult& res);
std::string format_anthropic_error(std::string_view err_type, std::string_view message);
std::string format_anthropic_sse_event(std::string_view event_name, std::string_view json_data);

// ---- 2. OpenAI Responses API ----
bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore* store,
                                    CanonicalChatRequest& out,
                                    std::string& err_out);
std::string format_openai_responses_object(const std::string& resp_id,
                                           const std::string& model,
                                           int64_t created_at,
                                           const CanonicalChatResult& res,
                                           std::string_view status_override = "",
                                           std::string_view previous_response_id = "",
                                           std::string_view metadata_json = "",
                                           bool allow_empty_output = false);
std::string format_openai_responses_sse_event(std::string_view event_name, std::string_view json_data);

// Stateful SSE event builder for OpenAI Responses API (`/v1/responses`, `stream: true`).
// Tracks per-output-item ID & segment buffers across interleaved `Text A -> Tool call -> Text B`,
// guarantees matching `output_index` / `item_id`s in final `response.output`, and emits
// `event: response.incomplete` with `incomplete_details` when truncated (`finish_reason == "length"`).
class ResponsesSseFormatter {
 public:
  ResponsesSseFormatter(std::string resp_id,
                        std::string model,
                        int64_t created_at,
                        std::string previous_response_id = "",
                        std::string metadata_json = "");

  std::string emit_created();
  std::string emit_reasoning_delta(std::string_view delta);
  std::string emit_text_delta(std::string_view delta);
  std::string emit_tool_call(const ToolCall& tc);
  // Closes any still-open output item (marking it `"incomplete"` when truncated) and returns its SSE events
  // along with the exact final response JSON matching every emitted `output_index` and `item_id` 1:1.
  std::string close_open_items_for_completion(const CanonicalChatResult& res);
  std::string build_final_response_json(const CanonicalChatResult& res) const;
  std::string emit_completed(const CanonicalChatResult& res, std::string_view prebuilt_response_json = "");

 private:
  enum class ItemKind : uint8_t { Reasoning = 0, Message = 1, FunctionCall = 2 };
  struct CompletedItem {
    ItemKind kind = ItemKind::Message;
    int output_index = 0;
    std::string id;
    std::string status = "completed";
    std::string text;      // reasoning summary or message output_text
    std::string call_id;
    std::string name;
    std::string arguments;
  };

  std::string close_reasoning_if_open(std::string_view final_status = "completed");
  std::string close_text_if_open(std::string_view final_status = "completed");

  std::string resp_id_;
  std::string model_;
  int64_t created_at_ = 0;
  std::string previous_response_id_;
  std::string metadata_json_;
  int next_output_idx_ = 0;
  int next_reasoning_seq_ = 0;
  int next_message_seq_ = 0;
  int next_tool_call_idx_ = 0;
  int reasoning_out_idx_ = -1;
  int message_out_idx_ = -1;
  std::string cur_reasoning_id_;
  std::string cur_message_id_;
  std::string reasoning_acc_;
  std::string text_acc_;
  std::string total_text_acc_;
  std::vector<CompletedItem> completed_items_;
  bool created_emitted_ = false;
};

// ---- 3. Ollama Compatibility API ----
bool parse_ollama_chat_request(const JsonValue& body,
                               CanonicalChatRequest& out,
                               std::string& err_out);
bool parse_ollama_generate_request(const JsonValue& body,
                                   CanonicalChatRequest& out,
                                   std::string& err_out);
std::string format_ollama_version();
std::string format_ollama_tags(const std::vector<ModelCatalogInfo>& catalog,
                               const std::string& active_model_id,
                               uint64_t active_size_bytes,
                               const std::string& active_quant,
                               const std::string& active_family);
std::string format_ollama_ps(const std::string& active_model_id,
                             bool loaded,
                             uint64_t vram_bytes,
                             int context_length,
                             const std::string& quant,
                             const std::string& family);
std::string format_ollama_show(const std::string& model_id,
                               const std::string& family,
                               const std::string& quant,
                               int n_layer,
                               int n_embd,
                               int context_length,
                               bool has_vision);
std::string format_ollama_chat_response(const std::string& model,
                                        const CanonicalChatResult& res);
std::string format_ollama_generate_response(const std::string& model,
                                            const CanonicalChatResult& res);
std::string format_ollama_chat_tool_calls_chunk(const std::string& model,
                                                const std::vector<ToolCall>& tool_calls);
std::string format_ollama_chat_stream_chunk(const std::string& model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            bool done,
                                            const CanonicalChatResult* final_res = nullptr,
                                            bool include_tool_calls = true);
std::string format_ollama_generate_stream_chunk(const std::string& model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatResult* final_res = nullptr);

// Shared inline MuseOutputStreamParser -> canonical delta + tool-call dispatcher used by
// `OpenAIServer::run_canonical_chat()` (and directly host-tested) so tool calls stream inline at
// the exact point they occur (`Text A -> Tool -> Text B`, NEVER coalesced `Text AB -> Tool`)!
bool dispatch_muse_chunk_inline(
    MuseParsedChunk& ch,
    StopSequenceFilter& stop_filter,
    bool parallel_tool_calls,
    CanonicalChatResult& out_res,
    const std::function<bool(std::string_view content_delta, std::string_view reasoning_delta)>& emit_pair,
    const std::function<bool(const ToolCall&)>& emit_tool_call,
    bool is_final_flush = false,
    bool* stopped_on_single_tool_out = nullptr);

inline bool reached_generation_limit(int generated_tokens, int max_new_tokens,
                                     bool hit_stop_token, bool hit_stop_sequence,
                                     bool stopped_on_single_tool, bool stopped_by_callback) {
  const bool clean_stop = hit_stop_token || hit_stop_sequence || stopped_on_single_tool;
  return !clean_stop && (!stopped_by_callback || (max_new_tokens > 0 && generated_tokens >= max_new_tokens));
}

// Derives canonical `hit_max_tokens` and `finish_reason`, distinguishing genuine token/context
// limit exhaustion from clean EOS, stop-sequence, and single-tool (`parallel_tool_calls=false`) stops!
void finalize_canonical_stop_reason(CanonicalChatResult& out_res,
                                    int generated_tokens,
                                    int max_new_tokens,
                                    bool hit_stop_token,
                                    bool hit_stop_sequence,
                                    bool stopped_on_single_tool,
                                    bool stopped_by_callback);

std::string iso8601_utc_now();

}  // namespace axd::server
