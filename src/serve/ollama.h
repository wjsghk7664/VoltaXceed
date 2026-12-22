#pragma once
// Ollama-compatible HTTP endpoints implemented as a translation layer over serve::Api:
//   POST /api/chat     : messages / tools / format / options / think -> an OpenAI chat body; replies as NDJSON lines
//                        {"message": {"role", "content", "thinking"?, "tool_calls"?}, "done": false} and a final line with
//                        done_reason, prompt_eval_count, eval_count and the durations in nanoseconds
//   POST /api/generate : prompt (+ system; raw = no template) -> "response" lines
//   GET  /api/tags, /api/version, POST /api/show
// Streaming is Ollama's default (stream absent = true).
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "serve/openai.h"

namespace vx::serve {

struct OllamaResult {
  HttpReply reply;                                  // non-streaming reply, or an error
  std::shared_ptr<EventQueue> stream;               // OpenAI SSE payloads of the underlying request
  std::function<std::string(const std::string&)> line;  // OpenAI payload -> one NDJSON line ("" = skip), streaming only
};

OllamaResult ollama_chat(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed = {});
OllamaResult ollama_generate(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed = {});
HttpReply ollama_embed(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed = {});
HttpReply ollama_embeddings(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed = {});
HttpReply ollama_tags(const std::string& model_id, const ModelMeta& meta = {});
HttpReply ollama_tags_multi(const std::vector<std::pair<std::string, ModelMeta>>& models);
HttpReply ollama_version();
HttpReply ollama_show(const std::string& model_id, const ModelMeta& meta = {}, bool vision = false);
HttpReply ollama_ps(const std::string& model_id, bool sleeping, const ModelMeta& meta = {});

}  // namespace vx::serve
