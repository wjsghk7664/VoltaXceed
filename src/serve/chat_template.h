#pragma once
// S6 chat template: the GGUF's Jinja template (tokenizer.chat_template) rendered with minja (google/minja as vendored
// by llama.cpp, MIT, third_party/minja). Thinking on / off and the other template switches go in as template variables
// (enable_thinking, reasoning_effort, preserve_thinking: the Qwen3.8 template's names). No polyfills: the template
// handles system, tools, tool calls and tool responses itself.
#include <memory>
#include <string>

#include <nlohmann/json_fwd.hpp>

namespace minja {
class chat_template;
}

namespace vx::serve {

class ChatTemplate {
 public:
  ChatTemplate(const std::string& source, const std::string& bos_text, const std::string& eos_text);
  ~ChatTemplate();
  ChatTemplate(const ChatTemplate&) = delete;
  ChatTemplate& operator=(const ChatTemplate&) = delete;

  // messages / tools: OpenAI shapes (tools may be null). kwargs: extra template variables. Throws on template errors.
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, bool add_generation_prompt,
                     const nlohmann::ordered_json& kwargs, bool continue_final_message = false) const;
  const std::string& source() const;

 private:
  std::unique_ptr<minja::chat_template> t_;
};

}  // namespace vx::serve
