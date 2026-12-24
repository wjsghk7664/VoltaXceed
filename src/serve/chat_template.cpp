#include "serve/chat_template.h"

#include <optional>

#include <nlohmann/json.hpp>
// minja (MIT, Copyright 2024 Google LLC) - third_party/minja, from llama.cpp's vendor/minja (via MoE-SpAc 77bb9cf1)
#include <minja/chat-template.hpp>

namespace vx::serve {

ChatTemplate::ChatTemplate(const std::string& source, const std::string& bos_text, const std::string& eos_text)
    : t_(std::make_unique<minja::chat_template>(source, bos_text, eos_text)) {}

ChatTemplate::~ChatTemplate() = default;

std::string ChatTemplate::render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, bool add_generation_prompt,
                                 const nlohmann::ordered_json& kwargs) const {
  minja::chat_template_inputs in;
  in.messages = messages;
  in.tools = tools;
  in.add_generation_prompt = add_generation_prompt;
  in.extra_context = kwargs.is_object() ? kwargs : nlohmann::ordered_json::object();
  minja::chat_template_options o;
  o.apply_polyfills = false;
  return t_->apply(in, o);
}

const std::string& ChatTemplate::source() const { return t_->source(); }

void sync_chat_template_thinking_kwargs(nlohmann::ordered_json& kw, const ChatTemplate* tmpl) {
  if (!kw.is_object()) return;
  std::optional<bool> resolved_et;
  if (kw.contains("thinking_mode") && kw["thinking_mode"].is_string()) {
    resolved_et = (kw["thinking_mode"].get<std::string>() == "thinking");
  } else if (kw.contains("thinking") && kw["thinking"].is_boolean()) {
    resolved_et = kw["thinking"].get<bool>();
  } else if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
    resolved_et = kw["enable_thinking"].get<bool>();
  }
  if (!resolved_et.has_value()) return;
  if (!kw.contains("enable_thinking") || kw["enable_thinking"].is_null()) {
    kw["enable_thinking"] = *resolved_et;
  }
  if (!tmpl) return;
  const std::string& src = tmpl->source();
  if ((!kw.contains("thinking_mode") || kw["thinking_mode"].is_null()) &&
      src.find("thinking_mode") != std::string::npos) {
    kw["thinking_mode"] = *resolved_et ? "thinking" : "chat";
  }
  if ((!kw.contains("thinking") || kw["thinking"].is_null()) &&
      (src.find("thinking is defined") != std::string::npos ||
       src.find("not thinking") != std::string::npos ||
       src.find("if thinking") != std::string::npos)) {
    kw["thinking"] = *resolved_et;
  }
  if ((!kw.contains("reasoning_effort") || kw["reasoning_effort"].is_null()) &&
      !*resolved_et &&
      src.find("reasoning_effort") != std::string::npos) {
    // Qwen4 templates validate `reasoning_effort in ('xhigh', 'high', 'low', 'off')` and reject "none",
    // whereas Mistral v15 / Harmony templates accept "none" (or pass `reasoning_effort` verbatim).
    const bool has_off_lit =
        src.find("'off'") != std::string::npos || src.find("\"off\"") != std::string::npos;
    const bool has_none_lit =
        src.find("'none'") != std::string::npos || src.find("\"none\"") != std::string::npos;
    kw["reasoning_effort"] = (has_off_lit && !has_none_lit) ? "off" : "none";
  }
}

}  // namespace vx::serve
