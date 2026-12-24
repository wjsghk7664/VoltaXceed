#include "serve/chat_template.h"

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

}  // namespace vx::serve
