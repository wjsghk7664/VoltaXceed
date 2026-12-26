#include "serve/chat_template.h"

#include <string>
#include <string_view>

#include <nlohmann/json.hpp>
// minja (MIT, Copyright 2024 Google LLC) - third_party/minja, from llama.cpp's vendor/minja (via MoE-SpAc 77bb9cf1)
#include <minja/chat-template.hpp>

namespace vx::serve {
namespace {

// Rewrite Python `'prefix{}suffix'.format(expr)` string literals (used by official Hy4.1-flash chat_template.jinja)
// into standard Jinja2 `('prefix' ~ (expr) ~ 'suffix')` concatenation supported by minja.
std::string rewrite_py_str_format(const std::string& src) {
  if (src.find(".format(") == std::string::npos) return src;
  std::string out;
  out.reserve(src.size() + 128);
  size_t i = 0;
  const size_t n = src.size();
  while (i < n) {
    const char q = src[i];
    if (q == '\'' || q == '"') {
      size_t j = i + 1;
      while (j < n && src[j] != q) {
        if (src[j] == '\\' && j + 1 < n) ++j;
        ++j;
      }
      if (j < n && j + 8 < n && src.compare(j + 1, 8, ".format(") == 0) {
        const size_t arg_start = j + 9;
        int depth = 1;
        size_t k = arg_start;
        while (k < n && depth > 0) {
          if (src[k] == '(') ++depth;
          else if (src[k] == ')') --depth;
          ++k;
        }
        if (depth == 0) {
          const std::string lit = src.substr(i + 1, j - i - 1);
          const std::string arg = src.substr(arg_start, k - 1 - arg_start);
          const size_t ph = lit.find("{}");
          if (ph != std::string::npos && lit.find("{}", ph + 2) == std::string::npos &&
              arg.find(',') == std::string::npos) {
            out += '(';
            out += q;
            out.append(lit, 0, ph);
            out += q;
            out += " ~ (";
            out += arg;
            out += ") ~ ";
            out += q;
            out.append(lit, ph + 2, std::string::npos);
            out += q;
            out += ')';
            i = k;
            continue;
          }
        }
      }
    }
    out.push_back(src[i++]);
  }
  return out;
}

}  // namespace

ChatTemplate::ChatTemplate(const std::string& source, const std::string& bos_text, const std::string& eos_text)
    : t_(std::make_unique<minja::chat_template>(rewrite_py_str_format(source), bos_text, eos_text)) {}

ChatTemplate::~ChatTemplate() = default;

std::string ChatTemplate::render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, bool add_generation_prompt,
                                 const nlohmann::ordered_json& kwargs, bool continue_final_message) const {
  minja::chat_template_inputs in;
  in.messages = messages;
  in.tools = tools;
  in.add_generation_prompt = continue_final_message ? false : add_generation_prompt;
  in.extra_context = kwargs.is_object() ? kwargs : nlohmann::ordered_json::object();
  if (continue_final_message && !in.extra_context.contains("continue_final_message")) {
    in.extra_context["continue_final_message"] = true;
  }
  minja::chat_template_options o;
  o.apply_polyfills = false;
  std::string out = t_->apply(in, o);
  if (continue_final_message && !out.empty()) {
    size_t end = out.size();
    while (end > 0 && (out[end - 1] == '\n' || out[end - 1] == '\r')) --end;
    auto try_strip = [&](std::string_view marker) -> bool {
      if (marker.empty() || end < marker.size()) return false;
      if (out.compare(end - marker.size(), marker.size(), marker) == 0) {
        out.erase(end - marker.size());
        return true;
      }
      return false;
    };
    if (!try_strip(t_->eos_token())) {
      static constexpr std::string_view kTurnEnds[] = {
          "<|im_end|>",
          "<|eot_id|>",
          "<|eot|>",
          "<|eom|>",
          "<turn|>",
          "<end_of_turn>",
          "</s>",
          "<|end|>",
          "[|endofturn|]",
          "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
          "<\xEF\xBD\x9C" "hy_place\xE2\x96\x81" "holder\xE2\x96\x81" "no\xE2\x96\x81" "2\xEF\xBD\x9C>",
          "<\xEF\xBD\x9C" "hy_end:opensource\xEF\xBD\x9C>",
      };
      for (std::string_view m : kTurnEnds) {
        if (try_strip(m)) break;
      }
    }
  }
  return out;
}

const std::string& ChatTemplate::source() const { return t_->source(); }

}  // namespace vx::serve
