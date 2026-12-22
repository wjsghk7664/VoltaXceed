#include "serve/ollama.h"

#include <chrono>
#include <ctime>
#include <format>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace vx::serve {

using json = nlohmann::ordered_json;

namespace {

json parse_json_bounded(std::string_view s, int max_depth = 64) {
  check_json_nesting_depth(s, max_depth);
  return json::parse(s.begin(), s.end());
}

std::string dumps(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

std::string now_iso() {
  const auto t = std::chrono::system_clock::now();
  const std::time_t s = std::chrono::system_clock::to_time_t(t);
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &s);
#else
  gmtime_r(&s, &tm);
#endif
  char b[32];
  std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S", &tm);
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count() % 1000000;
  return std::format("{}.{:06d}Z", b, us);
}

HttpReply err(int status, const std::string& m) { return HttpReply{status, "application/json", dumps(json{{"error", m}})}; }

bool bool_opt(const json& j, const char* key, bool dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_boolean()) throw std::runtime_error(std::format("{} must be a boolean", key));
  return j[key].get<bool>();
}

void validate_ollama_tools(const json& j) {
  if (!j.contains("tools") || j["tools"].is_null()) return;
  const json& ts = j["tools"];
  if (!ts.is_array()) throw std::runtime_error("tools must be an array");
  for (const auto& t : ts) {
    if (!t.is_object()) throw std::runtime_error("each entry in tools must be an object");
    if (!t.contains("type") || !t["type"].is_string() || t["type"].get<std::string>() != "function")
      throw std::runtime_error("each tool must have type == \"function\"");
    if (!t.contains("function") || !t["function"].is_object())
      throw std::runtime_error("each tool must contain a function object");
    const json& fn = t["function"];
    if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
      throw std::runtime_error("tool function.name must be a non-empty string");
    if (fn.contains("description") && !fn["description"].is_null() && !fn["description"].is_string())
      throw std::runtime_error("tool function.description must be a string");
    if (fn.contains("parameters") && !fn["parameters"].is_null() && !fn["parameters"].is_object() && !fn["parameters"].is_boolean())
      throw std::runtime_error("tool function.parameters must be a JSON Schema object or boolean");
  }
}

void apply_think(const json& j, json& b) {
  if (!j.contains("think") || j["think"].is_null()) return;
  if (j["think"].is_boolean()) {
    b["chat_template_kwargs"] = {{"enable_thinking", j["think"].get<bool>()}};
  } else if (j["think"].is_string()) {
    const std::string s = j["think"].get<std::string>();
    if (s == "low" || s == "medium" || s == "high" || s == "minimal") {
      b["chat_template_kwargs"] = {{"enable_thinking", true}, {"reasoning_effort", s == "minimal" ? "low" : s}};
    } else {
      throw std::runtime_error("think must be a boolean or low/medium/high");
    }
  } else {
    throw std::runtime_error("think must be a boolean");
  }
}

// Ollama options -> OpenAI body fields (num_predict < 0 = no limit)
void map_options(const json& j, json& b) {
  if (!j.contains("options") || j["options"].is_null()) return;
  if (!j["options"].is_object()) throw std::runtime_error("options must be an object");
  const json& o = j["options"];
  for (const char* k : {"temperature", "top_p", "top_k", "min_p", "top_nsigma", "top_n_sigma", "xtc_probability", "xtc_threshold",
                        "seed", "presence_penalty", "frequency_penalty", "stop",
                        "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "vx_draft",
                        "vx_relax", "vx_relax_prose", "relax_r", "relax_r_prose", "vx_ko_en_penalty"}) {
    if (o.contains(k)) b[k] = o[k];
  }
  if (o.contains("repeat_penalty")) b["repetition_penalty"] = o["repeat_penalty"];
  if (o.contains("repeat_last_n")) b["penalty_last_n"] = o["repeat_last_n"];
  if (o.contains("num_predict") && !o["num_predict"].is_null()) {
    if (!o["num_predict"].is_number_integer()) throw std::runtime_error("options.num_predict must be an integer");
    if (o["num_predict"].is_number_unsigned()) {
      const uint64_t np = o["num_predict"].get<uint64_t>();
      if (np == 0 || np > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("options.num_predict must be >= 1 or -1");
      b["max_tokens"] = static_cast<int>(np);
    } else {
      const int64_t np = o["num_predict"].get<int64_t>();
      if (np == -1 || np == -2) b["max_tokens"] = std::numeric_limits<int>::max();
      else if (np >= 1 && np <= static_cast<int64_t>(std::numeric_limits<int>::max())) b["max_tokens"] = static_cast<int>(np);
      else throw std::runtime_error("options.num_predict must be >= 1 or -1");
    }
  }
}

void map_format(const json& j, json& b) {
  if (!j.contains("format") || j["format"].is_null()) return;
  if (j["format"].is_string()) {
    const std::string f = j["format"].get<std::string>();
    if (f == "json") b["response_format"] = {{"type", "json_object"}};
    else if (!f.empty()) throw std::runtime_error("format must be \"json\" or a JSON Schema object");
  } else if (j["format"].is_object()) {
    b["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"name", "format"}, {"schema", j["format"]}}}};
  } else {
    throw std::runtime_error("format must be \"json\" or a JSON Schema object");
  }
}

bool build_ollama_tool_call(const std::string& id, const std::string& name, const std::string& args_str,
                            bool allow_empty_args, json& out_tc) {
  if (name.empty()) return false;
  json args = json::object();
  if (args_str.empty()) {
    if (!allow_empty_args) return false;
  } else {
    try {
      json parsed = parse_json_bounded(args_str);
      if (!parsed.is_object()) return false;
      args = std::move(parsed);
    } catch (const std::exception&) {
      return false;
    }
  }
  json tc = json::object();
  if (!id.empty()) tc["id"] = id;
  tc["function"] = {{"name", name}, {"arguments", std::move(args)}};
  out_tc = std::move(tc);
  return true;
}

json tool_calls_to_ollama(const json& tcs, const std::string& finish_reason) {
  json out = json::array();
  const bool allow_empty_args = (finish_reason != "length");
  for (const auto& tc : tcs) {
    if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
    const std::string id = tc.contains("id") && tc["id"].is_string() ? tc["id"].get<std::string>() : std::string();
    const json& fn = tc["function"];
    const std::string name = fn.contains("name") && fn["name"].is_string() ? fn["name"].get<std::string>() : std::string();
    if (name.empty()) continue;
    if (fn.contains("arguments") && fn["arguments"].is_object()) {
      json item = json::object();
      if (!id.empty()) item["id"] = id;
      item["function"] = {{"name", name}, {"arguments", fn["arguments"]}};
      out.push_back(std::move(item));
      continue;
    }
    const std::string args_str =
        (fn.contains("arguments") && fn["arguments"].is_string()) ? fn["arguments"].get<std::string>() : std::string();
    json item;
    if (build_ollama_tool_call(id, name, args_str, allow_empty_args, item)) {
      out.push_back(std::move(item));
    }
  }
  return out;
}

// the counters of Ollama's last line from OpenAI usage (+ usage.vx timings)
void final_fields(json& line, const json& usage, const std::string& reason) {
  line["done"] = true;
  line["done_reason"] = reason == "length" ? "length" : "stop";
  if (!usage.is_object()) return;
  const json vx = usage.contains("vx") ? usage["vx"] : json::object();
  const double q = vx.value("queue_ms", 0.0), t = vx.value("ttft_ms", 0.0), tot = vx.value("total_ms", 0.0);
  line["total_duration"] = static_cast<int64_t>(tot * 1e6);
  line["load_duration"] = 0;
  line["prompt_eval_count"] = usage.value("prompt_tokens", 0);
  line["prompt_eval_duration"] = static_cast<int64_t>((t - q) * 1e6);
  line["eval_count"] = usage.value("completion_tokens", 0);
  line["eval_duration"] = static_cast<int64_t>((tot - t) * 1e6);
}

json extract_ollama_logprobs(const json& ch, bool chat) {
  if (!ch.contains("logprobs") || ch["logprobs"].is_null() || !ch["logprobs"].is_object()) return json(nullptr);
  const json& lp = ch["logprobs"];
  if (chat) {
    if (lp.contains("content") && lp["content"].is_array() && !lp["content"].empty()) {
      return lp["content"];
    }
    return json(nullptr);
  }
  if (!lp.contains("tokens") || !lp["tokens"].is_array() || lp["tokens"].empty()) return json(nullptr);
  json out = json::array();
  const auto& toks = lp["tokens"];
  const auto& lps = (lp.contains("token_logprobs") && lp["token_logprobs"].is_array()) ? lp["token_logprobs"] : json::array();
  const auto& tops = (lp.contains("top_logprobs") && lp["top_logprobs"].is_array()) ? lp["top_logprobs"] : json::array();
  for (size_t i = 0; i < toks.size(); ++i) {
    if (i < lps.size() && lps[i].is_null()) continue;
    json item = {{"token", toks[i]}, {"logprob", i < lps.size() ? lps[i] : json(0.0)}};
    json top_arr = json::array();
    if (i < tops.size() && tops[i].is_object()) {
      for (const auto& [tk, tval] : tops[i].items()) {
        top_arr.push_back({{"token", tk}, {"logprob", tval}});
      }
    }
    item["top_logprobs"] = std::move(top_arr);
    out.push_back(std::move(item));
  }
  return out.empty() ? json(nullptr) : out;
}

void map_logprobs(const json& j, json& b, bool raw_completions) {
  bool want_lp = false;
  if (j.contains("logprobs") && !j["logprobs"].is_null()) {
    if (!j["logprobs"].is_boolean()) throw std::runtime_error("logprobs must be a boolean");
    want_lp = j["logprobs"].get<bool>();
  }
  int top_lp = -1;
  if (j.contains("top_logprobs") && !j["top_logprobs"].is_null()) {
    if (!j["top_logprobs"].is_number_integer()) throw std::runtime_error("top_logprobs must be an integer");
    const int64_t v = j["top_logprobs"].get<int64_t>();
    if (v < 0 || v > 20) throw std::runtime_error("top_logprobs must be in [0, 20]");
    if (!want_lp && v > 0) throw std::runtime_error("top_logprobs requires logprobs: true");
    top_lp = static_cast<int>(v);
  }
  if (!want_lp) return;
  if (raw_completions) {
    b["logprobs"] = std::clamp(top_lp >= 0 ? top_lp : 0, 0, 5);
  } else {
    b["logprobs"] = true;
    if (top_lp >= 0) b["top_logprobs"] = top_lp;
  }
}

std::string normalize_ollama_image_url(const std::string& img) {
  if (img.rfind("data:", 0) == 0 || img.rfind("http://", 0) == 0 || img.rfind("https://", 0) == 0 ||
      img.rfind("file://", 0) == 0) {
    return img;
  }
  return "data:image/png;base64," + img;
}

// One request's stream state: OpenAI chunks in, NDJSON lines out
struct Conv {
  struct PendingTc {
    std::string id;
    std::string name;
    std::string args;
  };
  std::string model;
  bool chat = true;
  std::string reason = "stop";
  std::map<int, PendingTc> pending_tcs;  // index -> (id, name, accumulated JSON args)

  json drain_pending_tcs() {
    json out = json::array();
    const bool allow_empty_args = (reason != "length");
    for (const auto& [_, entry] : pending_tcs) {
      json item;
      if (build_ollama_tool_call(entry.id, entry.name, entry.args, allow_empty_args, item)) {
        out.push_back(std::move(item));
      }
    }
    pending_tcs.clear();
    return out;
  }

  std::string line(const std::string& ev) {
    if (ev == "[DONE]") return "";
    json c;
    try {
      c = json::parse(ev);
    } catch (const std::exception&) {
      return "";
    }
    if (c.contains("error")) return dumps(json{{"error", c["error"].value("message", std::string("error"))}});
    json out = {{"model", model}, {"created_at", now_iso()}};
    if (c.contains("usage") && !c["usage"].is_null() && (!c.contains("choices") || c["choices"].empty())) {
      if (chat) {
        json m = {{"role", "assistant"}, {"content", ""}};
        if (!pending_tcs.empty()) {
          json otcs = drain_pending_tcs();
          if (!otcs.empty()) m["tool_calls"] = std::move(otcs);
        }
        out["message"] = std::move(m);
      } else {
        out["response"] = "";
      }
      final_fields(out, c["usage"], reason);
      return dumps(out);
    }
    if (!c.contains("choices") || c["choices"].empty()) return "";
    const json& ch = c["choices"][0];
    if (!ch["finish_reason"].is_null()) {
      reason = ch["finish_reason"].get<std::string>();
      if (chat && !pending_tcs.empty()) {
        json otcs = drain_pending_tcs();
        if (!otcs.empty()) {
          out["message"] = {{"role", "assistant"}, {"content", ""}, {"tool_calls", std::move(otcs)}};
          out["done"] = false;
          return dumps(out);
        }
      }
      return "";  // the usage chunk that follows carries the final line
    }
    if (chat) {
      const json& d = ch["delta"];
      if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
        for (const auto& tc : d["tool_calls"]) {
          if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
          const int idx = tc.contains("index") && tc["index"].is_number_integer() ? tc["index"].get<int>() : 0;
          auto& slot = pending_tcs[idx];
          if (tc.contains("id") && tc["id"].is_string() && !tc["id"].get<std::string>().empty())
            slot.id = tc["id"].get<std::string>();
          const json& fn = tc["function"];
          if (fn.contains("name") && fn["name"].is_string() && !fn["name"].get<std::string>().empty())
            slot.name = fn["name"].get<std::string>();
          if (fn.contains("arguments") && fn["arguments"].is_string())
            slot.args += fn["arguments"].get<std::string>();
        }
      }
      json m = {{"role", "assistant"}, {"content", d.contains("content") && d["content"].is_string() ? d["content"] : json("")}};
      if (d.contains("reasoning_content")) m["thinking"] = d["reasoning_content"];
      if (m["content"] == "" && !m.contains("thinking")) return "";  // role chunk or buffered tool-call delta
      out["message"] = m;
    } else {
      out["response"] = ch.value("text", std::string());
    }
    const json olp = extract_ollama_logprobs(ch, chat);
    if (!olp.is_null()) out["logprobs"] = olp;
    out["done"] = false;
    return dumps(out);
  }
};

OllamaResult finish(Api::Result r, const std::string& model, bool chat) {
  OllamaResult o;
  if (r.stream) {
    o.stream = r.stream;
    auto conv = std::make_shared<Conv>();
    conv->model = model;
    conv->chat = chat;
    o.line = [conv](const std::string& ev) { return conv->line(ev); };
    return o;
  }
  if (r.reply.status != 200) {
    std::string m = "request failed";
    try {
      m = json::parse(r.reply.body)["error"].value("message", m);
    } catch (const std::exception&) {
    }
    o.reply = err(r.reply.status, m);
    return o;
  }
  const json j = json::parse(r.reply.body);
  json out = {{"model", model}, {"created_at", now_iso()}};
  const json& ch = j["choices"][0];
  const std::string finish_reason = ch.value("finish_reason", std::string("stop"));
  if (chat) {
    const json& msg = ch["message"];
    json m = {{"role", "assistant"}, {"content", msg["content"].is_string() ? msg["content"] : json("")}};
    if (msg.contains("reasoning_content")) m["thinking"] = msg["reasoning_content"];
    if (msg.contains("tool_calls")) {
      json otcs = tool_calls_to_ollama(msg["tool_calls"], finish_reason);
      if (!otcs.empty()) m["tool_calls"] = std::move(otcs);
    }
    out["message"] = m;
  } else {
    out["response"] = ch.value("text", std::string());
  }
  const json olp = extract_ollama_logprobs(ch, chat);
  if (!olp.is_null()) out["logprobs"] = olp;
  final_fields(out, j["usage"], finish_reason);
  o.reply = HttpReply{200, "application/json", dumps(out)};
  return o;
}

}  // namespace

OllamaResult ollama_chat(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed) {
  if (is_closed && is_closed()) {
    return OllamaResult{err(499, "client closed request"), nullptr, nullptr};
  }
  json j;
  try {
    j = parse_json_bounded(body);
  } catch (const std::exception& e) {
    return OllamaResult{err(400, std::string("invalid JSON: ") + e.what()), nullptr, nullptr};
  }
  try {
    if (!j.is_object()) return OllamaResult{err(400, "request body must be a JSON object"), nullptr, nullptr};
    if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty())
      return OllamaResult{err(400, "messages must be a non-empty array"), nullptr, nullptr};
    const bool stream = bool_opt(j, "stream", true);
    validate_ollama_tools(j);
    json msgs = json::array();
    int n_call = 0;
    for (const auto& m : j["messages"]) {
      if (!m.is_object()) return OllamaResult{err(400, "each message must be an object"), nullptr, nullptr};
      std::vector<std::string> msg_images;
      if (m.contains("images") && !m["images"].is_null()) {
        if (!m["images"].is_array())
          return OllamaResult{err(400, "message images must be an array of base64 strings"), nullptr, nullptr};
        if (!m["images"].empty()) {
          if (!api.supports_vision())
            return OllamaResult{err(400, "multimodal/non-text content parts are not supported"), nullptr, nullptr};
          for (const auto& img : m["images"]) {
            if (!img.is_string() || img.get<std::string>().empty())
              return OllamaResult{err(400, "each entry in images must be a non-empty string"), nullptr, nullptr};
            msg_images.push_back(img.get<std::string>());
          }
        }
      }
      if (!m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>().empty())
        return OllamaResult{err(400, "each message must have a non-empty string role"), nullptr, nullptr};
      json content = "";
      if (m.contains("content") && !m["content"].is_null()) {
        if (!m["content"].is_string() && !m["content"].is_array())
          return OllamaResult{err(400, "message content must be a string or content-part array"), nullptr, nullptr};
        content = m["content"];
      }
      if (!msg_images.empty()) {
        json parts = json::array();
        if (content.is_string()) {
          if (!content.get<std::string>().empty()) parts.push_back({{"type", "text"}, {"text", content}});
        } else if (content.is_array()) {
          parts = std::move(content);
        }
        for (const auto& img : msg_images) {
          parts.push_back({{"type", "image_url"}, {"image_url", {{"url", normalize_ollama_image_url(img)}}}});
        }
        content = std::move(parts);
      }
      json x = {{"role", m["role"]}, {"content", content}};
      if (m.contains("name") && !m["name"].is_null()) {
        if (!m["name"].is_string()) return OllamaResult{err(400, "message name must be a string"), nullptr, nullptr};
        x["name"] = m["name"];
      } else if (m.contains("tool_name") && !m["tool_name"].is_null()) {
        if (!m["tool_name"].is_string()) return OllamaResult{err(400, "message tool_name must be a string"), nullptr, nullptr};
        x["name"] = m["tool_name"];
      }
      if (m.contains("tool_call_id") && !m["tool_call_id"].is_null()) {
        if (!m["tool_call_id"].is_string()) return OllamaResult{err(400, "message tool_call_id must be a string"), nullptr, nullptr};
        x["tool_call_id"] = m["tool_call_id"];
      }
      if (m.contains("thinking") && !m["thinking"].is_null()) {
        if (!m["thinking"].is_string()) return OllamaResult{err(400, "message thinking must be a string"), nullptr, nullptr};
        x["reasoning_content"] = m["thinking"];
      }
      if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
        if (!m["tool_calls"].is_array()) return OllamaResult{err(400, "message tool_calls must be an array"), nullptr, nullptr};
        json tcs = json::array();
        for (const auto& tc : m["tool_calls"]) {
          if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object())
            return OllamaResult{err(400, "each tool_call must contain a function object"), nullptr, nullptr};
          const json& fn = tc["function"];
          if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
            return OllamaResult{err(400, "tool_call function.name must be a non-empty string"), nullptr, nullptr};
          const json raw_args = fn.contains("arguments") && !fn["arguments"].is_null() ? fn["arguments"] : json::object();
          const std::string arg_str = raw_args.is_string() ? raw_args.get<std::string>() : dumps(raw_args);
          std::string tc_id;
          if (tc.contains("id") && tc["id"].is_string() && !tc["id"].get<std::string>().empty()) {
            tc_id = tc["id"].get<std::string>();
          } else {
            tc_id = std::format("call_{}", n_call++);
          }
          tcs.push_back({{"id", std::move(tc_id)}, {"type", "function"},
                         {"function", {{"name", fn["name"]}, {"arguments", arg_str}}}});
        }
        x["tool_calls"] = tcs;
      }
      msgs.push_back(x);
    }
    json b = {{"model", model_id}, {"messages", msgs}, {"stream", stream}};
    if (stream) b["stream_options"] = {{"include_usage", true}};
    if (j.contains("tools") && !j["tools"].is_null()) b["tools"] = j["tools"];
    apply_think(j, b);
    map_options(j, b);
    map_format(j, b);
    map_logprobs(j, b, /*raw_completions=*/false);
    return finish(api.chat(dumps(b), std::move(is_closed)), model_id, true);
  } catch (const std::exception& e) {
    return OllamaResult{err(400, e.what()), nullptr, nullptr};
  }
}

OllamaResult ollama_generate(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed) {
  if (is_closed && is_closed()) {
    return OllamaResult{err(499, "client closed request"), nullptr, nullptr};
  }
  json j;
  try {
    j = parse_json_bounded(body);
  } catch (const std::exception& e) {
    return OllamaResult{err(400, std::string("invalid JSON: ") + e.what()), nullptr, nullptr};
  }
  try {
    if (!j.is_object()) return OllamaResult{err(400, "request body must be a JSON object"), nullptr, nullptr};
    const bool stream = bool_opt(j, "stream", true);
    const bool raw = bool_opt(j, "raw", false);
    std::vector<std::string> gen_images;
    if (j.contains("images") && !j["images"].is_null()) {
      if (!j["images"].is_array())
        return OllamaResult{err(400, "images must be an array of base64 strings"), nullptr, nullptr};
      if (!j["images"].empty()) {
        if (raw) return OllamaResult{err(400, "images cannot be combined with raw=true"), nullptr, nullptr};
        if (!api.supports_vision())
          return OllamaResult{err(400, "multimodal/non-text content parts are not supported"), nullptr, nullptr};
        for (const auto& img : j["images"]) {
          if (!img.is_string() || img.get<std::string>().empty())
            return OllamaResult{err(400, "each entry in images must be a non-empty string"), nullptr, nullptr};
          gen_images.push_back(img.get<std::string>());
        }
      }
    }
    std::string prompt;
    if (j.contains("prompt") && !j["prompt"].is_null()) {
      if (!j["prompt"].is_string()) return OllamaResult{err(400, "prompt must be a string"), nullptr, nullptr};
      prompt = j["prompt"].get<std::string>();
    }
    json b = {{"model", model_id}, {"stream", stream}};
    if (stream) b["stream_options"] = {{"include_usage", true}};
    map_options(j, b);
    map_format(j, b);
    map_logprobs(j, b, /*raw_completions=*/raw);
    if (raw) {
      if (!gen_images.empty()) {
        return OllamaResult{err(400, "images are not supported with raw: true"), nullptr, nullptr};
      }
      b["prompt"] = prompt;
      if (!b.contains("max_tokens") || b["max_tokens"].is_null()) b["max_tokens"] = 4096;
      return finish(api.completions(dumps(b), std::move(is_closed)), model_id, false);
    }
    json msgs = json::array();
    if (j.contains("system") && !j["system"].is_null()) {
      if (!j["system"].is_string()) return OllamaResult{err(400, "system must be a string"), nullptr, nullptr};
      msgs.push_back({{"role", "system"}, {"content", j["system"]}});
    }
    if (!gen_images.empty()) {
      json parts = json::array();
      if (!prompt.empty()) parts.push_back({{"type", "text"}, {"text", prompt}});
      for (const auto& img : gen_images) {
        parts.push_back({{"type", "image_url"}, {"image_url", {{"url", normalize_ollama_image_url(img)}}}});
      }
      msgs.push_back({{"role", "user"}, {"content", std::move(parts)}});
    } else {
      msgs.push_back({{"role", "user"}, {"content", prompt}});
    }
    b["messages"] = msgs;
    apply_think(j, b);
    OllamaResult o = finish(api.chat(dumps(b), std::move(is_closed)), model_id, true);
    // /api/generate answers in "response" (and "thinking"), not in "message"
    auto to_generate = [](json x) {
      if (x.contains("message")) {
        x["response"] = x["message"].value("content", std::string());
        if (x["message"].contains("thinking")) x["thinking"] = x["message"]["thinking"];
        x.erase("message");
      }
      return x;
    };
    if (o.stream) {
      auto inner = o.line;
      o.line = [inner, to_generate](const std::string& ev) {
        const std::string l = inner(ev);
        if (l.empty()) return l;
        return dumps(to_generate(json::parse(l)));
      };
    } else if (o.reply.status == 200) {
      o.reply.body = dumps(to_generate(json::parse(o.reply.body)));
    }
    return o;
  } catch (const std::exception& e) {
    return OllamaResult{err(400, e.what()), nullptr, nullptr};
  }
}

HttpReply ollama_embed(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed) {
  if (is_closed && is_closed()) return err(499, "client closed request");
  json j;
  try {
    j = parse_json_bounded(body);
  } catch (const std::exception& e) {
    return err(400, std::string("invalid JSON: ") + e.what());
  }
  if (!j.is_object()) return err(400, "request body must be a JSON object");
  if (!j.contains("input") || j["input"].is_null()) return err(400, "input is required");
  json req = {{"model", model_id}, {"input", j["input"]}, {"encoding_format", "float"}};
  if (j.contains("dimensions") && !j["dimensions"].is_null()) req["dimensions"] = j["dimensions"];
  const HttpReply rep = api.embeddings(dumps(req), std::move(is_closed));
  if (rep.status != 200) {
    std::string m = "embedding request failed";
    try {
      m = json::parse(rep.body)["error"].value("message", m);
    } catch (...) {
    }
    return err(rep.status, m);
  }
  const json ej = json::parse(rep.body);
  json vecs = json::array();
  if (ej.contains("data") && ej["data"].is_array()) {
    for (const auto& item : ej["data"]) {
      if (item.is_object() && item.contains("embedding")) vecs.push_back(item["embedding"]);
    }
  }
  const int64_t ptok = (ej.contains("usage") && ej["usage"].is_object()) ? ej["usage"].value("prompt_tokens", int64_t{0}) : 0;
  json out = {{"model", model_id}, {"embeddings", std::move(vecs)}, {"prompt_eval_count", ptok}};
  return HttpReply{200, "application/json", dumps(out)};
}

HttpReply ollama_embeddings(Api& api, const std::string& body, const std::string& model_id, std::function<bool()> is_closed) {
  if (is_closed && is_closed()) return err(499, "client closed request");
  json j;
  try {
    j = parse_json_bounded(body);
  } catch (const std::exception& e) {
    return err(400, std::string("invalid JSON: ") + e.what());
  }
  if (!j.is_object()) return err(400, "request body must be a JSON object");
  if (!j.contains("prompt") || !j["prompt"].is_string()) return err(400, "prompt must be a string");
  json req = {{"model", model_id}, {"input", j["prompt"]}, {"encoding_format", "float"}};
  const HttpReply rep = api.embeddings(dumps(req), std::move(is_closed));
  if (rep.status != 200) {
    std::string m = "embedding request failed";
    try {
      m = json::parse(rep.body)["error"].value("message", m);
    } catch (...) {
    }
    return err(rep.status, m);
  }
  const json ej = json::parse(rep.body);
  json vec = json::array();
  if (ej.contains("data") && ej["data"].is_array() && !ej["data"].empty() && ej["data"][0].contains("embedding")) {
    vec = ej["data"][0]["embedding"];
  }
  return HttpReply{200, "application/json", dumps(json{{"embedding", std::move(vec)}})};
}

HttpReply ollama_tags(const std::string& model_id, const ModelMeta& meta) {
  return ollama_tags_multi({{model_id, meta}});
}

HttpReply ollama_tags_multi(const std::vector<std::pair<std::string, ModelMeta>>& models) {
  json arr = json::array();
  const std::string ts = now_iso();
  for (const auto& [model_id, meta] : models) {
    const std::string family = meta.family.empty() ? "qwen4exp" : meta.family;
    arr.push_back({{"name", model_id},
                   {"model", model_id},
                   {"modified_at", ts},
                   {"size", meta.size_bytes},
                   {"digest", ""},
                   {"details",
                    {{"format", "gguf"},
                     {"family", family},
                     {"parameter_size", meta.parameter_size},
                     {"quantization_level", meta.quantization_level}}}});
  }
  return HttpReply{200, "application/json", dumps(json{{"models", std::move(arr)}})};
}

#ifndef VX_VERSION_STR
#define VX_VERSION_STR "0.3.7"
#endif
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
HttpReply ollama_version() { return HttpReply{200, "application/json", "{\"version\":\"" VX_VERSION_STR "-" CX_BRAND_SLUG "\"}"}; }

HttpReply ollama_show(const std::string& model_id, const ModelMeta& meta, bool vision) {
  const std::string family = meta.family.empty() ? "qwen4exp" : meta.family;
  json details = {{"format", "gguf"},
                  {"family", family},
                  {"parameter_size", meta.parameter_size},
                  {"quantization_level", meta.quantization_level}};
  json minfo = {{"general.name", model_id}, {"general.architecture", family}};
  if (meta.context_length > 0) minfo[family + ".context_length"] = meta.context_length;
  if (meta.n_layer > 0) minfo[family + ".block_count"] = meta.n_layer;
  if (meta.n_embd > 0) minfo[family + ".embedding_length"] = meta.n_embd;
  if (meta.n_vocab > 0) minfo["tokenizer.ggml.vocab_size"] = meta.n_vocab;
  json caps = json::array({"completion", "tools", "thinking"});
  if (vision) caps.push_back("vision");
  return HttpReply{200, "application/json",
                   dumps(json{{"details", details},
                              {"model_info", minfo},
                              {"capabilities", std::move(caps)}})};
}

HttpReply ollama_ps(const std::string& model_id, bool sleeping, const ModelMeta& meta) {
  json models = json::array();
  if (!sleeping) {
    const std::string family = meta.family.empty() ? "qwen4exp" : meta.family;
    const uint64_t sz_vram = meta.vram_bytes > 0 ? meta.vram_bytes : meta.size_bytes;
    json entry = {{"name", model_id},
                  {"model", model_id},
                  {"size", meta.size_bytes},
                  {"digest", ""},
                  {"details",
                   {{"format", "gguf"},
                    {"family", family},
                    {"parameter_size", meta.parameter_size},
                    {"quantization_level", meta.quantization_level}}},
                  {"size_vram", sz_vram}};
    if (meta.context_length > 0) entry["context_length"] = meta.context_length;
    models.push_back(std::move(entry));
  }
  return HttpReply{200, "application/json", dumps(json{{"models", models}})};
}

}  // namespace vx::serve
