#include "server/protocol_adapters.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>

#include "core/json.h"
#include "core/sha256.h"

#ifndef VX_VERSION_STR
#define VX_VERSION_STR "0.4.0"
#endif
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif

namespace axd::server {

namespace {

std::string make_fallback_call_id(size_t idx) {
  return "call_cx_" + std::to_string(idx + 1);
}

std::string extract_image_url_from_part(const JsonValue& part) {
  if (const auto* iu = part.find("image_url")) {
    if (iu->is_string()) return iu->str;
    if (iu->is_object()) {
      if (const auto* u = iu->find("url"); u && u->is_string()) return u->str;
    }
  }
  if (const auto* src = part.find("source"); src && src->is_object()) {
    const auto* st = src->find("type");
    if (st && st->is_string() && st->str == "base64") {
      const auto* data = src->find("data");
      const auto* mt = src->find("media_type");
      if (data && data->is_string()) {
        const std::string media = (mt && mt->is_string() && !mt->str.empty()) ? mt->str : "image/png";
        return "data:" + media + ";base64," + data->str;
      }
    } else if (st && st->is_string() && st->str == "url") {
      if (const auto* u = src->find("url"); u && u->is_string()) return u->str;
    }
  }
  return {};
}

void parse_ollama_options(const JsonValue& opts, CanonicalChatRequest& out) {
  if (!opts.is_object()) return;
  if (const auto* v = opts.find("temperature"); v && v->is_number()) {
    out.has_temperature = true;
    out.temperature = static_cast<float>(v->as_double(0.7));
  }
  if (const auto* v = opts.find("top_p"); v && v->is_number()) {
    out.has_top_p = true;
    out.top_p = static_cast<float>(v->as_double(0.95));
  }
  if (const auto* v = opts.find("top_k"); v && v->is_number()) {
    out.has_top_k = true;
    out.top_k = static_cast<int>(v->as_int64(40));
  }
  if (const auto* v = opts.find("min_p"); v && v->is_number()) {
    out.has_min_p = true;
    out.min_p = static_cast<float>(v->as_double(0.05));
  }
  if (const auto* v = opts.find("repeat_penalty"); v && v->is_number()) {
    out.has_repeat_penalty = true;
    out.repeat_penalty = static_cast<float>(v->as_double(1.0));
  }
  if (const auto* v = opts.find("presence_penalty"); v && v->is_number()) {
    out.has_presence_penalty = true;
    out.presence_penalty = static_cast<float>(std::clamp(v->as_double(0.0), -2.0, 2.0));
  }
  if (const auto* v = opts.find("frequency_penalty"); v && v->is_number()) {
    out.has_frequency_penalty = true;
    out.frequency_penalty = static_cast<float>(std::clamp(v->as_double(0.0), -2.0, 2.0));
  }
  if (const auto* v = opts.find("num_predict"); v && v->is_number()) {
    const int64_t np = v->as_int64(-1);
    out.has_max_tokens = true;
    if (np <= 0) {
      out.max_tokens = std::numeric_limits<int>::max();  // -1 / -2 / 0 => unlimited (clamped to avail_gen)
    } else {
      out.max_tokens = static_cast<int>(std::min<int64_t>(np, static_cast<int64_t>(std::numeric_limits<int>::max())));
    }
  }
  if (const auto* v = opts.find("seed"); v && v->is_number()) {
    out.has_seed = true;
    out.seed = static_cast<uint64_t>(std::max<int64_t>(0, v->as_int64(0)));
  }
  if (const auto* st = opts.find("stop")) {
    if (st->is_string() && !st->str.empty()) out.stop_sequences.push_back(st->str);
    else if (st->is_array()) {
      for (const auto& el : st->arr) {
        if (el.is_string() && !el.str.empty()) out.stop_sequences.push_back(el.str);
      }
    }
  }
}

void parse_ollama_format(const JsonValue& body, CanonicalChatRequest& out) {
  const auto* fmt = body.find("format");
  if (!fmt || fmt->is_null()) return;
  if (fmt->is_string() && fmt->str == "json") {
    out.json_schema_str = R"({"type":"object"})";
  } else if (fmt->is_object()) {
    out.json_schema_str = fmt->dump();
  }
}

}  // namespace

std::string iso8601_utc_now() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &tt);
#else
  gmtime_r(&tt, &utc);
#endif
  char buf[64];
  const size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return (n > 0) ? std::string(buf, n) : std::string("1970-01-01T00:00:00Z");
}

// ============================================================================
// ResponseStateStore (Bounded thread-safe LRU with clean erase)
// ============================================================================
ResponseStateStore::ResponseStateStore(size_t max_entries)
    : max_entries_(std::max<size_t>(1, max_entries)) {}

void ResponseStateStore::put(StoredResponse rec) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string id = rec.id;
  if (map_.find(id) != map_.end()) {
    order_.erase(std::remove(order_.begin(), order_.end(), id), order_.end());
  }
  map_[id] = std::move(rec);
  order_.push_back(id);
  while (map_.size() > max_entries_ && !order_.empty()) {
    const std::string victim = std::move(order_.front());
    order_.pop_front();
    map_.erase(victim);
  }
}

std::optional<StoredResponse> ResponseStateStore::get(std::string_view id) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = map_.find(std::string(id));
  if (it == map_.end()) return std::nullopt;
  return it->second;
}

bool ResponseStateStore::erase(std::string_view id) {
  std::lock_guard<std::mutex> lk(mu_);
  const std::string key(id);
  const auto it = map_.find(key);
  if (it == map_.end()) return false;
  map_.erase(it);
  order_.erase(std::remove(order_.begin(), order_.end(), key), order_.end());
  return true;
}

size_t ResponseStateStore::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return map_.size();
}

// ============================================================================
// 1. Anthropic Messages API (/v1/messages)
// ============================================================================
bool parse_anthropic_messages_request(const JsonValue& body,
                                      CanonicalChatRequest& out,
                                      std::string& err_out,
                                      bool require_max_tokens) {
  out = CanonicalChatRequest{};
  err_out.clear();
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.model = m->str;
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* mt = body.find("max_tokens"); mt && !mt->is_null()) {
    if (!mt->is_number()) {
      err_out = "max_tokens must be a positive integer";
      return false;
    }
    const int64_t mv = mt->as_int64(-1);
    if (mv < 1) {
      err_out = "max_tokens must be >= 1";
      return false;
    }
    out.has_max_tokens = true;
    out.max_tokens = static_cast<int>(mv);
  } else if (require_max_tokens) {
    err_out = "max_tokens is required and must be >= 1";
    return false;
  }
  if (const auto* t = body.find("temperature"); t && t->is_number()) {
    out.has_temperature = true;
    out.temperature = static_cast<float>(t->as_double(0.7));
  }
  if (const auto* tp = body.find("top_p"); tp && tp->is_number()) {
    out.has_top_p = true;
    out.top_p = static_cast<float>(tp->as_double(0.95));
  }
  if (const auto* pp = body.find("presence_penalty"); pp && pp->is_number()) {
    const double d = pp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'presence_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    out.has_presence_penalty = true;
    out.presence_penalty = static_cast<float>(d);
  }
  if (const auto* fp = body.find("frequency_penalty"); fp && fp->is_number()) {
    const double d = fp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'frequency_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    out.has_frequency_penalty = true;
    out.frequency_penalty = static_cast<float>(d);
  }
  if (const auto* tk = body.find("top_k"); tk && tk->is_number()) {
    out.has_top_k = true;
    out.top_k = static_cast<int>(tk->as_int64(40));
  }
  if (const auto* stops = body.find("stop_sequences"); stops && stops->is_array()) {
    for (const auto& s : stops->arr) {
      if (s.is_string() && !s.str.empty()) out.stop_sequences.push_back(s.str);
    }
  }
  if (const auto* th = body.find("thinking"); th && th->is_object()) {
    if (const auto* ttype = th->find("type"); ttype && ttype->is_string()) {
      out.has_enable_thinking = true;
      out.enable_thinking = (ttype->str != "disabled");
      if (out.enable_thinking) {
        if (const auto* budget = th->find("budget_tokens"); budget && budget->is_number()) {
          const int64_t b = budget->as_int64(1024);
          if (b > 0) {
            out.max_think_tokens = static_cast<int>(std::clamp<int64_t>(b, 1, 1048576));
          }
          if (b >= 8192) out.reasoning_effort = "high";
          else if (b >= 2048) out.reasoning_effort = "medium";
          else out.reasoning_effort = "low";
        }
      }
    }
  }

  // System prompt (string or array of text blocks)
  if (const auto* sys = body.find("system"); sys && !sys->is_null()) {
    std::string sys_text;
    if (sys->is_string()) {
      sys_text = sys->str;
    } else if (sys->is_array()) {
      for (const auto& blk : sys->arr) {
        if (blk.is_object()) {
          if (const auto* tx = blk.find("text"); tx && tx->is_string()) {
            if (!sys_text.empty()) sys_text += "\n";
            sys_text += tx->str;
          }
        }
      }
    }
    if (!sys_text.empty()) {
      ChatMessage sm;
      sm.role = "system";
      sm.content = std::move(sys_text);
      out.messages.push_back(std::move(sm));
    }
  }

  // Tools
  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      ToolDef td;
      if (const auto* nm = t.find("name"); nm && nm->is_string()) td.name = nm->str;
      if (td.name.empty()) continue;
      if (const auto* ds = t.find("description"); ds && ds->is_string()) td.description = ds->str;
      if (const auto* sch = t.find("input_schema"); sch && sch->is_object()) td.parameters = *sch;
      out.tools.push_back(std::move(td));
    }
  }
  if (const auto* tc = body.find("tool_choice"); tc && tc->is_object()) {
    const std::string ttype = tc->find("type") ? tc->find("type")->as_string("auto") : "auto";
    if (ttype == "none") out.tool_choice = ToolChoiceMode::None;
    else if (ttype == "any") out.tool_choice = ToolChoiceMode::Required;
    else if (ttype == "tool") {
      out.tool_choice = ToolChoiceMode::Named;
      if (const auto* nm = tc->find("name"); nm && nm->is_string()) out.forced_tool_name = nm->str;
    } else {
      out.tool_choice = ToolChoiceMode::Auto;
    }
    if (const auto* dpt = tc->find("disable_parallel_tool_use"); dpt && dpt->is_bool() && dpt->b) {
      out.parallel_tool_calls = false;
    }
  }

  // Messages
  const auto* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    err_out = "messages must be a non-empty array";
    return false;
  }
  for (const auto& m : msgs->arr) {
    if (!m.is_object()) {
      err_out = "each message must be an object";
      return false;
    }
    const auto* role_v = m.find("role");
    if (!role_v || !role_v->is_string() || role_v->str.empty()) {
      err_out = "each message must have a string 'role'";
      return false;
    }
    const std::string role = role_v->str;
    const auto* content_v = m.find("content");
    if (!content_v || content_v->is_null()) {
      ChatMessage cm;
      cm.role = role;
      out.messages.push_back(std::move(cm));
      continue;
    }
    if (content_v->is_string()) {
      ChatMessage cm;
      cm.role = role;
      cm.content = content_v->str;
      out.messages.push_back(std::move(cm));
      continue;
    }
    if (!content_v->is_array()) {
      err_out = "message content must be a string or content block array";
      return false;
    }

    ChatMessage cur;
    cur.role = role;
    bool cur_has_data = false;
    std::vector<ChatMessage> tool_results;
    for (const auto& blk : content_v->arr) {
      if (!blk.is_object()) continue;
      const std::string btype = blk.find("type") ? blk.find("type")->as_string("") : "";
      if (btype == "text") {
        if (const auto* tx = blk.find("text"); tx && tx->is_string()) {
          cur.content += tx->str;
          cur_has_data = true;
        }
      } else if (btype == "thinking") {
        if (const auto* th = blk.find("thinking"); th && th->is_string()) {
          if (!cur.reasoning_content.empty()) cur.reasoning_content += "\n";
          cur.reasoning_content += th->str;
          cur_has_data = true;
        }
      } else if (btype == "image") {
        const std::string url = extract_image_url_from_part(blk);
        if (!url.empty()) {
          cur.images.push_back(url);
          cur.content += kImagePlaceholderSentinel;
          cur_has_data = true;
        }
      } else if (btype == "tool_use") {
        ToolCall tc;
        tc.id = blk.find("id") ? blk.find("id")->as_string(make_fallback_call_id(cur.tool_calls.size()))
                               : make_fallback_call_id(cur.tool_calls.size());
        tc.name = blk.find("name") ? blk.find("name")->as_string("") : "";
        tc.arguments = blk.find("input") ? blk.find("input")->dump() : "{}";
        if (!tc.name.empty()) {
          cur.tool_calls.push_back(std::move(tc));
          cur_has_data = true;
        }
      } else if (btype == "tool_result") {
        ChatMessage tr;
        tr.role = "tool";
        tr.tool_call_id = blk.find("tool_use_id") ? blk.find("tool_use_id")->as_string("") : "";
        const bool is_err = blk.find("is_error") && blk.find("is_error")->is_bool() && blk.find("is_error")->b;
        if (const auto* rc = blk.find("content")) {
          if (rc->is_string()) {
            tr.content = rc->str;
          } else if (rc->is_array()) {
            for (const auto& sub : rc->arr) {
              if (!sub.is_object()) continue;
              const std::string stype = sub.find("type") ? sub.find("type")->as_string("") : "";
              if (stype == "image") {
                const std::string url = extract_image_url_from_part(sub);
                if (!url.empty()) {
                  tr.images.push_back(url);
                  if (!tr.content.empty()) tr.content += "\n";
                  tr.content += kImagePlaceholderSentinel;
                }
              } else if (const auto* tx = sub.find("text"); tx && tx->is_string()) {
                if (!tr.content.empty()) tr.content += "\n";
                tr.content += tx->str;
              }
            }
          } else if (!rc->is_null()) {
            tr.content = rc->dump();
          }
        }
        if (is_err) {
          tr.content = tr.content.empty() ? std::string("[Tool Error]") : (std::string("[Tool Error]\n") + tr.content);
        }
        tool_results.push_back(std::move(tr));
      } else if (btype == "document") {
        // Gracefully extract plain-text Anthropic document blocks
        if (const auto* src = blk.find("source"); src && src->is_object()) {
          if (const auto* data = src->find("data"); data && data->is_string() && !data->str.empty()) {
            const std::string st = src->find("type") ? src->find("type")->as_string("") : "";
            if (st == "text" || st == "content") {
              if (!cur.content.empty()) cur.content += "\n";
              cur.content += data->str;
              cur_has_data = true;
            }
          }
        }
      }
      // Unknown non-critical Anthropic block types (e.g. redacted_thinking, server_tool_use,
      // web_search_tool_result) are tolerated and skipped gracefully.
    }
    // Preserve Anthropic wire ordering: tool_result messages precede trailing user text/images.
    for (auto& tr : tool_results) out.messages.push_back(std::move(tr));
    if (cur_has_data || tool_results.empty()) {
      out.messages.push_back(std::move(cur));
    }
  }
  return true;
}

std::string make_anthropic_thinking_signature(std::string_view msg_id, int block_idx, std::string_view thinking) {
  std::string payload;
  payload.reserve(msg_id.size() + thinking.size() + 32);
  payload += "cx-think-v1:";
  payload += msg_id;
  payload += ':';
  payload += std::to_string(block_idx);
  payload += ':';
  payload += thinking;
  return "cx_sig_" + vx::core::sha256_hex(payload.data(), payload.size()).substr(0, 32);
}

std::string format_anthropic_messages_response(const std::string& msg_id,
                                               const std::string& model,
                                               const CanonicalChatResult& res) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(msg_id);
  jw.key("type").value("message");
  jw.key("role").value("assistant");
  jw.key("model").value(model);
  jw.key("content").begin_array();
  if (!res.reasoning.empty()) {
    jw.begin_object();
    jw.key("type").value("thinking");
    jw.key("thinking").value(res.reasoning);
    jw.key("signature").value(make_anthropic_thinking_signature(msg_id, 0, res.reasoning));
    jw.end_object();
  }
  if (!res.content.empty() || (res.reasoning.empty() && res.tool_calls.empty())) {
    jw.begin_object();
    jw.key("type").value("text");
    jw.key("text").value(res.content);
    jw.end_object();
  }
  for (size_t i = 0; i < res.tool_calls.size(); ++i) {
    const auto& tc = res.tool_calls[i];
    jw.begin_object();
    jw.key("type").value("tool_use");
    jw.key("id").value(tc.id.empty() ? ("toolu_" + std::to_string(i + 1)) : tc.id);
    jw.key("name").value(tc.name);
    std::string raw_in = "{}";
    try {
      const auto parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) raw_in = parsed.dump();
    } catch (...) {
    }
    jw.key("input").raw(raw_in);
    jw.end_object();
  }
  jw.end_array();
  const char* stop_reason = "end_turn";
  const bool emit_stop_seq = !res.matched_stop.empty() && res.tool_calls.empty() && res.finish_reason != "tool_calls";
  if (res.finish_reason == "tool_calls" || !res.tool_calls.empty()) stop_reason = "tool_use";
  else if (emit_stop_seq) stop_reason = "stop_sequence";
  else if (res.finish_reason == "length") stop_reason = "max_tokens";
  jw.key("stop_reason").value(stop_reason);
  if (emit_stop_seq) jw.key("stop_sequence").value(res.matched_stop);
  else jw.key("stop_sequence").null();
  const AnthropicUsageSplit usage =
      split_anthropic_usage(res.prompt_tokens, res.reused_prefix_tokens, res.completion_tokens);
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(usage.input_tokens);
  jw.key("output_tokens").value(usage.output_tokens);
  jw.key("cache_creation_input_tokens").value(usage.cache_creation_input_tokens);
  jw.key("cache_read_input_tokens").value(usage.cache_read_input_tokens);
  jw.end_object();
  jw.end_object();
  return jw.str();
}

AnthropicUsageSplit split_anthropic_usage(int prompt_tokens, int reused_prefix_tokens, int completion_tokens) {
  const int safe_total = std::max(0, prompt_tokens);
  const int clamped_cached = std::clamp(reused_prefix_tokens, 0, safe_total);
  return AnthropicUsageSplit{
      safe_total - clamped_cached,
      std::max(0, completion_tokens),
      0,
      clamped_cached,
  };
}

std::string format_anthropic_error(std::string_view err_type, std::string_view message) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("type").value("error");
  jw.key("error").begin_object();
  jw.key("type").value(err_type);
  jw.key("message").value(message);
  jw.end_object();
  jw.end_object();
  return jw.str();
}

std::string format_anthropic_sse_event(std::string_view event_name, std::string_view json_data) {
  std::string out;
  out.reserve(event_name.size() + json_data.size() + 20);
  out += "event: ";
  out += event_name;
  out += "\ndata: ";
  out += json_data;
  out += "\n\n";
  return out;
}

// ============================================================================
// 2. OpenAI Responses API (/v1/responses)
// ============================================================================
bool parse_openai_responses_request(const JsonValue& body,
                                    const ResponseStateStore* store,
                                    CanonicalChatRequest& out,
                                    std::string& err_out) {
  out = CanonicalChatRequest{};
  err_out.clear();
  if (!body.is_object()) {
    err_out = "Request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.model = m->str;
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* store_v = body.find("store"); store_v && store_v->is_bool()) out.store_response = store_v->b;
  if (const auto* md = body.find("metadata"); md && md->is_object()) out.metadata_json = md->dump();
  if (const auto* mt = body.find("max_output_tokens"); mt && mt->is_number()) {
    const int64_t mv = mt->as_int64(-1);
    if (mv < 1) {
      err_out = "max_output_tokens must be >= 1";
      return false;
    }
    out.has_max_tokens = true;
    out.max_tokens = static_cast<int>(mv);
  }
  if (const auto* t = body.find("temperature"); t && t->is_number()) {
    out.has_temperature = true;
    out.temperature = static_cast<float>(t->as_double(0.7));
  }
  if (const auto* tp = body.find("top_p"); tp && tp->is_number()) {
    out.has_top_p = true;
    out.top_p = static_cast<float>(tp->as_double(0.95));
  }
  if (const auto* pp = body.find("presence_penalty"); pp && pp->is_number()) {
    const double d = pp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'presence_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    out.has_presence_penalty = true;
    out.presence_penalty = static_cast<float>(d);
  }
  if (const auto* fp = body.find("frequency_penalty"); fp && fp->is_number()) {
    const double d = fp->as_double(0.0);
    if (!std::isfinite(d) || d < -2.0 || d > 2.0) {
      err_out = "'frequency_penalty' must be finite and in [-2.0, 2.0]";
      return false;
    }
    out.has_frequency_penalty = true;
    out.frequency_penalty = static_cast<float>(d);
  }
  if (const auto* re = body.find("reasoning"); re && re->is_object()) {
    if (const auto* eff = re->find("effort"); eff && eff->is_string()) {
      out.has_enable_thinking = true;
      out.enable_thinking = (eff->str != "none" && eff->str != "off");
      if (out.enable_thinking) out.reasoning_effort = eff->str;
    }
  }

  // Optional previous_response_id continuation
  if (const auto* prev = body.find("previous_response_id"); prev && prev->is_string() && !prev->str.empty()) {
    out.previous_response_id = prev->str;
    if (!store) {
      err_out = "previous_response_id store unavailable";
      return false;
    }
    const auto rec = store->get(prev->str);
    if (!rec.has_value()) {
      err_out = "previous_response_id not found: " + prev->str;
      return false;
    }
    out.messages = rec->history;
  }

  // Optional instructions -> system message (replace leading system message if continuing)
  if (const auto* inst = body.find("instructions"); inst && inst->is_string() && !inst->str.empty()) {
    if (!out.messages.empty() && out.messages.front().role == "system") {
      out.messages.front().content = inst->str;
    } else {
      ChatMessage sm;
      sm.role = "system";
      sm.content = inst->str;
      out.messages.insert(out.messages.begin(), std::move(sm));
    }
  }

  // Structured output text.format
  if (const auto* tx = body.find("text"); tx && tx->is_object()) {
    if (const auto* fmt = tx->find("format"); fmt && fmt->is_object()) {
      const std::string ftype = fmt->find("type") ? fmt->find("type")->as_string("text") : "text";
      if (ftype == "json_object") {
        out.json_schema_str = R"({"type":"object"})";
      } else if (ftype == "json_schema") {
        const auto* sch = fmt->find("schema");
        if (!sch || !sch->is_object()) {
          err_out = "text.format json_schema requires 'schema' object";
          return false;
        }
        out.json_schema_str = sch->dump();
      }
    }
  }

  // Tools
  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      const JsonValue* fn = t.find("function");
      const JsonValue& src = (fn && fn->is_object()) ? *fn : t;
      ToolDef td;
      if (const auto* nm = src.find("name"); nm && nm->is_string()) td.name = nm->str;
      if (td.name.empty()) continue;
      if (const auto* ds = src.find("description"); ds && ds->is_string()) td.description = ds->str;
      if (const auto* pm = src.find("parameters"); pm && pm->is_object()) td.parameters = *pm;
      out.tools.push_back(std::move(td));
    }
  }
  if (const auto* ptc = body.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
    out.parallel_tool_calls = ptc->b;
  }
  if (const auto* tc = body.find("tool_choice"); tc && !tc->is_null()) {
    if (tc->is_string()) {
      if (tc->str == "none") out.tool_choice = ToolChoiceMode::None;
      else if (tc->str == "required") out.tool_choice = ToolChoiceMode::Required;
      else out.tool_choice = ToolChoiceMode::Auto;
    } else if (tc->is_object()) {
      const auto* fn = tc->find("function");
      const auto* nm = (fn && fn->is_object()) ? fn->find("name") : tc->find("name");
      if (nm && nm->is_string() && !nm->str.empty()) {
        out.tool_choice = ToolChoiceMode::Named;
        out.forced_tool_name = nm->str;
      }
    }
  }

  // Input (string or item array)
  const auto* inp = body.find("input");
  if (!inp || inp->is_null()) {
    err_out = "input is required";
    return false;
  }
  if (inp->is_string()) {
    ChatMessage um;
    um.role = "user";
    um.content = inp->str;
    out.messages.push_back(std::move(um));
    return true;
  }
  if (!inp->is_array() || inp->arr.empty()) {
    err_out = "input must be a string or a non-empty array of items";
    return false;
  }
  for (const auto& item : inp->arr) {
    if (!item.is_object()) {
      err_out = "each input item must be an object";
      return false;
    }
    const std::string itype = item.find("type") ? item.find("type")->as_string("") : "";
    if (itype == "function_call") {
      ToolCall tc;
      tc.id = item.find("call_id") ? item.find("call_id")->as_string(make_fallback_call_id(0))
                                   : make_fallback_call_id(0);
      tc.name = item.find("name") ? item.find("name")->as_string("") : "";
      if (const auto* ar = item.find("arguments")) {
        tc.arguments = ar->is_string() ? ar->str : ar->dump();
      } else {
        tc.arguments = "{}";
      }
      if (tc.name.empty()) {
        err_out = "function_call input item requires non-empty name";
        return false;
      }
      // Coalesce consecutive function_call items into the preceding assistant turn (matching MoE parity).
      if (!out.messages.empty() && out.messages.back().role == "assistant" &&
          !out.messages.back().tool_calls.empty()) {
        out.messages.back().tool_calls.push_back(std::move(tc));
      } else {
        ChatMessage am;
        am.role = "assistant";
        am.tool_calls.push_back(std::move(tc));
        out.messages.push_back(std::move(am));
      }
    } else if (itype == "function_call_output") {
      ChatMessage tm;
      tm.role = "tool";
      tm.tool_call_id = item.find("call_id") ? item.find("call_id")->as_string("") : "";
      if (tm.tool_call_id.empty()) {
        err_out = "function_call_output item requires call_id";
        return false;
      }
      if (const auto* ov = item.find("output")) {
        tm.content = ov->is_string() ? ov->str : ov->dump();
      }
      out.messages.push_back(std::move(tm));
    } else if (itype == "reasoning") {
      // Skip/attach summary text if present
      continue;
    } else if (itype.empty() || itype == "message") {
      ChatMessage cm;
      cm.role = item.find("role") ? item.find("role")->as_string("user") : "user";
      if (const auto* cv = item.find("content")) {
        if (cv->is_string()) {
          cm.content = cv->str;
        } else if (cv->is_array()) {
          for (const auto& part : cv->arr) {
            if (!part.is_object()) continue;
            const std::string pt = part.find("type") ? part.find("type")->as_string("") : "";
            if (pt == "input_text" || pt == "output_text" || pt == "text") {
              if (const auto* tx = part.find("text"); tx && tx->is_string()) cm.content += tx->str;
            } else if (pt == "input_image" || pt == "image_url") {
              const std::string url = extract_image_url_from_part(part);
              if (!url.empty()) {
                cm.images.push_back(url);
                cm.content += kImagePlaceholderSentinel;
              }
            }
          }
        }
      }
      out.messages.push_back(std::move(cm));
    } else {
      err_out = "unsupported Responses input item type: " + itype;
      return false;
    }
  }
  return true;
}

std::string format_openai_responses_object(const std::string& resp_id,
                                           const std::string& model,
                                           int64_t created_at,
                                           const CanonicalChatResult& res,
                                           std::string_view status_override,
                                           std::string_view previous_response_id,
                                           std::string_view metadata_json,
                                           bool allow_empty_output) {
  const bool is_truncated = (res.finish_reason == "length" || res.hit_max_tokens);
  const std::string status = !status_override.empty()
                                 ? std::string(status_override)
                                 : (is_truncated ? "incomplete" : "completed");
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(resp_id);
  jw.key("object").value("response");
  jw.key("created_at").value(created_at);
  jw.key("status").value(status);
  if (status == "incomplete") {
    jw.key("incomplete_details").begin_object().key("reason").value("max_output_tokens").end_object();
  } else {
    jw.key("incomplete_details").null();
  }
  jw.key("model").value(model);
  if (previous_response_id.empty()) jw.key("previous_response_id").null();
  else jw.key("previous_response_id").value(previous_response_id);
  jw.key("metadata").raw(metadata_json.empty() ? "{}" : metadata_json);
  jw.key("output").begin_array();
  if (!res.reasoning.empty()) {
    jw.begin_object();
    jw.key("id").value("rs_" + resp_id);
    jw.key("type").value("reasoning");
    jw.key("status").value(status);
    jw.key("summary").begin_array();
    jw.begin_object();
    jw.key("type").value("summary_text");
    jw.key("text").value(res.reasoning);
    jw.end_object();
    jw.end_array();
    jw.end_object();
  }
  if (!res.content.empty() || (!allow_empty_output && res.reasoning.empty() && res.tool_calls.empty())) {
    jw.begin_object();
    jw.key("id").value("msg_" + resp_id);
    jw.key("type").value("message");
    jw.key("status").value(status);
    jw.key("role").value("assistant");
    jw.key("content").begin_array();
    jw.begin_object();
    jw.key("type").value("output_text");
    jw.key("text").value(res.content);
    jw.key("annotations").begin_array().end_array();
    jw.end_object();
    jw.end_array();
    jw.end_object();
  }
  for (size_t i = 0; i < res.tool_calls.size(); ++i) {
    const auto& tc = res.tool_calls[i];
    jw.begin_object();
    jw.key("id").value("fc_" + resp_id + "_" + std::to_string(i));
    jw.key("type").value("function_call");
    jw.key("status").value(status);
    jw.key("call_id").value(tc.id.empty() ? make_fallback_call_id(i) : tc.id);
    jw.key("name").value(tc.name);
    jw.key("arguments").value(tc.arguments.empty() ? "{}" : tc.arguments);
    jw.end_object();
  }
  jw.end_array();
  jw.key("output_text").value(res.content);
  const int cached_toks = std::clamp(res.reused_prefix_tokens, 0, std::max(0, res.prompt_tokens));
  const int reason_toks = std::max(0, res.reasoning_tokens);
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(res.prompt_tokens);
  jw.key("input_tokens_details").begin_object().key("cached_tokens").value(cached_toks).end_object();
  jw.key("output_tokens").value(res.completion_tokens);
  jw.key("output_tokens_details").begin_object().key("reasoning_tokens").value(reason_toks).end_object();
  jw.key("total_tokens").value(res.prompt_tokens + res.completion_tokens);
  jw.end_object();
  jw.end_object();
  return jw.str();
}

std::string format_openai_responses_sse_event(std::string_view event_name, std::string_view json_data) {
  return format_anthropic_sse_event(event_name, json_data);
}

ResponsesSseFormatter::ResponsesSseFormatter(std::string resp_id,
                                             std::string model,
                                             int64_t created_at,
                                             std::string previous_response_id,
                                             std::string metadata_json)
    : resp_id_(std::move(resp_id)),
      model_(std::move(model)),
      created_at_(created_at),
      previous_response_id_(std::move(previous_response_id)),
      metadata_json_(std::move(metadata_json)) {}

std::string ResponsesSseFormatter::emit_created() {
  if (created_emitted_) return {};
  created_emitted_ = true;
  CanonicalChatResult empty_r;
  const std::string base = format_openai_responses_object(
      resp_id_, model_, created_at_, empty_r, "in_progress",
      previous_response_id_, metadata_json_, /*allow_empty_output=*/true);
  std::string out;
  {
    vx::JsonWriter ev;
    ev.begin_object().key("type").value("response.created").key("response").raw(base).end_object();
    out += format_openai_responses_sse_event("response.created", ev.str());
  }
  {
    vx::JsonWriter ip;
    ip.begin_object().key("type").value("response.in_progress").key("response").raw(base).end_object();
    out += format_openai_responses_sse_event("response.in_progress", ip.str());
  }
  return out;
}

std::string ResponsesSseFormatter::close_reasoning_if_open(std::string_view final_status) {
  if (reasoning_out_idx_ < 0) return {};
  std::string out;
  const std::string item_id = cur_reasoning_id_;
  {
    vx::JsonWriter d;
    d.begin_object()
        .key("type").value("response.reasoning_summary_text.done")
        .key("item_id").value(item_id)
        .key("output_index").value(reasoning_out_idx_)
        .key("summary_index").value(0)
        .key("text").value(reasoning_acc_)
        .end_object();
    out += format_openai_responses_sse_event("response.reasoning_summary_text.done", d.str());
  }
  {
    vx::JsonWriter done;
    done.begin_object()
        .key("type").value("response.output_item.done")
        .key("output_index").value(reasoning_out_idx_)
        .key("item").begin_object()
        .key("id").value(item_id)
        .key("type").value("reasoning")
        .key("status").value(final_status)
        .key("summary").begin_array()
        .begin_object().key("type").value("summary_text").key("text").value(reasoning_acc_).end_object()
        .end_array()
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.done", done.str());
  }
  CompletedItem ci;
  ci.kind = ItemKind::Reasoning;
  ci.output_index = reasoning_out_idx_;
  ci.id = item_id;
  ci.status = std::string(final_status);
  ci.text = reasoning_acc_;
  completed_items_.push_back(std::move(ci));
  reasoning_out_idx_ = -1;
  cur_reasoning_id_.clear();
  reasoning_acc_.clear();
  return out;
}

std::string ResponsesSseFormatter::close_text_if_open(std::string_view final_status) {
  if (message_out_idx_ < 0) return {};
  std::string out;
  const std::string item_id = cur_message_id_;
  {
    vx::JsonWriter d;
    d.begin_object()
        .key("type").value("response.output_text.done")
        .key("item_id").value(item_id)
        .key("output_index").value(message_out_idx_)
        .key("content_index").value(0)
        .key("text").value(text_acc_)
        .end_object();
    out += format_openai_responses_sse_event("response.output_text.done", d.str());
  }
  {
    vx::JsonWriter done;
    done.begin_object()
        .key("type").value("response.output_item.done")
        .key("output_index").value(message_out_idx_)
        .key("item").begin_object()
        .key("id").value(item_id)
        .key("type").value("message")
        .key("status").value(final_status)
        .key("role").value("assistant")
        .key("content").begin_array()
        .begin_object()
        .key("type").value("output_text")
        .key("text").value(text_acc_)
        .key("annotations").begin_array().end_array()
        .end_object()
        .end_array()
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.done", done.str());
  }
  CompletedItem ci;
  ci.kind = ItemKind::Message;
  ci.output_index = message_out_idx_;
  ci.id = item_id;
  ci.status = std::string(final_status);
  ci.text = text_acc_;
  completed_items_.push_back(std::move(ci));
  message_out_idx_ = -1;
  cur_message_id_.clear();
  text_acc_.clear();
  return out;
}

std::string ResponsesSseFormatter::emit_reasoning_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out = emit_created();
  if (reasoning_out_idx_ < 0) {
    out += close_text_if_open();
    reasoning_out_idx_ = next_output_idx_++;
    const int seq = next_reasoning_seq_++;
    cur_reasoning_id_ = (seq == 0) ? ("rs_" + resp_id_) : ("rs_" + resp_id_ + "_" + std::to_string(seq));
    reasoning_acc_.clear();
    vx::JsonWriter add;
    add.begin_object()
        .key("type").value("response.output_item.added")
        .key("output_index").value(reasoning_out_idx_)
        .key("item").begin_object()
        .key("id").value(cur_reasoning_id_)
        .key("type").value("reasoning")
        .key("status").value("in_progress")
        .key("summary").begin_array().end_array()
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.added", add.str());
  }
  reasoning_acc_.append(delta);
  vx::JsonWriter ev;
  ev.begin_object()
      .key("type").value("response.reasoning_summary_text.delta")
      .key("item_id").value(cur_reasoning_id_)
      .key("output_index").value(reasoning_out_idx_)
      .key("summary_index").value(0)
      .key("delta").value(delta)
      .end_object();
  out += format_openai_responses_sse_event("response.reasoning_summary_text.delta", ev.str());
  return out;
}

std::string ResponsesSseFormatter::emit_text_delta(std::string_view delta) {
  if (delta.empty()) return {};
  std::string out = emit_created();
  if (message_out_idx_ < 0) {
    out += close_reasoning_if_open();
    message_out_idx_ = next_output_idx_++;
    const int seq = next_message_seq_++;
    cur_message_id_ = (seq == 0) ? ("msg_" + resp_id_) : ("msg_" + resp_id_ + "_" + std::to_string(seq));
    text_acc_.clear();
    vx::JsonWriter add;
    add.begin_object()
        .key("type").value("response.output_item.added")
        .key("output_index").value(message_out_idx_)
        .key("item").begin_object()
        .key("id").value(cur_message_id_)
        .key("type").value("message")
        .key("status").value("in_progress")
        .key("role").value("assistant")
        .key("content").begin_array().end_array()
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.added", add.str());
  }
  text_acc_.append(delta);
  total_text_acc_.append(delta);
  vx::JsonWriter ev;
  ev.begin_object()
      .key("type").value("response.output_text.delta")
      .key("item_id").value(cur_message_id_)
      .key("output_index").value(message_out_idx_)
      .key("content_index").value(0)
      .key("delta").value(delta)
      .end_object();
  out += format_openai_responses_sse_event("response.output_text.delta", ev.str());
  return out;
}

std::string ResponsesSseFormatter::emit_tool_call(const ToolCall& tc) {
  std::string out = emit_created();
  out += close_reasoning_if_open();
  out += close_text_if_open();
  const int idx = next_output_idx_++;
  const int tc_seq = next_tool_call_idx_++;
  const std::string item_id = "fc_" + resp_id_ + "_" + std::to_string(tc_seq);
  const std::string call_id = tc.id.empty() ? make_fallback_call_id(static_cast<size_t>(tc_seq)) : tc.id;
  const std::string args = tc.arguments.empty() ? "{}" : tc.arguments;
  {
    vx::JsonWriter add;
    add.begin_object()
        .key("type").value("response.output_item.added")
        .key("output_index").value(idx)
        .key("item").begin_object()
        .key("id").value(item_id)
        .key("type").value("function_call")
        .key("status").value("in_progress")
        .key("call_id").value(call_id)
        .key("name").value(tc.name)
        .key("arguments").value("")
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.added", add.str());
  }
  {
    vx::JsonWriter dl;
    dl.begin_object()
        .key("type").value("response.function_call_arguments.delta")
        .key("item_id").value(item_id)
        .key("output_index").value(idx)
        .key("delta").value(args)
        .end_object();
    out += format_openai_responses_sse_event("response.function_call_arguments.delta", dl.str());
  }
  {
    vx::JsonWriter dn;
    dn.begin_object()
        .key("type").value("response.function_call_arguments.done")
        .key("item_id").value(item_id)
        .key("output_index").value(idx)
        .key("arguments").value(args)
        .end_object();
    out += format_openai_responses_sse_event("response.function_call_arguments.done", dn.str());
  }
  {
    vx::JsonWriter done;
    done.begin_object()
        .key("type").value("response.output_item.done")
        .key("output_index").value(idx)
        .key("item").begin_object()
        .key("id").value(item_id)
        .key("type").value("function_call")
        .key("status").value("completed")
        .key("call_id").value(call_id)
        .key("name").value(tc.name)
        .key("arguments").value(args)
        .end_object()
        .end_object();
    out += format_openai_responses_sse_event("response.output_item.done", done.str());
  }
  CompletedItem ci;
  ci.kind = ItemKind::FunctionCall;
  ci.output_index = idx;
  ci.id = item_id;
  ci.status = "completed";
  ci.call_id = call_id;
  ci.name = tc.name;
  ci.arguments = args;
  completed_items_.push_back(std::move(ci));
  return out;
}

std::string ResponsesSseFormatter::close_open_items_for_completion(const CanonicalChatResult& res) {
  std::string out = emit_created();
  const bool is_inc = (res.finish_reason == "length" || res.hit_max_tokens);
  const char* term_item_status = is_inc ? "incomplete" : "completed";
  out += close_reasoning_if_open(term_item_status);
  out += close_text_if_open(term_item_status);
  return out;
}

std::string ResponsesSseFormatter::build_final_response_json(const CanonicalChatResult& res) const {
  if (completed_items_.empty()) {
    return format_openai_responses_object(resp_id_, model_, created_at_, res, "",
                                          previous_response_id_, metadata_json_, /*allow_empty_output=*/false);
  }
  const bool is_inc = (res.finish_reason == "length" || res.hit_max_tokens);
  const char* status = is_inc ? "incomplete" : "completed";
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("id").value(resp_id_);
  jw.key("object").value("response");
  jw.key("created_at").value(created_at_);
  jw.key("status").value(status);
  if (is_inc) {
    jw.key("incomplete_details").begin_object().key("reason").value("max_output_tokens").end_object();
  } else {
    jw.key("incomplete_details").null();
  }
  jw.key("model").value(model_);
  if (previous_response_id_.empty()) jw.key("previous_response_id").null();
  else jw.key("previous_response_id").value(previous_response_id_);
  jw.key("metadata").raw(metadata_json_.empty() ? "{}" : metadata_json_);
  jw.key("output").begin_array();
  for (size_t i = 0; i < completed_items_.size(); ++i) {
    const auto& ci = completed_items_[i];
    const std::string item_st = (is_inc && i + 1 == completed_items_.size()) ? "incomplete" : ci.status;
    jw.begin_object();
    jw.key("id").value(ci.id);
    if (ci.kind == ItemKind::Reasoning) {
      jw.key("type").value("reasoning");
      jw.key("status").value(item_st);
      jw.key("summary").begin_array();
      jw.begin_object().key("type").value("summary_text").key("text").value(ci.text).end_object();
      jw.end_array();
    } else if (ci.kind == ItemKind::Message) {
      jw.key("type").value("message");
      jw.key("status").value(item_st);
      jw.key("role").value("assistant");
      jw.key("content").begin_array();
      jw.begin_object()
          .key("type").value("output_text")
          .key("text").value(ci.text)
          .key("annotations").begin_array().end_array()
          .end_object();
      jw.end_array();
    } else {
      jw.key("type").value("function_call");
      jw.key("status").value(item_st);
      jw.key("call_id").value(ci.call_id);
      jw.key("name").value(ci.name);
      jw.key("arguments").value(ci.arguments);
    }
    jw.end_object();
  }
  jw.end_array();
  jw.key("output_text").value(!total_text_acc_.empty() ? total_text_acc_ : res.content);
  const int cached_toks = std::clamp(res.reused_prefix_tokens, 0, std::max(0, res.prompt_tokens));
  const int reason_toks = std::max(0, res.reasoning_tokens);
  jw.key("usage").begin_object();
  jw.key("input_tokens").value(res.prompt_tokens);
  jw.key("input_tokens_details").begin_object().key("cached_tokens").value(cached_toks).end_object();
  jw.key("output_tokens").value(res.completion_tokens);
  jw.key("output_tokens_details").begin_object().key("reasoning_tokens").value(reason_toks).end_object();
  jw.key("total_tokens").value(res.prompt_tokens + res.completion_tokens);
  jw.end_object();
  jw.end_object();
  return jw.str();
}

std::string ResponsesSseFormatter::emit_completed(const CanonicalChatResult& res, std::string_view prebuilt_response_json) {
  std::string out = close_open_items_for_completion(res);
  const std::string final_json = prebuilt_response_json.empty()
                                     ? build_final_response_json(res)
                                     : std::string(prebuilt_response_json);
  const bool is_inc = (res.finish_reason == "length" || res.hit_max_tokens);
  const char* term_ev = is_inc ? "response.incomplete" : "response.completed";
  vx::JsonWriter fin;
  fin.begin_object().key("type").value(term_ev).key("response").raw(final_json).end_object();
  out += format_openai_responses_sse_event(term_ev, fin.str());
  return out;
}

bool dispatch_muse_chunk_inline(
    MuseParsedChunk& ch,
    StopSequenceFilter& stop_filter,
    bool parallel_tool_calls,
    CanonicalChatResult& out_res,
    const std::function<bool(std::string_view content_delta, std::string_view reasoning_delta)>& emit_pair,
    const std::function<bool(const ToolCall&)>& emit_tool_call,
    bool is_final_flush,
    bool* stopped_on_single_tool_out) {
  if (!ch.reasoning_delta.empty() && !emit_pair("", ch.reasoning_delta)) return false;
  if (!ch.content_delta.empty()) {
    std::string safe;
    const bool stopped = stop_filter.push(ch.content_delta, safe);
    if (!safe.empty() && !emit_pair(safe, "")) return false;
    if (stopped && !is_final_flush) return false;
  }
  if (!ch.tool_calls.empty()) {
    // Flush any pending stop-filter prefix before switching into a tool call item so `Text A`
    // is completely emitted prior to the inline tool-call event!
    const std::string held = stop_filter.flush();
    if (!held.empty() && !emit_pair(held, "")) return false;
    for (auto& tc : ch.tool_calls) {
      if (!parallel_tool_calls && !out_res.tool_calls.empty()) break;
      out_res.tool_calls.push_back(std::move(tc));
      if (emit_tool_call && !emit_tool_call(out_res.tool_calls.back())) return false;
    }
    if (!parallel_tool_calls && !out_res.tool_calls.empty() && !is_final_flush) {
      if (stopped_on_single_tool_out) *stopped_on_single_tool_out = true;
      return false;
    }
  }
  return true;
}

void finalize_canonical_stop_reason(CanonicalChatResult& out_res,
                                    int generated_tokens,
                                    int max_new_tokens,
                                    bool hit_stop_token,
                                    bool hit_stop_sequence,
                                    bool stopped_on_single_tool,
                                    bool stopped_by_callback) {
  const bool clean_stop = hit_stop_token || hit_stop_sequence || stopped_on_single_tool;
  const bool reached_token_or_ctx_limit =
      !clean_stop && (!stopped_by_callback || (max_new_tokens > 0 && generated_tokens >= max_new_tokens));
  out_res.hit_max_tokens = reached_token_or_ctx_limit;
  if (!out_res.tool_calls.empty()) {
    out_res.finish_reason = "tool_calls";
  } else if (reached_token_or_ctx_limit) {
    out_res.finish_reason = "length";
  } else {
    out_res.finish_reason = "stop";
  }
}

// ============================================================================
// 3. Ollama Compatibility API (/api/*)
// ============================================================================
bool parse_ollama_chat_request(const JsonValue& body,
                               CanonicalChatRequest& out,
                               std::string& err_out) {
  out = CanonicalChatRequest{};
  out.stream = true;  // Ollama defaults to stream=true
  err_out.clear();
  if (!body.is_object()) {
    err_out = "request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.model = m->str;
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* th = body.find("think"); th && !th->is_null()) {
    out.has_enable_thinking = true;
    if (th->is_bool()) out.enable_thinking = th->b;
    else if (th->is_string()) {
      out.enable_thinking = (th->str != "false" && th->str != "none" && th->str != "off");
      if (out.enable_thinking) out.reasoning_effort = th->str;
    }
  }
  if (const auto* opts = body.find("options"); opts && opts->is_object()) {
    parse_ollama_options(*opts, out);
  }
  parse_ollama_format(body, out);

  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) continue;
      const auto* fn = t.find("function");
      if (!fn || !fn->is_object()) continue;
      ToolDef td;
      if (const auto* nm = fn->find("name"); nm && nm->is_string()) td.name = nm->str;
      if (td.name.empty()) continue;
      if (const auto* ds = fn->find("description"); ds && ds->is_string()) td.description = ds->str;
      if (const auto* pm = fn->find("parameters"); pm && pm->is_object()) td.parameters = *pm;
      out.tools.push_back(std::move(td));
    }
  }

  const auto* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    err_out = "messages must be a non-empty array";
    return false;
  }
  for (const auto& m : msgs->arr) {
    if (!m.is_object()) continue;
    ChatMessage cm;
    cm.role = m.find("role") ? m.find("role")->as_string("user") : "user";
    if (const auto* c = m.find("content"); c && c->is_string()) cm.content = c->str;
    if (const auto* th = m.find("thinking"); th && th->is_string()) cm.reasoning_content = th->str;
    if (const auto* tn = m.find("tool_name"); tn && tn->is_string() && !tn->str.empty()) {
      cm.name = tn->str;
    } else if (const auto* nm = m.find("name"); nm && nm->is_string() && !nm->str.empty()) {
      cm.name = nm->str;
    }
    if (const auto* tcid = m.find("tool_call_id"); tcid && tcid->is_string() && !tcid->str.empty()) {
      cm.tool_call_id = tcid->str;
    } else if (const auto* cid = m.find("call_id"); cid && cid->is_string() && !cid->str.empty()) {
      cm.tool_call_id = cid->str;
    }
    if (cm.role == "tool" && cm.name.empty() && !cm.tool_call_id.empty()) {
      for (auto it = out.messages.rbegin(); it != out.messages.rend() && cm.name.empty(); ++it) {
        if (it->role != "assistant") continue;
        for (const auto& tc : it->tool_calls) {
          if (tc.id == cm.tool_call_id && !tc.name.empty()) {
            cm.name = tc.name;
            break;
          }
        }
      }
    }
    if (const auto* imgs = m.find("images"); imgs && imgs->is_array()) {
      std::string prefix;
      for (const auto& im : imgs->arr) {
        if (im.is_string() && !im.str.empty()) {
          const std::string uri = (im.str.rfind("data:", 0) == 0 || im.str.rfind("http", 0) == 0)
                                      ? im.str
                                      : ("data:image/png;base64," + im.str);
          cm.images.push_back(uri);
          prefix += kImagePlaceholderSentinel;
        }
      }
      cm.content = prefix + cm.content;
    }
    if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
      for (size_t i = 0; i < tcs->arr.size(); ++i) {
        const auto& tc_v = tcs->arr[i];
        const auto* fn = tc_v.find("function");
        if (!fn || !fn->is_object()) continue;
        ToolCall ref;
        ref.id = tc_v.find("id") ? tc_v.find("id")->as_string(make_fallback_call_id(i)) : make_fallback_call_id(i);
        ref.name = fn->find("name") ? fn->find("name")->as_string("") : "";
        if (const auto* ar = fn->find("arguments")) {
          ref.arguments = ar->is_string() ? ar->str : ar->dump();
        } else {
          ref.arguments = "{}";
        }
        if (!ref.name.empty()) cm.tool_calls.push_back(std::move(ref));
      }
    }
    out.messages.push_back(std::move(cm));
  }
  return true;
}

bool parse_ollama_generate_request(const JsonValue& body,
                                   CanonicalChatRequest& out,
                                   std::string& err_out) {
  out = CanonicalChatRequest{};
  out.stream = true;  // Ollama defaults to stream=true
  err_out.clear();
  if (!body.is_object()) {
    err_out = "request body must be a JSON object";
    return false;
  }
  if (const auto* m = body.find("model"); m && m->is_string()) out.model = m->str;
  if (const auto* st = body.find("stream"); st && st->is_bool()) out.stream = st->b;
  if (const auto* raw_v = body.find("raw"); raw_v && raw_v->is_bool()) out.raw_prompt = raw_v->b;
  if (const auto* th = body.find("think"); th && !th->is_null()) {
    out.has_enable_thinking = true;
    out.enable_thinking = th->is_bool() ? th->b : (th->as_string("true") != "false");
  }
  if (const auto* opts = body.find("options"); opts && opts->is_object()) {
    parse_ollama_options(*opts, out);
  }
  parse_ollama_format(body, out);

  const std::string prompt = body.find("prompt") ? body.find("prompt")->as_string("") : "";
  if (out.raw_prompt) {
    out.raw_prompt_text = prompt;
    return true;
  }
  if (const auto* sys = body.find("system"); sys && sys->is_string() && !sys->str.empty()) {
    ChatMessage sm;
    sm.role = "system";
    sm.content = sys->str;
    out.messages.push_back(std::move(sm));
  }
  ChatMessage um;
  um.role = "user";
  if (const auto* imgs = body.find("images"); imgs && imgs->is_array()) {
    for (const auto& im : imgs->arr) {
      if (im.is_string() && !im.str.empty()) {
        const std::string uri = (im.str.rfind("data:", 0) == 0 || im.str.rfind("http", 0) == 0)
                                    ? im.str
                                    : ("data:image/png;base64," + im.str);
        um.images.push_back(uri);
        um.content += kImagePlaceholderSentinel;
      }
    }
  }
  um.content += prompt;
  out.messages.push_back(std::move(um));
  return true;
}

std::string format_ollama_version() {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("version").value(std::string(VX_VERSION_STR) + "-" + CX_BRAND_SLUG);
  jw.end_object();
  return jw.str();
}

std::string format_ollama_tags(const std::vector<ModelCatalogInfo>& catalog,
                               const std::string& active_model_id,
                               uint64_t active_size_bytes,
                               const std::string& active_quant,
                               const std::string& active_family) {
  const std::string now = iso8601_utc_now();
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("models").begin_array();
  bool emitted_active = false;
  for (const auto& c : catalog) {
    if (c.id == active_model_id) emitted_active = true;
    jw.begin_object();
    jw.key("name").value(c.id);
    jw.key("model").value(c.id);
    jw.key("modified_at").value(now);
    jw.key("size").value(c.size_bytes > 0 ? c.size_bytes : (c.id == active_model_id ? active_size_bytes : uint64_t{0}));
    jw.key("digest").value("");
    jw.key("details").begin_object();
    jw.key("format").value(c.path.size() >= 5 && c.path.substr(c.path.size() - 5) == ".fitq" ? "fitq" : "gguf");
    jw.key("family").value(c.family.empty() ? (active_family.empty() ? "dense" : active_family) : c.family);
    jw.key("quantization_level").value(c.quantization.empty() ? active_quant : c.quantization);
    jw.end_object();
    jw.end_object();
  }
  if (!emitted_active && !active_model_id.empty()) {
    jw.begin_object();
    jw.key("name").value(active_model_id);
    jw.key("model").value(active_model_id);
    jw.key("modified_at").value(now);
    jw.key("size").value(active_size_bytes);
    jw.key("digest").value("");
    jw.key("details").begin_object();
    jw.key("format").value("gguf");
    jw.key("family").value(active_family.empty() ? "dense" : active_family);
    jw.key("quantization_level").value(active_quant);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
  return jw.str();
}

std::string format_ollama_ps(const std::string& active_model_id,
                             bool loaded,
                             uint64_t vram_bytes,
                             int context_length,
                             const std::string& quant,
                             const std::string& family) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("models").begin_array();
  if (loaded && !active_model_id.empty()) {
    jw.begin_object();
    jw.key("name").value(active_model_id);
    jw.key("model").value(active_model_id);
    jw.key("size").value(vram_bytes);
    jw.key("size_vram").value(vram_bytes);
    jw.key("context_length").value(context_length);
    jw.key("digest").value("");
    jw.key("details").begin_object();
    jw.key("format").value("gguf");
    jw.key("family").value(family.empty() ? "dense" : family);
    jw.key("quantization_level").value(quant);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
  return jw.str();
}

std::string format_ollama_show(const std::string& model_id,
                               const std::string& family,
                               const std::string& quant,
                               int n_layer,
                               int n_embd,
                               int context_length,
                               bool has_vision) {
  const std::string fam = family.empty() ? "dense" : family;
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("details").begin_object();
  jw.key("format").value("gguf");
  jw.key("family").value(fam);
  jw.key("quantization_level").value(quant);
  jw.end_object();
  jw.key("model_info").begin_object();
  jw.key("general.name").value(model_id);
  jw.key("general.architecture").value(fam);
  if (context_length > 0) jw.key(fam + ".context_length").value(context_length);
  if (n_layer > 0) jw.key(fam + ".block_count").value(n_layer);
  if (n_embd > 0) jw.key(fam + ".embedding_length").value(n_embd);
  jw.end_object();
  jw.key("capabilities").begin_array();
  jw.value("completion").value("tools").value("thinking");
  if (has_vision) jw.value("vision");
  jw.end_array();
  jw.end_object();
  return jw.str();
}

std::string format_ollama_chat_response(const std::string& model,
                                        const CanonicalChatResult& res) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  jw.key("content").value(res.content);
  if (!res.reasoning.empty()) jw.key("thinking").value(res.reasoning);
  if (!res.tool_calls.empty()) {
    jw.key("tool_calls").begin_array();
    for (const auto& tc : res.tool_calls) {
      jw.begin_object();
      jw.key("function").begin_object();
      jw.key("name").value(tc.name);
      std::string raw_args = "{}";
      try {
        const auto parsed = JsonValue::parse(tc.arguments);
        if (parsed.is_object()) raw_args = parsed.dump();
      } catch (...) {
      }
      jw.key("arguments").raw(raw_args);
      jw.end_object();
      jw.end_object();
    }
    jw.end_array();
  }
  jw.end_object();
  jw.key("done").value(true);
  jw.key("done_reason").value(res.finish_reason == "length" ? "length" : "stop");
  jw.key("total_duration").value(res.total_duration_ns);
  jw.key("load_duration").value(int64_t{0});
  jw.key("prompt_eval_count").value(res.prompt_tokens);
  jw.key("prompt_eval_duration").value(res.prompt_eval_duration_ns);
  jw.key("eval_count").value(res.completion_tokens);
  jw.key("eval_duration").value(res.eval_duration_ns);
  jw.end_object();
  return jw.str();
}

std::string format_ollama_generate_response(const std::string& model,
                                            const CanonicalChatResult& res) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("response").value(res.content);
  if (!res.reasoning.empty()) jw.key("thinking").value(res.reasoning);
  jw.key("done").value(true);
  jw.key("done_reason").value(res.finish_reason == "length" ? "length" : "stop");
  jw.key("total_duration").value(res.total_duration_ns);
  jw.key("load_duration").value(int64_t{0});
  jw.key("prompt_eval_count").value(res.prompt_tokens);
  jw.key("prompt_eval_duration").value(res.prompt_eval_duration_ns);
  jw.key("eval_count").value(res.completion_tokens);
  jw.key("eval_duration").value(res.eval_duration_ns);
  jw.end_object();
  return jw.str();
}

std::string format_ollama_chat_tool_calls_chunk(const std::string& model,
                                                const std::vector<ToolCall>& tool_calls) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  jw.key("content").value("");
  jw.key("tool_calls").begin_array();
  for (const auto& tc : tool_calls) {
    jw.begin_object();
    jw.key("function").begin_object();
    jw.key("name").value(tc.name);
    std::string raw_args = "{}";
    try {
      const auto parsed = JsonValue::parse(tc.arguments);
      if (parsed.is_object()) raw_args = parsed.dump();
    } catch (...) {
    }
    jw.key("arguments").raw(raw_args);
    jw.end_object();
    jw.end_object();
  }
  jw.end_array();
  jw.end_object();
  jw.key("done").value(false);
  jw.end_object();
  return jw.str();
}

std::string format_ollama_chat_stream_chunk(const std::string& model,
                                            std::string_view content_delta,
                                            std::string_view thinking_delta,
                                            bool done,
                                            const CanonicalChatResult* final_res,
                                            bool include_tool_calls) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("message").begin_object();
  jw.key("role").value("assistant");
  jw.key("content").value(content_delta);
  if (!thinking_delta.empty()) jw.key("thinking").value(thinking_delta);
  if (include_tool_calls && done && final_res && !final_res->tool_calls.empty()) {
    jw.key("tool_calls").begin_array();
    for (const auto& tc : final_res->tool_calls) {
      jw.begin_object();
      jw.key("function").begin_object();
      jw.key("name").value(tc.name);
      std::string raw_args = "{}";
      try {
        const auto parsed = JsonValue::parse(tc.arguments);
        if (parsed.is_object()) raw_args = parsed.dump();
      } catch (...) {
      }
      jw.key("arguments").raw(raw_args);
      jw.end_object();
      jw.end_object();
    }
    jw.end_array();
  }
  jw.end_object();
  jw.key("done").value(done);
  if (done && final_res) {
    jw.key("done_reason").value(final_res->finish_reason == "length" ? "length" : "stop");
    jw.key("total_duration").value(final_res->total_duration_ns);
    jw.key("load_duration").value(int64_t{0});
    jw.key("prompt_eval_count").value(final_res->prompt_tokens);
    jw.key("prompt_eval_duration").value(final_res->prompt_eval_duration_ns);
    jw.key("eval_count").value(final_res->completion_tokens);
    jw.key("eval_duration").value(final_res->eval_duration_ns);
  }
  jw.end_object();
  return jw.str();
}

std::string format_ollama_generate_stream_chunk(const std::string& model,
                                                std::string_view response_delta,
                                                std::string_view thinking_delta,
                                                bool done,
                                                const CanonicalChatResult* final_res) {
  vx::JsonWriter jw;
  jw.begin_object();
  jw.key("model").value(model);
  jw.key("created_at").value(iso8601_utc_now());
  jw.key("response").value(response_delta);
  if (!thinking_delta.empty()) jw.key("thinking").value(thinking_delta);
  jw.key("done").value(done);
  if (done && final_res) {
    jw.key("done_reason").value(final_res->finish_reason == "length" ? "length" : "stop");
    jw.key("total_duration").value(final_res->total_duration_ns);
    jw.key("load_duration").value(int64_t{0});
    jw.key("prompt_eval_count").value(final_res->prompt_tokens);
    jw.key("prompt_eval_duration").value(final_res->prompt_eval_duration_ns);
    jw.key("eval_count").value(final_res->completion_tokens);
    jw.key("eval_duration").value(final_res->eval_duration_ns);
  }
  jw.end_object();
  return jw.str();
}

}  // namespace axd::server
