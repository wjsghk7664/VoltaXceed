#include "serve/openai.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "serve/chat_template.h"
#include "serve/grammar.h"
#include "serve/remote_image.h"
#include "serve/tokenizer.h"
#include "spec/lang_guard.h"
#include "vision/image.h"
#include "vision/vision_model.h"

namespace vx::serve {

using json = nlohmann::ordered_json;

void check_json_nesting_depth(std::string_view s, int max_depth) {
  static constexpr size_t kMaxObjectKeys = 2048;
  static constexpr size_t kMaxTotalObjectKeys = 65536;
  static constexpr size_t kMaxTotalNodes = 524288;
  struct Frame {
    bool is_object = false;
    size_t keys = 0;
    bool expecting_elem = false;
  };
  std::vector<Frame> stack;
  stack.reserve(static_cast<size_t>(std::max(1, max_depth)));
  size_t total_object_keys = 0;
  size_t total_nodes = 0;
  bool in_str = false, esc = false;
  auto bump_node = [&]() {
    if (++total_nodes > kMaxTotalNodes)
      throw std::runtime_error("JSON node count exceeds maximum limit");
  };
  for (char c : s) {
    if (esc) { esc = false; continue; }
    if (c == '\\' && in_str) { esc = true; continue; }
    if (c == '"') {
      if (!in_str && !stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        bump_node();
        stack.back().expecting_elem = false;
      }
      in_str = !in_str;
      continue;
    }
    if (in_str) continue;
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '{' || c == '[') {
      if (!stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        stack.back().expecting_elem = false;
      }
      if (static_cast<int>(stack.size()) + 1 > max_depth)
        throw std::runtime_error("JSON nesting depth exceeds maximum limit (64)");
      bump_node();
      stack.push_back(Frame{c == '{', 0, c == '['});
    } else if (c == '}' || c == ']') {
      if (!stack.empty()) stack.pop_back();
    } else if (c == ':') {
      if (!stack.empty() && stack.back().is_object) {
        if (++stack.back().keys > kMaxObjectKeys)
          throw std::runtime_error("JSON object key count exceeds maximum limit (2048)");
        if (++total_object_keys > kMaxTotalObjectKeys)
          throw std::runtime_error("JSON total object key count exceeds maximum limit");
        bump_node();
      }
    } else if (c == ',') {
      if (!stack.empty() && !stack.back().is_object) {
        stack.back().expecting_elem = true;
      }
    } else {
      if (!stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        bump_node();
        stack.back().expecting_elem = false;
      }
    }
  }
}

// ---- event queue ----------------------------------------------------------------------------------------------------
void EventQueue::push(std::string ev) {
  {
    std::lock_guard lk(mu_);
    if (closed_ || gone_.load(std::memory_order_acquire)) return;
    const size_t sz = ev.size();
    if (max_queued_bytes_ > 0 && ev != "[DONE]" &&
        (sz > max_queued_bytes_ || queued_bytes_ > max_queued_bytes_ - sz)) {
      // VX-11: slow SSE consumer exceeded per-request backlog cap; cancel only this request without blocking scheduler.
      overflowed_.store(true, std::memory_order_release);
      gone_.store(true, std::memory_order_release);
      closed_ = true;
      q_.clear();
      queued_bytes_ = 0;
      cv_.notify_all();
      return;
    }
    queued_bytes_ += sz;
    q_.push_back(std::move(ev));
  }
  cv_.notify_all();
}
void EventQueue::close() {
  {
    std::lock_guard lk(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}
bool EventQueue::pop(std::string& ev, int timeout_ms, bool& timed_out) {
  std::unique_lock lk(mu_);
  timed_out = !cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty() || closed_; });
  if (timed_out) return false;
  if (q_.empty()) return false;  // closed and drained
  ev = std::move(q_.front());
  q_.pop_front();
  queued_bytes_ = (queued_bytes_ >= ev.size()) ? (queued_bytes_ - ev.size()) : 0;
  return true;
}

namespace {

struct ApiError : std::runtime_error {
  int status;
  std::string type, param, code;
  ApiError(int s, const std::string& m, std::string t = "invalid_request_error", std::string p = {}, std::string c = {})
      : std::runtime_error(m), status(s), type(std::move(t)), param(std::move(p)), code(std::move(c)) {}
};

json parse_json_bounded(std::string_view s, int max_depth = 64) {
  check_json_nesting_depth(s, max_depth);
  return json::parse(s.begin(), s.end());
}

std::string dumps_json(const json& j) {
  return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

}  // namespace

struct StoredResponseEntry {
  std::string id;
  std::string model_id;
  json response_obj;
  json history_messages;  // OpenAI Chat messages array including assistant turn
};

class ResponseStore {
 public:
  static constexpr size_t kMaxEntries = 256;

  void put(const std::string& id, std::string model_id, json response_obj, json history_messages) {
    std::lock_guard lk(mu_);
    auto it = map_.find(id);
    if (it != map_.end()) {
      it->second.model_id = std::move(model_id);
      it->second.response_obj = std::move(response_obj);
      it->second.history_messages = std::move(history_messages);
      auto oit = std::find(order_.begin(), order_.end(), id);
      if (oit != order_.end()) order_.erase(oit);
      order_.push_back(id);
      return;
    }
    while (map_.size() >= kMaxEntries && !order_.empty()) {
      const std::string oldest = std::move(order_.front());
      order_.pop_front();
      map_.erase(oldest);
    }
    map_.emplace(id, StoredResponseEntry{id, std::move(model_id), std::move(response_obj), std::move(history_messages)});
    order_.push_back(id);
  }

  std::optional<StoredResponseEntry> get(const std::string& id) const {
    std::lock_guard lk(mu_);
    auto it = map_.find(id);
    if (it == map_.end()) return std::nullopt;
    return it->second;
  }

  bool erase(const std::string& id) {
    std::lock_guard lk(mu_);
    auto it = map_.find(id);
    if (it == map_.end()) return false;
    map_.erase(it);
    auto oit = std::find(order_.begin(), order_.end(), id);
    if (oit != order_.end()) order_.erase(oit);
    return true;
  }

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::string, StoredResponseEntry> map_;
  std::deque<std::string> order_;
};

std::shared_ptr<ResponseStore> make_response_store() {
  return std::make_shared<ResponseStore>();
}

namespace {

// Every reply body is dumped with error_handler_t::replace: invalid UTF-8 in generated text (a byte-level token
// sequence the model left unfinished) becomes U+FFFD instead of failing the request.
HttpReply error_reply(int status, const std::string& msg, const std::string& type = "invalid_request_error",
                      const std::string& param = {}, const std::string& code = {}) {
  json e = {{"error",
             {{"message", msg},
              {"type", type},
              {"param", param.empty() ? json(nullptr) : json(param)},
              {"code", code.empty() ? json(nullptr) : json(code)}}}};
  return HttpReply{status, "application/json", e.dump(-1, ' ', false, json::error_handler_t::replace)};
}

int64_t unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string random_hex(size_t n) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* hex = "0123456789abcdef";
  std::string s(n, '0');
  for (auto& c : s) c = hex[rng() & 15];
  return s;
}

uint64_t random_seed() {
  static thread_local std::mt19937_64 rng = [] {
    std::random_device rd;
    const uint64_t hi = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    const uint64_t lo = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                        static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    std::seed_seq seq{static_cast<uint32_t>(hi >> 32), static_cast<uint32_t>(hi),
                      static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(lo)};
    return std::mt19937_64(seq);
  }();
  return rng();
}

// Length of the longest proper prefix of `marker` that `s` ends with (text to hold back while it may grow into it).
size_t held_prefix(std::string_view s, std::string_view marker) {
  if (marker.empty()) return 0;
  const size_t m = std::min(s.size(), marker.size() - 1);
  for (size_t k = m; k > 0; --k)
    if (s.compare(s.size() - k, k, marker, 0, k) == 0) return k;
  return 0;
}

std::string gbnf_literal(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '\0') throw ApiError(400, "grammar literal must not contain NUL bytes");
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default: o += c;
    }
  }
  return o + "\"";
}

// ---- generated text -> reasoning / content / tool calls ------------------------------------------------------------
struct ToolCall {
  std::string id, name, args;  // args = JSON text
};

enum class Part : uint8_t { Reasoning, Content };

// Splits the raw generated text: stop strings first (held back while they may still match), then reasoning up to
// </think> (or [/THINK] for Mistral v15), content, and tool call blocks (Qwen3.8/Qwen4 XML/JSON <tool_call> or
// Mistral v15 [TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json_args> with incremental argument streaming).
class Router {
 public:
  std::function<void(Part, const std::string&)> on_text;
  std::function<void(int, const std::string&, const std::string&)> on_tool_start;
  std::function<void(int, const std::string&)> on_tool_arg;
  std::function<void(const ToolCall&)> on_tool;

  Router(bool reasoning, bool allow_think_open, bool tools, std::vector<std::string> stops, json tool_defs,
         bool mistral_dialect = false, bool strict_tools = false, int32_t require_tool_token_id = -1,
         int32_t require_think_end_token_id = -1, bool gemma4_dialect = false, bool parallel_tools = true,
         bool hy4_dialect = false, bool muse_dialect = false)
      : state_(muse_dialect
                   ? (reasoning ? State::MuseSelf : (allow_think_open ? State::MuseHeader : State::Content))
                   : (reasoning ? State::Reasoning : (allow_think_open ? State::ThinkProbe : State::Content))),
        tools_(tools),
        parallel_tools_(parallel_tools),
        mistral_dialect_(mistral_dialect),
        gemma4_dialect_(gemma4_dialect),
        hy4_dialect_(hy4_dialect),
        muse_dialect_(muse_dialect),
        strip_think_leading_nl_(reasoning && (gemma4_dialect || hy4_dialect)),
        strict_tools_(strict_tools),
        require_tool_token_id_(require_tool_token_id),
        require_think_end_token_id_(require_think_end_token_id),
        stops_(std::move(stops)),
        defs_(std::move(tool_defs)) {}

  int32_t require_tool_token_id() const { return require_tool_token_id_; }
  int32_t require_think_end_token_id() const { return require_think_end_token_id_; }
  bool is_muse_dialect() const { return muse_dialect_; }
  bool in_reasoning() const { return state_ == State::Reasoning || state_ == State::MuseSelf; }

  void flush_pend_to_route() {
    if (pend_.empty()) return;
    routed_bytes_ += pend_.size();
    route(pend_);
    pend_.clear();
  }

  // Invoked when the exact reasoning-end control token (</think> or [/THINK]) arrives under a lazy strict tool grammar.
  bool feed_think_end_trigger() {
    if (stopped_) return false;
    flush_pend_to_route();
    if (state_ == State::Reasoning) {
      ++fed_bytes_;
      ++routed_bytes_;
      emit(Part::Reasoning, rb_);
      rb_.clear();
      state_ = State::ContentStart;
      require_think_end_token_id_ = -1;
      return true;
    }
    return feed(think_close_tag());
  }

  // Invoked when the single Mistral [TOOL_CALLS] control token ID arrives (matches lazy GBNF trigger token).
  bool feed_tool_trigger() {
    if (stopped_) return false;
    flush_pend_to_route();
    if (!tool_triggered_) {
      if (state_ == State::ThinkProbe || state_ == State::Content || state_ == State::ContentStart) {
        ++fed_bytes_;
        ++routed_bytes_;
        std::string before = (state_ == State::ThinkProbe) ? (think_ws_ + rb_) : rb_;
        think_ws_.clear();
        rb_.clear();
        while (!before.empty() &&
               (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) {
          before.pop_back();
        }
        emit(Part::Content, before);
        reset_tool_state();
        state_ = State::Tool;
        tool_triggered_ = true;
        return true;
      }
      if (state_ == State::Reasoning) {
        // Inside <think>/[THINK]/<|channel>, mentioning the tool tag is reasoning prose, not a real tool call:
        // do NOT consume `tool_triggered_` so the real post-reasoning trigger token still activates cleanly.
        return feed(tool_open_tag());
      }
      tool_triggered_ = true;
    }
    return feed(tool_open_tag());
  }

  // false = a stop string was reached (the text before it has been routed)
  bool feed(const std::string& s) {
    if (stopped_) return false;
    fed_bytes_ += s.size();
    pend_ += s;
    size_t cut = std::string::npos;
    const std::string* hit_st = nullptr;
    for (const auto& st : stops_) {
      if (st.empty()) continue;
      const size_t pos = pend_.find(st);
      if (pos != std::string::npos &&
          (cut == std::string::npos || pos < cut || (pos == cut && hit_st && st.size() > hit_st->size()))) {
        cut = pos;
        hit_st = &st;
      }
    }
    if (cut != std::string::npos) {
      if (hit_st) matched_stop_ = *hit_st;
      stop_cut_bytes_ = pend_.size() - cut;
      routed_bytes_ += cut;
      route(pend_.substr(0, cut));
      pend_.clear();
      stopped_ = true;
      return false;
    }
    size_t hold = 0;
    for (const auto& st : stops_)
      if (!st.empty()) hold = std::max(hold, held_prefix(pend_, st));
    const size_t safe = pend_.size() - hold;
    routed_bytes_ += safe;
    route(pend_.substr(0, safe));
    pend_.erase(0, safe);
    return true;
  }

  bool stopped() const { return stopped_; }
  bool has_stops() const { return !stops_.empty(); }
  size_t fed_bytes() const { return fed_bytes_; }
  size_t routed_bytes() const { return routed_bytes_; }
  size_t stop_cut_bytes() const { return stop_cut_bytes_; }
  const std::string& matched_stop() const { return matched_stop_; }

  void flush() {
    flush_pend_to_route();
    switch (state_) {
      case State::ThinkProbe:
        emit(Part::Content, think_ws_ + rb_);
        think_ws_.clear();
        break;
      case State::Reasoning:
        emit(Part::Reasoning, rb_);
        break;
      case State::Tool:
        flush_tool();
        break;
      case State::MuseHeader:
        if (!muse_saw_tag_ && !rb_.empty()) emit(Part::Content, rb_);
        break;
      case State::MuseSelf:
        emit_muse(Part::Reasoning, rb_);
        break;
      case State::MuseUser:
        emit_muse(Part::Content, rb_);
        break;
      case State::MuseDiscard:
        break;
      default:
        emit(Part::Content, rb_);
        break;
    }
    rb_.clear();
  }

  int tool_calls() const { return n_tools_; }

 private:
  enum class State : uint8_t {
    ThinkProbe,
    Reasoning,
    ContentStart,
    Content,
    Tool,
    MuseHeader,
    MuseSelf,
    MuseUser,
    MuseDiscard,
  };

  void emit_muse(Part p, std::string_view s) {
    if (s.empty()) return;
    if (p == Part::Reasoning) {
      if (!muse_reasoning_seg_started_ && muse_has_emitted_reasoning_) {
        emit(Part::Reasoning, "\n\n");
      }
      emit(Part::Reasoning, std::string(s));
      muse_has_emitted_reasoning_ = true;
      muse_reasoning_seg_started_ = true;
    } else {
      if (!muse_content_seg_started_ && muse_has_emitted_content_) {
        emit(Part::Content, "\n");
      }
      emit(Part::Content, std::string(s));
      muse_has_emitted_content_ = true;
      muse_content_seg_started_ = true;
    }
  }

  static bool muse_prefix_match(std::string_view sv, std::string_view lit) {
    return (sv.size() < lit.size()) ? (lit.compare(0, sv.size(), sv) == 0)
                                    : (sv.compare(0, lit.size(), lit) == 0);
  }
  enum class ToolPhase : uint8_t {
    Header,
    ParamWait,
    ParamStringStream,
    ParamNonString,
    AfterFunc,
    Json,
    MistralHeader,
    MistralArgs,
    Gemma4Call,
    Hy4Call,
    DsmlCalls,
  };

  const std::string& think_open_tag() const {
    static const std::string kQ = "<think>";
    static const std::string kM = "[THINK]";
    static const std::string kG = "<|channel>thought";
    static const std::string kH = "<think:opensource>";
    return hy4_dialect_ ? kH : (gemma4_dialect_ ? kG : (mistral_dialect_ ? kM : kQ));
  }
  const std::string& think_close_tag() const {
    static const std::string kQ = "</think>";
    static const std::string kM = "[/THINK]";
    static const std::string kG = "<channel|>";
    static const std::string kH = "</think:opensource>";
    return hy4_dialect_ ? kH : (gemma4_dialect_ ? kG : (mistral_dialect_ ? kM : kQ));
  }
  const std::string& tool_open_tag() const {
    static const std::string kQ = "<tool_call>";
    static const std::string kM = "[TOOL_CALLS]";
    static const std::string kG = "<|tool_call>";
    static const std::string kH = "<tool_call:opensource>";
    return hy4_dialect_ ? kH : (gemma4_dialect_ ? kG : (mistral_dialect_ ? kM : kQ));
  }

  static std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r')) --e;
    return std::string(sv.substr(b, e - b));
  }

  static std::string json_escape_inner(std::string_view sv) {
    if (sv.empty()) return {};
    const std::string dumped = json(std::string(sv)).dump(-1, ' ', false, json::error_handler_t::replace);
    return dumped.size() >= 2 ? dumped.substr(1, dumped.size() - 2) : std::string();
  }

  void emit(Part p, const std::string& s) {
    if (!s.empty() && on_text) on_text(p, s);
  }

  const json* find_tool_props(const std::string& name) const {
    if (!defs_.is_array()) return nullptr;
    for (const auto& t : defs_) {
      if (!t.is_object()) continue;
      const json& fn = t.contains("function") ? t["function"] : t;
      if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
      if (fn["name"].get<std::string>() == name && fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        return &fn["parameters"]["properties"];
      }
    }
    return nullptr;
  }

  void start_tool_call(const std::string& name, const std::string& custom_id = {}) {
    if (!parallel_tools_ && n_tools_ >= 1) {
      suppressed_tool_ = true;
      tool_started_ = false;
      return;
    }
    suppressed_tool_ = false;
    cur_tc_idx_ = n_tools_;
    cur_tc_ = ToolCall{};
    cur_tc_.id = custom_id.empty() ? ("call_" + random_hex(24)) : custom_id;
    cur_tc_.name = name;
    cur_props_ = find_tool_props(name);
    cur_param_idx_ = 0;
    tool_started_ = true;
    // Under strict_tools_, hold streaming tool_call deltas until finish_tool_call() verifies a complete call.
    if (!strict_tools_ && on_tool_start) on_tool_start(cur_tc_idx_, cur_tc_.id, cur_tc_.name);
  }

  void emit_tool_arg_delta(const std::string& s) {
    if (s.empty() || suppressed_tool_) return;
    cur_tc_.args += s;
    if (!strict_tools_ && on_tool_arg) on_tool_arg(cur_tc_idx_, s);
  }

  const json* find_tool_fn(const std::string& name) const {
    if (!defs_.is_array()) return nullptr;
    for (const auto& t : defs_) {
      if (!t.is_object()) continue;
      const json& fn = t.contains("function") ? t["function"] : t;
      if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
      if (fn["name"].get<std::string>() == name) return &fn;
    }
    return nullptr;
  }

  static bool validate_json_schema_val(const json& val, const json& schema, int depth = 0) {
    if (depth > 32) return false;
    if (schema.is_boolean()) return schema.get<bool>();
    if (!schema.is_object()) return true;
    if (schema.contains("const") && val != schema["const"]) return false;
    if (schema.contains("enum") && schema["enum"].is_array()) {
      bool matched = false;
      for (const auto& e : schema["enum"]) {
        if (val == e) { matched = true; break; }
      }
      if (!matched) return false;
    }
    auto match_single_type = [&](const std::string& tp) -> bool {
      if (tp == "object") return val.is_object();
      if (tp == "array") return val.is_array();
      if (tp == "string") return val.is_string();
      if (tp == "integer") return val.is_number_integer();
      if (tp == "number") return val.is_number();
      if (tp == "boolean") return val.is_boolean();
      if (tp == "null") return val.is_null();
      return false;
    };
    if (schema.contains("type")) {
      const json& t = schema["type"];
      if (t.is_string()) {
        if (!match_single_type(t.get<std::string>())) return false;
      } else if (t.is_array()) {
        bool any = false;
        for (const auto& ti : t) {
          if (ti.is_string() && match_single_type(ti.get<std::string>())) { any = true; break; }
        }
        if (!any) return false;
      }
    }
    if (val.is_object()) {
      if (schema.contains("required") && schema["required"].is_array()) {
        for (const auto& r : schema["required"]) {
          if (r.is_string() && !val.contains(r.get<std::string>())) return false;
        }
      }
      const json* props = (schema.contains("properties") && schema["properties"].is_object()) ? &schema["properties"] : nullptr;
      const bool has_ap = schema.contains("additionalProperties");
      for (const auto& [k, v] : val.items()) {
        if (props && props->contains(k)) {
          if (!validate_json_schema_val(v, (*props)[k], depth + 1)) return false;
        } else if (has_ap) {
          const json& ap = schema["additionalProperties"];
          if (ap.is_boolean()) {
            if (!ap.get<bool>()) return false;
          } else if (ap.is_object()) {
            if (!validate_json_schema_val(v, ap, depth + 1)) return false;
          }
        }
      }
    } else if (val.is_array() && schema.contains("items")) {
      const json& it = schema["items"];
      if (it.is_boolean()) {
        if (!it.get<bool>() && !val.empty()) return false;
      } else if (it.is_object()) {
        for (const auto& el : val) {
          if (!validate_json_schema_val(el, it, depth + 1)) return false;
        }
      }
    }
    return true;
  }

  void finish_tool_call() {
    if (suppressed_tool_) {
      suppressed_tool_ = false;
      tool_started_ = false;
      cur_tc_ = ToolCall{};
      cur_props_ = nullptr;
      cur_param_idx_ = 0;
      cur_param_name_.clear();
      cur_param_type_.clear();
      cur_strip_leading_nl_ = false;
      cur_param_saw_open_tc_ = false;
      g4_raw_body_.clear();
      qwen_raw_body_.clear();
      return;
    }
    if (strict_tools_) {
      bool valid_obj = false;
      try {
        const json parsed = parse_json_bounded(cur_tc_.args);
        valid_obj = parsed.is_object();
        if (valid_obj) {
          const json* fn = find_tool_fn(cur_tc_.name);
          if (!fn) {
            valid_obj = false;
          } else if (fn->contains("parameters") && !(*fn)["parameters"].is_null()) {
            json pschema = (*fn)["parameters"];
            if (pschema.is_object() && !pschema.empty() && !pschema.contains("type") &&
                !pschema.contains("enum") && !pschema.contains("const")) {
              pschema["type"] = "object";
            }
            valid_obj = validate_json_schema_val(parsed, pschema);
          }
        }
      } catch (const std::exception&) {
        valid_obj = false;
      }
      if (valid_obj) {
        if (on_tool_start) on_tool_start(cur_tc_idx_, cur_tc_.id, cur_tc_.name);
        if (!cur_tc_.args.empty() && on_tool_arg) on_tool_arg(cur_tc_idx_, cur_tc_.args);
        ++n_tools_;
        if (on_tool) on_tool(cur_tc_);
      } else if (mistral_dialect_) {
        emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + cur_tc_.args);
      } else if (gemma4_dialect_) {
        emit(Part::Content, "<|tool_call>" + g4_raw_body_ + "<tool_call|>");
      } else if (hy4_dialect_) {
        emit(Part::Content, "<tool_call:opensource>" + g4_raw_body_ + "</tool_call:opensource>");
      } else {
        if (!qwen_raw_body_.empty()) {
          emit(Part::Content, qwen_raw_body_);
        } else {
          emit(Part::Content, "<tool_call>{\"name\":" +
                                  json(cur_tc_.name).dump(-1, ' ', false, json::error_handler_t::replace) +
                                  ",\"arguments\":" + cur_tc_.args + "}</tool_call>");
        }
      }
    } else {
      ++n_tools_;
      if (on_tool) on_tool(cur_tc_);
    }
    tool_started_ = false;
    suppressed_tool_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
    cur_param_saw_open_tc_ = false;
    g4_raw_body_.clear();
    qwen_raw_body_.clear();
  }

  void reset_tool_state() {
    tool_phase_ = hy4_dialect_ ? ToolPhase::Hy4Call
                               : (gemma4_dialect_ ? ToolPhase::Gemma4Call
                                                  : (mistral_dialect_ ? ToolPhase::MistralHeader : ToolPhase::Header));
    tool_started_ = false;
    suppressed_tool_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
    cur_param_saw_open_tc_ = false;
    m_json_depth_ = 0;
    m_json_started_ = false;
    m_json_in_str_ = false;
    m_json_esc_ = false;
    m_raw_hdr_.clear();
    g4_raw_body_.clear();
    qwen_raw_body_.clear();
  }

  void emit_non_string_value(std::string v) {
    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
    if (!v.empty() && v.back() == '\n') v.pop_back();
    try {
      const json val = parse_json_bounded(v);
      emit_tool_arg_delta(val.dump(-1, ' ', false, json::error_handler_t::replace));
    } catch (const std::exception&) {
      emit_tool_arg_delta(json(v).dump(-1, ' ', false, json::error_handler_t::replace));
    }
  }

  static bool parse_json_call(const std::string& body, ToolCall& tc) {
    size_t b = 0, e = body.size();
    while (b < e && (body[b] == ' ' || body[b] == '\t' || body[b] == '\n' || body[b] == '\r')) ++b;
    while (e > b && (body[e - 1] == ' ' || body[e - 1] == '\t' || body[e - 1] == '\n' || body[e - 1] == '\r')) --e;
    if (b >= e || body[b] != '{') return false;
    try {
      const json j = parse_json_bounded(std::string_view(body.data() + b, e - b));
      if (!j.is_object()) return false;
      const json& fn = (j.contains("function") && j["function"].is_object()) ? j["function"] : j;
      if (!fn.contains("name") || !fn["name"].is_string()) return false;
      const std::string name = fn["name"].get<std::string>();
      if (name.empty()) return false;
      json args = json::object();
      if (fn.contains("arguments") && !fn["arguments"].is_null()) {
        if (fn["arguments"].is_object()) {
          args = fn["arguments"];
        } else if (fn["arguments"].is_string()) {
          const std::string s = fn["arguments"].get<std::string>();
          if (!s.empty()) {
            const json parsed = parse_json_bounded(s);
            if (!parsed.is_object()) return false;
            args = parsed;
          }
        } else {
          return false;
        }
      }
      tc.name = name;
      tc.args = args.dump(-1, ' ', false, json::error_handler_t::replace);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }

  // Recursive-descent parser for Gemma 4 native tool-call DSL:
  //   call:NAME{k:<|"|>v<|"|>,n:42,b:true,arr:[1,2],obj:{x:<|"|>y<|"|>}}
  static bool parse_gemma4_tool_call(const std::string& body, ToolCall& tc) {
    static constexpr std::string_view kQuote = "<|\"|>";
    const size_t n = body.size();
    size_t i = 0;
    auto skip_ws = [&]() {
      while (i < n && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) ++i;
    };
    skip_ws();
    if (i < n && body[i] == '{') return parse_json_call(body, tc);
    if (n - i >= 5 && body.compare(i, 5, "call:") == 0) i += 5;
    skip_ws();
    const size_t name_start = i;
    while (i < n && body[i] != '{' && body[i] != ' ' && body[i] != '\t' && body[i] != '\r' && body[i] != '\n') ++i;
    const std::string name = body.substr(name_start, i - name_start);
    if (name.empty()) return false;
    skip_ws();
    if (i >= n) {
      tc.name = name;
      tc.args = "{}";
      return true;
    }
    if (body[i] != '{') return false;

    int depth = 0;
    constexpr int kMaxDepth = 64;
    std::function<bool(json&)> parse_val;
    std::function<bool(std::string&)> parse_str = [&](std::string& out) -> bool {
      if (n - i >= kQuote.size() && body.compare(i, kQuote.size(), kQuote) == 0) {
        i += kQuote.size();
        const size_t end = body.find(kQuote, i);
        if (end == std::string::npos) return false;
        out.assign(body.data() + i, end - i);
        i = end + kQuote.size();
        return true;
      }
      if (i < n && body[i] == '"') {
        const size_t st = i++;
        bool esc = false;
        while (i < n) {
          const char ch = body[i++];
          if (esc) { esc = false; continue; }
          if (ch == '\\') { esc = true; continue; }
          if (ch == '"') {
            try {
              out = json::parse(body.data() + st, body.data() + i).get<std::string>();
              return true;
            } catch (const std::exception&) {
              return false;
            }
          }
        }
        return false;
      }
      return false;
    };

    auto parse_obj = [&](json& out) -> bool {
      if (i >= n || body[i] != '{' || ++depth > kMaxDepth) return false;
      ++i;
      out = json::object();
      skip_ws();
      if (i < n && body[i] == '}') {
        ++i;
        --depth;
        return true;
      }
      for (;;) {
        skip_ws();
        std::string key;
        if (!parse_str(key)) {
          const size_t ks = i;
          while (i < n && body[i] != ':' && body[i] != '}' && body[i] != ',') ++i;
          key = trim_ws(std::string_view(body.data() + ks, i - ks));
        }
        if (key.empty()) return false;
        skip_ws();
        if (i >= n || body[i] != ':') return false;
        ++i;
        json val;
        if (!parse_val(val)) return false;
        out[std::move(key)] = std::move(val);
        skip_ws();
        if (i < n && body[i] == ',') {
          ++i;
          continue;
        }
        if (i < n && body[i] == '}') {
          ++i;
          --depth;
          return true;
        }
        return false;
      }
    };

    auto parse_arr = [&](json& out) -> bool {
      if (i >= n || body[i] != '[' || ++depth > kMaxDepth) return false;
      ++i;
      out = json::array();
      skip_ws();
      if (i < n && body[i] == ']') {
        ++i;
        --depth;
        return true;
      }
      for (;;) {
        json elem;
        if (!parse_val(elem)) return false;
        out.push_back(std::move(elem));
        skip_ws();
        if (i < n && body[i] == ',') {
          ++i;
          continue;
        }
        if (i < n && body[i] == ']') {
          ++i;
          --depth;
          return true;
        }
        return false;
      }
    };

    parse_val = [&](json& out) -> bool {
      skip_ws();
      if (i >= n) return false;
      std::string s;
      if (parse_str(s)) {
        out = std::move(s);
        return true;
      }
      if (body[i] == '{') return parse_obj(out);
      if (body[i] == '[') return parse_arr(out);
      const size_t st = i;
      while (i < n && body[i] != ',' && body[i] != '}' && body[i] != ']') ++i;
      const std::string tok = trim_ws(std::string_view(body.data() + st, i - st));
      if (tok.empty()) return false;
      if (tok == "true") { out = true; return true; }
      if (tok == "false") { out = false; return true; }
      if (tok == "null") { out = nullptr; return true; }
      try {
        const json parsed = json::parse(tok);
        if (parsed.is_number()) {
          out = parsed;
          return true;
        }
      } catch (const std::exception&) {
      }
      out = tok;
      return true;
    };

    json args;
    if (!parse_obj(args)) return false;
    skip_ws();
    if (i != n) return false;
    tc.name = name;
    tc.args = args.dump(-1, ' ', false, json::error_handler_t::replace);
    return true;
  }

  // Parser for Tencent Hy4.1-flash native tool-call XML:
  //   NAME<arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VAL</arg_value:opensource>...
  // Also accepts JSON object fallback `{ "name": ..., "arguments": ... }`.
  static bool parse_hy4_tool_call(const std::string& body, ToolCall& tc) {
    static constexpr std::string_view kAkOpen = "<arg_key:opensource>";
    static constexpr std::string_view kAkClose = "</arg_key:opensource>";
    static constexpr std::string_view kAvOpen = "<arg_value:opensource>";
    static constexpr std::string_view kAvClose = "</arg_value:opensource>";
    const std::string trimmed = trim_ws(body);
    if (trimmed.empty()) return false;
    if (trimmed[0] == '{') return parse_json_call(trimmed, tc);
    const size_t first_key = trimmed.find(kAkOpen);
    if (first_key == std::string::npos) {
      tc.name = trimmed;
      tc.args = "{}";
      return !tc.name.empty();
    }
    tc.name = trim_ws(std::string_view(trimmed.data(), first_key));
    if (tc.name.empty()) return false;
    json args = json::object();
    size_t pos = first_key;
    while (pos < trimmed.size()) {
      const size_t ko = trimmed.find(kAkOpen, pos);
      if (ko == std::string::npos) break;
      const size_t kc = trimmed.find(kAkClose, ko + kAkOpen.size());
      if (kc == std::string::npos) return false;
      const std::string key = trim_ws(std::string_view(trimmed.data() + ko + kAkOpen.size(), kc - (ko + kAkOpen.size())));
      const size_t vo = trimmed.find(kAvOpen, kc + kAkClose.size());
      if (vo == std::string::npos) return false;
      const size_t vc = trimmed.find(kAvClose, vo + kAvOpen.size());
      if (vc == std::string::npos) return false;
      const std::string raw_val = trimmed.substr(vo + kAvOpen.size(), vc - (vo + kAvOpen.size()));
      if (!key.empty()) {
        try {
          args[key] = parse_json_bounded(raw_val);
        } catch (const std::exception&) {
          args[key] = raw_val;
        }
      }
      pos = vc + kAvClose.size();
    }
    tc.args = args.dump(-1, ' ', false, json::error_handler_t::replace);
    return true;
  }

  // P1-2: Parser for DeepSeek-V4.1 native DSML tool calls:
  //   <｜DSML｜( )?(calls|function_calls)>
  //     <｜DSML｜( )?invoke name="TOOL_NAME">
  //       <｜DSML｜( )?parameter name="PARAM" string="true|false">VAL</｜DSML｜( )?parameter>
  //     </｜DSML｜( )?invoke>
  //   </｜DSML｜( )?(calls|function_calls)>
  static std::string extract_dsml_attr(std::string_view attrs, std::string_view key) {
    size_t p = 0;
    while (p < attrs.size()) {
      const size_t hit = attrs.find(key, p);
      if (hit == std::string_view::npos) return {};
      const bool boundary_ok =
          (hit == 0 || attrs[hit - 1] == ' ' || attrs[hit - 1] == '\t' || attrs[hit - 1] == '\n' || attrs[hit - 1] == '\r');
      size_t q = hit + key.size();
      while (q < attrs.size() && (attrs[q] == ' ' || attrs[q] == '\t')) ++q;
      if (boundary_ok && q < attrs.size() && attrs[q] == '=') {
        ++q;
        while (q < attrs.size() && (attrs[q] == ' ' || attrs[q] == '\t')) ++q;
        if (q < attrs.size() && (attrs[q] == '"' || attrs[q] == '\'')) {
          const char quote = attrs[q++];
          const size_t end = attrs.find(quote, q);
          if (end != std::string_view::npos) return std::string(attrs.substr(q, end - q));
        }
      }
      p = hit + 1;
    }
    return {};
  }

  static bool find_dsml_tag(std::string_view s, size_t from, bool closing, std::string_view kind,
                            size_t& tag_beg, size_t& attrs_beg, size_t& tag_end) {
    static constexpr std::string_view kOpenPfx = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
    static constexpr std::string_view kClosePfx = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
    const std::string_view pfx = closing ? kClosePfx : kOpenPfx;
    size_t pos = from;
    while (pos < s.size()) {
      const size_t p = s.find(pfx, pos);
      if (p == std::string_view::npos) return false;
      size_t k = p + pfx.size();
      while (k < s.size() && s[k] == ' ') ++k;
      if (k + kind.size() <= s.size() && s.compare(k, kind.size(), kind) == 0) {
        const size_t after = k + kind.size();
        if (after < s.size() && (s[after] == '>' || s[after] == ' ' || s[after] == '\t' || s[after] == '\r' || s[after] == '\n')) {
          const size_t gt = s.find('>', after);
          if (gt == std::string_view::npos) return false;
          tag_beg = p;
          attrs_beg = after;
          tag_end = gt + 1;
          return true;
        }
      }
      pos = p + pfx.size();
    }
    return false;
  }

  static bool find_dsml_calls_open(std::string_view s, size_t& tag_beg, size_t& tag_end) {
    size_t b1 = std::string_view::npos, a1 = 0, e1 = 0;
    size_t b2 = std::string_view::npos, a2 = 0, e2 = 0;
    const bool ok1 = find_dsml_tag(s, 0, false, "calls", b1, a1, e1);
    const bool ok2 = find_dsml_tag(s, 0, false, "function_calls", b2, a2, e2);
    if (!ok1 && !ok2) return false;
    if (ok1 && (!ok2 || b1 <= b2)) {
      tag_beg = b1;
      tag_end = e1;
    } else {
      tag_beg = b2;
      tag_end = e2;
    }
    return true;
  }

  static bool find_dsml_calls_close(std::string_view s, size_t& tag_beg, size_t& tag_end) {
    size_t b1 = std::string_view::npos, a1 = 0, e1 = 0;
    size_t b2 = std::string_view::npos, a2 = 0, e2 = 0;
    const bool ok1 = find_dsml_tag(s, 0, true, "calls", b1, a1, e1);
    const bool ok2 = find_dsml_tag(s, 0, true, "function_calls", b2, a2, e2);
    if (!ok1 && !ok2) return false;
    if (ok1 && (!ok2 || b1 <= b2)) {
      tag_beg = b1;
      tag_end = e1;
    } else {
      tag_beg = b2;
      tag_end = e2;
    }
    return true;
  }

  static bool parse_dsml_calls(std::string_view body, std::vector<ToolCall>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < body.size()) {
      size_t ib = 0, ia = 0, ie = 0;
      if (!find_dsml_tag(body, pos, false, "invoke", ib, ia, ie)) break;
      const std::string_view inv_attrs = body.substr(ia, (ie > ia + 1) ? (ie - 1 - ia) : 0);
      const std::string fn_name = extract_dsml_attr(inv_attrs, "name");
      size_t cb = 0, ca = 0, ce = 0;
      const bool has_close = find_dsml_tag(body, ie, true, "invoke", cb, ca, ce);
      if (!has_close) {
        // Unclosed <invoke> indicates a truncated tool call (e.g. max_tokens cut); do not fabricate a completed call.
        out.clear();
        return false;
      }
      const std::string_view inv_body = body.substr(ie, cb - ie);
      pos = ce;
      if (fn_name.empty()) continue;

      json args = json::object();
      size_t ppos = 0;
      bool truncated_param = false;
      while (ppos < inv_body.size()) {
        size_t pb = 0, pa = 0, pe = 0;
        if (!find_dsml_tag(inv_body, ppos, false, "parameter", pb, pa, pe)) break;
        const std::string_view pattrs = inv_body.substr(pa, (pe > pa + 1) ? (pe - 1 - pa) : 0);
        const std::string pname = extract_dsml_attr(pattrs, "name");
        const std::string pstr = extract_dsml_attr(pattrs, "string");
        size_t pcb = 0, pca = 0, pce = 0;
        if (!find_dsml_tag(inv_body, pe, true, "parameter", pcb, pca, pce)) {
          truncated_param = true;
          break;
        }
        std::string raw_val(inv_body.substr(pe, pcb - pe));
        ppos = pce;
        if (pname.empty()) continue;
        if (pstr == "true") {
          args[pname] = raw_val;
        } else {
          try {
            args[pname] = parse_json_bounded(trim_ws(raw_val));
          } catch (const std::exception&) {
            args[pname] = raw_val;
          }
        }
      }
      if (truncated_param) {
        out.clear();
        return false;
      }
      ToolCall tc;
      tc.name = fn_name;
      tc.args = args.dump(-1, ' ', false, json::error_handler_t::replace);
      out.push_back(std::move(tc));
    }
    return !out.empty();
  }

  enum class ParamCloseKind : uint8_t { None, ParamTag, OuterClose };
  struct ParamCloseMatch {
    ParamCloseKind kind = ParamCloseKind::None;
    size_t value_end = std::string::npos;
    size_t consume_end = std::string::npos;
    size_t hold_from = std::string::npos;
  };

  static bool is_xml_ws(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
  }

  static size_t skip_xml_ws(const std::string& s, size_t i) {
    while (i < s.size() && is_xml_ws(s[i])) ++i;
    return i;
  }

  static size_t strip_opt_nl_pos(const std::string& s, size_t pos) {
    return (pos > 0 && s[pos - 1] == '\n') ? (pos - 1) : pos;
  }

  // Unified parameter-close scanner shared by ParamStringStream, ParamNonString, and flush_tool().
  // Explicit `</parameter>` always takes precedence over inner XML tags (e.g. `<function>...</function>`).
  // Missing-`</parameter>` recovery never runs in `strict_tools_` mode; in non-strict mode it triggers
  // only on a confirmed outer closing boundary (`</function>\s*</tool_call>\s*<tool_call>` or
  // `</tool_call>\s*<tool_call>` when no `<tool_call>` was opened inside the parameter value) or at EOF.
  ParamCloseMatch scan_param_close(bool eof) const {
    static const std::string close_p = "</parameter>";
    static const std::string close_fn = "</function>";
    static const std::string close_tc = "</tool_call>";
    static const std::string open_tc = "<tool_call>";

    const size_t ve = rb_.find(close_p);
    if (strict_tools_) {
      if (ve != std::string::npos) {
        return {ParamCloseKind::ParamTag, ve, ve + close_p.size(), std::string::npos};
      }
      return {};
    }

    const size_t limit = (ve != std::string::npos) ? ve : rb_.size();
    const size_t first_open_tc = cur_param_saw_open_tc_ ? 0 : rb_.find(open_tc);
    size_t hold_from = std::string::npos;

    size_t pos = 0;
    while (pos < limit) {
      const size_t fn_e = rb_.find(close_fn, pos);
      const size_t tc_e = rb_.find(close_tc, pos);
      const size_t p = std::min(fn_e, tc_e);
      if (p == std::string::npos || p >= limit) break;

      const bool has_inner_open_tc = cur_param_saw_open_tc_ || (first_open_tc != std::string::npos && first_open_tc < p);
      if (p == fn_e) {
        const size_t after_fn = skip_xml_ws(rb_, p + close_fn.size());
        if (after_fn == rb_.size()) {
          if (eof) return {ParamCloseKind::OuterClose, p, after_fn, std::string::npos};
          if (hold_from == std::string::npos) hold_from = strip_opt_nl_pos(rb_, p);
          break;
        }
        if (rb_.compare(after_fn, close_tc.size(), close_tc) == 0) {
          const size_t after_tc = skip_xml_ws(rb_, after_fn + close_tc.size());
          if (!has_inner_open_tc &&
              after_tc + open_tc.size() <= rb_.size() &&
              rb_.compare(after_tc, open_tc.size(), open_tc) == 0) {
            return {ParamCloseKind::OuterClose, p, after_tc, std::string::npos};
          }
          if (eof && (!has_inner_open_tc || after_tc == rb_.size())) {
            return {ParamCloseKind::OuterClose, p, after_tc, std::string::npos};
          }
          if (hold_from == std::string::npos) hold_from = strip_opt_nl_pos(rb_, p);
          pos = after_fn + close_tc.size();
          continue;
        }
        if (!eof && rb_.size() - after_fn < close_tc.size() &&
            close_tc.compare(0, rb_.size() - after_fn, rb_, after_fn, rb_.size() - after_fn) == 0) {
          if (hold_from == std::string::npos) hold_from = strip_opt_nl_pos(rb_, p);
          break;
        }
        pos = p + close_fn.size();
        continue;
      } else {
        const size_t after_tc = skip_xml_ws(rb_, p + close_tc.size());
        if (!has_inner_open_tc &&
            after_tc + open_tc.size() <= rb_.size() &&
            rb_.compare(after_tc, open_tc.size(), open_tc) == 0) {
          return {ParamCloseKind::OuterClose, p, after_tc, std::string::npos};
        }
        if (eof && (!has_inner_open_tc || after_tc == rb_.size())) {
          return {ParamCloseKind::OuterClose, p, after_tc, std::string::npos};
        }
        if (hold_from == std::string::npos) hold_from = strip_opt_nl_pos(rb_, p);
        pos = p + close_tc.size();
        continue;
      }
    }

    if (ve != std::string::npos) {
      return {ParamCloseKind::ParamTag, ve, ve + close_p.size(), std::string::npos};
    }
    return {ParamCloseKind::None, std::string::npos, std::string::npos, hold_from};
  }

  void flush_tool() {
    if (tool_phase_ == ToolPhase::Gemma4Call) {
      ToolCall tc;
      if (!strict_tools_ && parse_gemma4_tool_call(rb_, tc)) {
        start_tool_call(tc.name);
        emit_tool_arg_delta(tc.args);
        finish_tool_call();
      } else {
        emit(Part::Content, "<|tool_call>" + rb_);
      }
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::Hy4Call) {
      ToolCall tc;
      if (!strict_tools_ && parse_hy4_tool_call(rb_, tc)) {
        g4_raw_body_ = rb_;
        start_tool_call(tc.name);
        emit_tool_arg_delta(tc.args);
        finish_tool_call();
      } else {
        emit(Part::Content, "<tool_call:opensource>" + rb_);
      }
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::DsmlCalls) {
      std::vector<ToolCall> tcs;
      if (!strict_tools_ && parse_dsml_calls(rb_, tcs)) {
        for (const auto& tc : tcs) {
          start_tool_call(tc.name);
          emit_tool_arg_delta(tc.args);
          finish_tool_call();
        }
      } else {
        emit(Part::Content, dsml_open_raw_ + rb_);
      }
      dsml_open_raw_.clear();
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::MistralHeader) {
      emit(Part::Content, "[TOOL_CALLS]" + rb_);
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::MistralArgs) {
      if (tool_started_) {
        if (strict_tools_) {
          // Strict mode never finalizes an unclosed/truncated tool call into tool_calls; emit raw text as content.
          emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + cur_tc_.args + rb_);
        } else {
          if (!m_json_started_) {
            const std::string raw = trim_ws(rb_);
            emit_tool_arg_delta(raw.empty() ? "{}" : raw);
          } else if (!rb_.empty()) {
            emit_tool_arg_delta(rb_);
          }
          finish_tool_call();
        }
      }
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::Header) {
      emit(Part::Content, "<tool_call>" + rb_);
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::Json) {
      ToolCall tc;
      if (parse_json_call(rb_, tc)) {
        if (strict_tools_) qwen_raw_body_ = "<tool_call>" + rb_;
        start_tool_call(tc.name);
        emit_tool_arg_delta(tc.args);
        finish_tool_call();
      } else {
        emit(Part::Content, "<tool_call>" + rb_);
      }
      reset_tool_state();
      return;
    }
    if (tool_started_) {
      if (strict_tools_) {
        // Strict mode must not synthesize closing syntax for a truncated tool call.
        reset_tool_state();
        return;
      }
      if (tool_phase_ == ToolPhase::ParamStringStream) {
        if (cur_strip_leading_nl_ && !rb_.empty()) {
          if (rb_[0] == '\n') rb_.erase(0, 1);
          cur_strip_leading_nl_ = false;
        }
        const ParamCloseMatch m = scan_param_close(/*eof=*/true);
        if (m.kind == ParamCloseKind::OuterClose) {
          std::string chunk = rb_.substr(0, m.value_end);
          if (!chunk.empty() && chunk.back() == '\n') chunk.pop_back();
          if (!chunk.empty()) emit_tool_arg_delta(json_escape_inner(chunk));
          emit_tool_arg_delta("\"");
          emit_tool_arg_delta("}");
          const std::string trailing = (m.consume_end < rb_.size()) ? rb_.substr(m.consume_end) : std::string();
          finish_tool_call();
          reset_tool_state();
          if (!trailing.empty()) emit(Part::Content, trailing);
          return;
        }
        if (!rb_.empty()) emit_tool_arg_delta(json_escape_inner(rb_));
        emit_tool_arg_delta("\"");
      } else if (tool_phase_ == ToolPhase::ParamNonString) {
        const ParamCloseMatch m = scan_param_close(/*eof=*/true);
        if (m.kind == ParamCloseKind::OuterClose) {
          std::string v = rb_.substr(0, m.value_end);
          const std::string trailing = (m.consume_end < rb_.size()) ? rb_.substr(m.consume_end) : std::string();
          emit_non_string_value(std::move(v));
          emit_tool_arg_delta("}");
          finish_tool_call();
          reset_tool_state();
          if (!trailing.empty()) emit(Part::Content, trailing);
          return;
        }
        emit_non_string_value(rb_);
      }
      emit_tool_arg_delta("}");
      finish_tool_call();
    }
    reset_tool_state();
  }

  void route(const std::string& text) {
    rb_ += text;
    for (;;) {
      switch (state_) {
        case State::ThinkProbe: {
          size_t k = 0;
          while (k < rb_.size() && (rb_[k] == '\n' || rb_[k] == '\r' || rb_[k] == ' ' || rb_[k] == '\t')) ++k;
          if (k > 0) {
            think_ws_.append(rb_, 0, k);
            rb_.erase(0, k);
          }
          if (rb_.empty()) return;
          const std::string& open_think = think_open_tag();
          if (gemma4_dialect_) {
            static const std::string kG4Empty = "<|channel><channel|>";
            if (rb_.size() < kG4Empty.size() && kG4Empty.compare(0, rb_.size(), rb_) == 0 &&
                rb_.size() > 10 && open_think.compare(0, rb_.size(), rb_) != 0) {
              return;
            }
            if (rb_.size() >= kG4Empty.size() && rb_.compare(0, kG4Empty.size(), kG4Empty) == 0) {
              think_ws_.clear();
              rb_.erase(0, kG4Empty.size());
              state_ = State::ContentStart;
              continue;
            }
          }
          if (rb_.size() < open_think.size()) {
            if (open_think.compare(0, rb_.size(), rb_) == 0) return;  // wait for full <think> / [THINK]
            rb_.insert(0, think_ws_);
            think_ws_.clear();
            state_ = State::Content;
            continue;
          }
          if (rb_.compare(0, open_think.size(), open_think) == 0) {
            think_ws_.clear();
            rb_.erase(0, open_think.size());
            strip_think_leading_nl_ = gemma4_dialect_ || hy4_dialect_;
            state_ = State::Reasoning;
            continue;
          }
          rb_.insert(0, think_ws_);
          think_ws_.clear();
          state_ = State::Content;
          continue;
        }
        case State::Reasoning: {
          if (strip_think_leading_nl_ && !rb_.empty()) {
            if (rb_[0] == '\r') {
              if (rb_.size() == 1) return;
              if (rb_[1] == '\n') rb_.erase(0, 2);
              else rb_.erase(0, 1);
            } else if (rb_[0] == '\n') {
              rb_.erase(0, 1);
            }
            strip_think_leading_nl_ = false;
            if (rb_.empty()) return;
          }
          if (require_think_end_token_id_ >= 0) {
            emit(Part::Reasoning, rb_);
            rb_.clear();
            return;
          }
          const std::string& end = think_close_tag();
          const size_t p = rb_.find(end);
          if (p != std::string::npos) {
            emit(Part::Reasoning, rb_.substr(0, p));
            rb_.erase(0, p + end.size());
            state_ = State::ContentStart;
            continue;
          }
          const size_t h = held_prefix(rb_, end);
          emit(Part::Reasoning, rb_.substr(0, rb_.size() - h));
          rb_.erase(0, rb_.size() - h);
          return;
        }
        case State::ContentStart: {
          size_t k = 0;
          while (k < rb_.size() && (rb_[k] == '\n' || rb_[k] == '\r' || rb_[k] == ' ')) ++k;
          rb_.erase(0, k);
          if (rb_.empty()) return;
          state_ = State::Content;
          continue;
        }
        case State::Content: {
          if (!tools_ || (require_tool_token_id_ >= 0 && !tool_triggered_)) {
            emit(Part::Content, rb_);
            rb_.clear();
            return;
          }
          const std::string& open = tool_open_tag();
          if (hy4_dialect_) {
            static const std::string kHy4WrapOpen = "<tool_calls:opensource>";
            static const std::string kHy4WrapClose = "</tool_calls:opensource>";
            for (const std::string* w : {&kHy4WrapOpen, &kHy4WrapClose}) {
              for (size_t wp = rb_.find(*w); wp != std::string::npos; wp = rb_.find(*w)) {
                rb_.erase(wp, w->size());
              }
            }
          }
          const size_t p = rb_.find(open);
          size_t dsml_beg = std::string_view::npos, dsml_end = 0;
          const bool has_dsml = !strict_tools_ && find_dsml_calls_open(rb_, dsml_beg, dsml_end);
          if (has_dsml && (p == std::string::npos || dsml_beg < p)) {
            std::string before = rb_.substr(0, dsml_beg);
            while (!before.empty() && (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) before.pop_back();
            emit(Part::Content, before);
            dsml_open_raw_ = rb_.substr(dsml_beg, dsml_end - dsml_beg);
            rb_.erase(0, dsml_end);
            reset_tool_state();
            tool_phase_ = ToolPhase::DsmlCalls;
            state_ = State::Tool;
            continue;
          }
          if (p != std::string::npos) {
            std::string before = rb_.substr(0, p);
            while (!before.empty() && (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) before.pop_back();
            emit(Part::Content, before);
            rb_.erase(0, p + open.size());
            reset_tool_state();
            if (strict_tools_ && !mistral_dialect_ && !gemma4_dialect_ && !hy4_dialect_) {
              qwen_raw_body_ = open;
            }
            state_ = State::Tool;
            continue;
          }
          size_t hold = held_prefix(rb_, open);
          if (hy4_dialect_) {
            static constexpr std::string_view kHy4WrapOpenSv = "<tool_calls:opensource>";
            static constexpr std::string_view kHy4WrapCloseSv = "</tool_calls:opensource>";
            hold = std::max({hold, held_prefix(rb_, kHy4WrapOpenSv), held_prefix(rb_, kHy4WrapCloseSv)});
          }
          if (!strict_tools_) {
            static constexpr std::string_view kDsmlOpen1 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>";
            static constexpr std::string_view kDsmlOpen2 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
            static constexpr std::string_view kDsmlOpen3 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
            static constexpr std::string_view kDsmlOpen4 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>";
            hold = std::max({hold, held_prefix(rb_, kDsmlOpen1), held_prefix(rb_, kDsmlOpen2),
                             held_prefix(rb_, kDsmlOpen3), held_prefix(rb_, kDsmlOpen4)});
          }
          size_t keep = rb_.size() - hold;  // whitespace right before a call is not content
          while (keep > 0 && (rb_[keep - 1] == '\n' || rb_[keep - 1] == ' ' || rb_[keep - 1] == '\t' || rb_[keep - 1] == '\r')) --keep;
          emit(Part::Content, rb_.substr(0, keep));
          rb_.erase(0, keep);
          return;
        }
        case State::Tool: {
          static const std::string close_tc = "</tool_call>";
          switch (tool_phase_) {
            case ToolPhase::Header: {
              const size_t p_close = rb_.find(close_tc);
              const size_t p_fn = rb_.find("<function=");
              size_t nw = 0;
              while (nw < rb_.size() && (rb_[nw] == ' ' || rb_[nw] == '\t' || rb_[nw] == '\n' || rb_[nw] == '\r')) ++nw;
              if (nw < rb_.size() && rb_[nw] == '{' && (p_fn == std::string::npos || nw < p_fn)) {
                tool_phase_ = ToolPhase::Json;
                continue;
              }
              if (p_fn != std::string::npos && (p_close == std::string::npos || p_fn < p_close)) {
                const size_t fe = rb_.find('>', p_fn);
                if (fe == std::string::npos) return;
                if (p_close != std::string::npos && fe > p_close) {
                  emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                  rb_.erase(0, p_close + close_tc.size());
                  reset_tool_state();
                  state_ = State::ContentStart;
                  continue;
                }
                std::string name = rb_.substr(p_fn + 10, fe - p_fn - 10);
                while (!name.empty() && (name.back() == ' ' || name.back() == '\n' || name.back() == '\r' || name.back() == '\t')) name.pop_back();
                if (name.empty()) {
                  if (p_close != std::string::npos) {
                    emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                    rb_.erase(0, p_close + close_tc.size());
                    reset_tool_state();
                    state_ = State::ContentStart;
                    continue;
                  }
                  return;
                }
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, fe + 1);
                rb_.erase(0, fe + 1);
                start_tool_call(name);
                emit_tool_arg_delta("{");
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              if (p_close != std::string::npos) {
                emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                rb_.erase(0, p_close + close_tc.size());
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::ParamWait: {
              const size_t p_param = rb_.find("<parameter=");
              const size_t p_fend = rb_.find("</function>");
              const size_t p_close = rb_.find(close_tc);
              if (p_param != std::string::npos &&
                  (p_fend == std::string::npos || p_param < p_fend) &&
                  (p_close == std::string::npos || p_param < p_close)) {
                const size_t pe = rb_.find('>', p_param);
                if (pe == std::string::npos) return;
                const bool crosses_end = (p_fend != std::string::npos && pe > p_fend) ||
                                         (p_close != std::string::npos && pe > p_close);
                const std::string cand_name = crosses_end ? std::string() : rb_.substr(p_param + 11, pe - p_param - 11);
                const bool bad_name = crosses_end || cand_name.empty() ||
                                      cand_name.find_first_of("\n\r<>") != std::string::npos;
                if (bad_name) {
                  if (p_fend != std::string::npos && (p_close == std::string::npos || p_fend < p_close)) {
                    if (strict_tools_) qwen_raw_body_.append(rb_, 0, p_fend + 11);
                    rb_.erase(0, p_fend + 11);
                    tool_phase_ = ToolPhase::AfterFunc;
                    continue;
                  }
                  if (p_close != std::string::npos) {
                    if (strict_tools_) qwen_raw_body_.append(rb_, 0, p_close + close_tc.size());
                    rb_.erase(0, p_close + close_tc.size());
                    emit_tool_arg_delta("}");
                    finish_tool_call();
                    reset_tool_state();
                    state_ = State::ContentStart;
                    continue;
                  }
                  return;
                }
                cur_param_name_ = cand_name;
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, pe + 1);
                rb_.erase(0, pe + 1);
                cur_param_type_.clear();
                if (cur_props_ && cur_props_->contains(cur_param_name_)) {
                  const json& prop = (*cur_props_)[cur_param_name_];
                  if (prop.is_object()) {
                    if (prop.contains("type") && prop["type"].is_string()) {
                      cur_param_type_ = prop["type"].get<std::string>();
                    } else if (prop.contains("const") && !prop["const"].is_string()) {
                      cur_param_type_ = "json";
                    } else if (prop.contains("enum") && prop["enum"].is_array() && !prop["enum"].empty() &&
                               !prop["enum"][0].is_string()) {
                      cur_param_type_ = "json";
                    }
                  }
                }
                std::string key_pfx = cur_param_idx_ > 0 ? "," : "";
                key_pfx += json(cur_param_name_).dump(-1, ' ', false, json::error_handler_t::replace);
                key_pfx += ":";
                ++cur_param_idx_;
                cur_strip_leading_nl_ = true;
                cur_param_saw_open_tc_ = false;
                if (cur_param_type_.empty() || cur_param_type_ == "string") {
                  key_pfx += "\"";
                  emit_tool_arg_delta(key_pfx);
                  tool_phase_ = ToolPhase::ParamStringStream;
                } else {
                  emit_tool_arg_delta(key_pfx);
                  tool_phase_ = ToolPhase::ParamNonString;
                }
                continue;
              }
              if (p_fend != std::string::npos && (p_close == std::string::npos || p_fend < p_close)) {
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, p_fend + 11);
                rb_.erase(0, p_fend + 11);
                tool_phase_ = ToolPhase::AfterFunc;
                continue;
              }
              if (p_close != std::string::npos) {
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, p_close + close_tc.size());
                rb_.erase(0, p_close + close_tc.size());
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::ParamStringStream: {
              if (cur_strip_leading_nl_ && !rb_.empty()) {
                if (rb_[0] == '\n') {
                  if (strict_tools_) qwen_raw_body_.push_back('\n');
                  rb_.erase(0, 1);
                }
                cur_strip_leading_nl_ = false;
              }
              if (rb_.empty()) return;
              static const std::string close_p = "</parameter>";
              static const std::string nl_close_p = "\n</parameter>";
              static const std::string close_fn = "</function>";
              static const std::string nl_close_fn = "\n</function>";
              static const std::string nl_close_tc = "\n</tool_call>";
              static const std::string open_tc = "<tool_call>";
              const ParamCloseMatch m = scan_param_close(/*eof=*/false);
              if (m.kind == ParamCloseKind::ParamTag) {
                std::string chunk = rb_.substr(0, m.value_end);
                if (!chunk.empty() && chunk.back() == '\n') chunk.pop_back();
                emit_tool_arg_delta(json_escape_inner(chunk));
                emit_tool_arg_delta("\"");
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, m.consume_end);
                rb_.erase(0, m.consume_end);
                cur_param_saw_open_tc_ = false;
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              if (m.kind == ParamCloseKind::OuterClose) {
                std::string chunk = rb_.substr(0, m.value_end);
                if (!chunk.empty() && chunk.back() == '\n') chunk.pop_back();
                emit_tool_arg_delta(json_escape_inner(chunk));
                emit_tool_arg_delta("\"");
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, m.consume_end);
                rb_.erase(0, m.consume_end);
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              const size_t cap = (m.hold_from != std::string::npos) ? m.hold_from : rb_.size();
              const std::string_view prefix(rb_.data(), cap);
              size_t hold = std::max(held_prefix(prefix, nl_close_p), held_prefix(prefix, close_p));
              if (!strict_tools_) {
                hold = std::max({hold,
                                 held_prefix(prefix, nl_close_fn), held_prefix(prefix, close_fn),
                                 held_prefix(prefix, nl_close_tc), held_prefix(prefix, close_tc)});
                if (!cur_param_saw_open_tc_) hold = std::max(hold, held_prefix(prefix, open_tc));
              }
              const size_t safe = cap - hold;
              if (safe > 0) {
                const std::string_view chunk(rb_.data(), safe);
                if (!strict_tools_ && !cur_param_saw_open_tc_ && chunk.find(open_tc) != std::string_view::npos) {
                  cur_param_saw_open_tc_ = true;
                }
                emit_tool_arg_delta(json_escape_inner(chunk));
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, safe);
                rb_.erase(0, safe);
              }
              return;
            }
            case ToolPhase::ParamNonString: {
              const ParamCloseMatch m = scan_param_close(/*eof=*/false);
              if (m.kind == ParamCloseKind::ParamTag) {
                std::string v = rb_.substr(0, m.value_end);
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, m.consume_end);
                rb_.erase(0, m.consume_end);
                emit_non_string_value(std::move(v));
                cur_param_saw_open_tc_ = false;
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              if (m.kind == ParamCloseKind::OuterClose) {
                std::string v = rb_.substr(0, m.value_end);
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, m.consume_end);
                rb_.erase(0, m.consume_end);
                emit_non_string_value(std::move(v));
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::AfterFunc: {
              size_t k = 0;
              while (k < rb_.size() && (rb_[k] == ' ' || rb_[k] == '\t' || rb_[k] == '\n' || rb_[k] == '\r')) ++k;
              if (k > 0) {
                if (strict_tools_) qwen_raw_body_.append(rb_, 0, k);
                rb_.erase(0, k);
              }
              if (rb_.empty()) return;
              if (rb_.size() >= close_tc.size() && rb_.compare(0, close_tc.size(), close_tc) == 0) {
                if (strict_tools_) qwen_raw_body_ += close_tc;
                rb_.erase(0, close_tc.size());
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              if (close_tc.compare(0, std::min(rb_.size(), close_tc.size()), rb_, 0, std::min(rb_.size(), close_tc.size())) != 0) {
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::Json: {
              const size_t p_close = rb_.find(close_tc);
              if (p_close == std::string::npos) return;
              const std::string body = rb_.substr(0, p_close);
              rb_.erase(0, p_close + close_tc.size());
              ToolCall tc;
              if (parse_json_call(body, tc)) {
                if (strict_tools_) qwen_raw_body_ = "<tool_call>" + body + close_tc;
                start_tool_call(tc.name);
                emit_tool_arg_delta(tc.args);
                finish_tool_call();
              } else {
                emit(Part::Content, "<tool_call>" + body + close_tc);
              }
              reset_tool_state();
              state_ = State::ContentStart;
              continue;
            }
            case ToolPhase::MistralHeader: {
              static const std::string tag_args = "[ARGS]";
              static const std::string tag_cid = "[CALL_ID]";
              static const std::string tag_tc = "[TOOL_CALLS]";
              const size_t p_args = rb_.find(tag_args);
              const size_t p_next = rb_.find(tag_tc);
              if (p_next != std::string::npos && (p_args == std::string::npos || p_next < p_args)) {
                emit(Part::Content, tag_tc + rb_.substr(0, p_next));
                rb_.erase(0, p_next + tag_tc.size());
                reset_tool_state();
                continue;
              }
              if (p_args == std::string::npos) return;
              const std::string_view hdr(rb_.data(), p_args);
              const size_t p_cid = hdr.find(tag_cid);
              std::string name;
              std::string call_id;
              if (p_cid != std::string_view::npos) {
                name = trim_ws(hdr.substr(0, p_cid));
                call_id = trim_ws(hdr.substr(p_cid + tag_cid.size()));
              } else {
                name = trim_ws(hdr);
              }
              if (name.empty()) {
                emit(Part::Content, tag_tc + rb_.substr(0, p_args + tag_args.size()));
                rb_.erase(0, p_args + tag_args.size());
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              m_raw_hdr_ = rb_.substr(0, p_args);
              rb_.erase(0, p_args + tag_args.size());
              start_tool_call(name, call_id);
              m_json_depth_ = 0;
              m_json_started_ = false;
              m_json_in_str_ = false;
              m_json_esc_ = false;
              tool_phase_ = ToolPhase::MistralArgs;
              continue;
            }
            case ToolPhase::MistralArgs: {
              if (!m_json_started_) {
                size_t k = 0;
                while (k < rb_.size() && (rb_[k] == ' ' || rb_[k] == '\t' || rb_[k] == '\n' || rb_[k] == '\r')) ++k;
                if (k > 0) rb_.erase(0, k);
                if (rb_.empty()) return;
                if (rb_[0] != '{') {
                  static const std::string tag_tc = "[TOOL_CALLS]";
                  const size_t p_next = rb_.find(tag_tc);
                  if (p_next != std::string::npos) {
                    if (strict_tools_) {
                      emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + rb_.substr(0, p_next));
                    } else {
                      const std::string raw = trim_ws(std::string_view(rb_.data(), p_next));
                      emit_tool_arg_delta(raw.empty() ? "{}" : raw);
                      finish_tool_call();
                    }
                    rb_.erase(0, p_next + tag_tc.size());
                    reset_tool_state();
                    continue;
                  }
                  return;
                }
                m_json_started_ = true;
                m_json_depth_ = 0;
                m_json_in_str_ = false;
                m_json_esc_ = false;
              }
              size_t pos = 0;
              bool closed = false;
              while (pos < rb_.size()) {
                const char ch = rb_[pos++];
                if (m_json_esc_) {
                  m_json_esc_ = false;
                  continue;
                }
                if (m_json_in_str_) {
                  if (ch == '\\') m_json_esc_ = true;
                  else if (ch == '"') m_json_in_str_ = false;
                  continue;
                }
                if (ch == '"') {
                  m_json_in_str_ = true;
                } else if (ch == '{') {
                  ++m_json_depth_;
                } else if (ch == '}') {
                  --m_json_depth_;
                  if (m_json_depth_ == 0) {
                    closed = true;
                    break;
                  }
                }
              }
              if (pos > 0) {
                emit_tool_arg_delta(rb_.substr(0, pos));
                rb_.erase(0, pos);
              }
              if (closed) {
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::Gemma4Call: {
              static const std::string close_g4 = "<tool_call|>";
              const size_t p_close = rb_.find(close_g4);
              if (p_close == std::string::npos) return;
              const std::string body = rb_.substr(0, p_close);
              rb_.erase(0, p_close + close_g4.size());
              ToolCall tc;
              if (parse_gemma4_tool_call(body, tc)) {
                g4_raw_body_ = body;
                start_tool_call(tc.name);
                emit_tool_arg_delta(tc.args);
                finish_tool_call();
              } else {
                emit(Part::Content, "<|tool_call>" + body + close_g4);
              }
              reset_tool_state();
              state_ = State::ContentStart;
              continue;
            }
            case ToolPhase::Hy4Call: {
              static const std::string close_h4 = "</tool_call:opensource>";
              const size_t p_close = rb_.find(close_h4);
              if (p_close == std::string::npos) return;
              const std::string body = rb_.substr(0, p_close);
              rb_.erase(0, p_close + close_h4.size());
              ToolCall tc;
              if (parse_hy4_tool_call(body, tc)) {
                g4_raw_body_ = body;
                start_tool_call(tc.name);
                emit_tool_arg_delta(tc.args);
                finish_tool_call();
              } else {
                emit(Part::Content, "<tool_call:opensource>" + body + close_h4);
              }
              reset_tool_state();
              state_ = State::ContentStart;
              continue;
            }
            case ToolPhase::DsmlCalls: {
              size_t cb = 0, ce = 0;
              if (!find_dsml_calls_close(rb_, cb, ce)) return;
              const std::string body = rb_.substr(0, cb);
              const std::string close_raw = rb_.substr(cb, ce - cb);
              rb_.erase(0, ce);
              std::vector<ToolCall> tcs;
              if (parse_dsml_calls(body, tcs)) {
                for (const auto& tc : tcs) {
                  start_tool_call(tc.name);
                  emit_tool_arg_delta(tc.args);
                  finish_tool_call();
                }
              } else {
                emit(Part::Content, dsml_open_raw_ + body + close_raw);
              }
              dsml_open_raw_.clear();
              reset_tool_state();
              state_ = State::ContentStart;
              continue;
            }
          }
          return;
        }
        case State::MuseHeader: {
          static constexpr std::string_view kMsg = "<|message|>";
          static constexpr std::string_view kEom = "<|eom|>";
          const size_t p_msg = rb_.find(kMsg);
          const size_t p_eom = rb_.find(kEom);
          if (p_eom != std::string::npos && (p_msg == std::string::npos || p_eom < p_msg)) {
            rb_.erase(0, p_eom + kEom.size());
            muse_saw_tag_ = true;
            continue;
          }
          if (p_msg != std::string::npos) {
            const std::string hdr = rb_.substr(0, p_msg);
            rb_.erase(0, p_msg + kMsg.size());
            muse_saw_tag_ = true;
            std::string_view recipient;
            const size_t to_pos = hdr.find("to=");
            if (to_pos != std::string::npos) {
              std::string_view rest(hdr.data() + to_pos + 3, hdr.size() - (to_pos + 3));
              while (!rest.empty() && is_xml_ws(rest.front())) rest.remove_prefix(1);
              size_t sp = 0;
              while (sp < rest.size() && !is_xml_ws(rest[sp])) ++sp;
              recipient = rest.substr(0, sp);
            }
            muse_reasoning_seg_started_ = false;
            muse_content_seg_started_ = false;
            if (recipient == "self" || recipient == "thought" || recipient == "thinking") {
              state_ = State::MuseSelf;
            } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
              state_ = State::MuseUser;
            } else {
              state_ = tools_ ? State::MuseUser : State::MuseDiscard;
            }
            continue;
          }
          if (!muse_saw_tag_) {
            size_t k = 0;
            while (k < rb_.size() && is_xml_ws(rb_[k])) ++k;
            if (k < rb_.size()) {
              const std::string_view sv(rb_.data() + k, rb_.size() - k);
              const bool maybe_hdr = muse_prefix_match(sv, "to=") || muse_prefix_match(sv, "<|start|>") ||
                                     muse_prefix_match(sv, "assistant") || muse_prefix_match(sv, "<|eom|>") ||
                                     muse_prefix_match(sv, "<|message|>");
              if (!maybe_hdr || rb_.size() > 160) {
                state_ = State::Content;
                continue;
              }
            }
          } else if (rb_.size() > 256) {
            state_ = State::MuseUser;
            continue;
          }
          return;
        }
        case State::MuseSelf:
        case State::MuseUser:
        case State::MuseDiscard: {
          static constexpr std::string_view kEom = "<|eom|>";
          static constexpr std::string_view kStart = "<|start|>";
          static constexpr std::string_view kEot = "<|eot|>";
          const size_t p_eom = rb_.find(kEom);
          const size_t p_start = rb_.find(kStart);
          const size_t p_eot = rb_.find(kEot);
          size_t hit = std::string::npos;
          size_t hit_len = 0;
          if (p_eom != std::string::npos && p_eom < hit) { hit = p_eom; hit_len = kEom.size(); }
          if (p_start != std::string::npos && p_start < hit) { hit = p_start; hit_len = kStart.size(); }
          if (p_eot != std::string::npos && p_eot < hit) { hit = p_eot; hit_len = kEot.size(); }
          if (hit != std::string::npos) {
            if (state_ == State::MuseSelf) {
              emit_muse(Part::Reasoning, std::string_view(rb_.data(), hit));
            } else if (state_ == State::MuseUser) {
              emit_muse(Part::Content, std::string_view(rb_.data(), hit));
            }
            rb_.erase(0, hit + hit_len);
            muse_saw_tag_ = true;
            state_ = State::MuseHeader;
            continue;
          }
          const size_t hold = std::max({held_prefix(rb_, kEom), held_prefix(rb_, kStart), held_prefix(rb_, kEot)});
          const size_t safe = rb_.size() - hold;
          if (safe > 0) {
            if (state_ == State::MuseSelf) {
              emit_muse(Part::Reasoning, std::string_view(rb_.data(), safe));
            } else if (state_ == State::MuseUser) {
              emit_muse(Part::Content, std::string_view(rb_.data(), safe));
            }
            rb_.erase(0, safe);
          }
          return;
        }
      }
    }
  }

  State state_;
  bool tools_;
  bool parallel_tools_ = true;
  bool suppressed_tool_ = false;
  bool mistral_dialect_ = false;
  bool gemma4_dialect_ = false;
  bool hy4_dialect_ = false;
  bool muse_dialect_ = false;
  bool muse_saw_tag_ = false;
  bool muse_has_emitted_reasoning_ = false;
  bool muse_has_emitted_content_ = false;
  bool muse_reasoning_seg_started_ = false;
  bool muse_content_seg_started_ = false;
  bool strip_think_leading_nl_ = false;
  bool strict_tools_ = false;
  int32_t require_tool_token_id_ = -1;
  int32_t require_think_end_token_id_ = -1;
  bool tool_triggered_ = false;
  std::vector<std::string> stops_;
  json defs_;
  std::string pend_, rb_, think_ws_;
  ToolPhase tool_phase_ = ToolPhase::Header;
  bool tool_started_ = false;
  int cur_tc_idx_ = 0;
  ToolCall cur_tc_;
  const json* cur_props_ = nullptr;
  int cur_param_idx_ = 0;
  std::string cur_param_name_;
  std::string cur_param_type_;
  bool cur_strip_leading_nl_ = false;
  bool cur_param_saw_open_tc_ = false;
  int m_json_depth_ = 0;
  bool m_json_started_ = false;
  bool m_json_in_str_ = false;
  bool m_json_esc_ = false;
  std::string m_raw_hdr_;
  std::string g4_raw_body_;
  std::string qwen_raw_body_;
  std::string dsml_open_raw_;
  int n_tools_ = 0;
  bool stopped_ = false;
  size_t fed_bytes_ = 0;
  size_t routed_bytes_ = 0;
  size_t stop_cut_bytes_ = 0;
  std::string matched_stop_;
};

struct MultiStreamState {
  std::mutex mu;
  std::shared_ptr<EventQueue> q = std::make_shared<EventQueue>();
  int remaining = 0;
  bool chat = true;
  bool include_usage = false;
  std::string id, model;
  int64_t created = 0;
  int64_t sum_prompt = 0;
  int64_t sum_reused = 0;
  int64_t sum_completion = 0;
  int64_t sum_reasoning = 0;
  int64_t sum_windows = 0;
  double max_total_ms = 0.0;
  double min_ttft_ms = 0.0;
  double max_queue_ms = 0.0;
  bool have_ttft = false;
  bool any_cancelled = false;
  bool any_error = false;
  bool finished_stream = false;
};

// ---- one request's sink ---------------------------------------------------------------------------------------------
struct ApiSink final : Sink {
  const Tokenizer& tok;
  StreamDecoder dec;
  Router router;
  bool chat, stream, include_usage;
  std::string id, model;
  int64_t created;
  int choice_index = 0;
  bool count_prompt_in_usage = true;
  std::shared_ptr<MultiStreamState> multi;
  std::shared_ptr<EventQueue> q;
  std::shared_ptr<std::atomic<int64_t>> reused_tokens_shared = std::make_shared<std::atomic<int64_t>>(0);
  std::shared_ptr<std::string> matched_stop_shared = std::make_shared<std::string>();
  std::atomic<bool> cancel_flag{false};
  std::atomic<uint64_t> req_id{0};
  // optional OpenAI logprobs, completions echo & exact output token IDs (vx_return_token_ids)
  bool emit_logprobs = false;
  int top_logprobs = 0;
  struct TokenOffset {
    int32_t id = -1;
    size_t byte_offset = 0;
  };
  bool return_token_ids = false;
  std::vector<int32_t> generated_token_ids;
  std::deque<TokenOffset> pending_token_offsets;
  std::vector<int32_t> pending_utf8_ids;
  std::string echo_prefix;
  std::vector<TokenLogprob> lp_buf;
  size_t lp_cursor = 0;
  json chat_lp_items = json::array();
  std::vector<size_t> lp_byte_lens;
  size_t echo_lp_count = 0;
  json pending_stream_lp = json::array();
  json comp_lp_tokens = json::array();
  json comp_lp_vals = json::array();
  json comp_lp_tops = json::array();
  json comp_lp_offs = json::array();
  size_t comp_text_offset = 0;
  // accumulated (non-streaming) and final state
  std::string content, reasoning;
  std::vector<ToolCall> calls;
  int muse_reasoning_tokens = 0;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Finish fin = Finish::None;
  Usage usage;
  std::string error;

  ApiSink(const Tokenizer& t, Router r, bool is_chat, bool is_stream, bool usage_chunk, std::string rid, std::string mdl,
          bool want_lp = false, int top_lp = 0, std::string echo_pfx = {},
          int ch_idx = 0, std::shared_ptr<MultiStreamState> ms = nullptr,
          const std::vector<int32_t>* echo_prompt_tokens = nullptr, bool count_prompt = true,
          bool want_token_ids = false)
      : tok(t), dec(t), router(std::move(r)), chat(is_chat), stream(is_stream), include_usage(usage_chunk), id(std::move(rid)),
        model(std::move(mdl)), created(unix_now()), choice_index(ch_idx), count_prompt_in_usage(count_prompt),
        multi(std::move(ms)), emit_logprobs(want_lp), top_logprobs(top_lp), return_token_ids(want_token_ids),
        echo_prefix(std::move(echo_pfx)) {
    if (stream) q = multi ? multi->q : std::make_shared<EventQueue>();
    router.on_text = [this](Part p, const std::string& s) { on_text(p, s); };
    if (stream) {
      router.on_tool_start = [this](int idx, const std::string& tid, const std::string& name) { on_tool_start(idx, tid, name); };
      router.on_tool_arg = [this](int idx, const std::string& arg_delta) { on_tool_arg(idx, arg_delta); };
    }
    router.on_tool = [this](const ToolCall& tc) { on_tool(tc); };
    if (!chat && !echo_prefix.empty()) {
      if (emit_logprobs && echo_prompt_tokens && !echo_prompt_tokens->empty()) {
        size_t off = 0;
        for (int32_t tid : *echo_prompt_tokens) {
          const std::string tstr = tok.token_bytes(tid);
          if (!stream) {
            comp_lp_tokens.push_back(tstr);
            comp_lp_vals.push_back(nullptr);
            comp_lp_tops.push_back(nullptr);
            comp_lp_offs.push_back(off);
          }
          off += tstr.size();
        }
        echo_lp_count = comp_lp_tokens.size();
        comp_text_offset = echo_prefix.size();
      } else {
        comp_text_offset = echo_prefix.size();
      }
      if (stream) push_delta(json(echo_prefix), nullptr);
      else content = echo_prefix;
    }
    if (stream && chat) push_delta(json{{"role", "assistant"}, {"content", ""}}, nullptr);
  }

  json token_bytes_json(const std::string& s) const {
    json arr = json::array();
    for (unsigned char b : s) arr.push_back(static_cast<int>(b));
    return arr;
  }

  json format_chat_lp(const TokenLogprob& lp) const {
    const std::string tstr = tok.token_bytes(lp.token);
    json tops = json::array();
    for (const auto& [tid, v] : lp.top) {
      const std::string ts = tok.token_bytes(tid);
      tops.push_back({{"token", ts}, {"logprob", v}, {"bytes", token_bytes_json(ts)}});
    }
    return json{{"token", tstr}, {"logprob", lp.logprob}, {"bytes", token_bytes_json(tstr)}, {"top_logprobs", std::move(tops)}};
  }

  json format_comp_lp_single(const TokenLogprob& lp, size_t off) const {
    const std::string tstr = tok.token_bytes(lp.token);
    json top_obj = json::object();
    for (const auto& [tid, v] : lp.top) top_obj[tok.token_bytes(tid)] = v;
    return json{{"tokens", json::array({tstr})},
                {"token_logprobs", json::array({lp.logprob})},
                {"top_logprobs", json::array({std::move(top_obj)})},
                {"text_offset", json::array({off})}};
  }

  json chunk_base() const {
    return json{{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", model}};
  }
  json drain_stream_token_ids(bool include_unrouted_tail = false) {
    if (!return_token_ids) return nullptr;
    json out = json::array();
    const size_t rb = router.routed_bytes();
    while (!pending_token_offsets.empty() &&
           (pending_token_offsets.front().byte_offset < rb ||
            (include_unrouted_tail && !router.stopped()))) {
      out.push_back(pending_token_offsets.front().id);
      pending_token_offsets.pop_front();
    }
    if (include_unrouted_tail && !router.stopped()) {
      for (int32_t pid : pending_utf8_ids) out.push_back(pid);
      pending_utf8_ids.clear();
    }
    return out.empty() ? json(nullptr) : out;
  }
  void record_token_for_fed_bytes(int32_t tid, size_t byte_off) {
    if (!return_token_ids) return;
    for (int32_t pid : pending_utf8_ids) {
      pending_token_offsets.push_back(TokenOffset{pid, byte_off});
    }
    pending_utf8_ids.clear();
    pending_token_offsets.push_back(TokenOffset{tid, byte_off});
  }
  void flush_pending_utf8_for_fed_bytes(size_t byte_off) {
    if (!return_token_ids || pending_utf8_ids.empty()) return;
    for (int32_t pid : pending_utf8_ids) {
      pending_token_offsets.push_back(TokenOffset{pid, byte_off});
    }
    pending_utf8_ids.clear();
  }
  void finalize_non_stream_token_ids() {
    if (!return_token_ids || stream) return;
    const size_t rb = router.routed_bytes();
    generated_token_ids.clear();
    for (const auto& to : pending_token_offsets) {
      if (!router.stopped() || to.byte_offset < rb) {
        generated_token_ids.push_back(to.id);
      }
    }
    if (!router.stopped()) {
      for (int32_t pid : pending_utf8_ids) generated_token_ids.push_back(pid);
    }
    pending_token_offsets.clear();
    pending_utf8_ids.clear();
  }
  void push_delta(const json& delta, const json& finish, const json& lp_field = nullptr,
                  const json& delta_tok_ids = nullptr) {
    json c = chunk_base();
    json ch;
    if (chat) ch = json{{"index", choice_index}, {"delta", delta}, {"logprobs", lp_field}, {"finish_reason", finish}};
    else ch = json{{"index", choice_index}, {"text", delta.is_string() ? delta : json("")}, {"logprobs", lp_field}, {"finish_reason", finish}};
    if (delta_tok_ids.is_array() && !delta_tok_ids.empty()) ch["delta_token_ids"] = delta_tok_ids;
    c["choices"] = json::array({std::move(ch)});
    q->push(c.dump(-1, ' ', false, json::error_handler_t::replace));
  }
  json drain_stream_lp() {
    if (!emit_logprobs || pending_stream_lp.empty()) return nullptr;
    if (chat) {
      json out = json{{"content", std::move(pending_stream_lp)}};
      pending_stream_lp = json::array();
      return out;
    }
    json toks = json::array(), vals = json::array(), tops = json::array(), offs = json::array();
    for (auto& item : pending_stream_lp) {
      for (auto& x : item["tokens"]) toks.push_back(std::move(x));
      for (auto& x : item["token_logprobs"]) vals.push_back(std::move(x));
      for (auto& x : item["top_logprobs"]) tops.push_back(std::move(x));
      for (auto& x : item["text_offset"]) offs.push_back(std::move(x));
    }
    pending_stream_lp = json::array();
    return json{{"tokens", std::move(toks)},
                {"token_logprobs", std::move(vals)},
                {"top_logprobs", std::move(tops)},
                {"text_offset", std::move(offs)}};
  }
  void on_text(Part p, const std::string& s) {
    if (stream) {
      const json lp_field = drain_stream_lp();
      const json dtids = drain_stream_token_ids();
      if (!chat) push_delta(json(s), nullptr, lp_field, dtids);
      else push_delta(json{{p == Part::Reasoning ? "reasoning_content" : "content", s}}, nullptr, lp_field, dtids);
    } else {
      (p == Part::Reasoning ? reasoning : content) += s;
    }
  }
  void on_tool_start(int idx, const std::string& tid, const std::string& name) {
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"id", tid},
                                                {"type", "function"},
                                                {"function", {{"name", name}, {"arguments", ""}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool_arg(int idx, const std::string& arg_delta) {
    if (arg_delta.empty()) return;
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"function", {{"arguments", arg_delta}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool(const ToolCall& tc) {
    calls.push_back(tc);
  }

  void on_logprobs(const TokenLogprob* lp, size_t n) override {
    if (!emit_logprobs || !lp || n == 0) return;
    lp_buf.assign(lp, lp + n);
    lp_cursor = 0;
  }

  void on_admit(int prompt_tokens, int reused_tokens) override {
    (void)prompt_tokens;
    if (reused_tokens_shared) {
      reused_tokens_shared->store(static_cast<int64_t>(reused_tokens), std::memory_order_release);
    }
  }

  void trim_stop_logprobs() {
    if (!router.stopped()) return;
    if (return_token_ids && stream) {
      const size_t rb = router.routed_bytes();
      while (!pending_token_offsets.empty() && pending_token_offsets.back().byte_offset >= rb) {
        pending_token_offsets.pop_back();
      }
      pending_utf8_ids.clear();
    }
    if (!emit_logprobs || stream) return;
    size_t cut = router.stop_cut_bytes();
    while (cut > 0 && !lp_byte_lens.empty()) {
      const size_t tlen = lp_byte_lens.back();
      if (tlen > cut) break;
      cut -= tlen;
      lp_byte_lens.pop_back();
      if (chat) {
        if (!chat_lp_items.empty()) chat_lp_items.erase(chat_lp_items.end() - 1);
      } else {
        if (comp_lp_tokens.size() > echo_lp_count) {
          comp_lp_tokens.erase(comp_lp_tokens.end() - 1);
          comp_lp_vals.erase(comp_lp_vals.end() - 1);
          comp_lp_tops.erase(comp_lp_tops.end() - 1);
          comp_lp_offs.erase(comp_lp_offs.end() - 1);
        }
      }
    }
  }

  bool on_tokens(const int32_t* t, size_t n) override {
    for (size_t i = 0; i < n; ++i) {
      if (emit_logprobs && lp_cursor < lp_buf.size()) {
        const TokenLogprob& lp = lp_buf[lp_cursor++];
        const std::string tstr = tok.token_bytes(lp.token);
        if (chat) {
          json item = format_chat_lp(lp);
          if (stream) pending_stream_lp.push_back(std::move(item));
          else {
            chat_lp_items.push_back(std::move(item));
            lp_byte_lens.push_back(tstr.size());
          }
        } else {
          if (stream) {
            pending_stream_lp.push_back(format_comp_lp_single(lp, comp_text_offset));
          } else {
            comp_lp_tokens.push_back(tstr);
            comp_lp_vals.push_back(lp.logprob);
            json top_obj = json::object();
            for (const auto& [tid, v] : lp.top) top_obj[tok.token_bytes(tid)] = v;
            comp_lp_tops.push_back(std::move(top_obj));
            comp_lp_offs.push_back(comp_text_offset);
            lp_byte_lens.push_back(tstr.size());
          }
          comp_text_offset += tstr.size();
        }
      }
      const int32_t te_trig = router.require_think_end_token_id();
      const int32_t tc_trig = router.require_tool_token_id();
      if (te_trig >= 0 && t[i] == te_trig) {
        const std::string pre = dec.flush();
        if (!pre.empty()) {
          flush_pending_utf8_for_fed_bytes(router.fed_bytes());
          if (!router.feed(pre)) { trim_stop_logprobs(); return false; }
        }
        record_token_for_fed_bytes(t[i], router.fed_bytes());
        if (!router.feed_think_end_trigger()) { trim_stop_logprobs(); return false; }
      } else if (tc_trig >= 0 && t[i] == tc_trig) {
        const std::string pre = dec.flush();
        if (!pre.empty()) {
          flush_pending_utf8_for_fed_bytes(router.fed_bytes());
          if (!router.feed(pre)) { trim_stop_logprobs(); return false; }
        }
        record_token_for_fed_bytes(t[i], router.fed_bytes());
        if (!router.feed_tool_trigger()) { trim_stop_logprobs(); return false; }
      } else {
        const bool was_muse_r = router.is_muse_dialect() && router.in_reasoning();
        const std::string chunk = dec.push(t[i]);
        if (!chunk.empty()) {
          record_token_for_fed_bytes(t[i], router.fed_bytes());
          if (!router.feed(chunk)) { trim_stop_logprobs(); return false; }
        } else if (return_token_ids) {
          pending_utf8_ids.push_back(t[i]);
        }
        if (was_muse_r && router.in_reasoning()) ++muse_reasoning_tokens;
      }
    }
    if (stream && return_token_ids && !chat && !router.has_stops() &&
        (!pending_token_offsets.empty() || !pending_utf8_ids.empty())) {
      const json dtids = drain_stream_token_ids(/*include_unrouted_tail=*/true);
      if (dtids.is_array() && !dtids.empty()) {
        push_delta(json(""), nullptr, drain_stream_lp(), dtids);
      }
    }
    return !router.stopped();
  }
  bool cancelled() const override { return cancel_flag || (q && q->gone()); }
  bool supports_async_delivery() const override { return !router.has_stops(); }

  json usage_json() const {
    json u = {{"prompt_tokens", usage.prompt},
              {"completion_tokens", usage.completion},
              {"total_tokens", usage.prompt + usage.completion},
              {"prompt_tokens_details", {{"cached_tokens", usage.reused}}},
              {"completion_tokens_details", {{"reasoning_tokens", usage.reasoning}}}};
    const double gen_s = (usage.total_ms - usage.ttft_ms) / 1000.0;
    const uint64_t rid = usage.request_id ? usage.request_id : req_id.load(std::memory_order_relaxed);
    u["vx"] = {{"request", rid}, {"queue_ms", usage.queue_ms}, {"ttft_ms", usage.ttft_ms}, {"total_ms", usage.total_ms}, {"windows", usage.windows},
               {"reuse", usage.reuse_kind}, {"slot", usage.slot},
               {"decode_tok_s", usage.completion > 1 && gen_s > 0 ? (usage.completion - 1) / gen_s : 0.0}};
    return u;
  }
  std::string finish_reason() const {
    if (fin == Finish::Stop && !calls.empty()) return "tool_calls";
    return finish_name(fin);
  }

  void on_done(Finish f, const Usage& u, const std::string& err) override {
    if (f != Finish::Cancel && f != Finish::Error) {
      try {
        const bool truncated = (f == Finish::Length || f == Finish::ContextFull);
        // push() already emitted every complete UTF-8 character; at a token or context
        // limit any bytes still buffered in dec are an incomplete trailing UTF-8 sequence.
        if (!router.stopped() && !truncated) {
          const std::string tail = dec.flush();
          if (!tail.empty()) {
            flush_pending_utf8_for_fed_bytes(router.fed_bytes());
            router.feed(tail);
          }
        }
        router.flush();
        finalize_non_stream_token_ids();
      } catch (...) {
      }
      if (router.stopped() && !router.matched_stop().empty() && matched_stop_shared) {
        *matched_stop_shared = router.matched_stop();
      }
    }
    std::lock_guard lk(mu);
    fin = f;
    usage = u;
    if (usage.reasoning == 0 && muse_reasoning_tokens > 0) {
      usage.reasoning = muse_reasoning_tokens;
    }
    error = err;
    if (stream) {
      if (multi) {
        std::lock_guard mlk(multi->mu);
        if (count_prompt_in_usage) {
          multi->sum_prompt += usage.prompt;
          multi->sum_reused += usage.reused;
        }
        multi->sum_completion += usage.completion;
        multi->sum_reasoning += usage.reasoning;
        multi->sum_windows += usage.windows;
        multi->max_total_ms = std::max(multi->max_total_ms, u.total_ms);
        multi->max_queue_ms = std::max(multi->max_queue_ms, u.queue_ms);
        if (u.ttft_ms > 0.0 && (!multi->have_ttft || u.ttft_ms < multi->min_ttft_ms)) {
          multi->min_ttft_ms = u.ttft_ms;
          multi->have_ttft = true;
        }
        if (f == Finish::Error) {
          multi->any_error = true;
          const int st_code = (u.error_status > 0) ? u.error_status : 500;
          const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
          std::string pub_err = err;
          if (st_code == 500) {
            std::fprintf(stderr, "api: stream internal error: %s\n", err.c_str());
            pub_err = "internal server error";
          }
          q->push(json{{"error", {{"message", pub_err}, {"type", etype}, {"param", nullptr}, {"code", nullptr}}}}.dump(-1, ' ', false, json::error_handler_t::replace));
        } else if (f == Finish::Cancel) {
          multi->any_cancelled = true;
          q->mark_cancelled();
        } else {
          push_delta(chat ? json::object() : json(""), finish_reason(), drain_stream_lp(),
                     drain_stream_token_ids(/*include_unrouted_tail=*/true));
        }
        if (--multi->remaining <= 0 && !multi->finished_stream) {
          multi->finished_stream = true;
          if (multi->include_usage && !multi->any_cancelled && !multi->any_error) {
            json c = chunk_base();
            c["choices"] = json::array();
            const double gen_s = (multi->max_total_ms - multi->min_ttft_ms) / 1000.0;
            c["usage"] = {
                {"prompt_tokens", multi->sum_prompt},
                {"completion_tokens", multi->sum_completion},
                {"total_tokens", multi->sum_prompt + multi->sum_completion},
                {"prompt_tokens_details", {{"cached_tokens", multi->sum_reused}}},
                {"completion_tokens_details", {{"reasoning_tokens", multi->sum_reasoning}}},
                {"vx", {{"queue_ms", multi->max_queue_ms}, {"ttft_ms", multi->min_ttft_ms},
                        {"total_ms", multi->max_total_ms}, {"windows", multi->sum_windows},
                        {"decode_tok_s", multi->sum_completion > 1 && gen_s > 0 ? (multi->sum_completion - 1) / gen_s : 0.0}}}};
            q->push(c.dump(-1, ' ', false, json::error_handler_t::replace));
          }
          q->push("[DONE]");
          q->close();
        }
      } else {
        if (f == Finish::Error) {
          const int st_code = (u.error_status > 0) ? u.error_status : 500;
          const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
          std::string pub_err = err;
          if (st_code == 500) {
            std::fprintf(stderr, "api: stream internal error: %s\n", err.c_str());
            pub_err = "internal server error";
          }
          q->push(json{{"error", {{"message", pub_err}, {"type", etype}, {"param", nullptr}, {"code", nullptr}}}}.dump(-1, ' ', false, json::error_handler_t::replace));
        } else if (f == Finish::Cancel) {
          q->mark_cancelled();
        } else {
          push_delta(chat ? json::object() : json(""), finish_reason(), drain_stream_lp(),
                     drain_stream_token_ids(/*include_unrouted_tail=*/true));
          if (include_usage) {
            json c = chunk_base();
            c["choices"] = json::array();
            c["usage"] = usage_json();
            q->push(c.dump(-1, ' ', false, json::error_handler_t::replace));
          }
        }
        q->push("[DONE]");
        q->close();
      }
    }
    done = true;
    cv.notify_all();
  }

  json choice_json() const {
    if (chat) {
      json msg = {{"role", "assistant"}, {"content", calls.empty() || !content.empty() ? json(content) : json(nullptr)}};
      if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
      if (!calls.empty()) {
        json tcs = json::array();
        for (const auto& c : calls) tcs.push_back({{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.args}}}});
        msg["tool_calls"] = tcs;
      }
      json lp_obj = emit_logprobs ? json{{"content", chat_lp_items}} : json(nullptr);
      json out = {{"index", choice_index}, {"message", msg}, {"logprobs", std::move(lp_obj)}, {"finish_reason", finish_reason()}};
      if (return_token_ids) out["token_ids"] = generated_token_ids;
      return out;
    }
    json lp_obj = emit_logprobs
                      ? json{{"tokens", comp_lp_tokens},
                             {"token_logprobs", comp_lp_vals},
                             {"top_logprobs", comp_lp_tops},
                             {"text_offset", comp_lp_offs}}
                      : json(nullptr);
    json out = {{"index", choice_index}, {"text", content}, {"logprobs", std::move(lp_obj)}, {"finish_reason", finish_reason()}};
    if (return_token_ids) out["token_ids"] = generated_token_ids;
    return out;
  }

  HttpReply error_for_finish() const {
    if (fin == Finish::Cancel) {
      if (usage.error_status >= 400) {
        const char* etype = (usage.error_status >= 500) ? "server_error" : "invalid_request_error";
        return error_reply(usage.error_status, error.empty() ? "request cancelled" : error, etype);
      }
      return error_reply(499, "client closed request", "invalid_request_error");
    }
    int status = usage.error_status;
    if (status <= 0) {
      if (error.rfind("queue_full:", 0) == 0 || error.rfind("queue_timeout:", 0) == 0 || error.rfind("ram_guard:", 0) == 0)
        status = 503;
      else if (error.find("empty prompt") != std::string::npos || error.find("exceeds the context") != std::string::npos ||
               error.find("sampler:") != std::string::npos || error.find("grammar:") != std::string::npos)
        status = 400;
      else
        status = 500;
    }
    const char* etype = (status >= 400 && status < 500) ? "invalid_request_error" : "server_error";
    if (status == 500) {
      std::fprintf(stderr, "api: request internal error: %s\n", error.c_str());
      return error_reply(500, "internal server error", etype);
    }
    std::string ecode;
    if (status == 400 &&
        (error.find("exceeds the context") != std::string::npos || error.find("context window") != std::string::npos)) {
      ecode = "context_length_exceeded";
    }
    return error_reply(status, error, etype, {}, ecode);
  }

  HttpReply wait_reply(Scheduler& sched, const std::function<bool()>& is_closed) {
    std::unique_lock lk(mu);
    bool cancel_sent = false;
    while (!done) {
      if (cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return done; })) break;
      if (!done && !cancel_sent && is_closed && is_closed()) {
        cancel_flag.store(true, std::memory_order_relaxed);
        cancel_sent = true;
        const uint64_t rid = req_id.load(std::memory_order_relaxed);
        lk.unlock();
        if (rid != 0) sched.cancel(rid);
        lk.lock();
      }
    }
    if (fin == Finish::Cancel || fin == Finish::Error) return error_for_finish();
    json r = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", model}};
    r["choices"] = json::array({choice_json()});
    r["usage"] = usage_json();
    return HttpReply{200, "application/json", r.dump(-1, ' ', false, json::error_handler_t::replace)};
  }
};

std::vector<std::string> parse_stops(const json& j) {
  constexpr size_t kMaxStops = 16;
  constexpr size_t kMaxStopLen = 256;
  std::vector<std::string> out;
  if (!j.contains("stop") || j["stop"].is_null()) return out;
  const json& s = j["stop"];
  if (s.is_string()) out.push_back(s.get<std::string>());
  else if (s.is_array()) {
    if (s.size() > kMaxStops)
      throw ApiError(400, "stop array must contain at most 16 sequences", "invalid_request_error", "stop");
    for (const auto& x : s)
      if (x.is_string()) out.push_back(x.get<std::string>());
      else throw ApiError(400, "stop must be a string or an array of strings", "invalid_request_error", "stop");
  } else {
    throw ApiError(400, "stop must be a string or an array of strings", "invalid_request_error", "stop");
  }
  for (const auto& st : out) {
    if (st.size() > kMaxStopLen)
      throw ApiError(400, "each stop sequence must be at most 256 bytes", "invalid_request_error", "stop");
  }
  return out;
}

float num_float(const json& j, const char* key, float dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_number()) throw ApiError(400, std::format("{} must be a finite number", key), "invalid_request_error", key);
  const double v = j[key].get<double>();
  if (!std::isfinite(v) || v < -static_cast<double>(std::numeric_limits<float>::max()) ||
      v > static_cast<double>(std::numeric_limits<float>::max())) {
    throw ApiError(400, std::format("{} must be a finite number", key), "invalid_request_error", key);
  }
  return static_cast<float>(v);
}

int num_int(const json& j, const char* key, int dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_number_integer()) throw ApiError(400, std::format("{} must be an integer", key), "invalid_request_error", key);
  if (j[key].is_number_unsigned()) {
    const uint64_t u = j[key].get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int>::max()))
      throw ApiError(400, std::format("{} is out of integer range", key), "invalid_request_error", key);
    return static_cast<int>(u);
  }
  const int64_t v = j[key].get<int64_t>();
  if (v < static_cast<int64_t>(std::numeric_limits<int>::min()) || v > static_cast<int64_t>(std::numeric_limits<int>::max()))
    throw ApiError(400, std::format("{} is out of integer range", key), "invalid_request_error", key);
  return static_cast<int>(v);
}

bool bool_field(const json& j, const char* key, bool dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_boolean()) throw ApiError(400, std::format("{} must be a boolean", key), "invalid_request_error", key);
  return j[key].get<bool>();
}

bool is_gbnf_ident_char(char ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-';
}

// Namespace all defined GBNF rule identifiers in a self-contained grammar so multiple schemas
// can be combined without colliding (`root` -> `pfx`, other rule `r` -> `pfx + "-" + r`).
std::string prefix_gbnf_rules(const std::string& gbnf, const std::string& pfx) {
  std::unordered_set<std::string> defined;
  const size_t n = gbnf.size();
  auto skip_non_ident = [&](size_t& i) -> bool {
    const char c = gbnf[i];
    if (c == '#') {
      while (i < n && gbnf[i] != '\n') ++i;
      return true;
    }
    if (c == '"') {
      ++i;
      while (i < n) {
        if (gbnf[i] == '\\' && i + 1 < n) {
          i += 2;
        } else if (gbnf[i] == '"') {
          ++i;
          break;
        } else {
          ++i;
        }
      }
      return true;
    }
    if (c == '[') {
      ++i;
      while (i < n) {
        if (gbnf[i] == '\\' && i + 1 < n) {
          i += 2;
        } else if (gbnf[i] == ']') {
          ++i;
          break;
        } else {
          ++i;
        }
      }
      return true;
    }
    if (c == '{') {
      ++i;
      while (i < n && gbnf[i] != '}') ++i;
      if (i < n) ++i;
      return true;
    }
    if (c == '<') {
      ++i;
      while (i < n && gbnf[i] != '>') ++i;
      if (i < n) ++i;
      return true;
    }
    return false;
  };

  for (size_t i = 0; i < n;) {
    if (skip_non_ident(i)) continue;
    if (is_gbnf_ident_char(gbnf[i])) {
      const size_t start = i;
      while (i < n && is_gbnf_ident_char(gbnf[i])) ++i;
      size_t j = i;
      while (j < n && (gbnf[j] == ' ' || gbnf[j] == '\t')) ++j;
      if (j + 2 < n && gbnf[j] == ':' && gbnf[j + 1] == ':' && gbnf[j + 2] == '=') {
        defined.emplace(gbnf.data() + start, i - start);
        i = j + 3;
      }
      continue;
    }
    ++i;
  }

  std::string out;
  out.reserve(gbnf.size() + defined.size() * (pfx.size() + 2));
  for (size_t i = 0; i < n;) {
    const size_t raw_start = i;
    if (skip_non_ident(i)) {
      out.append(gbnf, raw_start, i - raw_start);
      continue;
    }
    if (is_gbnf_ident_char(gbnf[i])) {
      const size_t start = i;
      while (i < n && is_gbnf_ident_char(gbnf[i])) ++i;
      const std::string name(gbnf.data() + start, i - start);
      if (defined.count(name)) {
        if (name == "root") {
          out += pfx;
        } else {
          out += pfx;
          out += '-';
          out += name;
        }
      } else {
        out += name;
      }
      continue;
    }
    out += gbnf[i++];
  }
  if (!out.empty() && out.back() != '\n') out += '\n';
  return out;
}

json normalize_tool_param_schema(const json& params) {
  json schema = params;
  if (schema.is_object() && !schema.empty() &&
      !schema.contains("type") && !schema.contains("$ref") &&
      !schema.contains("oneOf") && !schema.contains("anyOf") &&
      !schema.contains("allOf") && !schema.contains("const") &&
      !schema.contains("enum")) {
    schema["type"] = "object";
  }
  return schema;
}

json validate_tools(const json& j) {
  if (!j.contains("tools") || j["tools"].is_null()) return json(nullptr);
  const json& ts = j["tools"];
  if (!ts.is_array()) throw ApiError(400, "tools must be an array", "invalid_request_error", "tools");
  for (const auto& t : ts) {
    if (!t.is_object()) throw ApiError(400, "each entry in tools must be an object", "invalid_request_error", "tools");
    if (!t.contains("type") || !t["type"].is_string() || t["type"].get<std::string>() != "function")
      throw ApiError(400, "each tool must have type == \"function\"", "invalid_request_error", "tools");
    if (!t.contains("function") || !t["function"].is_object())
      throw ApiError(400, "each tool must contain a function object", "invalid_request_error", "tools");
    const json& fn = t["function"];
    if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
      throw ApiError(400, "tool function.name must be a non-empty string", "invalid_request_error", "tools");
    if (fn.contains("description") && !fn["description"].is_null() && !fn["description"].is_string())
      throw ApiError(400, "tool function.description must be a string", "invalid_request_error", "tools");
    if (fn.contains("parameters") && !fn["parameters"].is_null() && !fn["parameters"].is_object() && !fn["parameters"].is_boolean())
      throw ApiError(400, "tool function.parameters must be a JSON Schema object or boolean", "invalid_request_error", "tools");
    if (fn.contains("strict") && !fn["strict"].is_null() && !fn["strict"].is_boolean())
      throw ApiError(400, "tool function.strict must be a boolean", "invalid_request_error", "tools");
    const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
    if (strict && fn.contains("parameters") && !fn["parameters"].is_null()) {
      const json& params = fn["parameters"];
      if (params.is_boolean()) {
        if (!params.get<bool>())
          throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", fn["name"].get<std::string>()),
                         "invalid_request_error", "tools");
      } else if (params.is_object() && !params.empty()) {
        try {
          (void)json_schema_to_gbnf(normalize_tool_param_schema(params).dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::format("tool '{}' strict parameters schema: {}", fn["name"].get<std::string>(), e.what()),
                         "invalid_request_error", "tools");
        }
      }
    }
  }
  return ts.empty() ? json(nullptr) : ts;
}

struct EscapeState {
  const Tokenizer& tok;
  std::string prefix;
  std::vector<std::string> orig;

  std::string escape_str(std::string_view sv) {
    const auto spans = tok.find_special_spans(sv);
    if (spans.empty()) return std::string(sv);
    std::string out;
    out.reserve(sv.size() + spans.size() * (prefix.size() + 6));
    size_t pos = 0;
    for (const auto& [a, b] : spans) {
      out.append(sv.substr(pos, a - pos));
      const size_t idx = orig.size();
      orig.emplace_back(sv.substr(a, b - a));
      out += prefix;
      out += std::to_string(idx);
      out += "__";
      pos = b;
    }
    out.append(sv.substr(pos));
    return out;
  }

  void escape_json(json& v) {
    if (v.is_string()) {
      v = escape_str(v.get_ref<const std::string&>());
    } else if (v.is_array()) {
      for (auto& el : v) escape_json(el);
    } else if (v.is_object()) {
      json next = json::object();
      for (auto& [k, val] : v.items()) {
        std::string ek = escape_str(k);
        escape_json(val);
        next[std::move(ek)] = std::move(val);
      }
      v = std::move(next);
    }
  }

  std::string unescape(std::string_view rendered, std::vector<std::pair<size_t, size_t>>& literal_spans) const {
    literal_spans.clear();
    if (orig.empty()) return std::string(rendered);
    std::string out;
    out.reserve(rendered.size());
    size_t pos = 0;
    while (pos < rendered.size()) {
      const size_t p = rendered.find(prefix, pos);
      if (p == std::string::npos) {
        out.append(rendered.substr(pos));
        break;
      }
      out.append(rendered.substr(pos, p - pos));
      const size_t num_start = p + prefix.size();
      const size_t end_mark = rendered.find("__", num_start);
      if (end_mark == std::string::npos) {
        out.append(rendered.substr(p));
        break;
      }
      size_t idx = 0;
      bool ok = end_mark > num_start;
      for (size_t k = num_start; k < end_mark; ++k) {
        const char ch = rendered[k];
        if (ch < '0' || ch > '9') {
          ok = false;
          break;
        }
        idx = idx * 10 + static_cast<size_t>(ch - '0');
        if (idx >= orig.size()) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        out.append(rendered.substr(p, end_mark - p + 2));
        pos = end_mark + 2;
        continue;
      }
      const std::string& repl = orig[idx];
      const size_t span_begin = out.size();
      out += repl;
      literal_spans.emplace_back(span_begin, out.size());
      pos = end_mark + 2;
    }
    return out;
  }
};

}  // namespace

struct Api::Impl {
  Scheduler& s;
  const Tokenizer& tok;
  const ChatTemplate* tmpl;
  std::shared_ptr<const VocabTrie> trie;
  ApiConfig c;
  int32_t think_start = -1;
  int32_t think_header = -1;
  int32_t think_end = -1;
  bool mistral_dialect = false;
  bool gemma4_dialect = false;
  bool hy4_dialect = false;
  bool muse_dialect = false;
  std::shared_ptr<const std::vector<uint8_t>> ws_tokens;
  mutable std::mutex resp_store_mu;
  std::shared_ptr<ResponseStore> resp_store;

  std::shared_ptr<ResponseStore> get_response_store() const {
    std::lock_guard lk(resp_store_mu);
    return resp_store;
  }

  void set_response_store(std::shared_ptr<ResponseStore> st) {
    if (!st) return;
    std::lock_guard lk(resp_store_mu);
    resp_store = std::move(st);
  }

  int32_t active_vocab() const {
    const int32_t bv = s.backend().info().n_vocab;
    const int32_t tv = tok.n_vocab();
    return (bv > 0 && bv < tv) ? bv : tv;
  }

  void maybe_prepend_bos(std::vector<int32_t>& ids) const {
    const auto& vd = tok.data();
    if (vd.add_bos && vd.bos >= 0 && vd.bos < active_vocab()) {
      if (ids.empty() || ids.front() != vd.bos) {
        ids.insert(ids.begin(), vd.bos);
      }
    }
  }

  Impl(Scheduler& sc, const Tokenizer& t, const ChatTemplate* tp, std::shared_ptr<const VocabTrie> tr, const ApiConfig& cfg)
      : s(sc),
        tok(t),
        tmpl(tp),
        trie(std::move(tr)),
        c(cfg),
        resp_store(cfg.response_store ? cfg.response_store : std::make_shared<ResponseStore>()) {
    const int32_t nv = active_vocab();
    auto find_active = [&](std::string_view sv) -> int32_t {
      const int32_t tid = tok.find(sv);
      return (tid >= 0 && tid < nv) ? tid : -1;
    };
    const int32_t q_think_s = find_active("<think>");
    const int32_t q_think_e = find_active("</think>");
    const int32_t q_tool = find_active("<tool_call>");
    const int32_t m_think_s = find_active("[THINK]");
    const int32_t m_think_e = find_active("[/THINK]");
    const int32_t m_tool = find_active("[TOOL_CALLS]");
    const int32_t g_think_s = find_active("<|channel>");
    const int32_t g_think_e = find_active("<channel|>");
    const int32_t g_tool = find_active("<|tool_call>");
    const int32_t h_think_s = find_active("<think:opensource>");
    const int32_t h_think_e = find_active("</think:opensource>");
    const int32_t h_tool = find_active("<tool_call:opensource>");
    mistral_dialect = (m_think_s >= 0 || m_tool >= 0) && q_think_s < 0 && q_tool < 0;
    gemma4_dialect = !mistral_dialect && (g_think_e >= 0 || g_tool >= 0) && q_think_s < 0 && q_tool < 0;
    hy4_dialect = !mistral_dialect && !gemma4_dialect && (h_think_s >= 0 || h_think_e >= 0 || h_tool >= 0) && q_think_s < 0;
    const int32_t mu_start = find_active("<|start|>");
    const int32_t mu_msg = find_active("<|message|>");
    const int32_t mu_eom = find_active("<|eom|>");
    muse_dialect = !mistral_dialect && !gemma4_dialect && !hy4_dialect &&
                   mu_start >= 0 && mu_msg >= 0 && mu_eom >= 0 && q_think_s < 0;
    think_start = (q_think_s >= 0) ? q_think_s : (m_think_s >= 0 ? m_think_s : (g_think_s >= 0 ? g_think_s : h_think_s));
    think_header = gemma4_dialect ? find_active("thought") : -1;
    think_end = (q_think_e >= 0) ? q_think_e : (m_think_e >= 0 ? m_think_e : (g_think_e >= 0 ? g_think_e : h_think_e));
    auto ws = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(std::max<int32_t>(0, nv)), 0);
    for (int32_t id = 0; id < nv; ++id) {
      if (tok.is_special(id) || tok.type(id) == kTokUnused) continue;
      const std::string bytes = tok.token_bytes(id);
      if (bytes.empty()) continue;
      bool all_ws = true;
      for (unsigned char ch : bytes) {
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') {
          all_ws = false;
          break;
        }
      }
      if (all_ws) (*ws)[static_cast<size_t>(id)] = 1;
    }
    ws_tokens = std::move(ws);
  }

  // the common sampling and scheduling fields of both endpoints
  void common(const json& j, GenRequest& g, int default_max, bool* out_explicit_pos_relax = nullptr,
              bool is_chat = true, int* out_n = nullptr) const {
    const int n_req = num_int(j, "n", 1);
    if (n_req < 1 || n_req > 16)
      throw ApiError(400, "n must be between 1 and 16", "invalid_request_error", "n");
    if (out_n) *out_n = n_req;
    bool want_lp = false;
    int top_lp = 0;
    if (j.contains("logprobs") && !j["logprobs"].is_null()) {
      const json& lp = j["logprobs"];
      if (lp.is_boolean()) {
        want_lp = lp.get<bool>();
      } else if (lp.is_number_integer()) {
        const int v = num_int(j, "logprobs", 0);
        if (v < 0 || v > 20)
          throw ApiError(400, "logprobs must be between 0 and 20", "invalid_request_error", "logprobs");
        want_lp = (v > 0) || !is_chat;
        top_lp = v;
      } else {
        throw ApiError(400, "logprobs must be a boolean or integer", "invalid_request_error", "logprobs");
      }
    }
    if (j.contains("top_logprobs") && !j["top_logprobs"].is_null()) {
      const int tlp = num_int(j, "top_logprobs", 0);
      if (tlp < 0 || tlp > 20)
        throw ApiError(400, "top_logprobs must be between 0 and 20", "invalid_request_error", "top_logprobs");
      if (tlp > 0 && !want_lp)
        throw ApiError(400, "top_logprobs requires logprobs=true", "invalid_request_error", "top_logprobs");
      if (want_lp) top_lp = std::max(top_lp, tlp);
    }
    if (want_lp && !s.backend().info().logprobs) {
      throw ApiError(400, "logprobs is not supported by the active model backend", "invalid_request_error", "logprobs");
    }
    g.want_top_logprobs = want_lp ? top_lp : -1;
    int mt = default_max;
    bool has_mt = false;
    const char* mt_key = "max_tokens";
    if (j.contains("max_completion_tokens") && !j["max_completion_tokens"].is_null()) {
      mt = num_int(j, "max_completion_tokens", mt);
      has_mt = true;
      mt_key = "max_completion_tokens";
    } else if (j.contains("max_tokens") && !j["max_tokens"].is_null()) {
      mt = num_int(j, "max_tokens", mt);
      has_mt = true;
    }
    if (has_mt && mt < 1) {
      throw ApiError(400, "max_tokens must be >= 1", "invalid_request_error", mt_key);
    }
    g.max_tokens = mt;
    g.ignore_eos = bool_field(j, "ignore_eos", false);
    g.min_tokens = num_int(j, "min_tokens", 0);
    if (g.min_tokens < 0)
      throw ApiError(400, "min_tokens must be >= 0", "invalid_request_error", "min_tokens");
    if (g.max_tokens >= 0 && g.min_tokens > g.max_tokens)
      throw ApiError(400, "min_tokens must be <= max_tokens", "invalid_request_error", "min_tokens");
    auto& sc = g.sampler;
    sc.temperature = num_float(j, "temperature", c.temperature);
    sc.top_p = num_float(j, "top_p", c.top_p);
    sc.top_k = num_int(j, "top_k", c.top_k);
    sc.min_p = num_float(j, "min_p", c.min_p);
    sc.top_nsigma = (j.contains("top_nsigma") && !j["top_nsigma"].is_null())
                        ? num_float(j, "top_nsigma", c.top_nsigma)
                        : num_float(j, "top_n_sigma", c.top_nsigma);
    sc.xtc_probability = num_float(j, "xtc_probability", c.xtc_probability);
    sc.xtc_threshold = num_float(j, "xtc_threshold", c.xtc_threshold);
    sc.presence_penalty = num_float(j, "presence_penalty", c.presence_penalty);
    sc.frequency_penalty = num_float(j, "frequency_penalty", c.frequency_penalty);
    sc.repeat_penalty = (j.contains("repetition_penalty") && !j["repetition_penalty"].is_null())
                            ? num_float(j, "repetition_penalty", c.repeat_penalty)
                            : num_float(j, "repeat_penalty", c.repeat_penalty);
    sc.penalty_last_n = (j.contains("penalty_last_n") && !j["penalty_last_n"].is_null())
                            ? num_int(j, "penalty_last_n", c.penalty_last_n)
                            : num_int(j, "repeat_last_n", c.penalty_last_n);
    sc.dry_multiplier = num_float(j, "dry_multiplier", c.dry_multiplier);
    sc.dry_base = num_float(j, "dry_base", sc.dry_base);
    sc.dry_allowed_length = num_int(j, "dry_allowed_length", sc.dry_allowed_length);
    sc.dry_last_n = (j.contains("dry_penalty_last_n") && !j["dry_penalty_last_n"].is_null())
                        ? num_int(j, "dry_penalty_last_n", sc.dry_last_n)
                        : num_int(j, "dry_last_n", sc.dry_last_n);
    if (sc.temperature < 0.f || sc.temperature > 1e6f)
      throw ApiError(400, "temperature must be >= 0", "invalid_request_error", "temperature");
    if (sc.temperature > 0.f && sc.temperature < 1e-5f) sc.temperature = 0.f;
    if (sc.top_p < 0.f || sc.top_p > 1.f)
      throw ApiError(400, "top_p must be in [0, 1]", "invalid_request_error", "top_p");
    if (sc.top_nsigma < 0.f)
      throw ApiError(400, "top_nsigma must be >= 0", "invalid_request_error", "top_nsigma");
    if (sc.xtc_probability < 0.f || sc.xtc_probability > 1.f)
      throw ApiError(400, "xtc_probability must be in [0, 1]", "invalid_request_error", "xtc_probability");
    if (sc.xtc_probability > 0.f && (sc.xtc_threshold <= 0.f || sc.xtc_threshold > 0.5f))
      throw ApiError(400, "xtc_threshold must be in (0, 0.5]", "invalid_request_error", "xtc_threshold");
    if (sc.top_p == 0.f) {
      sc.temperature = 0.f;
      sc.top_p = 1.f;
    }
    if (j.contains("logit_bias") && !j["logit_bias"].is_null()) {
      if (!j["logit_bias"].is_object())
        throw ApiError(400, "logit_bias must be a JSON object", "invalid_request_error", "logit_bias");
      sc.logit_bias.clear();
      std::unordered_map<int32_t, float> bias_map;
      bias_map.reserve(j["logit_bias"].size());
      for (const auto& [k, v] : j["logit_bias"].items()) {
        if (k.empty())
          throw ApiError(400, "logit_bias keys must be non-negative integer token ids", "invalid_request_error", "logit_bias");
        int64_t tid = 0;
        for (size_t idx = 0; idx < k.size(); ++idx) {
          const char ch = k[idx];
          if (ch < '0' || ch > '9')
            throw ApiError(400, "logit_bias keys must be non-negative integer token ids", "invalid_request_error", "logit_bias");
          tid = tid * 10 + (ch - '0');
          if (tid >= active_vocab())
            throw ApiError(400, "logit_bias token id is outside the vocabulary", "invalid_request_error", "logit_bias");
        }
        if (!v.is_number())
          throw ApiError(400, "logit_bias values must be numbers in [-100, 100]", "invalid_request_error", "logit_bias");
        const double bv = v.get<double>();
        if (!std::isfinite(bv) || bv < -100.0 || bv > 100.0)
          throw ApiError(400, "logit_bias values must be in [-100, 100]", "invalid_request_error", "logit_bias");
        const int32_t id32 = static_cast<int32_t>(tid);
        if (bv == 0.0) {
          bias_map.erase(id32);
        } else {
          bias_map[id32] = static_cast<float>(bv);
        }
      }
      sc.logit_bias.reserve(bias_map.size());
      for (const auto& kv : bias_map) sc.logit_bias.emplace_back(kv.first, kv.second);
      std::sort(sc.logit_bias.begin(), sc.logit_bias.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    if (sc.min_p < 0.f || sc.min_p > 1.f)
      throw ApiError(400, "min_p must be in [0, 1]", "invalid_request_error", "min_p");
    if (sc.top_k < -1)
      throw ApiError(400, "top_k must be >= -1", "invalid_request_error", "top_k");
    if (sc.top_k < 0) sc.top_k = 0;
    if (sc.repeat_penalty <= 0.f)
      throw ApiError(400, "repetition_penalty must be > 0", "invalid_request_error", "repetition_penalty");
    if (sc.penalty_last_n < -1)
      throw ApiError(400, "penalty_last_n must be >= -1", "invalid_request_error", "penalty_last_n");
    if (sc.presence_penalty < -2.f || sc.presence_penalty > 2.f)
      throw ApiError(400, "presence_penalty must be in [-2, 2]", "invalid_request_error", "presence_penalty");
    if (sc.frequency_penalty < -2.f || sc.frequency_penalty > 2.f)
      throw ApiError(400, "frequency_penalty must be in [-2, 2]", "invalid_request_error", "frequency_penalty");
    if (sc.dry_multiplier < 0.f)
      throw ApiError(400, "dry_multiplier must be >= 0", "invalid_request_error", "dry_multiplier");
    if (sc.dry_base <= 0.f || ((sc.dry_multiplier > 0.f || (j.contains("dry_base") && !j["dry_base"].is_null())) && sc.dry_base < 1.f))
      throw ApiError(400, "dry_base must be >= 1", "invalid_request_error", "dry_base");
    if (sc.dry_allowed_length < 0)
      throw ApiError(400, "dry_allowed_length must be >= 0", "invalid_request_error", "dry_allowed_length");
    if (sc.dry_last_n < -1)
      throw ApiError(400, "dry_penalty_last_n must be >= -1", "invalid_request_error", "dry_penalty_last_n");

    if (!j.contains("seed") || j["seed"].is_null()) {
      g.seed = random_seed();
    } else if (j["seed"].is_number_unsigned()) {
      g.seed = j["seed"].get<uint64_t>();
    } else if (j["seed"].is_number_integer()) {
      const int64_t sv = j["seed"].get<int64_t>();
      if (sv == -1) g.seed = random_seed();
      else if (sv < -1) throw ApiError(400, "seed must be >= 0 or -1", "invalid_request_error", "seed");
      else g.seed = static_cast<uint64_t>(sv);
    } else {
      throw ApiError(400, "seed must be an integer", "invalid_request_error", "seed");
    }
    sc.seed = g.seed;
    g.priority = num_int(j, "priority", 0);
    int vd = num_int(j, "vx_draft", -1);
    if (vd < -1) throw ApiError(400, "vx_draft must be >= -1", "invalid_request_error", "vx_draft");
    if (vd >= 0) vd = std::min(vd, std::max(0, s.backend().info().max_rows - 1));
    g.draft_nodes = vd;
    const bool has_vx_relax = j.contains("vx_relax") && !j["vx_relax"].is_null();
    const bool has_relax_r_alias = !has_vx_relax && j.contains("relax_r") && !j["relax_r"].is_null();
    const bool has_req_relax = has_vx_relax || has_relax_r_alias;
    const char* relax_key = has_vx_relax ? "vx_relax" : (has_relax_r_alias ? "relax_r" : "vx_relax");
    const bool has_vx_relax_prose = j.contains("vx_relax_prose") && !j["vx_relax_prose"].is_null();
    const bool has_relax_prose_alias = !has_vx_relax_prose && j.contains("relax_r_prose") && !j["relax_r_prose"].is_null();
    const bool has_req_relax_prose = has_vx_relax_prose || has_relax_prose_alias;
    const char* relax_prose_key = has_vx_relax_prose ? "vx_relax_prose" : (has_relax_prose_alias ? "relax_r_prose" : "vx_relax_prose");
    const bool req_relax_auto = has_req_relax && j[relax_key].is_string() && j[relax_key].get<std::string>() == "auto";
    const float req_relax = req_relax_auto ? 0.30f : (has_req_relax ? num_float(j, relax_key, c.relax_r) : c.relax_r);
    const float req_relax_prose = has_req_relax_prose
                                      ? num_float(j, relax_prose_key, c.relax_r_prose)
                                      : (req_relax_auto ? 0.10f : ((has_req_relax && req_relax == 0.f) ? 0.f : c.relax_r_prose));
    if (req_relax < 0.f || req_relax > 1.f)
      throw ApiError(400, "vx_relax must be in [0, 1]", "invalid_request_error", "vx_relax");
    if (has_req_relax_prose && (req_relax_prose < -1.f || req_relax_prose > 1.f))
      throw ApiError(400, "vx_relax_prose must be in [-1, 1]", "invalid_request_error", "vx_relax_prose");
    const bool explicit_pos_relax = (has_req_relax && req_relax > 0.f) || (has_req_relax_prose && req_relax_prose > 0.f);
    if (out_explicit_pos_relax) *out_explicit_pos_relax = explicit_pos_relax;
    const std::string& bmode = s.backend().info().mode;
    const bool exact_or_repro = s.reproducible() || (!bmode.empty() && bmode != "default" && bmode != "fast" && bmode != "mock");
    if (explicit_pos_relax) {
      if (c.relax_disabled)
        throw ApiError(400, "relaxed acceptance is disabled on this server (--no-relax / --disable relax / --relax 0)",
                       "invalid_request_error", "vx_relax");
      if (exact_or_repro)
        throw ApiError(400, "vx_relax is lossy and cannot be used in exact or reproducible mode", "invalid_request_error", "vx_relax");
      if (has_req_relax && req_relax > 0.f && req_relax < c.relax_min_r)
        throw ApiError(400, "vx_relax below 0.30 requires server --opt-in relax", "invalid_request_error", "vx_relax");
      const float min_prose = c.relax_min_r > 0.f ? 0.10f : 0.f;
      if (has_req_relax_prose && req_relax_prose > 0.f && req_relax_prose < min_prose)
        throw ApiError(400, "vx_relax_prose below 0.10 requires server --opt-in relax", "invalid_request_error", "vx_relax_prose");
      if (!sc.greedy() || sc.grammar || sc.repeat_penalty != 1.f || sc.presence_penalty != 0.f ||
          sc.frequency_penalty != 0.f || sc.dry_multiplier > 0.f || !sc.logit_bias.empty()) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)", "invalid_request_error", "vx_relax");
      }
    }
    if (!c.relax_disabled && !exact_or_repro && sc.greedy() && !sc.grammar && sc.repeat_penalty == 1.f &&
        sc.presence_penalty == 0.f && sc.frequency_penalty == 0.f && sc.dry_multiplier <= 0.f && sc.logit_bias.empty() &&
        (req_relax > 0.f || req_relax_prose > 0.f)) {
      sc.relax_r = req_relax;
      sc.relax_r_prose = (req_relax_prose >= 0.f) ? req_relax_prose : req_relax;
      sc.relax_domain = req_relax_auto || (!has_req_relax && c.relax_domain);
    }
    g.reuse = bool_field(j, "vx_reuse", c.reuse);
    if (j.contains("vx_ko_en_penalty") && !j["vx_ko_en_penalty"].is_null()) {
      const json& kp = j["vx_ko_en_penalty"];
      if (kp.is_boolean()) {
        g.ko_en_penalty_override = kp.get<bool>() ? spec::kDefaultKoEnPenalty : 0.f;
        g.ko_en_penalty_force = false;
      } else if (kp.is_number()) {
        const double v = kp.get<double>();
        if (!std::isfinite(v) || v < 0.0 || v > 10.0)
          throw ApiError(400, "vx_ko_en_penalty must be in [0, 10]", "invalid_request_error", "vx_ko_en_penalty");
        g.ko_en_penalty_override = static_cast<float>(v);
        g.ko_en_penalty_force = false;
      } else if (kp.is_string()) {
        const std::string raw_s = kp.get<std::string>();
        if (raw_s.empty())
          throw ApiError(400, "vx_ko_en_penalty string must not be empty", "invalid_request_error", "vx_ko_en_penalty");
        spec::KoEnPenaltyConfig parsed;
        try {
          parsed = spec::parse_ko_en_penalty_opt(raw_s, /*auto_default_on=*/false);
        } catch (const std::exception& e) {
          throw ApiError(400, e.what(), "invalid_request_error", "vx_ko_en_penalty");
        }
        g.ko_en_penalty_override = parsed.enabled ? parsed.penalty : 0.f;
        g.ko_en_penalty_force = parsed.force;
      } else {
        throw ApiError(400, "vx_ko_en_penalty must be a boolean, number in [0, 10], or string (off|auto|force|force:<val>)",
                       "invalid_request_error", "vx_ko_en_penalty");
      }
    }
    if (j.contains("vx_ko_en_penalty_force") && !j["vx_ko_en_penalty_force"].is_null()) {
      if (!j["vx_ko_en_penalty_force"].is_boolean())
        throw ApiError(400, "vx_ko_en_penalty_force must be a boolean", "invalid_request_error", "vx_ko_en_penalty_force");
      const bool f = j["vx_ko_en_penalty_force"].get<bool>();
      if (f && g.ko_en_penalty_override < 0.f) {
        g.ko_en_penalty_override = spec::kDefaultKoEnPenalty;
      }
      g.ko_en_penalty_force = f && (g.ko_en_penalty_override > 0.f);
    }
    if ((g.ko_en_penalty_override > 0.f || g.ko_en_penalty_force) && !s.backend().info().supports_ko_en_penalty) {
      throw ApiError(400, "vx_ko_en_penalty is not supported by the active backend architecture",
                     "invalid_request_error", "vx_ko_en_penalty");
    }
    g.repeat_stop = num_int(j, "repeat_stop", -1);
    if (g.repeat_stop < -1) throw ApiError(400, "repeat_stop must be >= -1", "invalid_request_error", "repeat_stop");
    int think_budget = num_int(j, "reasoning_budget_tokens", num_int(j, "max_thinking_tokens", c.max_think_tokens));
    if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null()) {
      if (!j["chat_template_kwargs"].is_object())
        throw ApiError(400, "chat_template_kwargs must be an object", "invalid_request_error", "chat_template_kwargs");
      const json& kw = j["chat_template_kwargs"];
      think_budget = num_int(kw, "reasoning_budget_tokens", num_int(kw, "thinking_budget", think_budget));
    }
    if (think_budget < -1)
      throw ApiError(400, "reasoning_budget_tokens must be >= -1", "invalid_request_error", "reasoning_budget_tokens");
    g.max_think_tokens = think_budget;
  }

  std::shared_ptr<const spec::Grammar> grammar(const std::string& gbnf, const std::string& root, bool lazy,
                                               bool allow_leading_ws = true,
                                               const char* param = "response_format",
                                               int32_t trigger_override = -2) const {
    GrammarSpec gs;
    if (allow_leading_ws) {
      gs.gbnf = gbnf + "\nvxroot ::= ([ \\t\\n] ([ \\t\\n] ([ \\t\\n])?)?)? " + root + "\n";
      gs.root = "vxroot";
    } else {
      gs.gbnf = gbnf;
      gs.root = root;
    }
    gs.trigger = (trigger_override != -2) ? trigger_override : (lazy ? think_end : -1);
    gs.think_open = think_start;
    gs.think_close = think_end;
    gs.start_in_think = lazy;
    gs.end_tokens = s.backend().info().eos;
    try {
      return make_grammar(gs, trie);
    } catch (const RequestError&) {
      throw;
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("grammar: ") + e.what(), "invalid_request_error", param);
    }
  }

  static bool has_strict_tool(const json& tools, const std::string& only = {}) {
    if (!tools.is_array()) return false;
    for (const auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      if (!fn.is_object()) continue;
      if (!only.empty() && fn.value("name", std::string()) != only) continue;
      if (fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>()) {
        return true;
      }
    }
    return false;
  }

  static bool is_g4_bare_key(const std::string& k) {
    if (k.empty() || k.size() > 64) return false;
    auto is_alpha = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
    auto is_alnum = [&](char c) { return is_alpha(c) || (c >= '0' && c <= '9') || c == '-'; };
    if (!is_alpha(k[0])) return false;
    for (size_t i = 1; i < k.size(); ++i) {
      if (!is_alnum(k[i])) return false;
    }
    return true;
  }

  static std::string g4_const_expr(const json& v, int depth = 0) {
    if (depth > 16) throw std::runtime_error("const/enum nesting depth exceeded");
    if (v.is_string()) {
      const std::string s = v.get<std::string>();
      if (s.find("<|\"|>") != std::string::npos) {
        throw std::runtime_error("Gemma 4 DSL string literal cannot contain <|\"|>");
      }
      return gbnf_literal("<|\"|>" + s + "<|\"|>");
    }
    if (v.is_boolean()) return v.get<bool>() ? "\"true\"" : "\"false\"";
    if (v.is_null()) return "\"null\"";
    if (v.is_number()) return gbnf_literal(v.dump());
    if (v.is_array()) {
      std::string out = "\"[\" vxws";
      for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) out += " vxws \",\" vxws";
        out += " " + g4_const_expr(v[i], depth + 1);
      }
      out += " vxws \"]\"";
      return out;
    }
    if (v.is_object()) {
      std::string out = "\"{\" vxws";
      size_t idx = 0;
      for (const auto& [k, val] : v.items()) {
        if (idx++ > 0) out += " vxws \",\" vxws";
        const std::string kl = is_g4_bare_key(k) ? gbnf_literal(k) : gbnf_literal("<|\"|>" + k + "<|\"|>");
        out += " " + kl + " vxws \":\" vxws " + g4_const_expr(val, depth + 1);
      }
      out += " vxws \"}\"";
      return out;
    }
    throw std::runtime_error("unsupported const/enum value type");
  }

  // Compiles a JSON Schema object into Gemma 4 tool-call DSL GBNF rules rooted at `root_name`.
  // Under `strict == true`, any unsupported JSON Schema constraint throws std::runtime_error (surfaced as HTTP 400).
  static void build_gemma4_schema_gbnf(const json& raw_schema, const std::string& pfx,
                                       bool strict, std::string& out_rules, std::string& out_rule_name) {
    int seq = 0;
    auto fresh = [&](const char* tag) -> std::string {
      return std::format("{}-{}-{}", pfx, tag, seq++);
    };
    auto join_seq = [](const std::string& a, const std::string& b) -> std::string {
      if (a.empty()) return b;
      if (b.empty()) return a;
      return a + " " + b;
    };

    static const std::unordered_set<std::string> kUnsupportedStrict = {
        "anyOf", "oneOf", "allOf", "not", "$ref", "$defs", "definitions",
        "pattern", "format", "minLength", "maxLength",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minItems", "maxItems", "uniqueItems",
        "minProperties", "maxProperties", "patternProperties",
        "dependencies", "dependentRequired", "dependentSchemas",
        "if", "then", "else", "prefixItems", "contains", "propertyNames",
        "unevaluatedProperties", "unevaluatedItems",
    };

    std::function<std::string(const json&, int)> compile = [&](const json& s, int depth) -> std::string {
      if (depth > 24) throw std::runtime_error("JSON Schema nesting depth exceeded");
      if (s.is_boolean()) {
        if (!s.get<bool>()) throw std::runtime_error("unsatisfiable boolean false schema");
        return "vxg4val";
      }
      if (!s.is_object()) throw std::runtime_error("schema node must be a JSON object or boolean");
      if (strict) {
        for (auto it = s.begin(); it != s.end(); ++it) {
          const std::string& k = it.key();
          if (kUnsupportedStrict.count(k)) {
            throw std::runtime_error(std::format("unsupported JSON Schema keyword '{}' for Gemma 4 strict tool calling", k));
          }
        }
      }
      if (s.contains("const")) {
        const std::string rn = fresh("c");
        out_rules += rn + " ::= " + g4_const_expr(s["const"]) + "\n";
        return rn;
      }
      if (s.contains("enum")) {
        if (!s["enum"].is_array() || s["enum"].empty()) {
          throw std::runtime_error("enum must be a non-empty array");
        }
        std::string alts;
        for (const auto& ev : s["enum"]) {
          alts += (alts.empty() ? "" : " | ") + g4_const_expr(ev);
        }
        const std::string rn = fresh("e");
        out_rules += rn + " ::= " + alts + "\n";
        return rn;
      }

      auto compile_object = [&]() -> std::string {
        std::unordered_set<std::string> req_set;
        std::vector<std::string> req_order;
        if (s.contains("required")) {
          if (!s["required"].is_array()) throw std::runtime_error("required must be an array of strings");
          for (const auto& rq : s["required"]) {
            if (!rq.is_string()) throw std::runtime_error("required entries must be strings");
            const std::string k = rq.get<std::string>();
            if (req_set.insert(k).second) req_order.push_back(k);
          }
        }

        bool allow_extra = true;
        std::string extra_val_rule = "vxg4val";
        if (s.contains("additionalProperties")) {
          const json& ap = s["additionalProperties"];
          if (ap.is_boolean()) {
            allow_extra = ap.get<bool>();
          } else if (ap.is_object()) {
            allow_extra = true;
            extra_val_rule = compile(ap, depth + 1);
          } else {
            throw std::runtime_error("additionalProperties must be a boolean or schema object");
          }
        }

        struct PropEntry {
          std::string prop_rule;
          bool required = false;
        };
        std::vector<PropEntry> entries;
        std::unordered_set<std::string> seen_props;
        auto add_prop = [&](const std::string& k, const std::string& vr, bool is_req) {
          if (!is_g4_bare_key(k) && k.find("<|\"|>") != std::string::npos) {
            throw std::runtime_error("property name cannot contain <|\"|>");
          }
          const std::string kl = is_g4_bare_key(k) ? gbnf_literal(k) : gbnf_literal("<|\"|>" + k + "<|\"|>");
          const std::string pr = fresh("p");
          out_rules += pr + " ::= " + kl + " vxws \":\" vxws " + vr + "\n";
          entries.push_back({pr, is_req});
        };

        if (s.contains("properties")) {
          if (!s["properties"].is_object()) throw std::runtime_error("properties must be an object");
          for (const auto& [k, ps] : s["properties"].items()) {
            seen_props.insert(k);
            const std::string vr = compile(ps, depth + 1);
            add_prop(k, vr, req_set.count(k) > 0);
          }
        }
        for (const auto& rk : req_order) {
          if (!seen_props.count(rk)) {
            if (!allow_extra) {
              throw std::runtime_error(std::format("required property '{}' is not declared and additionalProperties is false", rk));
            }
            add_prop(rk, extra_val_rule, true);
          }
        }

        if (strict && !entries.empty() && allow_extra) {
          throw std::runtime_error(
              "Gemma 4 strict tool schema with declared properties requires additionalProperties: false");
        }

        std::string extra_pair;
        if (allow_extra) {
          if (extra_val_rule == "vxg4val") {
            extra_pair = "vxg4pair";
          } else {
            extra_pair = fresh("ap");
            out_rules += extra_pair + " ::= vxg4key vxws \":\" vxws " + extra_val_rule + "\n";
          }
        }

        const std::string obj_r = fresh("obj");
        if (entries.empty()) {
          if (!allow_extra) {
            out_rules += obj_r + " ::= \"{\" vxws \"}\"\n";
          } else if (extra_pair == "vxg4pair") {
            return "vxg4obj";
          } else {
            out_rules += obj_r + " ::= \"{\" vxws (" + extra_pair + " (vxws \",\" vxws " + extra_pair + ")*)? vxws \"}\"\n";
          }
          return obj_r;
        }

        const size_t M = entries.size();
        std::vector<uint8_t> need_f(M + 1, 0);
        need_f[0] = 1;
        for (size_t i = 0; i < M; ++i) {
          if (need_f[i] && !entries[i].required) need_f[i + 1] = 1;
        }
        std::vector<std::string> tail_f(M + 1), tail_t(M + 1);
        if (!extra_pair.empty()) {
          if (need_f[M]) {
            tail_f[M] = fresh("ef");
            out_rules += tail_f[M] + " ::= (" + extra_pair + " (vxws \",\" vxws " + extra_pair + ")*)?\n";
          }
          tail_t[M] = fresh("et");
          out_rules += tail_t[M] + " ::= (vxws \",\" vxws " + extra_pair + ")*\n";
        }
        for (size_t i = M; i-- > 0;) {
          const auto& e = entries[i];
          if (i > 0) {
            tail_t[i] = fresh("tt");
            if (e.required) {
              out_rules += tail_t[i] + " ::= " + join_seq("vxws \",\" vxws " + e.prop_rule, tail_t[i + 1]) + "\n";
            } else {
              out_rules += tail_t[i] + " ::= " + join_seq("(vxws \",\" vxws " + e.prop_rule + ")?", tail_t[i + 1]) + "\n";
            }
          }
          if (need_f[i]) {
            tail_f[i] = fresh("tf");
            const std::string take = join_seq(e.prop_rule, tail_t[i + 1]);
            if (e.required) {
              out_rules += tail_f[i] + " ::= " + take + "\n";
            } else if (tail_f[i + 1].empty()) {
              out_rules += tail_f[i] + " ::= (" + take + ")?\n";
            } else {
              out_rules += tail_f[i] + " ::= " + take + " | " + tail_f[i + 1] + "\n";
            }
          }
        }
        out_rules += obj_r + " ::= \"{\" vxws " + tail_f[0] + " vxws \"}\"\n";
        return obj_r;
      };

      auto compile_array = [&]() -> std::string {
        if (!s.contains("items")) return "vxg4arr";
        const json& it = s["items"];
        if (it.is_boolean()) {
          if (!it.get<bool>()) {
            const std::string rn = fresh("arr");
            out_rules += rn + " ::= \"[\" vxws \"]\"\n";
            return rn;
          }
          return "vxg4arr";
        }
        const std::string el = compile(it, depth + 1);
        const std::string rn = fresh("arr");
        out_rules += rn + " ::= \"[\" vxws (" + el + " (vxws \",\" vxws " + el + ")*)? vxws \"]\"\n";
        return rn;
      };

      auto compile_type = [&](const std::string& tp) -> std::string {
        if (tp == "object") return compile_object();
        if (tp == "array") return compile_array();
        if (tp == "string") return "vxg4str";
        if (tp == "integer") return "vxg4int";
        if (tp == "number") return "vxg4num";
        if (tp == "boolean") return "vxg4bool";
        if (tp == "null") return "vxg4null";
        throw std::runtime_error(std::format("unsupported JSON Schema type '{}'", tp));
      };

      if (s.contains("type")) {
        const json& t = s["type"];
        if (t.is_string()) return compile_type(t.get<std::string>());
        if (t.is_array() && !t.empty()) {
          std::string alts;
          for (const auto& ti : t) {
            if (!ti.is_string()) throw std::runtime_error("type array entries must be strings");
            alts += (alts.empty() ? "" : " | ") + compile_type(ti.get<std::string>());
          }
          const std::string rn = fresh("u");
          out_rules += rn + " ::= " + alts + "\n";
          return rn;
        }
        throw std::runtime_error("type must be a string or non-empty array of strings");
      }
      if (s.contains("properties") || s.contains("required") || s.contains("additionalProperties")) {
        return compile_object();
      }
      if (s.contains("items")) return compile_array();
      return "vxg4val";
    };

    const json norm = normalize_tool_param_schema(raw_schema);
    if (strict && norm.is_object() && norm.contains("type") && norm["type"].is_string() &&
        norm["type"].get<std::string>() != "object") {
      throw std::runtime_error("strict tool parameters root schema must have type \"object\"");
    }
    out_rule_name = compile(norm, 0);
  }

  // The Qwen3.8/Qwen4 template's call form as a grammar: per declared function its own parameter names (required
  // parameters enforced in schema order, optional parameters freely allowed) and values typed by its JSON schema
  // (integer / number / boolean / string enum exact; other strings and objects as multi-line free text allowing
  // HTML/JSX/XML/C++ '<' lines and excluding only the exact '</parameter>' closing tag line).
  std::string tool_gbnf(const json& tools, const std::string& only, bool parallel, bool after_trigger = false) const {
    if (hy4_dialect) {
      std::string g, alts;
      int n_fn = 0;
      for (const auto& t : tools) {
        const json& fn = t.contains("function") ? t["function"] : t;
        const std::string name = fn.value("name", std::string());
        if (name.empty() || (!only.empty() && name != only)) continue;
        std::string arg_alts;
        if (fn.contains("parameters") && fn["parameters"].is_object() &&
            fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
          for (const auto& [pname, _] : fn["parameters"]["properties"].items()) {
            const std::string piece =
                "\"<arg_key:opensource>\" " + gbnf_literal(pname) +
                " \"</arg_key:opensource><arg_value:opensource>\" vxh4val \"</arg_value:opensource>\"";
            arg_alts += (arg_alts.empty() ? "" : " | ") + piece;
          }
        }
        const std::string rf = std::format("vxh4f{}", n_fn);
        if (!arg_alts.empty()) {
          g += rf + " ::= " + gbnf_literal(name) + " (" + arg_alts + ")* \"</tool_call:opensource>\"\n";
        } else {
          g += rf + " ::= " + gbnf_literal(name) + " \"</tool_call:opensource>\"\n";
        }
        alts += (alts.empty() ? "" : " | ") + rf;
        ++n_fn;
      }
      if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
      if (after_trigger) {
        g += parallel ? ("root ::= (" + alts + ") (vxws vxcall)*\n")
                      : ("root ::= (" + alts + ")\n");
      } else {
        g += parallel ? "root ::= vxcall (vxws vxcall)*\n" : "root ::= vxcall\n";
      }
      g += "vxcall ::= \"<tool_call:opensource>\" (" + alts + ")\n";
      g += "vxws ::= [ \\t\\n]{0,4}\n";
      g += "vxh4val ::= [^<]{0,4096}\n";
      return g;
    }
    if (gemma4_dialect) {
      std::string g, alts, schema_rules;
      int n_fn = 0;
      for (const auto& t : tools) {
        const json& fn = t.contains("function") ? t["function"] : t;
        const std::string name = fn.value("name", std::string());
        if (name.empty() || (!only.empty() && name != only)) continue;
        const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
        std::string args_rule = "vxg4obj";
        if (fn.contains("parameters") && !fn["parameters"].is_null()) {
          const json& params = fn["parameters"];
          if (params.is_boolean()) {
            if (!params.get<bool>()) {
              throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", name),
                             "invalid_request_error", "tools");
            }
          } else if (params.is_object() && !params.empty()) {
            const std::string pfx = std::format("vxg4s{}", n_fn);
            try {
              std::string sub_rules, sub_root;
              build_gemma4_schema_gbnf(params, pfx, strict, sub_rules, sub_root);
              schema_rules += sub_rules;
              args_rule = sub_root;
            } catch (const std::exception& e) {
              if (strict) {
                throw ApiError(400, std::format("tool '{}' strict parameters schema: {}", name, e.what()),
                               "invalid_request_error", "tools");
              }
            }
          }
        }
        const std::string rf = std::format("vxf{}", n_fn);
        g += rf + " ::= " + gbnf_literal(name) + " " + args_rule + "\n";
        alts += (alts.empty() ? "" : " | ") + rf;
        ++n_fn;
      }
      if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
      if (after_trigger) {
        g += parallel ? ("root ::= \"call:\" (" + alts + ") \"<tool_call|>\" (vxws vxcall)*\n")
                      : ("root ::= \"call:\" (" + alts + ") \"<tool_call|>\"\n");
      } else {
        g += parallel ? "root ::= vxcall (vxws vxcall)*\n" : "root ::= vxcall\n";
      }
      g += "vxcall ::= \"<|tool_call>call:\" (" + alts + ") \"<tool_call|>\"\n";
      if (!schema_rules.empty()) g += schema_rules;
      g += "vxws ::= [ \\t\\n]{0,4}\n";
      g += "vxg4obj ::= \"{\" vxws (vxg4pair (vxws \",\" vxws vxg4pair)*)? vxws \"}\"\n";
      g += "vxg4pair ::= vxg4key vxws \":\" vxws vxg4val\n";
      g += "vxg4key ::= [A-Za-z_][A-Za-z0-9_-]{0,63}\n";
      g += "vxg4arr ::= \"[\" vxws (vxg4val (vxws \",\" vxws vxg4val)*)? vxws \"]\"\n";
      g += "vxg4val ::= vxg4obj | vxg4arr | vxg4str | vxg4num | vxg4bool | vxg4null\n";
      g += "vxg4str ::= \"<|\\\"|>\" ([^<] | \"<\" ((\"|\" (\"\\\"\" \"|\"?)?)? \"<\")* ([^|<] | \"|\" ([^\\\"<] | \"\\\"\" ([^|<] | \"|\" [^><]))))* (\"<\" ((\"|\" (\"\\\"\" \"|\"?)?)? \"<\")* (\"|\" (\"\\\"\" \"|\"?)?)?)? \"<|\\\"|>\"\n";
      g += "vxg4int ::= \"-\"? (\"0\" | [1-9] [0-9]{0,15})\n";
      g += "vxg4num ::= \"-\"? (\"0\" | [1-9] [0-9]{0,15}) (\".\" [0-9]{1,16})? ([eE] [+-]? [0-9]{1,4})?\n";
      g += "vxg4bool ::= \"true\" | \"false\"\n";
      g += "vxg4null ::= \"null\"\n";
      return g;
    }
    if (mistral_dialect) {
      std::string g, alts, schema_rules;
      bool need_generic_obj = false;
      int n_fn = 0;
      for (const auto& t : tools) {
        const json& fn = t.contains("function") ? t["function"] : t;
        const std::string name = fn.value("name", std::string());
        if (name.empty() || (!only.empty() && name != only)) continue;
        const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
        std::string args_rule = "vxjobj";
        if (fn.contains("parameters") && !fn["parameters"].is_null()) {
          const json& params = fn["parameters"];
          if (params.is_boolean()) {
            if (!params.get<bool>()) {
              throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", name),
                             "invalid_request_error", "tools");
            }
          } else if (params.is_object() && !params.empty()) {
            const std::string pfx = std::format("vxtool-args-{}", n_fn);
            try {
              const std::string sub = json_schema_to_gbnf(normalize_tool_param_schema(params).dump());
              schema_rules += prefix_gbnf_rules(sub, pfx);
              args_rule = pfx;
            } catch (const std::exception& e) {
              if (strict) {
                throw ApiError(400, std::format("tool '{}' strict parameters schema: {}", name, e.what()),
                               "invalid_request_error", "tools");
              }
            }
          }
        }
        if (args_rule == "vxjobj") need_generic_obj = true;
        const std::string rf = std::format("vxf{}", n_fn);
        g += rf + " ::= " + gbnf_literal(name) + " (\"[CALL_ID]\" vxcallid)? \"[ARGS]\" " + args_rule + "\n";
        alts += (alts.empty() ? "" : " | ") + rf;
        ++n_fn;
      }
      if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
      if (after_trigger) {
        g += parallel ? ("root ::= (" + alts + ") (vxws vxcall)*\n") : ("root ::= (" + alts + ")\n");
      } else {
        g += parallel ? "root ::= vxcall (vxws vxcall)*\n" : "root ::= vxcall\n";
      }
      g += "vxcall ::= \"[TOOL_CALLS]\" (" + alts + ")\n";
      g += "vxcallid ::= [A-Za-z0-9_-]{1,64}\n";
      g += "vxws ::= [ \\t\\n]{0,4}\n";
      if (!schema_rules.empty()) g += schema_rules;
      if (need_generic_obj) {
        g += R"(vxjobj ::= "{" vxws (vxjpair (vxws "," vxws vxjpair)*)? vxws "}"
vxjpair ::= vxjstr vxws ":" vxws vxjval
vxjarr ::= "[" vxws (vxjval (vxws "," vxws vxjval)*)? vxws "]"
vxjval ::= vxjobj | vxjarr | vxjstr | vxjnum | "true" | "false" | "null"
vxjstr ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
vxjnum ::= "-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [+-]? [0-9]{1,4})?
)";
      }
      return g;
    }
    std::string g, alts, schema_rules;
    int n_fn = 0;
    int n_sub_schema = 0;
    for (const auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      const std::string name = fn.value("name", std::string());
      if (name.empty() || (!only.empty() && name != only)) continue;
      const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
      if (fn.contains("parameters") && fn["parameters"].is_boolean() && !fn["parameters"].get<bool>()) {
        throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", name),
                       "invalid_request_error", "tools");
      }
      const std::string rf = std::format("vxf{}", n_fn), ropt = std::format("vxo{}", n_fn);
      std::unordered_map<std::string, bool> required_set;
      std::vector<std::string> required_order;
      if (fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("required") && fn["parameters"]["required"].is_array()) {
        for (const auto& rq : fn["parameters"]["required"]) {
          if (rq.is_string()) {
            const std::string rname = rq.get<std::string>();
            if (!rname.empty() && !required_set.count(rname)) {
              required_set[rname] = true;
              required_order.push_back(rname);
            }
          }
        }
      }
      auto param_expr = [&](const std::string& pname, const json* ps) -> std::string {
        std::string val = "vxtext";
        if (ps && ps->is_object()) {
          const std::string type = ps->contains("type") && (*ps)["type"].is_string() ? (*ps)["type"].get<std::string>() : "";
          if (ps->contains("const")) {
            const json& cv = (*ps)["const"];
            val = gbnf_literal(cv.is_string() ? cv.get<std::string>()
                                              : cv.dump(-1, ' ', false, json::error_handler_t::replace));
          } else if (ps->contains("enum") && (*ps)["enum"].is_array() && !(*ps)["enum"].empty()) {
            val.clear();
            for (const auto& e : (*ps)["enum"])
              val += (val.empty() ? "(" : " | ") + gbnf_literal(e.is_string() ? e.get<std::string>() : e.dump());
            val += ")";
          } else if (type == "integer") {
            val = "vxint";
          } else if (type == "number") {
            val = "vxnum";
          } else if (type == "boolean") {
            val = "(\"true\" | \"false\")";
          } else if (type == "object" || type == "array" || ps->contains("properties") || ps->contains("items")) {
            const std::string pfx = std::format("vxqp{}", n_sub_schema++);
            try {
              const std::string sub = json_schema_to_gbnf(ps->dump());
              schema_rules += prefix_gbnf_rules(sub, pfx);
              val = pfx;
            } catch (const std::exception& e) {
              if (strict) {
                throw ApiError(400, std::format("tool '{}' strict parameter '{}' schema: {}", name, pname, e.what()),
                               "invalid_request_error", "tools");
              }
            }
          }
        }
        return std::string("\"<parameter=\" ") + gbnf_literal(pname) + " \">\\n\" " + val + " \"\\n</parameter>\\n\"";
      };
      std::vector<std::string> req_rules;
      std::string opt_alts;
      int n_opt = 0;
      std::unordered_map<std::string, bool> seen_props;
      if (fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        for (const auto& [pname, ps] : fn["parameters"]["properties"].items()) {
          seen_props[pname] = true;
          const std::string expr = param_expr(pname, &ps);
          if (required_set.count(pname)) {
            const std::string rr = std::format("vxr{}-{}", n_fn, req_rules.size());
            g += rr + " ::= " + expr + "\n";
            req_rules.push_back(rr);
          } else {
            opt_alts += (opt_alts.empty() ? "" : " | ") + expr;
            ++n_opt;
          }
        }
      }
      for (const auto& rname : required_order) {
        if (!seen_props.count(rname)) {
          const std::string rr = std::format("vxr{}-{}", n_fn, req_rules.size());
          g += rr + " ::= " + param_expr(rname, nullptr) + "\n";
          req_rules.push_back(rr);
        }
      }
      if (n_opt > 0) g += ropt + " ::= " + opt_alts + "\n";
      std::string body_expr;
      if (req_rules.empty()) {
        if (n_opt > 0) body_expr = std::format("{}{{0,{}}} ", ropt, n_opt);
      } else {
        const std::string opt_slot =
            n_opt > 0 ? (n_opt == 1 ? (ropt + "? ") : std::format("{}{{0,{}}} ", ropt, n_opt)) : std::string();
        if (n_opt > 0) body_expr += opt_slot;
        for (const auto& rr : req_rules) {
          body_expr += rr + " ";
          if (n_opt > 0) body_expr += opt_slot;
        }
      }
      g += rf + " ::= " + gbnf_literal(name) + " \">\\n\" " + body_expr + "\"</function>\\n</tool_call>\"\n";
      alts += (alts.empty() ? "" : " | ") + rf;
      ++n_fn;
    }
    if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
    if (after_trigger) {
      g += parallel ? ("root ::= \"\\n<function=\" (" + alts + ") (\"\\n\" vxcall)*\n")
                    : ("root ::= \"\\n<function=\" (" + alts + ")\n");
    } else {
      g += parallel ? "root ::= vxcall (\"\\n\" vxcall)*\n" : "root ::= vxcall\n";
    }
    g += "vxcall ::= \"<tool_call>\\n<function=\" (" + alts + ")\n";
    if (!schema_rules.empty()) g += schema_rules;
    g += "vxint ::= \"-\"? [0-9] [0-9]{0,15}\n";
    g += "vxnum ::= \"-\"? [0-9] [0-9]{0,15} (\".\" [0-9]{1,16})?\n";
    g += "vxtext ::= vxline (\"\\n\" vxline)*\n";
    g += "vxline ::= ([^<\\n] [^\\n]* | \"<\" vxlt?)?\n";
    g += "vxlt ::= [^/\\n] [^\\n]* | \"/\" ([^p\\n] [^\\n]* | \"p\" ([^a\\n] [^\\n]* | \"a\" ([^r\\n] [^\\n]* | \"r\" ([^a\\n] [^\\n]* | \"a\" ([^m\\n] [^\\n]* | \"m\" ([^e\\n] [^\\n]* | \"e\" ([^t\\n] [^\\n]* | \"t\" ([^e\\n] [^\\n]* | \"e\" ([^r\\n] [^\\n]* | \"r\" ([^>\\n] [^\\n]* | \">\" [^\\n]+)?)?)?)?)?)?)?)?)?)?\n";
    return g;
  }

  json chat_kwargs(const json& j) const {
    if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null() && !j["chat_template_kwargs"].is_object())
      throw ApiError(400, "chat_template_kwargs must be an object", "invalid_request_error", "chat_template_kwargs");
    json kw = j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object() ? j["chat_template_kwargs"] : json::object();
    for (const char* reserved : {"messages", "tools", "add_generation_prompt", "bos_token", "eos_token", "strftime_now"}) {
      if (kw.contains(reserved)) {
        throw ApiError(400, std::format("chat_template_kwargs cannot override reserved variable '{}'", reserved),
                       "invalid_request_error", "chat_template_kwargs");
      }
    }
    if (j.contains("enable_thinking") && !j["enable_thinking"].is_null()) {
      const bool et = bool_field(j, "enable_thinking", true);
      if (!kw.contains("enable_thinking")) kw["enable_thinking"] = et;
    }
    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null() && !kw["enable_thinking"].is_boolean())
      throw ApiError(400, "enable_thinking must be a boolean", "invalid_request_error", "enable_thinking");
    if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) {
      if (!j["reasoning_effort"].is_string())
        throw ApiError(400, "reasoning_effort must be a string", "invalid_request_error", "reasoning_effort");
      if (!kw.contains("reasoning_effort")) {
        std::string e = j["reasoning_effort"].get<std::string>();
        if (e == "minimal") e = "low";
        kw["reasoning_effort"] = e;
      }
    }
    if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string() && !kw.contains("enable_thinking")) {
      const std::string re = kw["reasoning_effort"].get<std::string>();
      if (re == "none" || re == "off" || re == "false") {
        kw["enable_thinking"] = false;
      } else if (re == "low" || re == "medium" || re == "high" || re == "xhigh" || re == "minimal") {
        kw["enable_thinking"] = true;
      }
    }
    const bool has_structured_rf =
        j.contains("response_format") && j["response_format"].is_object() &&
        j["response_format"].contains("type") && j["response_format"]["type"].is_string() &&
        (j["response_format"]["type"].get<std::string>() == "json_object" ||
         j["response_format"]["type"].get<std::string>() == "json_schema");
    if (!kw.contains("enable_thinking") && !kw.contains("reasoning_effort") &&
        (!c.thinking_default || has_structured_rf)) {
      kw["enable_thinking"] = false;
    }
    if (hy4_dialect) {
      if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
        const std::string re = kw["reasoning_effort"].get<std::string>();
        if (re == "none" || re == "off" || re == "false") kw["reasoning_effort"] = "no_think";
      } else if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
        kw["reasoning_effort"] = kw["enable_thinking"].get<bool>() ? "high" : "no_think";
      } else {
        kw["reasoning_effort"] = c.thinking_default ? "high" : "no_think";
      }
    } else if (tmpl && !mistral_dialect) {
      const std::string_view tpl_src = tmpl->source();
      const bool tpl_prefers_off =
          tpl_src.find("'off'") != std::string_view::npos &&
          tpl_src.find("'none'") == std::string_view::npos;
      const bool tpl_strict_no_medium =
          tpl_src.find("raise_exception") != std::string_view::npos &&
          tpl_src.find("'high'") != std::string_view::npos &&
          tpl_src.find("'low'") != std::string_view::npos &&
          tpl_src.find("'medium'") == std::string_view::npos;
      if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
        std::string re = kw["reasoning_effort"].get<std::string>();
        if (tpl_prefers_off && (re == "none" || re == "false")) {
          re = "off";
          kw["reasoning_effort"] = re;
        } else if (tpl_strict_no_medium && re == "medium") {
          re = "high";
          kw["reasoning_effort"] = re;
        }
        // Avoid Jinja "Conflicting thinking settings" errors when caller explicitly overrides enable_thinking.
        if (tpl_prefers_off && kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
          const bool et = kw["enable_thinking"].get<bool>();
          if (et && re == "off") {
            kw.erase("reasoning_effort");
          } else if (!et && re != "off") {
            kw["reasoning_effort"] = "off";
          }
        }
      }
    }
    return kw;
  }

  std::string render(const json& j, bool& reasoning_start, int* shared_tokens, std::vector<int32_t>* tokens,
                     std::vector<vision::VisionSpan>* vision_spans = nullptr,
                     std::shared_ptr<const std::vector<VisionEmbedSpan>>* ds41_vision_spans = nullptr) const {
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    if (!tmpl) throw ApiError(500, "the model has no chat template", "server_error");
    if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty())
      throw ApiError(400, "messages must be a non-empty array", "invalid_request_error", "messages");
    const json tools = validate_tools(j);
    const bool tools_suppressed =
        j.contains("tool_choice") && j["tool_choice"].is_string() && j["tool_choice"].get<std::string>() == "none";
    const json kw = chat_kwargs(j);
    json msgs = j["messages"];

    // Collect multimodal image parts and assign unique per-image sentinel markers guaranteed absent from inputs.
    constexpr size_t kMaxImagesPerRequest = 16u;
    std::vector<std::vector<uint8_t>> raw_images;
    std::string img_pfx;
    bool has_array_content = false;
    for (const auto& m : msgs) {
      if (m.is_object() && m.contains("content") && m["content"].is_array()) {
        has_array_content = true;
        break;
      }
    }
    if (has_array_content) {
      const std::string pre_dump = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
      do {
        img_pfx = "__VXIMG_" + random_hex(16) + "_";
      } while (pre_dump.find(img_pfx) != std::string::npos || tmpl->source().find(img_pfx) != std::string::npos);
    }

    for (auto& m : msgs) {
      if (!m.is_object()) throw ApiError(400, "each message must be an object", "invalid_request_error", "messages");
      if (!m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>().empty())
        throw ApiError(400, "each message must have a non-empty string role", "invalid_request_error", "messages");
      const std::string& role = m["role"].get_ref<const std::string&>();
      for (char ch : role) {
        if (static_cast<unsigned char>(ch) < 0x20 || ch == '<' || ch == '>' || ch == '[' || ch == ']')
          throw ApiError(400, "invalid message role", "invalid_request_error", "messages");
      }
      // P1-1: Normalize OpenAI/Codex `role: "developer"` -> `"system"` for chat templates that only match `"system"`.
      if (role == "developer" && tmpl && tmpl->source().find("developer") == std::string::npos) {
        m["role"] = "system";
      }
      if (!m.contains("content") || m["content"].is_null()) {
        m["content"] = "";
      } else if (m["content"].is_string()) {
        // keep string content
      } else if (m["content"].is_array()) {
        std::string flat;
        for (const auto& part : m["content"]) {
          if (!part.is_object() || !part.contains("type") || !part["type"].is_string())
            throw ApiError(400, "message content part must be an object with a string type", "invalid_request_error", "messages");
          const std::string ptype = part["type"].get<std::string>();
          if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
            if (!part.contains("text") || !part["text"].is_string())
              throw ApiError(400, "text content part must have a string text field", "invalid_request_error", "messages");
            flat += part["text"].get<std::string>();
          } else if (ptype == "image_url" || ptype == "input_image") {
            std::string url;
            if (part.contains("image_url") && part["image_url"].is_object() &&
                part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
              url = part["image_url"]["url"].get<std::string>();
            } else if (part.contains("image_url") && part["image_url"].is_string()) {
              url = part["image_url"].get<std::string>();
            } else if (part.contains("url") && part["url"].is_string()) {
              url = part["url"].get<std::string>();
            } else {
              throw ApiError(400, "image_url content part must contain image_url.url string", "invalid_request_error", "messages");
            }
            if (!s.backend().vision_encoder() && !s.backend().info().has_vision) {
              throw ApiError(400, "vision model (mmproj) is not loaded; start server with --mmproj <file.gguf>",
                             "invalid_request_error", "messages");
            }
            if (raw_images.size() >= kMaxImagesPerRequest) {
              throw ApiError(400, std::format("too many images in one request (max {})", kMaxImagesPerRequest),
                             "invalid_request_error", "messages");
            }
            std::vector<uint8_t> raw_bytes;
            std::string_view url_trimmed(url);
            while (!url_trimmed.empty() &&
                   (url_trimmed.front() == ' ' || url_trimmed.front() == '\t' ||
                    url_trimmed.front() == '\r' || url_trimmed.front() == '\n')) {
              url_trimmed.remove_prefix(1);
            }
            while (!url_trimmed.empty() &&
                   (url_trimmed.back() == ' ' || url_trimmed.back() == '\t' ||
                    url_trimmed.back() == '\r' || url_trimmed.back() == '\n')) {
              url_trimmed.remove_suffix(1);
            }
            auto starts_ci = [](std::string_view sv, std::string_view pfx) -> bool {
              if (sv.size() < pfx.size()) return false;
              for (size_t k = 0; k < pfx.size(); ++k) {
                const unsigned char a = static_cast<unsigned char>(sv[k]);
                const unsigned char b = static_cast<unsigned char>(pfx[k]);
                if (std::tolower(a) != std::tolower(b)) return false;
              }
              return true;
            };
            const bool is_http_url = starts_ci(url_trimmed, "http://") || starts_ci(url_trimmed, "https://");
            if (is_http_url && !c.remote_images.allow_private) {
              std::string rerr;
              int rstatus = 400;
              if (!fetch_remote_image_ssrf_safe(url_trimmed, kDefaultMaxRemoteImageBytes, raw_bytes, rerr, &rstatus,
                                                c.remote_images.enabled)) {
                throw ApiError(rstatus, rerr.empty() ? "remote image fetch failed" : rerr,
                               rstatus >= 500 ? "server_error" : "invalid_request_error", "messages");
              }
            } else {
              try {
                raw_bytes = vision::decode_image_source(url_trimmed, c.remote_images);
              } catch (const std::exception& e) {
                throw ApiError(400, e.what(), "invalid_request_error", "messages");
              }
            }
            const size_t img_idx = raw_images.size();
            raw_images.push_back(std::move(raw_bytes));
            flat += img_pfx + std::to_string(img_idx) + "__";
          } else if (ptype == "refusal" && part.contains("refusal") && part["refusal"].is_string()) {
            flat += part["refusal"].get<std::string>();
          } else {
            // Tolerate unknown content-part types cleanly without rejecting multi-turn histories.
          }
        }
        m["content"] = std::move(flat);
      } else {
        throw ApiError(400, "message content must be a string, array of content parts, or null", "invalid_request_error", "messages");
      }
      if (m.contains("reasoning_content") && !m["reasoning_content"].is_null() && !m["reasoning_content"].is_string())
        throw ApiError(400, "message reasoning_content must be a string", "invalid_request_error", "messages");
      if (m.contains("name") && !m["name"].is_null() && !m["name"].is_string())
        throw ApiError(400, "message name must be a string", "invalid_request_error", "messages");
      if (m.contains("tool_call_id") && !m["tool_call_id"].is_null() && !m["tool_call_id"].is_string())
        throw ApiError(400, "message tool_call_id must be a string", "invalid_request_error", "messages");
      // OpenAI clients send tool-call arguments as JSON text; the template wants an object
      if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
        if (!m["tool_calls"].is_array())
          throw ApiError(400, "message tool_calls must be an array", "invalid_request_error", "messages");
        for (auto& tc : m["tool_calls"]) {
          if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object())
            throw ApiError(400, "each tool_call must contain a function object", "invalid_request_error", "messages");
          auto& fn = tc["function"];
          if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
            throw ApiError(400, "tool_call function.name must be a non-empty string", "invalid_request_error", "messages");
          if (fn.contains("arguments") && fn["arguments"].is_string()) {
            const std::string& raw_args = fn["arguments"].get_ref<const std::string&>();
            const bool ws_only = std::all_of(raw_args.begin(), raw_args.end(),
                                             [](unsigned char ch) { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; });
            if (ws_only) {
              fn["arguments"] = json::object();
            } else {
              try {
                fn["arguments"] = parse_json_bounded(raw_args);
              } catch (const std::exception&) {
                throw ApiError(400, "tool call arguments are not valid JSON", "invalid_request_error", "messages");
              }
            }
          }
          if (fn.contains("arguments") && !fn["arguments"].is_null() && !fn["arguments"].is_object())
            throw ApiError(400, "tool call arguments must decode to a JSON object", "invalid_request_error", "messages");
        }
      }
    }

    // P0-6: Honor server-level `--reasoning-replay none|last-turn` policy on historical assistant messages.
    if (c.reasoning_replay == "none" || c.reasoning_replay == "last-turn") {
      int last_asst_idx = -1;
      for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
        if (msgs[static_cast<size_t>(i)].value("role", "") == "assistant") {
          last_asst_idx = i;
          break;
        }
      }
      for (size_t i = 0; i < msgs.size(); ++i) {
        auto& m = msgs[i];
        if (m.value("role", "") != "assistant" || !m.contains("reasoning_content")) continue;
        const bool has_tcs = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
        const bool keep = (c.reasoning_replay == "last-turn") &&
                          (static_cast<int>(i) == last_asst_idx || has_tcs);
        if (!keep) m.erase("reasoning_content");
      }
    }

    // Mistral loses track of whose turn it is when [INST] is about 500k tokens back: the first token becomes a near
    // tie, and answers come back empty or repeat the question. Cut such a message once, at a paragraph shortly before its
    // end, so a fresh [INST] stands near the question, and repeat its start there. Off by
    // default because it adds text to the prompt; VX_M5_SPLIT_USER_CHARS sets the size in bytes from which it happens.
    if (mistral_dialect) {
      static const size_t split_min = [] {
        const char* e = std::getenv("VX_M5_SPLIT_USER_CHARS");
        return (e && *e) ? static_cast<size_t>(std::max(0LL, std::atoll(e))) : size_t{0};
      }();
      constexpr size_t kTail = 4000, kSearch = 40000;  // keep the last ~4,000 characters together, look back at most 40,000
      json cut = json::array();
      for (auto& m : msgs) {
        const bool longu = split_min > kTail + kSearch && m["role"].is_string() && m["role"].get_ref<const std::string&>() == "user" &&
                           m["content"].is_string() && m["content"].get_ref<const std::string&>().size() > split_min;
        if (longu) {
          const std::string& txt = m["content"].get_ref<const std::string&>();
          const size_t lim = txt.size() - kTail;
          size_t p = txt.rfind("\n\n", lim);
          size_t at = (p == std::string::npos || lim - p > kSearch) ? std::string::npos : p + 2;
          if (at == std::string::npos && (p = txt.rfind('\n', lim)) != std::string::npos && lim - p <= kSearch) at = p + 1;
          if (at != std::string::npos) {
            json a = m, b = m;
            a["content"] = txt.substr(0, at);
            // An instruction at the start of the message is just as far away: show the start (up to ~2,000 characters,
            // whole paragraphs or lines) again in front of the last part. Nothing is removed from the message.
            constexpr size_t kHead = 2000;
            size_t he = txt.rfind("\n\n", kHead);
            if (he == std::string::npos || he < 20) he = txt.rfind('\n', kHead);
            if (he == std::string::npos || he < 20) he = txt.rfind(' ', kHead);
            std::string head = (he == std::string::npos || he < 20) ? std::string() : txt.substr(0, he);
            b["content"] = head.empty() ? txt.substr(at)
                                        : "My long message above started with this:\n\"\"\"\n" + head +
                                              "\n\"\"\"\n\nHere is the last part of it:\n\n" + txt.substr(at);
            cut.push_back(std::move(a));
            cut.push_back(std::move(b));
            continue;
          }
        }
        cut.push_back(m);
      }
      msgs = std::move(cut);
    }

    const std::string raw_dump = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string tools_dump = tools.is_null() ? std::string() : tools.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string kw_dump = kw.is_null() ? std::string() : kw.dump(-1, ' ', false, json::error_handler_t::replace);
    std::string pfx;
    do {
      pfx = "__VXS_" + random_hex(16) + "_";
    } while (raw_dump.find(pfx) != std::string::npos || tools_dump.find(pfx) != std::string::npos ||
             kw_dump.find(pfx) != std::string::npos || tmpl->source().find(pfx) != std::string::npos);

    EscapeState esc{tok, pfx, {}};
    for (auto& m : msgs) {
      for (auto it = m.begin(); it != m.end(); ++it) {
        if (it.key() == "role") continue;
        esc.escape_json(it.value());
      }
    }

    json tools_esc = tools_suppressed ? json() : tools;
    if (!tools_esc.is_null()) esc.escape_json(tools_esc);
    json kw_esc = kw;
    if (!kw_esc.is_null()) esc.escape_json(kw_esc);
    const bool continue_final =
        !msgs.empty() && msgs.back().is_object() &&
        msgs.back().value("role", "") == "assistant" &&
        (!msgs.back().contains("tool_calls") || msgs.back()["tool_calls"].is_null() ||
         (msgs.back()["tool_calls"].is_array() && msgs.back()["tool_calls"].empty()));
    std::string rendered_raw;
    try {
      rendered_raw = tmpl->render(msgs, tools_esc, !continue_final, kw_esc, continue_final);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("chat template: ") + e.what(), "invalid_request_error", "messages");
    }
    // Inspect only the final assistant generation prompt suffix for an unclosed template-prefilled <think>/[THINK],
    // so earlier turns never cause a false positive.
    size_t tail_pos = std::string::npos;
    for (const std::string_view marker : {"<|im_start|>", "<|start_header_id|>", "[/INST]", "[/TOOL_RESULTS]", "<|turn>model",
                                          "<|start|>",
                                          "<\xEF\xBD\x9C" "hy_middle:opensource\xEF\xBD\x9C>", "<\xEF\xBD\x9C" "hy_start:opensource\xEF\xBD\x9C>"}) {
      const size_t p = rendered_raw.rfind(marker);
      if (p != std::string::npos && (tail_pos == std::string::npos || p > tail_pos)) tail_pos = p;
    }
    const std::string_view tail = (tail_pos != std::string::npos)
        ? std::string_view(rendered_raw).substr(tail_pos)
        : std::string_view(rendered_raw);
    if (muse_dialect) {
      const size_t mpos = tail.rfind("<|message|>");
      const size_t epos = tail.rfind("<|eom|>");
      if (mpos != std::string_view::npos && (epos == std::string_view::npos || epos < mpos)) {
        const std::string_view hdr = tail.substr(0, mpos);
        const size_t tp = hdr.rfind("to=");
        std::string_view rec;
        if (tp != std::string_view::npos) {
          rec = hdr.substr(tp + 3);
          while (!rec.empty() && (rec.front() == ' ' || rec.front() == '\t')) rec.remove_prefix(1);
          size_t sp = 0;
          while (sp < rec.size() && rec[sp] != ' ' && rec[sp] != '\t' && rec[sp] != '\r' && rec[sp] != '\n') ++sp;
          rec = rec.substr(0, sp);
        }
        reasoning_start = (rec == "self" || rec == "thought" || rec == "thinking");
      } else {
        reasoning_start = false;
      }
    } else {
      const std::string_view open_tag = hy4_dialect ? "<think:opensource>" : (gemma4_dialect ? "<|channel>" : (mistral_dialect ? "[THINK]" : "<think>"));
      const std::string_view close_tag = hy4_dialect ? "</think:opensource>" : (gemma4_dialect ? "<channel|>" : (mistral_dialect ? "[/THINK]" : "</think>"));
      const size_t o = tail.rfind(open_tag), cl = tail.rfind(close_tag);
      reasoning_start = o != std::string_view::npos && (cl == std::string_view::npos || cl < o);
    }
    std::vector<std::pair<size_t, size_t>> literal_spans;
    std::string text = esc.unescape(rendered_raw, literal_spans);
    if (tokens) {
      if (raw_images.empty()) {
        *tokens = tok.encode_with_literal_spans(text, true, literal_spans);
        maybe_prepend_bos(*tokens);
      } else {
        const auto enc = s.backend().vision_encoder();
        if (!enc) {
          if (!s.backend().info().has_vision) {
            throw ApiError(400, "vision model (mmproj) is not loaded; start server with --mmproj <file.gguf>",
                           "invalid_request_error", "messages");
          }
          const int32_t max_v = active_vocab();
          const int32_t img_tid = s.backend().info().image_token_id;
          if (img_tid < 0 || img_tid >= max_v) {
            throw ApiError(400, "backend vision image placeholder token id is not configured",
                           "invalid_request_error", "messages");
          }
          tokens->clear();
          if (vision_spans) vision_spans->clear();
          if (ds41_vision_spans) ds41_vision_spans->reset();

          auto encode_slice_ds41 = [&](size_t seg_beg, size_t seg_end) {
            if (seg_beg >= seg_end) return;
            std::vector<std::pair<size_t, size_t>> sub_lit;
            for (const auto& [lb, le] : literal_spans) {
              if (le <= seg_beg || lb >= seg_end) continue;
              sub_lit.emplace_back(std::max(lb, seg_beg) - seg_beg, std::min(le, seg_end) - seg_beg);
            }
            const auto part_toks = tok.encode_with_literal_spans(text.substr(seg_beg, seg_end - seg_beg), true, sub_lit);
            tokens->insert(tokens->end(), part_toks.begin(), part_toks.end());
          };

          std::vector<VisionAttachment> attachments;
          attachments.reserve(raw_images.size());
          size_t pos = 0;
          while (pos < text.size()) {
            const size_t hit = text.find(img_pfx, pos);
            if (hit == std::string::npos) {
              encode_slice_ds41(pos, text.size());
              break;
            }
            encode_slice_ds41(pos, hit);
            const size_t idx_beg = hit + img_pfx.size();
            const size_t idx_end = text.find("__", idx_beg);
            if (idx_end == std::string::npos) {
              encode_slice_ds41(hit, text.size());
              break;
            }
            const size_t img_idx = static_cast<size_t>(std::stoull(text.substr(idx_beg, idx_end - idx_beg)));
            if (img_idx >= raw_images.size()) {
              throw ApiError(500, "internal vision placeholder index error", "server_error");
            }
            tokens->push_back(img_tid);
            VisionAttachment att;
            att.bytes = raw_images[img_idx];
            uint64_t h = 14695981039346656037ULL;
            for (uint8_t b : att.bytes) {
              h ^= b;
              h *= 1099511628211ULL;
            }
            att.hash = h;
            attachments.push_back(std::move(att));
            pos = idx_end + 2;
          }
          maybe_prepend_bos(*tokens);

          auto spans = std::make_shared<std::vector<VisionEmbedSpan>>();
          std::string mm_err;
          int mm_status = 400;
          if (!s.backend().prepare_multimodal_prompt(*tokens, attachments, *spans, mm_err, &mm_status)) {
            const int st = (mm_status >= 400) ? mm_status : 400;
            throw ApiError(st, mm_err.empty() ? "multimodal prompt preparation failed" : mm_err,
                           st >= 500 ? "server_error" : "invalid_request_error", "messages");
          }
          if (ds41_vision_spans && !spans->empty()) {
            *ds41_vision_spans = std::move(spans);
          }
        } else {
        const int32_t max_v = active_vocab();
        const bool is_g4_vis = gemma4_dialect || (enc->config().vision_arch == vision::VisionArch::Gemma4);
        const bool is_m5_vis = !is_g4_vis && (mistral_dialect || (enc->config().vision_arch == vision::VisionArch::Mistral5));
        int32_t vis_start = -1, vis_end = -1, img_pad = -1, img_break = -1;
        if (is_g4_vis) {
          vis_start = tok.find("<|image>");
          if (vis_start < 0) vis_start = tok.find("<start_of_image>");
          vis_end = tok.find("<image|>");
          if (vis_end < 0) vis_end = tok.find("<end_of_image>");
          img_pad = tok.find("<|image_soft_token|>");
          if (img_pad < 0) img_pad = tok.find("<image_soft_token>");
          if (vis_start < 0 && enc->config().image_start_token_id >= 0 && enc->config().image_start_token_id < max_v)
            vis_start = enc->config().image_start_token_id;
          if (vis_end < 0 && enc->config().image_end_token_id >= 0 && enc->config().image_end_token_id < max_v)
            vis_end = enc->config().image_end_token_id;
          if (img_pad < 0 && enc->config().image_token_id >= 0 && enc->config().image_token_id < max_v)
            img_pad = enc->config().image_token_id;
          if (vis_start < 0 || vis_end < 0 || img_pad < 0 ||
              vis_start >= max_v || vis_end >= max_v || img_pad >= max_v) {
            throw ApiError(400, "model tokenizer does not define Gemma 4 vision special tokens (<|image>/<|image_soft_token|>/<image|>)",
                           "invalid_request_error", "messages");
          }
        } else if (is_m5_vis) {
          img_pad = tok.find("[IMG]");
          img_break = tok.find("[IMG_BREAK]");
          vis_end = tok.find("[IMG_END]");
          if (img_pad < 0 && enc->config().image_token_id >= 0 && enc->config().image_token_id < max_v)
            img_pad = enc->config().image_token_id;
          if (img_break < 0 && enc->config().image_break_token_id >= 0 && enc->config().image_break_token_id < max_v)
            img_break = enc->config().image_break_token_id;
          if (vis_end < 0 && enc->config().image_end_token_id >= 0 && enc->config().image_end_token_id < max_v)
            vis_end = enc->config().image_end_token_id;
          if (img_pad < 0 && max_v > 10) img_pad = 10;
          if (img_break < 0 && max_v > 12) img_break = 12;
          if (vis_end < 0 && max_v > 13) vis_end = 13;
          if (img_pad < 0 || img_break < 0 || vis_end < 0 ||
              img_pad >= max_v || img_break >= max_v || vis_end >= max_v) {
            throw ApiError(400, "model tokenizer does not define Mistral 5 / Pixtral vision special tokens ([IMG]/[IMG_BREAK]/[IMG_END])",
                           "invalid_request_error", "messages");
          }
        } else {
          vis_start = tok.find("<|vision_start|>");
          vis_end = tok.find("<|vision_end|>");
          img_pad = tok.find("<|image_pad|>");
          if (vis_start < 0 && max_v > 248053) vis_start = 248053;
          if (vis_end < 0 && max_v > 248054) vis_end = 248054;
          if (img_pad < 0 && max_v > 248056) img_pad = 248056;
          if (vis_start < 0 || vis_end < 0 || img_pad < 0 ||
              vis_start >= max_v || vis_end >= max_v || img_pad >= max_v) {
            throw ApiError(400, "model tokenizer does not define Qwen4 vision special tokens (<|vision_start|>/<|image_pad|>/<|vision_end|>)",
                           "invalid_request_error", "messages");
          }
        }

        // Encode all images first so bad images fail before touching scheduler slots.
        std::vector<vision::VisionSpan> enc_spans;
        enc_spans.reserve(raw_images.size());
        const int vis_dev = s.backend().info().vision_device;
        for (const auto& bytes : raw_images) {
          try {
            enc_spans.push_back(enc->encode_bytes(bytes.data(), bytes.size(), -1, vis_dev));
          } catch (const std::exception& e) {
            throw ApiError(400, e.what(), "invalid_request_error", "messages");
          }
        }

        tokens->clear();
        if (vision_spans) vision_spans->clear();

        auto encode_slice = [&](size_t seg_beg, size_t seg_end) {
          if (seg_beg >= seg_end) return;
          std::vector<std::pair<size_t, size_t>> sub_lit;
          for (const auto& [lb, le] : literal_spans) {
            if (le <= seg_beg || lb >= seg_end) continue;
            sub_lit.emplace_back(std::max(lb, seg_beg) - seg_beg, std::min(le, seg_end) - seg_beg);
          }
          const auto part_toks = tok.encode_with_literal_spans(text.substr(seg_beg, seg_end - seg_beg), true, sub_lit);
          tokens->insert(tokens->end(), part_toks.begin(), part_toks.end());
        };

        size_t pos = 0;
        while (pos < text.size()) {
          const size_t hit = text.find(img_pfx, pos);
          if (hit == std::string::npos) {
            encode_slice(pos, text.size());
            break;
          }
          encode_slice(pos, hit);
          const size_t idx_beg = hit + img_pfx.size();
          const size_t idx_end = text.find("__", idx_beg);
          if (idx_end == std::string::npos) {
            encode_slice(hit, text.size());
            break;
          }
          const size_t img_idx = static_cast<size_t>(std::stoull(text.substr(idx_beg, idx_end - idx_beg)));
          if (img_idx >= enc_spans.size()) {
            throw ApiError(500, "internal vision placeholder index error", "server_error");
          }
          if (is_m5_vis) {
            // Exact Pixtral / Mistral 5 row-broken token layout:
            // ([IMG] * mw + [IMG_BREAK]) * (mh - 1) + ([IMG] * mw + [IMG_END])
            const vision::VisionSpan& base_sp = enc_spans[img_idx];
            const int merge_sz = std::max(1, base_sp.merge_size);
            int mh = (base_sp.grid_h > 0 && (base_sp.grid_h % merge_sz) == 0) ? (base_sp.grid_h / merge_sz) : 1;
            int mw = (mh > 0 && base_sp.n_tokens > 0 && (base_sp.n_tokens % mh) == 0)
                         ? (base_sp.n_tokens / mh)
                         : base_sp.n_tokens;
            if (mw <= 0) {
              mh = 1;
              mw = base_sp.n_tokens;
            }
            for (int r = 0; r < mh; ++r) {
              vision::VisionSpan row_sp = base_sp;
              row_sp.token_offset = static_cast<int32_t>(tokens->size());
              row_sp.n_tokens = mw;
              row_sp.embed_offset = r * mw;
              tokens->insert(tokens->end(), static_cast<size_t>(mw), img_pad);
              tokens->push_back((r + 1 < mh) ? img_break : vis_end);
              if (vision_spans) vision_spans->push_back(std::move(row_sp));
            }
          } else {
            tokens->push_back(vis_start);
            vision::VisionSpan sp = enc_spans[img_idx];
            sp.token_offset = static_cast<int32_t>(tokens->size());
            tokens->insert(tokens->end(), static_cast<size_t>(sp.n_tokens), img_pad);
            tokens->push_back(vis_end);
            if (vision_spans) vision_spans->push_back(std::move(sp));
          }
          pos = idx_end + 2;
        }
        const size_t before_bos = tokens->size();
        maybe_prepend_bos(*tokens);
        if (vision_spans && tokens->size() > before_bos) {
          const int32_t shift = static_cast<int32_t>(tokens->size() - before_bos);
          for (auto& sp : *vision_spans) sp.token_offset += shift;
        }
        }
      }
    }
    if (shared_tokens && tokens) {
      *shared_tokens = 0;
      if (c.share_system_prompt) {
        json sys = json::array();
        for (const auto& m : msgs) {
          const std::string role = m["role"].get<std::string>();
          if (role != "system" && role != "developer") break;
          sys.push_back(m);
        }
        if (sys.empty()) sys.push_back(json{{"role", "system"}, {"content", ""}});
        try {
          const std::string pre_raw = tmpl->render(sys, tools_esc, false, kw_esc);
          std::vector<std::pair<size_t, size_t>> pre_spans;
          const std::string pre = esc.unescape(pre_raw, pre_spans);
          if (!pre.empty() && pre.size() < text.size() && text.compare(0, pre.size(), pre) == 0 &&
              (img_pfx.empty() || pre.find(img_pfx) == std::string::npos)) {
            auto pt = tok.encode_with_literal_spans(pre, true, pre_spans);
            maybe_prepend_bos(pt);
            size_t cap_vis = tokens->size();
            if (vision_spans) {
              for (const auto& sp : *vision_spans)
                if (sp.token_offset >= 0) cap_vis = std::min(cap_vis, static_cast<size_t>(sp.token_offset));
            }
            if (ds41_vision_spans && *ds41_vision_spans) {
              for (const auto& sp : **ds41_vision_spans)
                cap_vis = std::min(cap_vis, sp.start);
            }
            if (pt.size() < cap_vis && std::equal(pt.begin(), pt.end(), tokens->begin()))
              *shared_tokens = static_cast<int>(pt.size());
          }
        } catch (const std::exception&) {
        }
      }
    }
    return text;
  }

  Result submit(GenRequest g, std::shared_ptr<ApiSink> sink, bool stream, const std::function<bool()>& is_closed) {
    const int64_t prompt_toks = static_cast<int64_t>(g.prompt.size());
    g.sink = sink;
    Result r;
    r.prompt_tokens = prompt_toks;
    r.reused_tokens = sink->reused_tokens_shared;
    r.matched_stop = sink->matched_stop_shared;
    r.request = s.submit(std::move(g));
    if (r.request != 0) r.requests.push_back(r.request);
    sink->req_id.store(r.request, std::memory_order_relaxed);
    if (stream && r.request == 0 && sink->done && (sink->fin == Finish::Error || sink->fin == Finish::Cancel)) {
      r.reply = sink->wait_reply(s, {});
      return r;
    }
    if (stream) r.stream = sink->q;
    else r.reply = sink->wait_reply(s, is_closed);
    return r;
  }

  Result submit_batch(std::vector<GenRequest> reqs, std::vector<std::shared_ptr<ApiSink>> sinks, bool stream,
                      const std::function<bool()>& is_closed) {
    if (reqs.size() == 1) return submit(std::move(reqs[0]), std::move(sinks[0]), stream, is_closed);
    Result r;
    r.requests.reserve(reqs.size());
    int64_t total_prompt = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
      if (sinks[i]->count_prompt_in_usage) total_prompt += static_cast<int64_t>(reqs[i].prompt.size());
      reqs[i].sink = sinks[i];
      const uint64_t rid = s.submit(std::move(reqs[i]));
      sinks[i]->req_id.store(rid, std::memory_order_relaxed);
      if (rid != 0) r.requests.push_back(rid);
      if (i == 0) {
        r.request = rid;
        r.reused_tokens = sinks[0]->reused_tokens_shared;
      }
      if (rid == 0 && sinks[i]->done && (sinks[i]->fin == Finish::Error || sinks[i]->fin == Finish::Cancel)) {
        for (uint64_t prev_id : r.requests) s.cancel(prev_id);
        for (size_t j = 0; j < i; ++j) sinks[j]->cancel_flag.store(true, std::memory_order_relaxed);
        r.reply = sinks[i]->error_for_finish();
        r.stream.reset();
        return r;
      }
    }
    r.prompt_tokens = total_prompt;
    if (stream) {
      r.stream = sinks[0]->q;
      return r;
    }
    auto cancel_all = [&]() {
      for (size_t i = 0; i < sinks.size(); ++i) {
        sinks[i]->cancel_flag.store(true, std::memory_order_relaxed);
        const uint64_t rid = sinks[i]->req_id.load(std::memory_order_relaxed);
        if (rid != 0) s.cancel(rid);
      }
    };
    bool cancel_sent = false;
    for (;;) {
      bool all_done = true;
      for (auto& sk : sinks) {
        std::unique_lock lk(sk->mu);
        if (!sk->done) {
          all_done = false;
          sk->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return sk->done; });
          break;
        }
      }
      if (all_done) break;
      if (!cancel_sent && is_closed && is_closed()) {
        cancel_sent = true;
        cancel_all();
      }
    }
    for (auto& sk : sinks) {
      if (sk->fin == Finish::Cancel || sk->fin == Finish::Error) {
        cancel_all();
        r.reply = sk->error_for_finish();
        return r;
      }
    }
    const auto& s0 = *sinks[0];
    json resp = {{"id", s0.id}, {"object", s0.chat ? "chat.completion" : "text_completion"},
                 {"created", s0.created}, {"model", s0.model}};
    json choices = json::array();
    int64_t sum_p = 0, sum_reused = 0, sum_comp = 0, sum_reas = 0, sum_win = 0;
    double max_total = 0.0, max_queue = 0.0, min_ttft = 0.0;
    bool have_ttft = false;
    for (const auto& sk : sinks) {
      choices.push_back(sk->choice_json());
      if (sk->count_prompt_in_usage) {
        sum_p += sk->usage.prompt;
        sum_reused += sk->usage.reused;
      }
      sum_comp += sk->usage.completion;
      sum_reas += sk->usage.reasoning;
      sum_win += sk->usage.windows;
      max_total = std::max(max_total, sk->usage.total_ms);
      max_queue = std::max(max_queue, sk->usage.queue_ms);
      if (sk->usage.ttft_ms > 0.0 && (!have_ttft || sk->usage.ttft_ms < min_ttft)) {
        min_ttft = sk->usage.ttft_ms;
        have_ttft = true;
      }
    }
    const double gen_s = (max_total - min_ttft) / 1000.0;
    resp["choices"] = std::move(choices);
    resp["usage"] = {
        {"prompt_tokens", sum_p},
        {"completion_tokens", sum_comp},
        {"total_tokens", sum_p + sum_comp},
        {"prompt_tokens_details", {{"cached_tokens", sum_reused}}},
        {"completion_tokens_details", {{"reasoning_tokens", sum_reas}}},
        {"vx", {{"request", r.request}, {"queue_ms", max_queue}, {"ttft_ms", min_ttft},
                {"total_ms", max_total}, {"windows", sum_win},
                {"decode_tok_s", sum_comp > 1 && gen_s > 0 ? (sum_comp - 1) / gen_s : 0.0}}}};
    r.reply = HttpReply{200, "application/json", resp.dump(-1, ' ', false, json::error_handler_t::replace)};
    return r;
  }

  Result chat(const std::string& body, const std::function<bool()>& is_closed) {
    json j;
    try {
      j = parse_json_bounded(body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    const bool stream = bool_field(j, "stream", false);
    bool usage_chunk = false;
    if (j.contains("stream_options") && !j["stream_options"].is_null()) {
      if (!j["stream_options"].is_object())
        throw ApiError(400, "stream_options must be an object", "invalid_request_error", "stream_options");
      usage_chunk = stream && bool_field(j["stream_options"], "include_usage", false);
    }
    GenRequest g;
    bool explicit_pos_relax = false;
    int n_choices = 1;
    common(j, g, c.default_max_tokens, &explicit_pos_relax, true, &n_choices);
    bool reasoning = false;
    int shared = 0;
    render(j, reasoning, &shared, &g.prompt, &g.vision_spans, &g.ds41_vision_spans);
    const int32_t max_v = active_vocab();
    for (int32_t tid : g.prompt) {
      if (tid < 0 || tid >= max_v)
        throw ApiError(400, std::format("prompt token id {} is outside active vocabulary ({})", tid, max_v),
                       "invalid_request_error", "messages");
    }
    // P0-3: Pre-validate prompt token length synchronously BEFORE streaming HTTP 200 SSE headers!
    if (g.prompt.empty()) {
      throw ApiError(400, "empty prompt", "invalid_request_error", "messages");
    }
    const int max_ctx = s.backend().info().max_context;
    if (max_ctx > 0 && static_cast<int>(g.prompt.size()) >= max_ctx) {
      throw ApiError(400,
                     std::format("prompt length ({} tokens) exceeds the context window ({} tokens)",
                                 g.prompt.size(), max_ctx),
                     "invalid_request_error", "messages", "context_length_exceeded");
    }
    const json kw = chat_kwargs(j);
    const bool thinking_enabled =
        (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) ? kw["enable_thinking"].get<bool>() : c.thinking_default;
    g.shared_prefix = g.reuse ? shared : 0;
    g.start_in_think = reasoning;
    g.think_start_id = think_start;
    g.think_header_id = think_header;
    g.think_end_id = think_end;
    g.ws_tokens = ws_tokens;
    const json tools = validate_tools(j);
    std::string choice = "auto", only;
    if (j.contains("tool_choice") && !j["tool_choice"].is_null()) {
      const json& tc = j["tool_choice"];
      if (tc.is_string()) {
        choice = tc.get<std::string>();
      } else if (tc.is_object() && tc.contains("function")) {
        if (!tc["function"].is_object() || !tc["function"].contains("name") || !tc["function"]["name"].is_string() ||
            tc["function"]["name"].get<std::string>().empty())
          throw ApiError(400, "tool_choice.function.name must be a non-empty string", "invalid_request_error", "tool_choice");
        choice = "function";
        only = tc["function"]["name"].get<std::string>();
      } else {
        throw ApiError(400, "tool_choice must be auto, none, required or a function", "invalid_request_error", "tool_choice");
      }
      if (choice != "auto" && choice != "none" && choice != "required" && choice != "function")
        throw ApiError(400, "tool_choice must be auto, none, required or a function", "invalid_request_error", "tool_choice");
      if ((choice == "required" || choice == "function") && tools.is_null())
        throw ApiError(400, "tool_choice needs tools", "invalid_request_error", "tool_choice");
    }
    const bool parallel_tools = bool_field(j, "parallel_tool_calls", true);
    std::string gbnf;
    const char* gbnf_param = "response_format";
    int32_t gbnf_trigger = -2;  // -2 = default (reasoning ? think_end : -1)
    bool gbnf_allow_ws = true;
    if (choice == "required" || choice == "function") {
      gbnf = tool_gbnf(tools, only, parallel_tools);
      gbnf_param = "tools";
    } else if (choice == "auto" && !tools.is_null() && has_strict_tool(tools)) {
      const char* trig_str = hy4_dialect ? "<tool_call:opensource>" : (gemma4_dialect ? "<|tool_call>" : (mistral_dialect ? "[TOOL_CALLS]" : "<tool_call>"));
      const int32_t tc_trig = tok.find(trig_str);
      if (tc_trig < 0) {
        throw ApiError(400,
                       std::format("strict:true tool schema enforcement under tool_choice=auto requires a single {} control token",
                                   trig_str),
                       "invalid_request_error", "tools");
      }
      gbnf = tool_gbnf(tools, "", parallel_tools, /*after_trigger=*/true);
      gbnf_param = "tools";
      gbnf_trigger = tc_trig;
      gbnf_allow_ws = false;
    }
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_object())
        throw ApiError(400, "response_format must be an object", "invalid_request_error", "response_format");
      const json& rf = j["response_format"];
      if (rf.contains("type") && !rf["type"].is_null() && !rf["type"].is_string())
        throw ApiError(400, "response_format.type must be a string", "invalid_request_error", "response_format");
      const std::string type = rf.contains("type") && rf["type"].is_string() ? rf["type"].get<std::string>() : std::string("text");
      std::string g2;
      if (type == "json_object") {
        g2 = json_object_gbnf();
      } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema"))
          throw ApiError(400, "response_format json_schema needs json_schema.schema", "invalid_request_error", "response_format");
        try {
          g2 = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::string("json_schema: ") + e.what(), "invalid_request_error", "response_format");
        }
      } else if (type != "text") {
        throw ApiError(400, "response_format.type must be text, json_object or json_schema", "invalid_request_error", "response_format");
      }
      if (!g2.empty()) {
        if (choice == "required" || choice == "function") {
          throw ApiError(400, "response_format and a forced tool_choice cannot be combined", "invalid_request_error", "response_format");
        }
        if (choice == "auto" && !tools.is_null()) {
          // Composite union GBNF: allows either a valid tool call OR a valid response_format JSON response.
          const std::string tg = tool_gbnf(tools, "", parallel_tools, /*after_trigger=*/false);
          gbnf = "root ::= vxutool | vxurf\n" + prefix_gbnf_rules(tg, "vxutool") + "\n" + prefix_gbnf_rules(g2, "vxurf");
          gbnf_param = "response_format";
          gbnf_trigger = -2;
          gbnf_allow_ws = true;
        } else {
          gbnf = g2;
          gbnf_param = "response_format";
        }
      }
    }
    if (!gbnf.empty()) g.sampler.grammar = grammar(gbnf, "root", reasoning, gbnf_allow_ws, gbnf_param, gbnf_trigger);
    if (g.sampler.grammar != nullptr) {
      if (g.ignore_eos) {
        throw ApiError(400, "ignore_eos=true cannot be combined with grammar or structured output constraints",
                       "invalid_request_error", "ignore_eos");
      }
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
      g.sampler.relax_domain = false;
    }
    // Probe for model-emitted leading <think>/[THINK] whenever no non-lazy grammar constrains token 0
    // (even when enable_thinking=false, so unexpected leading thought blocks still route cleanly to reasoning_content
    // while mid-content literal "<think>" remains untouched).
    (void)thinking_enabled;
    const bool gbnf_is_lazy = (gbnf_trigger >= 0) || (reasoning && think_end >= 0);
    const bool allow_think_open = !reasoning && (gbnf.empty() || gbnf_is_lazy);
    g.detect_think_start = allow_think_open;
    const bool tools_active = !tools.is_null() && choice != "none";
    const bool strict_tools_active =
        tools_active && has_strict_tool(tools, choice == "function" ? only : std::string());
    std::vector<std::string> stops = parse_stops(j);
    const int32_t require_tool_tok = (choice == "auto" && strict_tools_active && gbnf_trigger >= 0) ? gbnf_trigger : -1;
    // Keep Router synchronized with ANY lazy think_end-triggered grammar (response_format JSON, required/function tools)
    // so literal "</think>" text emitted as normal BPE tokens never exits Reasoning before GBNF activates.
    const int32_t require_think_end_tok =
        (g.sampler.grammar != nullptr && reasoning && think_end >= 0 && gbnf_trigger == -2) ? think_end : -1;
    g.has_tools = tools_active;
    const bool want_lp = g.want_top_logprobs >= 0;
    const bool return_token_ids = bool_field(j, "vx_return_token_ids", false);
    const std::string cmpl_id = "chatcmpl-" + random_hex(8);
    if (n_choices == 1) {
      Router router(reasoning, allow_think_open, tools_active, std::move(stops), tools, mistral_dialect,
                    strict_tools_active, require_tool_tok, require_think_end_tok, gemma4_dialect, parallel_tools,
                    hy4_dialect, muse_dialect);
      auto sink = std::make_shared<ApiSink>(tok, std::move(router), true, stream, usage_chunk,
                                            cmpl_id, c.model_id, want_lp, std::max(0, g.want_top_logprobs),
                                            std::string(), 0, nullptr, nullptr, true, return_token_ids);
      return submit(std::move(g), sink, stream, is_closed);
    }
    std::shared_ptr<MultiStreamState> ms;
    if (stream) {
      ms = std::make_shared<MultiStreamState>();
      ms->remaining = n_choices;
      ms->chat = true;
      ms->include_usage = usage_chunk;
      ms->id = cmpl_id;
      ms->model = c.model_id;
      ms->created = unix_now();
    }
    std::vector<GenRequest> reqs;
    std::vector<std::shared_ptr<ApiSink>> sinks;
    reqs.reserve(static_cast<size_t>(n_choices));
    sinks.reserve(static_cast<size_t>(n_choices));
    const uint64_t base_seed = g.seed;
    for (int k = 0; k < n_choices; ++k) {
      GenRequest gk = g;
      gk.seed = base_seed + static_cast<uint64_t>(k);
      gk.sampler.seed = gk.seed;
      Router router(reasoning, allow_think_open, tools_active, stops, tools, mistral_dialect,
                    strict_tools_active, require_tool_tok, require_think_end_tok, gemma4_dialect, parallel_tools,
                    hy4_dialect, muse_dialect);
      auto sk = std::make_shared<ApiSink>(tok, std::move(router), true, stream, usage_chunk,
                                          cmpl_id, c.model_id, want_lp, std::max(0, g.want_top_logprobs),
                                          std::string(), k, ms, nullptr, k == 0, return_token_ids);
      reqs.push_back(std::move(gk));
      sinks.push_back(std::move(sk));
    }
    return submit_batch(std::move(reqs), std::move(sinks), stream, is_closed);
  }

  Result completions(const std::string& body, const std::function<bool()>& is_closed) {
    json j;
    try {
      j = parse_json_bounded(body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    const bool stream = bool_field(j, "stream", false);
    bool usage_chunk = false;
    if (j.contains("stream_options") && !j["stream_options"].is_null()) {
      if (!j["stream_options"].is_object())
        throw ApiError(400, "stream_options must be an object", "invalid_request_error", "stream_options");
      usage_chunk = stream && bool_field(j["stream_options"], "include_usage", false);
    }
    GenRequest g;
    bool explicit_pos_relax = false;
    int n_choices = 1;
    common(j, g, 16, &explicit_pos_relax, false, &n_choices);  // OpenAI's completions default
    if (!j.contains("prompt")) throw ApiError(400, "prompt is required", "invalid_request_error", "prompt");
    const json& p = j["prompt"];
    const int32_t max_v = active_vocab();
    struct PromptEntry {
      std::vector<int32_t> tokens;       // model input tokens (may include auto-prepended BOS)
      std::vector<int32_t> echo_tokens;  // user-visible prompt tokens matching echo_text (excludes auto-BOS)
      std::string echo_text;
    };
    constexpr size_t kMaxBatchTotal = 64u;
    std::vector<PromptEntry> prompts;
    auto parse_token_array = [&](const json& arr) -> PromptEntry {
      PromptEntry pe;
      pe.tokens.reserve(arr.size());
      for (const auto& x : arr) {
        if (!x.is_number_integer())
          throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                         "invalid_request_error", "prompt");
        if (x.is_number_unsigned()) {
          const uint64_t u = x.get<uint64_t>();
          if (u >= static_cast<uint64_t>(max_v))
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", u, max_v),
                           "invalid_request_error", "prompt");
          pe.tokens.push_back(static_cast<int32_t>(u));
        } else {
          const int64_t v = x.get<int64_t>();
          if (v < 0 || v >= max_v)
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", v, max_v),
                           "invalid_request_error", "prompt");
          pe.tokens.push_back(static_cast<int32_t>(v));
        }
      }
      if (pe.tokens.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      pe.echo_tokens = pe.tokens;
      pe.echo_text = tok.decode(pe.tokens);
      return pe;
    };
    auto parse_string_prompt = [&](const std::string& ps) -> PromptEntry {
      PromptEntry pe;
      pe.echo_text = ps;
      pe.tokens = tok.encode(ps, true);
      pe.echo_tokens = pe.tokens;  // exclude any auto-prepended BOS from echo logprobs & text_offset
      if (!pe.tokens.empty()) maybe_prepend_bos(pe.tokens);
      for (int32_t tid : pe.tokens) {
        if (tid < 0 || tid >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", tid, max_v),
                         "invalid_request_error", "prompt");
      }
      if (pe.tokens.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      return pe;
    };
    if (p.is_string()) {
      prompts.push_back(parse_string_prompt(p.get<std::string>()));
    } else if (p.is_array()) {
      if (p.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      if (p[0].is_string()) {
        if (p.size() > kMaxBatchTotal)
          throw ApiError(400, "prompt batch exceeds maximum of 64 items", "invalid_request_error", "prompt");
        prompts.reserve(p.size());
        for (const auto& elem : p) {
          if (!elem.is_string())
            throw ApiError(400, "prompt array elements must all be strings", "invalid_request_error", "prompt");
          prompts.push_back(parse_string_prompt(elem.get<std::string>()));
        }
      } else if (p[0].is_array()) {
        if (p.size() > kMaxBatchTotal)
          throw ApiError(400, "prompt batch exceeds maximum of 64 items", "invalid_request_error", "prompt");
        prompts.reserve(p.size());
        for (const auto& elem : p) {
          if (!elem.is_array())
            throw ApiError(400, "prompt array elements must all be token id arrays", "invalid_request_error", "prompt");
          prompts.push_back(parse_token_array(elem));
        }
      } else if (p[0].is_number_integer()) {
        prompts.push_back(parse_token_array(p));
      } else {
        throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                       "invalid_request_error", "prompt");
      }
    } else {
      throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                     "invalid_request_error", "prompt");
    }
    const size_t total_choices = prompts.size() * static_cast<size_t>(n_choices);
    if (total_choices > kMaxBatchTotal) {
      throw ApiError(400, "total prompt count * n exceeds maximum of 64 choices", "invalid_request_error", "prompt");
    }
    // P0-3: Pre-validate prompt token length synchronously BEFORE streaming HTTP 200 SSE headers!
    const int max_ctx = s.backend().info().max_context;
    if (max_ctx > 0) {
      for (const auto& pe : prompts) {
        if (static_cast<int>(pe.tokens.size()) >= max_ctx) {
          throw ApiError(400,
                         std::format("prompt length ({} tokens) exceeds the context window ({} tokens)",
                                     pe.tokens.size(), max_ctx),
                         "invalid_request_error", "prompt", "context_length_exceeded");
        }
      }
    }
    const bool echo_on = bool_field(j, "echo", false);
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_object())
        throw ApiError(400, "response_format must be an object", "invalid_request_error", "response_format");
      const json& rf = j["response_format"];
      if (rf.contains("type") && !rf["type"].is_null() && !rf["type"].is_string())
        throw ApiError(400, "response_format.type must be a string", "invalid_request_error", "response_format");
      const std::string type = rf.contains("type") && rf["type"].is_string() ? rf["type"].get<std::string>() : std::string("text");
      if (type == "json_object") {
        g.sampler.grammar = grammar(json_object_gbnf(), "root", false);
      } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema"))
          throw ApiError(400, "response_format json_schema needs json_schema.schema", "invalid_request_error", "response_format");
        std::string g2;
        try {
          g2 = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::string("json_schema: ") + e.what(), "invalid_request_error", "response_format");
        }
        g.sampler.grammar = grammar(g2, "root", false);
      } else if (type != "text") {
        throw ApiError(400, "response_format.type must be text, json_object or json_schema", "invalid_request_error", "response_format");
      }
    }
    if (j.contains("grammar") && !j["grammar"].is_null()) {
      if (!j["grammar"].is_string()) throw ApiError(400, "grammar must be a string", "invalid_request_error", "grammar");
      const std::string g_src = j["grammar"].get<std::string>();
      if (g_src.size() > 1024u * 1024u)
        throw ApiError(400, "grammar exceeds maximum size (1 MiB)", "invalid_request_error", "grammar");
      g.sampler.grammar = grammar(g_src, "root", false, false, "grammar");
    }
    if (g.sampler.grammar != nullptr) {
      if (g.ignore_eos) {
        throw ApiError(400, "ignore_eos=true cannot be combined with grammar or structured output constraints",
                       "invalid_request_error", "ignore_eos");
      }
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
      g.sampler.relax_domain = false;
    }
    const std::vector<std::string> stops = parse_stops(j);
    const bool want_lp = g.want_top_logprobs >= 0;
    const bool return_token_ids = bool_field(j, "vx_return_token_ids", false);
    const std::string cmpl_id = "cmpl-" + random_hex(8);
    if (total_choices == 1) {
      g.prompt = std::move(prompts[0].tokens);
      Router router(false, false, false, stops, json(nullptr));
      auto sink = std::make_shared<ApiSink>(tok, std::move(router), false, stream, usage_chunk,
                                            cmpl_id, c.model_id, want_lp, std::max(0, g.want_top_logprobs),
                                            echo_on ? prompts[0].echo_text : std::string(), 0, nullptr,
                                            echo_on ? &prompts[0].echo_tokens : nullptr, true, return_token_ids);
      return submit(std::move(g), sink, stream, is_closed);
    }
    std::shared_ptr<MultiStreamState> ms;
    if (stream) {
      ms = std::make_shared<MultiStreamState>();
      ms->remaining = static_cast<int>(total_choices);
      ms->chat = false;
      ms->include_usage = usage_chunk;
      ms->id = cmpl_id;
      ms->model = c.model_id;
      ms->created = unix_now();
    }
    std::vector<GenRequest> reqs;
    std::vector<std::shared_ptr<ApiSink>> sinks;
    reqs.reserve(total_choices);
    sinks.reserve(total_choices);
    const uint64_t base_seed = g.seed;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      for (int k = 0; k < n_choices; ++k) {
        const int ch_idx = static_cast<int>(pi * static_cast<size_t>(n_choices) + static_cast<size_t>(k));
        GenRequest gk = g;
        gk.prompt = prompts[pi].tokens;
        gk.seed = base_seed + static_cast<uint64_t>(ch_idx);
        gk.sampler.seed = gk.seed;
        Router router(false, false, false, stops, json(nullptr));
        auto sk = std::make_shared<ApiSink>(tok, std::move(router), false, stream, usage_chunk,
                                            cmpl_id, c.model_id, want_lp, std::max(0, g.want_top_logprobs),
                                            echo_on ? prompts[pi].echo_text : std::string(), ch_idx, ms,
                                            echo_on ? &prompts[pi].echo_tokens : nullptr, k == 0, return_token_ids);
        reqs.push_back(std::move(gk));
        sinks.push_back(std::move(sk));
      }
    }
    return submit_batch(std::move(reqs), std::move(sinks), stream, is_closed);
  }

  ResponsesResult responses(const std::string& body, const std::function<bool()>& is_closed) {
    if (is_closed && is_closed()) {
      return ResponsesResult{error_reply(499, "client closed request"), nullptr, nullptr, 0};
    }
    json j;
    try {
      j = parse_json_bounded(body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    if (!j.contains("input") || j["input"].is_null())
      throw ApiError(400, "input is required", "invalid_request_error", "input");

    // P1-4: Validate `model` type and accept any client model alias in single-model mode
    // (Router Mode unknown-model 404 enforcement runs upstream in HttpServer::ensure_router_model),
    // while ALWAYS recording the active runtime `c.model_id` in both streaming and non-streaming Responses.
    if (j.contains("model") && !j["model"].is_null()) {
      if (!j["model"].is_string()) {
        throw ApiError(400, "model must be a string", "invalid_request_error", "model");
      }
    }
    const std::string active_model = c.model_id;
    const auto active_store = get_response_store();
    const bool stream = bool_field(j, "stream", false);
    const bool store_resp = bool_field(j, "store", true);
    json metadata = (j.contains("metadata") && j["metadata"].is_object()) ? j["metadata"] : json::object();

    std::string prev_id;
    std::optional<StoredResponseEntry> prev_entry;
    if (j.contains("previous_response_id") && !j["previous_response_id"].is_null()) {
      if (!j["previous_response_id"].is_string()) {
        throw ApiError(400, "previous_response_id must be a string", "invalid_request_error", "previous_response_id");
      }
      prev_id = j["previous_response_id"].get<std::string>();
      if (!prev_id.empty()) {
        prev_entry = active_store ? active_store->get(prev_id) : std::nullopt;
        if (!prev_entry.has_value()) {
          throw ApiError(400, "previous_response_id '" + prev_id + "' not found", "invalid_request_error", "previous_response_id");
        }
        if (!prev_entry->model_id.empty() && prev_entry->model_id != active_model) {
          throw ApiError(400,
                         std::format("previous_response_id '{}' belongs to model '{}', not active model '{}'",
                                     prev_id, prev_entry->model_id, active_model),
                         "invalid_request_error", "previous_response_id");
        }
      }
    }

    json msgs = json::array();
    std::string new_inst;
    if (j.contains("instructions") && !j["instructions"].is_null()) {
      if (!j["instructions"].is_string())
        throw ApiError(400, "instructions must be a string", "invalid_request_error", "instructions");
      new_inst = j["instructions"].get<std::string>();
      if (!new_inst.empty()) msgs.push_back({{"role", "system"}, {"content", new_inst}});
    }
    if (prev_entry.has_value() && prev_entry->history_messages.is_array()) {
      bool skipped_prev_sys = false;
      for (const auto& pm : prev_entry->history_messages) {
        if (!new_inst.empty() && !skipped_prev_sys && pm.is_object() && pm.value("role", "") == "system") {
          skipped_prev_sys = true;
          continue;
        }
        msgs.push_back(pm);
      }
    }

    auto translate_content_parts = [](const json& content) -> json {
      if (content.is_string()) return content;
      if (content.is_null()) return json("");
      if (!content.is_array()) throw ApiError(400, "message content must be a string or array", "invalid_request_error", "input");
      json parts = json::array();
      for (const auto& p : content) {
        if (!p.is_object()) throw ApiError(400, "content item must be an object", "invalid_request_error", "input");
        const std::string pt = p.value("type", "");
        if (pt == "input_text" || pt == "output_text" || pt == "text") {
          if (!p.contains("text") || !p["text"].is_string())
            throw ApiError(400, "text content item must have string field 'text'", "invalid_request_error", "input");
          parts.push_back({{"type", "text"}, {"text", p["text"]}});
        } else if (pt == "input_image" || pt == "image_url") {
          if (!p.contains("image_url"))
            throw ApiError(400, "input_image item must contain image_url", "invalid_request_error", "input");
          if (p["image_url"].is_string()) {
            parts.push_back({{"type", "image_url"}, {"image_url", {{"url", p["image_url"]}}}});
          } else if (p["image_url"].is_object()) {
            parts.push_back({{"type", "image_url"}, {"image_url", p["image_url"]}});
          } else {
            throw ApiError(400, "input_image.image_url must be a string or object", "invalid_request_error", "input");
          }
        } else {
          throw ApiError(400, "unsupported Responses content part type '" + pt + "'", "invalid_request_error", "input");
        }
      }
      return parts;
    };

    const json& inp = j["input"];
    if (inp.is_string()) {
      msgs.push_back({{"role", "user"}, {"content", inp}});
    } else if (inp.is_array()) {
      if (inp.empty()) throw ApiError(400, "input array must not be empty", "invalid_request_error", "input");
      auto extract_reasoning_text = [](const json& ritem) -> std::string {
        std::string acc;
        auto append_part = [&](const std::string& t) {
          if (t.empty()) return;
          if (!acc.empty()) acc += "\n";
          acc += t;
        };
        auto scan_field = [&](const char* key) {
          if (!ritem.contains(key) || ritem[key].is_null()) return;
          const json& fv = ritem[key];
          if (fv.is_string()) {
            append_part(fv.get<std::string>());
            return;
          }
          if (!fv.is_array()) {
            throw ApiError(400, std::string("reasoning item '") + key + "' must be a string or array",
                           "invalid_request_error", "input");
          }
          for (const auto& seg : fv) {
            if (seg.is_string()) {
              append_part(seg.get<std::string>());
            } else if (seg.is_object()) {
              if (seg.contains("text") && seg["text"].is_string()) {
                append_part(seg["text"].get<std::string>());
              }
            } else {
              throw ApiError(400, std::string("reasoning item '") + key + "' entries must be objects or strings",
                             "invalid_request_error", "input");
            }
          }
        };
        scan_field("summary");
        if (acc.empty()) scan_field("content");
        if (acc.empty() && ritem.contains("text") && ritem["text"].is_string()) {
          append_part(ritem["text"].get<std::string>());
        }
        return acc;
      };
      std::string pending_reasoning;
      bool last_was_assistant_turn = false;
      for (const auto& item : inp) {
        if (!item.is_object()) throw ApiError(400, "each input item must be an object", "invalid_request_error", "input");
        const std::string itype = item.value("type", "");
        if (itype == "reasoning") {
          const std::string rtxt = extract_reasoning_text(item);
          if (!rtxt.empty()) {
            if (!pending_reasoning.empty()) pending_reasoning += "\n";
            pending_reasoning += rtxt;
          }
          last_was_assistant_turn = false;
        } else if (itype == "function_call") {
          const std::string cid = item.value("call_id", item.value("id", "call_" + random_hex(8)));
          const std::string name = item.value("name", "");
          const std::string args = item.contains("arguments") && item["arguments"].is_string()
                                       ? item["arguments"].get<std::string>()
                                       : dumps_json(item.contains("arguments") ? item["arguments"] : json::object());
          if (name.empty()) throw ApiError(400, "function_call item requires non-empty name", "invalid_request_error", "input");
          json tc_obj = {{"id", cid}, {"type", "function"}, {"function", {{"name", name}, {"arguments", args}}}};
          if (last_was_assistant_turn && pending_reasoning.empty() && !msgs.empty() &&
              msgs.back().value("role", "") == "assistant") {
            if (!msgs.back().contains("tool_calls") || !msgs.back()["tool_calls"].is_array()) {
              msgs.back()["tool_calls"] = json::array();
            }
            msgs.back()["tool_calls"].push_back(std::move(tc_obj));
          } else {
            json amsg = {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({std::move(tc_obj)})}};
            if (!pending_reasoning.empty()) {
              amsg["reasoning_content"] = std::move(pending_reasoning);
              pending_reasoning.clear();
            }
            msgs.push_back(std::move(amsg));
            last_was_assistant_turn = true;
          }
        } else if (itype == "function_call_output") {
          pending_reasoning.clear();
          last_was_assistant_turn = false;
          const std::string cid = item.value("call_id", "");
          if (cid.empty()) throw ApiError(400, "function_call_output item requires call_id", "invalid_request_error", "input");
          std::string out_s;
          if (item.contains("output")) {
            out_s = item["output"].is_string() ? item["output"].get<std::string>() : dumps_json(item["output"]);
          }
          msgs.push_back({{"role", "tool"}, {"tool_call_id", cid}, {"content", out_s}});
        } else if (itype.empty() || itype == "message") {
          const std::string role = item.value("role", "user");
          json content = item.contains("content") ? translate_content_parts(item["content"]) : json("");
          if (role == "assistant") {
            json amsg = {{"role", role}, {"content", std::move(content)}};
            if (!pending_reasoning.empty()) {
              amsg["reasoning_content"] = std::move(pending_reasoning);
              pending_reasoning.clear();
            }
            msgs.push_back(std::move(amsg));
            last_was_assistant_turn = true;
          } else {
            if (!pending_reasoning.empty()) {
              msgs.push_back({{"role", "assistant"}, {"content", ""}, {"reasoning_content", std::move(pending_reasoning)}});
              pending_reasoning.clear();
            }
            msgs.push_back({{"role", role}, {"content", std::move(content)}});
            last_was_assistant_turn = false;
          }
        } else {
          throw ApiError(400, "unsupported Responses input item type '" + itype + "'", "invalid_request_error", "input");
        }
      }
      if (!pending_reasoning.empty()) {
        msgs.push_back({{"role", "assistant"}, {"content", ""}, {"reasoning_content", std::move(pending_reasoning)}});
      }
    } else {
      throw ApiError(400, "input must be a string or an array of items", "invalid_request_error", "input");
    }

    json history_base = msgs;
    json cb = {{"model", active_model}, {"messages", std::move(msgs)}, {"stream", stream}};
    if (stream) cb["stream_options"] = {{"include_usage", true}};
    if (j.contains("max_output_tokens") && !j["max_output_tokens"].is_null()) cb["max_tokens"] = j["max_output_tokens"];
    for (const char* k : {"temperature", "top_p", "parallel_tool_calls", "seed", "stop"}) {
      if (j.contains(k) && !j[k].is_null()) cb[k] = j[k];
    }
    if (j.contains("reasoning") && !j["reasoning"].is_null()) {
      if (!j["reasoning"].is_object()) throw ApiError(400, "reasoning must be an object", "invalid_request_error", "reasoning");
      if (j["reasoning"].contains("effort") && !j["reasoning"]["effort"].is_null()) {
        cb["reasoning_effort"] = j["reasoning"]["effort"];
      }
    }
    if (j.contains("tools") && !j["tools"].is_null()) {
      if (!j["tools"].is_array()) throw ApiError(400, "tools must be an array", "invalid_request_error", "tools");
      json otools = json::array();
      for (const auto& t : j["tools"]) {
        if (!t.is_object()) throw ApiError(400, "each tool must be an object", "invalid_request_error", "tools");
        if (t.contains("function") && t["function"].is_object()) {
          otools.push_back(t);
        } else {
          const std::string tt = t.value("type", "");
          if (tt != "function") throw ApiError(400, "only type == \"function\" tools are supported", "invalid_request_error", "tools");
          json fn = json::object();
          if (t.contains("name")) fn["name"] = t["name"];
          if (t.contains("description")) fn["description"] = t["description"];
          if (t.contains("parameters")) fn["parameters"] = t["parameters"];
          if (t.contains("strict")) fn["strict"] = t["strict"];
          otools.push_back({{"type", "function"}, {"function", std::move(fn)}});
        }
      }
      if (!otools.empty()) cb["tools"] = std::move(otools);
    }
    if (j.contains("tool_choice") && !j["tool_choice"].is_null()) {
      const json& tc = j["tool_choice"];
      if (tc.is_string()) {
        cb["tool_choice"] = tc;
      } else if (tc.is_object()) {
        if (tc.contains("function") && tc["function"].is_object()) {
          cb["tool_choice"] = tc;
        } else if (tc.value("type", "") == "function" && tc.contains("name") && tc["name"].is_string()) {
          cb["tool_choice"] = {{"type", "function"}, {"function", {{"name", tc["name"]}}}};
        } else {
          throw ApiError(400, "tool_choice must be auto, none, required, or a function selector", "invalid_request_error", "tool_choice");
        }
      } else {
        throw ApiError(400, "tool_choice must be a string or object", "invalid_request_error", "tool_choice");
      }
    }
    if (j.contains("text") && !j["text"].is_null()) {
      if (!j["text"].is_object()) throw ApiError(400, "text must be an object", "invalid_request_error", "text");
      if (j["text"].contains("format") && !j["text"]["format"].is_null()) {
        if (!j["text"]["format"].is_object())
          throw ApiError(400, "text.format must be an object", "invalid_request_error", "text");
        const json& tf = j["text"]["format"];
        const std::string ftype = tf.value("type", "text");
        if (ftype == "text") {
          cb["response_format"] = {{"type", "text"}};
        } else if (ftype == "json_object") {
          cb["response_format"] = {{"type", "json_object"}};
        } else if (ftype == "json_schema") {
          if (!tf.contains("schema"))
            throw ApiError(400, "text.format json_schema requires 'schema'", "invalid_request_error", "text");
          json js = {{"name", tf.value("name", std::string("response"))}, {"schema", tf["schema"]}};
          if (tf.contains("strict")) js["strict"] = tf["strict"];
          cb["response_format"] = {{"type", "json_schema"}, {"json_schema", std::move(js)}};
        } else {
          throw ApiError(400, "text.format.type must be text, json_object, or json_schema", "invalid_request_error", "text");
        }
      }
    }

    Result cr = chat(dumps_json(cb), is_closed);
    if (!cr.stream && cr.reply.status != 200) {
      return ResponsesResult{std::move(cr.reply), nullptr, nullptr, cr.request};
    }

    const std::string resp_id = "resp_" + random_hex(16);
    const int64_t created_at = unix_now();

    if (!stream) {
      const json oj = parse_json_bounded(cr.reply.body);
      json output = json::array();
      std::string output_text;
      std::string reasoning_text;
      json assistant_tcs = json::array();
      std::string status = "completed";
      if (oj.contains("choices") && oj["choices"].is_array() && !oj["choices"].empty()) {
        const json& ch = oj["choices"][0];
        if (ch.value("finish_reason", "") == "length") status = "incomplete";
        if (ch.contains("message") && ch["message"].is_object()) {
          const json& msg = ch["message"];
          const bool has_reasoning = msg.contains("reasoning_content") && msg["reasoning_content"].is_string() &&
                                     !msg["reasoning_content"].get<std::string>().empty();
          if (has_reasoning) {
            reasoning_text = msg["reasoning_content"].get<std::string>();
            output.push_back({{"id", "rs_" + random_hex(12)},
                              {"type", "reasoning"},
                              {"status", "completed"},
                              {"summary", json::array({json{{"type", "summary_text"}, {"text", reasoning_text}}})}});
          }
          const bool has_tools = msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty();
          if (msg.contains("content") && msg["content"].is_string()) {
            output_text = msg["content"].get<std::string>();
          }
          if (!output_text.empty() || (!has_tools && !has_reasoning)) {
            output.push_back({{"id", "msg_" + random_hex(12)},
                              {"type", "message"},
                              {"status", "completed"},
                              {"role", "assistant"},
                              {"content", json::array({json{{"type", "output_text"},
                                                            {"text", output_text},
                                                            {"annotations", json::array()}}})}});
          }
          if (has_tools) {
            assistant_tcs = msg["tool_calls"];
            for (const auto& tc : msg["tool_calls"]) {
              if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
              const json& fn = tc["function"];
              output.push_back({{"id", "fc_" + random_hex(12)},
                                {"type", "function_call"},
                                {"status", "completed"},
                                {"call_id", tc.value("id", "call_" + random_hex(8))},
                                {"name", fn.value("name", "")},
                                {"arguments", fn.value("arguments", "{}")}});
            }
          }
        }
      }
      if (status == "incomplete" && !output.empty()) {
        output.back()["status"] = "incomplete";
      }
      int64_t in_tok = 0, out_tok = 0, cached_tok = 0, reason_tok = 0;
      if (oj.contains("usage") && oj["usage"].is_object()) {
        const json& u = oj["usage"];
        in_tok = u.value("prompt_tokens", int64_t{0});
        out_tok = u.value("completion_tokens", int64_t{0});
        if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object())
          cached_tok = u["prompt_tokens_details"].value("cached_tokens", int64_t{0});
        if (u.contains("completion_tokens_details") && u["completion_tokens_details"].is_object())
          reason_tok = u["completion_tokens_details"].value("reasoning_tokens", int64_t{0});
      }
      json resp = {{"id", resp_id},
                   {"object", "response"},
                   {"created_at", created_at},
                   {"status", status},
                   {"incomplete_details",
                    status == "incomplete" ? json{{"reason", "max_output_tokens"}} : json(nullptr)},
                   {"previous_response_id", prev_id.empty() ? json(nullptr) : json(prev_id)},
                   {"model", active_model},
                   {"output", std::move(output)},
                   {"output_text", output_text},
                   {"metadata", metadata},
                   {"usage",
                    {{"input_tokens", in_tok},
                     {"input_tokens_details", {{"cached_tokens", cached_tok}}},
                     {"output_tokens", out_tok},
                     {"output_tokens_details", {{"reasoning_tokens", reason_tok}}},
                     {"total_tokens", in_tok + out_tok}}}};
      if (store_resp && active_store) {
        json amsg = {{"role", "assistant"}, {"content", output_text}};
        if (!reasoning_text.empty()) amsg["reasoning_content"] = reasoning_text;
        if (!assistant_tcs.empty()) amsg["tool_calls"] = std::move(assistant_tcs);
        history_base.push_back(std::move(amsg));
        active_store->put(resp_id, active_model, resp, std::move(history_base));
      }
      return ResponsesResult{HttpReply{200, "application/json", dumps_json(resp)}, nullptr, nullptr, cr.request};
    }

    // Streaming Responses API SSE state machine (supports interleaved Reasoning / Text A -> Tool -> Text B
    // with distinct per-item IDs, per-segment text buffers, exact output_index order, and response.incomplete).
    struct RespStreamState {
      enum class ItemKind : uint8_t { Reasoning = 0, Message = 1, FunctionCall = 2 };
      struct OutputItem {
        ItemKind kind = ItemKind::Message;
        int output_index = 0;
        std::string item_id;
        std::string text;      // Reasoning summary or message segment text
        std::string call_id;
        std::string name;
        std::string args;
        bool closed = false;
        std::string closed_status = "completed";
      };
      std::string resp_id;
      std::string prev_id;
      std::string model;
      int64_t created_at = 0;
      json metadata;
      bool store_resp = true;
      json history_base;
      std::shared_ptr<ResponseStore> store;
      std::shared_ptr<EventQueue> stream_q;
      bool started = false;
      bool finished = false;
      int next_output_idx = 0;
      int last_active_output_idx = -1;
      int open_reasoning_pos = -1;
      int open_message_pos = -1;
      std::vector<OutputItem> items;
      std::map<int, size_t> fc_pos_by_slot;
      std::string total_reasoning_text;
      std::string total_output_text;
      std::string status = "completed";
      std::string incomplete_reason = "max_output_tokens";
      int64_t in_tok = 0, out_tok = 0, cached_tok = 0, reason_tok = 0;

      static std::string frame(const char* ev_name, const json& payload) {
        return std::string("event: ") + ev_name + "\ndata: " + dumps_json(payload) + "\n\n";
      }

      json base_response(const char* st, const json& output_arr) const {
        const bool is_inc = (std::string_view(st) == "incomplete");
        return json{{"id", resp_id},
                    {"object", "response"},
                    {"created_at", created_at},
                    {"status", st},
                    {"incomplete_details", is_inc ? json{{"reason", incomplete_reason}} : json(nullptr)},
                    {"previous_response_id", prev_id.empty() ? json(nullptr) : json(prev_id)},
                    {"model", model},
                    {"output", output_arr},
                    {"output_text", total_output_text},
                    {"metadata", metadata}};
      }

      void ensure_started(std::string& out) {
        if (started) return;
        started = true;
        out += frame("response.created", {{"type", "response.created"}, {"response", base_response("in_progress", json::array())}});
        out += frame("response.in_progress", {{"type", "response.in_progress"}, {"response", base_response("in_progress", json::array())}});
      }

      void close_open_reasoning(std::string& out, const char* st_str = "completed") {
        if (open_reasoning_pos < 0) return;
        auto& it = items[static_cast<size_t>(open_reasoning_pos)];
        if (!it.closed) {
          it.closed = true;
          it.closed_status = st_str;
          json ritem = {{"id", it.item_id},
                        {"type", "reasoning"},
                        {"status", st_str},
                        {"summary", json::array({json{{"type", "summary_text"}, {"text", it.text}}})}};
          out += frame("response.output_item.done",
                       {{"type", "response.output_item.done"}, {"output_index", it.output_index}, {"item", std::move(ritem)}});
        }
        open_reasoning_pos = -1;
      }

      void close_open_message(std::string& out, const char* st_str = "completed") {
        if (open_message_pos < 0) return;
        auto& it = items[static_cast<size_t>(open_message_pos)];
        if (!it.closed) {
          it.closed = true;
          it.closed_status = st_str;
          out += frame("response.output_text.done",
                       {{"type", "response.output_text.done"},
                        {"item_id", it.item_id},
                        {"output_index", it.output_index},
                        {"content_index", 0},
                        {"text", it.text}});
          json mitem = {{"id", it.item_id},
                        {"type", "message"},
                        {"status", st_str},
                        {"role", "assistant"},
                        {"content", json::array({json{{"type", "output_text"},
                                                      {"text", it.text},
                                                      {"annotations", json::array()}}})}};
          out += frame("response.output_item.done",
                       {{"type", "response.output_item.done"}, {"output_index", it.output_index}, {"item", std::move(mitem)}});
        }
        open_message_pos = -1;
      }

      void finalize(std::string& out, bool was_cancelled = false) {
        if (finished) return;
        finished = true;
        ensure_started(out);
        const bool cancelled = was_cancelled || (stream_q && stream_q->cancelled());
        if (cancelled) {
          status = "incomplete";
          incomplete_reason = "cancelled";
          store_resp = false;  // NEVER persist cancelled/aborted responses as completed!
        }
        const bool is_incomplete = (status == "incomplete");
        int truncated_idx = last_active_output_idx;
        if (truncated_idx < 0 && next_output_idx > 0) truncated_idx = next_output_idx - 1;
        auto item_status = [&](int out_idx) -> const char* {
          return (is_incomplete && out_idx == truncated_idx) ? "incomplete" : "completed";
        };
        if (open_reasoning_pos >= 0) {
          const int ridx = items[static_cast<size_t>(open_reasoning_pos)].output_index;
          close_open_reasoning(out, item_status(ridx));
        }
        if (open_message_pos >= 0) {
          const int midx = items[static_cast<size_t>(open_message_pos)].output_index;
          close_open_message(out, item_status(midx));
        }
        json final_output = json::array();
        json assistant_tcs = json::array();
        for (auto& it : items) {
          const std::string st_s = it.closed ? it.closed_status : std::string(item_status(it.output_index));
          if (it.kind == ItemKind::Reasoning) {
            final_output.push_back({{"id", it.item_id},
                                    {"type", "reasoning"},
                                    {"status", st_s},
                                    {"summary", json::array({json{{"type", "summary_text"}, {"text", it.text}}})}});
          } else if (it.kind == ItemKind::Message) {
            final_output.push_back({{"id", it.item_id},
                                    {"type", "message"},
                                    {"status", st_s},
                                    {"role", "assistant"},
                                    {"content", json::array({json{{"type", "output_text"},
                                                                  {"text", it.text},
                                                                  {"annotations", json::array()}}})}});
          } else {
            if (!it.closed) {
              it.closed = true;
              it.closed_status = st_s;
              out += frame("response.function_call_arguments.done",
                           {{"type", "response.function_call_arguments.done"},
                            {"item_id", it.item_id},
                            {"output_index", it.output_index},
                            {"arguments", it.args}});
              json fitem = {{"id", it.item_id},
                            {"type", "function_call"},
                            {"status", st_s},
                            {"call_id", it.call_id},
                            {"name", it.name},
                            {"arguments", it.args}};
              out += frame("response.output_item.done",
                           {{"type", "response.output_item.done"}, {"output_index", it.output_index}, {"item", fitem}});
              final_output.push_back(std::move(fitem));
            } else {
              final_output.push_back({{"id", it.item_id},
                                      {"type", "function_call"},
                                      {"status", st_s},
                                      {"call_id", it.call_id},
                                      {"name", it.name},
                                      {"arguments", it.args}});
            }
            assistant_tcs.push_back({{"id", it.call_id}, {"type", "function"}, {"function", {{"name", it.name}, {"arguments", it.args}}}});
          }
        }
        json done_resp = base_response(status.c_str(), final_output);
        done_resp["usage"] = {{"input_tokens", in_tok},
                              {"input_tokens_details", {{"cached_tokens", cached_tok}}},
                              {"output_tokens", out_tok},
                              {"output_tokens_details", {{"reasoning_tokens", reason_tok}}},
                              {"total_tokens", in_tok + out_tok}};
        if (store_resp && store) {
          json amsg = {{"role", "assistant"}, {"content", total_output_text}};
          if (!total_reasoning_text.empty()) amsg["reasoning_content"] = total_reasoning_text;
          if (!assistant_tcs.empty()) amsg["tool_calls"] = std::move(assistant_tcs);
          history_base.push_back(std::move(amsg));
          store->put(resp_id, model, done_resp, std::move(history_base));
        }
        const char* term_ev = is_incomplete ? "response.incomplete" : "response.completed";
        out += frame(term_ev, {{"type", term_ev}, {"response", std::move(done_resp)}});
      }
    };

    auto st = std::make_shared<RespStreamState>();
    st->resp_id = resp_id;
    st->prev_id = prev_id;
    st->model = active_model;
    st->created_at = created_at;
    st->metadata = std::move(metadata);
    st->store_resp = store_resp;
    st->history_base = std::move(history_base);
    st->store = active_store;
    st->stream_q = cr.stream;
    st->in_tok = cr.prompt_tokens;

    auto mapper = [st](const std::string& ev) -> std::string {
      std::string out;
      if (ev == "[DONE]") {
        st->finalize(out, st->stream_q && st->stream_q->cancelled());
        return out;
      }
      if (ev == "[STREAM_ABORTED]") {
        st->finalize(out, /*was_cancelled=*/true);
        return out;
      }
      json chunk;
      try {
        chunk = parse_json_bounded(ev);
      } catch (...) {
        return {};
      }
      if (chunk.contains("error") && chunk["error"].is_object()) {
        st->ensure_started(out);
        st->finished = true;
        out += RespStreamState::frame("error", {{"type", "error"}, {"error", chunk["error"]}});
        return out;
      }
      if (chunk.contains("usage") && chunk["usage"].is_object()) {
        const json& u = chunk["usage"];
        st->in_tok = u.value("prompt_tokens", st->in_tok);
        st->out_tok = u.value("completion_tokens", st->out_tok);
        if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object())
          st->cached_tok = u["prompt_tokens_details"].value("cached_tokens", st->cached_tok);
        if (u.contains("completion_tokens_details") && u["completion_tokens_details"].is_object())
          st->reason_tok = u["completion_tokens_details"].value("reasoning_tokens", st->reason_tok);
      }
      st->ensure_started(out);
      if (!chunk.contains("choices") || !chunk["choices"].is_array() || chunk["choices"].empty()) return out;
      const json& ch = chunk["choices"][0];
      if (ch.contains("finish_reason") && ch["finish_reason"].is_string() &&
          ch["finish_reason"].get<std::string>() == "length") {
        st->status = "incomplete";
      }
      if (!ch.contains("delta") || !ch["delta"].is_object()) return out;
      const json& dl = ch["delta"];
      if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string()) {
        const std::string rtxt = dl["reasoning_content"].get<std::string>();
        if (!rtxt.empty()) {
          if (st->open_reasoning_pos < 0) {
            st->close_open_message(out);
            RespStreamState::OutputItem ri;
            ri.kind = RespStreamState::ItemKind::Reasoning;
            ri.output_index = st->next_output_idx++;
            ri.item_id = "rs_" + random_hex(12);
            st->open_reasoning_pos = static_cast<int>(st->items.size());
            st->items.push_back(std::move(ri));
            const auto& cur = st->items[static_cast<size_t>(st->open_reasoning_pos)];
            out += RespStreamState::frame("response.output_item.added",
                                          {{"type", "response.output_item.added"},
                                           {"output_index", cur.output_index},
                                           {"item", {{"id", cur.item_id}, {"type", "reasoning"}, {"status", "in_progress"}, {"summary", json::array()}}}});
          }
          auto& cur = st->items[static_cast<size_t>(st->open_reasoning_pos)];
          cur.text += rtxt;
          st->total_reasoning_text += rtxt;
          st->last_active_output_idx = cur.output_index;
          out += RespStreamState::frame("response.reasoning_summary_text.delta",
                                        {{"type", "response.reasoning_summary_text.delta"},
                                         {"item_id", cur.item_id},
                                         {"output_index", cur.output_index},
                                         {"summary_index", 0},
                                         {"delta", rtxt}});
        }
      }
      if (dl.contains("content") && dl["content"].is_string()) {
        const std::string txt = dl["content"].get<std::string>();
        if (!txt.empty()) {
          if (st->open_message_pos < 0) {
            st->close_open_reasoning(out);
            RespStreamState::OutputItem mi;
            mi.kind = RespStreamState::ItemKind::Message;
            mi.output_index = st->next_output_idx++;
            mi.item_id = "msg_" + random_hex(12);
            st->open_message_pos = static_cast<int>(st->items.size());
            st->items.push_back(std::move(mi));
            const auto& cur = st->items[static_cast<size_t>(st->open_message_pos)];
            out += RespStreamState::frame("response.output_item.added",
                                          {{"type", "response.output_item.added"},
                                           {"output_index", cur.output_index},
                                           {"item", {{"id", cur.item_id}, {"type", "message"}, {"status", "in_progress"}, {"role", "assistant"}, {"content", json::array()}}}});
          }
          auto& cur = st->items[static_cast<size_t>(st->open_message_pos)];
          cur.text += txt;
          st->total_output_text += txt;
          st->last_active_output_idx = cur.output_index;
          out += RespStreamState::frame("response.output_text.delta",
                                        {{"type", "response.output_text.delta"},
                                         {"item_id", cur.item_id},
                                         {"output_index", cur.output_index},
                                         {"content_index", 0},
                                         {"delta", txt}});
        }
      }
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array()) {
        st->close_open_reasoning(out);
        st->close_open_message(out);
        for (const auto& tc : dl["tool_calls"]) {
          if (!tc.is_object()) continue;
          const int slot = tc.value("index", 0);
          auto it = st->fc_pos_by_slot.find(slot);
          if (it == st->fc_pos_by_slot.end()) {
            RespStreamState::OutputItem fc;
            fc.kind = RespStreamState::ItemKind::FunctionCall;
            fc.output_index = st->next_output_idx++;
            fc.item_id = "fc_" + random_hex(12);
            fc.call_id = tc.value("id", "call_" + random_hex(8));
            if (tc.contains("function") && tc["function"].is_object()) {
              fc.name = tc["function"].value("name", "");
            }
            const size_t pos = st->items.size();
            st->items.push_back(std::move(fc));
            it = st->fc_pos_by_slot.emplace(slot, pos).first;
            const auto& cur = st->items[pos];
            out += RespStreamState::frame("response.output_item.added",
                                          {{"type", "response.output_item.added"},
                                           {"output_index", cur.output_index},
                                           {"item",
                                            {{"id", cur.item_id},
                                             {"type", "function_call"},
                                             {"status", "in_progress"},
                                             {"call_id", cur.call_id},
                                             {"name", cur.name},
                                             {"arguments", ""}}}});
            st->last_active_output_idx = cur.output_index;
          }
          auto& cur = st->items[it->second];
          if (tc.contains("function") && tc["function"].is_object() &&
              tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
            const std::string part = tc["function"]["arguments"].get<std::string>();
            if (!part.empty()) {
              cur.args += part;
              st->last_active_output_idx = cur.output_index;
              out += RespStreamState::frame("response.function_call_arguments.delta",
                                            {{"type", "response.function_call_arguments.delta"},
                                             {"item_id", cur.item_id},
                                             {"output_index", cur.output_index},
                                             {"delta", part}});
            }
          }
        }
      }
      return out;
    };
    return ResponsesResult{HttpReply{}, cr.stream, std::move(mapper), cr.request};
  }
};

Api::Api(Scheduler& s, const Tokenizer& tok, const ChatTemplate* tmpl, std::shared_ptr<const VocabTrie> trie, const ApiConfig& c)
    : impl_(std::make_unique<Impl>(s, tok, tmpl, std::move(trie), c)) {}
Api::~Api() = default;

Api::Result Api::chat(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->chat(body, is_closed);
  } catch (const ApiError& e) {
    return Result{error_reply(e.status, e.what(), e.type, e.param, e.code), nullptr, 0, 0, nullptr, {}};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr, {}};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr, {}};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: chat internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr, {}};
  }
}

Api::Result Api::completions(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->completions(body, is_closed);
  } catch (const ApiError& e) {
    return Result{error_reply(e.status, e.what(), e.type, e.param, e.code), nullptr, 0, 0, nullptr, {}};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr, {}};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr, {}};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: completions internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr, {}};
  }
}

Api::ResponsesResult Api::responses(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->responses(body, is_closed);
  } catch (const ApiError& e) {
    return ResponsesResult{error_reply(e.status, e.what(), e.type, e.param, e.code), nullptr, nullptr, 0};
  } catch (const json::exception& e) {
    return ResponsesResult{error_reply(400, e.what(), "invalid_request_error"), nullptr, nullptr, 0};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return ResponsesResult{error_reply(e.http_status, e.what(), etype), nullptr, nullptr, 0};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: responses internal error: %s\n", e.what());
    return ResponsesResult{error_reply(500, "internal server error", "server_error"), nullptr, nullptr, 0};
  }
}

HttpReply response_get_from_store(ResponseStore& store, const std::string& id) {
  auto entry = store.get(id);
  if (!entry.has_value()) {
    return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  }
  return HttpReply{200, "application/json", dumps_json(entry->response_obj)};
}

HttpReply response_delete_from_store(ResponseStore& store, const std::string& id) {
  if (!store.erase(id)) {
    return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  }
  json out = {{"id", id}, {"object", "response.deleted"}, {"deleted", true}};
  return HttpReply{200, "application/json", dumps_json(out)};
}

void Api::set_response_store(std::shared_ptr<ResponseStore> store) {
  impl_->set_response_store(std::move(store));
}

HttpReply Api::response_get(const std::string& id) const {
  auto store = impl_->get_response_store();
  if (!store) return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  return response_get_from_store(*store, id);
}

HttpReply Api::response_delete(const std::string& id) {
  auto store = impl_->get_response_store();
  if (!store) return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  return response_delete_from_store(*store, id);
}

HttpReply Api::health() const {
  if (impl_->s.backend_faulted()) {
    return HttpReply{503, "application/json", R"({"status":"faulted","loaded":false})"};
  }
  const BackendInfo& bi = impl_->s.backend().info();
  const SchedStats st = impl_->s.stats();
  const int max_slots = std::max(1, bi.max_slots) * static_cast<int>(impl_->s.n_replicas());
  const int def_max_tok = (impl_->c.default_max_tokens > 0)
                              ? impl_->c.default_max_tokens
                              : std::clamp(bi.max_context > 0 ? bi.max_context / 2 : 4096, 256, 4096);
  const char* kv_mode_s = bi.kv_mode ? kv_mode_name(*bi.kv_mode) : "fp16";
  double kv_used_pct = 0.0;
  const int total_p = st.kv_total_pages;
  const int free_p = st.kv_free_pages;
  if (total_p > 0 && free_p >= 0) {
    const int used_p = std::clamp(total_p - free_p, 0, total_p);
    kv_used_pct = std::round((1000.0 * static_cast<double>(used_p)) / static_cast<double>(total_p)) / 10.0;
  } else if (max_slots > 0) {
    kv_used_pct = std::round((1000.0 * static_cast<double>(std::clamp(st.active, 0, max_slots))) /
                             static_cast<double>(max_slots)) /
                  10.0;
  }
  json h = {
      {"status", "ok"},
      {"model", impl_->c.model_id},
      {"loaded", true},
      {"max_context", bi.max_context},
      {"vision", bi.has_vision},
      {"kv_mode", kv_mode_s},
      {"drafter", bi.drafter},
      {"max_slots", max_slots},
      {"active_slots", st.active},
      {"default_max_tokens", def_max_tok},
      {"kv_used_pct", kv_used_pct},
  };
  return HttpReply{200, "application/json", dumps_json(h)};
}

std::string Api::render_chat(const std::string& body) const {
  bool reasoning = false;
  return impl_->render(parse_json_bounded(body), reasoning, nullptr, nullptr);
}

int64_t Api::count_chat_tokens(const std::string& body) const {
  bool reasoning = false;
  std::vector<int32_t> toks;
  (void)impl_->render(parse_json_bounded(body), reasoning, nullptr, &toks, nullptr);
  return static_cast<int64_t>(toks.size());
}

std::string Api::render_tool_gbnf(const std::string& tools_json, const std::string& only, bool parallel) const {
  const json ts = parse_json_bounded(tools_json);
  return impl_->tool_gbnf(ts, only, parallel);
}

const std::string& Api::model_id() const { return impl_->c.model_id; }

ModelMeta Api::model_meta() const {
  ModelMeta m = impl_->c.model_meta;
  const BackendInfo& bi = impl_->s.backend().info();
  if (m.context_length <= 0) m.context_length = bi.max_context;
  if (m.n_vocab <= 0) m.n_vocab = impl_->active_vocab();
  return m;
}

bool Api::sleeping() const { return impl_->s.all_sleeping(); }

#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
HttpReply Api::models() const {
  const int ctx_len = model_meta().context_length;
  json entry = {{"id", impl_->c.model_id}, {"object", "model"}, {"created", unix_now()}, {"owned_by", CX_BRAND_SLUG}};
  if (ctx_len > 0) {
    entry["context_length"] = ctx_len;
    entry["max_model_len"] = ctx_len;
  }
  json m = {{"object", "list"}, {"data", json::array({std::move(entry)})}};
  return HttpReply{200, "application/json", m.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::model_by_id(const std::string& id) const {
  if (id != impl_->c.model_id) {
    json e = {{"error",
               {{"message", std::format("The model '{}' does not exist", id)},
                {"type", "invalid_request_error"},
                {"param", "model"},
                {"code", "model_not_found"}}}};
    return HttpReply{404, "application/json", e.dump(-1, ' ', false, json::error_handler_t::replace)};
  }
  const int ctx_len = model_meta().context_length;
  json m = {{"id", impl_->c.model_id}, {"object", "model"}, {"created", unix_now()}, {"owned_by", CX_BRAND_SLUG}};
  if (ctx_len > 0) {
    m["context_length"] = ctx_len;
    m["max_model_len"] = ctx_len;
  }
  return HttpReply{200, "application/json", m.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::metrics() const {
  const SchedStats st = impl_->s.stats();
  const BackendStats bs = impl_->s.aggregate_backend_stats();
  const BackendInfo& bi = impl_->s.backend().info();
  const bool faulted = impl_->s.backend_faulted();
  const bool sleep = impl_->s.all_sleeping();
  std::string out;
  out.reserve(2048);
  auto fmt_float = [](double val) -> std::string {
    if (std::isnan(val)) return "NaN";
    if (std::isinf(val)) return val > 0 ? "+Inf" : "-Inf";
    return std::format("{:.6f}", val);
  };
  auto gauge_i = [&](const char* name, const char* help, int64_t val) {
    out += std::format("# HELP {} {}\n# TYPE {} gauge\n{} {}\n", name, help, name, name, val);
  };
  auto gauge_f = [&](const char* name, const char* help, double val) {
    out += std::format("# HELP {} {}\n# TYPE {} gauge\n{} {}\n", name, help, name, name, fmt_float(val));
  };
  auto counter_u = [&](const char* name, const char* help, uint64_t val) {
    out += std::format("# HELP {} {}\n# TYPE {} counter\n{} {}\n", name, help, name, name, val);
  };
  auto counter_f = [&](const char* name, const char* help, double val) {
    out += std::format("# HELP {} {}\n# TYPE {} counter\n{} {}\n", name, help, name, name, fmt_float(val));
  };
  gauge_i("vx_up", "1 if backend is healthy, 0 if faulted", faulted ? 0 : 1);
  gauge_i("vx_sleeping", "1 if backend is sleeping, 0 if awake", sleep ? 1 : 0);
  counter_u("vx_requests_submitted_total", "Total inference requests submitted", st.submitted);
  counter_u("vx_requests_finished_total", "Total inference requests finished", st.finished);
  counter_u("vx_requests_cancelled_total", "Total inference requests cancelled", st.cancelled);
  counter_u("vx_requests_errors_total", "Total inference requests failed with error", st.errors);
  gauge_i("vx_requests_active", "Currently active requests in scheduler", st.active);
  gauge_i("vx_requests_queued", "Currently queued requests waiting for a slot", st.queued);
  gauge_i("vx_slots_max", "Configured maximum concurrent request slots across all replicas",
          static_cast<int64_t>(bi.max_slots) * static_cast<int64_t>(impl_->s.n_replicas()));
  gauge_i("vx_slots_parked", "Finished conversation slots currently parked live", st.parked);
  gauge_i("vx_context_max_tokens", "Configured maximum context length per slot", bi.max_context);
  gauge_i("vx_snapshots_held", "Number of conversation/prefix snapshots held", st.snapshots_held);
  counter_u("vx_decode_windows_total", "Total decode windows executed", bs.windows);
  counter_u("vx_decode_rows_total", "Total decode rows executed across all windows", bs.decode_rows);
  counter_u("vx_prefill_tokens_total", "Total prompt tokens prefilled", bs.prefill_tokens);
  counter_u("vx_reused_tokens_total", "Total prompt tokens reused from prefix/parked cache", st.reused_tokens);
  counter_u("vx_reuse_hits_total", "Total prefix/parked cache hits", st.reuse_hits);
  counter_f("vx_decode_duration_seconds_total", "Cumulative decode execution time in seconds", bs.decode_ms / 1000.0);
  counter_f("vx_prefill_duration_seconds_total", "Cumulative prefill execution time in seconds", bs.prefill_ms / 1000.0);
  counter_u("vx_expert_misses_total", "Total routed-expert H2D cache misses", bs.misses);
  counter_u("vx_expert_miss_bytes_total", "Total routed-expert H2D miss bytes streamed", bs.miss_bytes);
  gauge_f("vx_est_window_seconds", "EWMA decode window duration in seconds", st.est_window_us / 1e6);
  gauge_f("vx_est_prefill_seconds_per_token", "EWMA prefill time per token in seconds", st.est_prefill_us_per_token / 1e6);
  {
    std::string esc_model;
    esc_model.reserve(impl_->c.model_id.size());
    for (char ch : impl_->c.model_id) {
      if (ch == '\\' || ch == '"') { esc_model.push_back('\\'); esc_model.push_back(ch); }
      else if (ch == '\n') esc_model += "\\n";
      else esc_model.push_back(ch);
    }
    out += std::format("# HELP vx_model_info Active model metadata label\n# TYPE vx_model_info gauge\nvx_model_info{{model=\"{}\"}} 1\n",
                       esc_model);
    static constexpr const char* kTtftLe[SchedStats::kTtftBuckets] = {
        "0.01", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "+Inf"};
    out += "# HELP vx_time_to_first_token_seconds Time to first token histogram in seconds\n"
           "# TYPE vx_time_to_first_token_seconds histogram\n";
    for (size_t i = 0; i < SchedStats::kTtftBuckets; ++i) {
      out += std::format("vx_time_to_first_token_seconds_bucket{{model=\"{}\",le=\"{}\"}} {}\n",
                         esc_model, kTtftLe[i], st.ttft_bucket[i]);
    }
    out += std::format("vx_time_to_first_token_seconds_sum{{model=\"{}\"}} {}\n", esc_model, fmt_float(st.ttft_sum_s));
    out += std::format("vx_time_to_first_token_seconds_count{{model=\"{}\"}} {}\n", esc_model, st.ttft_count);

    static constexpr const char* kItlLe[SchedStats::kItlBuckets] = {
        "0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.25", "0.5", "1", "+Inf"};
    out += "# HELP vx_time_per_output_token_seconds Inter-token latency histogram in seconds\n"
           "# TYPE vx_time_per_output_token_seconds histogram\n";
    for (size_t i = 0; i < SchedStats::kItlBuckets; ++i) {
      out += std::format("vx_time_per_output_token_seconds_bucket{{model=\"{}\",le=\"{}\"}} {}\n",
                         esc_model, kItlLe[i], st.itl_bucket[i]);
    }
    out += std::format("vx_time_per_output_token_seconds_sum{{model=\"{}\"}} {}\n", esc_model, fmt_float(st.itl_sum_s));
    out += std::format("vx_time_per_output_token_seconds_count{{model=\"{}\"}} {}\n", esc_model, st.itl_count);
  }
  // Prometheus scrapers discard non-200 bodies; always return 200 so vx_up 0 and fault counters are ingested.
  return HttpReply{200, "text/plain; version=0.0.4; charset=utf-8", std::move(out)};
}

HttpReply Api::slots() const {
  return HttpReply{200, "application/json", impl_->s.slots_json(impl_->c.model_id)};
}

HttpReply Api::props() const {
  const BackendInfo& bi = impl_->s.backend().info();
  const ApiConfig& cfg = impl_->c;
  const int total_slots = std::max(1, bi.max_slots) * static_cast<int>(impl_->s.n_replicas());
  json p = {
      {"default_generation_settings",
       {{"n_ctx", bi.max_context},
        {"params",
         {{"temperature", cfg.temperature},
          {"top_p", cfg.top_p},
          {"top_k", cfg.top_k},
          {"min_p", cfg.min_p},
          {"repeat_penalty", cfg.repeat_penalty},
          {"presence_penalty", cfg.presence_penalty},
          {"frequency_penalty", cfg.frequency_penalty},
          {"penalty_last_n", cfg.penalty_last_n},
          {"dry_multiplier", cfg.dry_multiplier}}}}},
      {"total_slots", total_slots},
      {"chat_template", impl_->tmpl ? impl_->tmpl->source() : std::string()},
      {"model_path", cfg.model_path},
      {"model_alias", cfg.model_id},
      {"modalities", {{"vision", bi.has_vision}, {"audio", false}}},
      {"build_info", std::format("cudaxceed ({})", bi.name)},
  };
  return HttpReply{200, "application/json", p.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::embeddings(const std::string& body, std::function<bool()> is_closed) {
  try {
    if (is_closed && is_closed()) return error_reply(499, "client closed request");
    const json j = parse_json_bounded(body);
    if (!j.is_object()) return error_reply(400, "request body must be a JSON object");
    if (!j.contains("input") || j["input"].is_null())
      return error_reply(400, "input is required", "invalid_request_error", "input");
    std::string enc_fmt = "float";
    if (j.contains("encoding_format") && !j["encoding_format"].is_null()) {
      if (!j["encoding_format"].is_string())
        return error_reply(400, "encoding_format must be 'float' or 'base64'", "invalid_request_error", "encoding_format");
      enc_fmt = j["encoding_format"].get<std::string>();
      if (enc_fmt != "float" && enc_fmt != "base64")
        return error_reply(400, "encoding_format must be 'float' or 'base64'", "invalid_request_error", "encoding_format");
    }
    int req_dims = 0;
    if (j.contains("dimensions") && !j["dimensions"].is_null()) {
      req_dims = num_int(j, "dimensions", 0);
      if (req_dims < 1)
        return error_reply(400, "dimensions must be >= 1", "invalid_request_error", "dimensions");
    }
    const int32_t max_v = impl_->active_vocab();
    const json& inp = j["input"];
    constexpr size_t kMaxEmbedBatch = 64u;
    std::vector<std::vector<int32_t>> inputs;
    auto encode_str = [&](const std::string& s) -> std::vector<int32_t> {
      auto ids = impl_->tok.encode(s, true);
      if (!ids.empty()) impl_->maybe_prepend_bos(ids);
      if (ids.empty()) throw ApiError(400, "embedding input tokenized to 0 tokens", "invalid_request_error", "input");
      for (int32_t tid : ids) {
        if (tid < 0 || tid >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", tid, max_v),
                         "invalid_request_error", "input");
      }
      return ids;
    };
    auto parse_tok_arr = [&](const json& arr) -> std::vector<int32_t> {
      if (arr.empty()) throw ApiError(400, "embedding input must not be empty", "invalid_request_error", "input");
      std::vector<int32_t> ids;
      ids.reserve(arr.size());
      for (const auto& x : arr) {
        if (!x.is_number_integer())
          throw ApiError(400, "input must be a string, array of strings, token ids, or array of token id arrays",
                         "invalid_request_error", "input");
        const int64_t v = x.is_number_unsigned() ? static_cast<int64_t>(x.get<uint64_t>()) : x.get<int64_t>();
        if (v < 0 || v >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", v, max_v),
                         "invalid_request_error", "input");
        ids.push_back(static_cast<int32_t>(v));
      }
      return ids;
    };
    if (inp.is_string()) {
      inputs.push_back(encode_str(inp.get<std::string>()));
    } else if (inp.is_array()) {
      if (inp.empty()) return error_reply(400, "input must not be empty", "invalid_request_error", "input");
      if (inp[0].is_string()) {
        if (inp.size() > kMaxEmbedBatch)
          return error_reply(400, "input batch exceeds maximum of 64 items", "invalid_request_error", "input");
        for (const auto& el : inp) {
          if (!el.is_string()) return error_reply(400, "input array elements must all be strings", "invalid_request_error", "input");
          inputs.push_back(encode_str(el.get<std::string>()));
        }
      } else if (inp[0].is_array()) {
        if (inp.size() > kMaxEmbedBatch)
          return error_reply(400, "input batch exceeds maximum of 64 items", "invalid_request_error", "input");
        for (const auto& el : inp) {
          if (!el.is_array()) return error_reply(400, "input array elements must all be token id arrays", "invalid_request_error", "input");
          inputs.push_back(parse_tok_arr(el));
        }
      } else if (inp[0].is_number_integer()) {
        inputs.push_back(parse_tok_arr(inp));
      } else {
        return error_reply(400, "input must be a string, array of strings, token ids, or array of token id arrays",
                           "invalid_request_error", "input");
      }
    } else {
      return error_reply(400, "input must be a string, array of strings, token ids, or array of token id arrays",
                         "invalid_request_error", "input");
    }

    const int emb_max_ctx = impl_->s.backend().info().max_context;
    if (emb_max_ctx > 0) {
      for (const auto& ids : inputs) {
        if (static_cast<int>(ids.size()) > emb_max_ctx) {
          throw ApiError(400,
                         std::format("input length ({} tokens) exceeds the context window ({} tokens)",
                                     ids.size(), emb_max_ctx),
                         "invalid_request_error", "input", "context_length_exceeded");
        }
      }
    }

    auto b64_f32 = [](const std::vector<float>& v) -> std::string {
      static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
      const size_t n = v.size() * sizeof(float);
      std::string out;
      out.reserve(((n + 2) / 3) * 4);
      for (size_t i = 0; i < n; i += 3) {
        const uint32_t x = (uint32_t(bytes[i]) << 16) |
                           (i + 1 < n ? uint32_t(bytes[i + 1]) << 8 : 0u) |
                           (i + 2 < n ? uint32_t(bytes[i + 2]) : 0u);
        out.push_back(kB64[(x >> 18) & 63]);
        out.push_back(kB64[(x >> 12) & 63]);
        out.push_back(i + 1 < n ? kB64[(x >> 6) & 63] : '=');
        out.push_back(i + 2 < n ? kB64[x & 63] : '=');
      }
      return out;
    };

    json data = json::array();
    int64_t total_toks = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (is_closed && is_closed()) return error_reply(499, "client closed request");
      std::vector<float> vec;
      std::string err;
      int st_code = 200;
      if (!impl_->s.embed(inputs[i], vec, err, &st_code)) {
        const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
        std::string ecode;
        if (st_code == 400 &&
            (err.find("exceeds the context") != std::string::npos || err.find("context window") != std::string::npos ||
             err.find("exceeds context") != std::string::npos)) {
          ecode = "context_length_exceeded";
        }
        return error_reply(st_code > 0 ? st_code : 501, err.empty() ? "embeddings not supported" : err, etype, {}, ecode);
      }
      if (req_dims > 0) {
        if (static_cast<size_t>(req_dims) > vec.size()) {
          return error_reply(400, std::format("dimensions ({}) exceeds model embedding dimension ({})", req_dims, vec.size()),
                             "invalid_request_error", "dimensions");
        }
        if (static_cast<size_t>(req_dims) < vec.size()) {
          vec.resize(static_cast<size_t>(req_dims));
          double n2 = 0.0;
          for (float f : vec) n2 += static_cast<double>(f) * static_cast<double>(f);
          const float inv = (n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
          for (float& f : vec) f *= inv;
        }
      }
      total_toks += static_cast<int64_t>(inputs[i].size());
      json emb_val = (enc_fmt == "base64") ? json(b64_f32(vec)) : json(vec);
      data.push_back({{"object", "embedding"}, {"index", static_cast<int>(i)}, {"embedding", std::move(emb_val)}});
    }
    json resp = {
        {"object", "list"},
        {"data", std::move(data)},
        {"model", impl_->c.model_id},
        {"usage", {{"prompt_tokens", total_toks}, {"total_tokens", total_toks}}},
    };
    return HttpReply{200, "application/json", resp.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const ApiError& e) {
    return error_reply(e.status, e.what(), e.type, e.param, e.code);
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::status() const {
  const SchedStats st = impl_->s.stats();
  const BackendStats bs = impl_->s.aggregate_backend_stats();
  const BackendInfo& bi = impl_->s.backend().info();
  const bool faulted = impl_->s.backend_faulted();
  json j;
  j["faulted"] = faulted;
  if (faulted) j["fault_error"] = impl_->s.backend_fault_message();
  j["backend"] = {{"name", bi.name}, {"mode", bi.mode}, {"slots", bi.max_slots}, {"context", bi.max_context}, {"rows", bi.max_rows},
                  {"device_sampler", bi.device_sampler}, {"drafter", bi.drafter}, {"lossy", bi.lossy}, {"faulted", faulted}};
  j["scheduler"] = {{"submitted", st.submitted}, {"finished", st.finished}, {"cancelled", st.cancelled}, {"errors", st.errors},
                    {"queued", st.queued}, {"active", st.active}, {"parked", st.parked}, {"snapshots", st.snapshots_held},
                    {"windows", st.windows}, {"decode_rows", st.decode_rows}, {"prefill_calls", st.prefill_calls},
                    {"prefill_tokens", st.prefill_tokens}, {"reuse_hits", st.reuse_hits}, {"reused_tokens", st.reused_tokens},
                    {"parked_hits", st.parked_hits}, {"restores", st.restores}, {"snapshots_taken", st.snapshots},
                    {"est_prefill_us_per_token", st.est_prefill_us_per_token}, {"est_window_us", st.est_window_us},
                    {"lanes", impl_->s.backend().max_lanes()}, {"lane_windows", {st.lane_windows[0], st.lane_windows[1]}},
                    {"stagger_probes", st.stagger_probes},
                    {"stagger_mode_by_n", {st.stagger_mode[0], st.stagger_mode[1], st.stagger_mode[2], st.stagger_mode[3]}}};
  j["engine"] = {{"windows", bs.windows}, {"decode_rows", bs.decode_rows}, {"prefill_tokens", bs.prefill_tokens},
                 {"decode_ms", bs.decode_ms}, {"prefill_ms", bs.prefill_ms}, {"snapshots", bs.snapshots}, {"restores", bs.restores},
                 {"snapshot_ms", bs.snapshot_ms}, {"restore_ms", bs.restore_ms}, {"misses", bs.misses}, {"miss_bytes", bs.miss_bytes}};
  try {
    j["requests"] = json::parse(impl_->s.status_json());
  } catch (const std::exception&) {
  }
  try {
    j["engine_detail"] = json::parse(impl_->s.backend().status_json());
  } catch (const std::exception&) {
  }
  return HttpReply{faulted ? 503 : 200, "application/json", j.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::tokenize(const std::string& body) const {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object()) return error_reply(400, "request body must be a JSON object");
    std::string text;
    if (j.contains("content") && !j["content"].is_null()) {
      if (!j["content"].is_string()) return error_reply(400, "content must be a string");
      text = j["content"].get<std::string>();
    } else if (j.contains("text") && !j["text"].is_null()) {
      if (!j["text"].is_string()) return error_reply(400, "text must be a string");
      text = j["text"].get<std::string>();
    }
    const bool parse_sp = bool_field(j, "parse_special", true);
    const bool add_sp = bool_field(j, "add_special", false);
    const bool with_pieces = bool_field(j, "with_pieces", false);
    auto ids = impl_->tok.encode(text, parse_sp);
    if (add_sp) impl_->maybe_prepend_bos(ids);
    if (with_pieces) {
      json arr = json::array();
      for (int32_t id : ids) {
        arr.push_back({{"id", id}, {"piece", impl_->tok.token_bytes(id)}});
      }
      return HttpReply{200, "application/json", json{{"tokens", std::move(arr)}}.dump(-1, ' ', false, json::error_handler_t::replace)};
    }
    return HttpReply{200, "application/json", json{{"tokens", ids}}.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::detokenize(const std::string& body) const {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object() || !j.contains("tokens") || !j["tokens"].is_array())
      return error_reply(400, "tokens must be an array of integers");
    std::vector<int32_t> ids;
    ids.reserve(j["tokens"].size());
    for (const auto& elem : j["tokens"]) {
      if (!elem.is_number_integer()) return error_reply(400, "tokens must be an array of integers");
      int64_t tid = -1;
      if (elem.is_number_unsigned()) {
        const uint64_t u = elem.get<uint64_t>();
        if (u >= static_cast<uint64_t>(impl_->tok.n_vocab()))
          return error_reply(400, std::format("token id {} is outside the vocabulary", u));
        tid = static_cast<int64_t>(u);
      } else {
        tid = elem.get<int64_t>();
        if (tid < 0 || tid >= static_cast<int64_t>(impl_->tok.n_vocab()))
          return error_reply(400, std::format("token id {} is outside the vocabulary", tid));
      }
      ids.push_back(static_cast<int32_t>(tid));
    }
    return HttpReply{200, "application/json", json{{"content", impl_->tok.decode(ids)}}.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::cancel(const std::string& body) {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object() || !j.contains("request") || !j["request"].is_number_integer())
      return error_reply(400, "cancel needs {\"request\": <id from usage.vx or the status endpoint>}");
    if (j["request"].is_number_unsigned()) {
      impl_->s.cancel(j["request"].get<uint64_t>());
    } else {
      const int64_t id = j["request"].get<int64_t>();
      if (id < 0) return error_reply(400, "request id must be >= 0");
      impl_->s.cancel(static_cast<uint64_t>(id));
    }
    return HttpReply{200, "application/json", R"({"cancelled":true})"};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::sleep_wake(bool sleep) {
  if (sleep) impl_->s.request_sleep();
  else impl_->s.request_wake();
  return HttpReply{200, "application/json", sleep ? R"({"sleep":"requested"})" : R"({"wake":"requested"})"};
}

HttpReply Api::lora_list() const {
  return HttpReply{200, "application/json", impl_->s.lora_json()};
}

HttpReply Api::lora_update(const std::string& body) {
  try {
    const json j = body.empty() ? json::object() : parse_json_bounded(body);
    if (!j.is_object()) return error_reply(400, "body must be a JSON object");
    if (j.contains("action") && !j["action"].is_null()) {
      if (!j["action"].is_string()) return error_reply(400, "'action' must be a string");
      const std::string action = j["action"].get<std::string>();
      if (action == "load") {
        if (!j.contains("path") || !j["path"].is_string() || j["path"].get<std::string>().empty())
          return error_reply(400, "LoRA load requires non-empty string 'path'");
        const std::string path = j["path"].get<std::string>();
        double sc = 1.0;
        if (j.contains("scale") && !j["scale"].is_null()) {
          if (!j["scale"].is_number()) return error_reply(400, "LoRA 'scale' must be numeric");
          sc = j["scale"].get<double>();
          if (!std::isfinite(sc) || sc < -16.0 || sc > 16.0)
            return error_reply(400, "LoRA scale must be finite in [-16, 16]");
        }
        if (impl_->c.validate_lora_path) {
          std::string perr;
          if (!impl_->c.validate_lora_path(path, perr))
            return error_reply(400, perr.empty() ? "invalid LoRA path" : perr);
        }
        std::string err;
        const LoraScaleStatus st = impl_->s.load_lora_adapter(path, static_cast<float>(sc), err);
        if (st == LoraScaleStatus::Busy)
          return error_reply(409, "cannot load LoRA adapter while active requests are in flight", "conflict_error");
        if (st == LoraScaleStatus::Faulted)
          return error_reply(503, err.empty() ? impl_->s.backend_fault_message() : err, "server_error");
        if (st != LoraScaleStatus::Ok)
          return error_reply(400, err.empty() ? "failed to load LoRA adapter" : err, "invalid_request_error");
        json out = json::parse(impl_->s.lora_json());
        out["loaded"] = true;
        return HttpReply{200, "application/json", out.dump(-1, ' ', false, json::error_handler_t::replace)};
      }
      if (action == "unload") {
        std::string key;
        if (j.contains("name") && j["name"].is_string()) key = j["name"].get<std::string>();
        else if (j.contains("adapter") && j["adapter"].is_string()) key = j["adapter"].get<std::string>();
        else if (j.contains("index") && j["index"].is_number_integer()) key = std::to_string(j["index"].get<int64_t>());
        else return error_reply(400, "LoRA unload requires 'name', 'adapter', or 'index'");
        std::string err;
        const LoraScaleStatus st = impl_->s.unload_lora_adapter(key, err);
        if (st == LoraScaleStatus::Busy)
          return error_reply(409, "cannot unload LoRA adapter while active requests are in flight", "conflict_error");
        if (st == LoraScaleStatus::Faulted)
          return error_reply(503, err.empty() ? impl_->s.backend_fault_message() : err, "server_error");
        if (st == LoraScaleStatus::NotFound)
          return error_reply(404, std::format("LoRA adapter '{}' not found", key), "invalid_request_error");
        if (st != LoraScaleStatus::Ok)
          return error_reply(400, err.empty() ? "failed to unload LoRA adapter" : err, "invalid_request_error");
        json out = json::parse(impl_->s.lora_json());
        out["unloaded"] = true;
        return HttpReply{200, "application/json", out.dump(-1, ' ', false, json::error_handler_t::replace)};
      }
      if (action != "scale") {
        return error_reply(400, "LoRA 'action' must be 'scale', 'load', or 'unload'");
      }
    }
    std::vector<std::pair<std::string, float>> updates;
    auto parse_one = [&](const json& item) -> std::string {
      if (!item.is_object() || !item.contains("scale") || !item["scale"].is_number())
        return "each LoRA update requires numeric 'scale'";
      const double sc = item["scale"].get<double>();
      if (!std::isfinite(sc) || sc < -16.0 || sc > 16.0) return "LoRA scale must be finite in [-16, 16]";
      std::string key;
      if (item.contains("name") && item["name"].is_string()) key = item["name"].get<std::string>();
      else if (item.contains("adapter") && item["adapter"].is_string()) key = item["adapter"].get<std::string>();
      else if (item.contains("index") && item["index"].is_number_integer()) key = std::to_string(item["index"].get<int64_t>());
      else return "each LoRA update requires 'name', 'adapter', or 'index'";
      updates.emplace_back(std::move(key), static_cast<float>(sc));
      return {};
    };
    if (j.contains("adapters")) {
      if (!j["adapters"].is_array()) return error_reply(400, "'adapters' must be an array");
      for (const auto& item : j["adapters"]) {
        const std::string e = parse_one(item);
        if (!e.empty()) return error_reply(400, e);
      }
    } else {
      const std::string e = parse_one(j);
      if (!e.empty()) return error_reply(400, e);
    }
    std::string bad_key;
    const LoraScaleStatus st = impl_->s.set_lora_scales_batch(updates, &bad_key);
    if (st == LoraScaleStatus::Busy) {
      return error_reply(409, "cannot change LoRA scale while active requests are in flight", "conflict_error");
    }
    if (st == LoraScaleStatus::Faulted) {
      return error_reply(503, impl_->s.backend_fault_message(), "server_error");
    }
    if (st == LoraScaleStatus::NotFound) {
      return error_reply(404, std::format("LoRA adapter '{}' not found", bad_key), "invalid_request_error");
    }
    json out = json::parse(impl_->s.lora_json());
    out["updated"] = static_cast<int>(updates.size());
    return HttpReply{200, "application/json", out.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

}  // namespace vx::serve
