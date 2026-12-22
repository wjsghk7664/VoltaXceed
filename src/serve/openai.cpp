#include "serve/openai.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
#include "serve/think_tracker.h"
#include "serve/tokenizer.h"
#include "spec/lang_guard.h"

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
  std::function<void()> cb;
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
      if (!cancel_fired_ && cancel_cb_) {
        cancel_fired_ = true;
        cb = std::move(cancel_cb_);
      }
      cv_.notify_all();
    } else {
      queued_bytes_ += sz;
      q_.push_back(std::move(ev));
      cv_.notify_all();
      return;
    }
  }
  if (cb) {
    try {
      cb();
    } catch (...) {
    }
  }
}
void EventQueue::close() {
  {
    std::lock_guard lk(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}
void EventQueue::set_cancel_callback(std::function<void()> cb) {
  std::function<void()> fire_now;
  {
    std::lock_guard lk(mu_);
    if (gone_.load(std::memory_order_acquire)) {
      if (!cancel_fired_ && cb) {
        cancel_fired_ = true;
        fire_now = std::move(cb);
      }
    } else {
      cancel_cb_ = std::move(cb);
    }
  }
  if (fire_now) {
    try {
      fire_now();
    } catch (...) {
    }
  }
}
void EventQueue::client_gone() {
  gone_.store(true, std::memory_order_release);
  std::function<void()> cb;
  {
    std::lock_guard lk(mu_);
    if (!cancel_fired_ && cancel_cb_) {
      cancel_fired_ = true;
      cb = std::move(cancel_cb_);
    }
  }
  cv_.notify_all();
  if (cb) {
    try {
      cb();
    } catch (...) {
    }
  }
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

struct StoredResponseEntry {
  std::string id;
  std::string model_id;
  json response_obj;
  json history_messages;  // OpenAI Chat messages array including assistant turn (excluding ephemeral instructions)
};

class ResponseStore {
 public:
  static constexpr size_t kMaxEntries = 256;

  void put(const std::string& id, const std::string& model_id, json response_obj, json history_messages) {
    std::lock_guard lk(mu_);
    auto it = map_.find(id);
    if (it != map_.end()) {
      it->second.model_id = model_id;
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
    map_.emplace(id, StoredResponseEntry{id, model_id, std::move(response_obj), std::move(history_messages)});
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

struct ApiError : std::runtime_error {
  int status;
  std::string type, param;
  ApiError(int s, const std::string& m, std::string t = "invalid_request_error", std::string p = {})
      : std::runtime_error(m), status(s), type(std::move(t)), param(std::move(p)) {}
};

json parse_json_bounded(std::string_view s, int max_depth = 64) {
  check_json_nesting_depth(s, max_depth);
  return json::parse(s.begin(), s.end());
}

// Every reply body is dumped with error_handler_t::replace: invalid UTF-8 in generated text (a byte-level token
// sequence the model left unfinished) becomes U+FFFD instead of failing the request.
HttpReply error_reply(int status, const std::string& msg, const std::string& type = "invalid_request_error", const std::string& param = {}) {
  json e = {{"error", {{"message", msg}, {"type", type}, {"param", param.empty() ? json(nullptr) : json(param)}, {"code", nullptr}}}};
  return HttpReply{status, "application/json", e.dump(-1, ' ', false, json::error_handler_t::replace)};
}

std::string dumps_json(const json& j) {
  return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

uint64_t fnv1a_bytes(const std::vector<uint8_t>& data) {
  uint64_t h = 14695981039346656037ULL;
  for (uint8_t b : data) {
    h ^= static_cast<uint64_t>(b);
    h *= 1099511628211ULL;
  }
  return h == 0ULL ? 1ULL : h;
}

std::string base64_encode_bytes(const uint8_t* data, size_t n) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((n + 2u) / 3u) * 4u);
  size_t i = 0;
  while (i + 3u <= n) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                       (static_cast<uint32_t>(data[i + 1u]) << 8) |
                       static_cast<uint32_t>(data[i + 2u]);
    out.push_back(kTab[(v >> 18) & 63u]);
    out.push_back(kTab[(v >> 12) & 63u]);
    out.push_back(kTab[(v >> 6) & 63u]);
    out.push_back(kTab[v & 63u]);
    i += 3u;
  }
  const size_t rem = n - i;
  if (rem == 1u) {
    const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
    out.push_back(kTab[(v >> 18) & 63u]);
    out.push_back(kTab[(v >> 12) & 63u]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2u) {
    const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) | (static_cast<uint32_t>(data[i + 1u]) << 8);
    out.push_back(kTab[(v >> 18) & 63u]);
    out.push_back(kTab[(v >> 12) & 63u]);
    out.push_back(kTab[(v >> 6) & 63u]);
    out.push_back('=');
  }
  return out;
}

bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}

bool base64_decode_bytes(std::string_view src, size_t max_bytes, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  auto val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
  };
  out.reserve(std::min<size_t>((src.size() * 3u) / 4u + 4u, max_bytes));
  uint32_t acc = 0;
  int bits = 0;
  int pad = 0;
  for (unsigned char c : src) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '=') {
      if (pad >= 2) {
        err = "invalid base64 padding in image data URI";
        return false;
      }
      ++pad;
      continue;
    }
    if (pad > 0) {
      err = "invalid base64 padding in image data URI";
      return false;
    }
    const int v = val(c);
    if (v < 0) {
      err = "invalid base64 character in image data URI";
      return false;
    }
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= max_bytes) {
        err = std::format("decoded image exceeds maximum size ({} bytes)", max_bytes);
        return false;
      }
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  if (pad == 1) {
    if (bits != 2 || (acc & 0x3u) != 0) {
      err = "invalid base64 padding in image data URI";
      return false;
    }
  } else if (pad == 2) {
    if (bits != 4 || (acc & 0xFu) != 0) {
      err = "invalid base64 padding in image data URI";
      return false;
    }
  } else if (bits != 0) {
    if (bits == 6 || (bits == 2 && (acc & 0x3u) != 0) || (bits == 4 && (acc & 0xFu) != 0)) {
      err = "invalid base64 encoding in image data URI";
      return false;
    }
  }
  if (out.empty()) {
    err = "image base64 payload decoded to zero bytes";
    return false;
  }
  return true;
}

constexpr size_t kMaxVisionImageBytes = 32u * 1024u * 1024u;
constexpr size_t kMaxVisionImagesPerReq = 16u;

bool decode_vision_data_uri(std::string_view url, bool allow_remote,
                            std::vector<uint8_t>& out_bytes, std::string& err, int& out_status) {
  out_status = 400;
  while (!url.empty() && (url.front() == ' ' || url.front() == '\t' || url.front() == '\r' || url.front() == '\n'))
    url.remove_prefix(1);
  while (!url.empty() && (url.back() == ' ' || url.back() == '\t' || url.back() == '\r' || url.back() == '\n'))
    url.remove_suffix(1);
  if (url.empty()) {
    err = "image URL must not be empty";
    return false;
  }
  auto starts_ci = [](std::string_view s, std::string_view pfx) {
    return s.size() >= pfx.size() && ascii_iequals(s.substr(0, pfx.size()), pfx);
  };
  if (starts_ci(url, "data:")) {
    constexpr std::string_view kPrefix = "data:image/";
    if (url.size() <= kPrefix.size() || !starts_ci(url, kPrefix)) {
      err = "data URI media type must be image/*";
      return false;
    }
    const size_t comma = url.find(',', kPrefix.size());
    if (comma == std::string_view::npos) {
      err = "data URI image must use base64 encoding (data:image/...;base64,...)";
      return false;
    }
    const std::string_view meta = url.substr(kPrefix.size(), comma - kPrefix.size());
    const size_t semi = meta.rfind(';');
    if (semi == std::string_view::npos || semi == 0 || !ascii_iequals(meta.substr(semi), ";base64")) {
      err = "data URI image must use base64 encoding (data:image/...;base64,...)";
      return false;
    }
    const std::string_view subtype = meta.substr(0, meta.find(';'));
    if (subtype.empty()) {
      err = "data URI media type must be image/*";
      return false;
    }
    for (unsigned char ch : subtype) {
      const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
                      ch == '+' || ch == '-' || ch == '.';
      if (!ok) {
        err = "data URI media type must be image/*";
        return false;
      }
    }
    return base64_decode_bytes(url.substr(comma + 1), kMaxVisionImageBytes, out_bytes, err);
  }
  if (starts_ci(url, "http://") || starts_ci(url, "https://")) {
    return fetch_remote_image_ssrf_safe(url, kDefaultMaxRemoteImageBytes, out_bytes, err, &out_status, allow_remote);
  }
  err = "image URL must be a data:image/...;base64,... URI or http(s):// URL";
  return false;
}

json format_chat_token_logprob(const Tokenizer& tok, const TokenLogprob& lp) {
  const std::string tstr = tok.token_bytes(lp.token);
  json bytes = json::array();
  for (unsigned char b : tstr) bytes.push_back(static_cast<int>(b));
  json top = json::array();
  for (const auto& [tid, tlp] : lp.top) {
    const std::string s = tok.token_bytes(tid);
    json tb = json::array();
    for (unsigned char b : s) tb.push_back(static_cast<int>(b));
    top.push_back({{"token", s}, {"logprob", tlp}, {"bytes", std::move(tb)}});
  }
  return json{{"token", tstr}, {"logprob", lp.logprob}, {"bytes", std::move(bytes)}, {"top_logprobs", std::move(top)}};
}

json format_completion_logprobs(const Tokenizer& tok,
                                const std::vector<TokenLogprob>& lps,
                                bool include_echo,
                                const std::vector<int32_t>& echo_tokens,
                                size_t initial_offset = 0,
                                size_t* out_next_offset = nullptr) {
  json tokens = json::array();
  json token_lps = json::array();
  json top_lps = json::array();
  json offsets = json::array();
  size_t off = initial_offset;
  if (include_echo) {
    for (int32_t pid : echo_tokens) {
      const std::string s = tok.token_bytes(pid);
      tokens.push_back(s);
      token_lps.push_back(nullptr);
      top_lps.push_back(nullptr);
      offsets.push_back(static_cast<int64_t>(off));
      off += s.size();
    }
  }
  for (const auto& lp : lps) {
    const std::string s = tok.token_bytes(lp.token);
    tokens.push_back(s);
    token_lps.push_back(lp.logprob);
    json top_obj = json::object();
    for (const auto& [tid, tlp] : lp.top) {
      top_obj[tok.token_bytes(tid)] = tlp;
    }
    top_lps.push_back(std::move(top_obj));
    offsets.push_back(static_cast<int64_t>(off));
    off += s.size();
  }
  if (out_next_offset) *out_next_offset = off;
  return json{{"tokens", std::move(tokens)},
              {"token_logprobs", std::move(token_lps)},
              {"top_logprobs", std::move(top_lps)},
              {"text_offset", std::move(offsets)}};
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
size_t held_prefix(const std::string& s, const std::string& marker) {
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

std::string schema_primary_type(const json& ps, bool& out_nullable) {
  out_nullable = false;
  if (!ps.is_object() || !ps.contains("type")) return {};
  const json& ty = ps["type"];
  if (ty.is_string()) {
    const std::string t = ty.get<std::string>();
    if (t == "null") out_nullable = true;
    return t;
  }
  if (ty.is_array()) {
    std::string primary;
    int non_null_cnt = 0;
    for (const auto& el : ty) {
      if (!el.is_string()) continue;
      const std::string s = el.get<std::string>();
      if (s == "null") {
        out_nullable = true;
      } else {
        ++non_null_cnt;
        if (primary.empty()) primary = s;
      }
    }
    if (non_null_cnt == 1) return primary;
    if (non_null_cnt == 0 && out_nullable) return "null";
  }
  return {};
}

size_t find_any(const std::string& hay, std::initializer_list<std::string_view> needles, size_t& matched_len) {
  size_t best = std::string::npos;
  matched_len = 0;
  for (std::string_view nd : needles) {
    if (nd.empty()) continue;
    const size_t p = hay.find(nd);
    if (p != std::string::npos && (best == std::string::npos || p < best)) {
      best = p;
      matched_len = nd.size();
    }
  }
  return best;
}

int classify_multimodal_error_status(int backend_status, const std::string& mm_err) {
  if (backend_status >= 400) return backend_status;
  if (mm_err.find("cudaMalloc") != std::string::npos ||
      mm_err.find("out of memory") != std::string::npos ||
      mm_err.find("OutOfMemory") != std::string::npos ||
      mm_err.find("CUDA encode failed") != std::string::npos ||
      mm_err.find("cudaSetDevice") != std::string::npos ||
      mm_err.find("H2D patch copy failed") != std::string::npos ||
      mm_err.find("VRAM") != std::string::npos) {
    return 503;
  }
  return 400;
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
  // Stop-buffer byte accounting hooks so ApiSink keeps logprobs 100% synchronized with multi-token stop matching.
  std::function<void(size_t)> on_stop_append;
  std::function<void(size_t)> on_stop_emit;
  std::function<void()> on_stop_discard;

  Router(bool reasoning, bool allow_think_open, bool tools, std::vector<std::string> stops, json tool_defs,
         bool mistral_dialect = false, bool allow_mid_think = true, bool parallel_tools = true)
      : state_(reasoning ? State::Reasoning : (allow_think_open ? State::ThinkProbe : State::Content)),
        tools_(tools),
        parallel_tools_(parallel_tools),
        mistral_dialect_(mistral_dialect),
        allow_mid_think_(allow_mid_think),
        stops_(std::move(stops)),
        defs_(std::move(tool_defs)) {
    think_tracker_.reset(reasoning, /*enable_tool_tracking=*/false, mistral_dialect);
  }

  // false = a stop string was reached (the text before it has been routed).
  // Stop sequences are applied ONLY to non-reasoning Content output, never inside <think>...</think> / [THINK]...[/THINK].
  bool feed(const std::string& s) {
    if (stopped_) return false;
    route(s);
    return !stopped_;
  }

  bool stopped() const { return stopped_; }
  bool has_stops() const { return !stops_.empty(); }
  bool allows_parallel_tools() const { return !tools_ || parallel_tools_; }
  size_t content_buffered_bytes() const {
    if (state_ == State::ThinkProbe) return think_ws_.size() + rb_.size();
    if (state_ == State::Content) return rb_.size();
    return 0;
  }
  const std::string& matched_stop() const { return matched_stop_; }

  void flush(bool truncated = false) {
    if (!stopped_) {
      switch (state_) {
        case State::ThinkProbe:
          emit(Part::Content, think_ws_ + rb_);
          think_ws_.clear();
          break;
        case State::Reasoning:
          emit(Part::Reasoning, rb_);
          break;
        case State::Tool:
          flush_tool(truncated);
          break;
        case State::DsmlTool:
          flush_dsml_tool(truncated);
          break;
        default:
          emit(Part::Content, rb_);
          break;
      }
      rb_.clear();
      flush_stop_pend();
    } else {
      rb_.clear();
      think_ws_.clear();
      stop_pend_.clear();
    }
  }

  int tool_calls() const { return n_tools_; }

 private:
  enum class State : uint8_t { ThinkProbe, Reasoning, ContentStart, Content, Tool, DsmlTool };
  enum class ToolPhase : uint8_t {
    Header,
    ParamWait,
    ParamStringStream,
    ParamNonString,
    AfterFunc,
    Json,
    MistralHeader,
    MistralArgs,
  };
  enum class DsmlPhase : uint8_t { InvokeWait, ParamWait, ParamStringStream, ParamNonString };

  const std::string& think_open_tag() const {
    static const std::string kQ = "<think>";
    static const std::string kM = "[THINK]";
    return mistral_dialect_ ? kM : kQ;
  }
  const std::string& think_close_tag() const {
    static const std::string kQ = "</think>";
    static const std::string kM = "[/THINK]";
    return mistral_dialect_ ? kM : kQ;
  }
  const std::string& tool_open_tag() const {
    static const std::string kQ = "<tool_call>";
    static const std::string kM = "[TOOL_CALLS]";
    return mistral_dialect_ ? kM : kQ;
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

  void update_content_tracking(std::string_view s) { think_tracker_.feed_content(s); }

  bool can_reenter_think_at(size_t pos_in_rb) const {
    const size_t n = std::min(pos_in_rb, rb_.size());
    return think_tracker_.can_reenter_after(std::string_view(rb_.data(), n));
  }

  void flush_stop_pend() {
    if (!stopped_ && !stop_pend_.empty()) {
      if (on_stop_emit) on_stop_emit(stop_pend_.size());
      if (on_text) on_text(Part::Content, stop_pend_);
      stop_pend_.clear();
    }
  }

  void emit_content_with_stops(std::string_view s) {
    if (stopped_ || s.empty()) return;
    if (stops_.empty()) {
      if (on_text) on_text(Part::Content, std::string(s));
      return;
    }
    stop_pend_.append(s.data(), s.size());
    if (on_stop_append) on_stop_append(s.size());
    size_t cut = std::string::npos;
    std::string matched;
    for (const auto& st : stops_) {
      if (st.empty()) continue;
      const size_t p = stop_pend_.find(st);
      if (p != std::string::npos && (cut == std::string::npos || p < cut)) {
        cut = p;
        matched = st;
      }
    }
    if (cut != std::string::npos) {
      if (cut > 0) {
        if (on_stop_emit) on_stop_emit(cut);
        if (on_text) on_text(Part::Content, stop_pend_.substr(0, cut));
      }
      stop_pend_.clear();
      if (on_stop_discard) on_stop_discard();
      matched_stop_ = std::move(matched);
      stopped_ = true;
      return;
    }
    size_t hold = 0;
    for (const auto& st : stops_) {
      if (!st.empty()) hold = std::max(hold, held_prefix(stop_pend_, st));
    }
    const size_t emit_n = stop_pend_.size() - hold;
    if (emit_n > 0) {
      if (on_stop_emit) on_stop_emit(emit_n);
      if (on_text) on_text(Part::Content, stop_pend_.substr(0, emit_n));
      stop_pend_.erase(0, emit_n);
    }
  }

  void emit(Part p, const std::string& s) {
    if (s.empty() || stopped_) return;
    if (p == Part::Reasoning) {
      if (on_text) on_text(p, s);
      return;
    }
    update_content_tracking(s);
    emit_content_with_stops(s);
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
    cur_tc_idx_ = n_tools_;
    cur_tc_ = ToolCall{};
    cur_tc_.id = custom_id.empty() ? ("call_" + random_hex(24)) : custom_id;
    cur_tc_.name = name;
    cur_props_ = find_tool_props(name);
    cur_param_idx_ = 0;
    tool_started_ = true;
    if (on_tool_start) on_tool_start(cur_tc_idx_, cur_tc_.id, cur_tc_.name);
  }

  void emit_tool_arg_delta(const std::string& s) {
    if (s.empty()) return;
    cur_tc_.args += s;
    if (on_tool_arg) on_tool_arg(cur_tc_idx_, s);
  }

  void finish_tool_call() {
    ++n_tools_;
    think_tracker_.on_tool_event();
    if (on_tool) on_tool(cur_tc_);
    tool_started_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
  }

  void reset_tool_state() {
    tool_phase_ = mistral_dialect_ ? ToolPhase::MistralHeader : ToolPhase::Header;
    tool_started_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
    m_json_depth_ = 0;
    m_json_started_ = false;
    m_json_in_str_ = false;
    m_json_esc_ = false;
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

  static std::string extract_xml_attr(std::string_view tag, std::string_view attr_name) {
    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    size_t pos = 0;
    while (pos < tag.size()) {
      const size_t p = tag.find(attr_name, pos);
      if (p == std::string_view::npos) return {};
      if (p > 0 && is_ws(tag[p - 1])) {
        size_t q = p + attr_name.size();
        while (q < tag.size() && is_ws(tag[q])) ++q;
        if (q < tag.size() && tag[q] == '=') {
          ++q;
          while (q < tag.size() && is_ws(tag[q])) ++q;
          if (q < tag.size() && (tag[q] == '"' || tag[q] == '\'')) {
            const char quote = tag[q++];
            const size_t v1 = tag.find(quote, q);
            if (v1 == std::string_view::npos) return {};
            return std::string(tag.substr(q, v1 - q));
          }
        }
      }
      pos = p + 1;
    }
    return {};
  }

  void reset_dsml_state() {
    dsml_phase_ = DsmlPhase::InvokeWait;
    dsml_pfx_.clear();
    dsml_open_tag_.clear();
    dsml_emitted_any_ = false;
    tool_started_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
  }

  void flush_dsml_tool(bool truncated = false) {
    if (tool_started_) {
      if (truncated) {
        if (dsml_phase_ == DsmlPhase::ParamStringStream && !rb_.empty()) {
          emit_tool_arg_delta(json_escape_inner(rb_));
        } else if (dsml_phase_ == DsmlPhase::ParamNonString) {
          const std::string raw = trim_ws(rb_);
          if (!raw.empty()) emit_tool_arg_delta(raw);
        }
        finish_tool_call();
      } else {
        if (dsml_phase_ == DsmlPhase::ParamStringStream) {
          if (!rb_.empty()) emit_tool_arg_delta(json_escape_inner(rb_));
          emit_tool_arg_delta("\"");
        } else if (dsml_phase_ == DsmlPhase::ParamNonString) {
          emit_non_string_value(rb_);
        }
        emit_tool_arg_delta("}");
        finish_tool_call();
      }
    } else if (!dsml_emitted_any_ && (!rb_.empty() || !dsml_open_tag_.empty())) {
      emit(Part::Content, dsml_open_tag_ + rb_);
    } else if (!trim_ws(rb_).empty()) {
      emit(Part::Content, rb_);
    }
    reset_dsml_state();
  }

  void flush_tool(bool truncated = false) {
    if (tool_phase_ == ToolPhase::MistralHeader) {
      emit(Part::Content, "[TOOL_CALLS]" + rb_);
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::MistralArgs) {
      if (tool_started_) {
        if (truncated) {
          if (!m_json_started_) {
            const std::string raw = trim_ws(rb_);
            if (!raw.empty()) emit_tool_arg_delta(raw);
          } else if (!rb_.empty()) {
            emit_tool_arg_delta(rb_);
          }
          finish_tool_call();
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
      if (truncated) {
        if (tool_phase_ == ToolPhase::ParamStringStream) {
          if (cur_strip_leading_nl_ && !rb_.empty()) {
            if (rb_[0] == '\n') rb_.erase(0, 1);
            cur_strip_leading_nl_ = false;
          }
          if (!rb_.empty()) emit_tool_arg_delta(json_escape_inner(rb_));
        } else if (tool_phase_ == ToolPhase::ParamNonString) {
          const std::string raw = trim_ws(rb_);
          if (!raw.empty()) emit_tool_arg_delta(raw);
        }
        finish_tool_call();
      } else {
        if (tool_phase_ == ToolPhase::ParamStringStream) {
          if (cur_strip_leading_nl_ && !rb_.empty()) {
            if (rb_[0] == '\n') rb_.erase(0, 1);
            cur_strip_leading_nl_ = false;
          }
          if (!rb_.empty()) emit_tool_arg_delta(json_escape_inner(rb_));
          emit_tool_arg_delta("\"");
        } else if (tool_phase_ == ToolPhase::ParamNonString) {
          emit_non_string_value(rb_);
        }
        emit_tool_arg_delta("}");
        finish_tool_call();
      }
    }
    reset_tool_state();
  }

  void route(const std::string& text) {
    rb_ += text;
    for (;;) {
      if (stopped_) return;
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
            think_tracker_.on_enter_think();
            state_ = State::Reasoning;
            continue;
          }
          rb_.insert(0, think_ws_);
          think_ws_.clear();
          state_ = State::Content;
          continue;
        }
        case State::Reasoning: {
          const std::string& end = think_close_tag();
          const size_t p = rb_.find(end);
          if (p != std::string::npos) {
            emit(Part::Reasoning, rb_.substr(0, p));
            rb_.erase(0, p + end.size());
            think_tracker_.on_exit_think();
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
          think_tracker_.at_line_start = true;
          state_ = State::Content;
          continue;
        }
        case State::Content: {
          const std::string& open_think = think_open_tag();
          size_t pt = std::string::npos;
          if (allow_mid_think_) {
            size_t scan = 0;
            while ((scan = rb_.find(open_think, scan)) != std::string::npos) {
              if (can_reenter_think_at(scan)) {
                pt = scan;
                break;
              }
              scan += open_think.size();
            }
          }
          static const std::string open_qwen = "<tool_call>";
          static const std::string open_dsml_sc = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
          static const std::string open_dsml_uc = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>";
          static const std::string open_dsml_sf = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>";
          static const std::string open_dsml_uf = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
          size_t p_tool = std::string::npos;
          int tool_kind = -1;  // 0=qwen/mistral, 1..4=dsml variants
          if (tools_) {
            if (mistral_dialect_) {
              p_tool = rb_.find(tool_open_tag());
              if (p_tool != std::string::npos) tool_kind = 0;
            } else {
              const size_t pq = rb_.find(open_qwen);
              const size_t pd1 = rb_.find(open_dsml_sc);
              const size_t pd2 = rb_.find(open_dsml_uc);
              const size_t pd3 = rb_.find(open_dsml_sf);
              const size_t pd4 = rb_.find(open_dsml_uf);
              if (pq != std::string::npos) { p_tool = pq; tool_kind = 0; }
              if (pd1 != std::string::npos && (p_tool == std::string::npos || pd1 < p_tool)) { p_tool = pd1; tool_kind = 1; }
              if (pd2 != std::string::npos && (p_tool == std::string::npos || pd2 < p_tool)) { p_tool = pd2; tool_kind = 2; }
              if (pd3 != std::string::npos && (p_tool == std::string::npos || pd3 < p_tool)) { p_tool = pd3; tool_kind = 3; }
              if (pd4 != std::string::npos && (p_tool == std::string::npos || pd4 < p_tool)) { p_tool = pd4; tool_kind = 4; }
            }
          }
          if (pt != std::string::npos && (p_tool == std::string::npos || pt < p_tool)) {
            emit(Part::Content, rb_.substr(0, pt));
            flush_stop_pend();
            if (stopped_) return;
            rb_.erase(0, pt + open_think.size());
            think_tracker_.on_enter_think();
            state_ = State::Reasoning;
            continue;
          }
          if (p_tool != std::string::npos) {
            std::string before = rb_.substr(0, p_tool);
            while (!before.empty() && (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) before.pop_back();
            emit(Part::Content, before);
            flush_stop_pend();
            if (stopped_) return;
            if (!parallel_tools_ && n_tools_ >= 1) {
              // Enforce parallel_tool_calls=false / disable_parallel_tool_use=true: halt cleanly before a 2nd tool call.
              stopped_ = true;
              rb_.clear();
              return;
            }
            if (tool_kind == 0) {
              rb_.erase(0, p_tool + (mistral_dialect_ ? tool_open_tag().size() : open_qwen.size()));
              reset_tool_state();
              state_ = State::Tool;
            } else {
              const std::string& marker = (tool_kind == 1) ? open_dsml_sc
                                        : (tool_kind == 2) ? open_dsml_uc
                                        : (tool_kind == 3) ? open_dsml_sf
                                                           : open_dsml_uf;
              rb_.erase(0, p_tool + marker.size());
              reset_dsml_state();
              dsml_pfx_ = "\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
              dsml_open_tag_ = marker;
              state_ = State::DsmlTool;
            }
            continue;
          }
          size_t hold = allow_mid_think_ ? held_prefix(rb_, open_think) : 0;
          if (tools_) {
            if (mistral_dialect_) {
              hold = std::max(hold, held_prefix(rb_, tool_open_tag()));
            } else {
              hold = std::max({hold, held_prefix(rb_, open_qwen), held_prefix(rb_, open_dsml_sc),
                               held_prefix(rb_, open_dsml_uc), held_prefix(rb_, open_dsml_sf),
                               held_prefix(rb_, open_dsml_uf)});
            }
          }
          size_t keep = rb_.size() - hold;
          if (tools_) {
            // Whitespace right before a tool call is not content, unless a stop sequence already completes inside it.
            bool stop_in_ws = false;
            if (!stops_.empty()) {
              const std::string combined = stop_pend_ + rb_.substr(0, keep);
              for (const auto& st : stops_) {
                if (!st.empty() && combined.find(st) != std::string::npos) {
                  stop_in_ws = true;
                  break;
                }
              }
            }
            if (!stop_in_ws) {
              while (keep > 0 && (rb_[keep - 1] == '\n' || rb_[keep - 1] == ' ' || rb_[keep - 1] == '\t' || rb_[keep - 1] == '\r')) --keep;
            }
          }
          emit(Part::Content, rb_.substr(0, keep));
          rb_.erase(0, keep);
          return;
        }
        case State::DsmlTool: {
          static const std::string kCloseCalls1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
          static const std::string kCloseCalls2 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>";
          static const std::string kCloseCalls3 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>";
          static const std::string kCloseCalls4 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>";
          static const std::string kCloseInv1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
          static const std::string kCloseInv2 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>";
          static const std::string kClosePar1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>";
          static const std::string kClosePar2 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter>";
          const std::string inv_open1 = "<" + dsml_pfx_ + " invoke ";
          const std::string inv_open2 = "<" + dsml_pfx_ + "invoke ";
          const std::string par_open1 = "<" + dsml_pfx_ + " parameter ";
          const std::string par_open2 = "<" + dsml_pfx_ + "parameter ";
          switch (dsml_phase_) {
            case DsmlPhase::InvokeWait: {
              size_t pc_len = 0;
              const size_t pc = find_any(rb_, {kCloseCalls1, kCloseCalls2, kCloseCalls3, kCloseCalls4}, pc_len);
              size_t pi = rb_.find(inv_open1);
              const size_t pi2 = rb_.find(inv_open2);
              if (pi2 != std::string::npos && (pi == std::string::npos || pi2 < pi)) pi = pi2;
              if (pi != std::string::npos && (pc == std::string::npos || pi < pc)) {
                if (!parallel_tools_ && n_tools_ >= 1) {
                  stopped_ = true;
                  rb_.clear();
                  reset_dsml_state();
                  return;
                }
                const size_t gt = rb_.find('>', pi);
                if (gt == std::string::npos) return;
                const std::string name = extract_xml_attr(std::string_view(rb_.data() + pi, gt - pi), "name");
                rb_.erase(0, gt + 1);
                if (name.empty()) continue;
                start_tool_call(name);
                emit_tool_arg_delta("{");
                dsml_phase_ = DsmlPhase::ParamWait;
                continue;
              }
              if (pc != std::string::npos) {
                rb_.erase(0, pc + pc_len);
                reset_dsml_state();
                think_tracker_.at_line_start = true;
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case DsmlPhase::ParamWait: {
              size_t pi_end_len = 0, pc_end_len = 0;
              const size_t pi_end = find_any(rb_, {kCloseInv1, kCloseInv2}, pi_end_len);
              const size_t pc_end = find_any(rb_, {kCloseCalls1, kCloseCalls2, kCloseCalls3, kCloseCalls4}, pc_end_len);
              size_t pp = rb_.find(par_open1);
              const size_t pp2 = rb_.find(par_open2);
              if (pp2 != std::string::npos && (pp == std::string::npos || pp2 < pp)) pp = pp2;
              if (pp != std::string::npos &&
                  (pi_end == std::string::npos || pp < pi_end) &&
                  (pc_end == std::string::npos || pp < pc_end)) {
                const size_t gt = rb_.find('>', pp);
                if (gt == std::string::npos) return;
                const std::string_view tag_sv(rb_.data() + pp, gt - pp);
                const std::string pname = extract_xml_attr(tag_sv, "name");
                const std::string pstr = extract_xml_attr(tag_sv, "string");
                rb_.erase(0, gt + 1);
                if (pname.empty()) continue;
                cur_param_name_ = pname;
                bool is_str = true;
                if (pstr == "false") {
                  is_str = false;
                } else if (pstr == "true") {
                  is_str = true;
                } else if (cur_props_ && cur_props_->contains(pname) && (*cur_props_)[pname].is_object()) {
                  const json& ps = (*cur_props_)[pname];
                  bool nullable = false;
                  const std::string ptype = schema_primary_type(ps, nullable);
                  if (ptype == "integer" || ptype == "number" || ptype == "boolean" ||
                      ptype == "object" || ptype == "array" || ptype == "null") {
                    is_str = false;
                  } else if (ptype.empty() && ps.contains("enum") && ps["enum"].is_array() && !ps["enum"].empty()) {
                    for (const auto& ev : ps["enum"]) {
                      if (!ev.is_string()) { is_str = false; break; }
                    }
                  }
                }
                std::string key_pfx = cur_param_idx_ > 0 ? "," : "";
                key_pfx += json(cur_param_name_).dump(-1, ' ', false, json::error_handler_t::replace);
                key_pfx += ":";
                ++cur_param_idx_;
                if (is_str) {
                  key_pfx += "\"";
                  emit_tool_arg_delta(key_pfx);
                  dsml_phase_ = DsmlPhase::ParamStringStream;
                } else {
                  emit_tool_arg_delta(key_pfx);
                  dsml_phase_ = DsmlPhase::ParamNonString;
                }
                continue;
              }
              if (pi_end != std::string::npos && (pc_end == std::string::npos || pi_end < pc_end)) {
                rb_.erase(0, pi_end + pi_end_len);
                emit_tool_arg_delta("}");
                finish_tool_call();
                dsml_emitted_any_ = true;
                dsml_phase_ = DsmlPhase::InvokeWait;
                continue;
              }
              if (pc_end != std::string::npos) {
                rb_.erase(0, pc_end + pc_end_len);
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_dsml_state();
                think_tracker_.at_line_start = true;
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case DsmlPhase::ParamStringStream: {
              size_t ve_len = 0;
              const size_t ve = find_any(rb_, {kClosePar1, kClosePar2}, ve_len);
              if (ve != std::string::npos) {
                emit_tool_arg_delta(json_escape_inner(std::string_view(rb_.data(), ve)));
                emit_tool_arg_delta("\"");
                rb_.erase(0, ve + ve_len);
                dsml_phase_ = DsmlPhase::ParamWait;
                continue;
              }
              const size_t hold = std::max(held_prefix(rb_, kClosePar1), held_prefix(rb_, kClosePar2));
              const size_t safe = rb_.size() - hold;
              if (safe > 0) {
                emit_tool_arg_delta(json_escape_inner(std::string_view(rb_.data(), safe)));
                rb_.erase(0, safe);
              }
              return;
            }
            case DsmlPhase::ParamNonString: {
              size_t ve_len = 0;
              const size_t ve = find_any(rb_, {kClosePar1, kClosePar2}, ve_len);
              if (ve == std::string::npos) return;
              std::string v = rb_.substr(0, ve);
              rb_.erase(0, ve + ve_len);
              emit_non_string_value(std::move(v));
              dsml_phase_ = DsmlPhase::ParamWait;
              continue;
            }
          }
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
                    rb_.erase(0, p_fend + 11);
                    tool_phase_ = ToolPhase::AfterFunc;
                    continue;
                  }
                  if (p_close != std::string::npos) {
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
                rb_.erase(0, pe + 1);
                cur_param_type_.clear();
                if (cur_props_ && cur_props_->contains(cur_param_name_) && (*cur_props_)[cur_param_name_].is_object()) {
                  bool nullable = false;
                  cur_param_type_ = schema_primary_type((*cur_props_)[cur_param_name_], nullable);
                }
                std::string key_pfx = cur_param_idx_ > 0 ? "," : "";
                key_pfx += json(cur_param_name_).dump(-1, ' ', false, json::error_handler_t::replace);
                key_pfx += ":";
                ++cur_param_idx_;
                cur_strip_leading_nl_ = true;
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
                rb_.erase(0, p_fend + 11);
                tool_phase_ = ToolPhase::AfterFunc;
                continue;
              }
              if (p_close != std::string::npos) {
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
                if (rb_[0] == '\n') rb_.erase(0, 1);
                cur_strip_leading_nl_ = false;
              }
              if (rb_.empty()) return;
              static const std::string close_p = "</parameter>";
              static const std::string nl_close_p = "\n</parameter>";
              const size_t ve = rb_.find(close_p);
              if (ve != std::string::npos) {
                std::string chunk = rb_.substr(0, ve);
                if (!chunk.empty() && chunk.back() == '\n') chunk.pop_back();
                emit_tool_arg_delta(json_escape_inner(chunk));
                emit_tool_arg_delta("\"");
                rb_.erase(0, ve + close_p.size());
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              const size_t hold = std::max(held_prefix(rb_, nl_close_p), held_prefix(rb_, close_p));
              const size_t safe = rb_.size() - hold;
              if (safe > 0) {
                emit_tool_arg_delta(json_escape_inner(std::string_view(rb_.data(), safe)));
                rb_.erase(0, safe);
              }
              return;
            }
            case ToolPhase::ParamNonString: {
              static const std::string close_p = "</parameter>";
              const size_t ve = rb_.find(close_p);
              if (ve == std::string::npos) return;
              std::string v = rb_.substr(0, ve);
              rb_.erase(0, ve + close_p.size());
              emit_non_string_value(std::move(v));
              tool_phase_ = ToolPhase::ParamWait;
              continue;
            }
            case ToolPhase::AfterFunc: {
              size_t k = 0;
              while (k < rb_.size() && (rb_[k] == ' ' || rb_[k] == '\t' || rb_[k] == '\n' || rb_[k] == '\r')) ++k;
              if (k > 0) rb_.erase(0, k);
              if (rb_.empty()) return;
              if (rb_.size() >= close_tc.size() && rb_.compare(0, close_tc.size(), close_tc) == 0) {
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
                    const std::string raw = trim_ws(std::string_view(rb_.data(), p_next));
                    emit_tool_arg_delta(raw.empty() ? "{}" : raw);
                    finish_tool_call();
                    if (!parallel_tools_ && n_tools_ >= 1) {
                      stopped_ = true;
                      rb_.clear();
                      reset_tool_state();
                      return;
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
          }
          return;
        }
      }
    }
  }

  State state_;
  bool tools_;
  bool parallel_tools_ = true;
  bool mistral_dialect_ = false;
  bool allow_mid_think_ = true;
  ThinkFenceTracker think_tracker_;
  std::vector<std::string> stops_;
  json defs_;
  std::string stop_pend_, rb_, think_ws_, matched_stop_;
  ToolPhase tool_phase_ = ToolPhase::Header;
  DsmlPhase dsml_phase_ = DsmlPhase::InvokeWait;
  std::string dsml_pfx_, dsml_open_tag_;
  bool dsml_emitted_any_ = false;
  bool tool_started_ = false;
  int cur_tc_idx_ = 0;
  ToolCall cur_tc_;
  const json* cur_props_ = nullptr;
  int cur_param_idx_ = 0;
  std::string cur_param_name_;
  std::string cur_param_type_;
  bool cur_strip_leading_nl_ = false;
  int m_json_depth_ = 0;
  bool m_json_started_ = false;
  bool m_json_in_str_ = false;
  bool m_json_esc_ = false;
  int n_tools_ = 0;
  bool stopped_ = false;
};

// ---- one request's sink + multi-choice streaming coordinator -------------------------------------------------------
struct ApiSink;

struct MultiStreamCoord {
  Scheduler* sched = nullptr;
  std::shared_ptr<EventQueue> q;
  bool chat = true;
  bool include_usage = false;
  std::string id, model;
  int64_t created = 0;
  // Lock ordering: emit_mu (serializes terminal SSE pushes, NEVER acquired inside cancel_all_siblings or EventQueue)
  // -> mu (protects coordinator state; NEVER held across EventQueue::push/close or Scheduler::cancel).
  std::mutex emit_mu;
  std::mutex mu;
  int remaining = 0;
  bool failed = false;
  bool cancelled = false;
  std::vector<uint64_t> child_rids;
  std::vector<std::weak_ptr<ApiSink>> child_sinks;
  std::vector<bool> prompt_group_counted;
  std::function<void(const std::vector<uint64_t>&)> on_all_done;
  int agg_prompt = 0;
  int agg_reused = 0;
  int agg_completion = 0;
  int agg_reasoning = 0;
  int agg_windows = 0;
  double agg_queue_ms = 0.0;
  double agg_ttft_ms = 0.0;
  double agg_total_ms = 0.0;
  int first_slot = -1;
  uint64_t first_rid = 0;
  std::string first_reuse;
  bool has_first = false;

  json aggregated_usage_json() const {
    json u = {{"prompt_tokens", agg_prompt},
              {"completion_tokens", agg_completion},
              {"total_tokens", agg_prompt + agg_completion},
              {"prompt_tokens_details", {{"cached_tokens", agg_reused}}},
              {"completion_tokens_details", {{"reasoning_tokens", agg_reasoning}}}};
    const double gen_s = (agg_total_ms - agg_ttft_ms) / 1000.0;
    u["vx"] = {{"request", first_rid},
               {"queue_ms", agg_queue_ms},
               {"ttft_ms", agg_ttft_ms},
               {"total_ms", agg_total_ms},
               {"windows", agg_windows},
               {"reuse", first_reuse},
               {"slot", first_slot},
               {"decode_tok_s", agg_completion > 1 && gen_s > 0 ? (agg_completion - 1) / gen_s : 0.0}};
    return u;
  }

  void cancel_all_siblings(uint64_t exclude_rid = 0);
};

struct ApiSink final : Sink {
  const Tokenizer& tok;
  StreamDecoder dec;
  Router router;
  bool chat, stream, include_usage;
  int choice_index = 0;
  int prompt_group = 0;
  int top_logprobs = -1;
  bool echo = false;
  std::string echo_text;
  std::vector<int32_t> echo_prompt_tokens;
  size_t stream_text_offset = 0;
  std::string id, model;
  int64_t created;
  std::shared_ptr<EventQueue> q;
  std::shared_ptr<MultiStreamCoord> coord;
  std::shared_ptr<std::atomic<int64_t>> reused_tokens_shared = std::make_shared<std::atomic<int64_t>>(0);
  std::atomic<bool> cancel_flag{false};
  std::atomic<uint64_t> req_id{0};
  // accumulated (non-streaming) and final state
  std::string content, reasoning;
  std::vector<ToolCall> calls;
  std::vector<TokenLogprob> gen_logprobs;
  std::vector<TokenLogprob> pending_stream_lp;
  struct StopLpEntry {
    TokenLogprob lp;
    size_t bytes = 0;
    bool emitted_any = false;
  };
  std::deque<StopLpEntry> stop_lp_q;
  std::deque<StopLpEntry> rb_hold_lp;
  std::vector<TokenLogprob> utf8_hold_lp;
  const TokenLogprob* cur_tok_lp = nullptr;
  bool cur_tok_pushed_to_stop = false;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Finish fin = Finish::None;
  Usage usage;
  std::string error;

  bool stop_lp_sync_active() const { return top_logprobs >= 0 && router.has_stops(); }
  void commit_lp(const TokenLogprob& lp) {
    if (stream) pending_stream_lp.push_back(lp);
    else gen_logprobs.push_back(lp);
  }
  void flush_held_non_stop_lps() {
    for (const auto& e : rb_hold_lp) {
      if (!e.emitted_any) commit_lp(e.lp);
    }
    rb_hold_lp.clear();
    for (const auto& lp : utf8_hold_lp) commit_lp(lp);
    utf8_hold_lp.clear();
  }
  void clear_held_stop_lps() {
    stop_lp_q.clear();
    rb_hold_lp.clear();
    utf8_hold_lp.clear();
  }

  ApiSink(const Tokenizer& t, Router r, bool is_chat, bool is_stream, bool usage_chunk, std::string rid, std::string mdl,
          int ch_idx = 0, int p_grp = 0, int top_lp = -1, bool do_echo = false, std::string echo_str = {},
          std::vector<int32_t> echo_toks = {}, std::shared_ptr<MultiStreamCoord> shared_coord = nullptr)
      : tok(t), dec(t), router(std::move(r)), chat(is_chat), stream(is_stream), include_usage(usage_chunk),
        choice_index(ch_idx), prompt_group(p_grp), top_logprobs(top_lp), echo(do_echo),
        echo_text(std::move(echo_str)), echo_prompt_tokens(std::move(echo_toks)),
        id(std::move(rid)), model(std::move(mdl)), created(unix_now()), coord(std::move(shared_coord)) {
    if (stream) {
      q = coord ? coord->q : std::make_shared<EventQueue>();
    }
    router.on_text = [this](Part p, const std::string& s) { on_text(p, s); };
    if (stream) {
      router.on_tool_start = [this](int idx, const std::string& tid, const std::string& name) { on_tool_start(idx, tid, name); };
      router.on_tool_arg = [this](int idx, const std::string& arg_delta) { on_tool_arg(idx, arg_delta); };
    }
    router.on_tool = [this](const ToolCall& tc) { on_tool(tc); };
    if (stop_lp_sync_active()) {
      router.on_stop_append = [this](size_t n_bytes) {
        size_t avail = n_bytes;
        while (avail > 0 && !rb_hold_lp.empty()) {
          auto& front = rb_hold_lp.front();
          if (front.bytes <= avail) {
            avail -= front.bytes;
            stop_lp_q.push_back(StopLpEntry{std::move(front.lp), front.bytes, front.emitted_any});
            rb_hold_lp.pop_front();
          } else {
            const bool was_emitted = front.emitted_any;
            front.bytes -= avail;
            front.emitted_any = true;
            stop_lp_q.push_back(StopLpEntry{front.lp, avail, was_emitted});
            avail = 0;
          }
        }
        while (!rb_hold_lp.empty() && rb_hold_lp.front().bytes == 0) {
          stop_lp_q.push_back(StopLpEntry{std::move(rb_hold_lp.front().lp), 0, rb_hold_lp.front().emitted_any});
          rb_hold_lp.pop_front();
        }
        for (auto& u : utf8_hold_lp) {
          stop_lp_q.push_back(StopLpEntry{std::move(u), 0, false});
        }
        utf8_hold_lp.clear();
        if (cur_tok_lp && avail > 0) {
          if (!cur_tok_pushed_to_stop) {
            stop_lp_q.push_back(StopLpEntry{*cur_tok_lp, avail, false});
            cur_tok_pushed_to_stop = true;
          } else if (!stop_lp_q.empty()) {
            stop_lp_q.back().bytes += avail;
          } else {
            // Token was already committed earlier in this feed() (e.g., Reasoning followed by Content in one token);
            // track its stop-pending content bytes so on_stop_emit stays aligned without double-committing lp.
            stop_lp_q.push_back(StopLpEntry{*cur_tok_lp, avail, true});
          }
        }
      };
      router.on_stop_emit = [this](size_t emit_n) {
        size_t rem = emit_n;
        while (rem > 0 && !stop_lp_q.empty()) {
          auto& front = stop_lp_q.front();
          if (!front.emitted_any) {
            front.emitted_any = true;
            commit_lp(front.lp);
          }
          if (front.bytes <= rem) {
            rem -= front.bytes;
            stop_lp_q.pop_front();
          } else {
            front.bytes -= rem;
            rem = 0;
          }
        }
      };
      router.on_stop_discard = [this]() { clear_held_stop_lps(); };
    }
    if (stream && chat) {
      push_delta(json{{"role", "assistant"}, {"content", ""}}, nullptr);
    } else if (stream && !chat && echo && !echo_text.empty()) {
      json echo_lp = nullptr;
      if (top_logprobs >= 0) {
        echo_lp = format_completion_logprobs(tok, {}, true, echo_prompt_tokens, 0, &stream_text_offset);
      } else {
        stream_text_offset = echo_text.size();
      }
      push_delta(json(echo_text), nullptr, {}, std::move(echo_lp));
    }
  }

  json chunk_base() const {
    return json{{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", model}};
  }
  json take_pending_stream_logprobs() {
    if (top_logprobs < 0 || pending_stream_lp.empty()) return json(nullptr);
    std::vector<TokenLogprob> batch;
    batch.swap(pending_stream_lp);
    if (chat) {
      json arr = json::array();
      for (const auto& lp : batch) arr.push_back(format_chat_token_logprob(tok, lp));
      return json{{"content", std::move(arr)}};
    }
    return format_completion_logprobs(tok, batch, false, {}, stream_text_offset, &stream_text_offset);
  }
  std::string build_delta_payload(const json& delta, const json& finish, const std::string& stop_seq = {},
                                  json explicit_lp = json(nullptr)) {
    json c = chunk_base();
    json lp_field = !explicit_lp.is_null() ? std::move(explicit_lp) : take_pending_stream_logprobs();
    if (chat) {
      json ch = {{"index", choice_index}, {"delta", delta}, {"logprobs", std::move(lp_field)}, {"finish_reason", finish}};
      if (!stop_seq.empty() && !finish.is_null()) ch["stop_sequence"] = stop_seq;
      c["choices"] = json::array({std::move(ch)});
    } else {
      json ch = {{"index", choice_index}, {"text", delta.is_string() ? delta : json("")}, {"logprobs", std::move(lp_field)}, {"finish_reason", finish}};
      if (!stop_seq.empty() && !finish.is_null()) ch["stop_sequence"] = stop_seq;
      c["choices"] = json::array({std::move(ch)});
    }
    return c.dump(-1, ' ', false, json::error_handler_t::replace);
  }
  void push_delta(const json& delta, const json& finish, const std::string& stop_seq = {},
                  json explicit_lp = json(nullptr)) {
    q->push(build_delta_payload(delta, finish, stop_seq, std::move(explicit_lp)));
  }
  void on_text(Part p, const std::string& s) {
    if (p == Part::Reasoning && stop_lp_sync_active()) {
      flush_held_non_stop_lps();
      if (cur_tok_lp && !cur_tok_pushed_to_stop) {
        commit_lp(*cur_tok_lp);
        cur_tok_pushed_to_stop = true;
      }
    }
    if (stream) {
      if (!chat) push_delta(json(s), nullptr);
      else push_delta(json{{p == Part::Reasoning ? "reasoning_content" : "content", s}}, nullptr);
    } else {
      (p == Part::Reasoning ? reasoning : content) += s;
    }
  }
  void on_tool_start(int idx, const std::string& tid, const std::string& name) {
    if (stop_lp_sync_active()) {
      flush_held_non_stop_lps();
      if (cur_tok_lp && !cur_tok_pushed_to_stop) {
        commit_lp(*cur_tok_lp);
        cur_tok_pushed_to_stop = true;
      }
    }
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"id", tid},
                                                {"type", "function"},
                                                {"function", {{"name", name}, {"arguments", ""}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool_arg(int idx, const std::string& arg_delta) {
    if (arg_delta.empty()) return;
    if (stop_lp_sync_active()) {
      flush_held_non_stop_lps();
      if (cur_tok_lp && !cur_tok_pushed_to_stop) {
        commit_lp(*cur_tok_lp);
        cur_tok_pushed_to_stop = true;
      }
    }
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"function", {{"arguments", arg_delta}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool(const ToolCall& tc) {
    calls.push_back(tc);
  }

  void on_admit(int prompt_tokens, int reused_tokens) override {
    (void)prompt_tokens;
    if (reused_tokens_shared) {
      reused_tokens_shared->store(static_cast<int64_t>(reused_tokens), std::memory_order_release);
    }
  }
  bool on_tokens(const int32_t* t, size_t n) override {
    for (size_t i = 0; i < n; ++i) {
      const std::string chunk = dec.push(t[i]);
      if (!chunk.empty() && !router.feed(chunk)) return false;
    }
    return !router.stopped();
  }
  bool on_tokens_ex(const int32_t* t, const TokenLogprob* lp, size_t n) override {
    if (!lp || top_logprobs < 0) return on_tokens(t, n);
    if (!stop_lp_sync_active()) {
      for (size_t i = 0; i < n; ++i) {
        commit_lp(lp[i]);
        const std::string chunk = dec.push(t[i]);
        if (!chunk.empty() && !router.feed(chunk)) return false;
      }
      return !router.stopped();
    }
    for (size_t i = 0; i < n; ++i) {
      cur_tok_lp = &lp[i];
      cur_tok_pushed_to_stop = false;
      const std::string chunk = dec.push(t[i]);
      if (chunk.empty()) {
        utf8_hold_lp.push_back(lp[i]);
        cur_tok_lp = nullptr;
        continue;
      }
      const bool cont = router.feed(chunk);
      cur_tok_lp = nullptr;
      if (!cont || router.stopped()) {
        clear_held_stop_lps();
        return false;
      }
      // Track only the exact content-candidate bytes actually held inside Router (not stripped tags or
      // leading whitespace dropped by ContentStart / tool delimiters) so stop_lp_q stays byte-aligned.
      // Use cur_tok_pushed_to_stop (whether lp[i] itself entered stop_lp_q or was already committed) so a
      // token whose feed() only flushed older rb_hold_lp entries still records emitted_any=false.
      const size_t held_after = router.content_buffered_bytes();
      size_t held_tracked = 0;
      for (const auto& e : rb_hold_lp) held_tracked += e.bytes;
      if (held_after == 0) {
        if (!cur_tok_pushed_to_stop) {
          flush_held_non_stop_lps();
          commit_lp(lp[i]);
        } else if (!rb_hold_lp.empty()) {
          flush_held_non_stop_lps();
        }
      } else if (held_after > held_tracked) {
        const size_t cur_held = held_after - held_tracked;
        if (!cur_tok_pushed_to_stop) {
          for (auto& u : utf8_hold_lp) {
            rb_hold_lp.push_back(StopLpEntry{std::move(u), 0, false});
          }
          utf8_hold_lp.clear();
          rb_hold_lp.push_back(StopLpEntry{lp[i], cur_held, false});
        } else {
          rb_hold_lp.push_back(StopLpEntry{lp[i], cur_held, true});
        }
      } else if (held_after < held_tracked) {
        size_t drop = held_tracked - held_after;
        while (drop > 0 && !rb_hold_lp.empty()) {
          auto& front = rb_hold_lp.front();
          if (front.bytes <= drop) {
            if (!front.emitted_any) commit_lp(front.lp);
            drop -= front.bytes;
            rb_hold_lp.pop_front();
          } else {
            if (!front.emitted_any) {
              commit_lp(front.lp);
              front.emitted_any = true;
            }
            front.bytes -= drop;
            drop = 0;
          }
        }
        if (!cur_tok_pushed_to_stop) {
          commit_lp(lp[i]);
        }
      } else if (!cur_tok_pushed_to_stop) {
        commit_lp(lp[i]);
      }
    }
    return !router.stopped();
  }
  bool cancelled() const override { return cancel_flag.load(std::memory_order_acquire) || (q && q->gone()); }
  bool supports_async_delivery() const override { return !router.has_stops() && router.allows_parallel_tools(); }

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
  json build_choice_json() const {
    const std::string stop_seq = (fin == Finish::Stop && router.stopped()) ? router.matched_stop() : std::string();
    json lp_json = nullptr;
    if (top_logprobs >= 0) {
      if (chat) {
        json arr = json::array();
        for (const auto& lp : gen_logprobs) arr.push_back(format_chat_token_logprob(tok, lp));
        lp_json = json{{"content", std::move(arr)}};
      } else {
        lp_json = format_completion_logprobs(tok, gen_logprobs, echo, echo_prompt_tokens, 0);
      }
    }
    if (chat) {
      json msg = {{"role", "assistant"}, {"content", calls.empty() || !content.empty() ? json(content) : json(nullptr)}};
      if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
      if (!calls.empty()) {
        json tcs = json::array();
        for (const auto& c : calls) tcs.push_back({{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.args}}}});
        msg["tool_calls"] = tcs;
      }
      json ch = {{"index", choice_index}, {"message", std::move(msg)}, {"logprobs", std::move(lp_json)}, {"finish_reason", finish_reason()}};
      if (!stop_seq.empty()) ch["stop_sequence"] = stop_seq;
      return ch;
    }
    const std::string full_text = echo ? (echo_text + content) : content;
    json ch = {{"index", choice_index}, {"text", full_text}, {"logprobs", std::move(lp_json)}, {"finish_reason", finish_reason()}};
    if (!stop_seq.empty()) ch["stop_sequence"] = stop_seq;
    return ch;
  }

  void on_done(Finish f, const Usage& u, const std::string& err) override {
    if (f != Finish::Cancel && f != Finish::Error) {
      try {
        cur_tok_lp = nullptr;
        cur_tok_pushed_to_stop = false;
        if (!router.stopped()) {
          const std::string tail = dec.flush();
          if (!tail.empty()) (void)router.feed(tail);
        }
        router.flush(f == Finish::Length || f == Finish::ContextFull);
        if (stop_lp_sync_active()) {
          if (router.stopped()) clear_held_stop_lps();
          else flush_held_non_stop_lps();
        }
      } catch (...) {
      }
    } else if (stop_lp_sync_active()) {
      clear_held_stop_lps();
    }
    bool notify_coord = false;
    std::vector<std::string> solo_events;
    bool solo_close = false;
    {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      error = err;
      if (stream) {
        if (coord) {
          notify_coord = true;
        } else {
          if (f == Finish::Error) {
            const int st_code = (u.error_status > 0) ? u.error_status : 500;
            const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
            std::string pub_err = err;
            if (st_code == 500) {
              std::fprintf(stderr, "api: stream internal error: %s\n", err.c_str());
              pub_err = "internal server error";
            }
            solo_events.push_back(json{{"error", {{"message", pub_err}, {"type", etype}, {"param", nullptr}, {"code", nullptr}}}}.dump(-1, ' ', false, json::error_handler_t::replace));
          } else if (f != Finish::Cancel) {
            const std::string stop_seq = (f == Finish::Stop && router.stopped()) ? router.matched_stop() : std::string();
            solo_events.push_back(build_delta_payload(chat ? json::object() : json(""), finish_reason(), stop_seq));
            if (include_usage) {
              json c = chunk_base();
              c["choices"] = json::array();
              c["usage"] = usage_json();
              solo_events.push_back(c.dump(-1, ' ', false, json::error_handler_t::replace));
            }
          }
          solo_events.emplace_back("[DONE]");
          solo_close = true;
        }
      }
      done = true;
    }
    cv.notify_all();
    if (solo_close && q) {
      if (f == Finish::Cancel) q->mark_cancelled();
      for (auto& ev : solo_events) q->push(std::move(ev));
      q->close();
    }
    if (notify_coord && coord) {
      const uint64_t my_rid = u.request_id ? u.request_id : req_id.load(std::memory_order_relaxed);
      bool cancel_siblings = false;
      bool emit_final_done = false;
      std::string err_payload;
      std::string choice_final_payload;
      std::string usage_payload;
      std::function<void(const std::vector<uint64_t>&)> all_done_cb;
      std::vector<uint64_t> all_rids;
      // Hold ONLY coord->emit_mu across EventQueue::push/close so terminal chunks, usage, and [DONE]
      // stay strictly ordered while never holding coord->mu during push() (which may invoke cancel_cb_).
      {
        std::lock_guard elk(coord->emit_mu);
        {
          std::lock_guard clk(coord->mu);
          if (f == Finish::Error) {
            if (!coord->failed) {
              coord->failed = true;
              const int st_code = (u.error_status > 0) ? u.error_status : 500;
              const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
              std::string pub_err = err;
              if (st_code == 500) {
                std::fprintf(stderr, "api: stream internal error: %s\n", err.c_str());
                pub_err = "internal server error";
              }
              err_payload = json{{"error", {{"message", pub_err}, {"type", etype}, {"param", nullptr}, {"code", nullptr}}}}.dump(-1, ' ', false, json::error_handler_t::replace);
              cancel_siblings = true;
            }
          } else if (f == Finish::Cancel) {
            if (!coord->cancelled) {
              coord->cancelled = true;
              cancel_siblings = true;
            }
          } else if (!coord->failed && !coord->cancelled) {
            const std::string stop_seq = (f == Finish::Stop && router.stopped()) ? router.matched_stop() : std::string();
            choice_final_payload = build_delta_payload(chat ? json::object() : json(""), finish_reason(), stop_seq);
            if (prompt_group >= 0 && static_cast<size_t>(prompt_group) < coord->prompt_group_counted.size()) {
              if (!coord->prompt_group_counted[static_cast<size_t>(prompt_group)]) {
                coord->prompt_group_counted[static_cast<size_t>(prompt_group)] = true;
                coord->agg_prompt += u.prompt;
                coord->agg_reused += u.reused;
              }
            } else {
              coord->agg_prompt += u.prompt;
              coord->agg_reused += u.reused;
            }
            coord->agg_completion += u.completion;
            coord->agg_reasoning += u.reasoning;
            coord->agg_windows += u.windows;
            coord->agg_total_ms = std::max(coord->agg_total_ms, u.total_ms);
            if (!coord->has_first) {
              coord->has_first = true;
              coord->agg_queue_ms = u.queue_ms;
              coord->agg_ttft_ms = u.ttft_ms;
              coord->first_slot = u.slot;
              coord->first_rid = my_rid;
              coord->first_reuse = u.reuse_kind;
            } else if (u.ttft_ms > 0.0 && (coord->agg_ttft_ms <= 0.0 || u.ttft_ms < coord->agg_ttft_ms)) {
              coord->agg_ttft_ms = u.ttft_ms;
            }
          }
          if (coord->remaining > 0) --coord->remaining;
          if (coord->remaining == 0) {
            emit_final_done = true;
            if (!coord->failed && !coord->cancelled && !q->gone() && coord->include_usage && f != Finish::Cancel) {
              json c = {{"id", coord->id},
                        {"object", coord->chat ? "chat.completion.chunk" : "text_completion"},
                        {"created", coord->created},
                        {"model", coord->model},
                        {"choices", json::array()},
                        {"usage", coord->aggregated_usage_json()}};
              usage_payload = c.dump(-1, ' ', false, json::error_handler_t::replace);
            }
            if (coord->on_all_done) {
              all_done_cb = std::move(coord->on_all_done);
              all_rids = coord->child_rids;
            }
          }
        }
        if (f == Finish::Cancel) q->mark_cancelled();
        if (!err_payload.empty()) q->push(std::move(err_payload));
        if (!choice_final_payload.empty()) q->push(std::move(choice_final_payload));
        if (!usage_payload.empty()) q->push(std::move(usage_payload));
        if (emit_final_done) {
          q->push("[DONE]");
          q->close();
        }
      }
      if (cancel_siblings) coord->cancel_all_siblings(my_rid);
      if (all_done_cb) {
        try {
          all_done_cb(all_rids);
        } catch (...) {
        }
      }
    }
  }

  HttpReply format_error_reply() const {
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
    return error_reply(status, error, etype);
  }

  HttpReply wait_reply(Scheduler& sched, const std::function<bool()>& is_closed) {
    std::unique_lock lk(mu);
    bool cancel_sent = false;
    while (!done) {
      if (cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return done; })) break;
      if (!done && !cancel_sent && is_closed && is_closed()) {
        cancel_flag.store(true, std::memory_order_release);
        cancel_sent = true;
        const uint64_t rid = req_id.load(std::memory_order_relaxed);
        lk.unlock();
        if (rid != 0) sched.cancel(rid);
        lk.lock();
      }
    }
    if (fin == Finish::Cancel || fin == Finish::Error) return format_error_reply();
    json r = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", model}};
    r["choices"] = json::array({build_choice_json()});
    r["usage"] = usage_json();
    return HttpReply{200, "application/json", r.dump(-1, ' ', false, json::error_handler_t::replace)};
  }
};

void MultiStreamCoord::cancel_all_siblings(uint64_t exclude_rid) {
  std::vector<uint64_t> rids;
  {
    std::lock_guard lk(mu);
    cancelled = true;
    for (auto& ws : child_sinks) {
      if (auto sp = ws.lock()) sp->cancel_flag.store(true, std::memory_order_release);
    }
    rids = child_rids;
  }
  if (!sched) return;
  for (uint64_t rid : rids) {
    if (rid != 0 && rid != exclude_rid) sched->cancel(rid);
  }
}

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
  std::string extra_special;

  std::string escape_str(std::string_view sv, bool preserve_think_tags = false,
                         std::string_view open_think = {}, std::string_view close_think = {}) {
    auto spans = tok.find_special_spans(sv);
    if (!extra_special.empty()) {
      size_t p = 0;
      while ((p = sv.find(extra_special, p)) != std::string_view::npos) {
        const size_t q = p + extra_special.size();
        bool overlaps = false;
        for (const auto& [a, b] : spans) {
          if (p < b && q > a) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) spans.emplace_back(p, q);
        p = q;
      }
      if (spans.size() > 1) std::sort(spans.begin(), spans.end());
    }
    if (spans.empty()) return std::string(sv);
    const bool keep_think =
        preserve_think_tags && !close_think.empty() && sv.find(close_think) != std::string_view::npos;
    std::string out;
    out.reserve(sv.size() + spans.size() * (prefix.size() + 6));
    size_t pos = 0;
    for (const auto& [a, b] : spans) {
      const std::string_view sp = sv.substr(a, b - a);
      if (keep_think && (sp == close_think || (!open_think.empty() && sp == open_think))) {
        continue;
      }
      out.append(sv.substr(pos, a - pos));
      const size_t idx = orig.size();
      orig.emplace_back(sp);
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

struct ActiveGroupRegistry {
  std::mutex mu;
  std::unordered_map<uint64_t, std::weak_ptr<MultiStreamCoord>> by_rid;

  void register_rid(uint64_t rid, const std::shared_ptr<MultiStreamCoord>& grp) {
    if (rid == 0 || !grp) return;
    std::lock_guard lk(mu);
    by_rid[rid] = grp;
  }

  void unregister_rids(const std::vector<uint64_t>& rids) {
    if (rids.empty()) return;
    std::lock_guard lk(mu);
    for (uint64_t rid : rids) by_rid.erase(rid);
  }

  std::shared_ptr<MultiStreamCoord> find(uint64_t rid) {
    std::lock_guard lk(mu);
    auto it = by_rid.find(rid);
    if (it == by_rid.end()) return nullptr;
    auto sp = it->second.lock();
    if (!sp) by_rid.erase(it);
    return sp;
  }
};

HttpReply pick_multi_error_reply(const std::vector<std::shared_ptr<ApiSink>>& sinks,
                                 const std::shared_ptr<ApiSink>& first_err = nullptr) {
  // Always prefer a real Finish::Error (e.g. 503 queue_full) over a sibling Finish::Cancel triggered internally.
  if (first_err) {
    std::lock_guard lk(first_err->mu);
    if (first_err->fin == Finish::Error) return first_err->format_error_reply();
  }
  for (const auto& sp : sinks) {
    std::lock_guard lk(sp->mu);
    if (sp->fin == Finish::Error) return sp->format_error_reply();
  }
  for (const auto& sp : sinks) {
    std::lock_guard lk(sp->mu);
    if (sp->fin == Finish::Cancel && sp->usage.error_status >= 400) return sp->format_error_reply();
  }
  for (const auto& sp : sinks) {
    std::lock_guard lk(sp->mu);
    if (sp->fin == Finish::Cancel) return sp->format_error_reply();
  }
  return error_reply(500, "internal server error", "server_error");
}

}  // namespace

struct Api::Impl {
  Scheduler& s;
  const Tokenizer& tok;
  const ChatTemplate* tmpl;
  std::shared_ptr<const VocabTrie> trie;
  ApiConfig c;
  int32_t think_start = -1;
  int32_t think_end = -1;
  bool mistral_dialect = false;
  std::shared_ptr<const std::vector<uint8_t>> ws_tokens;
  std::shared_ptr<const ThinkVocabInfo> think_vocab;
  std::shared_ptr<ActiveGroupRegistry> active_groups = std::make_shared<ActiveGroupRegistry>();
  std::shared_ptr<ResponseStore> resp_store;

  void cancel_request(uint64_t id) {
    if (auto grp = active_groups->find(id)) {
      grp->cancel_all_siblings(0);
      return;
    }
    s.cancel(id);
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
      : s(sc), tok(t), tmpl(tp), trie(std::move(tr)), c(cfg),
        resp_store(cfg.response_store ? cfg.response_store : make_response_store()) {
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
    mistral_dialect = (m_think_s >= 0 || m_tool >= 0) && q_think_s < 0 && q_tool < 0;
    think_start = (q_think_s >= 0) ? q_think_s : m_think_s;
    think_end = (q_think_e >= 0) ? q_think_e : m_think_e;
    auto ws = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(std::max<int32_t>(0, nv)), 0);
    auto tv = std::make_shared<ThinkVocabInfo>();
    const size_t n_toks = static_cast<size_t>(std::max<int32_t>(0, nv));
    tv->kind.assign(n_toks, ThinkVocabInfo::kSpecial);
    tv->off.resize(n_toks + 1, 0u);
    tv->blob.reserve(n_toks * 6u);
    for (int32_t id = 0; id < nv; ++id) {
      const size_t idx = static_cast<size_t>(id);
      tv->off[idx] = static_cast<uint32_t>(tv->blob.size());
      if (tok.type(id) == kTokUnused) continue;
      const std::string bytes = tok.token_bytes(id);
      if (!bytes.empty()) tv->blob.append(bytes);
      if (tok.is_special(id) || bytes.empty()) {
        tv->kind[idx] = ThinkVocabInfo::kSpecial;
        continue;
      }
      bool all_ws = true;
      bool all_horiz_ws = true;
      bool has_fence_or_nl = false;
      for (unsigned char ch : bytes) {
        if (ch == '`' || ch == '\n' || ch == '\r') has_fence_or_nl = true;
        if (ch != ' ' && ch != '\t') all_horiz_ws = false;
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') all_ws = false;
      }
      if (all_ws) (*ws)[idx] = 1;
      if (has_fence_or_nl) {
        tv->kind[idx] = ThinkVocabInfo::kExactBytes;
      } else if (all_horiz_ws) {
        tv->kind[idx] = ThinkVocabInfo::kHorizWs;
      } else {
        tv->kind[idx] = ThinkVocabInfo::kNormal;
      }
    }
    tv->off[n_toks] = static_cast<uint32_t>(tv->blob.size());
    ws_tokens = std::move(ws);
    think_vocab = std::move(tv);
  }

  // the common sampling and scheduling fields of both endpoints
  void common(const json& j, GenRequest& g, int default_max, bool is_chat,
              bool* out_explicit_pos_relax = nullptr, int* out_n = nullptr,
              bool* out_has_explicit_seed = nullptr) const {
    const int n_req = num_int(j, "n", 1);
    if (n_req < 1 || n_req > 16)
      throw ApiError(400, "n must be an integer in [1, 16]", "invalid_request_error", "n");
    if (out_n) *out_n = n_req;
    g.top_logprobs = -1;
    if (is_chat) {
      bool want_lp = false;
      if (j.contains("logprobs") && !j["logprobs"].is_null()) {
        if (!j["logprobs"].is_boolean())
          throw ApiError(400, "logprobs must be a boolean", "invalid_request_error", "logprobs");
        want_lp = j["logprobs"].get<bool>();
      }
      int tlp = -1;
      if (j.contains("top_logprobs") && !j["top_logprobs"].is_null()) {
        tlp = num_int(j, "top_logprobs", 0);
        if (tlp < 0 || tlp > 20)
          throw ApiError(400, "top_logprobs must be an integer in [0, 20]", "invalid_request_error", "top_logprobs");
        if (!want_lp)
          throw ApiError(400, "top_logprobs requires logprobs: true", "invalid_request_error", "top_logprobs");
      }
      if (want_lp) g.top_logprobs = (tlp >= 0) ? tlp : 0;
    } else {
      if (j.contains("logprobs") && !j["logprobs"].is_null()) {
        if (!j["logprobs"].is_number_integer())
          throw ApiError(400, "logprobs must be an integer in [0, 5] or null", "invalid_request_error", "logprobs");
        const int v = num_int(j, "logprobs", 0);
        if (v < 0 || v > 5)
          throw ApiError(400, "logprobs must be an integer in [0, 5]", "invalid_request_error", "logprobs");
        g.top_logprobs = v;
      }
      if (j.contains("top_logprobs") && !j["top_logprobs"].is_null()) {
        throw ApiError(400, "top_logprobs is only supported on /v1/chat/completions; use integer logprobs (0..5) on /v1/completions",
                       "invalid_request_error", "top_logprobs");
      }
    }
    if (g.top_logprobs >= 0 && !s.backend().info().logprobs) {
      throw ApiError(400, "logprobs is not supported by this backend", "invalid_request_error", "logprobs");
    }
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
    sc.presence_penalty = num_float(j, "presence_penalty", 0.f);
    sc.frequency_penalty = num_float(j, "frequency_penalty", 0.f);
    sc.repeat_penalty = (j.contains("repetition_penalty") && !j["repetition_penalty"].is_null())
                            ? num_float(j, "repetition_penalty", c.repeat_penalty)
                            : num_float(j, "repeat_penalty", c.repeat_penalty);
    sc.penalty_last_n = (j.contains("penalty_last_n") && !j["penalty_last_n"].is_null())
                            ? num_int(j, "penalty_last_n", sc.penalty_last_n)
                            : num_int(j, "repeat_last_n", sc.penalty_last_n);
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

    bool has_explicit_seed = false;
    if (!j.contains("seed") || j["seed"].is_null()) {
      g.seed = random_seed();
    } else if (j["seed"].is_number_unsigned()) {
      g.seed = j["seed"].get<uint64_t>();
      has_explicit_seed = true;
    } else if (j["seed"].is_number_integer()) {
      const int64_t sv = j["seed"].get<int64_t>();
      if (sv == -1) g.seed = random_seed();
      else if (sv < -1) throw ApiError(400, "seed must be >= 0 or -1", "invalid_request_error", "seed");
      else {
        g.seed = static_cast<uint64_t>(sv);
        has_explicit_seed = true;
      }
    } else {
      throw ApiError(400, "seed must be an integer", "invalid_request_error", "seed");
    }
    if (out_has_explicit_seed) *out_has_explicit_seed = has_explicit_seed;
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
    const float req_relax = has_req_relax ? num_float(j, relax_key, c.relax_r) : c.relax_r;
    const float req_relax_prose = has_req_relax_prose
                                      ? num_float(j, relax_prose_key, c.relax_r_prose)
                                      : ((has_req_relax && req_relax == 0.f) ? 0.f : c.relax_r_prose);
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
    const int effective_think_budget =
        (think_budget >= 0) ? think_budget : s.config().max_think_tokens;
    if (effective_think_budget > 0 && think_end < 0) {
      throw ApiError(400, "reasoning_budget_tokens requires a model vocabulary with a single closing thinking token",
                     "invalid_request_error", "reasoning_budget_tokens");
    }
    g.max_think_tokens = think_budget;
  }

  enum class GrammarThinkMode : uint8_t {
    Eager = 0,
    LazyOnThinkEnd,
    LiteralUntilThinkEnd,
    OptionalThinkPrefix,
  };

  std::shared_ptr<const spec::Grammar> grammar(const std::string& gbnf, const std::string& root,
                                               GrammarThinkMode think_mode,
                                               bool allow_leading_ws = true,
                                               const char* param = "response_format") const {
    GrammarSpec gs;
    const std::string ws_opt = "([ \\t\\n] ([ \\t\\n] ([ \\t\\n])?)?)?";
    if (think_mode == GrammarThinkMode::LiteralUntilThinkEnd) {
      std::string th_rules;
      if (mistral_dialect) {
        th_rules = R"(vxth-end ::= [^[] vxth-end | "[" vxth-lb
vxth-lb ::= "[" vxth-lb | "/" vxth-s | [^/[] vxth-end
vxth-s ::= "[" vxth-lb | "T" vxth-t | [^T[] vxth-end
vxth-t ::= "[" vxth-lb | "H" vxth-h | [^H[] vxth-end
vxth-h ::= "[" vxth-lb | "I" vxth-i | [^I[] vxth-end
vxth-i ::= "[" vxth-lb | "N" vxth-n | [^N[] vxth-end
vxth-n ::= "[" vxth-lb | "K" vxth-k | [^K[] vxth-end
vxth-k ::= "]" | "[" vxth-lb | [^\x5D\x5B] vxth-end
)";
      } else {
        th_rules = R"(vxth-end ::= [^<] vxth-end | "<" vxth-lt
vxth-lt ::= "<" vxth-lt | "/" vxth-s | [^/<] vxth-end
vxth-s ::= "<" vxth-lt | "t" vxth-t | [^t<] vxth-end
vxth-t ::= "<" vxth-lt | "h" vxth-h | [^h<] vxth-end
vxth-h ::= "<" vxth-lt | "i" vxth-i | [^i<] vxth-end
vxth-i ::= "<" vxth-lt | "n" vxth-n | [^n<] vxth-end
vxth-n ::= "<" vxth-lt | "k" vxth-k | [^k<] vxth-end
vxth-k ::= ">" | "<" vxth-lt | [^><] vxth-end
)";
      }
      gs.gbnf = gbnf + "\n" + th_rules + "vxroot ::= vxth-end " + (allow_leading_ws ? (ws_opt + " ") : std::string()) +
                root + "\n";
      gs.root = "vxroot";
      gs.trigger = -1;
    } else if (think_mode == GrammarThinkMode::OptionalThinkPrefix && think_start >= 0 && think_end >= 0) {
      const std::string th_opt = std::format("vxth-opt ::= (<[{}]> (!<[{}]>)* <[{}]> {})?\n",
                                             think_start, think_end, think_end, ws_opt);
      gs.gbnf = gbnf + "\n" + th_opt + "vxroot ::= " + (allow_leading_ws ? (ws_opt + " ") : std::string()) +
                "vxth-opt " + root + "\n";
      gs.root = "vxroot";
      gs.trigger = -1;
    } else {
      if (allow_leading_ws) {
        gs.gbnf = gbnf + "\nvxroot ::= " + ws_opt + " " + root + "\n";
        gs.root = "vxroot";
      } else {
        gs.gbnf = gbnf;
        gs.root = root;
      }
      gs.trigger = (think_mode == GrammarThinkMode::LazyOnThinkEnd) ? think_end : -1;
    }
    gs.end_tokens = s.backend().info().eos;
    try {
      return make_grammar(gs, trie);
    } catch (const RequestError&) {
      throw;
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("grammar: ") + e.what(), "invalid_request_error", param);
    }
  }

  // The Qwen3.8/Qwen4 template's call form as a grammar: per declared function its own parameter names (required
  // parameters enforced in schema order, optional parameters freely allowed) and values typed by its JSON schema
  // (integer / number / boolean / string enum exact; other strings and objects as multi-line free text allowing
  // HTML/JSX/XML/C++ '<' lines and excluding only the exact '</parameter>' closing tag line).
  std::string tool_gbnf(const json& tools, const std::string& only, bool parallel) const {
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
      g += parallel ? "root ::= vxcall (vxws vxcall)*\n" : "root ::= vxcall\n";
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
    const bool is_dsml = tmpl && (tmpl->source().find("\xEF\xBD\x9C" "DSML\xEF\xBD\x9C") != std::string::npos ||
                                  (tmpl->source().find("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") != std::string::npos &&
                                   tmpl->source().find("<tool_call>") == std::string::npos));
    bool dsml_func_calls = false;
    std::string dsml_sep = " ";
    if (is_dsml && tmpl) {
      bool detected_from_probe = false;
      try {
        const json probe_msgs = json::array({json{{"role", "user"}, {"content", "x"}}});
        const json probe_tools = json::array({json{
            {"type", "function"},
            {"function",
             {{"name", "f"},
              {"description", "d"},
              {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}});
        const std::string probed = tmpl->render(probe_msgs, probe_tools, true, json::object());
        if (probed.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>") != std::string::npos) {
          dsml_func_calls = false;
          dsml_sep = " ";
          detected_from_probe = true;
        } else if (probed.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>") != std::string::npos) {
          dsml_func_calls = false;
          dsml_sep = "";
          detected_from_probe = true;
        } else if (probed.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>") != std::string::npos) {
          dsml_func_calls = true;
          dsml_sep = " ";
          detected_from_probe = true;
        } else if (probed.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>") != std::string::npos) {
          dsml_func_calls = true;
          dsml_sep = "";
          detected_from_probe = true;
        }
      } catch (...) {
      }
      if (!detected_from_probe) {
        const std::string& src = tmpl->source();
        const bool has_fc = src.find("function_calls") != std::string::npos;
        const bool has_spaced_calls =
            src.find("\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls") != std::string::npos ||
            src.find(" calls>") != std::string::npos;
        if (has_fc && !has_spaced_calls) {
          dsml_func_calls = true;
          dsml_sep = (src.find(" function_calls") != std::string::npos &&
                      src.find("\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls") == std::string::npos)
                         ? " "
                         : "";
        } else {
          dsml_func_calls = false;
          dsml_sep = (src.find("\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>") != std::string::npos && !has_spaced_calls)
                         ? ""
                         : " ";
        }
      }
    }
    const std::string dsml_calls_tag = dsml_func_calls ? "function_calls" : "calls";
    std::string g, alts, param_schema_rules;
    bool need_json_rules = false;
    int n_fn = 0;
    int param_schema_idx = 0;
    for (const auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      const std::string name = fn.value("name", std::string());
      if (name.empty() || (!only.empty() && name != only)) continue;
      const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
      const json* fn_params_ptr = (fn.contains("parameters") && fn["parameters"].is_object()) ? &fn["parameters"] : nullptr;
      const std::string rf = std::format("vxf{}", n_fn);
      std::unordered_map<std::string, bool> required_set;
      std::vector<std::string> required_order;
      if (fn_params_ptr && fn_params_ptr->contains("required") && (*fn_params_ptr)["required"].is_array()) {
        for (const auto& rq : (*fn_params_ptr)["required"]) {
          if (rq.is_string()) {
            const std::string rname = rq.get<std::string>();
            if (!rname.empty() && !required_set.count(rname)) {
              required_set[rname] = true;
              required_order.push_back(rname);
            }
          }
        }
      }
      auto param_expr = [is_dsml, strict, fn_params_ptr, n_fn, &name, &dsml_sep, &need_json_rules,
                         &param_schema_rules, &param_schema_idx](const std::string& pname, const json* ps) -> std::string {
        std::string val = is_dsml ? "vxdsmltext" : "vxtext";
        bool is_str_param = true;
        bool nullable = false;
        std::string type;
        auto dsml_wrap = [&](bool as_str, const std::string& vexpr) -> std::string {
          const std::string open_tag = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + "parameter name=\"" + pname +
                                       "\" string=\"" + (as_str ? "true" : "false") + "\">";
          const std::string close_tag = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + "parameter>\n";
          return gbnf_literal(open_tag) + " " + vexpr + " " + gbnf_literal(close_tag);
        };
        auto has_object_constraints = [](const json& s) {
          return s.contains("properties") || s.contains("required") || s.contains("additionalProperties") ||
                 s.contains("patternProperties") || s.contains("minProperties") || s.contains("maxProperties") ||
                 s.contains("$ref") || s.contains("oneOf") || s.contains("anyOf") || s.contains("allOf");
        };
        auto has_array_constraints = [](const json& s) {
          return s.contains("items") || s.contains("prefixItems") || s.contains("minItems") ||
                 s.contains("maxItems") || s.contains("contains") ||
                 s.contains("$ref") || s.contains("oneOf") || s.contains("anyOf") || s.contains("allOf");
        };
        auto compile_nested_schema = [&](const json& s, const char* fallback_rule) -> std::string {
          json sub_schema = normalize_tool_param_schema(s);
          if (fn_params_ptr) {
            if (fn_params_ptr->contains("$defs") && !sub_schema.contains("$defs")) {
              sub_schema["$defs"] = (*fn_params_ptr)["$defs"];
            }
            if (fn_params_ptr->contains("definitions") && !sub_schema.contains("definitions")) {
              sub_schema["definitions"] = (*fn_params_ptr)["definitions"];
            }
          }
          const std::string pfx = std::format("vxp{}-{}", n_fn, param_schema_idx++);
          try {
            const std::string sub = json_schema_to_gbnf(sub_schema.dump());
            param_schema_rules += prefix_gbnf_rules(sub, pfx);
            return pfx;
          } catch (const std::exception& e) {
            if (strict) {
              throw ApiError(400, std::format("tool '{}' strict parameter '{}' schema: {}", name, pname, e.what()),
                             "invalid_request_error", "tools");
            }
            need_json_rules = true;
            return nullable ? (std::string("(") + fallback_rule + " | \"null\")") : std::string(fallback_rule);
          }
        };
        if (ps && ps->is_object()) {
          type = schema_primary_type(*ps, nullable);
          if (ps->contains("enum") && (*ps)["enum"].is_array() && !(*ps)["enum"].empty()) {
            std::string str_alts, non_str_alts;
            for (const auto& e : (*ps)["enum"]) {
              const std::string lit = gbnf_literal(e.is_string() ? e.get<std::string>() : e.dump());
              if (e.is_string()) str_alts += (str_alts.empty() ? "" : " | ") + lit;
              else non_str_alts += (non_str_alts.empty() ? "" : " | ") + lit;
            }
            if (is_dsml && !str_alts.empty() && !non_str_alts.empty()) {
              return "(" + dsml_wrap(true, "(" + str_alts + ")") + " | " + dsml_wrap(false, "(" + non_str_alts + ")") + ")";
            }
            val = "(";
            if (!str_alts.empty()) val += str_alts;
            if (!non_str_alts.empty()) val += (str_alts.empty() ? "" : " | ") + non_str_alts;
            val += ")";
            is_str_param = non_str_alts.empty();
          } else if (type == "integer") {
            val = nullable ? "(vxint | \"null\")" : "vxint";
            is_str_param = false;
          } else if (type == "number") {
            val = nullable ? "(vxnum | \"null\")" : "vxnum";
            is_str_param = false;
          } else if (type == "boolean") {
            val = nullable ? "(\"true\" | \"false\" | \"null\")" : "(\"true\" | \"false\")";
            is_str_param = false;
          } else if (type == "null") {
            val = "\"null\"";
            is_str_param = false;
          } else if (type == "object") {
            if (has_object_constraints(*ps)) {
              val = compile_nested_schema(*ps, "vxjobj");
            } else {
              need_json_rules = true;
              val = nullable ? "(vxjobj | \"null\")" : "vxjobj";
            }
            is_str_param = false;
          } else if (type == "array") {
            if (has_array_constraints(*ps)) {
              val = compile_nested_schema(*ps, "vxjarr");
            } else {
              need_json_rules = true;
              val = nullable ? "(vxjarr | \"null\")" : "vxjarr";
            }
            is_str_param = false;
          } else if (type == "string" && nullable && is_dsml) {
            return "(" + dsml_wrap(true, "vxdsmltext") + " | " + dsml_wrap(false, "\"null\"") + ")";
          }
        }
        if (is_dsml) {
          return dsml_wrap(is_str_param, val);
        }
        return std::string("\"<parameter=\" ") + gbnf_literal(pname) + " \">\\n\" " + val + " \"\\n</parameter>\\n\"";
      };
      std::vector<std::string> param_seq;
      std::unordered_map<std::string, bool> seen_props;
      int n_req = 0, n_opt = 0;
      if (fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        for (const auto& [pname, ps] : fn["parameters"]["properties"].items()) {
          seen_props[pname] = true;
          const std::string expr = param_expr(pname, &ps);
          if (required_set.count(pname)) {
            const std::string rr = std::format("vxr{}-{}", n_fn, n_req++);
            g += rr + " ::= " + expr + "\n";
            param_seq.push_back(rr);
          } else {
            const std::string ro = std::format("vxo{}-{}", n_fn, n_opt++);
            g += ro + " ::= " + expr + "\n";
            param_seq.push_back(ro + "?");
          }
        }
      }
      for (const auto& rname : required_order) {
        if (!seen_props.count(rname)) {
          const std::string rr = std::format("vxr{}-{}", n_fn, n_req++);
          g += rr + " ::= " + param_expr(rname, nullptr) + "\n";
          param_seq.push_back(rr);
        }
      }
      std::string body_expr;
      for (const auto& item : param_seq) body_expr += item + " ";
      if (is_dsml) {
        const std::string inv_open = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + "invoke name=\"" + name + "\">\n";
        const std::string inv_close = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + "invoke>";
        g += rf + " ::= " + gbnf_literal(inv_open) + " " + body_expr + gbnf_literal(inv_close) + "\n";
      } else {
        g += rf + " ::= " + gbnf_literal(name) + " \">\\n\" " + body_expr + "\"</function>\\n</tool_call>\"\n";
      }
      alts += (alts.empty() ? "" : " | ") + rf;
      ++n_fn;
    }
    if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
    auto append_json_rules = [&]() {
      if (!param_schema_rules.empty()) g += param_schema_rules;
      if (!need_json_rules) return;
      g += "vxws ::= [ \\t\\n]{0,4}\n";
      g += R"(vxjobj ::= "{" vxws (vxjpair (vxws "," vxws vxjpair)*)? vxws "}"
vxjpair ::= vxjstr vxws ":" vxws vxjval
vxjarr ::= "[" vxws (vxjval (vxws "," vxws vxjval)*)? vxws "]"
vxjval ::= vxjobj | vxjarr | vxjstr | vxjnum | "true" | "false" | "null"
vxjstr ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
vxjnum ::= "-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [+-]? [0-9]{1,4})?
)";
    };
    if (is_dsml) {
      const std::string calls_open = gbnf_literal("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + dsml_calls_tag + ">\n");
      const std::string calls_close = gbnf_literal("\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" + dsml_sep + dsml_calls_tag + ">");
      g += parallel ? ("root ::= " + calls_open + " vxcall (\"\\n\" vxcall)* " + calls_close + "\n")
                    : ("root ::= " + calls_open + " vxcall " + calls_close + "\n");
      g += "vxcall ::= (" + alts + ")\n";
      g += "vxint ::= \"-\"? [0-9] [0-9]{0,15}\n";
      g += "vxnum ::= \"-\"? [0-9] [0-9]{0,15} (\".\" [0-9]{1,16})?\n";
      g += "vxdsmltext ::= ([^<] vxdsmltext | \"<\" vxdsml-lt)?\n";
      g += "vxdsml-lt ::= (\"<\" vxdsml-lt | \"/\" vxdsml-slash | [^/<] vxdsmltext)?\n";
      g += "vxdsml-slash ::= (\"<\" vxdsml-lt | \"\xEF\xBD\x9C\" vxdsml-bar | [^\xEF\xBD\x9C<] vxdsmltext)?\n";
      g += "vxdsml-bar ::= (\"<\" vxdsml-lt | \"D\" vxdsml-d | [^D<] vxdsmltext)?\n";
      g += "vxdsml-d ::= (\"<\" vxdsml-lt | \"S\" vxdsml-s | [^S<] vxdsmltext)?\n";
      g += "vxdsml-s ::= (\"<\" vxdsml-lt | \"M\" vxdsml-m | [^M<] vxdsmltext)?\n";
      g += "vxdsml-m ::= (\"<\" vxdsml-lt | \"L\" vxdsml-l | [^L<] vxdsmltext)?\n";
      g += "vxdsml-l ::= (\"<\" vxdsml-lt | [^\xEF\xBD\x9C<] vxdsmltext)?\n";
      append_json_rules();
      return g;
    }
    g += parallel ? "root ::= vxcall (\"\\n\" vxcall)*\n" : "root ::= vxcall\n";
    g += "vxcall ::= \"<tool_call>\\n<function=\" (" + alts + ")\n";
    g += "vxint ::= \"-\"? [0-9] [0-9]{0,15}\n";
    g += "vxnum ::= \"-\"? [0-9] [0-9]{0,15} (\".\" [0-9]{1,16})?\n";
    g += "vxtext ::= vxline (\"\\n\" vxline)*\n";
    g += "vxline ::= ([^<\\n] [^\\n]* | \"<\" vxlt?)?\n";
    g += "vxlt ::= [^/\\n] [^\\n]* | \"/\" ([^p\\n] [^\\n]* | \"p\" ([^a\\n] [^\\n]* | \"a\" ([^r\\n] [^\\n]* | \"r\" ([^a\\n] [^\\n]* | \"a\" ([^m\\n] [^\\n]* | \"m\" ([^e\\n] [^\\n]* | \"e\" ([^t\\n] [^\\n]* | \"t\" ([^e\\n] [^\\n]* | \"e\" ([^r\\n] [^\\n]* | \"r\" ([^>\\n] [^\\n]* | \">\" [^\\n]+)?)?)?)?)?)?)?)?)?)?\n";
    append_json_rules();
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
    const bool has_client_et = (j.contains("enable_thinking") && !j["enable_thinking"].is_null()) ||
                               (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null());
    const bool has_client_thinking = kw.contains("thinking") && !kw["thinking"].is_null();
    const bool has_client_tmode = kw.contains("thinking_mode") && !kw["thinking_mode"].is_null();

    if (j.contains("enable_thinking") && !j["enable_thinking"].is_null()) {
      const bool et = bool_field(j, "enable_thinking", true);
      if (!kw.contains("enable_thinking") || kw["enable_thinking"].is_null()) kw["enable_thinking"] = et;
    }
    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null() && !kw["enable_thinking"].is_boolean())
      throw ApiError(400, "enable_thinking must be a boolean", "invalid_request_error", "enable_thinking");
    if (has_client_thinking && !kw["thinking"].is_boolean())
      throw ApiError(400, "thinking must be a boolean", "invalid_request_error", "chat_template_kwargs");
    if (has_client_tmode && !kw["thinking_mode"].is_string())
      throw ApiError(400, "thinking_mode must be a string", "invalid_request_error", "chat_template_kwargs");

    if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) {
      if (!j["reasoning_effort"].is_string())
        throw ApiError(400, "reasoning_effort must be a string", "invalid_request_error", "reasoning_effort");
      if (!kw.contains("reasoning_effort") || kw["reasoning_effort"].is_null()) {
        std::string e = j["reasoning_effort"].get<std::string>();
        if (e == "minimal") e = "low";
        kw["reasoning_effort"] = e;
      }
    }
    if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
      const std::string& re = kw["reasoning_effort"].get_ref<const std::string&>();
      if ((re == "none" || re == "off") && !has_client_et && !has_client_thinking && !has_client_tmode) {
        kw["enable_thinking"] = false;
      }
    }
    const bool has_client_effort = kw.contains("reasoning_effort") && !kw["reasoning_effort"].is_null();
    // Server --no-think only applies when client did not explicitly pass enable_thinking / thinking / thinking_mode / reasoning_effort.
    if (!has_client_et && !has_client_thinking && !has_client_tmode && !has_client_effort && !kw.contains("enable_thinking") && !c.thinking_default) {
      kw["enable_thinking"] = false;
    }
    // Synchronize enable_thinking <-> thinking_mode / thinking / reasoning_effort via shared helper.
    sync_chat_template_thinking_kwargs(kw, tmpl);
    return kw;
  }

  static void parse_tool_choice(const json& j, const json& tools, std::string& choice, std::string& only) {
    choice = "auto";
    only.clear();
    if (!j.contains("tool_choice") || j["tool_choice"].is_null()) return;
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

  std::string union_auto_tool_rf_gbnf(const json& tools, const std::string& rf_gbnf, bool parallel) const {
    const std::string tg = tool_gbnf(tools, "", parallel);
    return prefix_gbnf_rules(tg, "vxauto-tool") + "\n" +
           prefix_gbnf_rules(rf_gbnf, "vxauto-rf") + "\n" +
           "root ::= vxauto-tool | vxauto-rf\n";
  }

  std::string render(const json& j, bool& reasoning_start, int* shared_tokens, std::vector<int32_t>* tokens,
                     std::vector<VisionAttachment>* out_images = nullptr) const {
    if (out_images) out_images->clear();
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    if (!tmpl) throw ApiError(500, "the model has no chat template", "server_error");
    if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty())
      throw ApiError(400, "messages must be a non-empty array", "invalid_request_error", "messages");
    const json all_tools = validate_tools(j);
    std::string tc_choice, tc_only;
    parse_tool_choice(j, all_tools, tc_choice, tc_only);
    const json tools = (tc_choice == "none") ? json(nullptr) : all_tools;
    const json kw = chat_kwargs(j);
    const BackendInfo& bi = s.backend().info();
    const bool tmpl_handles_image_parts = tmpl->source().find("image_url") != std::string::npos;
    const std::string img_placeholder = !bi.image_placeholder.empty()
                                            ? bi.image_placeholder
                                            : (bi.vision && bi.image_token_id >= 0 ? tok.token_bytes(bi.image_token_id) : std::string());

    std::vector<VisionAttachment> images;
    std::string img_ph_sentinel;
    bool used_img_sentinel = false;
    json msgs = j["messages"];
    // Pre-scan for unique image placeholder sentinel only if any content part uses images on a flat template.
    auto ensure_img_sentinel = [&]() -> const std::string& {
      if (img_ph_sentinel.empty()) {
        const std::string base_dump = j.dump(-1, ' ', false, json::error_handler_t::replace);
        do {
          img_ph_sentinel = "__VXI_" + random_hex(16) + "__";
        } while (base_dump.find(img_ph_sentinel) != std::string::npos ||
                 tmpl->source().find(img_ph_sentinel) != std::string::npos);
      }
      return img_ph_sentinel;
    };

    for (auto& m : msgs) {
      if (!m.is_object()) throw ApiError(400, "each message must be an object", "invalid_request_error", "messages");
      if (!m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>().empty())
        throw ApiError(400, "each message must have a non-empty string role", "invalid_request_error", "messages");
      const std::string& role = m["role"].get_ref<const std::string&>();
      for (char ch : role) {
        if (static_cast<unsigned char>(ch) < 0x20 || ch == '<' || ch == '>' || ch == '[' || ch == ']')
          throw ApiError(400, "invalid message role", "invalid_request_error", "messages");
      }
      if (!m.contains("content") || m["content"].is_null()) {
        m["content"] = "";
      } else if (m["content"].is_string()) {
        // keep string content
      } else if (m["content"].is_array()) {
        std::string flat;
        json structured = json::array();
        bool msg_has_image = false;
        auto push_image_uri = [&](std::string_view uri) {
          if (!bi.vision) {
            throw ApiError(400,
                           "multimodal image inputs require starting the server with --vision on a vision-capable model",
                           "invalid_request_error", "messages");
          }
          if (images.size() >= kMaxVisionImagesPerReq) {
            throw ApiError(400, "too many images in request (maximum 16 images per request)",
                           "invalid_request_error", "messages");
          }
          std::vector<uint8_t> bytes;
          std::string ierr;
          int istatus = 400;
          if (!decode_vision_data_uri(uri, c.allow_remote_images, bytes, ierr, istatus)) {
            throw ApiError(istatus, ierr, istatus >= 500 ? "server_error" : "invalid_request_error", "messages");
          }
          VisionAttachment va;
          va.hash = fnv1a_bytes(bytes);
          va.bytes = std::move(bytes);
          images.push_back(std::move(va));
          msg_has_image = true;
          if (tmpl_handles_image_parts) {
            structured.push_back({{"type", "image_url"}, {"image_url", {{"url", ""}}}});
          } else {
            if (img_placeholder.empty()) {
              throw ApiError(500, "vision backend missing image_placeholder", "server_error");
            }
            flat += ensure_img_sentinel();
            used_img_sentinel = true;
          }
        };
        for (const auto& part : m["content"]) {
          if (!part.is_object() || !part.contains("type") || !part["type"].is_string())
            throw ApiError(400, "message content part must be an object with a string type", "invalid_request_error", "messages");
          const std::string ptype = part["type"].get<std::string>();
          if (ptype == "text") {
            if (!part.contains("text") || !part["text"].is_string())
              throw ApiError(400, "text content part must have a string text field", "invalid_request_error", "messages");
            const std::string& t = part["text"].get_ref<const std::string&>();
            flat += t;
            if (tmpl_handles_image_parts) structured.push_back({{"type", "text"}, {"text", t}});
          } else if (ptype == "image_url") {
            std::string uri;
            if (part.contains("image_url")) {
              if (part["image_url"].is_object() &&
                  part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
                uri = part["image_url"]["url"].get<std::string>();
              } else if (part["image_url"].is_string()) {
                uri = part["image_url"].get<std::string>();
              } else {
                throw ApiError(400, "image_url content part must contain image_url.url string",
                               "invalid_request_error", "messages");
              }
            } else if (part.contains("url") && part["url"].is_string()) {
              uri = part["url"].get<std::string>();
            } else {
              throw ApiError(400, "image_url content part must contain image_url.url string",
                             "invalid_request_error", "messages");
            }
            push_image_uri(uri);
          } else if (ptype == "image") {
            std::string uri;
            if (part.contains("source") && part["source"].is_object()) {
              const json& src = part["source"];
              const std::string stype = src.value("type", "");
              if (stype == "base64") {
                if (!src.contains("data") || !src["data"].is_string()) {
                  throw ApiError(400, "image source requires string base64 data", "invalid_request_error", "messages");
                }
                std::string media = "image/png";
                if (src.contains("media_type") && !src["media_type"].is_null()) {
                  if (!src["media_type"].is_string()) {
                    throw ApiError(400, "image source media_type must be a string", "invalid_request_error", "messages");
                  }
                  media = src["media_type"].get<std::string>();
                }
                uri = "data:" + media + ";base64," + src["data"].get<std::string>();
              } else if (stype == "url") {
                if (!src.contains("url") || !src["url"].is_string()) {
                  throw ApiError(400, "image url source requires string url", "invalid_request_error", "messages");
                }
                uri = src["url"].get<std::string>();
              } else {
                throw ApiError(400, "image source.type must be 'base64' or 'url'",
                               "invalid_request_error", "messages");
              }
            } else if (part.contains("image_url") && part["image_url"].is_object() &&
                       part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
              uri = part["image_url"]["url"].get<std::string>();
            } else if (part.contains("image_url") && part["image_url"].is_string()) {
              uri = part["image_url"].get<std::string>();
            } else if (part.contains("url") && part["url"].is_string()) {
              uri = part["url"].get<std::string>();
            } else {
              throw ApiError(400, "image content part must contain base64/url source or image_url",
                             "invalid_request_error", "messages");
            }
            push_image_uri(uri);
          } else {
            throw ApiError(400, "multimodal/non-text content parts are not supported", "invalid_request_error", "messages");
          }
        }
        if (msg_has_image && tmpl_handles_image_parts) {
          m["content"] = std::move(structured);
        } else {
          m["content"] = std::move(flat);
        }
      } else {
        throw ApiError(400, "message content must be a string, array of text parts, or null", "invalid_request_error", "messages");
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
            const bool is_blank = std::all_of(raw_args.begin(), raw_args.end(), [](unsigned char ch) {
              return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
            });
            if (is_blank) {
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

    const std::string raw_dump = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string tools_dump = tools.is_null() ? std::string() : tools.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string kw_dump = kw.is_null() ? std::string() : kw.dump(-1, ' ', false, json::error_handler_t::replace);
    std::string pfx;
    do {
      pfx = "__VXS_" + random_hex(16) + "_";
    } while (raw_dump.find(pfx) != std::string::npos || tools_dump.find(pfx) != std::string::npos ||
             kw_dump.find(pfx) != std::string::npos || tmpl->source().find(pfx) != std::string::npos ||
             (!img_ph_sentinel.empty() && img_ph_sentinel.find(pfx) != std::string::npos) ||
             (!img_placeholder.empty() && img_placeholder.find(pfx) != std::string::npos));

    const std::string_view open_tag = mistral_dialect ? "[THINK]" : "<think>";
    const std::string_view close_tag = mistral_dialect ? "[/THINK]" : "</think>";
    EscapeState esc{tok, pfx, {}, bi.vision ? img_placeholder : std::string()};
    for (auto& m : msgs) {
      const bool is_asst = m["role"].is_string() && m["role"].get_ref<const std::string&>() == "assistant";
      for (auto it = m.begin(); it != m.end(); ++it) {
        if (it.key() == "role") continue;
        if (is_asst && it.key() == "content" && it.value().is_string()) {
          it.value() = esc.escape_str(it.value().get_ref<const std::string&>(), true, open_tag, close_tag);
        } else {
          esc.escape_json(it.value());
        }
      }
    }

    json tools_esc = tools;
    if (!tools_esc.is_null()) esc.escape_json(tools_esc);
    json kw_esc = kw;
    if (!kw_esc.is_null()) esc.escape_json(kw_esc);
    std::string rendered_raw;
    try {
      rendered_raw = tmpl->render(msgs, tools_esc, true, kw_esc);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("chat template: ") + e.what(), "invalid_request_error", "messages");
    }
    if (used_img_sentinel && !img_ph_sentinel.empty()) {
      std::string replaced;
      replaced.reserve(rendered_raw.size() + images.size() * img_placeholder.size());
      size_t pos = 0;
      while (pos < rendered_raw.size()) {
        const size_t p = rendered_raw.find(img_ph_sentinel, pos);
        if (p == std::string::npos) {
          replaced.append(rendered_raw, pos, rendered_raw.size() - pos);
          break;
        }
        replaced.append(rendered_raw, pos, p - pos);
        replaced += img_placeholder;
        pos = p + img_ph_sentinel.size();
      }
      rendered_raw = std::move(replaced);
    }
    // Inspect only the final assistant generation prompt suffix for an unclosed template-prefilled <think>/[THINK],
    // so earlier turns never cause a false positive.
    size_t tail_pos = std::string::npos;
    for (const std::string_view marker : {std::string_view("<|im_start|>"), std::string_view("<|start_header_id|>"),
                                          std::string_view("[/INST]"), std::string_view("[/TOOL_RESULTS]"),
                                          std::string_view("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>")}) {
      const size_t p = rendered_raw.rfind(marker);
      if (p != std::string::npos && (tail_pos == std::string::npos || p > tail_pos)) tail_pos = p;
    }
    const std::string_view tail = (tail_pos != std::string::npos)
        ? std::string_view(rendered_raw).substr(tail_pos)
        : std::string_view(rendered_raw);
    const size_t o = tail.rfind(open_tag), cl = tail.rfind(close_tag);
    reasoning_start = o != std::string_view::npos && (cl == std::string_view::npos || cl < o);
    std::vector<std::pair<size_t, size_t>> literal_spans;
    std::string text = esc.unescape(rendered_raw, literal_spans);
    if (tokens) {
      *tokens = tok.encode_with_literal_spans(text, true, literal_spans);
      maybe_prepend_bos(*tokens);
    }
    if (out_images) *out_images = std::move(images);
    if (shared_tokens && tokens) {
      *shared_tokens = 0;
      if (c.share_system_prompt && (!out_images || out_images->empty())) {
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
          if (!pre.empty() && pre.size() < text.size() && text.compare(0, pre.size(), pre) == 0) {
            auto pt = tok.encode_with_literal_spans(pre, true, pre_spans);
            maybe_prepend_bos(pt);
            if (pt.size() < tokens->size() && std::equal(pt.begin(), pt.end(), tokens->begin()))
              *shared_tokens = static_cast<int>(pt.size());
          }
        } catch (const std::exception&) {
        }
      }
    }
    return text;
  }

  Result submit_multi(std::vector<GenRequest> reqs,
                      std::vector<std::shared_ptr<ApiSink>> sinks,
                      std::shared_ptr<MultiStreamCoord> coord,
                      bool is_chat,
                      bool stream,
                      const std::string& resp_id,
                      int64_t created,
                      int n_prompt_groups,
                      const std::function<bool()>& is_closed) {
    Result r;
    if (reqs.empty() || reqs.size() != sinks.size()) {
      r.reply = error_reply(500, "internal error: empty submission", "server_error");
      return r;
    }
    int64_t total_prompt_toks = 0;
    std::vector<bool> counted_pg(static_cast<size_t>(std::max(1, n_prompt_groups)), false);
    for (size_t i = 0; i < reqs.size(); ++i) {
      const int pg = sinks[i]->prompt_group;
      if (pg >= 0 && static_cast<size_t>(pg) < counted_pg.size()) {
        if (!counted_pg[static_cast<size_t>(pg)]) {
          counted_pg[static_cast<size_t>(pg)] = true;
          total_prompt_toks += static_cast<int64_t>(reqs[i].prompt.size());
        }
      } else {
        total_prompt_toks += static_cast<int64_t>(reqs[i].prompt.size());
      }
    }
    r.prompt_tokens = total_prompt_toks;
    r.reused_tokens = sinks[0]->reused_tokens_shared;

    if (stream && coord) {
      std::weak_ptr<ActiveGroupRegistry> wreg = active_groups;
      {
        std::lock_guard lk(coord->mu);
        coord->child_sinks.reserve(sinks.size());
        for (const auto& sp : sinks) coord->child_sinks.push_back(sp);
        coord->on_all_done = [wreg](const std::vector<uint64_t>& finished_rids) {
          if (auto reg = wreg.lock()) reg->unregister_rids(finished_rids);
        };
      }
      std::weak_ptr<MultiStreamCoord> wcoord = coord;
      coord->q->set_cancel_callback([wcoord] {
        if (auto cptr = wcoord.lock()) {
          cptr->cancel_all_siblings(0);
        }
      });
    }

    std::vector<uint64_t> rids(reqs.size(), 0);
    for (size_t i = 0; i < reqs.size(); ++i) {
      reqs[i].sink = sinks[i];
      const uint64_t rid = s.submit(std::move(reqs[i]));
      rids[i] = rid;
      sinks[i]->req_id.store(rid, std::memory_order_relaxed);
      if (r.request == 0 && rid != 0) r.request = rid;
      if (stream && coord) {
        bool already_cancelled = false;
        {
          std::lock_guard lk(coord->mu);
          coord->child_rids.push_back(rid);
          if (rid != 0 && coord->remaining > 0) {
            active_groups->register_rid(rid, coord);
          }
          already_cancelled = coord->cancelled || coord->failed;
        }
        if (already_cancelled && rid != 0) {
          sinks[i]->cancel_flag.store(true, std::memory_order_release);
          s.cancel(rid);
        }
      }
    }

    if (stream) {
      // If submission immediately rejected all children synchronously (e.g. queue full / server stopping),
      // return the HTTP error reply directly instead of opening a 200 SSE stream.
      bool all_sync_failed = true;
      for (size_t i = 0; i < sinks.size(); ++i) {
        std::lock_guard lk(sinks[i]->mu);
        if (rids[i] != 0 || !sinks[i]->done || (sinks[i]->fin != Finish::Error && sinks[i]->fin != Finish::Cancel)) {
          all_sync_failed = false;
          break;
        }
      }
      if (all_sync_failed) {
        r.reply = pick_multi_error_reply(sinks);
        return r;
      }
      r.stream = coord ? coord->q : sinks[0]->q;
      return r;
    }

    // Non-streaming wait for all children (M >= 1): cancel all siblings immediately on client disconnect or child error.
    if (sinks.size() == 1) {
      r.reply = sinks[0]->wait_reply(s, is_closed);
      return r;
    }

    bool cancel_all_sent = false;
    std::shared_ptr<ApiSink> first_err_sink;
    auto cancel_all = [&]() {
      if (cancel_all_sent) return;
      cancel_all_sent = true;
      for (size_t i = 0; i < sinks.size(); ++i) {
        sinks[i]->cancel_flag.store(true, std::memory_order_release);
        if (rids[i] != 0) s.cancel(rids[i]);
      }
    };
    for (;;) {
      bool all_done = true;
      bool any_failed = false;
      std::shared_ptr<ApiSink> wait_target;
      for (const auto& sp : sinks) {
        std::lock_guard lk(sp->mu);
        if (!sp->done) {
          all_done = false;
          if (!wait_target) wait_target = sp;
        } else if (sp->fin == Finish::Error) {
          any_failed = true;
          if (!first_err_sink) first_err_sink = sp;
        } else if (sp->fin == Finish::Cancel) {
          any_failed = true;
        }
      }
      if (any_failed && !all_done) cancel_all();
      if (all_done) break;
      if (!cancel_all_sent && is_closed && is_closed()) {
        cancel_all();
      }
      if (wait_target) {
        std::unique_lock lk(wait_target->mu);
        wait_target->cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return wait_target->done; });
      }
    }

    bool any_error_or_cancel = false;
    for (const auto& sp : sinks) {
      std::lock_guard lk(sp->mu);
      if (sp->fin == Finish::Error || sp->fin == Finish::Cancel) {
        any_error_or_cancel = true;
        break;
      }
    }
    if (any_error_or_cancel) {
      r.reply = pick_multi_error_reply(sinks, first_err_sink);
      return r;
    }

    json choices = json::array();
    std::vector<bool> pg_done(static_cast<size_t>(std::max(1, n_prompt_groups)), false);
    int agg_prompt = 0, agg_reused = 0, agg_comp = 0, agg_reason = 0, agg_win = 0;
    double agg_total_ms = 0.0, agg_ttft_ms = 0.0, agg_queue_ms = 0.0;
    int first_slot = -1;
    uint64_t first_rid = 0;
    std::string first_reuse;
    for (size_t i = 0; i < sinks.size(); ++i) {
      std::lock_guard lk(sinks[i]->mu);
      choices.push_back(sinks[i]->build_choice_json());
      const Usage& u = sinks[i]->usage;
      const int pg = sinks[i]->prompt_group;
      if (pg >= 0 && static_cast<size_t>(pg) < pg_done.size()) {
        if (!pg_done[static_cast<size_t>(pg)]) {
          pg_done[static_cast<size_t>(pg)] = true;
          agg_prompt += u.prompt;
          agg_reused += u.reused;
        }
      } else {
        agg_prompt += u.prompt;
        agg_reused += u.reused;
      }
      agg_comp += u.completion;
      agg_reason += u.reasoning;
      agg_win += u.windows;
      agg_total_ms = std::max(agg_total_ms, u.total_ms);
      if (i == 0) {
        agg_queue_ms = u.queue_ms;
        agg_ttft_ms = u.ttft_ms;
        first_slot = u.slot;
        first_rid = u.request_id ? u.request_id : rids[0];
        first_reuse = u.reuse_kind;
      } else if (u.ttft_ms > 0.0 && (agg_ttft_ms <= 0.0 || u.ttft_ms < agg_ttft_ms)) {
        agg_ttft_ms = u.ttft_ms;
      }
    }
    json u = {{"prompt_tokens", agg_prompt},
              {"completion_tokens", agg_comp},
              {"total_tokens", agg_prompt + agg_comp},
              {"prompt_tokens_details", {{"cached_tokens", agg_reused}}},
              {"completion_tokens_details", {{"reasoning_tokens", agg_reason}}}};
    const double gen_s = (agg_total_ms - agg_ttft_ms) / 1000.0;
    u["vx"] = {{"request", first_rid},
               {"queue_ms", agg_queue_ms},
               {"ttft_ms", agg_ttft_ms},
               {"total_ms", agg_total_ms},
               {"windows", agg_win},
               {"reuse", first_reuse},
               {"slot", first_slot},
               {"decode_tok_s", agg_comp > 1 && gen_s > 0 ? (agg_comp - 1) / gen_s : 0.0}};
    json resp = {{"id", resp_id},
                 {"object", is_chat ? "chat.completion" : "text_completion"},
                 {"created", created},
                 {"model", c.model_id},
                 {"choices", std::move(choices)},
                 {"usage", std::move(u)}};
    r.reply = HttpReply{200, "application/json", dumps_json(resp)};
    return r;
  }

  Result chat(const std::string& body, const std::function<bool()>& is_closed) {
    if (is_closed && is_closed()) {
      return Result{error_reply(499, "client closed request"), nullptr, 0, 0, nullptr};
    }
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
    bool has_explicit_seed = false;
    common(j, g, c.default_max_tokens, /*is_chat=*/true, &explicit_pos_relax, &n_choices, &has_explicit_seed);
    const json tools = validate_tools(j);
    std::string choice, only;
    parse_tool_choice(j, tools, choice, only);
    bool reasoning = false;
    int shared = 0;
    std::vector<VisionAttachment> images;
    render(j, reasoning, &shared, &g.prompt, &images);
    if (!images.empty()) {
      if (is_closed && is_closed()) {
        return Result{error_reply(499, "client closed request"), nullptr, 0, 0, nullptr};
      }
      std::vector<VisionEmbedSpan> spans;
      std::string mm_err;
      int mm_status = 0;
      if (!s.backend_mut().prepare_multimodal_prompt(g.prompt, images, spans, mm_err, &mm_status)) {
        const int st = classify_multimodal_error_status(mm_status, mm_err);
        const std::string msg = mm_err.empty() ? "failed to prepare multimodal prompt" : mm_err;
        const char* etype = (st == 503) ? "service_unavailable"
                                        : (st >= 500 ? "server_error" : "invalid_request_error");
        throw ApiError(st, msg, etype, "messages");
      }
      if (is_closed && is_closed()) {
        return Result{error_reply(499, "client closed request"), nullptr, 0, 0, nullptr};
      }
      g.vision_spans = std::make_shared<const std::vector<VisionEmbedSpan>>(std::move(spans));
      g.reuse = false;
      shared = 0;
    }
    const int32_t max_v = active_vocab();
    for (int32_t tid : g.prompt) {
      if (tid < 0 || tid >= max_v)
        throw ApiError(400, std::format("prompt token id {} is outside active vocabulary ({})", tid, max_v),
                       "invalid_request_error", "messages");
    }
    const json kw = chat_kwargs(j);
    bool thinking_enabled = c.thinking_default;
    if (kw.contains("thinking_mode") && kw["thinking_mode"].is_string()) {
      thinking_enabled = (kw["thinking_mode"].get<std::string>() == "thinking");
    } else if (kw.contains("thinking") && kw["thinking"].is_boolean()) {
      thinking_enabled = kw["thinking"].get<bool>();
    } else if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
      thinking_enabled = kw["enable_thinking"].get<bool>();
    } else if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
      const std::string& re = kw["reasoning_effort"].get_ref<const std::string&>();
      if (re == "none" || re == "off") thinking_enabled = false;
    }
    g.shared_prefix = g.reuse ? shared : 0;
    g.start_in_think = reasoning;
    g.think_start_id = think_start;
    g.think_end_id = think_end;
    g.ws_tokens = ws_tokens;
    const bool parallel_tools = bool_field(j, "parallel_tool_calls", true);
    std::string gbnf;
    const char* gbnf_param = "response_format";
    if (choice == "required" || choice == "function") {
      gbnf = tool_gbnf(tools, only, parallel_tools);
      gbnf_param = "tools";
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
      if (!g2.empty() && !gbnf.empty())
        throw ApiError(400, "response_format and a forced tool call cannot be combined", "invalid_request_error", "response_format");
      if (!g2.empty()) {
        if (!tools.is_null() && choice == "auto") {
          gbnf = union_auto_tool_rf_gbnf(tools, g2, parallel_tools);
        } else {
          gbnf = g2;
        }
        gbnf_param = "response_format";
      }
    }
    GrammarThinkMode gm = GrammarThinkMode::Eager;
    if (!gbnf.empty()) {
      if (reasoning) {
        gm = (think_end >= 0) ? GrammarThinkMode::LazyOnThinkEnd : GrammarThinkMode::LiteralUntilThinkEnd;
      } else if (thinking_enabled && think_start >= 0 && think_end >= 0 &&
                 !tok.token_bytes(think_start).empty() && !tok.token_bytes(think_end).empty()) {
        gm = GrammarThinkMode::OptionalThinkPrefix;
      }
      g.sampler.grammar = grammar(gbnf, "root", gm, true, gbnf_param);
    }
    if (g.sampler.grammar != nullptr) {
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
    }
    const bool tools_active = !tools.is_null() && choice != "none";
    g.has_tools = tools_active;
    if (g.has_tools && !explicit_pos_relax) {
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = 0.f;
    }
    const bool allow_think_open = !reasoning && (gbnf.empty() || gm == GrammarThinkMode::OptionalThinkPrefix);
    const bool allow_mid_think = gbnf.empty();
    g.detect_think_start = allow_think_open;
    g.allow_mid_think = allow_mid_think;
    g.mistral_dialect = mistral_dialect;
    g.think_vocab = think_vocab;
    const auto stops = parse_stops(j);
    const std::string resp_id = "chatcmpl-" + random_hex(8);
    const int64_t created = unix_now();

    std::shared_ptr<MultiStreamCoord> coord;
    if (stream) {
      coord = std::make_shared<MultiStreamCoord>();
      coord->sched = &s;
      coord->q = std::make_shared<EventQueue>(c.stream_queue_max_bytes);
      coord->chat = true;
      coord->include_usage = usage_chunk;
      coord->id = resp_id;
      coord->model = c.model_id;
      coord->created = created;
      coord->remaining = n_choices;
      coord->prompt_group_counted.assign(1u, false);
    }

    std::vector<GenRequest> reqs;
    std::vector<std::shared_ptr<ApiSink>> sinks;
    reqs.reserve(static_cast<size_t>(n_choices));
    sinks.reserve(static_cast<size_t>(n_choices));
    const uint64_t base_seed = g.seed;
    for (int k = 0; k < n_choices; ++k) {
      GenRequest gk = g;
      if (k > 0) {
        gk.seed = has_explicit_seed ? (base_seed + static_cast<uint64_t>(k)) : random_seed();
        gk.sampler.seed = gk.seed;
      }
      Router router(reasoning, allow_think_open, tools_active, stops, tools, mistral_dialect, allow_mid_think, parallel_tools);
      auto sink = std::make_shared<ApiSink>(tok, std::move(router), true, stream, usage_chunk, resp_id, c.model_id,
                                            k, /*p_grp=*/0, g.top_logprobs, false, std::string(), std::vector<int32_t>{}, coord);
      reqs.push_back(std::move(gk));
      sinks.push_back(std::move(sink));
    }
    return submit_multi(std::move(reqs), std::move(sinks), std::move(coord), true, stream, resp_id, created, 1, is_closed);
  }

  Result completions(const std::string& body, const std::function<bool()>& is_closed) {
    if (is_closed && is_closed()) {
      return Result{error_reply(499, "client closed request"), nullptr, 0, 0, nullptr};
    }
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
    bool has_explicit_seed = false;
    common(j, g, 16, /*is_chat=*/false, &explicit_pos_relax, &n_choices, &has_explicit_seed);  // OpenAI's completions default
    if (!j.contains("prompt") || j["prompt"].is_null())
      throw ApiError(400, "prompt is required", "invalid_request_error", "prompt");

    const int32_t max_v = active_vocab();
    struct PromptItem {
      std::vector<int32_t> tokens;
      std::vector<int32_t> echo_tokens;
      std::string echo_text;
    };
    auto parse_token_array = [&](const json& arr) -> std::vector<int32_t> {
      std::vector<int32_t> out;
      out.reserve(arr.size());
      for (const auto& x : arr) {
        if (!x.is_number_integer())
          throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                         "invalid_request_error", "prompt");
        if (x.is_number_unsigned()) {
          const uint64_t u = x.get<uint64_t>();
          if (u >= static_cast<uint64_t>(max_v))
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", u, max_v),
                           "invalid_request_error", "prompt");
          out.push_back(static_cast<int32_t>(u));
        } else {
          const int64_t v = x.get<int64_t>();
          if (v < 0 || v >= max_v)
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", v, max_v),
                           "invalid_request_error", "prompt");
          out.push_back(static_cast<int32_t>(v));
        }
      }
      if (out.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      return out;
    };
    auto make_string_prompt = [&](const std::string& s_in) -> PromptItem {
      PromptItem pi;
      pi.tokens = tok.encode(s_in, true);
      if (pi.tokens.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      pi.echo_tokens = pi.tokens;
      maybe_prepend_bos(pi.tokens);
      for (int32_t tid : pi.tokens) {
        if (tid < 0 || tid >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", tid, max_v),
                         "invalid_request_error", "prompt");
      }
      if (g.top_logprobs >= 0) {
        pi.echo_text.clear();
        for (int32_t tid : pi.echo_tokens) pi.echo_text += tok.token_bytes(tid);
      } else {
        pi.echo_text = s_in;
      }
      return pi;
    };

    const json& p = j["prompt"];
    std::vector<PromptItem> prompts;
    if (p.is_string()) {
      prompts.push_back(make_string_prompt(p.get<std::string>()));
    } else if (p.is_array()) {
      if (p.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
      if (p[0].is_string()) {
        if (p.size() > 16u)
          throw ApiError(400, "prompt array must contain at most 16 prompts", "invalid_request_error", "prompt");
        prompts.reserve(p.size());
        for (const auto& el : p) {
          if (!el.is_string())
            throw ApiError(400, "prompt array must contain all strings or all token-id arrays",
                           "invalid_request_error", "prompt");
          prompts.push_back(make_string_prompt(el.get<std::string>()));
        }
      } else if (p[0].is_array()) {
        if (p.size() > 16u)
          throw ApiError(400, "prompt array must contain at most 16 prompts", "invalid_request_error", "prompt");
        prompts.reserve(p.size());
        for (const auto& el : p) {
          if (!el.is_array())
            throw ApiError(400, "prompt array must contain all strings or all token-id arrays",
                           "invalid_request_error", "prompt");
          PromptItem pi;
          pi.tokens = parse_token_array(el);
          pi.echo_tokens = pi.tokens;
          for (int32_t tid : pi.echo_tokens) pi.echo_text += tok.token_bytes(tid);
          prompts.push_back(std::move(pi));
        }
      } else if (p[0].is_number_integer()) {
        PromptItem pi;
        pi.tokens = parse_token_array(p);
        pi.echo_tokens = pi.tokens;
        for (int32_t tid : pi.echo_tokens) pi.echo_text += tok.token_bytes(tid);
        prompts.push_back(std::move(pi));
      } else {
        throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                       "invalid_request_error", "prompt");
      }
    } else {
      throw ApiError(400, "prompt must be a string, array of strings, token ids, or array of token id arrays",
                     "invalid_request_error", "prompt");
    }

    const size_t total_choices = prompts.size() * static_cast<size_t>(n_choices);
    if (total_choices > 32u) {
      throw ApiError(400, "prompts.size() * n must not exceed 32", "invalid_request_error", "n");
    }

    const bool do_echo = bool_field(j, "echo", false);
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_object())
        throw ApiError(400, "response_format must be an object", "invalid_request_error", "response_format");
      const json& rf = j["response_format"];
      if (rf.contains("type") && !rf["type"].is_null() && !rf["type"].is_string())
        throw ApiError(400, "response_format.type must be a string", "invalid_request_error", "response_format");
      const std::string type = rf.contains("type") && rf["type"].is_string() ? rf["type"].get<std::string>() : std::string("text");
      if (type == "json_object") {
        g.sampler.grammar = grammar(json_object_gbnf(), "root", GrammarThinkMode::Eager);
      } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema"))
          throw ApiError(400, "response_format json_schema needs json_schema.schema", "invalid_request_error", "response_format");
        std::string g2;
        try {
          g2 = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::string("json_schema: ") + e.what(), "invalid_request_error", "response_format");
        }
        g.sampler.grammar = grammar(g2, "root", GrammarThinkMode::Eager);
      } else if (type != "text") {
        throw ApiError(400, "response_format.type must be text, json_object or json_schema", "invalid_request_error", "response_format");
      }
    }
    if (j.contains("grammar") && !j["grammar"].is_null()) {
      if (!j["grammar"].is_string()) throw ApiError(400, "grammar must be a string", "invalid_request_error", "grammar");
      const std::string g_src = j["grammar"].get<std::string>();
      if (g_src.size() > 1024u * 1024u)
        throw ApiError(400, "grammar exceeds maximum size (1 MiB)", "invalid_request_error", "grammar");
      g.sampler.grammar = grammar(g_src, "root", GrammarThinkMode::Eager, false, "grammar");
    }
    if (g.sampler.grammar != nullptr) {
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
    }

    const auto stops = parse_stops(j);
    const std::string resp_id = "cmpl-" + random_hex(8);
    const int64_t created = unix_now();
    std::shared_ptr<MultiStreamCoord> coord;
    if (stream) {
      coord = std::make_shared<MultiStreamCoord>();
      coord->sched = &s;
      coord->q = std::make_shared<EventQueue>(c.stream_queue_max_bytes);
      coord->chat = false;
      coord->include_usage = usage_chunk;
      coord->id = resp_id;
      coord->model = c.model_id;
      coord->created = created;
      coord->remaining = static_cast<int>(total_choices);
      coord->prompt_group_counted.assign(prompts.size(), false);
    }

    std::vector<GenRequest> reqs;
    std::vector<std::shared_ptr<ApiSink>> sinks;
    reqs.reserve(total_choices);
    sinks.reserve(total_choices);
    const uint64_t base_seed = g.seed;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      for (int k = 0; k < n_choices; ++k) {
        const int c_idx = static_cast<int>(pi) * n_choices + k;
        GenRequest gk = g;
        gk.prompt = prompts[pi].tokens;
        if (c_idx > 0) {
          gk.seed = has_explicit_seed ? (base_seed + static_cast<uint64_t>(c_idx)) : random_seed();
          gk.sampler.seed = gk.seed;
        }
        Router router(false, false, false, stops, json(nullptr), false, false);
        auto sink = std::make_shared<ApiSink>(tok, std::move(router), false, stream, usage_chunk, resp_id, c.model_id,
                                              c_idx, static_cast<int>(pi), g.top_logprobs, do_echo,
                                              do_echo ? prompts[pi].echo_text : std::string(),
                                              do_echo ? prompts[pi].echo_tokens : std::vector<int32_t>{}, coord);
        reqs.push_back(std::move(gk));
        sinks.push_back(std::move(sink));
      }
    }
    return submit_multi(std::move(reqs), std::move(sinks), std::move(coord), false, stream, resp_id, created,
                        static_cast<int>(prompts.size()), is_closed);
  }

  HttpReply embeddings(const std::string& body, const std::function<bool()>& is_closed) {
    if (is_closed && is_closed()) return error_reply(499, "client closed request");
    const BackendInfo& bi = s.backend().info();
    if (!bi.embeddings || bi.n_embd <= 0) {
      return error_reply(501, "embeddings are not supported by this backend", "invalid_request_error");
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

    std::string enc_fmt = "float";
    if (j.contains("encoding_format") && !j["encoding_format"].is_null()) {
      if (!j["encoding_format"].is_string())
        throw ApiError(400, "encoding_format must be 'float' or 'base64'", "invalid_request_error", "encoding_format");
      enc_fmt = j["encoding_format"].get<std::string>();
      if (enc_fmt != "float" && enc_fmt != "base64")
        throw ApiError(400, "encoding_format must be 'float' or 'base64'", "invalid_request_error", "encoding_format");
    }
    int dims = bi.n_embd;
    if (j.contains("dimensions") && !j["dimensions"].is_null()) {
      dims = num_int(j, "dimensions", bi.n_embd);
      if (dims < 1 || dims > bi.n_embd) {
        throw ApiError(400, std::format("dimensions must be in [1, {}]", bi.n_embd),
                       "invalid_request_error", "dimensions");
      }
    }

    const int32_t max_v = active_vocab();
    auto parse_toks = [&](const json& arr) -> std::vector<int32_t> {
      std::vector<int32_t> out;
      out.reserve(arr.size());
      for (const auto& x : arr) {
        if (!x.is_number_integer())
          throw ApiError(400, "input token array must contain integers", "invalid_request_error", "input");
        if (x.is_number_unsigned()) {
          const uint64_t u = x.get<uint64_t>();
          if (u >= static_cast<uint64_t>(max_v))
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", u, max_v),
                           "invalid_request_error", "input");
          out.push_back(static_cast<int32_t>(u));
        } else {
          const int64_t v = x.get<int64_t>();
          if (v < 0 || v >= max_v)
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", v, max_v),
                           "invalid_request_error", "input");
          out.push_back(static_cast<int32_t>(v));
        }
      }
      if (out.empty()) throw ApiError(400, "embedding input must not be empty", "invalid_request_error", "input");
      return out;
    };
    auto encode_str = [&](const std::string& str) -> std::vector<int32_t> {
      auto ids = tok.encode(str, true);
      if (ids.empty()) throw ApiError(400, "embedding input must not be empty", "invalid_request_error", "input");
      maybe_prepend_bos(ids);
      for (int32_t tid : ids) {
        if (tid < 0 || tid >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", tid, max_v),
                         "invalid_request_error", "input");
      }
      return ids;
    };

    const json& inp = j["input"];
    std::vector<std::vector<int32_t>> inputs;
    if (inp.is_string()) {
      inputs.push_back(encode_str(inp.get<std::string>()));
    } else if (inp.is_array()) {
      if (inp.empty()) throw ApiError(400, "input must not be empty", "invalid_request_error", "input");
      if (inp[0].is_string()) {
        if (inp.size() > 64u) throw ApiError(400, "embedding batch size must be <= 64", "invalid_request_error", "input");
        inputs.reserve(inp.size());
        for (const auto& el : inp) {
          if (!el.is_string()) throw ApiError(400, "input array must contain homogeneous strings or token arrays", "invalid_request_error", "input");
          inputs.push_back(encode_str(el.get<std::string>()));
        }
      } else if (inp[0].is_array()) {
        if (inp.size() > 64u) throw ApiError(400, "embedding batch size must be <= 64", "invalid_request_error", "input");
        inputs.reserve(inp.size());
        for (const auto& el : inp) {
          if (!el.is_array()) throw ApiError(400, "input array must contain homogeneous strings or token arrays", "invalid_request_error", "input");
          inputs.push_back(parse_toks(el));
        }
      } else if (inp[0].is_number_integer()) {
        inputs.push_back(parse_toks(inp));
      } else {
        throw ApiError(400, "input must be a string, array of strings, token array, or array of token arrays",
                       "invalid_request_error", "input");
      }
    } else {
      throw ApiError(400, "input must be a string, array of strings, token array, or array of token arrays",
                     "invalid_request_error", "input");
    }

    json data = json::array();
    int64_t total_toks = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (is_closed && is_closed()) return error_reply(499, "client closed request");
      std::vector<float> vec;
      std::string err;
      if (!s.embed(inputs[i], vec, err, is_closed)) {
        if (err == "client disconnected") return error_reply(499, "client closed request");
        const int st_code = (err.find("exceeds max_context") != std::string::npos ||
                             err.find("must not be empty") != std::string::npos ||
                             err.find("outside") != std::string::npos)
                                ? 400
                                : 503;
        return error_reply(st_code, err, st_code >= 500 ? "server_error" : "invalid_request_error");
      }
      total_toks += static_cast<int64_t>(inputs[i].size());
      if (static_cast<int>(vec.size()) > dims) {
        vec.resize(static_cast<size_t>(dims));
        double norm2 = 0.0;
        for (float v : vec) norm2 += static_cast<double>(v) * static_cast<double>(v);
        if (norm2 > 0.0) {
          const double inv = 1.0 / std::sqrt(norm2);
          for (float& v : vec) v = static_cast<float>(static_cast<double>(v) * inv);
        }
      }
      json emb_val;
      if (enc_fmt == "base64") {
        std::vector<uint8_t> le_bytes(vec.size() * 4u);
        for (size_t k = 0; k < vec.size(); ++k) {
          uint32_t bits = 0;
          std::memcpy(&bits, &vec[k], 4);
          le_bytes[k * 4u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
          le_bytes[k * 4u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
          le_bytes[k * 4u + 2u] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
          le_bytes[k * 4u + 3u] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
        }
        emb_val = base64_encode_bytes(le_bytes.data(), le_bytes.size());
      } else {
        emb_val = json::array();
        for (float v : vec) emb_val.push_back(v);
      }
      data.push_back({{"object", "embedding"}, {"index", static_cast<int>(i)}, {"embedding", std::move(emb_val)}});
    }
    json out = {{"object", "list"},
                {"data", std::move(data)},
                {"model", c.model_id},
                {"usage", {{"prompt_tokens", total_toks}, {"total_tokens", total_toks}}}};
    return HttpReply{200, "application/json", dumps_json(out)};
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

    if (j.contains("model") && !j["model"].is_null()) {
      if (!j["model"].is_string() || j["model"].get<std::string>().empty()) {
        throw ApiError(400, "model must be a non-empty string", "invalid_request_error", "model");
      }
      const std::string want_model = j["model"].get<std::string>();
      if (want_model != c.model_id) {
        return ResponsesResult{
            HttpReply{404, "application/json",
                      dumps_json(json{{"error",
                                       {{"message", "model '" + want_model + "' not found"},
                                        {"type", "invalid_request_error"},
                                        {"param", "model"},
                                        {"code", "model_not_found"}}}})},
            nullptr, nullptr, 0};
      }
    }
    const std::string active_model = c.model_id;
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
        prev_entry = resp_store->get(prev_id);
        if (!prev_entry.has_value()) {
          throw ApiError(400, "previous_response_id '" + prev_id + "' not found", "invalid_request_error", "previous_response_id");
        }
        if (!prev_entry->model_id.empty() && prev_entry->model_id != active_model) {
          throw ApiError(400,
                         "previous_response_id '" + prev_id + "' belongs to model '" + prev_entry->model_id +
                             "', not active model '" + active_model + "'",
                         "invalid_request_error", "previous_response_id");
        }
      }
    }

    // AX P1-7: Keep ephemeral per-request `instructions` strictly out of `ResponseStore` history so it never leaks
    // into subsequent `previous_response_id` turns and never strips real `system` messages from the conversation.
    json msgs = json::array();
    std::string new_inst;
    if (j.contains("instructions") && !j["instructions"].is_null()) {
      if (!j["instructions"].is_string())
        throw ApiError(400, "instructions must be a string", "invalid_request_error", "instructions");
      new_inst = j["instructions"].get<std::string>();
    }
    if (prev_entry.has_value() && prev_entry->history_messages.is_array()) {
      for (const auto& pm : prev_entry->history_messages) {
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
    json chat_msgs = json::array();
    if (!new_inst.empty()) chat_msgs.push_back({{"role", "system"}, {"content", new_inst}});
    for (auto& m : msgs) chat_msgs.push_back(std::move(m));
    json cb = {{"model", active_model}, {"messages", std::move(chat_msgs)}, {"stream", stream}};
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
      if (store_resp) {
        json amsg = {{"role", "assistant"}, {"content", output_text}};
        if (!reasoning_text.empty()) amsg["reasoning_content"] = reasoning_text;
        if (!assistant_tcs.empty()) amsg["tool_calls"] = std::move(assistant_tcs);
        history_base.push_back(std::move(amsg));
        resp_store->put(resp_id, active_model, resp, std::move(history_base));
      }
      return ResponsesResult{HttpReply{200, "application/json", dumps_json(resp)}, nullptr, nullptr, cr.request};
    }

    // Streaming Responses API SSE state machine.
    // Maintains ordered OutputItems so transitions like `Text A -> Tool call -> Text B` cleanly close each
    // preceding item with its own isolated buffer and emit strictly monotonic output_index values (0, 1, 2...).
    struct RespStreamState {
      enum class ItemKind : uint8_t { Reasoning, Message, FunctionCall };
      struct OutputItem {
        ItemKind kind = ItemKind::Message;
        int output_index = 0;
        std::string item_id;
        std::string text;      // reasoning text or message text
        std::string call_id;   // FunctionCall only
        std::string name;      // FunctionCall only
        std::string args;      // FunctionCall only
        bool closed = false;
        std::string final_status = "completed";
      };

      std::string resp_id;
      std::string prev_id;
      std::string model;
      int64_t created_at = 0;
      json metadata;
      bool store_resp = true;
      json history_base;
      std::shared_ptr<ResponseStore> store;
      std::weak_ptr<EventQueue> queue;
      int seq = 0;
      bool started = false;
      bool finished = false;
      bool saw_finish_reason = false;
      std::vector<OutputItem> items;
      int open_reasoning_idx = -1;
      int open_message_idx = -1;
      int last_active_output_idx = -1;
      std::map<int, int> fc_slot_to_item_idx;
      std::string all_output_text;
      std::string all_reasoning_text;
      std::string status = "completed";
      std::string incomplete_reason = "max_output_tokens";
      int64_t in_tok = 0, out_tok = 0, cached_tok = 0, reason_tok = 0;

      std::string frame(const char* ev_name, json payload) {
        payload["sequence_number"] = seq++;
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
                    {"output_text", all_output_text},
                    {"metadata", metadata}};
      }

      static json build_item_json(const OutputItem& it, const char* st) {
        if (it.kind == ItemKind::Reasoning) {
          return json{{"id", it.item_id},
                      {"type", "reasoning"},
                      {"status", st},
                      {"summary", json::array({json{{"type", "summary_text"}, {"text", it.text}}})}};
        }
        if (it.kind == ItemKind::Message) {
          return json{{"id", it.item_id},
                      {"type", "message"},
                      {"status", st},
                      {"role", "assistant"},
                      {"content", json::array({json{{"type", "output_text"},
                                                    {"text", it.text},
                                                    {"annotations", json::array()}}})}};
        }
        return json{{"id", it.item_id},
                    {"type", "function_call"},
                    {"status", st},
                    {"call_id", it.call_id},
                    {"name", it.name},
                    {"arguments", it.args}};
      }

      void close_item(int idx, const char* st, std::string& out) {
        if (idx < 0 || idx >= static_cast<int>(items.size())) return;
        OutputItem& it = items[static_cast<size_t>(idx)];
        if (it.closed) return;
        it.closed = true;
        it.final_status = st;
        if (it.kind == ItemKind::Message) {
          out += frame("response.output_text.done",
                       {{"type", "response.output_text.done"},
                        {"item_id", it.item_id},
                        {"output_index", it.output_index},
                        {"content_index", 0},
                        {"text", it.text}});
          out += frame("response.content_part.done",
                       {{"type", "response.content_part.done"},
                        {"item_id", it.item_id},
                        {"output_index", it.output_index},
                        {"content_index", 0},
                        {"part", {{"type", "output_text"}, {"text", it.text}, {"annotations", json::array()}}}});
          if (open_message_idx == idx) open_message_idx = -1;
        } else if (it.kind == ItemKind::FunctionCall) {
          out += frame("response.function_call_arguments.done",
                       {{"type", "response.function_call_arguments.done"},
                        {"item_id", it.item_id},
                        {"output_index", it.output_index},
                        {"arguments", it.args}});
        } else if (it.kind == ItemKind::Reasoning) {
          if (open_reasoning_idx == idx) open_reasoning_idx = -1;
        }
        out += frame("response.output_item.done",
                     {{"type", "response.output_item.done"},
                      {"output_index", it.output_index},
                      {"item", build_item_json(it, st)}});
      }

      void close_open_non_reasoning(std::string& out) {
        if (open_message_idx >= 0) close_item(open_message_idx, "completed", out);
        for (size_t i = 0; i < items.size(); ++i) {
          if (items[i].kind == ItemKind::FunctionCall && !items[i].closed) {
            close_item(static_cast<int>(i), "completed", out);
          }
        }
      }

      void close_open_non_message(std::string& out) {
        if (open_reasoning_idx >= 0) close_item(open_reasoning_idx, "completed", out);
        for (size_t i = 0; i < items.size(); ++i) {
          if (items[i].kind == ItemKind::FunctionCall && !items[i].closed) {
            close_item(static_cast<int>(i), "completed", out);
          }
        }
      }

      void close_open_non_tool(std::string& out) {
        if (open_reasoning_idx >= 0) close_item(open_reasoning_idx, "completed", out);
        if (open_message_idx >= 0) close_item(open_message_idx, "completed", out);
      }

      void ensure_started(std::string& out) {
        if (started) return;
        started = true;
        out += frame("response.created", {{"type", "response.created"}, {"response", base_response("in_progress", json::array())}});
        out += frame("response.in_progress", {{"type", "response.in_progress"}, {"response", base_response("in_progress", json::array())}});
      }

      void finalize(std::string& out) {
        if (finished) return;
        finished = true;
        ensure_started(out);
        auto q_sp = queue.lock();
        const bool was_cancelled = (q_sp && (q_sp->cancelled() || q_sp->gone())) || !saw_finish_reason;
        if (was_cancelled) {
          status = "incomplete";
          incomplete_reason = "cancelled";
        }
        const bool is_incomplete = (status == "incomplete");
        int truncated_idx = last_active_output_idx;
        if (truncated_idx < 0 && !items.empty()) truncated_idx = static_cast<int>(items.size()) - 1;
        auto item_status = [&](int out_idx) -> const char* {
          return (is_incomplete && out_idx == truncated_idx) ? "incomplete" : "completed";
        };
        json final_output = json::array();
        json assistant_tcs = json::array();
        for (size_t i = 0; i < items.size(); ++i) {
          if (!items[i].closed) {
            close_item(static_cast<int>(i), item_status(items[i].output_index), out);
          }
          final_output.push_back(build_item_json(items[i], items[i].final_status.c_str()));
          if (items[i].kind == ItemKind::FunctionCall) {
            assistant_tcs.push_back({{"id", items[i].call_id},
                                     {"type", "function"},
                                     {"function", {{"name", items[i].name}, {"arguments", items[i].args}}}});
          }
        }
        json done_resp = base_response(status.c_str(), final_output);
        done_resp["usage"] = {{"input_tokens", in_tok},
                              {"input_tokens_details", {{"cached_tokens", cached_tok}}},
                              {"output_tokens", out_tok},
                              {"output_tokens_details", {{"reasoning_tokens", reason_tok}}},
                              {"total_tokens", in_tok + out_tok}};
        if (!was_cancelled && store_resp && store) {
          json amsg = {{"role", "assistant"}, {"content", all_output_text}};
          if (!all_reasoning_text.empty()) amsg["reasoning_content"] = all_reasoning_text;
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
    st->store = resp_store;
    st->queue = cr.stream;
    st->in_tok = cr.prompt_tokens;

    auto mapper = [st](const std::string& ev) -> std::string {
      std::string out;
      if (ev == "[DONE]") {
        st->finalize(out);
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
        out += st->frame("error", {{"type", "error"}, {"error", chunk["error"]}});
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
      if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) {
        const std::string fr = ch["finish_reason"].get<std::string>();
        if (!fr.empty()) {
          st->saw_finish_reason = true;
          if (fr == "length") {
            st->status = "incomplete";
            st->incomplete_reason = "max_output_tokens";
          }
        }
      }
      if (!ch.contains("delta") || !ch["delta"].is_object()) return out;
      const json& dl = ch["delta"];
      if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string()) {
        const std::string rtxt = dl["reasoning_content"].get<std::string>();
        if (!rtxt.empty()) {
          if (st->open_reasoning_idx < 0) {
            st->close_open_non_reasoning(out);
            RespStreamState::OutputItem item;
            item.kind = RespStreamState::ItemKind::Reasoning;
            item.output_index = static_cast<int>(st->items.size());
            item.item_id = "rs_" + random_hex(12);
            out += st->frame("response.output_item.added",
                             {{"type", "response.output_item.added"},
                              {"output_index", item.output_index},
                              {"item", {{"id", item.item_id}, {"type", "reasoning"}, {"status", "in_progress"}, {"summary", json::array()}}}});
            st->open_reasoning_idx = item.output_index;
            st->items.push_back(std::move(item));
          }
          auto& ritem = st->items[static_cast<size_t>(st->open_reasoning_idx)];
          ritem.text += rtxt;
          st->all_reasoning_text += rtxt;
          st->last_active_output_idx = ritem.output_index;
          out += st->frame("response.reasoning_summary_text.delta",
                           {{"type", "response.reasoning_summary_text.delta"},
                            {"item_id", ritem.item_id},
                            {"output_index", ritem.output_index},
                            {"summary_index", 0},
                            {"delta", rtxt}});
        }
      }
      if (dl.contains("content") && dl["content"].is_string()) {
        const std::string txt = dl["content"].get<std::string>();
        if (!txt.empty()) {
          if (st->open_message_idx < 0) {
            st->close_open_non_message(out);
            RespStreamState::OutputItem item;
            item.kind = RespStreamState::ItemKind::Message;
            item.output_index = static_cast<int>(st->items.size());
            item.item_id = "msg_" + random_hex(12);
            out += st->frame("response.output_item.added",
                             {{"type", "response.output_item.added"},
                              {"output_index", item.output_index},
                              {"item", {{"id", item.item_id}, {"type", "message"}, {"status", "in_progress"}, {"role", "assistant"}, {"content", json::array()}}}});
            out += st->frame("response.content_part.added",
                             {{"type", "response.content_part.added"},
                              {"item_id", item.item_id},
                              {"output_index", item.output_index},
                              {"content_index", 0},
                              {"part", {{"type", "output_text"}, {"text", ""}, {"annotations", json::array()}}}});
            st->open_message_idx = item.output_index;
            st->items.push_back(std::move(item));
          }
          auto& mitem = st->items[static_cast<size_t>(st->open_message_idx)];
          mitem.text += txt;
          st->all_output_text += txt;
          st->last_active_output_idx = mitem.output_index;
          out += st->frame("response.output_text.delta",
                           {{"type", "response.output_text.delta"},
                            {"item_id", mitem.item_id},
                            {"output_index", mitem.output_index},
                            {"content_index", 0},
                            {"delta", txt}});
        }
      }
      if (dl.contains("tool_calls") && dl["tool_calls"].is_array()) {
        for (const auto& tc : dl["tool_calls"]) {
          if (!tc.is_object()) continue;
          const int slot = tc.value("index", 0);
          auto it = st->fc_slot_to_item_idx.find(slot);
          if (it == st->fc_slot_to_item_idx.end()) {
            st->close_open_non_tool(out);
            RespStreamState::OutputItem fc;
            fc.kind = RespStreamState::ItemKind::FunctionCall;
            fc.output_index = static_cast<int>(st->items.size());
            fc.item_id = "fc_" + random_hex(12);
            fc.call_id = tc.value("id", "call_" + random_hex(8));
            if (tc.contains("function") && tc["function"].is_object()) {
              fc.name = tc["function"].value("name", "");
            }
            out += st->frame("response.output_item.added",
                             {{"type", "response.output_item.added"},
                              {"output_index", fc.output_index},
                              {"item",
                               {{"id", fc.item_id},
                                {"type", "function_call"},
                                {"status", "in_progress"},
                                {"call_id", fc.call_id},
                                {"name", fc.name},
                                {"arguments", ""}}}});
            const int idx = fc.output_index;
            st->items.push_back(std::move(fc));
            it = st->fc_slot_to_item_idx.emplace(slot, idx).first;
            st->last_active_output_idx = idx;
          }
          auto& fc_item = st->items[static_cast<size_t>(it->second)];
          if (!fc_item.closed && tc.contains("function") && tc["function"].is_object() &&
              tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
            const std::string part = tc["function"]["arguments"].get<std::string>();
            if (!part.empty()) {
              fc_item.args += part;
              st->last_active_output_idx = fc_item.output_index;
              out += st->frame("response.function_call_arguments.delta",
                               {{"type", "response.function_call_arguments.delta"},
                                {"item_id", fc_item.item_id},
                                {"output_index", fc_item.output_index},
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
    return Result{error_reply(e.status, e.what(), e.type, e.param), nullptr, 0, 0, nullptr};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: chat internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr};
  }
}

Api::Result Api::completions(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->completions(body, is_closed);
  } catch (const ApiError& e) {
    return Result{error_reply(e.status, e.what(), e.type, e.param), nullptr, 0, 0, nullptr};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: completions internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr};
  }
}

Api::ResponsesResult Api::responses(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->responses(body, is_closed);
  } catch (const ApiError& e) {
    return ResponsesResult{error_reply(e.status, e.what(), e.type, e.param), nullptr, nullptr, 0};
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

HttpReply Api::response_get_from_store(const ResponseStore* store, const std::string& id) {
  if (!store) {
    return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  }
  auto entry = store->get(id);
  if (!entry.has_value()) {
    return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  }
  return HttpReply{200, "application/json", dumps_json(entry->response_obj)};
}

HttpReply Api::response_delete_from_store(ResponseStore* store, const std::string& id) {
  if (!store || !store->erase(id)) {
    return error_reply(404, std::format("Response '{}' not found", id), "invalid_request_error", "response_id");
  }
  json out = {{"id", id}, {"object", "response.deleted"}, {"deleted", true}};
  return HttpReply{200, "application/json", dumps_json(out)};
}

HttpReply Api::response_get(const std::string& id) const {
  return response_get_from_store(impl_->resp_store.get(), id);
}

HttpReply Api::response_delete(const std::string& id) {
  return response_delete_from_store(impl_->resp_store.get(), id);
}

HttpReply Api::embeddings(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->embeddings(body, is_closed);
  } catch (const ApiError& e) {
    return error_reply(e.status, e.what(), e.type, e.param);
  } catch (const json::exception& e) {
    return error_reply(400, e.what(), "invalid_request_error");
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return error_reply(e.http_status, e.what(), etype);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: embeddings internal error: %s\n", e.what());
    return error_reply(500, "internal server error", "server_error");
  }
}

HttpReply Api::slots() const {
  const auto snap = impl_->s.slots_snapshot();
  json arr = json::array();
  for (const auto& sl : snap) {
    arr.push_back({{"id", sl.id},
                   {"id_task", static_cast<uint64_t>(sl.request_id)},
                   {"n_ctx", sl.n_ctx},
                   {"is_processing", sl.is_processing},
                   {"n_past", sl.n_past},
                   {"prompt_tokens", sl.prompt_tokens},
                   {"decoded_tokens", sl.decoded_tokens},
                   {"state", sl.state}});
  }
  return HttpReply{200, "application/json", dumps_json(arr)};
}

HttpReply Api::health() const {
  if (impl_->s.backend_faulted()) {
    return HttpReply{503, "application/json", R"({"status":"faulted"})"};
  }
  const BackendInfo& bi = impl_->s.backend().info();
  json h = {{"status", "ok"},
            {"loaded", true},
            {"model", impl_->c.model_id},
            {"max_context", bi.max_context},
            {"vision", bi.vision}};
  return HttpReply{200, "application/json", dumps_json(h)};
}

std::string Api::render_chat(const std::string& body) const {
  bool reasoning = false;
  return impl_->render(parse_json_bounded(body), reasoning, nullptr, nullptr);
}

int64_t Api::count_chat_tokens(const std::string& body) const {
  bool reasoning = false;
  std::vector<int32_t> toks;
  std::vector<VisionAttachment> images;
  (void)impl_->render(parse_json_bounded(body), reasoning, nullptr, &toks, &images);
  if (!images.empty()) {
    std::vector<VisionEmbedSpan> spans;
    std::string mm_err;
    int mm_status = 0;
    if (!impl_->s.backend_mut().prepare_multimodal_prompt(toks, images, spans, mm_err, &mm_status)) {
      const int st = classify_multimodal_error_status(mm_status, mm_err);
      const std::string msg = mm_err.empty() ? "failed to prepare multimodal prompt" : mm_err;
      if (st == 503) throw ResourceExhaustedError(-1, msg);
      throw RequestError(-1, msg, st);
    }
  }
  return static_cast<int64_t>(toks.size());
}

std::string Api::render_tool_gbnf(const std::string& tools_json, const std::string& only, bool parallel) const {
  const json ts = parse_json_bounded(tools_json);
  return impl_->tool_gbnf(ts, only, parallel);
}

std::string Api::render_auto_tool_response_format_gbnf(const std::string& tools_json,
                                                       const std::string& response_format_json,
                                                       bool parallel) const {
  const json ts = parse_json_bounded(tools_json);
  const json rf = parse_json_bounded(response_format_json);
  std::string rf_gbnf;
  const std::string type = rf.value("type", "json_object");
  if (type == "json_object") {
    rf_gbnf = json_object_gbnf();
  } else if (type == "json_schema" && rf.contains("json_schema") && rf["json_schema"].contains("schema")) {
    rf_gbnf = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
  } else {
    rf_gbnf = json_schema_to_gbnf(rf.dump());
  }
  return impl_->union_auto_tool_rf_gbnf(ts, rf_gbnf, parallel);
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
bool Api::supports_vision() const { return impl_->s.backend().info().vision; }

#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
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
          {"dry_multiplier", cfg.dry_multiplier}}}}},
      {"total_slots", total_slots},
      {"chat_template", impl_->tmpl ? impl_->tmpl->source() : std::string()},
      {"model_path", cfg.model_path},
      {"model_alias", cfg.model_id},
      {"modalities", {{"vision", bi.vision}, {"audio", false}}},
      {"build_info", std::format("{} ({})", CX_BRAND_SLUG, bi.name)},
  };
  return HttpReply{200, "application/json", dumps_json(p)};
}

HttpReply Api::models() const {
  json m = {{"object", "list"},
            {"data", json::array({json{{"id", impl_->c.model_id},
                                       {"object", "model"},
                                       {"created", unix_now()},
                                       {"owned_by", CX_BRAND_SLUG},
                                       {"loaded", true}}})}};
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
  json m = {{"id", impl_->c.model_id},
            {"object", "model"},
            {"created", unix_now()},
            {"owned_by", CX_BRAND_SLUG},
            {"loaded", true}};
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
  // Prometheus scrapers discard non-200 bodies; always return 200 so vx_up 0 and fault counters are ingested.
  return HttpReply{200, "text/plain; version=0.0.4; charset=utf-8", std::move(out)};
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
    const auto ids = impl_->tok.encode(text, parse_sp);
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
      impl_->cancel_request(j["request"].get<uint64_t>());
    } else {
      const int64_t id = j["request"].get<int64_t>();
      if (id < 0) return error_reply(400, "request id must be >= 0");
      impl_->cancel_request(static_cast<uint64_t>(id));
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
