#include "serve/http_server.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "core/error.h"
#include "serve/anthropic.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sha256.h"
#include "serve/webui_html.h"

namespace vx::serve {

bool is_loopback(const std::string& host) {
  std::string h;
  h.reserve(host.size());
  for (unsigned char ch : host) h.push_back(static_cast<char>(std::tolower(ch)));
  if (h == "localhost" || h == "::1" || h == "[::1]") return true;
  if (h.rfind("127.", 0) == 0) {
    int dots = 0, cur = -1;
    for (size_t i = 4; i < h.size(); ++i) {
      const char ch = h[i];
      if (ch == '.') {
        if (cur < 0 || cur > 255 || ++dots > 2) return false;
        cur = -1;
      } else if (ch >= '0' && ch <= '9') {
        cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
        if (cur > 255) return false;
      } else {
        return false;
      }
    }
    return dots == 2 && cur >= 0 && cur <= 255;
  }
  return false;
}

namespace {
int probe_bind_os_error(const std::string& bind_host, int port) {
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string port_s = std::to_string(port);
  struct addrinfo* res = nullptr;
  const char* host_p = bind_host.empty() ? nullptr : bind_host.c_str();
  if (::getaddrinfo(host_p, port_s.c_str(), &hints, &res) != 0 || !res) {
#if defined(_WIN32)
    return static_cast<int>(::WSAGetLastError());
#else
    return errno;
#endif
  }
  int captured = 0;
  for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    socket_t s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (s == INVALID_SOCKET) {
#if defined(_WIN32)
      captured = static_cast<int>(::WSAGetLastError());
#else
      captured = errno;
#endif
      continue;
    }
    const int rc = ::bind(s, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen));
    if (rc != 0) {
#if defined(_WIN32)
      captured = static_cast<int>(::WSAGetLastError());
      ::closesocket(s);
#else
      captured = errno;
      ::close(s);
#endif
      break;
    }
#if defined(_WIN32)
    ::closesocket(s);
#else
    ::close(s);
#endif
  }
  ::freeaddrinfo(res);
  return captured;
}

std::string format_bind_failure(const std::string& host, int port, int os_err) {
  const std::string addr = port > 0 ? std::format("{}:{}", host, port) : host;
  const int alt_port = (port > 0 && port < 65535) ? (port + 1) : 8081;
#if defined(_WIN32)
  if (os_err == WSAEADDRINUSE) {
    return std::format("cannot bind {}: address already in use (another process is using port {}; try --port {})",
                       addr, port, alt_port);
  }
  if (os_err == WSAEACCES) {
    return std::format("cannot bind {}: permission denied (port may be reserved or excluded by OS; try --port {})",
                       addr, (port > 0 && port < 1024) ? 8080 : alt_port);
  }
  if (os_err == WSAEADDRNOTAVAIL) {
    return std::format("cannot bind {}: address not available on local interfaces (verify --host or use 127.0.0.1 / 0.0.0.0)",
                       addr);
  }
  if (os_err != 0) {
    return std::format("cannot bind {}: Winsock error {} (check --host and --port)", addr, os_err);
  }
#else
  if (os_err == EADDRINUSE) {
    return std::format("cannot bind {}: address already in use (another process is using port {}; try --port {})",
                       addr, port, alt_port);
  }
  if (os_err == EACCES) {
    return std::format("cannot bind {}: permission denied (privileged port or socket policy; try --port {})",
                       addr, (port > 0 && port < 1024) ? 8080 : alt_port);
  }
  if (os_err == EADDRNOTAVAIL) {
    return std::format("cannot bind {}: address not available on local interfaces (verify --host or use 127.0.0.1 / 0.0.0.0)",
                       addr);
  }
  if (os_err != 0) {
    return std::format("cannot bind {}: {} (errno={})", addr, std::strerror(os_err), os_err);
  }
#endif
  return std::format("cannot bind {} (port may be in use; try --port {})", addr, alt_port);
}

bool valid_port_str(std::string_view p) {
  if (p.empty() || p.size() > 5) return false;
  unsigned val = 0;
  for (char ch : p) {
    if (ch < '0' || ch > '9') return false;
    val = val * 10u + static_cast<unsigned>(ch - '0');
  }
  return val <= 65535u;
}
std::string strip_host_port(std::string h) {
  if (h.empty()) return {};
  if (h.front() == '[') {
    const size_t rb = h.find(']');
    if (rb == std::string::npos) return {};
    if (rb + 1 == h.size()) return h.substr(0, rb + 1);
    if (h[rb + 1] == ':' && valid_port_str(std::string_view(h).substr(rb + 2))) return h.substr(0, rb + 1);
    return {};  // rejects forged suffixes like "[::1].evil.com" or non-numeric ports
  }
  const size_t colon = h.rfind(':');
  if (colon != std::string::npos && h.find(':') == colon) {
    if (!valid_port_str(std::string_view(h).substr(colon + 1))) return {};
    return h.substr(0, colon);
  }
  return h;
}
std::string media_type_essence(std::string_view ct) {
  const size_t semi = ct.find(';');
  if (semi != std::string_view::npos) ct = ct.substr(0, semi);
  while (!ct.empty() && (ct.front() == ' ' || ct.front() == '\t')) ct.remove_prefix(1);
  while (!ct.empty() && (ct.back() == ' ' || ct.back() == '\t')) ct.remove_suffix(1);
  std::string out;
  out.reserve(ct.size());
  for (unsigned char ch : ct) out.push_back(static_cast<char>(std::tolower(ch)));
  return out;
}
// constant-time comparison over fixed-length SHA-256 digests (no length-modulo timing leak)
bool same_key(const std::string& a, const std::string& b) {
  const std::string ha = sha256_hex(a.data(), a.size());
  const std::string hb = sha256_hex(b.data(), b.size());
  volatile uint8_t d = static_cast<uint8_t>(ha.size() ^ hb.size());
  const size_t n = std::min(ha.size(), hb.size());
  for (size_t i = 0; i < n; ++i) d = static_cast<uint8_t>(d | (static_cast<uint8_t>(ha[i]) ^ static_cast<uint8_t>(hb[i])));
  return d == 0;
}
bool accepts_html(const httplib::Request& req) {
  const std::string acc = req.get_header_value("Accept");
  if (acc.empty()) return false;
  std::string lo;
  lo.reserve(acc.size());
  for (unsigned char ch : acc) lo.push_back(static_cast<char>(std::tolower(ch)));
  return lo.find("text/html") != std::string::npos;
}
// Exact same-origin check (RFC 6454): compares `Origin` (`http://host[:port]` or `https://host[:port]`)
// against the request `Host` header (normalized lowercase + default port elision) so same-origin browser
// WebUI requests succeed even when `cors_allow_origin == ""`, while all cross-origin browser requests stay blocked.
bool is_same_origin(std::string_view origin_hdr, std::string_view raw_host) {
  if (origin_hdr.empty() || raw_host.empty()) return false;
  const size_t sep = origin_hdr.find("://");
  if (sep == std::string_view::npos) return false;
  std::string scheme;
  scheme.reserve(sep);
  for (size_t i = 0; i < sep; ++i) scheme.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(origin_hdr[i]))));
  if (scheme != "http" && scheme != "https") return false;
  const std::string_view auth = origin_hdr.substr(sep + 3);
  if (auth.empty()) return false;
  for (unsigned char ch : auth) {
    if (ch <= 0x20u || ch == 0x7fu || ch == '/' || ch == '?' || ch == '#' || ch == '@' || ch == '\\') return false;
  }
  auto normalize_authority = [&](std::string_view a) -> std::string {
    std::string lo;
    lo.reserve(a.size());
    for (unsigned char ch : a) lo.push_back(static_cast<char>(std::tolower(ch)));
    const std::string def_port = (scheme == "https") ? ":443" : ":80";
    if (lo.size() > def_port.size() && lo.ends_with(def_port)) {
      const size_t cut = lo.size() - def_port.size();
      if (lo.front() == '[') {
        if (cut > 0 && lo[cut - 1] == ']') lo.resize(cut);
      } else if (lo.find(':') == cut) {
        lo.resize(cut);
      }
    }
    return lo;
  };
  return normalize_authority(auth) == normalize_authority(raw_host);
}

// Bounded SAX extractor for Router Mode: reads only top-level string `"model"` without allocating a DOM,
// enforcing strict depth/key/node bounds and stopping immediately after top-level `"model"` is read.
struct BoundedModelSax final : nlohmann::json::json_sax_t {
  static constexpr int kMaxDepth = 64;
  static constexpr size_t kMaxObjectKeys = 2048;
  static constexpr size_t kMaxTotalObjectKeys = 65536;
  static constexpr size_t kMaxTotalNodes = 524288;

  int depth = 0;
  bool root_seen = false;
  bool want_model_val = false;
  size_t total_nodes = 0;
  size_t total_keys = 0;
  std::vector<size_t> obj_key_counts;
  std::string model;

  bool bump_node() { return ++total_nodes <= kMaxTotalNodes; }

  bool consume_scalar() {
    if (!root_seen) return false;
    if (want_model_val && depth == 1) model.clear();
    want_model_val = false;
    return bump_node();
  }

  bool null() override { return consume_scalar(); }
  bool boolean(bool) override { return consume_scalar(); }
  bool number_integer(number_integer_t) override { return consume_scalar(); }
  bool number_unsigned(number_unsigned_t) override { return consume_scalar(); }
  bool number_float(number_float_t, const string_t&) override { return consume_scalar(); }
  bool binary(binary_t&) override { return consume_scalar(); }

  bool string(string_t& val) override {
    if (!root_seen) return false;
    if (!bump_node()) return false;
    if (want_model_val && depth == 1) {
      model = std::move(val);
    }
    want_model_val = false;
    return true;
  }

  bool start_object(std::size_t) override {
    if (!root_seen) {
      root_seen = true;
    } else {
      if (want_model_val && depth == 1) model.clear();
      want_model_val = false;
    }
    if (++depth > kMaxDepth || !bump_node()) return false;
    obj_key_counts.push_back(0);
    return true;
  }

  bool key(string_t& val) override {
    if (obj_key_counts.empty()) return false;
    if (++obj_key_counts.back() > kMaxObjectKeys) return false;
    if (++total_keys > kMaxTotalObjectKeys) return false;
    if (!bump_node()) return false;
    want_model_val = (depth == 1 && val == "model");
    return true;
  }

  bool end_object() override {
    want_model_val = false;
    if (depth <= 0 || obj_key_counts.empty()) return false;
    obj_key_counts.pop_back();
    --depth;
    return true;
  }

  bool start_array(std::size_t) override {
    if (!root_seen) return false;
    if (want_model_val && depth == 1) model.clear();
    want_model_val = false;
    return ++depth <= kMaxDepth && bump_node();
  }

  bool end_array() override {
    want_model_val = false;
    if (depth <= 0) return false;
    --depth;
    return true;
  }

  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception&) override {
    model.clear();
    return false;
  }
};

std::string extract_top_level_model_bounded(std::string_view body) {
  if (body.empty()) return {};
  BoundedModelSax sax;
  sax.obj_key_counts.reserve(16);
  bool ok = false;
  try {
    ok = nlohmann::json::sax_parse(body.begin(), body.end(), &sax);
  } catch (...) {
    return {};
  }
  if (!ok || !sax.root_seen || sax.depth != 0) return {};
  return sax.model;
}
}  // namespace

struct HttpServer::Impl {
  // Short-held mutex guarding only pointer/refcount state (NEVER held across inference or swap I/O,
  // eliminating shared_mutex writer starvation of /health and /v1/cancel and shutdown UAF races).
  mutable std::mutex state_mu;
  std::condition_variable inflight_cv;
  std::condition_variable load_cv;  // wakes swap/load/unload waiters once initial startup load finishes
  std::mutex swap_mu;  // serializes initial startup load + POST /v1/models/swap, /load, /unload calls
  Api* active_api = nullptr;  // nullptr while loading, swapping, unloaded, or shutting down
  Api* cancel_api = nullptr;  // stays valid until inflight == 0 so /v1/cancel and shutdown can cancel active work safely
  int inflight = 0;
  int max_concurrent_req = 32;
  bool shutting_down = false;
  bool loading = false;
  bool swapping = false;
  std::string pending_model;
  std::vector<HttpModelEntry> catalog;
  std::shared_ptr<ResponseStore> resp_store = make_response_store();
  HttpServer::SwapFn swap_fn;
  HttpServer::UnloadFn unload_fn;
  HttpConfig c;
  httplib::Server svr;
  std::thread th;
  int bound = 0;
  std::mutex log_mu;
  std::ofstream log;

  Impl(Api* a, const HttpConfig& cfg) : active_api(a), cancel_api(a), c(cfg) {
    if (a) a->set_response_store(resp_store);
    svr.set_tcp_nodelay(true);
  }

  struct ApiLease {
    Impl* owner = nullptr;
    Api* api = nullptr;
    ApiLease() = default;
    ApiLease(Impl* o, Api* a) : owner(o), api(a) {}
    ApiLease(const ApiLease&) = delete;
    ApiLease& operator=(const ApiLease&) = delete;
    ApiLease(ApiLease&& o) noexcept : owner(o.owner), api(o.api) { o.owner = nullptr; o.api = nullptr; }
    ApiLease& operator=(ApiLease&& o) noexcept {
      if (this != &o) {
        if (owner && api) {
          std::lock_guard lk(owner->state_mu);
          if (--owner->inflight == 0) owner->inflight_cv.notify_all();
        }
        owner = o.owner;
        api = o.api;
        o.owner = nullptr;
        o.api = nullptr;
      }
      return *this;
    }
    ~ApiLease() {
      if (owner && api) {
        std::lock_guard lk(owner->state_mu);
        if (--owner->inflight == 0) owner->inflight_cv.notify_all();
      }
    }
    explicit operator bool() const { return api != nullptr; }
  };

  // Holds an `ApiLease` for the FULL lifetime of an active SSE/NDJSON stream so concurrent hot-swaps
  // wait cleanly on `inflight == 0` instead of tearing down or cancelling the scheduler mid-stream!
  struct StreamLeaseGuard {
    ApiLease lease;
    explicit StreamLeaseGuard(ApiLease&& l) : lease(std::move(l)) {}
    ~StreamLeaseGuard() { release(); }
    void release() { lease = ApiLease{}; }
    StreamLeaseGuard(const StreamLeaseGuard&) = delete;
    StreamLeaseGuard& operator=(const StreamLeaseGuard&) = delete;
  };

  ApiLease acquire_api(bool allow_during_drain = false, bool* out_busy = nullptr, bool exempt_overload = false) {
    if (out_busy) *out_busy = false;
    std::lock_guard lk(state_mu);
    Api* a = allow_during_drain ? cancel_api : active_api;
    if (!a) return {};
    if (!exempt_overload && max_concurrent_req > 0 && inflight >= max_concurrent_req) {
      if (out_busy) *out_busy = true;
      return {};
    }
    ++inflight;
    return ApiLease(this, a);
  }

  static std::string json_error(std::string_view msg, std::string_view type = "server_error") {
    nlohmann::json j = {{"error", {{"message", sanitize_log_field(msg)}, {"type", std::string(type)}}}};
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  }

  static std::string sanitize_log_field(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
      if (ch < 0x20u || ch == 0x7fu) out.push_back('?');
      else out.push_back(static_cast<char>(ch));
    }
    return out;
  }

  void access(const httplib::Request& req, int status, double ms) {
    if (!log.is_open() && !c.verbose) return;
    const std::string line = std::format("{} {} {} {} {:.1f}ms\n",
                                         std::chrono::system_clock::now().time_since_epoch().count(),
                                         sanitize_log_field(req.remote_addr),
                                         sanitize_log_field(req.method) + " " + sanitize_log_field(req.path),
                                         status, ms);
    std::lock_guard lk(log_mu);
    if (log.is_open()) {
      log << line;
      log.flush();
    }
    if (c.verbose) {
      std::fprintf(stderr, "[http] %s %s -> %d (%.1fms)\n",
                   sanitize_log_field(req.method).c_str(), sanitize_log_field(req.path).c_str(), status, ms);
    }
  }

  static void reply(httplib::Response& res, const HttpReply& r) {
    res.status = r.status;
    res.set_content(r.body, r.content_type);
  }

  // A streaming reply: SSE events pulled from the request's queue on this connection's thread. A failed write = the
  // client is gone: the queue is marked and the scheduler cancels the request at the next window boundary.
  static void stream(httplib::Response& res, const Api::Result& r, std::function<bool()> is_closed = {},
                     std::shared_ptr<StreamLeaseGuard> sg = nullptr) {
    auto q = r.stream;
    auto idle_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-VX-Request", std::to_string(r.request));
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [q, idle_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 200, timed_out)) {
            *idle_ticks = 0;
            std::string batch;
            batch.reserve(std::max<size_t>(256u, ev.size() + 8u));
            bool done = false;
            for (;;) {
              batch.append("data: ");
              batch.append(ev);
              batch.append("\n\n");
              if (ev == "[DONE]") {
                done = true;
                break;
              }
              if (batch.size() >= 65536u) break;
              bool nb_to = false;
              if (!q->pop(ev, 0, nb_to)) {
                if (!nb_to) done = true;  // closed without [DONE] (cancelled)
                break;
              }
            }
            if (!sink.write(batch.data(), batch.size())) {
              q->client_gone();
              return false;
            }
            if (done) sink.done();
            return true;
          }
          if (!timed_out) {  // closed without [DONE] (cancelled)
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          if (++(*idle_ticks) >= 5) {
            *idle_ticks = 0;
            static const std::string ping = ": ping\n\n";  // SSE comment keeps proxies and idle checks quiet
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, sg](bool success) {
          if (!success) q->client_gone();
          if (sg) sg->release();
        });
  }

  // Ollama's streaming form: one JSON object per line (application/x-ndjson), converted from the OpenAI events
  static void stream_lines(httplib::Response& res, const OllamaResult& o, std::function<bool()> is_closed = {},
                           std::shared_ptr<StreamLeaseGuard> sg = nullptr) {
    auto q = o.stream;
    auto conv = o.line;
    res.status = 200;
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [q, conv, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 200, timed_out)) {
            if (ev == "[DONE]") {
              const std::string l = conv(ev);
              if (!l.empty()) {
                const std::string line = l + "\n";
                if (!sink.write(line.data(), line.size())) {
                  q->client_gone();
                  return false;
                }
              }
              sink.done();
              return true;
            }
            const std::string l = conv(ev);
            if (!l.empty()) {
              const std::string line = l + "\n";
              if (!sink.write(line.data(), line.size())) {
                q->client_gone();
                return false;
              }
            }
            return true;
          }
          if (!timed_out) {
            const std::string l = conv("[DONE]");
            if (!l.empty()) {
              const std::string line = l + "\n";
              if (!sink.write(line.data(), line.size())) {
                q->client_gone();
                return false;
              }
            }
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q, sg](bool success) {
          if (!success) q->client_gone();
          if (sg) sg->release();
        });
  }

  // Anthropic Messages API streaming SSE: typed `event: <type>\ndata: <json>\n\n` frames converted from OpenAI events.
  static void stream_anthropic(httplib::Response& res, const AnthropicResult& ar, std::function<bool()> is_closed = {},
                               std::shared_ptr<StreamLeaseGuard> sg = nullptr) {
    auto q = ar.stream;
    auto conv = ar.sse_chunk;
    auto idle_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-VX-Request", std::to_string(ar.request));
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [q, conv, idle_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 200, timed_out)) {
            *idle_ticks = 0;
            std::string batch;
            bool done = false;
            for (;;) {
              batch.append(conv(ev));
              if (ev == "[DONE]") {
                done = true;
                break;
              }
              if (batch.size() >= 65536u) break;
              bool nb_to = false;
              if (!q->pop(ev, 0, nb_to)) {
                if (!nb_to) {
                  batch.append(conv("[STREAM_ABORTED]"));
                  done = true;
                }
                break;
              }
            }
            if (!batch.empty() && !sink.write(batch.data(), batch.size())) {
              q->client_gone();
              return false;
            }
            if (done) sink.done();
            return true;
          }
          if (!timed_out) {
            const std::string tail = conv("[STREAM_ABORTED]");
            if (!tail.empty() && !sink.write(tail.data(), tail.size())) {
              q->client_gone();
              return false;
            }
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          if (++(*idle_ticks) >= 5) {
            *idle_ticks = 0;
            static const std::string ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, sg](bool success) {
          if (!success) q->client_gone();
          if (sg) sg->release();
        });
  }

  // OpenAI Responses API streaming SSE: typed `event: response.*\ndata: <json>\n\n` frames converted from OpenAI events.
  static void stream_responses(httplib::Response& res, const Api::ResponsesResult& rr, std::function<bool()> is_closed = {},
                               std::shared_ptr<StreamLeaseGuard> sg = nullptr) {
    auto q = rr.stream;
    auto conv = rr.sse_chunk;
    auto idle_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("X-VX-Request", std::to_string(rr.request));
    res.set_chunked_content_provider(
        "text/event-stream; charset=utf-8",
        [q, conv, idle_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 200, timed_out)) {
            *idle_ticks = 0;
            std::string batch;
            bool done = false;
            for (;;) {
              batch.append(conv(ev));
              if (ev == "[DONE]") {
                done = true;
                break;
              }
              if (batch.size() >= 65536u) break;
              bool nb_to = false;
              if (!q->pop(ev, 0, nb_to)) {
                if (!nb_to) {
                  batch.append(conv("[STREAM_ABORTED]"));
                  done = true;
                }
                break;
              }
            }
            if (!batch.empty() && !sink.write(batch.data(), batch.size())) {
              q->client_gone();
              return false;
            }
            if (done) sink.done();
            return true;
          }
          if (!timed_out) {
            const std::string tail = conv("[STREAM_ABORTED]");
            if (!tail.empty() && !sink.write(tail.data(), tail.size())) {
              q->client_gone();
              return false;
            }
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          if (++(*idle_ticks) >= 5) {
            *idle_ticks = 0;
            static const std::string ping = ": ping\n\n";
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, sg](bool success) {
          if (!success) q->client_gone();
          if (sg) sg->release();
        });
  }

  HttpReply unavailable_reply(bool busy) const {
    if (busy) {
      return HttpReply{503, "application/json",
                       R"({"error":{"message":"server_busy: HTTP worker capacity reached","type":"server_error","code":"server_busy"}})"};
    }
    bool is_loading = false;
    bool is_swapping = false;
    std::string pmodel;
    {
      std::lock_guard lk(state_mu);
      is_loading = loading;
      is_swapping = swapping;
      pmodel = pending_model;
    }
    if (is_loading) {
      nlohmann::ordered_json j = {
          {"error",
           {{"message", pmodel.empty() ? std::string("model is loading") : ("model '" + pmodel + "' is loading")},
            {"type", "server_error"},
            {"code", "model_loading"}}}};
      return HttpReply{503, "application/json", j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)};
    }
    if (is_swapping) {
      return HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress","type":"server_error"}})"};
    }
    return HttpReply{503, "application/json",
                     R"({"error":{"message":"no model loaded; POST /v1/models/load first","type":"server_error","code":"no_model_loaded"}})"};
  }

  void routes() {
    svr.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
      if (!c.cors_allow_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", c.cors_allow_origin);
        res.set_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, openai-beta, "
            "x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, "
            "x-stainless-runtime, x-stainless-runtime-version, x-stainless-retry-count, x-stainless-timeout");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
      }
      if (req.path == "/health" || req.path == "/v1/health") {
        if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
          res.status = 204;
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.method != "GET" && req.method != "HEAD") {
          res.status = 405;
          res.set_header("Allow", "GET, HEAD");
          res.set_content(R"json({"error":{"message":"method not allowed on /health","type":"invalid_request_error","param":null,"code":"method_not_allowed"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.get_header_value_u64("Content-Length") > 0 ||
            req.has_header("Transfer-Encoding")) {
          res.status = 400;
          res.set_content(R"json({"error":{"message":"/health does not accept a request body","type":"invalid_request_error","param":null,"code":"invalid_request"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
      }
      // Localhost DNS-rebinding & Browser CSRF guards: when bound to loopback without an API key,
      // reject forged/duplicate Host headers and cross-origin browser requests unless --cors-allow-origin is configured.
      if (c.api_key.empty() && is_loopback(c.host)) {
        const size_t n_host = req.headers.count("Host");
        const std::string raw_host = req.get_header_value("Host");
        const std::string host_hdr = strip_host_port(raw_host);
        if (n_host > 1 || (n_host == 0 && req.version == "HTTP/1.1") ||
            (n_host > 0 && (raw_host.empty() || host_hdr.empty() || !is_loopback(host_hdr)))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"forbidden Host header on unauthenticated loopback listener (DNS rebinding guard); pass --host <addr> and --api-key <key> when serving via Docker or a reverse proxy","type":"invalid_request_error","param":null,"code":"forbidden_host"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
          res.status = 204;
          return httplib::Server::HandlerResponse::Handled;
        }
        const std::string origin_hdr = req.get_header_value("Origin");
        if (!origin_hdr.empty()) {
          const bool same_orig = !raw_host.empty() && is_same_origin(origin_hdr, raw_host);
          const bool cors_ok = !c.cors_allow_origin.empty() &&
                               (c.cors_allow_origin == "*" || c.cors_allow_origin == origin_hdr);
          if (!same_orig && !cors_ok) {
            res.status = 403;
            res.set_content(R"json({"error":{"message":"cross-origin browser request blocked on unauthenticated localhost; pass --cors-allow-origin <origin> or --api-key <key> (with --host 0.0.0.0 if listening beyond loopback)","type":"invalid_request_error","param":null,"code":"forbidden_origin"}})json",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
          }
        }
        // RFC 9112 §6.3: requests without Content-Length or Transfer-Encoding carry a 0-length body.
        const bool has_post_body = !req.body.empty() ||
                                   req.get_header_value_u64("Content-Length") > 0 ||
                                   req.has_header("Transfer-Encoding");
        if (req.method == "POST" && has_post_body) {
          const std::string ct = media_type_essence(req.get_header_value("Content-Type"));
          if (ct != "application/json") {
            res.status = 415;
            res.set_content(R"json({"error":{"message":"Content-Type must be application/json on POST endpoints","type":"invalid_request_error","param":null,"code":"unsupported_media_type"}})json",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
          }
        }
      } else if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
        res.status = 204;
        return httplib::Server::HandlerResponse::Handled;
      }
      // Allow browser WebUI shell (GET /ui, GET /index.html, or GET / with Accept: text/html)
      // and Ollama version probe (GET /api/version, matching Dense parity) before authentication.
      const bool is_webui_shell = (req.method == "GET" || req.method == "HEAD") &&
                                  (req.path == "/ui" || req.path == "/index.html" ||
                                   (req.path == "/" && accepts_html(req)));
      const bool is_version_probe = (req.method == "GET" || req.method == "HEAD") &&
                                    (req.path == "/api/version" || req.path == "/version");
      if (!c.api_key.empty() && !is_webui_shell && !is_version_probe) {
        const std::string h = req.get_header_value("Authorization");
        const std::string xk = req.get_header_value("x-api-key");
        const std::string want = "Bearer " + c.api_key;
        if (!same_key(h, want) && !same_key(xk, c.api_key)) {
          res.status = 401;
          const bool is_anthropic_path =
              (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens" ||
               req.path.rfind("/v1/messages/", 0) == 0);
          if (is_anthropic_path) {
            res.set_content(
                R"({"type":"error","error":{"type":"authentication_error","message":"invalid or missing API key"}})",
                "application/json");
          } else {
            res.set_content(
                R"({"error":{"message":"invalid or missing API key","type":"invalid_request_error","param":null,"code":"invalid_api_key"}})",
                "application/json");
          }
          return httplib::Server::HandlerResponse::Handled;
        }
      }
      return httplib::Server::HandlerResponse::Unhandled;
    });
    auto wait_for_initial_load_and_lock_swap = [this]() -> std::unique_lock<std::mutex> {
      while (true) {
        {
          std::unique_lock lk(state_mu);
          load_cv.wait(lk, [this] { return !loading || shutting_down; });
          // P1-9: NEVER acquire swap_mu while holding state_mu (strict global lock order: swap_mu BEFORE state_mu)!
          if (shutting_down) return std::unique_lock<std::mutex>{};
        }
        std::unique_lock<std::mutex> slk(swap_mu);
        std::lock_guard lk(state_mu);
        if (shutting_down) return std::unique_lock<std::mutex>{};
        if (!loading) return slk;
      }
    };
    auto execute_swap_locked = [this](const std::string& swap_body, HttpServer::SwapFn& fn_copy) -> HttpReply {
      struct SwapGuard {
        Impl* self;
        ~SwapGuard() {
          std::lock_guard lk(self->state_mu);
          self->swapping = false;
        }
      } sguard{this};
      auto publish = [this](Api* next_api) {
        std::unique_lock lk(state_mu);
        if (!next_api) {
          active_api = nullptr;
          inflight_cv.wait(lk, [this] { return inflight == 0; });
          cancel_api = nullptr;
        } else if (!shutting_down) {
          next_api->set_response_store(resp_store);
          active_api = next_api;
          cancel_api = next_api;
          loading = false;
          pending_model.clear();
        }
      };
      try {
        return fn_copy(swap_body, publish);
      } catch (const std::exception& e) {
        return HttpReply{500, "application/json", json_error(e.what(), "server_error")};
      }
    };
    // P0-2 + R3-4: Atomically resolve Router Mode model selection + acquire `ApiLease` (`++inflight`)
    // under `state_mu` (and while holding `swap_mu` after a swap) so concurrent Model A / Model B
    // requests can NEVER swap out `active_api` between model verification and lease acquisition.
    // Unknown model IDs in Router Mode return HTTP 404 WITHOUT unloading or disturbing the active model.
    auto acquire_api_for_request = [this, wait_for_initial_load_and_lock_swap, execute_swap_locked](
                                       const httplib::Request& req, httplib::Response& res,
                                       bool is_anthropic = false) -> ApiLease {
      auto try_lease_locked = [&](bool* out_busy) -> ApiLease {
        if (out_busy) *out_busy = false;
        if (!active_api) return {};
        if (max_concurrent_req > 0 && inflight >= max_concurrent_req) {
          if (out_busy) *out_busy = true;
          return {};
        }
        ++inflight;
        return ApiLease(this, active_api);
      };

      auto reply_unavailable = [&](bool busy) {
        if (busy) res.set_header("Retry-After", "1");
        reply(res, unavailable_reply(busy));
      };

      // Single-model mode fast path: skip JSON body parsing completely.
      {
        bool single_mode = false;
        bool single_busy = false;
        {
          std::lock_guard lk(state_mu);
          if (catalog.empty()) {
            single_mode = true;
            if (auto lease = try_lease_locked(&single_busy)) return lease;
          }
        }
        if (single_mode) {
          reply_unavailable(single_busy);
          return {};
        }
      }

      try {
        check_json_nesting_depth(req.body);
      } catch (const std::exception& e) {
        if (is_anthropic) {
          nlohmann::ordered_json err = {
              {"type", "error"},
              {"error", {{"type", "invalid_request_error"}, {"message", sanitize_log_field(e.what())}}},
          };
          reply(res, HttpReply{400, "application/json",
                               err.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
        } else {
          reply(res, HttpReply{400, "application/json", json_error(e.what(), "invalid_request_error")});
        }
        return {};
      }
      const std::string want_model = extract_top_level_model_bounded(req.body);

      bool need_router_swap = false;
      bool unknown_in_router = false;
      bool fast_busy = false;
      {
        std::lock_guard lk(state_mu);
        if (catalog.empty() || want_model.empty()) {
          if (auto lease = try_lease_locked(&fast_busy)) return lease;
        } else if (active_api != nullptr && active_api->model_id() == want_model) {
          if (auto lease = try_lease_locked(&fast_busy)) return lease;
        } else {
          bool in_catalog = false;
          for (const auto& entry : catalog) {
            if (entry.id == want_model) {
              in_catalog = true;
              break;
            }
          }
          if (!in_catalog) {
            unknown_in_router = true;
          } else if (swap_fn) {
            need_router_swap = true;
          } else {
            if (auto lease = try_lease_locked(&fast_busy)) return lease;
          }
        }
      }
      if (unknown_in_router) {
        const std::string msg = "model '" + sanitize_log_field(want_model) + "' not found";
        if (is_anthropic) {
          nlohmann::ordered_json err = {
              {"type", "error"},
              {"error", {{"type", "not_found_error"}, {"message", msg}}},
          };
          reply(res, HttpReply{404, "application/json",
                               err.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
        } else {
          nlohmann::ordered_json err = {
              {"error",
               {{"message", msg},
                {"type", "invalid_request_error"},
                {"param", "model"},
                {"code", "model_not_found"}}},
          };
          reply(res, HttpReply{404, "application/json",
                               err.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
        }
        return {};
      }
      if (!need_router_swap) {
        reply_unavailable(fast_busy);
        return {};
      }

      std::unique_lock slk = wait_for_initial_load_and_lock_swap();
      if (!slk.owns_lock()) {
        reply(res, HttpReply{503, "application/json",
                             R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return {};
      }
      HttpServer::SwapFn fn_copy;
      bool slow_shutdown = false;
      bool slow_busy = false;
      bool matched_before_swap = false;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          slow_shutdown = true;
        } else if (active_api != nullptr && active_api->model_id() == want_model) {
          matched_before_swap = true;
          if (auto lease = try_lease_locked(&slow_busy)) return lease;
        } else {
          fn_copy = swap_fn;
          if (fn_copy) swapping = true;
        }
      }
      if (slow_shutdown) {
        reply(res, HttpReply{503, "application/json",
                             R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return {};
      }
      if (matched_before_swap) {
        slk.unlock();
        reply_unavailable(slow_busy);
        return {};
      }
      if (fn_copy) {
        const HttpReply sr = execute_swap_locked(nlohmann::json{{"model", want_model}}.dump(), fn_copy);
        if (sr.status != 200) {
          slk.unlock();
          reply(res, sr);
          return {};
        }
      }
      // Still holding `slk` (`swap_mu`): acquire `ApiLease` (`++inflight`) atomically under `state_mu`
      // BEFORE releasing `swap_mu` so no concurrent swap or unload can displace `active_api`.
      bool post_shutdown = false;
      bool post_busy = false;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          post_shutdown = true;
        } else if (active_api != nullptr) {
          if (auto lease = try_lease_locked(&post_busy)) return lease;
        }
      }
      slk.unlock();
      if (post_shutdown) {
        reply(res, HttpReply{503, "application/json",
                             R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return {};
      }
      reply_unavailable(post_busy);
      return {};
    };
    auto post_gen = [this, acquire_api_for_request](bool chat) {
      return [this, acquire_api_for_request, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = req.is_connection_closed;
        Api::Result r;
        std::shared_ptr<StreamLeaseGuard> sg;
        {
          auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
          if (!lease) return;
          r = chat ? lease.api->chat(req.body, is_closed) : lease.api->completions(req.body, is_closed);
          if (r.stream) sg = std::make_shared<StreamLeaseGuard>(std::move(lease));
        }
        if (r.stream) stream(res, r, is_closed, std::move(sg));
        else reply(res, r.reply);
      };
    };
    svr.Get("/", [](const httplib::Request& req, httplib::Response& res) {
      if (accepts_html(req)) {
        res.status = 200;
        res.set_content(webui_playground_html(), "text/html; charset=utf-8");
      } else {
        res.status = 200;
        res.set_content("Ollama is running", "text/plain");
      }
    });
    svr.Get("/ui", [](const httplib::Request&, httplib::Response& res) {
      res.status = 200;
      res.set_content(webui_playground_html(), "text/html; charset=utf-8");
    });
    svr.Get("/index.html", [](const httplib::Request&, httplib::Response& res) {
      res.status = 200;
      res.set_content(webui_playground_html(), "text/html; charset=utf-8");
    });
    svr.Post("/v1/chat/completions", post_gen(true));
    svr.Post("/v1/completions", post_gen(false));
    svr.Post("/v1/responses", [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      Api::ResponsesResult rr;
      std::shared_ptr<StreamLeaseGuard> sg;
      {
        auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
        if (!lease) return;
        rr = lease.api->responses(req.body, is_closed);
        if (rr.stream) sg = std::make_shared<StreamLeaseGuard>(std::move(lease));
      }
      if (rr.stream) stream_responses(res, rr, is_closed, std::move(sg));
      else reply(res, rr.reply);
    });
    svr.Get(R"(/v1/responses/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      reply(res, response_get_from_store(*resp_store, req.matches[1]));
    });
    svr.Delete(R"(/v1/responses/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      reply(res, response_delete_from_store(*resp_store, req.matches[1]));
    });
    auto post_embed = [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
      if (!lease) return;
      reply(res, lease.api->embeddings(req.body, is_closed));
    };
    svr.Post("/v1/embeddings", post_embed);
    svr.Post("/embeddings", post_embed);
    svr.Post("/v1/messages", [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      AnthropicResult ar;
      std::shared_ptr<StreamLeaseGuard> sg;
      {
        auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/true);
        if (!lease) return;
        ar = anthropic_messages(*lease.api, req.body, lease.api->model_id(), is_closed);
        if (ar.stream) sg = std::make_shared<StreamLeaseGuard>(std::move(lease));
      }
      if (ar.stream) stream_anthropic(res, ar, is_closed, std::move(sg));
      else reply(res, ar.reply);
    });
    svr.Post("/v1/messages/count_tokens", [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/true);
      if (!lease) return;
      reply(res, anthropic_count_tokens(*lease.api, req.body, lease.api->model_id()));
    });
    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      std::vector<HttpModelEntry> cat_copy;
      {
        std::lock_guard lk(state_mu);
        cat_copy = catalog;
      }
      if (cat_copy.empty()) {
        reply(res, lease ? lease.api->models() : unavailable_reply(false));
        return;
      }
      const std::string active_id = lease ? lease.api->model_id() : std::string();
      const int active_ctx = lease ? lease.api->model_meta().context_length : 0;
      const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                 std::chrono::system_clock::now().time_since_epoch()).count();
      nlohmann::ordered_json arr = nlohmann::ordered_json::array();
      bool saw_active = false;
      for (const auto& entry : cat_copy) {
        const bool is_loaded = (!active_id.empty() && entry.id == active_id);
        if (is_loaded) saw_active = true;
        const int ctx_len = (is_loaded && active_ctx > 0) ? active_ctx : entry.meta.context_length;
        nlohmann::ordered_json obj = {{"id", entry.id},
                                      {"object", "model"},
                                      {"created", now_ts},
                                      {"owned_by", "cudaxceed"},
                                      {"loaded", is_loaded}};
        if (ctx_len > 0) {
          obj["context_length"] = ctx_len;
          obj["max_model_len"] = ctx_len;
        }
        arr.push_back(std::move(obj));
      }
      if (!active_id.empty() && !saw_active) {
        nlohmann::ordered_json active_obj = {{"id", active_id},
                                             {"object", "model"},
                                             {"created", now_ts},
                                             {"owned_by", "cudaxceed"},
                                             {"loaded", true}};
        if (active_ctx > 0) {
          active_obj["context_length"] = active_ctx;
          active_obj["max_model_len"] = active_ctx;
        }
        arr.insert(arr.begin(), std::move(active_obj));
      }
      nlohmann::ordered_json out = {{"object", "list"}, {"data", std::move(arr)}};
      reply(res, HttpReply{200, "application/json", out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
    });
    auto handle_swap_or_load = [this, wait_for_initial_load_and_lock_swap, execute_swap_locked](
                                   const httplib::Request& req, httplib::Response& res) {
      std::unique_lock slk = wait_for_initial_load_and_lock_swap();
      if (!slk.owns_lock()) {
        reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return;
      }
      HttpServer::SwapFn fn_copy;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
          return;
        }
        fn_copy = swap_fn;
        if (fn_copy) swapping = true;
      }
      if (!fn_copy) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model hot-swap not enabled on this server","type":"invalid_request_error"}})"});
        return;
      }
      reply(res, execute_swap_locked(req.body, fn_copy));
    };
    svr.Post("/v1/models/swap", handle_swap_or_load);
    svr.Post("/v1/models/load", handle_swap_or_load);
    svr.Post("/v1/models/unload", [this, wait_for_initial_load_and_lock_swap](const httplib::Request&, httplib::Response& res) {
      std::unique_lock slk = wait_for_initial_load_and_lock_swap();
      if (!slk.owns_lock()) {
        reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return;
      }
      HttpServer::UnloadFn fn_copy;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
          return;
        }
        // P1-6: Never allow unload without a reloadable swap_fn (would permanently brick the server)!
        if (swap_fn && unload_fn) {
          fn_copy = unload_fn;
          swapping = true;
        }
      }
      if (!fn_copy) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model unload not enabled on this server","type":"invalid_request_error"}})"});
        return;
      }
      struct SwapGuard {
        Impl* self;
        ~SwapGuard() {
          std::lock_guard lk(self->state_mu);
          self->swapping = false;
        }
      } sguard{this};
      auto publish = [this](Api* next_api) {
        std::unique_lock lk(state_mu);
        if (!next_api) {
          active_api = nullptr;
          inflight_cv.wait(lk, [this] { return inflight == 0; });
          cancel_api = nullptr;
          loading = false;
          pending_model.clear();
        } else if (!shutting_down) {
          next_api->set_response_store(resp_store);
          active_api = next_api;
          cancel_api = next_api;
        }
      };
      try {
        reply(res, fn_copy(publish));
      } catch (const std::exception& e) {
        reply(res, HttpReply{500, "application/json", json_error(e.what(), "server_error")});
      }
    });
    svr.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string want_id = req.matches[1];
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      std::vector<HttpModelEntry> cat_copy;
      {
        std::lock_guard lk(state_mu);
        cat_copy = catalog;
      }
      if (lease && lease.api->model_id() == want_id) {
        reply(res, lease.api->model_by_id(want_id));
        return;
      }
      for (const auto& entry : cat_copy) {
        if (entry.id == want_id) {
          const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::system_clock::now().time_since_epoch()).count();
          nlohmann::ordered_json m = {{"id", entry.id},
                                      {"object", "model"},
                                      {"created", now_ts},
                                      {"owned_by", "cudaxceed"},
                                      {"loaded", false}};
          if (entry.meta.context_length > 0) {
            m["context_length"] = entry.meta.context_length;
            m["max_model_len"] = entry.meta.context_length;
          }
          reply(res, HttpReply{200, "application/json", m.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
          return;
        }
      }
      reply(res, lease ? lease.api->model_by_id(want_id) : unavailable_reply(false));
    });
    svr.Get("/v1/lora", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->lora_list() : unavailable_reply(false));
    });
    svr.Post("/v1/lora", [this](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->lora_update(req.body) : unavailable_reply(false));
    });
    svr.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->status() : unavailable_reply(false));
    });
    svr.Get("/slots", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->slots() : unavailable_reply(false));
    });
    svr.Get("/props", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->props() : unavailable_reply(false));
    });
    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->metrics() : HttpReply{503, "text/plain", ""});
    });
    auto handle_health = [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      if (lease) {
        reply(res, lease.api->health());
        return;
      }
      bool is_loading = false;
      bool is_swapping = false;
      bool has_catalog = false;
      std::string pmodel;
      {
        std::lock_guard lk(state_mu);
        is_loading = loading;
        is_swapping = swapping;
        has_catalog = !catalog.empty();
        pmodel = pending_model;
      }
      if (is_loading) {
        nlohmann::ordered_json j = {{"status", "loading"}};
        if (!pmodel.empty()) j["model"] = pmodel;
        reply(res, HttpReply{503, "application/json", j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
      } else if (is_swapping) {
        reply(res, HttpReply{503, "application/json", R"({"status":"swapping"})"});
      } else if (has_catalog) {
        reply(res, HttpReply{200, "application/json", R"({"status":"ok","loaded":false})"});
      } else {
        reply(res, HttpReply{503, "application/json", R"({"status":"swapping"})"});
      }
    };
    svr.Get("/health", handle_health);
    svr.Get("/v1/health", handle_health);
    svr.Post("/v1/cancel", [this](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/true, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->cancel(req.body) : unavailable_reply(false));
    });
    svr.Post("/v1/sleep", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->sleep_wake(true) : unavailable_reply(false));
    });
    svr.Post("/v1/wake", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->sleep_wake(false) : unavailable_reply(false));
    });
    auto ollama = [this, acquire_api_for_request](bool chat) {
      return [this, acquire_api_for_request, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = req.is_connection_closed;
        OllamaResult o;
        std::shared_ptr<StreamLeaseGuard> sg;
        {
          auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
          if (!lease) return;
          o = chat ? ollama_chat(*lease.api, req.body, lease.api->model_id(), is_closed)
                   : ollama_generate(*lease.api, req.body, lease.api->model_id(), is_closed);
          if (o.stream) sg = std::make_shared<StreamLeaseGuard>(std::move(lease));
        }
        if (o.stream) stream_lines(res, o, is_closed, std::move(sg));
        else reply(res, o.reply);
      };
    };
    svr.Post("/api/chat", ollama(true));
    svr.Post("/api/generate", ollama(false));
    svr.Post("/api/embed", [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
      if (!lease) return;
      reply(res, ollama_embed(*lease.api, req.body, lease.api->model_id(), is_closed));
    });
    svr.Post("/api/embeddings", [this, acquire_api_for_request](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_request(req, res, /*is_anthropic=*/false);
      if (!lease) return;
      reply(res, ollama_embeddings(*lease.api, req.body, lease.api->model_id(), is_closed));
    });
    svr.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      std::vector<HttpModelEntry> cat_copy;
      {
        std::lock_guard lk(state_mu);
        cat_copy = catalog;
      }
      if (cat_copy.empty()) {
        reply(res, lease ? ollama_tags(lease.api->model_id(), lease.api->model_meta()) : HttpReply{503, "application/json", "{}"});
        return;
      }
      std::vector<std::pair<std::string, ModelMeta>> models;
      models.reserve(cat_copy.size() + 1);
      const std::string active_id = lease ? lease.api->model_id() : std::string();
      bool saw_active = false;
      for (const auto& entry : cat_copy) {
        if (!active_id.empty() && entry.id == active_id) {
          saw_active = true;
          models.emplace_back(active_id, lease.api->model_meta());
        } else {
          models.emplace_back(entry.id, entry.meta);
        }
      }
      if (!active_id.empty() && !saw_active) {
        models.insert(models.begin(), {active_id, lease.api->model_meta()});
      }
      reply(res, ollama_tags_multi(models));
    });
    svr.Get("/api/version", [](const httplib::Request&, httplib::Response& res) { reply(res, ollama_version()); });
    svr.Get("/version", [](const httplib::Request&, httplib::Response& res) {
#ifndef VX_VERSION_STR
#define VX_VERSION_STR "1.1.1"
#endif
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
      reply(res, HttpReply{200, "application/json",
                           "{\"version\":\"" VX_VERSION_STR "\",\"engine\":\"" CX_BRAND_SLUG "\"}"});
    });
    svr.Get("/api/ps", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      if (lease) {
        reply(res, ollama_ps(lease.api->model_id(), lease.api->sleeping(), lease.api->model_meta()));
        return;
      }
      bool has_cat = false;
      {
        std::lock_guard lk(state_mu);
        has_cat = !catalog.empty();
      }
      reply(res, has_cat ? HttpReply{200, "application/json", R"({"models":[]})"} : HttpReply{503, "application/json", "{}"});
    });
    svr.Post("/api/show", [this](const httplib::Request& req, httplib::Response& res) {
      std::string req_name;
      if (!req.body.empty()) {
        try {
          check_json_nesting_depth(req.body, 32);
          const auto j = nlohmann::json::parse(req.body);
          if (j.is_object()) {
            if (j.contains("model") && j["model"].is_string()) req_name = j["model"].get<std::string>();
            else if (j.contains("name") && j["name"].is_string()) req_name = j["name"].get<std::string>();
          }
        } catch (const std::exception&) {
        }
      }
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      std::vector<HttpModelEntry> cat_copy;
      {
        std::lock_guard lk(state_mu);
        cat_copy = catalog;
      }
      if (lease && (req_name.empty() || req_name == lease.api->model_id())) {
        reply(res, ollama_show(lease.api->model_id(), lease.api->model_meta()));
        return;
      }
      for (const auto& entry : cat_copy) {
        if (req_name.empty() || entry.id == req_name) {
          reply(res, ollama_show(entry.id, entry.meta));
          return;
        }
      }
      if (!req_name.empty()) {
        const nlohmann::ordered_json err_obj = {{"error", "model '" + req_name + "' not found"}};
        reply(res, HttpReply{404, "application/json",
                             err_obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
        return;
      }
      reply(res, HttpReply{503, "application/json", R"({"error":"model not loaded"})"});
    });
    svr.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->tokenize(req.body) : HttpReply{503, "application/json", "{}"});
    });
    svr.Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api();
      reply(res, lease ? lease.api->detokenize(req.body) : HttpReply{503, "application/json", "{}"});
    });
    svr.set_logger([this](const httplib::Request& req, const httplib::Response& res) {
      if (!log.is_open() && !c.verbose) return;
      double ms = 0.0;
      if (req.start_time_ != (std::chrono::steady_clock::time_point::min)()) {
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req.start_time_).count();
        if (ms < 0.0) ms = 0.0;
      }
      access(req, res.status, ms);
    });
    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
      if (!res.body.empty() || res.status < 400) return;
      const char* msg = (res.status == 413)   ? "request payload exceeds maximum allowed size"
                        : (res.status == 404) ? "not found"
                                              : "request failed";
      const char* etype = (res.status >= 500) ? "server_error" : "invalid_request_error";
      res.set_content(json_error(msg, etype), "application/json");
    });
    svr.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
      try {
        if (ep) std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "http: unhandled exception on %s %s: %s\n", req.method.c_str(), req.path.c_str(), e.what());
      } catch (...) {
        std::fprintf(stderr, "http: unhandled non-std exception on %s %s\n", req.method.c_str(), req.path.c_str());
      }
      res.status = 500;
      res.set_content(R"({"error":{"message":"internal server error","type":"server_error","param":null,"code":null}})", "application/json");
    });
  }
};

HttpServer::HttpServer(Api& api, const HttpConfig& c) : impl_(std::make_unique<Impl>(&api, c)) {}
HttpServer::HttpServer(Api* api, const HttpConfig& c) : impl_(std::make_unique<Impl>(api, c)) {}
HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
  Impl& m = *impl_;
  if (!is_loopback(m.c.host) && m.c.api_key.empty() && !m.c.allow_unauthenticated)
    fail("refusing to listen on {} without an API key (--api-key <key>, VX_API_KEY, or explicit --allow-unauthenticated): only localhost is open by default",
         m.c.host);
  for (unsigned char ch : m.c.cors_allow_origin) {
    if (ch < 0x20 || ch == 0x7f) fail("invalid control character in --cors-allow-origin");
  }
  if (!m.c.access_log.empty()) {
    const std::filesystem::path log_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(m.c.access_log.data()), m.c.access_log.size()));
    m.log.open(log_path, std::ios::app);
    if (!m.log.is_open()) fail("cannot open access log: {}", m.c.access_log);
  }
  const int threads = std::max(4, m.c.threads);
  m.max_concurrent_req = threads;
  const size_t pool_threads = static_cast<size_t>(std::max(threads * 2 + 4, threads + 16));
  m.svr.new_task_queue = [pool_threads] {
    // Decouple connection worker pool from `max_concurrent_req` (`threads`) so idle HTTP/1.1 Keep-Alive
    // sockets cannot starve /health, /slots, /props, /metrics, /v1/cancel, or new inference admissions.
    return new httplib::ThreadPool(pool_threads, 0, pool_threads * 4);
  };
  m.svr.set_read_timeout(m.c.read_timeout_s > 0 ? m.c.read_timeout_s : 30);
  m.svr.set_keep_alive_timeout(m.c.keep_alive_timeout_s > 0 ? m.c.keep_alive_timeout_s : 5);
  m.svr.set_keep_alive_max_count(static_cast<size_t>(m.c.keep_alive_max_count > 0 ? m.c.keep_alive_max_count : 100));
  m.svr.set_header_read_timeout(m.c.header_read_timeout_ms > 0 ? m.c.header_read_timeout_ms : 10000);
  m.svr.set_write_timeout(m.c.write_timeout_s > 0 ? m.c.write_timeout_s : 600);
  const size_t max_payload_mib = static_cast<size_t>(m.c.payload_max_mib > 0 ? m.c.payload_max_mib : 64);
  m.svr.set_payload_max_length(max_payload_mib << 20);
#if !defined(_WIN32)
  // Prefer SO_REUSEADDR (not httplib's default SO_REUSEPORT-only on Linux) so immediate restarts
  // across TIME_WAIT succeed cleanly while preventing accidental duplicate listeners on the same port.
  m.svr.set_socket_options([](socket_t sock) {
    httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
  });
#endif
  m.routes();
  // Strip optional IPv6 brackets (e.g. "[::1]" -> "::1") before getaddrinfo inside bind_to_port
  std::string bind_host = m.c.host;
  if (bind_host.size() >= 2 && bind_host.front() == '[' && bind_host.back() == ']') {
    bind_host = bind_host.substr(1, bind_host.size() - 2);
  }
  if (m.c.port == 0) {
    m.bound = m.svr.bind_to_any_port(bind_host);
    if (m.bound <= 0) {
#if defined(_WIN32)
      int os_err = static_cast<int>(::WSAGetLastError());
#else
      int os_err = errno;
#endif
      if (os_err == 0) os_err = probe_bind_os_error(bind_host, 0);
      fail("{}", format_bind_failure(m.c.host, 0, os_err));
    }
  } else {
    if (!m.svr.bind_to_port(bind_host, m.c.port)) {
#if defined(_WIN32)
      int os_err = static_cast<int>(::WSAGetLastError());
#else
      int os_err = errno;
#endif
      if (os_err == 0) os_err = probe_bind_os_error(bind_host, m.c.port);
      fail("{}", format_bind_failure(m.c.host, m.c.port, os_err));
    }
    m.bound = m.c.port;
  }
  m.th = std::thread([&m] { m.svr.listen_after_bind(); });
  m.svr.wait_until_ready();
}

void HttpServer::begin_shutdown(std::function<void()> cancel_active) {
  if (!impl_) return;
  Impl& m = *impl_;
  {
    Impl::ApiLease lease;
    {
      std::lock_guard lk(m.state_mu);
      m.shutting_down = true;
      m.active_api = nullptr;
      if (m.cancel_api) {
        ++m.inflight;
        lease = Impl::ApiLease(&m, m.cancel_api);
      }
      m.load_cv.notify_all();
    }
    // `lease` pins `cancel_api` (and therefore the owning ServeRuntime) against any concurrent
    // swap teardown while `cancel_active()` cancels in-flight inference so workers unwind promptly.
    if (lease && cancel_active) cancel_active();
  }
  stop();
}

void HttpServer::stop() {
  if (!impl_) return;
  {
    std::lock_guard lk(impl_->state_mu);
    impl_->shutting_down = true;
    impl_->active_api = nullptr;
    impl_->load_cv.notify_all();
  }
  if (impl_->svr.is_running()) impl_->svr.stop();
  if (impl_->th.joinable()) impl_->th.join();
}

int HttpServer::port() const { return impl_->bound; }

void HttpServer::wait() {
  if (impl_->th.joinable()) impl_->th.join();
}

void HttpServer::set_loading_state(bool loading, std::string pending_model) {
  {
    std::lock_guard lk(impl_->state_mu);
    impl_->loading = loading;
    impl_->pending_model = loading ? std::move(pending_model) : std::string{};
  }
  if (!loading) impl_->load_cv.notify_all();
}

bool HttpServer::load_initial_api(std::string pending_model,
                                  std::function<Api*()> loader,
                                  std::string& err_out) {
  err_out.clear();
  std::unique_lock slk(impl_->swap_mu);
  {
    std::lock_guard lk(impl_->state_mu);
    if (impl_->shutting_down) {
      impl_->loading = false;
      impl_->pending_model.clear();
      impl_->load_cv.notify_all();
      err_out = "server is shutting down";
      return false;
    }
    impl_->loading = true;
    impl_->pending_model = std::move(pending_model);
  }
  struct LoadGuard {
    Impl* self;
    ~LoadGuard() {
      {
        std::lock_guard lk(self->state_mu);
        self->loading = false;
        self->pending_model.clear();
      }
      self->load_cv.notify_all();
    }
  } lguard{impl_.get()};
  try {
    Api* api = loader ? loader() : nullptr;
    if (!api) {
      err_out = "initial model loader returned null";
      return false;
    }
    std::lock_guard lk(impl_->state_mu);
    if (!impl_->shutting_down) {
      api->set_response_store(impl_->resp_store);
      impl_->active_api = api;
      impl_->cancel_api = api;
    }
    return true;
  } catch (const std::exception& e) {
    err_out = e.what();
    return false;
  }
}

void HttpServer::publish_api(Api* api) {
  {
    std::unique_lock lk(impl_->state_mu);
    if (!api) {
      impl_->active_api = nullptr;
      impl_->inflight_cv.wait(lk, [this] { return impl_->inflight == 0; });
      impl_->cancel_api = nullptr;
    } else if (!impl_->shutting_down) {
      api->set_response_store(impl_->resp_store);
      impl_->active_api = api;
      impl_->cancel_api = api;
      impl_->loading = false;
      impl_->pending_model.clear();
    }
  }
  if (api) impl_->load_cv.notify_all();
}

std::shared_ptr<ResponseStore> HttpServer::response_store() const {
  return impl_->resp_store;
}

void HttpServer::set_model_catalog(std::vector<HttpModelEntry> catalog) {
  std::lock_guard lk(impl_->state_mu);
  impl_->catalog = std::move(catalog);
}

void HttpServer::set_swap_handler(SwapFn fn) {
  std::lock_guard lk(impl_->state_mu);
  impl_->swap_fn = std::move(fn);
}

void HttpServer::set_unload_handler(UnloadFn fn) {
  std::lock_guard lk(impl_->state_mu);
  impl_->unload_fn = std::move(fn);
}

}  // namespace vx::serve
