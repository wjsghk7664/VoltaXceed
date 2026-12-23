#include "serve/http_server.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "core/error.h"
#include "serve/anthropic.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sha256.h"
#include "serve/webui_html.h"

#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "voltaxceed"
#endif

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
bool is_same_origin(std::string_view origin, std::string_view host_hdr) {
  if (origin.empty() || host_hdr.empty()) return false;
  std::string_view rest = origin;
  if (rest.rfind("http://", 0) == 0) rest.remove_prefix(7);
  else if (rest.rfind("https://", 0) == 0) rest.remove_prefix(8);
  else return false;
  if (rest.find_first_of("/?#@") != std::string_view::npos) return false;
  if (rest.size() != host_hdr.size()) return false;
  for (size_t i = 0; i < rest.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(rest[i])) !=
        std::tolower(static_cast<unsigned char>(host_hdr[i]))) {
      return false;
    }
  }
  return true;
}
}  // namespace

struct HttpServer::Impl {
  // Short-held mutex guarding only pointer/refcount state (NEVER held across inference or swap I/O,
  // eliminating shared_mutex writer starvation of /health and /v1/cancel and shutdown UAF races).
  mutable std::mutex state_mu;
  std::condition_variable inflight_cv;
  std::condition_variable load_cv;  // wakes swap/load/unload waiters once initial startup load finishes
  std::mutex swap_mu;               // serializes initial startup load + POST /v1/models/swap, /load, /unload calls
  Api* active_api = nullptr;  // nullptr while loading, swapping, unloaded, or shutting down
  Api* cancel_api = nullptr;  // stays valid until inflight == 0 so /v1/cancel and shutdown can cancel active work safely
  int inflight = 0;
  int max_concurrent_req = 64;
  bool shutting_down = false;
  bool loading = false;
  bool swapping = false;
  std::string pending_model;
  std::string last_loaded_model_id;  // P1-2: preserves reloadable single-model public ID after `/v1/models/unload`
  std::vector<HttpModelEntry> catalog;
  std::shared_ptr<ResponseStore> response_store = make_response_store();
  HttpServer::SwapFn swap_fn;
  HttpServer::UnloadFn unload_fn;
  HttpConfig c;
  httplib::Server svr;
  std::thread th;
  int bound = 0;
  std::mutex log_mu;
  std::ofstream log;

  Impl(Api* a, const HttpConfig& cfg) : active_api(a), cancel_api(a), c(cfg) {
    if (a) last_loaded_model_id = a->model_id();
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

  // Serialized swap/unload publish callback: unpublishes active_api and drains ALL in-flight requests
  // (including active SSE/NDJSON streams holding ApiLease!) before releasing cancel_api.
  void publish_from_swap(Api* next_api) {
    std::unique_lock lk(state_mu);
    if (!next_api) {
      active_api = nullptr;
      inflight_cv.wait(lk, [this] { return inflight == 0; });
      cancel_api = nullptr;
      loading = false;
      pending_model.clear();
    } else if (!shutting_down) {
      active_api = next_api;
      cancel_api = next_api;
      last_loaded_model_id = next_api->model_id();
      loading = false;
      pending_model.clear();
    }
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

  static std::string json_error(std::string_view msg, std::string_view type = "server_error") {
    nlohmann::ordered_json j = {{"error", {{"message", sanitize_log_field(msg)}, {"type", std::string(type)}}}};
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  }

  void access(const httplib::Request& req, int status, double ms) {
    if (!log.is_open()) return;
    std::lock_guard lk(log_mu);
    log << std::format("{} {} {} {} {:.1f}ms\n", std::chrono::system_clock::now().time_since_epoch().count(),
                       sanitize_log_field(req.remote_addr),
                       sanitize_log_field(req.method) + " " + sanitize_log_field(req.path),
                       status, ms);
    log.flush();
  }

  static void reply(httplib::Response& res, const HttpReply& r) {
    res.status = r.status;
    res.set_content(r.body, r.content_type);
  }

  // A streaming reply: SSE events pulled from the request's queue on this connection's thread. A failed write = the
  // client is gone: the queue is marked and the scheduler cancels the request at the next window boundary.
  // Holds `lease` across the ENTIRE streaming lifetime so concurrent swaps wait for streams to finish cleanly.
  static void stream(httplib::Response& res, const Api::Result& r, std::function<bool()> is_closed = {},
                     std::shared_ptr<ApiLease> lease = nullptr) {
    auto q = r.stream;
    auto empty_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(r.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q, empty_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 100, timed_out)) {
            *empty_ticks = 0;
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
          if (++(*empty_ticks) >= 100) {
            *empty_ticks = 0;
            static const std::string ping = ": ping\n\n";  // SSE comment every ~10s keeps proxies alive
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, lease = std::move(lease)](bool success) mutable {
          if (!success) q->client_gone();
          lease.reset();
        });
  }

  // Ollama's streaming form: one JSON object per line (application/x-ndjson), converted from the OpenAI events
  static void stream_lines(httplib::Response& res, const OllamaResult& o, std::function<bool()> is_closed = {},
                           std::shared_ptr<ApiLease> lease = nullptr) {
    auto q = o.stream;
    auto conv = o.line;
    res.status = 200;
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [q, conv, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 100, timed_out)) {
            if (ev == "[DONE]") {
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
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q, lease = std::move(lease)](bool success) mutable {
          if (!success) q->client_gone();
          lease.reset();
        });
  }

  // Anthropic Messages API streaming SSE: typed `event: <type>\ndata: <json>\n\n` frames converted from OpenAI events.
  static void stream_anthropic(httplib::Response& res, const AnthropicResult& ar, std::function<bool()> is_closed = {},
                               std::shared_ptr<ApiLease> lease = nullptr) {
    auto q = ar.stream;
    auto conv = ar.sse_chunk;
    auto empty_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(ar.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q, conv, empty_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 100, timed_out)) {
            *empty_ticks = 0;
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
                if (!nb_to) done = true;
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
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          if (++(*empty_ticks) >= 100) {
            *empty_ticks = 0;
            static const std::string ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, lease = std::move(lease)](bool success) mutable {
          if (!success) q->client_gone();
          lease.reset();
        });
  }

  // OpenAI Responses API streaming SSE: typed `event: response.*\ndata: <json>\n\n` frames converted from OpenAI events.
  static void stream_responses(httplib::Response& res, const Api::ResponsesResult& rr, std::function<bool()> is_closed = {},
                               std::shared_ptr<ApiLease> lease = nullptr) {
    auto q = rr.stream;
    auto conv = rr.sse_chunk;
    auto empty_ticks = std::make_shared<int>(0);
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(rr.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q, conv, empty_ticks, is_closed](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 100, timed_out)) {
            *empty_ticks = 0;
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
                  batch.append(conv("[DONE]"));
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
            const std::string tail = conv("[DONE]");
            if (!tail.empty()) (void)sink.write(tail.data(), tail.size());
            sink.done();
            return true;
          }
          if ((is_closed && is_closed()) || (sink.is_writable && !sink.is_writable())) {
            q->client_gone();
            return false;
          }
          if (++(*empty_ticks) >= 100) {
            *empty_ticks = 0;
            static const std::string ping = ": ping\n\n";
            if (!sink.write(ping.data(), ping.size())) {
              q->client_gone();
              return false;
            }
          }
          return true;
        },
        [q, lease = std::move(lease)](bool success) mutable {
          if (!success) q->client_gone();
          lease.reset();
        });
  }

  // P1-1: Lock-free state formatter (caller MUST hold `state_mu`) to guarantee ZERO recursive `state_mu` locks!
  HttpReply unavailable_reply_locked(bool busy) const {
    if (busy) {
      return HttpReply{503, "application/json",
                       R"({"error":{"message":"server_busy: HTTP worker capacity reached","type":"server_error","code":"server_busy"}})"};
    }
    if (loading) {
      nlohmann::ordered_json j = {
          {"error",
           {{"message", pending_model.empty() ? std::string("model is loading") : ("model '" + pending_model + "' is loading")},
            {"type", "server_error"},
            {"code", "model_loading"}}}};
      return HttpReply{503, "application/json", j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)};
    }
    if (swapping) {
      return HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress","type":"server_error"}})"};
    }
    return HttpReply{503, "application/json",
                     R"({"error":{"message":"no model loaded; POST /v1/models/load first","type":"server_error","code":"no_model_loaded"}})"};
  }

  HttpReply unavailable_reply(bool busy) const {
    if (busy) return unavailable_reply_locked(true);
    std::lock_guard lk(state_mu);
    return unavailable_reply_locked(false);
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
      if (req.path == "/health") {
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
      // reject forged/duplicate Host headers and cross-origin browser requests unless --cors-origin is configured.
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
        const bool same_orig = is_same_origin(origin_hdr, raw_host);
        if (!origin_hdr.empty() && !same_orig &&
            (c.cors_allow_origin.empty() || (c.cors_allow_origin != "*" && c.cors_allow_origin != origin_hdr))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"cross-origin browser request blocked on unauthenticated localhost; pass --cors-origin <origin> or --api-key <key> (with --host 0.0.0.0 if listening beyond loopback)","type":"invalid_request_error","param":null,"code":"forbidden_origin"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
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
      // Allow browser WebUI shell (GET /ui, GET /index.html, or GET / with Accept: text/html) to load before user enters API key.
      const bool is_webui_shell = (req.method == "GET" || req.method == "HEAD") &&
                                  (req.path == "/ui" || req.path == "/index.html" ||
                                   (req.path == "/" && accepts_html(req)));
      if (!c.api_key.empty() && !is_webui_shell) {
        const std::string h = req.get_header_value("Authorization");
        const std::string xk = req.get_header_value("x-api-key");
        const std::string want = "Bearer " + c.api_key;
        if (!same_key(h, want) && !same_key(xk, c.api_key)) {
          res.status = 401;
          res.set_content(R"({"error":{"message":"invalid or missing API key","type":"invalid_request_error","param":null,"code":"invalid_api_key"}})",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
      }
      return httplib::Server::HandlerResponse::Unhandled;
    });
    // Strict global lock ordering: ALWAYS acquire `swap_mu` BEFORE `state_mu` (never `state_mu` -> `swap_mu`).
    // Returns an unlocked unique_lock when `shutting_down` is true so callers exit immediately with 503.
    auto wait_for_initial_load_and_lock_swap = [this]() -> std::unique_lock<std::mutex> {
      while (true) {
        {
          std::unique_lock lk(state_mu);
          load_cv.wait(lk, [this] { return !loading || shutting_down; });
          if (shutting_down) return std::unique_lock<std::mutex>{};
        }
        std::unique_lock<std::mutex> slk(swap_mu);
        std::lock_guard lk(state_mu);
        if (shutting_down) return std::unique_lock<std::mutex>{};
        if (!loading) return slk;
      }
    };
    auto model_not_found_reply = [](const std::string& id) -> HttpReply {
      nlohmann::ordered_json err = {{"error",
                                     {{"message", "model '" + sanitize_log_field(id) + "' not found"},
                                      {"type", "invalid_request_error"},
                                      {"param", "model"},
                                      {"code", "model_not_found"}}}};
      return HttpReply{404, "application/json", err.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)};
    };
    auto extract_req_model = [](const std::string& body) -> std::string {
      try {
        const auto j = nlohmann::json::parse(body);
        if (j.is_object() && j.contains("model") && j["model"].is_string()) {
          return j["model"].get<std::string>();
        }
      } catch (...) {
      }
      return {};
    };
    // Atomic model-pinned API acquisition (P1-3, P1-6, AX P1-1):
    // Verifies active model ID AND acquires an ApiLease (`++inflight`) inside ONE `state_mu` lock (or while holding
    // `swap_mu` immediately after loading/swapping the requested catalog model), eliminating the TOCTOU window where
    // Request A could run on Model B after a concurrent swap. Unknown models in Router Mode return 404 BEFORE touching
    // the active model.
    auto acquire_api_for_model = [this, wait_for_initial_load_and_lock_swap, model_not_found_reply](
                                     const std::string& raw_model, httplib::Response& res,
                                     bool allow_ollama_tag_strip = false,
                                     bool exempt_overload = false) -> ApiLease {
      auto resolve_want_locked = [&](const std::string& raw, bool& out_in_catalog) -> std::string {
        out_in_catalog = false;
        auto in_cat = [&](const std::string& id) {
          for (const auto& e : catalog) {
            if (e.id == id) return true;
          }
          return false;
        };
        if (raw.empty()) return {};
        if (in_cat(raw)) {
          out_in_catalog = true;
          return raw;
        }
        if (active_api && active_api->model_id() == raw) return raw;
        if (allow_ollama_tag_strip && raw.size() > 7 && raw.compare(raw.size() - 7, 7, ":latest") == 0) {
          const std::string stripped = raw.substr(0, raw.size() - 7);
          if (in_cat(stripped)) {
            out_in_catalog = true;
            return stripped;
          }
          if (active_api && active_api->model_id() == stripped) return stripped;
        }
        return raw;
      };

      for (int attempt = 0; attempt < 4; ++attempt) {
        std::string want;
        bool need_swap = false;
        std::optional<HttpReply> err_reply;
        bool set_retry_after = false;
        {
          std::lock_guard lk(state_mu);
          if (shutting_down) {
            err_reply = HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"};
          } else {
            bool in_cat = false;
            want = resolve_want_locked(raw_model, in_cat);
            const bool has_cat = !catalog.empty();
            const bool active_matches = (active_api != nullptr) && (want.empty() || active_api->model_id() == want);
            if (active_matches) {
              if (!exempt_overload && max_concurrent_req > 0 && inflight >= max_concurrent_req) {
                set_retry_after = true;
                err_reply = unavailable_reply_locked(true);
              } else {
                ++inflight;
                return ApiLease(this, active_api);
              }
            } else if (active_api == nullptr) {
              if (!has_cat || want.empty()) {
                err_reply = unavailable_reply_locked(false);
              } else if (!in_cat) {
                err_reply = model_not_found_reply(raw_model);
              } else if (!swap_fn) {
                err_reply = unavailable_reply_locked(false);
              } else {
                need_swap = true;
              }
            } else {
              // R4 P1-3: `active_api` is loaded AND caller explicitly requested a DIFFERENT non-empty `model`!
              // NEVER silently execute `model:"B"` on active runtime `A` (even when catalog is empty)!
              if (has_cat && in_cat && swap_fn) {
                need_swap = true;
              } else {
                err_reply = model_not_found_reply(raw_model);
              }
            }
          }
        }
        if (err_reply.has_value()) {
          if (set_retry_after) res.set_header("Retry-After", "1");
          reply(res, *err_reply);
          return {};
        }
        if (!need_swap) break;

        std::unique_lock slk = wait_for_initial_load_and_lock_swap();
        if (!slk.owns_lock()) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
          return {};
        }
        HttpServer::SwapFn fn_copy;
        {
          std::lock_guard lk(state_mu);
          if (shutting_down) {
            err_reply = HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"};
          } else {
            bool in_cat = false;
            want = resolve_want_locked(raw_model, in_cat);
            if (active_api && (want.empty() || active_api->model_id() == want)) {
              if (!exempt_overload && max_concurrent_req > 0 && inflight >= max_concurrent_req) {
                set_retry_after = true;
                err_reply = unavailable_reply_locked(true);
              } else {
                ++inflight;
                return ApiLease(this, active_api);
              }
            } else if (!catalog.empty() && !want.empty() && !in_cat) {
              err_reply = model_not_found_reply(raw_model);
            } else {
              fn_copy = swap_fn;
              if (fn_copy) swapping = true;
            }
          }
        }
        if (err_reply.has_value()) {
          if (set_retry_after) res.set_header("Retry-After", "1");
          reply(res, *err_reply);
          return {};
        }
        if (!fn_copy) {
          reply(res, unavailable_reply(false));
          return {};
        }
        struct SwapGuard {
          Impl* self;
          ~SwapGuard() {
            std::lock_guard lk(self->state_mu);
            self->swapping = false;
          }
        } sguard{this};
        auto publish = [this](Api* next_api) { publish_from_swap(next_api); };
        try {
          const HttpReply sr = fn_copy(nlohmann::json{{"model", want}}.dump(), publish);
          if (sr.status != 200) {
            reply(res, sr);
            return {};
          }
        } catch (const std::exception& e) {
          reply(res, HttpReply{500, "application/json", json_error(e.what(), "server_error")});
          return {};
        }
        // Still holding `slk` (`swap_mu`): pin the freshly swapped Api atomically before another swap can run!
        {
          std::lock_guard lk(state_mu);
          if (shutting_down) {
            err_reply = HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"};
          } else if (active_api && (want.empty() || active_api->model_id() == want)) {
            if (!exempt_overload && max_concurrent_req > 0 && inflight >= max_concurrent_req) {
              set_retry_after = true;
              err_reply = unavailable_reply_locked(true);
            } else {
              ++inflight;
              return ApiLease(this, active_api);
            }
          } else if (active_api) {
            err_reply = model_not_found_reply(raw_model);
          }
        }
        if (err_reply.has_value()) {
          if (set_retry_after) res.set_header("Retry-After", "1");
          reply(res, *err_reply);
          return {};
        }
      }
      reply(res, unavailable_reply(false));
      return {};
    };
    auto post_gen = [this, acquire_api_for_model, extract_req_model](bool chat) {
      return [this, chat, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = req.is_connection_closed;
        auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/false);
        if (!lease) return;
        Api::Result r = chat ? lease.api->chat(req.body, is_closed) : lease.api->completions(req.body, is_closed);
        if (r.stream) stream(res, r, is_closed, std::make_shared<ApiLease>(std::move(lease)));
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
    svr.Post("/v1/responses", [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/false);
      if (!lease) return;
      Api::ResponsesResult rr = lease.api->responses(req.body, is_closed);
      if (rr.stream) stream_responses(res, rr, is_closed, std::make_shared<ApiLease>(std::move(lease)));
      else reply(res, rr.reply);
    });
    svr.Get(R"(/v1/responses/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string rid = req.matches[1];
      auto lease = acquire_api();
      if (lease) {
        HttpReply r = lease.api->response_get(rid);
        if (r.status == 404 && response_store) {
          HttpReply sr = Api::response_get_from_store(response_store.get(), rid);
          if (sr.status == 200) {
            reply(res, sr);
            return;
          }
        }
        reply(res, r);
        return;
      }
      if (response_store) {
        HttpReply sr = Api::response_get_from_store(response_store.get(), rid);
        if (sr.status == 200) {
          reply(res, sr);
          return;
        }
      }
      bool has_router = false;
      {
        std::lock_guard lk(state_mu);
        has_router = !catalog.empty() || static_cast<bool>(swap_fn);
      }
      reply(res, has_router ? Api::response_get_from_store(response_store.get(), rid) : unavailable_reply(false));
    });
    svr.Delete(R"(/v1/responses/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      const std::string rid = req.matches[1];
      auto lease = acquire_api();
      if (lease) {
        HttpReply r = lease.api->response_delete(rid);
        if (r.status == 404 && response_store) {
          HttpReply sr = Api::response_delete_from_store(response_store.get(), rid);
          if (sr.status == 200) {
            reply(res, sr);
            return;
          }
        }
        reply(res, r);
        return;
      }
      if (response_store) {
        HttpReply sr = Api::response_delete_from_store(response_store.get(), rid);
        if (sr.status == 200) {
          reply(res, sr);
          return;
        }
      }
      bool has_router = false;
      {
        std::lock_guard lk(state_mu);
        has_router = !catalog.empty() || static_cast<bool>(swap_fn);
      }
      reply(res, has_router ? Api::response_delete_from_store(response_store.get(), rid) : unavailable_reply(false));
    });
    auto post_embed = [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/false);
      if (!lease) return;
      reply(res, lease.api->embeddings(req.body, is_closed));
    };
    svr.Post("/v1/embeddings", post_embed);
    svr.Post("/embeddings", post_embed);
    svr.Get("/slots", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->slots() : unavailable_reply(false));
    });
    svr.Get("/props", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->props() : unavailable_reply(false));
    });
    svr.Post("/v1/messages", [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/false);
      if (!lease) return;
      AnthropicResult ar = anthropic_messages(*lease.api, req.body, lease.api->model_id(), is_closed);
      if (ar.stream) stream_anthropic(res, ar, is_closed, std::make_shared<ApiLease>(std::move(lease)));
      else reply(res, ar.reply);
    });
    svr.Post("/v1/messages/count_tokens", [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/false);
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
        if (lease) {
          reply(res, lease.api->models());
          return;
        }
        // P1-2 & P1-4: When a single-model server with reload support is unloaded after a real model loaded,
        // return 200 with the last published public model ID marked `loaded: false` so WebUI never keeps stale
        // `loaded: true`. While initial startup `loading` is still running, return 503 so provisional
        // `pending_model` is never published as a real catalog ID!
        std::string reload_id;
        bool can_reload = false;
        bool is_loading = false;
        {
          std::lock_guard lk(state_mu);
          can_reload = static_cast<bool>(swap_fn);
          is_loading = loading;
          reload_id = last_loaded_model_id;
        }
        if (!is_loading && can_reload && !reload_id.empty()) {
          const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::system_clock::now().time_since_epoch()).count();
          nlohmann::ordered_json out = {
              {"object", "list"},
              {"data", nlohmann::ordered_json::array({nlohmann::ordered_json::object({
                           {"id", reload_id},
                           {"object", "model"},
                           {"created", now_ts},
                           {"owned_by", CX_BRAND_SLUG},
                           {"loaded", false},
                       })})}};
          reply(res, HttpReply{200, "application/json", out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
          return;
        }
        reply(res, unavailable_reply(false));
        return;
      }
      const std::string active_id = lease ? lease.api->model_id() : std::string();
      const int64_t now_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                 std::chrono::system_clock::now().time_since_epoch()).count();
      nlohmann::ordered_json arr = nlohmann::ordered_json::array();
      bool saw_active = false;
      for (const auto& entry : cat_copy) {
        const bool is_loaded = (!active_id.empty() && entry.id == active_id);
        if (is_loaded) saw_active = true;
        arr.push_back({{"id", entry.id},
                       {"object", "model"},
                       {"created", now_ts},
                       {"owned_by", CX_BRAND_SLUG},
                       {"loaded", is_loaded}});
      }
      if (!active_id.empty() && !saw_active) {
        nlohmann::ordered_json active_obj = nlohmann::ordered_json::object({
            {"id", active_id},
            {"object", "model"},
            {"created", now_ts},
            {"owned_by", CX_BRAND_SLUG},
            {"loaded", true},
        });
        arr.insert(arr.begin(), std::move(active_obj));
      }
      nlohmann::ordered_json out = {{"object", "list"}, {"data", std::move(arr)}};
      reply(res, HttpReply{200, "application/json", out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
    });
    auto handle_swap_or_load = [this, wait_for_initial_load_and_lock_swap, model_not_found_reply,
                                extract_req_model](const httplib::Request& req, httplib::Response& res) {
      std::unique_lock slk = wait_for_initial_load_and_lock_swap();
      if (!slk.owns_lock()) {
        reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
        return;
      }
      HttpServer::SwapFn fn_copy;
      std::vector<HttpModelEntry> cat_copy;
      std::string active_id;
      std::string last_loaded_id;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
          return;
        }
        fn_copy = swap_fn;
        cat_copy = catalog;
        if (active_api) active_id = active_api->model_id();
        last_loaded_id = last_loaded_model_id;
      }
      if (!fn_copy) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model hot-swap not enabled on this server","type":"invalid_request_error"}})"});
        return;
      }
      // R4 P1-5: Make plain `POST /v1/models/load {"model": active_id}` (with no swap override fields) idempotent
      // without tearing down or re-running `swap_fn` when `active_id` is already loaded!
      if (req.path == "/v1/models/load" && !active_id.empty()) {
        try {
          const auto lj = nlohmann::json::parse(req.body);
          if (lj.is_object() && lj.contains("model") && lj["model"].is_string() &&
              lj["model"].get<std::string>() == active_id) {
            bool has_overrides = false;
            for (const char* k : {"model_id", "kv", "drafter", "lora", "slots", "ctx"}) {
              if (lj.contains(k) && !lj[k].is_null()) {
                has_overrides = true;
                break;
              }
            }
            if (!has_overrides) {
              nlohmann::ordered_json out = {
                  {"status", "loaded"},
                  {"loaded", true},
                  {"model", active_id},
                  {"already_loaded", true},
              };
              reply(res, HttpReply{200, "application/json",
                                   out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
              return;
            }
          }
        } catch (...) {
        }
      }
      // In Router Mode (`!catalog.empty()`), strictly restrict `/v1/models/load|swap` to known catalog IDs, the
      // active model, or the last published public ID (BX P0-5 + R3 P1-1), rejecting unknown models / arbitrary
      // paths with 404 BEFORE touching live model A!
      if (!cat_copy.empty()) {
        const std::string want = extract_req_model(req.body);
        if (!want.empty()) {
          bool known = (want == active_id) || (!last_loaded_id.empty() && want == last_loaded_id);
          if (!known) {
            for (const auto& entry : cat_copy) {
              if (entry.id == want) {
                known = true;
                break;
              }
            }
          }
          if (!known) {
            reply(res, model_not_found_reply(want));
            return;
          }
        }
      }
      {
        std::lock_guard lk(state_mu);
        swapping = true;
      }
      struct SwapGuard {
        Impl* self;
        ~SwapGuard() {
          std::lock_guard lk(self->state_mu);
          self->swapping = false;
        }
      } sguard{this};
      auto publish = [this](Api* next_api) { publish_from_swap(next_api); };
      try {
        reply(res, fn_copy(req.body, publish));
      } catch (const std::exception& e) {
        reply(res, HttpReply{500, "application/json", json_error(e.what(), "server_error")});
      }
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
      bool can_reload = false;
      {
        std::lock_guard lk(state_mu);
        if (shutting_down) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"server is shutting down","type":"server_error"}})"});
          return;
        }
        fn_copy = unload_fn;
        can_reload = static_cast<bool>(swap_fn);
        if (fn_copy && can_reload) swapping = true;
      }
      if (!fn_copy) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model unload not enabled on this server","type":"invalid_request_error"}})"});
        return;
      }
      if (!can_reload) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model unload disabled in single-model mode without a reload/swap handler","type":"invalid_request_error"}})"});
        return;
      }
      struct SwapGuard {
        Impl* self;
        ~SwapGuard() {
          std::lock_guard lk(self->state_mu);
          self->swapping = false;
        }
      } sguard{this};
      auto publish = [this](Api* next_api) { publish_from_swap(next_api); };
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
                                      {"owned_by", CX_BRAND_SLUG},
                                      {"loaded", false}};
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
    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      reply(res, lease ? lease.api->metrics() : HttpReply{503, "text/plain", ""});
    });
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
      auto lease = acquire_api(/*allow_during_drain=*/false, nullptr, /*exempt_overload=*/true);
      if (lease) {
        reply(res, lease.api->health());
        return;
      }
      bool is_loading = false;
      bool is_swapping = false;
      bool can_idle = false;
      std::string pmodel;
      {
        std::lock_guard lk(state_mu);
        is_loading = loading;
        is_swapping = swapping;
        can_idle = !catalog.empty() || static_cast<bool>(swap_fn);
        pmodel = pending_model;
      }
      if (is_loading) {
        nlohmann::ordered_json j = {{"status", "loading"}};
        if (!pmodel.empty()) j["model"] = pmodel;
        reply(res, HttpReply{503, "application/json", j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)});
      } else if (is_swapping) {
        reply(res, HttpReply{503, "application/json", R"({"status":"swapping"})"});
      } else if (can_idle) {
        reply(res, HttpReply{200, "application/json", R"({"status":"ok","loaded":false})"});
      } else {
        reply(res, HttpReply{503, "application/json", R"({"status":"unavailable"})"});
      }
    });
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
    auto ollama = [this, acquire_api_for_model, extract_req_model](bool chat) {
      return [this, chat, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = req.is_connection_closed;
        auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/true);
        if (!lease) return;
        OllamaResult o = chat ? ollama_chat(*lease.api, req.body, lease.api->model_id(), is_closed)
                              : ollama_generate(*lease.api, req.body, lease.api->model_id(), is_closed);
        if (o.stream) stream_lines(res, o, is_closed, std::make_shared<ApiLease>(std::move(lease)));
        else reply(res, o.reply);
      };
    };
    svr.Post("/api/chat", ollama(true));
    svr.Post("/api/generate", ollama(false));
    svr.Post("/api/embed", [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/true);
      if (!lease) return;
      reply(res, ollama_embed(*lease.api, req.body, lease.api->model_id(), is_closed));
    });
    svr.Post("/api/embeddings", [this, acquire_api_for_model, extract_req_model](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = req.is_connection_closed;
      auto lease = acquire_api_for_model(extract_req_model(req.body), res, /*allow_ollama_tag_strip=*/true);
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
    svr.Post("/api/show", [this, extract_req_model, model_not_found_reply](const httplib::Request& req, httplib::Response& res) {
      std::string want = extract_req_model(req.body);
      auto lease = acquire_api();
      std::vector<HttpModelEntry> cat_copy;
      {
        std::lock_guard lk(state_mu);
        cat_copy = catalog;
      }
      auto matches_ollama = [](const std::string& req_m, const std::string& id) {
        if (req_m == id) return true;
        if (req_m.size() > 7 && req_m.compare(req_m.size() - 7, 7, ":latest") == 0 &&
            req_m.compare(0, req_m.size() - 7, id) == 0) {
          return true;
        }
        return false;
      };
      if (lease && (want.empty() || matches_ollama(want, lease.api->model_id()))) {
        reply(res, ollama_show(lease.api->model_id(), lease.api->model_meta(), lease.api->supports_vision()));
        return;
      }
      if (!cat_copy.empty() && !want.empty()) {
        for (const auto& entry : cat_copy) {
          if (matches_ollama(want, entry.id)) {
            reply(res, ollama_show(entry.id, entry.meta, false));
            return;
          }
        }
        reply(res, model_not_found_reply(want));
        return;
      }
      reply(res, lease ? ollama_show(lease.api->model_id(), lease.api->model_meta(), lease.api->supports_vision())
                       : HttpReply{503, "application/json", "{}"});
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
      if (!log.is_open()) return;
      double ms = 0.0;
      if (req.start_time_ != (std::chrono::steady_clock::time_point::min)()) {
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req.start_time_).count();
        if (ms < 0.0) ms = 0.0;
      }
      access(req, res.status, ms);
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
  if (!is_loopback(m.c.host) && m.c.api_key.empty())
    fail("refusing to listen on {} without an API key (--api-key or VX_API_KEY): only localhost is open by default", m.c.host);
  for (unsigned char ch : m.c.cors_allow_origin) {
    if (ch < 0x20 || ch == 0x7f) fail("invalid control character in --cors-allow-origin");
  }
  if (!m.c.access_log.empty()) {
    const std::filesystem::path log_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(m.c.access_log.data()), m.c.access_log.size()));
    m.log.open(log_path, std::ios::app);
    if (!m.log.is_open()) fail("cannot open access log: {}", m.c.access_log);
  }
  int eff_threads = m.c.threads;
  if (!m.c.threads_explicit && eff_threads == 64) {
    if (const char* et = std::getenv("VX_HTTP_THREADS"); et && *et) {
      const int v = std::atoi(et);
      if (v > 0) eff_threads = v;
    }
  }
  const int threads = std::clamp(eff_threads, 4, 1024);
  m.max_concurrent_req = threads;
  const size_t pool_threads = static_cast<size_t>(std::max(threads + 16, std::min(threads * 2 + 4, 1024)));
  int ka_timeout = m.c.keep_alive_timeout_sec;
  if (!m.c.keep_alive_timeout_explicit && ka_timeout == 60) {
    if (const char* ek = std::getenv("VX_HTTP_KEEP_ALIVE_TIMEOUT"); ek && *ek) {
      const int v = std::atoi(ek);
      if (v > 0) ka_timeout = v;
    }
  }
  int ka_max = m.c.keep_alive_max_count;
  if (!m.c.keep_alive_max_explicit && ka_max == 1000) {
    if (const char* em = std::getenv("VX_HTTP_KEEP_ALIVE_MAX"); em && *em) {
      const int v = std::atoi(em);
      if (v > 0) ka_max = v;
    }
  }
  m.svr.new_task_queue = [pool_threads] {
    return new httplib::ThreadPool(pool_threads, 0, pool_threads * 4);
  };
  m.svr.set_keep_alive_timeout(std::max(1, ka_timeout));
  m.svr.set_keep_alive_max_count(static_cast<size_t>(std::max(1, ka_max)));
  m.svr.set_read_timeout(30);
  m.svr.set_header_read_timeout(m.c.header_read_timeout_ms > 0 ? m.c.header_read_timeout_ms : 10000);
  m.svr.set_write_timeout(600);
  m.svr.set_payload_max_length(64ull << 20);
  m.routes();
  std::string bind_host = m.c.host;
  if (bind_host.size() >= 2 && bind_host.front() == '[' && bind_host.back() == ']') {
    bind_host = bind_host.substr(1, bind_host.size() - 2);
  }
  if (m.c.port == 0) {
    m.bound = m.svr.bind_to_any_port(bind_host);
    if (m.bound <= 0) fail("cannot bind {}", m.c.host);
  } else {
    if (!m.svr.bind_to_port(bind_host, m.c.port)) fail("cannot bind {}:{} (in use?)", m.c.host, m.c.port);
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
    }
    m.load_cv.notify_all();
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
      impl_->active_api = api;
      impl_->cancel_api = api;
      impl_->last_loaded_model_id = api->model_id();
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
      impl_->active_api = api;
      impl_->cancel_api = api;
      impl_->last_loaded_model_id = api->model_id();
      impl_->loading = false;
      impl_->pending_model.clear();
    }
  }
  if (api) impl_->load_cv.notify_all();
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

std::shared_ptr<ResponseStore> HttpServer::response_store() const {
  return impl_->response_store;
}

}  // namespace vx::serve
