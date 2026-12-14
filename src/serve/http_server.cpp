#include "serve/http_server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string_view>
#include <thread>

#include <httplib/httplib.h>

#include "core/error.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sha256.h"
#include "serve/webui.h"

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
std::string trim_ows(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
  return std::string(sv);
}
bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
  }
  return true;
}
bool is_same_loopback_origin(std::string_view origin_raw, std::string_view host_raw,
                             std::string_view host_no_port, int bound_port) {
  if (bound_port <= 0 || host_no_port.empty()) return false;
  const std::string origin = trim_ows(origin_raw);
  const std::string host = trim_ows(host_raw);
  if (origin.empty() || host.empty()) return false;
  int host_port = 80;
  if (host.size() > host_no_port.size()) {
    if (host[host_no_port.size()] != ':') return false;
    const std::string_view p_sv = std::string_view(host).substr(host_no_port.size() + 1);
    if (!valid_port_str(p_sv)) return false;
    host_port = std::stoi(std::string(p_sv));
  }
  if (host_port != bound_port) return false;
  if (ascii_iequals(origin, "http://" + host)) return true;
  if (bound_port == 80 && ascii_iequals(origin, "http://" + std::string(host_no_port))) return true;
  return false;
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
bool accept_prefers_html(std::string_view accept) {
  double q_html = -1.0;
  double q_non_html = -1.0;
  size_t pos = 0;
  while (pos <= accept.size()) {
    const size_t comma = accept.find(',', pos);
    const std::string_view item = (comma == std::string_view::npos)
                                      ? accept.substr(pos)
                                      : accept.substr(pos, comma - pos);
    pos = (comma == std::string_view::npos) ? (accept.size() + 1) : (comma + 1);
    const std::string ess = media_type_essence(item);
    if (ess.empty()) continue;
    double q = 1.0;
    size_t semi = item.find(';');
    while (semi != std::string_view::npos) {
      const size_t next_semi = item.find(';', semi + 1);
      std::string_view param = (next_semi == std::string_view::npos)
                                   ? item.substr(semi + 1)
                                   : item.substr(semi + 1, next_semi - semi - 1);
      semi = next_semi;
      const std::string p_trim = trim_ows(param);
      if (p_trim.size() >= 2 && (p_trim[0] == 'q' || p_trim[0] == 'Q') && p_trim[1] == '=') {
        try {
          q = std::clamp(std::stod(p_trim.substr(2)), 0.0, 1.0);
        } catch (...) {
          q = 0.0;
        }
      }
    }
    if (ess == "text/html" || ess == "application/xhtml+xml") {
      if (q > q_html) q_html = q;
    } else if (ess == "application/json" || ess == "text/plain") {
      if (q > q_non_html) q_non_html = q;
    }
  }
  return q_html > 0.0 && q_html >= q_non_html;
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
}  // namespace

struct HttpServer::Impl {
  Api& api;
  HttpConfig c;
  httplib::Server svr;
  std::thread th;
  int bound = 0;
  std::mutex log_mu;
  std::ofstream log;

  Impl(Api& a, const HttpConfig& cfg) : api(a), c(cfg) {
    svr.set_tcp_nodelay(true);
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
  static void stream(httplib::Response& res, const Api::Result& r) {
    auto q = r.stream;
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(r.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 1000, timed_out)) {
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
          if (sink.is_writable && !sink.is_writable()) {
            q->client_gone();
            return false;
          }
          static const std::string ping = ": ping\n\n";  // SSE comment keeps proxies and idle checks quiet
          if (!sink.write(ping.data(), ping.size())) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  // Ollama's streaming form: one JSON object per line (application/x-ndjson), converted from the OpenAI events
  static void stream_lines(httplib::Response& res, const OllamaResult& o) {
    auto q = o.stream;
    auto conv = o.line;
    res.status = 200;
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [q, conv](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 1000, timed_out)) {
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
          if (sink.is_writable && !sink.is_writable()) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  void routes() {
    svr.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
      if (!c.cors_allow_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", c.cors_allow_origin);
        res.set_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key, openai-beta, x-stainless-lang, x-stainless-package-version, "
            "x-stainless-os, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version, "
            "x-stainless-retry-count, x-stainless-timeout");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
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
        const bool same_webui_origin =
            !c.no_webui && !origin_hdr.empty() && is_same_loopback_origin(origin_hdr, raw_host, host_hdr, bound);
        if (!origin_hdr.empty() && !same_webui_origin &&
            (c.cors_allow_origin.empty() || (c.cors_allow_origin != "*" && c.cors_allow_origin != origin_hdr))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"cross-origin browser request blocked on unauthenticated localhost; pass --cors-allow-origin <origin> or --api-key <key> (with --host 0.0.0.0 if listening beyond loopback)","type":"invalid_request_error","param":null,"code":"forbidden_origin"}})json",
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
      if (!c.api_key.empty()) {
        // Static zero-secret Web Studio HTML shell (/ui, /studio, /favicon.svg, or browser GET / with Accept: text/html)
        // is allowed to load so the browser can prompt for the Bearer API key; all data/API endpoints enforce auth.
        const bool is_static_webui =
            !c.no_webui && (req.method == "GET" || req.method == "HEAD") &&
            (req.path == "/ui" || req.path == "/studio" || req.path == "/favicon.svg" ||
             (req.path == "/" && accept_prefers_html(req.get_header_value("Accept"))));
        if (!is_static_webui) {
          const std::string h = req.get_header_value("Authorization");
          const std::string want = "Bearer " + c.api_key;
          if (!same_key(h, want)) {
            res.status = 401;
            res.set_content(R"({"error":{"message":"invalid or missing API key","type":"invalid_request_error","param":null,"code":"invalid_api_key"}})",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
          }
        }
      }
      return httplib::Server::HandlerResponse::Unhandled;
    });
    auto post_gen = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        Api::Result r = chat ? api.chat(req.body, is_closed) : api.completions(req.body, is_closed);
        if (r.stream) stream(res, r);
        else reply(res, r.reply);
      };
    };
    auto serve_webui = [this](httplib::Response& res) {
      if (c.no_webui) {
        res.status = 404;
        res.set_content(R"json({"error":{"message":"webui is disabled (--no-webui)","type":"invalid_request_error","param":null,"code":"not_found"}})json",
                        "application/json");
        return;
      }
      res.status = 200;
      res.set_header("Cache-Control", "no-cache");
      res.set_header("X-Content-Type-Options", "nosniff");
      res.set_header("X-Frame-Options", "DENY");
      res.set_header("Cross-Origin-Opener-Policy", "same-origin");
      res.set_header("Cross-Origin-Embedder-Policy", "require-corp");
      res.set_header("Cross-Origin-Resource-Policy", "same-origin");
      res.set_header("Content-Security-Policy",
                     "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                     "img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; "
                     "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
      const std::string_view html = webui_html();
      res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr.Get("/", [this, serve_webui](const httplib::Request& req, httplib::Response& res) {
      if (!c.no_webui && accept_prefers_html(req.get_header_value("Accept"))) {
        serve_webui(res);
        return;
      }
      res.status = 200;
      res.set_content("Ollama is running", "text/plain");
    });
    svr.Get("/ui", [serve_webui](const httplib::Request&, httplib::Response& res) { serve_webui(res); });
    svr.Get("/studio", [serve_webui](const httplib::Request&, httplib::Response& res) { serve_webui(res); });
    svr.Get("/favicon.svg", [this](const httplib::Request&, httplib::Response& res) {
      if (c.no_webui) {
        res.status = 404;
        return;
      }
      res.status = 200;
      res.set_header("Cache-Control", "public, max-age=3600");
      res.set_header("X-Content-Type-Options", "nosniff");
      res.set_header("Cross-Origin-Resource-Policy", "same-origin");
      const std::string_view svg = webui_favicon_svg();
      res.set_content(svg.data(), svg.size(), "image/svg+xml");
    });
    svr.Post("/v1/chat/completions", post_gen(true));
    svr.Post("/v1/completions", post_gen(false));
    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.models()); });
    svr.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      reply(res, api.model_by_id(req.matches[1]));
    });
    svr.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.status()); });
    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.metrics()); });
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.health()); });
    svr.Post("/v1/cancel", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.cancel(req.body)); });
    svr.Post("/v1/sleep", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.sleep_wake(true)); });
    svr.Post("/v1/wake", [this](const httplib::Request&, httplib::Response& res) { reply(res, api.sleep_wake(false)); });
    auto ollama = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        OllamaResult o = chat ? ollama_chat(api, req.body, api.model_id(), is_closed)
                              : ollama_generate(api, req.body, api.model_id(), is_closed);
        if (o.stream) stream_lines(res, o);
        else reply(res, o.reply);
      };
    };
    svr.Post("/api/chat", ollama(true));
    svr.Post("/api/generate", ollama(false));
    svr.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) { reply(res, ollama_tags(api.model_id(), api.model_meta())); });
    svr.Get("/api/version", [](const httplib::Request&, httplib::Response& res) { reply(res, ollama_version()); });
    svr.Get("/api/ps", [this](const httplib::Request&, httplib::Response& res) { reply(res, ollama_ps(api.model_id(), api.sleeping(), api.model_meta())); });
    svr.Post("/api/show", [this](const httplib::Request&, httplib::Response& res) { reply(res, ollama_show(api.model_id(), api.model_meta())); });
    svr.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.tokenize(req.body)); });
    svr.Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) { reply(res, api.detokenize(req.body)); });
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

HttpServer::HttpServer(Api& api, const HttpConfig& c) : impl_(std::make_unique<Impl>(api, c)) {}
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
  const int threads = std::max(4, m.c.threads);
  m.svr.new_task_queue = [threads] {
    return new httplib::ThreadPool(static_cast<size_t>(threads), 0, static_cast<size_t>(threads) * 4);
  };
  m.svr.set_read_timeout(30);
  m.svr.set_header_read_timeout(m.c.header_read_timeout_ms > 0 ? m.c.header_read_timeout_ms : 10000);
  m.svr.set_write_timeout(600);
  m.svr.set_payload_max_length(64ull << 20);
  m.routes();
  if (m.c.port == 0) {
    m.bound = m.svr.bind_to_any_port(m.c.host);
    if (m.bound <= 0) fail("cannot bind {}", m.c.host);
  } else {
    if (!m.svr.bind_to_port(m.c.host, m.c.port)) fail("cannot bind {}:{} (in use?)", m.c.host, m.c.port);
    m.bound = m.c.port;
  }
  m.th = std::thread([&m] { m.svr.listen_after_bind(); });
  m.svr.wait_until_ready();
}

void HttpServer::stop() {
  if (!impl_) return;
  if (impl_->svr.is_running()) impl_->svr.stop();
  if (impl_->th.joinable()) impl_->th.join();
}

int HttpServer::port() const { return impl_->bound; }

void HttpServer::wait() {
  if (impl_->th.joinable()) impl_->th.join();
}

}  // namespace vx::serve
