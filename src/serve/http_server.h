#pragma once
// HTTP server front-end (cpp-httplib, MIT, third_party/httplib): routes OpenAI and Ollama endpoints to serve::Api,
// streams SSE responses, and enforces API-key authentication. Bound to localhost by default; binding to any non-loopback
// address requires an API key (start() refuses otherwise). Makes no outbound network connections; logs remain local.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "serve/openai.h"

namespace vx::serve {

struct HttpModelEntry {
  std::string id;
  ModelMeta meta;
  bool loaded = false;
};

struct HttpConfig {
  std::string host = "127.0.0.1";
  int port = 8080;              // 0 = any free port (tests)
  std::string api_key;          // required unless host is a loopback address
  bool allow_unauthenticated = false;  // explicit opt-in to bind non-loopback host without --api-key
  std::string cors_allow_origin;  // "" by default per SECURITY.md (blocks cross-origin localhost; set explicitly to enable CORS)
  int threads = 32;             // connection threads (each streaming request holds one)
  int read_timeout_s = 30;      // socket read timeout in seconds
  int keep_alive_timeout_s = 5;        // HTTP/1.1 Keep-Alive idle timeout in seconds
  int keep_alive_max_count = 100;      // max pipelined/reused requests per Keep-Alive TCP connection
  int header_read_timeout_ms = 10000;  // monotonic total deadline from request line to end of headers (Slowloris guard)
  int write_timeout_s = 600;           // socket write timeout in seconds (increase for 256K-1M long-context requests)
  int payload_max_mib = 64;            // maximum HTTP request body size in MiB (increase for large multimodal payloads)
  std::string access_log;       // file for one line per request ("" = none)
  bool verbose = false;         // log request status and latency to stderr
};

bool is_loopback(const std::string& host);

class HttpServer {
 public:
  HttpServer(Api& api, const HttpConfig& c);
  HttpServer(Api* api, const HttpConfig& c);  // nullable for async startup / Router Mode
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  void start();          // binds and serves on a thread; throws if the address is refused or busy
  // Marks server shutting down (rejecting new requests and swaps), safely invokes `cancel_active` while any active
  // runtime is pinned against concurrent hot-swap teardown, then stops the listener and joins all HTTP worker threads.
  void begin_shutdown(std::function<void()> cancel_active);
  void stop();
  int port() const;      // the bound port
  void wait();           // until stop()
  // Async startup & Router Mode state management:
  void set_loading_state(bool loading, std::string pending_model = {});
  // Runs initial startup model load serialized under `swap_mu` so concurrent `/v1/models/load`,
  // `/v1/models/swap`, and `/v1/models/unload` requests wait cleanly instead of overlapping GPU loads.
  bool load_initial_api(std::string pending_model,
                        std::function<Api*()> loader,
                        std::string& err_out);
  void publish_api(Api* api);
  void set_model_catalog(std::vector<HttpModelEntry> catalog);
  // Live model hot-swap / load (`POST /v1/models/swap`, `POST /v1/models/load`) & unload (`POST /v1/models/unload`).
  using SwapFn = std::function<HttpReply(const std::string& body, std::function<void(Api*)> publish)>;
  using UnloadFn = std::function<HttpReply(std::function<void(Api*)> publish)>;
  void set_swap_handler(SwapFn fn);
  void set_unload_handler(UnloadFn fn);
  // Server-lifetime Responses API LRU store (survives model hot-swaps; partitioned by model_id).
  std::shared_ptr<ResponseStore> response_store() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::serve
