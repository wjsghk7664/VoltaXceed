#pragma once
// Strict SSRF-safe remote image fetcher for Vision APIs (OpenAI image_url / Anthropic image.source.url).
//
// Security guarantees:
// - Allows ONLY http:// and https:// schemes; rejects userinfo (user:pass@), control chars, and empty hosts.
// - Resolves DNS via getaddrinfo() and validates EVERY returned IPv4/IPv6 address against private, loopback,
//   link-local / cloud-metadata (169.254.0.0/16), CGNAT (100.64.0.0/10), multicast, reserved, IPv4-mapped IPv6
//   (::ffff:0:0/96), NAT64 (64:ff9b::/96), and ULA (fc00::/7) ranges. Fails immediately if ANY address is blocked.
// - Connects directly to the validated sockaddr (eliminating DNS rebinding TOCTOU).
// - Performs full TLS certificate + hostname verification over the pinned socket (OpenSSL via dlopen on Linux,
//   Schannel + CryptoAPI on Windows).
// - Handles HTTP redirects manually (up to 3 hops), re-running full URL + DNS + SSRF checks on every Location.
// - Enforces connect (5 s) and read (10 s) timeouts, byte size caps (both Content-Length and streaming), and
//   verifies image magic bytes (PNG, JPEG, GIF, WebP, BMP).
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct sockaddr;

namespace vx::serve {

inline constexpr size_t kDefaultMaxRemoteImageBytes = 32u * 1024u * 1024u;  // 32 MiB

// Returns true if the socket address belongs to any SSRF-blocked range (loopback, private, link-local,
// cloud metadata, CGNAT, multicast, reserved, documentation, IPv4-mapped/NAT64 of blocked IPv4, etc.).
bool is_ssrf_blocked_ip(const sockaddr* sa, std::string* reason = nullptr);

// Verifies magic bytes for PNG, JPEG, GIF, WebP, or BMP.
bool has_valid_image_magic(const uint8_t* data, size_t n);

// Check whether remote image fetching is permitted by config + VX_ALLOW_REMOTE_IMAGES env var.
bool remote_images_allowed(bool config_allow = true);

// Fetches an image over HTTP/HTTPS with strict SSRF protection, pinned-IP connect, TLS cert verification,
// manual redirect re-validation, size limit, and magic-byte verification.
// On failure, returns false, sets `err`, and sets `*out_http_status` (400 for invalid/blocked URLs or non-image
// payloads, 502/504 for upstream fetch/timeout failures) when non-null.
bool fetch_remote_image_ssrf_safe(std::string_view url,
                                  size_t max_bytes,
                                  std::vector<uint8_t>& out_bytes,
                                  std::string& err,
                                  int* out_http_status = nullptr,
                                  bool allow_remote = true);

}  // namespace vx::serve
