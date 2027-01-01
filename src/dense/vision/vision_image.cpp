#include "vision/vision_image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>

#include "core/error.h"
#include "platform/platform.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef SECURITY_WIN32
#define SECURITY_WIN32
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <security.h>
#include <schannel.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include "stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace axd::vision {

namespace {

constexpr double kPi = 3.14159265358979323846;

double sinc_pi(double x) {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = kPi * x;
  return std::sin(px) / px;
}

double lanczos3_kernel(double x) {
  const double ax = std::abs(x);
  if (ax >= 3.0) return 0.0;
  return sinc_pi(ax) * sinc_pi(ax / 3.0);
}

// Exact PIL / torchvision Keys bicubic kernel (`a = -0.5`).
double bicubic_kernel(double x) {
  const double ax = std::abs(x);
  if (ax < 1.0) {
    return ((1.5 * ax - 2.5) * ax) * ax + 1.0;
  }
  if (ax < 2.0) {
    return (((-0.5 * ax + 2.5) * ax) - 4.0) * ax + 2.0;
  }
  return 0.0;
}

struct AxisFilter {
  std::vector<int> start;
  std::vector<int> count;
  std::vector<int> offsets;
  std::vector<float> weights;
};

template <typename KernelFn>
AxisFilter build_separable_filter(int src_len, int dst_len, double base_support, KernelFn kernel_fn) {
  AxisFilter f;
  f.start.resize(static_cast<size_t>(dst_len));
  f.count.resize(static_cast<size_t>(dst_len));
  f.offsets.resize(static_cast<size_t>(dst_len));

  const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
  const double filter_scale = std::max(1.0, scale);
  const double support = base_support * filter_scale;
  const double inv_fs = 1.0 / filter_scale;

  for (int i = 0; i < dst_len; ++i) {
    const double center = (static_cast<double>(i) + 0.5) * scale;
    const int xmin = std::max(0, static_cast<int>(std::floor(center - support)));
    const int xmax = std::min(src_len, static_cast<int>(std::ceil(center + support)));
    const int n = std::max(1, xmax - xmin);
    f.start[static_cast<size_t>(i)] = xmin;
    f.count[static_cast<size_t>(i)] = n;
    f.offsets[static_cast<size_t>(i)] = static_cast<int>(f.weights.size());

    double wsum = 0.0;
    const size_t w0 = f.weights.size();
    for (int x = xmin; x < xmin + n; ++x) {
      const double t = (static_cast<double>(x) + 0.5 - center) * inv_fs;
      const double w = kernel_fn(t);
      f.weights.push_back(static_cast<float>(w));
      wsum += w;
    }
    if (std::abs(wsum) > 1e-12) {
      const float inv_s = static_cast<float>(1.0 / wsum);
      for (int k = 0; k < n; ++k) f.weights[w0 + static_cast<size_t>(k)] *= inv_s;
    } else {
      f.weights[w0] = 1.0f;
    }
  }
  return f;
}

AxisFilter build_lanczos3_filter(int src_len, int dst_len) {
  return build_separable_filter(src_len, dst_len, 3.0, lanczos3_kernel);
}

AxisFilter build_bicubic_filter(int src_len, int dst_len) {
  return build_separable_filter(src_len, dst_len, 2.0, bicubic_kernel);
}

std::vector<float> apply_separable_resize_rgb_f32(const RgbImage& img,
                                                  int dst_h,
                                                  int dst_w,
                                                  const AxisFilter& fx,
                                                  const AxisFilter& fy,
                                                  bool round_to_u8) {
  const int src_w = img.width;
  const int src_h = img.height;
  std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3u);
  for (int y = 0; y < src_h; ++y) {
    const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(y) * src_w * 3u;
    float* tmp_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3u;
    for (int dx = 0; dx < dst_w; ++dx) {
      const int x0 = fx.start[static_cast<size_t>(dx)];
      const int cnt = fx.count[static_cast<size_t>(dx)];
      const float* w = fx.weights.data() + fx.offsets[static_cast<size_t>(dx)];
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < cnt; ++k) {
        const float wk = w[k];
        const uint8_t* p = src_row + static_cast<size_t>(x0 + k) * 3u;
        r += wk * static_cast<float>(p[0]);
        g += wk * static_cast<float>(p[1]);
        b += wk * static_cast<float>(p[2]);
      }
      tmp_row[static_cast<size_t>(dx) * 3u + 0u] = r;
      tmp_row[static_cast<size_t>(dx) * 3u + 1u] = g;
      tmp_row[static_cast<size_t>(dx) * 3u + 2u] = b;
    }
  }

  std::vector<float> out(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u);
  const size_t n_vals = static_cast<size_t>(dst_w) * 3u;
  for (int dy = 0; dy < dst_h; ++dy) {
    const int y0 = fy.start[static_cast<size_t>(dy)];
    const int cnt = fy.count[static_cast<size_t>(dy)];
    const float* w = fy.weights.data() + fy.offsets[static_cast<size_t>(dy)];
    float* dst_row = out.data() + static_cast<size_t>(dy) * dst_w * 3u;
    std::fill_n(dst_row, n_vals, 0.0f);
    for (int k = 0; k < cnt; ++k) {
      const float wk = w[k];
      const float* t_row = tmp.data() + static_cast<size_t>(y0 + k) * dst_w * 3u;
      for (size_t i = 0; i < n_vals; ++i) dst_row[i] += wk * t_row[i];
    }
    for (size_t i = 0; i < n_vals; ++i) {
      const float v = round_to_u8 ? std::round(dst_row[i]) : dst_row[i];
      dst_row[i] = std::clamp(v, 0.0f, 255.0f);
    }
  }
  return out;
}

}  // namespace

std::vector<uint8_t> base64_decode(std::string_view b64) {
  static constexpr std::array<int8_t, 256> kTable = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('-')] = 62;  // url-safe variant
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('_')] = 63;  // url-safe variant
    return t;
  }();

  std::vector<uint8_t> out;
  out.reserve((b64.size() * 3) / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char ch : b64) {
    if (ch == '=') break;
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
    const int8_t v = kTable[ch];
    if (v < 0) vx::fail("vision: invalid base64 character (0x{:02x})", static_cast<unsigned>(ch));
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

std::string base64_encode(std::span<const uint8_t> bytes) {
  static constexpr char kAlpha[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2u) / 3u) * 4u);
  size_t i = 0;
  while (i + 3u <= bytes.size()) {
    const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) |
                       (static_cast<uint32_t>(bytes[i + 1u]) << 8) |
                       static_cast<uint32_t>(bytes[i + 2u]);
    out.push_back(kAlpha[(v >> 18) & 0x3Fu]);
    out.push_back(kAlpha[(v >> 12) & 0x3Fu]);
    out.push_back(kAlpha[(v >> 6) & 0x3Fu]);
    out.push_back(kAlpha[v & 0x3Fu]);
    i += 3u;
  }
  const size_t rem = bytes.size() - i;
  if (rem == 1u) {
    const uint32_t v = static_cast<uint32_t>(bytes[i]) << 16;
    out.push_back(kAlpha[(v >> 18) & 0x3Fu]);
    out.push_back(kAlpha[(v >> 12) & 0x3Fu]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2u) {
    const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) |
                       (static_cast<uint32_t>(bytes[i + 1u]) << 8);
    out.push_back(kAlpha[(v >> 18) & 0x3Fu]);
    out.push_back(kAlpha[(v >> 12) & 0x3Fu]);
    out.push_back(kAlpha[(v >> 6) & 0x3Fu]);
    out.push_back('=');
  }
  return out;
}

namespace {

#if defined(_WIN32)
using VisSock = SOCKET;
constexpr VisSock kVisInvalidSock = INVALID_SOCKET;
using VisSockLen = int;
void vis_close_sock(VisSock s) {
  if (s != kVisInvalidSock) ::closesocket(s);
}
void ensure_vision_net_init() {
  static std::once_flag once;
  std::call_once(once, []() {
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
      vx::fail("vision: WSAStartup(2.2) failed");
    }
  });
}
#else
using VisSock = int;
constexpr VisSock kVisInvalidSock = -1;
using VisSockLen = socklen_t;
void vis_close_sock(VisSock s) {
  if (s >= 0) ::close(s);
}
void ensure_vision_net_init() {}
#endif

uint32_t read_u32_be(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) |
         static_cast<uint32_t>(p[3]);
}

bool vis_starts_with_ci(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  for (size_t i = 0; i < prefix.size(); ++i) {
    unsigned char a = static_cast<unsigned char>(s[i]);
    unsigned char b = static_cast<unsigned char>(prefix[i]);
    if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
    if (a != b) return false;
  }
  return true;
}

bool is_public_ipv4_host_order(uint32_t ip) {
  if ((ip >> 24) == 0u) return false;                    // 0.0.0.0/8 ("this" network / unspecified)
  if ((ip >> 24) == 10u) return false;                   // 10.0.0.0/8 (RFC 1918 private)
  if ((ip & 0xFFC00000u) == 0x64400000u) return false;   // 100.64.0.0/10 (CGNAT RFC 6598)
  if ((ip >> 24) == 127u) return false;                  // 127.0.0.0/8 (loopback)
  if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return false;   // 169.254.0.0/16 (link-local / cloud IMDS)
  if ((ip & 0xFFF00000u) == 0xAC100000u) return false;   // 172.16.0.0/12 (RFC 1918 private)
  if ((ip & 0xFFFFFF00u) == 0xC0000000u) return false;   // 192.0.0.0/24 (IETF protocol assignments)
  if ((ip & 0xFFFFFF00u) == 0xC0000200u) return false;   // 192.0.2.0/24 (TEST-NET-1)
  if ((ip & 0xFFFF0000u) == 0xC0A80000u) return false;   // 192.168.0.0/16 (RFC 1918 private)
  if ((ip & 0xFFFE0000u) == 0xC6120000u) return false;   // 198.18.0.0/15 (benchmarking)
  if ((ip & 0xFFFFFF00u) == 0xC6336400u) return false;   // 198.51.100.0/24 (TEST-NET-2)
  if ((ip & 0xFFFFFF00u) == 0xCB007100u) return false;   // 203.0.113.0/24 (TEST-NET-3)
  if ((ip & 0xF0000000u) == 0xE0000000u) return false;   // 224.0.0.0/4 (multicast)
  if ((ip & 0xF0000000u) == 0xF0000000u) return false;   // 240.0.0.0/4 (reserved / broadcast)
  return true;
}

bool is_public_ipv6_bytes(const uint8_t b[16]) {
  // IPv4-mapped `::ffff:w.x.y.z`
  bool z10 = true;
  for (int i = 0; i < 10; ++i) {
    if (b[i] != 0u) { z10 = false; break; }
  }
  if (z10 && b[10] == 0xFFu && b[11] == 0xFFu) {
    return is_public_ipv4_host_order(read_u32_be(b + 12));
  }
  // IPv4-translated `::ffff:0:w.x.y.z`
  bool z8 = true;
  for (int i = 0; i < 8; ++i) {
    if (b[i] != 0u) { z8 = false; break; }
  }
  if (z8 && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0u && b[11] == 0u) {
    return is_public_ipv4_host_order(read_u32_be(b + 12));
  }
  // Reject `::/96` (includes `::`, `::1`, and deprecated IPv4-compatible `::w.x.y.z`)
  if (z10 && b[10] == 0u && b[11] == 0u) return false;

  // Reject NAT64 `64:ff9b::/96` and `64:ff9b:1::/48` unconditionally (internal NAT64 translators)
  if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) return false;

  // 6to4 `2002::/16`: validate embedded IPv4 in bits 16..47
  if (b[0] == 0x20u && b[1] == 0x02u) {
    return is_public_ipv4_host_order(read_u32_be(b + 2));
  }
  // Teredo `2001:0000::/32`: reject tunnel addresses
  if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x00u && b[3] == 0x00u) return false;
  // Documentation `2001:db8::/32`
  if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x0Du && b[3] == 0xB8u) return false;
  // Benchmarking `2001:2::/48`
  if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x00u && b[3] == 0x02u && b[4] == 0x00u && b[5] == 0x00u) {
    return false;
  }
  // Discard-only `100::/64`
  if (b[0] == 0x01u && b[1] == 0x00u && b[2] == 0u && b[3] == 0u &&
      b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u) {
    return false;
  }
  // Unique Local `fc00::/7`, Link-Local `fe80::/10`, Site-Local `fec0::/10`, Multicast `ff00::/8`
  if ((b[0] & 0xFEu) == 0xFCu) return false;
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return false;
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return false;
  if (b[0] == 0xFFu) return false;

  // Require IANA Global Unicast `2000::/3`
  if ((b[0] & 0xE0u) != 0x20u) return false;
  return true;
}

bool is_public_sockaddr(const sockaddr* sa) {
  if (!sa) return false;
  if (sa->sa_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(sa);
    const uint32_t ip_host = ntohl(sin->sin_addr.s_addr);
    return is_public_ipv4_host_order(ip_host);
  }
  if (sa->sa_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(sa);
    if (sin6->sin6_scope_id != 0) return false;
    return is_public_ipv6_bytes(sin6->sin6_addr.s6_addr);
  }
  return false;
}

struct ParsedHttpUrl {
  bool https = false;
  std::string host;       // Bare hostname or IPv6 literal without `[...]`
  std::string host_hdr;   // Host header value (includes `[ipv6]` and `:port` if non-default)
  uint16_t port = 80;
  std::string target;     // `/path?query`
};

ParsedHttpUrl parse_http_url(std::string_view url) {
  if (url.size() > 8192) {
    vx::fail("vision: remote image URL exceeds 8192 byte limit");
  }
  for (unsigned char ch : url) {
    if (ch <= 0x20u || ch == 0x7Fu || ch == '\\') {
      vx::fail("vision: remote image URL contains invalid control, whitespace, or backslash character");
    }
  }
  ParsedHttpUrl u;
  std::string_view rest;
  if (vis_starts_with_ci(url, "http://")) {
    u.https = false;
    u.port = 80;
    rest = url.substr(7);
  } else if (vis_starts_with_ci(url, "https://")) {
    u.https = true;
    u.port = 443;
    rest = url.substr(8);
  } else {
    vx::fail("vision: unsupported URL scheme in '{}' (only http:// and https:// allowed)", url);
  }

  size_t path_pos = rest.find_first_of("/?#");
  std::string_view authority = (path_pos == std::string_view::npos) ? rest : rest.substr(0, path_pos);
  std::string_view tail = (path_pos == std::string_view::npos) ? std::string_view{} : rest.substr(path_pos);
  if (const size_t frag = tail.find('#'); frag != std::string_view::npos) {
    tail = tail.substr(0, frag);
  }
  if (tail.empty()) {
    u.target = "/";
  } else if (tail.front() == '?') {
    u.target = "/" + std::string(tail);
  } else {
    u.target = std::string(tail);
  }
  for (unsigned char ch : u.target) {
    if (ch <= 0x20u || ch == 0x7Fu) vx::fail("vision: control character or space in URL target");
  }

  if (authority.empty()) vx::fail("vision: empty host in URL '{}'", url);
  if (authority.find('@') != std::string_view::npos) {
    vx::fail("vision: userinfo credentials in URL are prohibited for SSRF safety");
  }

  std::string_view port_sv;
  bool is_v6_lit = false;
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string_view::npos || rb <= 1) vx::fail("vision: malformed IPv6 literal in URL '{}'", url);
    u.host = std::string(authority.substr(1, rb - 1));
    is_v6_lit = true;
    if (rb + 1 < authority.size()) {
      if (authority[rb + 1] != ':') vx::fail("vision: malformed port after IPv6 literal in URL '{}'", url);
      port_sv = authority.substr(rb + 2);
    }
  } else {
    const size_t colon = authority.rfind(':');
    if (colon != std::string_view::npos) {
      u.host = std::string(authority.substr(0, colon));
      port_sv = authority.substr(colon + 1);
    } else {
      u.host = std::string(authority);
    }
  }
  if (u.host.empty() || u.host.find('%') != std::string_view::npos) {
    vx::fail("vision: invalid or zone-scoped host in URL '{}'", url);
  }
  for (unsigned char ch : u.host) {
    if (ch <= 0x20u || ch >= 0x7Fu) vx::fail("vision: invalid character in URL host");
  }
  if (!port_sv.empty()) {
    for (char ch : port_sv) {
      if (ch < '0' || ch > '9') vx::fail("vision: non-numeric port '{}' in URL", port_sv);
    }
    const unsigned long pv = std::strtoul(std::string(port_sv).c_str(), nullptr, 10);
    if (pv == 0 || pv > 65535) vx::fail("vision: port {} out of range [1, 65535]", pv);
    u.port = static_cast<uint16_t>(pv);
  }
  const uint16_t def_port = u.https ? 443 : 80;
  const std::string bracketed = is_v6_lit ? ("[" + u.host + "]") : u.host;
  u.host_hdr = (u.port == def_port) ? bracketed : (bracketed + ":" + std::to_string(u.port));
  return u;
}

std::string resolve_redirect_url(const ParsedHttpUrl& base, std::string_view loc) {
  while (!loc.empty() && (loc.front() == ' ' || loc.front() == '\t')) loc.remove_prefix(1);
  while (!loc.empty() && (loc.back() == ' ' || loc.back() == '\t' || loc.back() == '\r' || loc.back() == '\n')) {
    loc.remove_suffix(1);
  }
  if (loc.empty()) vx::fail("vision: empty HTTP redirect Location header");
  if (vis_starts_with_ci(loc, "http://") || vis_starts_with_ci(loc, "https://")) return std::string(loc);
  if (loc.starts_with("//")) {
    return (base.https ? "https:" : "http:") + std::string(loc);
  }
  const std::string origin = (base.https ? "https://" : "http://") + base.host_hdr;
  if (loc.front() == '/') return origin + std::string(loc);
  std::string base_dir = base.target;
  if (const size_t q = base_dir.find('?'); q != std::string::npos) base_dir.resize(q);
  const size_t sl = base_dir.rfind('/');
  if (sl == std::string::npos) base_dir = "/";
  else base_dir.resize(sl + 1);
  return origin + base_dir + std::string(loc);
}

void set_vis_sock_timeouts(VisSock s, int timeout_ms) {
#if defined(_WIN32)
  const DWORD tv = static_cast<DWORD>(timeout_ms);
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
  struct timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

VisSock connect_validated_sockaddr(const sockaddr* sa, VisSockLen salen, int timeout_ms) {
  VisSock s = ::socket(sa->sa_family, SOCK_STREAM, IPPROTO_TCP);
  if (s == kVisInvalidSock) return kVisInvalidSock;

  int nodelay = 1;
#if defined(_WIN32)
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
  u_long nb = 1;
  (void)::ioctlsocket(s, FIONBIO, &nb);
#else
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  const int flags = ::fcntl(s, F_GETFL, 0);
  if (flags >= 0) (void)::fcntl(s, F_SETFL, flags | O_NONBLOCK);
#endif

  const int rc = ::connect(s, sa, salen);
  if (rc != 0) {
#if defined(_WIN32)
    const int err = ::WSAGetLastError();
    if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) {
      vis_close_sock(s);
      return kVisInvalidSock;
    }
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = POLLWRNORM;
    const int prc = ::WSAPoll(&pfd, 1, timeout_ms);
#else
    if (errno != EINPROGRESS) {
      vis_close_sock(s);
      return kVisInvalidSock;
    }
    struct pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLOUT;
    const int prc = ::poll(&pfd, 1, timeout_ms);
#endif
    if (prc <= 0) {
      vis_close_sock(s);
      return kVisInvalidSock;
    }
    int so_err = 0;
    VisSockLen optlen = static_cast<VisSockLen>(sizeof(so_err));
#if defined(_WIN32)
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &optlen) != 0 || so_err != 0)
#else
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &optlen) != 0 || so_err != 0)
#endif
    {
      vis_close_sock(s);
      return kVisInvalidSock;
    }
  }

#if defined(_WIN32)
  u_long nb_off = 0;
  (void)::ioctlsocket(s, FIONBIO, &nb_off);
#else
  if (flags >= 0) (void)::fcntl(s, F_SETFL, flags);
#endif
  set_vis_sock_timeouts(s, timeout_ms);
  return s;
}

bool vis_send_all(VisSock s, const void* data, size_t len) {
  const auto* p = static_cast<const char*>(data);
  size_t off = 0;
  while (off < len) {
    const size_t rem = len - off;
#if defined(_WIN32)
    const int n = ::send(s, p + off, static_cast<int>(std::min<size_t>(rem, 1u << 20)), 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = ::send(s, p + off, rem, MSG_NOSIGNAL);
#else
    const ssize_t n = ::send(s, p + off, rem, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

#if !defined(_WIN32)
struct DynOpenSsl {
  std::once_flag once;
  bool ok = false;
  int (*OPENSSL_init_ssl)(uint64_t, const void*) = nullptr;
  const void* (*TLS_client_method)() = nullptr;
  void* (*SSL_CTX_new)(const void*) = nullptr;
  void (*SSL_CTX_free)(void*) = nullptr;
  int (*SSL_CTX_set_default_verify_paths)(void*) = nullptr;
  void (*SSL_CTX_set_verify)(void*, int, void*) = nullptr;
  void* (*SSL_new)(void*) = nullptr;
  void (*SSL_free)(void*) = nullptr;
  int (*SSL_set_fd)(void*, int) = nullptr;
  long (*SSL_ctrl)(void*, int, long, void*) = nullptr;
  int (*SSL_set1_host)(void*, const char*) = nullptr;
  long (*SSL_get_verify_result)(const void*) = nullptr;
  int (*SSL_connect)(void*) = nullptr;
  int (*SSL_write)(void*, const void*, int) = nullptr;
  int (*SSL_read)(void*, void*, int) = nullptr;
  int (*SSL_shutdown)(void*) = nullptr;

  void init() {
    std::call_once(once, [this]() {
      void* h = ::dlopen("libssl.so.3", RTLD_LAZY);
      if (!h) h = ::dlopen("libssl.so.1.1", RTLD_LAZY);
      if (!h) h = ::dlopen("libssl.so", RTLD_LAZY);
      if (!h) return;
      auto sym = [&](const char* name) -> void* { return ::dlsym(h, name); };
      OPENSSL_init_ssl = reinterpret_cast<decltype(OPENSSL_init_ssl)>(sym("OPENSSL_init_ssl"));
      TLS_client_method = reinterpret_cast<decltype(TLS_client_method)>(sym("TLS_client_method"));
      SSL_CTX_new = reinterpret_cast<decltype(SSL_CTX_new)>(sym("SSL_CTX_new"));
      SSL_CTX_free = reinterpret_cast<decltype(SSL_CTX_free)>(sym("SSL_CTX_free"));
      SSL_CTX_set_default_verify_paths =
          reinterpret_cast<decltype(SSL_CTX_set_default_verify_paths)>(sym("SSL_CTX_set_default_verify_paths"));
      SSL_CTX_set_verify = reinterpret_cast<decltype(SSL_CTX_set_verify)>(sym("SSL_CTX_set_verify"));
      SSL_new = reinterpret_cast<decltype(SSL_new)>(sym("SSL_new"));
      SSL_free = reinterpret_cast<decltype(SSL_free)>(sym("SSL_free"));
      SSL_set_fd = reinterpret_cast<decltype(SSL_set_fd)>(sym("SSL_set_fd"));
      SSL_ctrl = reinterpret_cast<decltype(SSL_ctrl)>(sym("SSL_ctrl"));
      SSL_set1_host = reinterpret_cast<decltype(SSL_set1_host)>(sym("SSL_set1_host"));
      SSL_get_verify_result = reinterpret_cast<decltype(SSL_get_verify_result)>(sym("SSL_get_verify_result"));
      SSL_connect = reinterpret_cast<decltype(SSL_connect)>(sym("SSL_connect"));
      SSL_write = reinterpret_cast<decltype(SSL_write)>(sym("SSL_write"));
      SSL_read = reinterpret_cast<decltype(SSL_read)>(sym("SSL_read"));
      SSL_shutdown = reinterpret_cast<decltype(SSL_shutdown)>(sym("SSL_shutdown"));
      if (OPENSSL_init_ssl) (void)OPENSSL_init_ssl(0, nullptr);
      ok = TLS_client_method && SSL_CTX_new && SSL_CTX_free && SSL_CTX_set_default_verify_paths &&
           SSL_CTX_set_verify && SSL_new && SSL_free && SSL_set_fd && SSL_ctrl &&
           SSL_set1_host && SSL_get_verify_result && SSL_connect && SSL_write && SSL_read && SSL_shutdown;
    });
  }
};
#endif

std::string exchange_http_over_socket(VisSock s,
                                      bool use_https,
                                      const std::string& host,
                                      const std::string& req_bytes,
                                      size_t max_resp_bytes) {
  if (!use_https) {
    if (!vis_send_all(s, req_bytes.data(), req_bytes.size())) {
      vx::fail("vision: failed to send HTTP request to '{}'", host);
    }
    std::string resp;
    char buf[16384];
    while (true) {
#if defined(_WIN32)
      const int n = ::recv(s, buf, sizeof(buf), 0);
#else
      const ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
      if (n == 0) break;
      if (n < 0) vx::fail("vision: socket read error/timeout from '{}'", host);
      if (resp.size() + static_cast<size_t>(n) > max_resp_bytes) {
        vx::fail("vision: remote image response exceeds size limit");
      }
      resp.append(buf, static_cast<size_t>(n));
    }
    return resp;
  }

#if defined(_WIN32)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, host.c_str(), -1, nullptr, 0);
  if (wlen <= 1) vx::fail("vision: invalid UTF-8 hostname '{}'", host);
  std::wstring whost(static_cast<size_t>(wlen), L'\0');
  (void)::MultiByteToWideChar(CP_UTF8, 0, host.c_str(), -1, whost.data(), wlen);

  SCHANNEL_CRED scred{};
  scred.dwVersion = SCHANNEL_CRED_VERSION;
  scred.dwFlags = SCH_CRED_AUTO_CRED_VALIDATION | SCH_CRED_NO_DEFAULT_CREDS | SCH_USE_STRONG_CRYPTO;

  CredHandle cred{};
  TimeStamp exp{};
  SECURITY_STATUS ss = ::AcquireCredentialsHandleW(
      nullptr, const_cast<LPWSTR>(UNISP_NAME_W), SECPKG_CRED_OUTBOUND,
      nullptr, &scred, nullptr, nullptr, &cred, &exp);
  if (ss != SEC_E_OK) vx::fail("vision: Schannel AcquireCredentialsHandle failed (0x{:08x})", static_cast<uint32_t>(ss));

  CtxtHandle ctx{};
  bool have_ctx = false;
  struct SchannelGuard {
    CredHandle* cred_p;
    CtxtHandle* ctx_p;
    bool* have_ctx_p;
    ~SchannelGuard() {
      if (*have_ctx_p) ::DeleteSecurityContext(ctx_p);
      ::FreeCredentialsHandle(cred_p);
    }
  } guard{&cred, &ctx, &have_ctx};

  const DWORD req_flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT | ISC_REQ_CONFIDENTIALITY |
                          ISC_REQ_EXTENDED_ERROR | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM;
  DWORD ret_flags = 0;

  SecBuffer out_buf{};
  out_buf.BufferType = SECBUFFER_TOKEN;
  SecBufferDesc out_desc{SECBUFFER_VERSION, 1, &out_buf};

  ss = ::InitializeSecurityContextW(
      &cred, nullptr, whost.data(), req_flags, 0, 0, nullptr, 0, &ctx, &out_desc, &ret_flags, &exp);
  if (ss == SEC_I_CONTINUE_NEEDED || ss == SEC_E_OK) have_ctx = true;
  if (out_buf.pvBuffer && out_buf.cbBuffer > 0) {
    const bool ok_send = vis_send_all(s, out_buf.pvBuffer, out_buf.cbBuffer);
    ::FreeContextBuffer(out_buf.pvBuffer);
    out_buf.pvBuffer = nullptr;
    if (!ok_send) vx::fail("vision: TLS ClientHello send failed to '{}'", host);
  } else if (out_buf.pvBuffer) {
    ::FreeContextBuffer(out_buf.pvBuffer);
    out_buf.pvBuffer = nullptr;
  }
  if (ss != SEC_I_CONTINUE_NEEDED && ss != SEC_E_OK) {
    vx::fail("vision: TLS handshake init failed for '{}' (0x{:08x})", host, static_cast<uint32_t>(ss));
  }

  std::vector<char> rx_enc;
  rx_enc.reserve(32768);
  char net_buf[16384];
  while (ss == SEC_I_CONTINUE_NEEDED || ss == SEC_E_INCOMPLETE_MESSAGE) {
    if (ss == SEC_E_INCOMPLETE_MESSAGE || rx_enc.empty()) {
      const int n = ::recv(s, net_buf, sizeof(net_buf), 0);
      if (n <= 0) vx::fail("vision: TLS handshake disconnected from '{}'", host);
      rx_enc.insert(rx_enc.end(), net_buf, net_buf + n);
      if (rx_enc.size() > (1u << 20)) vx::fail("vision: oversized TLS handshake from '{}'", host);
    }
    SecBuffer in_bufs[2]{};
    in_bufs[0].cbBuffer = static_cast<unsigned long>(rx_enc.size());
    in_bufs[0].BufferType = SECBUFFER_TOKEN;
    in_bufs[0].pvBuffer = rx_enc.data();
    in_bufs[1].BufferType = SECBUFFER_EMPTY;
    SecBufferDesc in_desc{SECBUFFER_VERSION, 2, in_bufs};

    out_buf = SecBuffer{};
    out_buf.BufferType = SECBUFFER_TOKEN;
    out_desc = SecBufferDesc{SECBUFFER_VERSION, 1, &out_buf};

    ss = ::InitializeSecurityContextW(
        &cred, &ctx, whost.data(), req_flags, 0, 0, &in_desc, 0, nullptr, &out_desc, &ret_flags, &exp);
    if (ss == SEC_E_INCOMPLETE_MESSAGE) continue;

    if (out_buf.pvBuffer && out_buf.cbBuffer > 0) {
      const bool ok_send = vis_send_all(s, out_buf.pvBuffer, out_buf.cbBuffer);
      ::FreeContextBuffer(out_buf.pvBuffer);
      out_buf.pvBuffer = nullptr;
      if (!ok_send) vx::fail("vision: TLS handshake send failed to '{}'", host);
    } else if (out_buf.pvBuffer) {
      ::FreeContextBuffer(out_buf.pvBuffer);
      out_buf.pvBuffer = nullptr;
    }

    if (in_bufs[1].BufferType == SECBUFFER_EXTRA && in_bufs[1].cbBuffer > 0 &&
        in_bufs[1].cbBuffer <= rx_enc.size()) {
      const size_t keep = in_bufs[1].cbBuffer;
      std::memmove(rx_enc.data(), rx_enc.data() + (rx_enc.size() - keep), keep);
      rx_enc.resize(keep);
    } else {
      rx_enc.clear();
    }

    if (ss == SEC_E_OK) break;
    if (ss != SEC_I_CONTINUE_NEEDED) {
      vx::fail("vision: TLS certificate/handshake verification failed for '{}' (0x{:08x})",
               host, static_cast<uint32_t>(ss));
    }
  }

  SecPkgContext_StreamSizes sizes{};
  if (::QueryContextAttributesW(&ctx, SECPKG_ATTR_STREAM_SIZES, &sizes) != SEC_E_OK ||
      sizes.cbMaximumMessage == 0) {
    vx::fail("vision: Schannel SECPKG_ATTR_STREAM_SIZES failed");
  }

  // Encrypt & transmit HTTP request
  std::vector<char> tx_pkt(sizes.cbHeader + sizes.cbMaximumMessage + sizes.cbTrailer);
  size_t tx_off = 0;
  while (tx_off < req_bytes.size()) {
    const size_t chunk = std::min<size_t>(req_bytes.size() - tx_off, sizes.cbMaximumMessage);
    std::memcpy(tx_pkt.data() + sizes.cbHeader, req_bytes.data() + tx_off, chunk);
    SecBuffer ebufs[4]{};
    ebufs[0] = {sizes.cbHeader, SECBUFFER_STREAM_HEADER, tx_pkt.data()};
    ebufs[1] = {static_cast<unsigned long>(chunk), SECBUFFER_DATA, tx_pkt.data() + sizes.cbHeader};
    ebufs[2] = {sizes.cbTrailer, SECBUFFER_STREAM_TRAILER, tx_pkt.data() + sizes.cbHeader + chunk};
    ebufs[3] = {0, SECBUFFER_EMPTY, nullptr};
    SecBufferDesc edesc{SECBUFFER_VERSION, 4, ebufs};
    if (::EncryptMessage(&ctx, 0, &edesc, 0) != SEC_E_OK) {
      vx::fail("vision: TLS EncryptMessage failed");
    }
    const size_t pkt_len = static_cast<size_t>(ebufs[0].cbBuffer) + ebufs[1].cbBuffer + ebufs[2].cbBuffer;
    if (!vis_send_all(s, tx_pkt.data(), pkt_len)) {
      vx::fail("vision: TLS request send failed to '{}'", host);
    }
    tx_off += chunk;
  }

  std::string resp;
  while (true) {
    if (rx_enc.empty()) {
      const int n = ::recv(s, net_buf, sizeof(net_buf), 0);
      if (n == 0) break;
      if (n < 0) vx::fail("vision: TLS socket read error/timeout from '{}'", host);
      rx_enc.insert(rx_enc.end(), net_buf, net_buf + n);
    }
    SecBuffer dbufs[4]{};
    dbufs[0] = {static_cast<unsigned long>(rx_enc.size()), SECBUFFER_DATA, rx_enc.data()};
    dbufs[1].BufferType = SECBUFFER_EMPTY;
    dbufs[2].BufferType = SECBUFFER_EMPTY;
    dbufs[3].BufferType = SECBUFFER_EMPTY;
    SecBufferDesc ddesc{SECBUFFER_VERSION, 4, dbufs};
    const SECURITY_STATUS dss = ::DecryptMessage(&ctx, &ddesc, 0, nullptr);
    if (dss == SEC_E_INCOMPLETE_MESSAGE) {
      const int n = ::recv(s, net_buf, sizeof(net_buf), 0);
      if (n == 0) break;
      if (n < 0) vx::fail("vision: TLS truncated stream from '{}'", host);
      rx_enc.insert(rx_enc.end(), net_buf, net_buf + n);
      continue;
    }
    if (dss != SEC_E_OK && dss != SEC_I_CONTEXT_EXPIRED && dss != SEC_I_RENEGOTIATE) {
      vx::fail("vision: TLS DecryptMessage failed from '{}' (0x{:08x})", host, static_cast<uint32_t>(dss));
    }
    size_t extra_len = 0;
    const char* extra_ptr = nullptr;
    for (int bi = 0; bi < 4; ++bi) {
      if (dbufs[bi].BufferType == SECBUFFER_DATA && dbufs[bi].cbBuffer > 0) {
        if (resp.size() + dbufs[bi].cbBuffer > max_resp_bytes) {
          vx::fail("vision: remote HTTPS image response exceeds size limit");
        }
        resp.append(static_cast<const char*>(dbufs[bi].pvBuffer), dbufs[bi].cbBuffer);
      } else if (dbufs[bi].BufferType == SECBUFFER_EXTRA && dbufs[bi].cbBuffer > 0) {
        extra_len = dbufs[bi].cbBuffer;
        extra_ptr = static_cast<const char*>(dbufs[bi].pvBuffer);
      }
    }
    if (extra_ptr && extra_len > 0 && extra_len <= rx_enc.size()) {
      std::memmove(rx_enc.data(), extra_ptr, extra_len);
      rx_enc.resize(extra_len);
    } else {
      rx_enc.clear();
    }
    if (dss == SEC_I_CONTEXT_EXPIRED || dss == SEC_I_RENEGOTIATE) break;
  }
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  return resp;
#else
  static DynOpenSsl ssl_api;
  ssl_api.init();
  if (!ssl_api.ok) {
    vx::fail("vision: OpenSSL (libssl.so.3 / libssl.so.1.1) not available for https:// fetch");
  }
  void* ctx = ssl_api.SSL_CTX_new(ssl_api.TLS_client_method());
  if (!ctx) vx::fail("vision: SSL_CTX_new failed");
  struct CtxGuard {
    DynOpenSsl* api;
    void* c;
    ~CtxGuard() { if (c) api->SSL_CTX_free(c); }
  } ctx_g{&ssl_api, ctx};

  (void)ssl_api.SSL_CTX_set_default_verify_paths(ctx);
  ssl_api.SSL_CTX_set_verify(ctx, 1 /*SSL_VERIFY_PEER*/, nullptr);

  void* ssl = ssl_api.SSL_new(ctx);
  if (!ssl) vx::fail("vision: SSL_new failed");
  struct SslGuard {
    DynOpenSsl* api;
    void* h;
    ~SslGuard() {
      if (h) {
        (void)api->SSL_shutdown(h);
        api->SSL_free(h);
      }
    }
  } ssl_g{&ssl_api, ssl};

  if (ssl_api.SSL_set_fd(ssl, s) != 1) vx::fail("vision: SSL_set_fd failed");
  if (ssl_api.SSL_set1_host(ssl, host.c_str()) != 1) vx::fail("vision: SSL_set1_host failed");
  // SSL_CTRL_SET_TLSEXT_HOSTNAME = 55, TLSEXT_NAMETYPE_host_name = 0
  (void)ssl_api.SSL_ctrl(ssl, 55, 0, const_cast<char*>(host.c_str()));
  if (ssl_api.SSL_connect(ssl) != 1 || ssl_api.SSL_get_verify_result(ssl) != 0) {
    vx::fail("vision: TLS handshake or X.509 certificate verification failed for '{}'", host);
  }
  size_t off = 0;
  while (off < req_bytes.size()) {
    const int chunk = static_cast<int>(std::min<size_t>(req_bytes.size() - off, 1u << 16));
    const int nw = ssl_api.SSL_write(ssl, req_bytes.data() + off, chunk);
    if (nw <= 0) vx::fail("vision: SSL_write failed to '{}'", host);
    off += static_cast<size_t>(nw);
  }
  std::string resp;
  char buf[16384];
  while (true) {
    const int nr = ssl_api.SSL_read(ssl, buf, sizeof(buf));
    if (nr == 0) break;
    if (nr < 0) vx::fail("vision: SSL_read error/timeout from '{}'", host);
    if (resp.size() + static_cast<size_t>(nr) > max_resp_bytes) {
      vx::fail("vision: remote HTTPS image response exceeds size limit");
    }
    resp.append(buf, static_cast<size_t>(nr));
  }
  return resp;
#endif
}

std::string vis_ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view vis_trim(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::vector<uint8_t> decode_chunked_http_body(std::string_view raw, size_t max_bytes) {
  std::vector<uint8_t> out;
  size_t p = 0;
  while (p < raw.size()) {
    const size_t crlf = raw.find("\r\n", p);
    if (crlf == std::string_view::npos) vx::fail("vision: malformed chunked HTTP body");
    std::string_view sz_line = vis_trim(raw.substr(p, crlf - p));
    if (const size_t semi = sz_line.find(';'); semi != std::string_view::npos) {
      sz_line = vis_trim(sz_line.substr(0, semi));
    }
    if (sz_line.empty()) vx::fail("vision: empty chunk size in HTTP response");
    for (char ch : sz_line) {
      if (!std::isxdigit(static_cast<unsigned char>(ch))) vx::fail("vision: invalid hex chunk size");
    }
    const unsigned long long csz = std::strtoull(std::string(sz_line).c_str(), nullptr, 16);
    p = crlf + 2;
    if (csz == 0) break;
    if (csz > max_bytes || out.size() + static_cast<size_t>(csz) > max_bytes) {
      vx::fail("vision: chunked image response exceeds {} MiB limit", max_bytes / (1024 * 1024));
    }
    if (p + static_cast<size_t>(csz) + 2 > raw.size()) {
      vx::fail("vision: truncated chunked HTTP response body");
    }
    out.insert(out.end(),
               reinterpret_cast<const uint8_t*>(raw.data() + p),
               reinterpret_cast<const uint8_t*>(raw.data() + p + static_cast<size_t>(csz)));
    p += static_cast<size_t>(csz) + 2;
  }
  return out;
}

std::vector<uint8_t> fetch_remote_image_ssrf_safe(std::string_view initial_url, size_t max_bytes) {
  ensure_vision_net_init();
  constexpr int kTimeoutMs = 15000;
  constexpr int kMaxRedirects = 3;
  std::string cur_url(initial_url);

  for (int hop = 0; hop <= kMaxRedirects; ++hop) {
    const ParsedHttpUrl u = parse_http_url(cur_url);

    // Fast pre-check if `u.host` is already an IP literal: fail closed before DNS if non-public!
    {
      in_addr v4{};
      in6_addr v6{};
      if (::inet_pton(AF_INET, u.host.c_str(), &v4) == 1) {
        if (!is_public_ipv4_host_order(ntohl(v4.s_addr))) {
          vx::fail("vision: SSRF protection blocked non-public IPv4 address '{}'", u.host);
        }
      } else if (::inet_pton(AF_INET6, u.host.c_str(), &v6) == 1) {
        if (!is_public_ipv6_bytes(v6.s6_addr)) {
          vx::fail("vision: SSRF protection blocked non-public IPv6 address '{}'", u.host);
        }
      }
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    const std::string port_str = std::to_string(u.port);
    struct addrinfo* ai_head = nullptr;
    const int gai = ::getaddrinfo(u.host.c_str(), port_str.c_str(), &hints, &ai_head);
    if (gai != 0 || !ai_head) {
      vx::fail("vision: DNS resolution failed for '{}' (rc={})", u.host, gai);
    }
    struct AddrInfoGuard {
      addrinfo* p;
      ~AddrInfoGuard() { if (p) ::freeaddrinfo(p); }
    } ai_g{ai_head};

    // Fail closed if ANY resolved record for `u.host` points to a private/loopback/link-local/reserved IP!
    for (const addrinfo* ai = ai_head; ai != nullptr; ai = ai->ai_next) {
      if (!is_public_sockaddr(ai->ai_addr)) {
        vx::fail("vision: SSRF protection blocked non-public resolved IP for host '{}'", u.host);
      }
    }

    // Zero-TOCTOU connect directly to the validated `sockaddr` (never re-resolving hostname or using proxy!).
    VisSock sock = kVisInvalidSock;
    for (const addrinfo* ai = ai_head; ai != nullptr; ai = ai->ai_next) {
      sock = connect_validated_sockaddr(ai->ai_addr, static_cast<VisSockLen>(ai->ai_addrlen), kTimeoutMs);
      if (sock != kVisInvalidSock) break;
    }
    if (sock == kVisInvalidSock) {
      vx::fail("vision: TCP connect failed/timed out to '{}:{}'", u.host, u.port);
    }
    struct SockGuard {
      VisSock s;
      ~SockGuard() { vis_close_sock(s); }
    } sock_g{sock};

    std::string req;
    req.reserve(256 + u.target.size() + u.host_hdr.size());
    req += "GET " + u.target + " HTTP/1.1\r\n";
    req += "Host: " + u.host_hdr + "\r\n";
    req += "User-Agent: CUDAXceed/1.0\r\n";
    req += "Accept: image/*,*/*;q=0.8\r\n";
    req += "Accept-Encoding: identity\r\n";
    req += "Connection: close\r\n\r\n";

    const std::string raw_resp =
        exchange_http_over_socket(sock, u.https, u.host, req, max_bytes + (256u << 10));
    const size_t hdr_end = raw_resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
      vx::fail("vision: malformed HTTP response from '{}'", u.host);
    }

    const std::string_view hdr_sv(raw_resp.data(), hdr_end);
    const size_t l0 = hdr_sv.find("\r\n");
    const std::string_view status_line = (l0 == std::string_view::npos) ? hdr_sv : hdr_sv.substr(0, l0);
    const size_t sp1 = status_line.find(' ');
    if (sp1 == std::string_view::npos || !status_line.starts_with("HTTP/")) {
      vx::fail("vision: invalid HTTP status line from '{}'", u.host);
    }
    const std::string_view code_sv = vis_trim(status_line.substr(sp1 + 1)).substr(0, 3);
    const int status_code = std::atoi(std::string(code_sv).c_str());

    std::string location;
    bool is_chunked = false;
    bool has_cl = false;
    size_t content_len = 0;

    size_t hcur = (l0 == std::string_view::npos) ? hdr_sv.size() : (l0 + 2);
    while (hcur < hdr_sv.size()) {
      const size_t nl = hdr_sv.find("\r\n", hcur);
      const std::string_view line = (nl == std::string_view::npos) ? hdr_sv.substr(hcur) : hdr_sv.substr(hcur, nl - hcur);
      if (const size_t col = line.find(':'); col != std::string_view::npos) {
        const std::string hk = vis_ascii_lower(vis_trim(line.substr(0, col)));
        const std::string_view hv = vis_trim(line.substr(col + 1));
        if (hk == "location") {
          location = std::string(hv);
        } else if (hk == "transfer-encoding") {
          if (vis_ascii_lower(hv).find("chunked") != std::string::npos) is_chunked = true;
        } else if (hk == "content-length") {
          const unsigned long long cl = std::strtoull(std::string(hv).c_str(), nullptr, 10);
          if (cl > max_bytes) {
            vx::fail("vision: remote image Content-Length ({}) exceeds {} MiB limit",
                     cl, max_bytes / (1024 * 1024));
          }
          content_len = static_cast<size_t>(cl);
          has_cl = true;
        }
      }
      if (nl == std::string_view::npos) break;
      hcur = nl + 2;
    }

    if (status_code == 301 || status_code == 302 || status_code == 303 ||
        status_code == 307 || status_code == 308) {
      if (hop == kMaxRedirects) {
        vx::fail("vision: exceeded maximum HTTP redirect limit ({})", kMaxRedirects);
      }
      cur_url = resolve_redirect_url(u, location);
      continue;
    }
    if (status_code < 200 || status_code >= 300) {
      vx::fail("vision: HTTP {} fetching remote image from '{}'", status_code, u.host);
    }

    const std::string_view body_sv(raw_resp.data() + hdr_end + 4, raw_resp.size() - (hdr_end + 4));
    if (is_chunked) {
      return decode_chunked_http_body(body_sv, max_bytes);
    }
    if (has_cl) {
      if (body_sv.size() < content_len) {
        vx::fail("vision: truncated HTTP image body ({} < {} bytes)", body_sv.size(), content_len);
      }
      return std::vector<uint8_t>(
          reinterpret_cast<const uint8_t*>(body_sv.data()),
          reinterpret_cast<const uint8_t*>(body_sv.data() + content_len));
    }
    if (body_sv.size() > max_bytes) {
      vx::fail("vision: remote image body exceeds {} MiB limit", max_bytes / (1024 * 1024));
    }
    return std::vector<uint8_t>(
        reinterpret_cast<const uint8_t*>(body_sv.data()),
        reinterpret_cast<const uint8_t*>(body_sv.data() + body_sv.size()));
  }
  vx::fail("vision: redirect loop fetching '{}'", initial_url);
}

}  // namespace

bool is_public_unicast_ip_literal(std::string_view ip_str) {
  ensure_vision_net_init();
  ip_str = vis_trim(ip_str);
  if (ip_str.size() >= 2 && ip_str.front() == '[' && ip_str.back() == ']') {
    ip_str = ip_str.substr(1, ip_str.size() - 2);
  }
  if (ip_str.empty() || ip_str.find('%') != std::string_view::npos) return false;
  const std::string s(ip_str);
  in_addr v4{};
  if (::inet_pton(AF_INET, s.c_str(), &v4) == 1) {
    return is_public_ipv4_host_order(ntohl(v4.s_addr));
  }
  in6_addr v6{};
  if (::inet_pton(AF_INET6, s.c_str(), &v6) == 1) {
    return is_public_ipv6_bytes(v6.s6_addr);
  }
  return false;
}

RgbImage decode_image_bytes(std::span<const uint8_t> bytes) {
  if (bytes.empty()) vx::fail("vision: empty image buffer");
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    vx::fail("vision: image buffer too large ({} bytes)", bytes.size());
  }
  constexpr int kMaxImageDim = 16384;
  constexpr int64_t kMaxImagePixels = 64'000'000LL;
  int w = 0, h = 0, ch = 0;
  if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &ch)) {
    const char* reason = stbi_failure_reason();
    vx::fail("vision: unsupported or corrupt image ({})", reason ? reason : "unknown format");
  }
  if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      static_cast<int64_t>(w) * static_cast<int64_t>(h) > kMaxImagePixels) {
    vx::fail("vision: image dimensions {}x{} exceed safety limits (max {}x{}, {} pixels)",
             w, h, kMaxImageDim, kMaxImageDim, kMaxImagePixels);
  }
  unsigned char* pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &ch, 3);
  if (!pixels || w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      static_cast<int64_t>(w) * static_cast<int64_t>(h) > kMaxImagePixels) {
    const char* reason = stbi_failure_reason();
    if (pixels) stbi_image_free(pixels);
    vx::fail("vision: failed to decode image ({})", reason ? reason : "unknown format");
  }
  RgbImage img;
  img.width = w;
  img.height = h;
  img.rgb.assign(pixels, pixels + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
  stbi_image_free(pixels);
  return img;
}

std::vector<uint8_t> fetch_remote_image_bytes(std::string_view url, size_t max_bytes) {
  return fetch_remote_image_ssrf_safe(url, max_bytes);
}

RgbImage load_image_from_source(std::string_view src,
                                bool allow_local_files,
                                bool allow_remote_urls) {
  src = vis_trim(src);
  if (src.empty()) vx::fail("vision: empty image source");

  constexpr size_t kMaxImageFileBytes = 64ull * 1024 * 1024;
  if (vis_starts_with_ci(src, "data:")) {
    const size_t comma = src.find(',');
    if (comma == std::string_view::npos) vx::fail("vision: malformed data URI (missing comma)");
    const std::string_view meta = src.substr(0, comma);
    if (vis_ascii_lower(meta).find(";base64") == std::string::npos) {
      vx::fail("vision: data URI must be base64-encoded (got '{}')", meta);
    }
    const std::string_view payload = src.substr(comma + 1);
    if ((payload.size() * 3) / 4 > kMaxImageFileBytes) {
      vx::fail("vision: base64 image payload exceeds {} MiB limit", kMaxImageFileBytes / (1024 * 1024));
    }
    const auto raw = base64_decode(payload);
    return decode_image_bytes(raw);
  }
  if (vis_starts_with_ci(src, "http://") || vis_starts_with_ci(src, "https://")) {
    if (!allow_remote_urls) {
      vx::fail("vision: remote HTTP(S) image URLs are disabled by server policy; pass a data:image/...;base64 URI (or start server with --allow-remote-images)");
    }
    const auto raw = fetch_remote_image_ssrf_safe(src, kMaxImageFileBytes);
    return decode_image_bytes(raw);
  }
  if (!allow_local_files) {
    vx::fail("vision: local filesystem image paths are disabled by server policy; pass a data:image/...;base64 URI (or start server with --allow-local-images)");
  }

  std::string path_str(src);
  if (vis_starts_with_ci(src, "file://")) {
    path_str = std::string(src.substr(7));
#if defined(_WIN32)
    if (path_str.size() >= 3 && path_str[0] == '/' && path_str[2] == ':') path_str.erase(0, 1);
#endif
  }

  std::ifstream f(vx::platform::utf8_path(path_str), std::ios::binary | std::ios::ate);
  if (!f) vx::fail("vision: cannot open image file '{}'", path_str);
  const std::streamsize sz = f.tellg();
  if (sz <= 0) vx::fail("vision: empty image file '{}'", path_str);
  if (static_cast<uint64_t>(sz) > kMaxImageFileBytes) {
    vx::fail("vision: image file '{}' too large ({} bytes, limit {} MiB)",
             path_str, static_cast<uint64_t>(sz), kMaxImageFileBytes / (1024 * 1024));
  }
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) {
    vx::fail("vision: failed to read image file '{}'", path_str);
  }
  return decode_image_bytes(raw);
}

std::pair<int, int> smart_resize_muse(int height, int width, int factor, int max_tokens) {
  if (height <= 0 || width <= 0 || factor <= 0 || max_tokens <= 0) {
    vx::fail("vision: invalid smart_resize inputs h={} w={} factor={} max_tokens={}", height, width, factor, max_tokens);
  }
  double ideal_h = static_cast<double>(height) / static_cast<double>(factor);
  double ideal_w = static_cast<double>(width) / static_cast<double>(factor);
  const double ratio = (ideal_h > 0.0) ? (ideal_w / ideal_h) : 1.0;
  if (ideal_h * ideal_w > static_cast<double>(max_tokens)) {
    ideal_h = std::sqrt(static_cast<double>(max_tokens) / ratio);
    ideal_w = ideal_h * ratio;
  }

  std::set<std::pair<int, int>> cands;
  const int h_lo = static_cast<int>(std::floor(ideal_h));
  const int h_hi = static_cast<int>(std::ceil(ideal_h));
  const int w_lo = static_cast<int>(std::floor(ideal_w));
  const int w_hi = static_cast<int>(std::ceil(ideal_w));
  for (int ph : {h_lo, h_hi}) {
    for (int pw : {w_lo, w_hi}) {
      if (ph >= 1 && pw >= 1 && static_cast<int64_t>(ph) * pw <= max_tokens) {
        cands.emplace(ph, pw);
      }
    }
  }
  if (cands.empty()) {
    const int ph = std::clamp(static_cast<int>(std::llround(ideal_h)), 1, max_tokens);
    const int pw = std::clamp(static_cast<int>(std::llround(ideal_w)), 1, std::max(1, max_tokens / ph));
    cands.emplace(ph, pw);
  }

  const double target_aspect = static_cast<double>(height) / static_cast<double>(width);
  std::pair<int, int> best = *cands.begin();
  double best_err = std::numeric_limits<double>::infinity();
  for (const auto& [ph, pw] : cands) {
    const double err = std::abs(static_cast<double>(ph) / static_cast<double>(pw) - target_aspect);
    if (err < best_err - 1e-12) {
      best_err = err;
      best = {ph, pw};
    }
  }
  return {best.first * factor, best.second * factor};
}

std::vector<float> lanczos3_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w) {
  if (img.width <= 0 || img.height <= 0 || dst_h <= 0 || dst_w <= 0) {
    vx::fail("vision: invalid resize dimensions ({}x{} -> {}x{})", img.width, img.height, dst_w, dst_h);
  }
  if (img.width == dst_w && img.height == dst_h) {
    std::vector<float> out(img.rgb.size());
    for (size_t i = 0; i < img.rgb.size(); ++i) out[i] = static_cast<float>(img.rgb[i]);
    return out;
  }
  const AxisFilter fx = build_lanczos3_filter(img.width, dst_w);
  const AxisFilter fy = build_lanczos3_filter(img.height, dst_h);
  return apply_separable_resize_rgb_f32(img, dst_h, dst_w, fx, fy, /*round_to_u8=*/true);
}

std::vector<float> bicubic_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w) {
  if (img.width <= 0 || img.height <= 0 || dst_h <= 0 || dst_w <= 0) {
    vx::fail("vision: invalid bicubic resize dimensions ({}x{} -> {}x{})", img.width, img.height, dst_w, dst_h);
  }
  if (img.width == dst_w && img.height == dst_h) {
    std::vector<float> out(img.rgb.size());
    for (size_t i = 0; i < img.rgb.size(); ++i) out[i] = static_cast<float>(img.rgb[i]);
    return out;
  }
  const AxisFilter fx = build_bicubic_filter(img.width, dst_w);
  const AxisFilter fy = build_bicubic_filter(img.height, dst_h);
  return apply_separable_resize_rgb_f32(img, dst_h, dst_w, fx, fy, /*round_to_u8=*/true);
}

PreprocessedImage preprocess_muse_image(const RgbImage& img,
                                        int patch_size,
                                        int temporal_patch_size,
                                        int merge_size,
                                        int max_image_tokens) {
  const auto [dst_h, dst_w] = smart_resize_muse(img.height, img.width, patch_size * merge_size, max_image_tokens);
  const auto resized = lanczos3_resize_rgb_f32(img, dst_h, dst_w);

  const int grid_h = dst_h / patch_size;
  const int grid_w = dst_w / patch_size;
  const int num_patches = grid_h * grid_w;
  const int patch_dim = temporal_patch_size * 3 * patch_size * patch_size;

  PreprocessedImage out;
  out.grid_t = 1;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.num_patches = num_patches;
  out.num_merged_tokens = num_patches / (merge_size * merge_size);
  out.patch_dim = patch_dim;
  out.pixel_values.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim));

  constexpr float kScale = 2.0f / 255.0f;  // (x / 255 - 0.5) / 0.5
  const int p_area = patch_size * patch_size;
  const int frame_patch_elems = 3 * p_area;

  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t p_idx = static_cast<size_t>(gh * grid_w + gw);
      float* dst = out.pixel_values.data() + p_idx * static_cast<size_t>(patch_dim);
      // Layout: (temporal_patch_size, channel=3, patch_size, patch_size) — matches MuseGlimmerImageProcessor.patchify
      for (int c = 0; c < 3; ++c) {
        float* dst_c = dst + static_cast<size_t>(c) * p_area;
        for (int py = 0; py < patch_size; ++py) {
          const int y = gh * patch_size + py;
          const float* row = resized.data() + (static_cast<size_t>(y) * dst_w + static_cast<size_t>(gw * patch_size)) * 3u;
          for (int px = 0; px < patch_size; ++px) {
            dst_c[py * patch_size + px] = row[px * 3 + c] * kScale - 1.0f;
          }
        }
      }
      // Replicate the spatial patch across temporal_patch_size frames (t = 1..T_p-1)
      for (int t = 1; t < temporal_patch_size; ++t) {
        std::memcpy(dst + static_cast<size_t>(t) * frame_patch_elems,
                    dst, static_cast<size_t>(frame_patch_elems) * sizeof(float));
      }
    }
  }
  return out;
}

VisionGridGeometry build_muse_vision_geometry(int grid_h,
                                              int grid_w,
                                              int pos_side,
                                              int patch_size,
                                              int merge_size,
                                              int head_dim,
                                              float rope_theta) {
  (void)patch_size;
  const int N = grid_h * grid_w;
  if (N <= 0 || (grid_h % merge_size) != 0 || (grid_w % merge_size) != 0) {
    vx::fail("vision: invalid grid ({}x{}) for merge_size={}", grid_h, grid_w, merge_size);
  }
  if ((head_dim % 4) != 0) {
    vx::fail("vision: head_dim={} must be divisible by 4 for 2D axial RoPE", head_dim);
  }

  VisionGridGeometry geo;
  geo.num_patches = N;
  geo.num_merged_tokens = N / (merge_size * merge_size);
  geo.head_dim = head_dim;

  // 1. Bilinear 4-tap position-embedding interpolation matching:
  //    get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], side=pos_side,
  //                                                 mode="bilinear", align_corners=False,
  //                                                 spatial_merge_size=1, padding="zeros")
  geo.interp_indices.resize(static_cast<size_t>(N) * 4u);
  geo.interp_weights.resize(static_cast<size_t>(N) * 4u);
  const float fside = static_cast<float>(pos_side);
  for (int within = 0; within < N; ++within) {
    // Swapped grid_thw[:, [0, 2, 1]] => heights = grid_w, widths = grid_h
    const int row = within / grid_h;
    const int col = within % grid_h;
    const float src_h = (static_cast<float>(row) + 0.5f) * fside / static_cast<float>(grid_w) - 0.5f;
    const float src_w = (static_cast<float>(col) + 0.5f) * fside / static_cast<float>(grid_h) - 0.5f;
    const int fh = static_cast<int>(std::floor(src_h));
    const int fw = static_cast<int>(std::floor(src_w));

    int h_tap[2], w_tap[2];
    float h_w[2], w_w[2];
    for (int o = 0; o < 2; ++o) {
      const int rh = fh + o;
      h_tap[o] = std::clamp(rh, 0, pos_side - 1);
      float wh = std::max(0.0f, 1.0f - std::abs(src_h - static_cast<float>(rh)));
      if (rh < 0 || rh >= pos_side) wh = 0.0f;
      h_w[o] = wh;

      const int rw = fw + o;
      w_tap[o] = std::clamp(rw, 0, pos_side - 1);
      float ww = std::max(0.0f, 1.0f - std::abs(src_w - static_cast<float>(rw)));
      if (rw < 0 || rw >= pos_side) ww = 0.0f;
      w_w[o] = ww;
    }

    int32_t* idx_out = geo.interp_indices.data() + static_cast<size_t>(within) * 4u;
    float* w_out = geo.interp_weights.data() + static_cast<size_t>(within) * 4u;
    idx_out[0] = h_tap[0] * pos_side + w_tap[0];
    idx_out[1] = h_tap[0] * pos_side + w_tap[1];
    idx_out[2] = h_tap[1] * pos_side + w_tap[0];
    idx_out[3] = h_tap[1] * pos_side + w_tap[1];
    w_out[0] = h_w[0] * w_w[0];
    w_out[1] = h_w[0] * w_w[1];
    w_out[2] = h_w[1] * w_w[0];
    w_out[3] = h_w[1] * w_w[1];
  }

  // 2. Window permutation (spatial_merge_size = 1, vit_window = pos_side = 32 patches)
  const int win = pos_side;
  geo.window_index.reserve(static_cast<size_t>(N));
  geo.cu_window_seqlens.push_back(0);
  for (int h0 = 0; h0 < grid_h; h0 += win) {
    const int h1 = std::min(grid_h, h0 + win);
    for (int w0 = 0; w0 < grid_w; w0 += win) {
      const int w1 = std::min(grid_w, w0 + win);
      for (int h = h0; h < h1; ++h) {
        for (int w = w0; w < w1; ++w) {
          geo.window_index.push_back(h * grid_w + w);
        }
      }
      geo.cu_window_seqlens.push_back(static_cast<int32_t>(geo.window_index.size()));
    }
  }
  geo.reverse_window_index.resize(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] = i;
  }
  geo.cu_full_seqlens = {0, N};

  // 3. 2D Axial RoPE in windowed token order:
  //    position_ids = get_vision_position_ids(grid_thw, 1).flip(-1) + 1  -> (w + 1, h + 1)
  //    position_ids = position_ids[window_index, :]
  const int spatial_dim = head_dim / 2;
  const int n_freq = spatial_dim / 2;  // 24 for head_dim=96
  std::vector<double> inv_freq(static_cast<size_t>(n_freq));
  for (int k = 0; k < n_freq; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * k) / static_cast<double>(spatial_dim));
  }

  geo.rope_cos.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  geo.rope_sin.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  for (int i = 0; i < N; ++i) {
    const int orig = geo.window_index[static_cast<size_t>(i)];
    const double h_pos = static_cast<double>(orig / grid_w) + 1.0;
    const double w_pos = static_cast<double>(orig % grid_w) + 1.0;
    float* c_row = geo.rope_cos.data() + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
    float* s_row = geo.rope_sin.data() + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
    for (int k = 0; k < n_freq; ++k) {
      const double a0 = w_pos * inv_freq[static_cast<size_t>(k)];
      const double a1 = h_pos * inv_freq[static_cast<size_t>(k)];
      const float c0 = static_cast<float>(std::cos(a0));
      const float s0 = static_cast<float>(std::sin(a0));
      const float c1 = static_cast<float>(std::cos(a1));
      const float s1 = static_cast<float>(std::sin(a1));
      c_row[k] = c0;
      c_row[n_freq + k] = c1;
      c_row[spatial_dim + k] = c0;
      c_row[spatial_dim + n_freq + k] = c1;
      s_row[k] = s0;
      s_row[n_freq + k] = s1;
      s_row[spatial_dim + k] = s0;
      s_row[spatial_dim + n_freq + k] = s1;
    }
  }

  // 4. Pixel shuffle index: groups merge_size x merge_size spatial blocks
  geo.pixel_shuffle_index.reserve(static_cast<size_t>(N));
  const int bh_cnt = grid_h / merge_size;
  const int bw_cnt = grid_w / merge_size;
  for (int bh = 0; bh < bh_cnt; ++bh) {
    for (int bw = 0; bw < bw_cnt; ++bw) {
      for (int ih = 0; ih < merge_size; ++ih) {
        for (int iw = 0; iw < merge_size; ++iw) {
          geo.pixel_shuffle_index.push_back((bh * merge_size + ih) * grid_w + (bw * merge_size + iw));
        }
      }
    }
  }
  return geo;
}

std::pair<int, int> aspect_ratio_preserving_size_gemma4(int height,
                                                        int width,
                                                        int patch_size,
                                                        int max_patches,
                                                        int pooling_kernel_size) {
  if (height <= 0 || width <= 0 || patch_size <= 0 || max_patches <= 0 || pooling_kernel_size <= 0) {
    vx::fail("vision: invalid gemma4 resize inputs h={} w={} patch={} max_patches={} pool={}",
             height, width, patch_size, max_patches, pooling_kernel_size);
  }
  const double total_px = static_cast<double>(height) * static_cast<double>(width);
  const double target_px = static_cast<double>(max_patches) * static_cast<double>(patch_size) * static_cast<double>(patch_size);
  const double factor = std::sqrt(target_px / total_px);
  const double ideal_height = factor * static_cast<double>(height);
  const double ideal_width = factor * static_cast<double>(width);
  const int side_mult = pooling_kernel_size * patch_size;

  int target_height = static_cast<int>(std::floor(ideal_height / static_cast<double>(side_mult))) * side_mult;
  int target_width = static_cast<int>(std::floor(ideal_width / static_cast<double>(side_mult))) * side_mult;

  if (target_height == 0 && target_width == 0) {
    vx::fail("vision: gemma4 image {}x{} resizes to 0x0 with side_mult={}", height, width, side_mult);
  }

  const int pool_sq = pooling_kernel_size * pooling_kernel_size;
  const int max_side_length = std::max(1, max_patches / pool_sq) * side_mult;
  if (target_height == 0) {
    target_height = side_mult;
    target_width = std::clamp(static_cast<int>(std::floor(static_cast<double>(width) / static_cast<double>(height))) * side_mult,
                              side_mult, max_side_length);
  } else if (target_width == 0) {
    target_width = side_mult;
    target_height = std::clamp(static_cast<int>(std::floor(static_cast<double>(height) / static_cast<double>(width))) * side_mult,
                               side_mult, max_side_length);
  }

  if (static_cast<int64_t>(target_height) * target_width >
      static_cast<int64_t>(max_patches) * patch_size * patch_size) {
    vx::fail("vision: gemma4 resize {}x{} -> {}x{} exceeds max_patches={}",
             height, width, target_height, target_width, max_patches);
  }
  return {target_height, target_width};
}

PreprocessedImage preprocess_gemma4_image(const RgbImage& img,
                                          int patch_size,
                                          int pooling_kernel_size,
                                          int max_soft_tokens) {
  if (max_soft_tokens <= 0) {
    vx::fail("vision: gemma4 max_soft_tokens={} must be > 0", max_soft_tokens);
  }
  const int pool_sq = pooling_kernel_size * pooling_kernel_size;
  const int max_patches = max_soft_tokens * pool_sq;
  const auto [dst_h, dst_w] = aspect_ratio_preserving_size_gemma4(
      img.height, img.width, patch_size, max_patches, pooling_kernel_size);
  const auto resized = bicubic_resize_rgb_f32(img, dst_h, dst_w);

  const int grid_h = dst_h / patch_size;
  const int grid_w = dst_w / patch_size;
  const int num_patches = grid_h * grid_w;
  const int patch_dim = 3 * patch_size * patch_size;

  PreprocessedImage out;
  out.grid_t = 1;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.num_patches = num_patches;
  out.num_merged_tokens = num_patches / pool_sq;
  out.patch_dim = patch_dim;
  out.pixel_values.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim));

  constexpr float kScale = 2.0f / 255.0f;
  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t p_idx = static_cast<size_t>(gh * grid_w + gw);
      float* dst = out.pixel_values.data() + p_idx * static_cast<size_t>(patch_dim);
      for (int py = 0; py < patch_size; ++py) {
        const int y = gh * patch_size + py;
        const float* row = resized.data() + (static_cast<size_t>(y) * dst_w + static_cast<size_t>(gw * patch_size)) * 3u;
        float* dst_row = dst + static_cast<size_t>(py * patch_size) * 3u;
        for (int px = 0; px < patch_size; ++px) {
          dst_row[px * 3 + 0] = row[px * 3 + 0] * kScale - 1.0f;
          dst_row[px * 3 + 1] = row[px * 3 + 1] * kScale - 1.0f;
          dst_row[px * 3 + 2] = row[px * 3 + 2] * kScale - 1.0f;
        }
      }
    }
  }
  return out;
}

Gemma4VisionGeometry build_gemma4_vision_geometry(int grid_h,
                                                  int grid_w,
                                                  int pooling_kernel_size,
                                                  int head_dim,
                                                  float rope_theta) {
  const int N = grid_h * grid_w;
  if (N <= 0 || (grid_h % pooling_kernel_size) != 0 || (grid_w % pooling_kernel_size) != 0) {
    vx::fail("vision: invalid gemma4 grid ({}x{}) for pooling_kernel_size={}", grid_h, grid_w, pooling_kernel_size);
  }
  if ((head_dim % 4) != 0) {
    vx::fail("vision: gemma4 head_dim={} must be divisible by 4 for 2D axial RoPE", head_dim);
  }

  Gemma4VisionGeometry geo;
  geo.grid_h = grid_h;
  geo.grid_w = grid_w;
  geo.num_patches = N;
  geo.num_merged_tokens = N / (pooling_kernel_size * pooling_kernel_size);
  geo.head_dim = head_dim;
  geo.pos_x.resize(static_cast<size_t>(N));
  geo.pos_y.resize(static_cast<size_t>(N));
  geo.cu_full_seqlens = {0, N};

  const int spatial_dim = head_dim / 2;
  const int n_freq = spatial_dim / 2;
  std::vector<double> inv_freq(static_cast<size_t>(n_freq));
  for (int k = 0; k < n_freq; ++k) {
    inv_freq[static_cast<size_t>(k)] =
        1.0 / std::pow(static_cast<double>(rope_theta), static_cast<double>(2 * k) / static_cast<double>(spatial_dim));
  }

  geo.rope_cos.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  geo.rope_sin.resize(static_cast<size_t>(N) * static_cast<size_t>(head_dim));
  for (int y = 0; y < grid_h; ++y) {
    for (int x = 0; x < grid_w; ++x) {
      const size_t p = static_cast<size_t>(y * grid_w + x);
      geo.pos_x[p] = x;
      geo.pos_y[p] = y;
      float* c_row = geo.rope_cos.data() + p * static_cast<size_t>(head_dim);
      float* s_row = geo.rope_sin.data() + p * static_cast<size_t>(head_dim);
      for (int k = 0; k < n_freq; ++k) {
        const double ax = static_cast<double>(x) * inv_freq[static_cast<size_t>(k)];
        const double ay = static_cast<double>(y) * inv_freq[static_cast<size_t>(k)];
        const float cx = static_cast<float>(std::cos(ax));
        const float sx = static_cast<float>(std::sin(ax));
        const float cy = static_cast<float>(std::cos(ay));
        const float sy = static_cast<float>(std::sin(ay));
        c_row[k] = cx;
        c_row[n_freq + k] = cx;
        c_row[spatial_dim + k] = cy;
        c_row[spatial_dim + n_freq + k] = cy;
        s_row[k] = sx;
        s_row[n_freq + k] = sx;
        s_row[spatial_dim + k] = sy;
        s_row[spatial_dim + n_freq + k] = sy;
      }
    }
  }
  return geo;
}

}  // namespace axd::vision
