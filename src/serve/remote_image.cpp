#include "serve/remote_image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef SECURITY_WIN32
#define SECURITY_WIN32
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <security.h>
#include <schannel.h>
#include <wincrypt.h>
#else
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace vx::serve {
namespace {

constexpr int kConnectTimeoutMs = 5000;
constexpr int kIoTimeoutMs = 10000;
constexpr int kTotalDeadlineMs = 30000;
constexpr int kMaxRedirects = 3;
constexpr size_t kMaxHeaderBytes = 64u * 1024u;

#if defined(_WIN32)
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

void ensure_winsock_init() {
  static std::once_flag once;
  std::call_once(once, [] {
    WSADATA wsa{};
    (void)WSAStartup(MAKEWORD(2, 2), &wsa);
  });
}

void close_socket(SocketHandle s) {
  if (s != kInvalidSocket) closesocket(s);
}
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

void ensure_winsock_init() {}

void close_socket(SocketHandle s) {
  if (s != kInvalidSocket) ::close(s);
}
#endif

struct SocketGuard {
  SocketHandle fd = kInvalidSocket;
  ~SocketGuard() { close_socket(fd); }
  SocketGuard() = default;
  explicit SocketGuard(SocketHandle s) : fd(s) {}
  SocketGuard(const SocketGuard&) = delete;
  SocketGuard& operator=(const SocketGuard&) = delete;
  SocketGuard(SocketGuard&& o) noexcept : fd(o.fd) { o.fd = kInvalidSocket; }
  SocketGuard& operator=(SocketGuard&& o) noexcept {
    if (this != &o) {
      close_socket(fd);
      fd = o.fd;
      o.fd = kInvalidSocket;
    }
    return *this;
  }
};

bool is_ssrf_blocked_ipv4_host(uint32_t ip, std::string* reason) {
  auto block = [&](const char* msg) {
    if (reason) *reason = msg;
    return true;
  };
  if ((ip & 0xFF000000u) == 0x00000000u) return block("unspecified IPv4 range 0.0.0.0/8");
  if ((ip & 0xFF000000u) == 0x0A000000u) return block("private IPv4 range 10.0.0.0/8");
  if ((ip & 0xFFC00000u) == 0x64400000u) return block("CGNAT IPv4 range 100.64.0.0/10");
  if ((ip & 0xFF000000u) == 0x7F000000u) return block("loopback IPv4 range 127.0.0.0/8");
  if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return block("link-local / metadata IPv4 range 169.254.0.0/16");
  if ((ip & 0xFFF00000u) == 0xAC100000u) return block("private IPv4 range 172.16.0.0/12");
  if ((ip & 0xFFFFFF00u) == 0xC0000000u) return block("IETF protocol IPv4 range 192.0.0.0/24");
  if ((ip & 0xFFFFFF00u) == 0xC0000200u) return block("documentation IPv4 range 192.0.2.0/24");
  if ((ip & 0xFFFF0000u) == 0xC0A80000u) return block("private IPv4 range 192.168.0.0/16");
  if ((ip & 0xFFFE0000u) == 0xC6120000u) return block("benchmarking IPv4 range 198.18.0.0/15");
  if ((ip & 0xFFFFFF00u) == 0xC6336400u) return block("documentation IPv4 range 198.51.100.0/24");
  if ((ip & 0xFFFFFF00u) == 0xCB007100u) return block("documentation IPv4 range 203.0.113.0/24");
  if ((ip & 0xF0000000u) == 0xE0000000u) return block("multicast IPv4 range 224.0.0.0/4");
  if ((ip & 0xF0000000u) == 0xF0000000u) return block("reserved IPv4 range 240.0.0.0/4");
  return false;
}

uint32_t read_be32(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) |
         static_cast<uint32_t>(p[3]);
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string_view trim_sv(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
    sv.remove_prefix(1);
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
    sv.remove_suffix(1);
  return sv;
}

struct ParsedUrl {
  bool is_https = false;
  std::string host;       // bare host (IPv6 without brackets)
  bool host_is_ipv6 = false;
  uint16_t port = 80;
  bool explicit_port = false;
  std::string path;       // starts with '/', includes query
};

bool parse_http_url(std::string_view raw, ParsedUrl& out, std::string& err) {
  if (raw.empty()) {
    err = "image URL must not be empty";
    return false;
  }
  for (unsigned char ch : raw) {
    if (ch < 0x20u || ch == 0x7Fu || ch == ' ') {
      err = "image URL contains illegal control or whitespace characters";
      return false;
    }
  }
  // Strip fragment if present.
  const size_t hash_pos = raw.find('#');
  if (hash_pos != std::string_view::npos) raw = raw.substr(0, hash_pos);

  const size_t sep = raw.find("://");
  if (sep == std::string_view::npos) {
    err = "image URL must specify http:// or https:// scheme";
    return false;
  }
  const std::string scheme = ascii_lower(raw.substr(0, sep));
  if (scheme == "http") {
    out.is_https = false;
    out.port = 80;
  } else if (scheme == "https") {
    out.is_https = true;
    out.port = 443;
  } else {
    err = "unsupported image URL scheme '" + scheme + "' (only http:// and https:// are allowed)";
    return false;
  }
  std::string_view rest = raw.substr(sep + 3);
  const size_t slash = rest.find_first_of("/?");
  const std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (slash == std::string_view::npos) {
    out.path = "/";
  } else if (rest[slash] == '?') {
    out.path = "/" + std::string(rest.substr(slash));
  } else {
    out.path = std::string(rest.substr(slash));
  }

  if (authority.empty()) {
    err = "image URL has empty host";
    return false;
  }
  if (authority.find('@') != std::string_view::npos) {
    err = "image URL must not contain userinfo (user:pass@)";
    return false;
  }
  if (authority.find('\\') != std::string_view::npos) {
    err = "image URL authority must not contain backslashes";
    return false;
  }

  out.explicit_port = false;
  out.host_is_ipv6 = false;
  std::string_view port_sv;
  if (authority.front() == '[') {
    const size_t close_b = authority.find(']');
    if (close_b == std::string_view::npos || close_b <= 1) {
      err = "image URL has malformed IPv6 host literal";
      return false;
    }
    out.host = std::string(authority.substr(1, close_b - 1));
    out.host_is_ipv6 = true;
    if (close_b + 1 < authority.size()) {
      if (authority[close_b + 1] != ':') {
        err = "image URL has unexpected characters after IPv6 literal";
        return false;
      }
      port_sv = authority.substr(close_b + 2);
    }
  } else {
    const size_t colon = authority.rfind(':');
    if (colon != std::string_view::npos) {
      if (authority.find(':') != colon) {
        err = "image URL has unbracketed IPv6 or multiple colons in host";
        return false;
      }
      out.host = std::string(authority.substr(0, colon));
      port_sv = authority.substr(colon + 1);
    } else {
      out.host = std::string(authority);
    }
  }

  if (out.host.empty()) {
    err = "image URL has empty host";
    return false;
  }
  if (!port_sv.empty()) {
    unsigned long p = 0;
    for (char c : port_sv) {
      if (c < '0' || c > '9') {
        err = "image URL has invalid port";
        return false;
      }
      p = p * 10ul + static_cast<unsigned long>(c - '0');
      if (p > 65535ul) {
        err = "image URL port out of range";
        return false;
      }
    }
    if (p == 0ul) {
      err = "image URL port must be in 1..65535";
      return false;
    }
    out.port = static_cast<uint16_t>(p);
    out.explicit_port = true;
  }
  return true;
}

std::string resolve_redirect_url(const ParsedUrl& base, std::string_view loc) {
  loc = trim_sv(loc);
  if (loc.empty()) return {};
  if (loc.find("://") != std::string_view::npos) {
    return std::string(loc);
  }
  const std::string scheme = base.is_https ? "https" : "http";
  if (loc.size() >= 2 && loc[0] == '/' && loc[1] == '/') {
    return scheme + ":" + std::string(loc);
  }
  std::string origin = scheme + "://";
  if (base.host_is_ipv6) origin += "[" + base.host + "]";
  else origin += base.host;
  if (base.explicit_port) origin += ":" + std::to_string(base.port);
  if (loc.front() == '/') {
    return origin + std::string(loc);
  }
  const size_t q = base.path.find('?');
  std::string_view dir_part = (q == std::string::npos) ? std::string_view(base.path) : std::string_view(base.path).substr(0, q);
  const size_t last_slash = dir_part.rfind('/');
  std::string prefix = (last_slash == std::string_view::npos) ? "/" : std::string(dir_part.substr(0, last_slash + 1));
  return origin + prefix + std::string(loc);
}

bool set_socket_timeouts(SocketHandle s, int timeout_ms) {
#if defined(_WIN32)
  DWORD tv = static_cast<DWORD>(timeout_ms);
  const bool ok1 = setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv)) == 0;
  const bool ok2 = setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv)) == 0;
  return ok1 && ok2;
#else
  struct timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  const bool ok1 = setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
  const bool ok2 = setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
  return ok1 && ok2;
#endif
}

SocketHandle connect_with_timeout(const sockaddr* addr, socklen_t addrlen, int timeout_ms, std::string& err, bool& timed_out) {
  timed_out = false;
  SocketHandle s = ::socket(addr->sa_family, SOCK_STREAM, IPPROTO_TCP);
  if (s == kInvalidSocket) {
    err = "failed to create socket for remote image fetch";
    return kInvalidSocket;
  }
#if defined(_WIN32)
  u_long nonblock = 1;
  if (ioctlsocket(s, FIONBIO, &nonblock) != 0) {
    close_socket(s);
    err = "failed to set non-blocking socket mode";
    return kInvalidSocket;
  }
  int rc = ::connect(s, addr, addrlen);
  if (rc != 0) {
    const int werr = WSAGetLastError();
    if (werr != WSAEWOULDBLOCK && werr != WSAEINPROGRESS) {
      close_socket(s);
      err = std::format("connect failed (WSA error {})", werr);
      return kInvalidSocket;
    }
    fd_set wfds, efds;
    FD_ZERO(&wfds);
    FD_ZERO(&efds);
    FD_SET(s, &wfds);
    FD_SET(s, &efds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    rc = ::select(0, nullptr, &wfds, &efds, &tv);
    if (rc == 0) {
      close_socket(s);
      timed_out = true;
      err = "connection timed out while fetching remote image";
      return kInvalidSocket;
    }
    if (rc < 0) {
      close_socket(s);
      err = "select() failed while connecting to remote image host";
      return kInvalidSocket;
    }
    int so_err = 0;
    int so_len = static_cast<int>(sizeof(so_err));
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) != 0 || so_err != 0) {
      close_socket(s);
      err = std::format("connect failed (socket error {})", so_err);
      return kInvalidSocket;
    }
  }
  nonblock = 0;
  (void)ioctlsocket(s, FIONBIO, &nonblock);
#else
  int flags = ::fcntl(s, F_GETFL, 0);
  if (flags < 0 || ::fcntl(s, F_SETFL, flags | O_NONBLOCK) != 0) {
    close_socket(s);
    err = "failed to set non-blocking socket mode";
    return kInvalidSocket;
  }
  int rc = ::connect(s, addr, addrlen);
  if (rc != 0) {
    if (errno != EINPROGRESS) {
      const int e = errno;
      close_socket(s);
      err = std::format("connect failed (errno {})", e);
      return kInvalidSocket;
    }
    struct pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLOUT;
    rc = ::poll(&pfd, 1, timeout_ms);
    if (rc == 0) {
      close_socket(s);
      timed_out = true;
      err = "connection timed out while fetching remote image";
      return kInvalidSocket;
    }
    if (rc < 0) {
      close_socket(s);
      err = "poll() failed while connecting to remote image host";
      return kInvalidSocket;
    }
    int so_err = 0;
    socklen_t so_len = sizeof(so_err);
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
      close_socket(s);
      err = std::format("connect failed (socket error {})", so_err);
      return kInvalidSocket;
    }
  }
  (void)::fcntl(s, F_SETFL, flags);
#endif
  (void)set_socket_timeouts(s, kIoTimeoutMs);
  return s;
}

class Transport {
 public:
  virtual ~Transport() = default;
  virtual void set_io_timeout(int timeout_ms) = 0;
  virtual bool send_all(const uint8_t* data, size_t n, std::string& err) = 0;
  // Returns > 0 bytes read, 0 on clean EOF, < 0 on error (sets err).
  virtual int recv_some(uint8_t* buf, size_t cap, std::string& err, bool& timed_out) = 0;
};

class PlainTransport final : public Transport {
 public:
  explicit PlainTransport(SocketGuard s) : sock_(std::move(s)) {}
  void set_io_timeout(int timeout_ms) override {
    if (sock_.fd != kInvalidSocket) (void)set_socket_timeouts(sock_.fd, std::max(1, timeout_ms));
  }
  bool send_all(const uint8_t* data, size_t n, std::string& err) override {
    size_t sent = 0;
    while (sent < n) {
#if defined(_WIN32)
      const int chunk = static_cast<int>(std::min<size_t>(n - sent, 65536u));
      const int w = ::send(sock_.fd, reinterpret_cast<const char*>(data + sent), chunk, 0);
      if (w <= 0) {
        err = std::format("socket send failed (WSA error {})", WSAGetLastError());
        return false;
      }
      sent += static_cast<size_t>(w);
#else
      const ssize_t w = ::send(sock_.fd, data + sent, n - sent, MSG_NOSIGNAL);
      if (w <= 0) {
        if (w < 0 && errno == EINTR) continue;
        err = std::format("socket send failed (errno {})", errno);
        return false;
      }
      sent += static_cast<size_t>(w);
#endif
    }
    return true;
  }
  int recv_some(uint8_t* buf, size_t cap, std::string& err, bool& timed_out) override {
    timed_out = false;
    for (;;) {
#if defined(_WIN32)
      const int chunk = static_cast<int>(std::min<size_t>(cap, 65536u));
      const int r = ::recv(sock_.fd, reinterpret_cast<char*>(buf), chunk, 0);
      if (r < 0) {
        const int we = WSAGetLastError();
        if (we == WSAETIMEDOUT) timed_out = true;
        err = timed_out ? "read timed out while fetching remote image"
                        : std::format("socket recv failed (WSA error {})", we);
        return -1;
      }
      return r;
#else
      const ssize_t r = ::recv(sock_.fd, buf, cap, 0);
      if (r < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) timed_out = true;
        err = timed_out ? "read timed out while fetching remote image"
                        : std::format("socket recv failed (errno {})", errno);
        return -1;
      }
      return static_cast<int>(r);
#endif
    }
  }

 private:
  SocketGuard sock_;
};

#if defined(_WIN32)
class SchannelTransport final : public Transport {
 public:
  explicit SchannelTransport(SocketGuard s) : sock_(std::move(s)) {}
  void set_io_timeout(int timeout_ms) override {
    if (sock_.fd != kInvalidSocket) (void)set_socket_timeouts(sock_.fd, std::max(1, timeout_ms));
  }
  ~SchannelTransport() override {
    if (has_ctx_) DeleteSecurityContext(&ctx_);
    if (has_cred_) FreeCredentialsHandle(&cred_);
  }

  bool handshake(const std::string& host, std::string& err, bool& timed_out) {
    timed_out = false;
    SCHANNEL_CRED sc{};
    sc.dwVersion = SCHANNEL_CRED_VERSION;
    sc.dwFlags = SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_MANUAL_CRED_VALIDATION;
    TimeStamp ts{};
    SECURITY_STATUS st = AcquireCredentialsHandleA(
        nullptr, const_cast<SEC_CHAR*>(UNISP_NAME_A), SECPKG_CRED_OUTBOUND,
        nullptr, &sc, nullptr, nullptr, &cred_, &ts);
    if (st != SEC_E_OK) {
      err = std::format("Schannel AcquireCredentialsHandle failed (0x{:08x})", static_cast<uint32_t>(st));
      return false;
    }
    has_cred_ = true;

    const ULONG flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT |
                        ISC_REQ_CONFIDENTIALITY | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM;
    ULONG out_flags = 0;

    SecBuffer out_buf{0, SECBUFFER_TOKEN, nullptr};
    SecBufferDesc out_desc{SECBUFFER_VERSION, 1, &out_buf};
    std::string target = host;
    st = InitializeSecurityContextA(
        &cred_, nullptr, target.data(), flags, 0, 0, nullptr, 0,
        &ctx_, &out_desc, &out_flags, &ts);
    if (st != SEC_I_CONTINUE_NEEDED) {
      if (out_buf.pvBuffer) FreeContextBuffer(out_buf.pvBuffer);
      err = std::format("Schannel initial handshake failed (0x{:08x})", static_cast<uint32_t>(st));
      return false;
    }
    has_ctx_ = true;
    if (out_buf.cbBuffer > 0 && out_buf.pvBuffer) {
      const bool sent = raw_send(static_cast<const uint8_t*>(out_buf.pvBuffer), out_buf.cbBuffer, err);
      FreeContextBuffer(out_buf.pvBuffer);
      if (!sent) return false;
    }

    std::vector<uint8_t> enc;
    enc.reserve(16384);
    while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE) {
      if (enc.empty() || st == SEC_E_INCOMPLETE_MESSAGE) {
        uint8_t tmp[8192];
        const int r = raw_recv(tmp, sizeof(tmp), err, timed_out);
        if (r <= 0) {
          if (r == 0) err = "TLS peer closed connection during handshake";
          return false;
        }
        enc.insert(enc.end(), tmp, tmp + r);
        if (enc.size() > 1024u * 1024u) {
          err = "TLS handshake buffer exceeded limit";
          return false;
        }
      }
      SecBuffer in_bufs[2] = {
          {static_cast<unsigned long>(enc.size()), SECBUFFER_TOKEN, enc.data()},
          {0, SECBUFFER_EMPTY, nullptr},
      };
      SecBufferDesc in_desc{SECBUFFER_VERSION, 2, in_bufs};
      SecBuffer ob{0, SECBUFFER_TOKEN, nullptr};
      SecBufferDesc od{SECBUFFER_VERSION, 1, &ob};
      st = InitializeSecurityContextA(
          &cred_, &ctx_, target.data(), flags, 0, 0, &in_desc, 0,
          nullptr, &od, &out_flags, &ts);
      if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED ||
          (FAILED(st) && (out_flags & ISC_RET_EXTENDED_ERROR))) {
        if (ob.cbBuffer > 0 && ob.pvBuffer) {
          const bool sent = raw_send(static_cast<const uint8_t*>(ob.pvBuffer), ob.cbBuffer, err);
          FreeContextBuffer(ob.pvBuffer);
          if (!sent) return false;
        }
      } else if (ob.pvBuffer) {
        FreeContextBuffer(ob.pvBuffer);
      }
      if (st == SEC_E_INCOMPLETE_MESSAGE) continue;
      if (st != SEC_E_OK && st != SEC_I_CONTINUE_NEEDED) {
        err = std::format("TLS handshake failed (0x{:08x})", static_cast<uint32_t>(st));
        return false;
      }
      if (in_bufs[1].BufferType == SECBUFFER_EXTRA && in_bufs[1].cbBuffer > 0) {
        const size_t extra = in_bufs[1].cbBuffer;
        std::memmove(enc.data(), enc.data() + (enc.size() - extra), extra);
        enc.resize(extra);
      } else {
        enc.clear();
      }
      if (st == SEC_E_OK) {
        if (!enc.empty()) enc_in_.insert(enc_in_.end(), enc.begin(), enc.end());
        break;
      }
    }

    // Strict server certificate + hostname verification.
    if (!verify_server_cert(host, err)) return false;

    st = QueryContextAttributesA(&ctx_, SECPKG_ATTR_STREAM_SIZES, &sizes_);
    if (st != SEC_E_OK) {
      err = std::format("Schannel QueryContextAttributes(STREAM_SIZES) failed (0x{:08x})", static_cast<uint32_t>(st));
      return false;
    }
    return true;
  }

  bool send_all(const uint8_t* data, size_t n, std::string& err) override {
    size_t off = 0;
    while (off < n) {
      const size_t chunk = std::min<size_t>(n - off, sizes_.cbMaximumMessage);
      std::vector<uint8_t> msg(sizes_.cbHeader + chunk + sizes_.cbTrailer);
      std::memcpy(msg.data() + sizes_.cbHeader, data + off, chunk);
      SecBuffer bufs[4] = {
          {sizes_.cbHeader, SECBUFFER_STREAM_HEADER, msg.data()},
          {static_cast<unsigned long>(chunk), SECBUFFER_DATA, msg.data() + sizes_.cbHeader},
          {sizes_.cbTrailer, SECBUFFER_STREAM_TRAILER, msg.data() + sizes_.cbHeader + chunk},
          {0, SECBUFFER_EMPTY, nullptr},
      };
      SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
      const SECURITY_STATUS st = EncryptMessage(&ctx_, 0, &desc, 0);
      if (st != SEC_E_OK) {
        err = std::format("Schannel EncryptMessage failed (0x{:08x})", static_cast<uint32_t>(st));
        return false;
      }
      const size_t total = static_cast<size_t>(bufs[0].cbBuffer) + bufs[1].cbBuffer + bufs[2].cbBuffer;
      if (!raw_send(msg.data(), total, err)) return false;
      off += chunk;
    }
    return true;
  }

  int recv_some(uint8_t* buf, size_t cap, std::string& err, bool& timed_out) override {
    timed_out = false;
    for (;;) {
      if (!plain_out_.empty()) {
        const size_t take = std::min(cap, plain_out_.size());
        std::memcpy(buf, plain_out_.data(), take);
        plain_out_.erase(plain_out_.begin(), plain_out_.begin() + static_cast<std::ptrdiff_t>(take));
        return static_cast<int>(take);
      }
      if (eof_) return 0;

      if (!enc_in_.empty()) {
        SecBuffer bufs[4] = {
            {static_cast<unsigned long>(enc_in_.size()), SECBUFFER_DATA, enc_in_.data()},
            {0, SECBUFFER_EMPTY, nullptr},
            {0, SECBUFFER_EMPTY, nullptr},
            {0, SECBUFFER_EMPTY, nullptr},
        };
        SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
        const SECURITY_STATUS st = DecryptMessage(&ctx_, &desc, 0, nullptr);
        if (st == SEC_E_OK || st == SEC_I_CONTEXT_EXPIRED || st == SEC_I_RENEGOTIATE) {
          const uint8_t* extra_ptr = nullptr;
          size_t extra_len = 0;
          for (int i = 0; i < 4; ++i) {
            if (bufs[i].BufferType == SECBUFFER_DATA && bufs[i].cbBuffer > 0 && bufs[i].pvBuffer) {
              const auto* p = static_cast<const uint8_t*>(bufs[i].pvBuffer);
              plain_out_.insert(plain_out_.end(), p, p + bufs[i].cbBuffer);
            } else if (bufs[i].BufferType == SECBUFFER_EXTRA && bufs[i].cbBuffer > 0 && bufs[i].pvBuffer) {
              extra_ptr = static_cast<const uint8_t*>(bufs[i].pvBuffer);
              extra_len = bufs[i].cbBuffer;
            }
          }
          if (extra_ptr && extra_len > 0) {
            std::memmove(enc_in_.data(), extra_ptr, extra_len);
            enc_in_.resize(extra_len);
          } else {
            enc_in_.clear();
          }
          if (st == SEC_I_CONTEXT_EXPIRED) eof_ = true;
          if (!plain_out_.empty() || eof_) continue;
          if (st == SEC_I_RENEGOTIATE) {
            err = "TLS renegotiation not supported for remote image fetch";
            return -1;
          }
        } else if (st != SEC_E_INCOMPLETE_MESSAGE) {
          err = std::format("Schannel DecryptMessage failed (0x{:08x})", static_cast<uint32_t>(st));
          return -1;
        }
      }

      uint8_t tmp[16384];
      const int r = raw_recv(tmp, sizeof(tmp), err, timed_out);
      if (r < 0) return -1;
      if (r == 0) {
        eof_ = true;
        return 0;
      }
      enc_in_.insert(enc_in_.end(), tmp, tmp + r);
    }
  }

 private:
  bool verify_server_cert(const std::string& host, std::string& err) {
    PCCERT_CONTEXT cert = nullptr;
    SECURITY_STATUS st = QueryContextAttributesA(&ctx_, SECPKG_ATTR_REMOTE_CERT_CONTEXT, &cert);
    if (st != SEC_E_OK || !cert) {
      err = "TLS server did not present a certificate";
      return false;
    }
    struct CertGuard {
      PCCERT_CONTEXT c;
      ~CertGuard() { if (c) CertFreeCertificateContext(c); }
    } cg{cert};

    CERT_CHAIN_PARA chain_para{};
    chain_para.cbSize = sizeof(chain_para);
    static const char* kUsages[] = {szOID_PKIX_KP_SERVER_AUTH, szOID_SERVER_GATED_CRYPTO, szOID_SGC_NETSCAPE};
    chain_para.RequestedUsage.dwType = USAGE_MATCH_TYPE_OR;
    chain_para.RequestedUsage.Usage.cUsageIdentifier = 3;
    chain_para.RequestedUsage.Usage.rgpszUsageIdentifier = const_cast<LPSTR*>(kUsages);

    PCCERT_CHAIN_CONTEXT chain = nullptr;
    if (!CertGetCertificateChain(nullptr, cert, nullptr, cert->hCertStore, &chain_para, 0, nullptr, &chain) || !chain) {
      err = "TLS certificate chain construction failed";
      return false;
    }
    struct ChainGuard {
      PCCERT_CHAIN_CONTEXT ch;
      ~ChainGuard() { if (ch) CertFreeCertificateChain(ch); }
    } chg{chain};

    int wlen = MultiByteToWideChar(CP_UTF8, 0, host.c_str(), -1, nullptr, 0);
    std::wstring whost;
    if (wlen > 0) {
      whost.resize(static_cast<size_t>(wlen));
      MultiByteToWideChar(CP_UTF8, 0, host.c_str(), -1, whost.data(), wlen);
    }

    SSL_EXTRA_CERT_CHAIN_POLICY_PARA ssl_para{};
    ssl_para.cbStruct = sizeof(ssl_para);
    ssl_para.dwAuthType = AUTHTYPE_SERVER;
    ssl_para.pwszServerName = whost.empty() ? nullptr : whost.data();

    CERT_CHAIN_POLICY_PARA policy_para{};
    policy_para.cbSize = sizeof(policy_para);
    policy_para.pvExtraPolicyPara = &ssl_para;

    CERT_CHAIN_POLICY_STATUS policy_status{};
    policy_status.cbSize = sizeof(policy_status);
    if (!CertVerifyCertificateChainPolicy(CERT_CHAIN_POLICY_SSL, chain, &policy_para, &policy_status)) {
      err = "TLS certificate policy verification failed";
      return false;
    }
    if (policy_status.dwError != 0) {
      err = std::format("TLS certificate verification failed (0x{:08x})", static_cast<uint32_t>(policy_status.dwError));
      return false;
    }
    return true;
  }

  bool raw_send(const uint8_t* data, size_t n, std::string& err) {
    size_t sent = 0;
    while (sent < n) {
      const int chunk = static_cast<int>(std::min<size_t>(n - sent, 65536u));
      const int w = ::send(sock_.fd, reinterpret_cast<const char*>(data + sent), chunk, 0);
      if (w <= 0) {
        err = std::format("TLS socket send failed (WSA error {})", WSAGetLastError());
        return false;
      }
      sent += static_cast<size_t>(w);
    }
    return true;
  }

  int raw_recv(uint8_t* buf, size_t cap, std::string& err, bool& timed_out) {
    const int chunk = static_cast<int>(std::min<size_t>(cap, 65536u));
    const int r = ::recv(sock_.fd, reinterpret_cast<char*>(buf), chunk, 0);
    if (r < 0) {
      const int we = WSAGetLastError();
      if (we == WSAETIMEDOUT) timed_out = true;
      err = timed_out ? "TLS read timed out while fetching remote image"
                      : std::format("TLS socket recv failed (WSA error {})", we);
      return -1;
    }
    return r;
  }

  SocketGuard sock_;
  CredHandle cred_{};
  CtxtHandle ctx_{};
  bool has_cred_ = false;
  bool has_ctx_ = false;
  SecPkgContext_StreamSizes sizes_{};
  std::vector<uint8_t> enc_in_;
  std::vector<uint8_t> plain_out_;
  bool eof_ = false;
};
#else
struct OpenSslApi {
  using MethodFn = const void* (*)();
  using CtxNewFn = void* (*)(const void*);
  using CtxFreeFn = void (*)(void*);
  using CtxDefPathsFn = int (*)(void*);
  using CtxVerifyFn = void (*)(void*, int, void*);
  using SslNewFn = void* (*)(void*);
  using SslFreeFn = void (*)(void*);
  using SslSetFdFn = int (*)(void*, int);
  using SslCtrlFn = long (*)(void*, int, long, void*);
  using SslSet1HostFn = int (*)(void*, const char*);
  using SslConnectFn = int (*)(void*);
  using SslWriteFn = int (*)(void*, const void*, int);
  using SslReadFn = int (*)(void*, void*, int);
  using SslShutdownFn = int (*)(void*);
  using SslVerifyResultFn = long (*)(const void*);

  void* handle = nullptr;
  MethodFn TLS_client_method = nullptr;
  CtxNewFn SSL_CTX_new = nullptr;
  CtxFreeFn SSL_CTX_free = nullptr;
  CtxDefPathsFn SSL_CTX_set_default_verify_paths = nullptr;
  CtxVerifyFn SSL_CTX_set_verify = nullptr;
  SslNewFn SSL_new = nullptr;
  SslFreeFn SSL_free = nullptr;
  SslSetFdFn SSL_set_fd = nullptr;
  SslCtrlFn SSL_ctrl = nullptr;
  SslSet1HostFn SSL_set1_host = nullptr;
  SslConnectFn SSL_connect = nullptr;
  SslWriteFn SSL_write = nullptr;
  SslReadFn SSL_read = nullptr;
  SslShutdownFn SSL_shutdown = nullptr;
  SslVerifyResultFn SSL_get_verify_result = nullptr;
  bool loaded = false;

  static const OpenSslApi& get() {
    static OpenSslApi api = [] {
      OpenSslApi a;
      const char* candidates[] = {"libssl.so.3", "libssl.so.1.1", "libssl.so"};
      for (const char* name : candidates) {
        a.handle = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (a.handle) break;
      }
      if (!a.handle) return a;
      auto load = [&](auto& fn, const char* sym) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(a.handle, sym));
        return fn != nullptr;
      };
      a.loaded =
          load(a.TLS_client_method, "TLS_client_method") &&
          load(a.SSL_CTX_new, "SSL_CTX_new") &&
          load(a.SSL_CTX_free, "SSL_CTX_free") &&
          load(a.SSL_CTX_set_default_verify_paths, "SSL_CTX_set_default_verify_paths") &&
          load(a.SSL_CTX_set_verify, "SSL_CTX_set_verify") &&
          load(a.SSL_new, "SSL_new") &&
          load(a.SSL_free, "SSL_free") &&
          load(a.SSL_set_fd, "SSL_set_fd") &&
          load(a.SSL_ctrl, "SSL_ctrl") &&
          load(a.SSL_set1_host, "SSL_set1_host") &&
          load(a.SSL_connect, "SSL_connect") &&
          load(a.SSL_write, "SSL_write") &&
          load(a.SSL_read, "SSL_read") &&
          load(a.SSL_shutdown, "SSL_shutdown") &&
          load(a.SSL_get_verify_result, "SSL_get_verify_result");
      return a;
    }();
    return api;
  }
};

class OpenSslTransport final : public Transport {
 public:
  explicit OpenSslTransport(SocketGuard s) : sock_(std::move(s)), api_(OpenSslApi::get()) {}
  ~OpenSslTransport() override {
    if (ssl_) {
      (void)api_.SSL_shutdown(ssl_);
      api_.SSL_free(ssl_);
    }
    if (ctx_) api_.SSL_CTX_free(ctx_);
  }

  bool handshake(const std::string& host, std::string& err, bool& timed_out) {
    timed_out = false;
    if (!api_.loaded) {
      err = "HTTPS remote image fetch requires OpenSSL (libssl.so.3 or libssl.so.1.1)";
      return false;
    }
    ctx_ = api_.SSL_CTX_new(api_.TLS_client_method());
    if (!ctx_) {
      err = "SSL_CTX_new failed";
      return false;
    }
    if (api_.SSL_CTX_set_default_verify_paths(ctx_) != 1) {
      err = "SSL_CTX_set_default_verify_paths failed";
      return false;
    }
    constexpr int kSslVerifyPeer = 1;
    api_.SSL_CTX_set_verify(ctx_, kSslVerifyPeer, nullptr);
    ssl_ = api_.SSL_new(ctx_);
    if (!ssl_) {
      err = "SSL_new failed";
      return false;
    }
    constexpr int kSslCtrlSetTlsextHostname = 55;
    constexpr long kTlsextNametypeHostName = 0;
    (void)api_.SSL_ctrl(ssl_, kSslCtrlSetTlsextHostname, kTlsextNametypeHostName, const_cast<char*>(host.c_str()));
    if (api_.SSL_set1_host(ssl_, host.c_str()) != 1) {
      err = "SSL_set1_host failed for hostname verification";
      return false;
    }
    if (api_.SSL_set_fd(ssl_, sock_.fd) != 1) {
      err = "SSL_set_fd failed";
      return false;
    }
    if (api_.SSL_connect(ssl_) != 1) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) timed_out = true;
      err = timed_out ? "TLS handshake timed out" : "TLS handshake or certificate verification failed";
      return false;
    }
    if (api_.SSL_get_verify_result(ssl_) != 0) {
      err = "TLS peer certificate verification failed";
      return false;
    }
    return true;
  }

  void set_io_timeout(int timeout_ms) override {
    if (sock_.fd != kInvalidSocket) (void)set_socket_timeouts(sock_.fd, std::max(1, timeout_ms));
  }

  bool send_all(const uint8_t* data, size_t n, std::string& err) override {
    size_t sent = 0;
    while (sent < n) {
      const int chunk = static_cast<int>(std::min<size_t>(n - sent, 65536u));
      const int w = api_.SSL_write(ssl_, data + sent, chunk);
      if (w <= 0) {
        err = "TLS SSL_write failed";
        return false;
      }
      sent += static_cast<size_t>(w);
    }
    return true;
  }

  int recv_some(uint8_t* buf, size_t cap, std::string& err, bool& timed_out) override {
    timed_out = false;
    const int chunk = static_cast<int>(std::min<size_t>(cap, 65536u));
    errno = 0;
    const int r = api_.SSL_read(ssl_, buf, chunk);
    if (r < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) timed_out = true;
      err = timed_out ? "TLS read timed out while fetching remote image" : "TLS SSL_read failed";
      return -1;
    }
    return r;
  }

 private:
  SocketGuard sock_;
  const OpenSslApi& api_;
  void* ctx_ = nullptr;
  void* ssl_ = nullptr;
};
#endif

struct BufferedReader {
  Transport& tr;
  std::chrono::steady_clock::time_point deadline;
  std::vector<uint8_t> buf;
  size_t pos = 0;
  bool eof = false;

  explicit BufferedReader(Transport& t, std::chrono::steady_clock::time_point dl)
      : tr(t), deadline(dl) {
    buf.reserve(16384);
  }

  bool fill(std::string& err, bool& timed_out) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      timed_out = true;
      err = "remote image fetch exceeded total timeout";
      return false;
    }
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    tr.set_io_timeout(static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, rem_ms), kIoTimeoutMs)));
    if (pos > 0) {
      if (pos < buf.size()) {
        std::memmove(buf.data(), buf.data() + pos, buf.size() - pos);
        buf.resize(buf.size() - pos);
      } else {
        buf.clear();
      }
      pos = 0;
    }
    uint8_t tmp[16384];
    const int r = tr.recv_some(tmp, sizeof(tmp), err, timed_out);
    if (r < 0) return false;
    if (r == 0) {
      eof = true;
      return true;
    }
    buf.insert(buf.end(), tmp, tmp + r);
    return true;
  }

  bool read_line(std::string& line, size_t max_len, std::string& err, bool& timed_out) {
    line.clear();
    for (;;) {
      for (size_t i = pos; i < buf.size(); ++i) {
        if (buf[i] == '\n') {
          size_t end = i;
          if (end > pos && buf[end - 1] == '\r') --end;
          line.assign(reinterpret_cast<const char*>(buf.data() + pos), end - pos);
          pos = i + 1;
          return true;
        }
        if (i - pos > max_len) {
          err = "HTTP header/chunk line exceeded maximum allowed length";
          return false;
        }
      }
      if (eof) {
        err = "unexpected EOF while reading HTTP response";
        return false;
      }
      if (!fill(err, timed_out)) return false;
    }
  }

  bool read_exact(size_t n, std::vector<uint8_t>& out, size_t max_total, std::string& err, bool& timed_out) {
    if (n > max_total || out.size() > max_total - n) {
      err = std::format("remote image exceeds max size ({} bytes)", max_total);
      return false;
    }
    size_t rem = n;
    while (rem > 0) {
      const size_t avail = buf.size() - pos;
      if (avail > 0) {
        const size_t take = std::min(avail, rem);
        out.insert(out.end(), buf.data() + pos, buf.data() + pos + take);
        pos += take;
        rem -= take;
        continue;
      }
      if (eof) {
        err = "unexpected EOF while reading remote image body";
        return false;
      }
      if (!fill(err, timed_out)) return false;
    }
    return true;
  }
};

}  // namespace

bool is_ssrf_blocked_ip(const sockaddr* sa, std::string* reason) {
  auto block = [&](const char* msg) {
    if (reason) *reason = msg;
    return true;
  };
  if (!sa) return block("null socket address");
  if (sa->sa_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(sa);
    const uint32_t ip = ntohl(sin->sin_addr.s_addr);
    return is_ssrf_blocked_ipv4_host(ip, reason);
  }
  if (sa->sa_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(sa);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&sin6->sin6_addr);
    bool all_zero = true;
    for (int i = 0; i < 16; ++i) {
      if (b[i] != 0) {
        all_zero = false;
        break;
      }
    }
    if (all_zero) return block("unspecified IPv6 ::/128");
    bool zero_15 = true;
    for (int i = 0; i < 15; ++i) {
      if (b[i] != 0) {
        zero_15 = false;
        break;
      }
    }
    if (zero_15 && b[15] == 1u) return block("loopback IPv6 ::1/128");
    // ::ffff:0:0/96 (IPv4-mapped IPv6)
    bool zero_10 = true;
    for (int i = 0; i < 10; ++i) {
      if (b[i] != 0) {
        zero_10 = false;
        break;
      }
    }
    if (zero_10 && b[10] == 0xFFu && b[11] == 0xFFu) {
      return is_ssrf_blocked_ipv4_host(read_be32(b + 12), reason);
    }
    // ::ffff:0:0:0/96 (IPv4-translated)
    bool zero_8 = true;
    for (int i = 0; i < 8; ++i) {
      if (b[i] != 0) {
        zero_8 = false;
        break;
      }
    }
    if (zero_8 && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0u && b[11] == 0u) {
      return is_ssrf_blocked_ipv4_host(read_be32(b + 12), reason);
    }
    // 64:ff9b::/96 (NAT64 well-known prefix)
    if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu &&
        b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u &&
        b[8] == 0u && b[9] == 0u && b[10] == 0u && b[11] == 0u) {
      return is_ssrf_blocked_ipv4_host(read_be32(b + 12), reason);
    }
    // 64:ff9b:1::/48 (local-use NAT64)
    if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu &&
        b[4] == 0x00u && b[5] == 0x01u) {
      return block("local NAT64 IPv6 range 64:ff9b:1::/48");
    }
    // 2002::/16 (6to4 embeds IPv4 in bytes 2..5)
    if (b[0] == 0x20u && b[1] == 0x02u) {
      if (is_ssrf_blocked_ipv4_host(read_be32(b + 2), reason)) return true;
    }
    if ((b[0] & 0xFEu) == 0xFCu) return block("unique-local IPv6 range fc00::/7");
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return block("link-local IPv6 range fe80::/10");
    if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return block("site-local IPv6 range fec0::/10");
    if (b[0] == 0xFFu) return block("multicast IPv6 range ff00::/8");
    if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x0Du && b[3] == 0xB8u)
      return block("documentation IPv6 range 2001:db8::/32");
    if (b[0] == 0x01u && b[1] == 0u && b[2] == 0u && b[3] == 0u &&
        b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u)
      return block("discard-only IPv6 range 100::/64");
    return false;
  }
  return block("unsupported socket address family");
}

bool has_valid_image_magic(const uint8_t* data, size_t n) {
  if (!data || n < 4) return false;
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (n >= 8 && data[0] == 0x89u && data[1] == 0x50u && data[2] == 0x4Eu && data[3] == 0x47u &&
      data[4] == 0x0Du && data[5] == 0x0Au && data[6] == 0x1Au && data[7] == 0x0Au) {
    return true;
  }
  // JPEG: FF D8 FF
  if (n >= 3 && data[0] == 0xFFu && data[1] == 0xD8u && data[2] == 0xFFu) {
    return true;
  }
  // GIF: GIF87a or GIF89a
  if (n >= 6 && data[0] == 'G' && data[1] == 'I' && data[2] == 'F' && data[3] == '8' &&
      (data[4] == '7' || data[4] == '9') && data[5] == 'a') {
    return true;
  }
  // WebP: RIFF....WEBP
  if (n >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
      data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P') {
    return true;
  }
  // BMP: BM
  if (n >= 2 && data[0] == 'B' && data[1] == 'M') {
    return true;
  }
  return false;
}

bool remote_images_allowed(bool config_allow) {
  if (!config_allow) return false;
  if (const char* env = std::getenv("VX_ALLOW_REMOTE_IMAGES"); env && *env) {
    const std::string v = ascii_lower(env);
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
  }
  return true;
}

bool fetch_remote_image_ssrf_safe(std::string_view url,
                                  size_t max_bytes,
                                  std::vector<uint8_t>& out_bytes,
                                  std::string& err,
                                  int* out_http_status,
                                  bool allow_remote) {
  out_bytes.clear();
  auto fail_with = [&](int status, std::string msg) {
    err = std::move(msg);
    if (out_http_status) *out_http_status = status;
    return false;
  };
  if (!remote_images_allowed(allow_remote)) {
    return fail_with(400, "remote image URLs are disabled (--no-remote-images / VX_ALLOW_REMOTE_IMAGES=0)");
  }
  if (max_bytes == 0) max_bytes = kDefaultMaxRemoteImageBytes;
  ensure_winsock_init();

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTotalDeadlineMs);
  auto remaining_ms = [&]() -> int {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return static_cast<int>(std::min<int64_t>(ms, static_cast<int64_t>(kTotalDeadlineMs)));
  };

  std::string current_url(url);
  for (int hop = 0; hop <= kMaxRedirects; ++hop) {
    if (remaining_ms() <= 0) {
      return fail_with(504, "remote image fetch exceeded total timeout");
    }
    ParsedUrl parsed;
    if (!parse_http_url(current_url, parsed, err)) {
      return fail_with(400, err);
    }

    // Resolve DNS and validate EVERY returned IP address before connecting (zero DNS rebinding TOCTOU).
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(parsed.port);
    const int gai = ::getaddrinfo(parsed.host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
      return fail_with(502, "failed to resolve image URL host '" + parsed.host + "'");
    }
    struct AddrGuard {
      addrinfo* p;
      ~AddrGuard() { if (p) ::freeaddrinfo(p); }
    } addr_guard{res};

    std::vector<sockaddr_storage> valid_addrs;
    std::vector<socklen_t> valid_lens;
    for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
      std::string reason;
      if (is_ssrf_blocked_ip(cur->ai_addr, &reason)) {
        return fail_with(400, "image URL host '" + parsed.host + "' resolved to SSRF-blocked address (" + reason + ")");
      }
      sockaddr_storage ss{};
      std::memcpy(&ss, cur->ai_addr, static_cast<size_t>(cur->ai_addrlen));
      valid_addrs.push_back(ss);
      valid_lens.push_back(static_cast<socklen_t>(cur->ai_addrlen));
    }
    if (valid_addrs.empty()) {
      return fail_with(502, "image URL host '" + parsed.host + "' returned no usable IP addresses");
    }

    // Connect directly to validated IP sockaddr.
    SocketGuard sock;
    bool any_timeout = false;
    std::string last_conn_err;
    for (size_t i = 0; i < valid_addrs.size(); ++i) {
      const int rem = remaining_ms();
      if (rem <= 0) {
        return fail_with(504, "remote image fetch exceeded total timeout");
      }
      bool to = false;
      SocketHandle fd = connect_with_timeout(reinterpret_cast<const sockaddr*>(&valid_addrs[i]),
                                             valid_lens[i], std::min(kConnectTimeoutMs, rem), last_conn_err, to);
      any_timeout |= to;
      if (fd != kInvalidSocket) {
        sock = SocketGuard(fd);
        break;
      }
    }
    if (sock.fd == kInvalidSocket) {
      return fail_with(any_timeout ? 504 : 502,
                       last_conn_err.empty() ? "failed to connect to remote image host" : last_conn_err);
    }
    const int io_rem = remaining_ms();
    if (io_rem <= 0) {
      return fail_with(504, "remote image fetch exceeded total timeout");
    }
    (void)set_socket_timeouts(sock.fd, std::min(kIoTimeoutMs, io_rem));

    // Wrap socket in Plain or TLS transport (over the already-connected pinned socket!).
    std::unique_ptr<Transport> tr;
    if (parsed.is_https) {
      bool tls_to = false;
#if defined(_WIN32)
      auto tls = std::make_unique<SchannelTransport>(std::move(sock));
#else
      auto tls = std::make_unique<OpenSslTransport>(std::move(sock));
#endif
      if (!tls->handshake(parsed.host, err, tls_to)) {
        return fail_with(tls_to ? 504 : 502, err);
      }
      tr = std::move(tls);
    } else {
      tr = std::make_unique<PlainTransport>(std::move(sock));
    }

    std::string host_hdr = parsed.host_is_ipv6 ? ("[" + parsed.host + "]") : parsed.host;
    if (parsed.explicit_port) host_hdr += ":" + std::to_string(parsed.port);
    const std::string req =
        "GET " + parsed.path + " HTTP/1.1\r\n"
        "Host: " + host_hdr + "\r\n"
        "User-Agent: CUDAXceed/1.1.1\r\n"
        "Accept: image/*,*/*;q=0.8\r\n"
        "Connection: close\r\n\r\n";
    if (remaining_ms() <= 0) {
      return fail_with(504, "remote image fetch exceeded total timeout");
    }
    tr->set_io_timeout(std::min(kIoTimeoutMs, std::max(1, remaining_ms())));
    if (!tr->send_all(reinterpret_cast<const uint8_t*>(req.data()), req.size(), err)) {
      return fail_with(502, err);
    }

    BufferedReader reader(*tr, deadline);
    std::string status_line;
    bool io_to = false;
    if (!reader.read_line(status_line, 8192u, err, io_to)) {
      return fail_with(io_to ? 504 : 502, err);
    }
    // Parse "HTTP/1.x NNN ..."
    const size_t sp1 = status_line.find(' ');
    if (sp1 == std::string::npos || status_line.size() < sp1 + 4) {
      return fail_with(502, "malformed HTTP status line from remote image server");
    }
    int http_code = 0;
    for (int d = 0; d < 3; ++d) {
      const char ch = status_line[sp1 + 1 + static_cast<size_t>(d)];
      if (ch < '0' || ch > '9') return fail_with(502, "invalid HTTP status code from remote image server");
      http_code = http_code * 10 + (ch - '0');
    }

    std::string location;
    bool chunked = false;
    bool has_content_len = false;
    size_t content_len = 0;
    size_t hdr_bytes = status_line.size();
    for (;;) {
      std::string line;
      if (!reader.read_line(line, 16384u, err, io_to)) {
        return fail_with(io_to ? 504 : 502, err);
      }
      if (line.empty()) break;
      hdr_bytes += line.size() + 2;
      if (hdr_bytes > kMaxHeaderBytes) {
        return fail_with(502, "remote image HTTP response headers exceeded size limit");
      }
      const size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      const std::string key = ascii_lower(trim_sv(std::string_view(line).substr(0, colon)));
      const std::string_view val = trim_sv(std::string_view(line).substr(colon + 1));
      if (key == "location") {
        location = std::string(val);
      } else if (key == "transfer-encoding") {
        if (ascii_lower(val).find("chunked") != std::string::npos) chunked = true;
      } else if (key == "content-length") {
        size_t cl = 0;
        bool valid_cl = !val.empty();
        for (char c : val) {
          if (c < '0' || c > '9') {
            valid_cl = false;
            break;
          }
          if (cl > (std::numeric_limits<size_t>::max() - 9u) / 10u) {
            return fail_with(400, "remote image Content-Length overflow");
          }
          cl = cl * 10u + static_cast<size_t>(c - '0');
        }
        if (valid_cl) {
          has_content_len = true;
          content_len = cl;
        }
      }
    }

    if (http_code == 301 || http_code == 302 || http_code == 303 || http_code == 307 || http_code == 308) {
      if (location.empty()) {
        return fail_with(502, "remote image server returned redirect without Location header");
      }
      if (hop >= kMaxRedirects) {
        return fail_with(400, std::format("remote image URL exceeded maximum redirects ({})", kMaxRedirects));
      }
      current_url = resolve_redirect_url(parsed, location);
      if (current_url.empty()) {
        return fail_with(400, "remote image redirect Location header is invalid");
      }
      continue;
    }

    if (http_code != 200) {
      return fail_with(502, std::format("remote image fetch failed with upstream HTTP status {}", http_code));
    }

    if (has_content_len && content_len > max_bytes) {
      return fail_with(400, std::format("remote image Content-Length ({} bytes) exceeds limit ({} bytes)",
                                        content_len, max_bytes));
    }

    out_bytes.clear();
    if (has_content_len) out_bytes.reserve(std::min(content_len, max_bytes));
    if (chunked) {
      for (;;) {
        std::string sz_line;
        if (!reader.read_line(sz_line, 256u, err, io_to)) {
          return fail_with(io_to ? 504 : 502, err);
        }
        const size_t semi = sz_line.find(';');
        const std::string_view hex_sv = trim_sv(semi == std::string::npos ? std::string_view(sz_line)
                                                                           : std::string_view(sz_line).substr(0, semi));
        if (hex_sv.empty()) return fail_with(502, "malformed HTTP chunk size");
        size_t chunk_sz = 0;
        for (char c : hex_sv) {
          unsigned d = 0;
          if (c >= '0' && c <= '9') d = static_cast<unsigned>(c - '0');
          else if (c >= 'a' && c <= 'f') d = static_cast<unsigned>(10 + c - 'a');
          else if (c >= 'A' && c <= 'F') d = static_cast<unsigned>(10 + c - 'A');
          else return fail_with(502, "malformed hex digit in HTTP chunk size");
          if (chunk_sz > (std::numeric_limits<size_t>::max() - 15u) / 16u) {
            return fail_with(400, "HTTP chunk size overflow");
          }
          chunk_sz = (chunk_sz << 4) | d;
        }
        if (chunk_sz == 0) break;
        if (chunk_sz > max_bytes || out_bytes.size() > max_bytes - chunk_sz) {
          return fail_with(400, std::format("remote image exceeds max size ({} bytes)", max_bytes));
        }
        if (!reader.read_exact(chunk_sz, out_bytes, max_bytes, err, io_to)) {
          const int code = (chunk_sz > max_bytes || out_bytes.size() > max_bytes - chunk_sz) ? 400 : (io_to ? 504 : 502);
          return fail_with(code, err);
        }
        std::string crlf;
        if (!reader.read_line(crlf, 16u, err, io_to)) {
          return fail_with(io_to ? 504 : 502, err);
        }
      }
    } else if (has_content_len) {
      if (content_len > 0 && !reader.read_exact(content_len, out_bytes, max_bytes, err, io_to)) {
        return fail_with(io_to ? 504 : 502, err);
      }
    } else {
      // Read until EOF up to max_bytes.
      for (;;) {
        const size_t avail = reader.buf.size() - reader.pos;
        if (avail > 0) {
          if (avail > max_bytes || out_bytes.size() > max_bytes - avail) {
            return fail_with(400, std::format("remote image exceeds max size ({} bytes)", max_bytes));
          }
          out_bytes.insert(out_bytes.end(), reader.buf.data() + reader.pos, reader.buf.data() + reader.buf.size());
          reader.pos = reader.buf.size();
        }
        if (reader.eof) break;
        if (!reader.fill(err, io_to)) {
          return fail_with(io_to ? 504 : 502, err);
        }
      }
    }

    if (out_bytes.empty()) {
      return fail_with(400, "remote image response body is empty");
    }
    if (!has_valid_image_magic(out_bytes.data(), out_bytes.size())) {
      return fail_with(400, "remote image payload is not a supported image format (PNG/JPEG/GIF/WebP/BMP)");
    }
    if (out_http_status) *out_http_status = 200;
    return true;
  }

  return fail_with(400, std::format("remote image URL exceeded maximum redirects ({})", kMaxRedirects));
}

}  // namespace vx::serve
