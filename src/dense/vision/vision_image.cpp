#include "vision/vision_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>

#include "core/error.h"
#include "platform/platform.h"

#if defined(_WIN32)
#include <windows.h>
#include <winhttp.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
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

RgbImage decode_image_bytes(std::span<const uint8_t> bytes) {
  if (bytes.empty()) vx::fail("vision: empty image buffer");
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    vx::fail("vision: image buffer too large ({} bytes)", bytes.size());
  }
  int w = 0, h = 0, ch = 0;
  unsigned char* pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &ch, 3);
  if (!pixels || w <= 0 || h <= 0) {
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
  if (!url.starts_with("http://") && !url.starts_with("https://")) {
    vx::fail("vision: remote image URL must begin with http:// or https://");
  }
  if (url.size() > 8192) {
    vx::fail("vision: remote image URL exceeds 8192 byte limit");
  }
  for (unsigned char c : url) {
    if (c <= 0x20u || c == 0x7Fu) {
      vx::fail("vision: remote image URL contains invalid control/whitespace character");
    }
  }

#if defined(_WIN32)
  const int wlen = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                         url.data(), static_cast<int>(url.size()), nullptr, 0);
  if (wlen <= 0) vx::fail("vision: remote URL is not valid UTF-8");
  std::wstring wurl(static_cast<size_t>(wlen), L'\0');
  ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                        url.data(), static_cast<int>(url.size()), wurl.data(), wlen);

  URL_COMPONENTSW comps{};
  comps.dwStructSize = sizeof(comps);
  comps.dwSchemeLength = static_cast<DWORD>(-1);
  comps.dwHostNameLength = static_cast<DWORD>(-1);
  comps.dwUrlPathLength = static_cast<DWORD>(-1);
  comps.dwExtraInfoLength = static_cast<DWORD>(-1);
  if (!::WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &comps)) {
    vx::fail("vision: malformed remote image URL '{}'", url);
  }
  if (comps.nScheme != INTERNET_SCHEME_HTTP && comps.nScheme != INTERNET_SCHEME_HTTPS) {
    vx::fail("vision: unsupported URL scheme in '{}'", url);
  }
  const std::wstring whost(comps.lpszHostName, comps.dwHostNameLength);
  std::wstring wpath;
  if (comps.dwUrlPathLength > 0) wpath.assign(comps.lpszUrlPath, comps.dwUrlPathLength);
  else wpath = L"/";
  if (comps.dwExtraInfoLength > 0) wpath.append(comps.lpszExtraInfo, comps.dwExtraInfoLength);

  struct WinHttpHandle {
    HINTERNET h = nullptr;
    ~WinHttpHandle() { if (h) ::WinHttpCloseHandle(h); }
  };

  WinHttpHandle sess{::WinHttpOpen(L"AmpereXceed-Dense/0.7",
                                   WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                   WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)};
  if (!sess.h) vx::fail("vision: WinHttpOpen failed (err={})", static_cast<unsigned long>(::GetLastError()));
  ::WinHttpSetTimeouts(sess.h, 10000, 10000, 15000, 15000);

  WinHttpHandle conn{::WinHttpConnect(sess.h, whost.c_str(), comps.nPort, 0)};
  if (!conn.h) vx::fail("vision: WinHttpConnect failed for '{}' (err={})", url, static_cast<unsigned long>(::GetLastError()));

  const DWORD req_flags = (comps.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0u;
  WinHttpHandle req{::WinHttpOpenRequest(conn.h, L"GET", wpath.c_str(), nullptr,
                                         WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, req_flags)};
  if (!req.h) vx::fail("vision: WinHttpOpenRequest failed (err={})", static_cast<unsigned long>(::GetLastError()));

  if (!::WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
      !::WinHttpReceiveResponse(req.h, nullptr)) {
    vx::fail("vision: failed to fetch remote image '{}' (err={})", url, static_cast<unsigned long>(::GetLastError()));
  }

  DWORD status_code = 0;
  DWORD status_sz = sizeof(status_code);
  if (!::WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_sz, WINHTTP_NO_HEADER_INDEX) ||
      status_code < 200 || status_code >= 300) {
    vx::fail("vision: remote image '{}' returned HTTP status {}", url, static_cast<unsigned long>(status_code));
  }

  std::vector<uint8_t> out;
  std::array<uint8_t, 32768> buf{};
  while (true) {
    DWORD avail = 0;
    if (!::WinHttpQueryDataAvailable(req.h, &avail)) {
      vx::fail("vision: WinHttpQueryDataAvailable failed for '{}'", url);
    }
    if (avail == 0) break;
    DWORD to_read = static_cast<DWORD>(std::min<size_t>(avail, buf.size()));
    DWORD got = 0;
    if (!::WinHttpReadData(req.h, buf.data(), to_read, &got)) {
      vx::fail("vision: WinHttpReadData failed for '{}'", url);
    }
    if (got == 0) break;
    if (out.size() + static_cast<size_t>(got) > max_bytes) {
      vx::fail("vision: remote image '{}' exceeds {} MiB limit", url, max_bytes / (1024 * 1024));
    }
    out.insert(out.end(), buf.data(), buf.data() + got);
  }
  if (out.empty()) vx::fail("vision: remote image '{}' returned empty response", url);
  return out;
#else
  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) {
    vx::fail("vision: pipe() failed for remote image fetch");
  }
  const std::string url_str(url);
  const std::string max_sz_str = std::to_string(max_bytes);
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    vx::fail("vision: fork() failed for remote image fetch");
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    (void)::dup2(pipefd[1], STDOUT_FILENO);
    ::close(pipefd[1]);
    // Invoke curl directly via execvp (zero shell interpretation, strict http/https protocol whitelist).
    char* const argv[] = {
        const_cast<char*>("curl"),
        const_cast<char*>("-fsSL"),
        const_cast<char*>("--proto"),
        const_cast<char*>("=http,https"),
        const_cast<char*>("--max-filesize"),
        const_cast<char*>(max_sz_str.c_str()),
        const_cast<char*>("--connect-timeout"),
        const_cast<char*>("10"),
        const_cast<char*>("--max-time"),
        const_cast<char*>("15"),
        const_cast<char*>("--"),
        const_cast<char*>(url_str.c_str()),
        nullptr,
    };
    ::execvp("curl", argv);
    ::_exit(127);
  }
  ::close(pipefd[1]);

  std::vector<uint8_t> out;
  std::array<uint8_t, 32768> buf{};
  bool too_large = false;
  while (true) {
    const ssize_t n = ::read(pipefd[0], buf.data(), buf.size());
    if (n <= 0) break;
    if (out.size() + static_cast<size_t>(n) > max_bytes) {
      too_large = true;
      break;
    }
    out.insert(out.end(), buf.data(), buf.data() + n);
  }
  ::close(pipefd[0]);

  int wstatus = 0;
  (void)::waitpid(pid, &wstatus, 0);
  if (too_large) {
    vx::fail("vision: remote image '{}' exceeds {} MiB limit", url, max_bytes / (1024 * 1024));
  }
  if (!WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
    vx::fail("vision: failed to fetch remote image '{}' (curl exit={})",
             url, WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1);
  }
  if (out.empty()) vx::fail("vision: remote image '{}' returned empty response", url);
  return out;
#endif
}

RgbImage load_image_from_source(std::string_view src,
                                bool allow_local_files,
                                bool allow_remote_urls) {
  while (!src.empty() && (src.front() == ' ' || src.front() == '\t' || src.front() == '\r' || src.front() == '\n')) {
    src.remove_prefix(1);
  }
  while (!src.empty() && (src.back() == ' ' || src.back() == '\t' || src.back() == '\r' || src.back() == '\n')) {
    src.remove_suffix(1);
  }
  if (src.empty()) vx::fail("vision: empty image source");

  constexpr size_t kMaxImageFileBytes = 64ull * 1024 * 1024;
  if (src.starts_with("data:")) {
    const size_t comma = src.find(',');
    if (comma == std::string_view::npos) vx::fail("vision: malformed data URI (missing comma)");
    const std::string_view meta = src.substr(0, comma);
    if (meta.find(";base64") == std::string_view::npos) {
      vx::fail("vision: data URI must be base64-encoded (got '{}')", meta);
    }
    const std::string_view payload = src.substr(comma + 1);
    if ((payload.size() * 3) / 4 > kMaxImageFileBytes) {
      vx::fail("vision: base64 image payload exceeds {} MiB limit", kMaxImageFileBytes / (1024 * 1024));
    }
    const auto raw = base64_decode(payload);
    return decode_image_bytes(raw);
  }
  if (src.starts_with("http://") || src.starts_with("https://")) {
    if (!allow_remote_urls) {
      vx::fail("vision: remote HTTP(S) image URLs are disabled by server policy; pass a data:image/...;base64 URI (or start server with --allow-remote-images)");
    }
    const auto raw = fetch_remote_image_bytes(src, kMaxImageFileBytes);
    return decode_image_bytes(raw);
  }
  if (!allow_local_files) {
    vx::fail("vision: local filesystem image paths are disabled by server policy; pass a data:image/...;base64 URI (or start server with --allow-local-images)");
  }

  std::string path_str(src);
  if (src.starts_with("file://")) {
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
