#include "vision/image.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>

#include "core/error.h"
#include "platform/platform.h"

// Compile stb_image cleanly under -Wall -Wextra -Werror / MSVC /W4 /WX.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4505 4701 4702)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#endif

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_FAILURE_USERMSG
#include "stb/stb_image.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace vx::vision {

namespace {

constexpr int kMaxImageDim = 16384;
constexpr int64_t kMaxImagePixels = 100'000'000LL;

// Minimal self-contained FIPS 180-4 SHA-256 so vxhost stays independent of vxserve.
struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64]{};
  size_t filled = 0;
  uint64_t bits = 0;

  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void block(const uint8_t* p) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* p, size_t n) {
    bits += static_cast<uint64_t>(n) * 8ull;
    while (n > 0) {
      const size_t take = std::min(n, 64 - filled);
      std::memcpy(buf + filled, p, take);
      filled += take;
      p += take;
      n -= take;
      if (filled == 64) { block(buf); filled = 0; }
    }
  }

  std::string finish_hex() {
    buf[filled++] = 0x80;
    if (filled > 56) {
      std::memset(buf + filled, 0, 64 - filled);
      block(buf);
      filled = 0;
    }
    std::memset(buf + filled, 0, 56 - filled);
    for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    block(buf);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
      }
    }
    return out;
  }
};

// Keys bicubic kernel with a = -0.75 (matches Pillow Image.BICUBIC / PyTorch bicubic).
inline double bicubic_weight(double x) {
  x = std::abs(x);
  constexpr double a = -0.75;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
  return 0.0;
}

}  // namespace

std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
  Sha256 st;
  if (data && len > 0) st.update(data, len);
  return st.finish_hex();
}

std::vector<uint8_t> base64_decode(std::string_view input, size_t max_bytes) {
  static constexpr std::array<int8_t, 256> kDec = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(26 + c - 'a');
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(52 + c - '0');
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('-')] = 62;  // URL-safe base64 tolerance
    t[static_cast<size_t>('_')] = 63;
    return t;
  }();

  std::vector<uint8_t> out;
  out.reserve(std::min(max_bytes, (input.size() / 4) * 3 + 4));

  uint32_t acc = 0;
  int bits = 0;
  int pad = 0;
  for (char ch : input) {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (std::isspace(u)) continue;
    if (u == '=') {
      ++pad;
      if (pad > 2) fail("vision: invalid base64 padding");
      continue;
    }
    if (pad > 0) fail("vision: unexpected base64 character after '=' padding");
    const int8_t v = kDec[u];
    if (v < 0) fail("vision: invalid base64 character");
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= max_bytes) fail("vision: decoded image exceeds {} byte limit", max_bytes);
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  if (bits == 6) fail("vision: truncated base64 input");
  if (out.empty()) fail("vision: empty image payload");
  return out;
}

std::vector<uint8_t> decode_data_uri_or_base64(std::string_view s, size_t max_bytes) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  if (s.empty()) fail("vision: empty image_url");

  auto starts_ci = [](std::string_view str, std::string_view pfx) -> bool {
    if (str.size() < pfx.size()) return false;
    for (size_t i = 0; i < pfx.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(str[i])) !=
          std::tolower(static_cast<unsigned char>(pfx[i])))
        return false;
    }
    return true;
  };

  if (starts_ci(s, "http://") || starts_ci(s, "https://")) {
    fail("vision: remote http(s):// image URLs are disabled for SSRF safety; pass a base64 data:image/...;base64,... URI");
  }
  if (starts_ci(s, "file://")) {
    fail("vision: file:// image URLs are not allowed over HTTP; pass a base64 data:image/...;base64,... URI");
  }
  if (starts_ci(s, "data:")) {
    const size_t comma = s.find(',');
    if (comma == std::string_view::npos) fail("vision: malformed data: URI (missing ',')");
    const std::string_view meta = s.substr(5, comma - 5);
    bool is_b64 = false;
    size_t pos = 0;
    while (pos <= meta.size()) {
      const size_t semi = meta.find(';', pos);
      const std::string_view part =
          (semi == std::string_view::npos) ? meta.substr(pos) : meta.substr(pos, semi - pos);
      if (starts_ci(part, "base64") && part.size() == 6) is_b64 = true;
      if (semi == std::string_view::npos) break;
      pos = semi + 1;
    }
    if (!is_b64) fail("vision: data: URI must be base64-encoded (data:image/<fmt>;base64,...)");
    return base64_decode(s.substr(comma + 1), max_bytes);
  }
  return base64_decode(s, max_bytes);
}

RgbImage decode_image_bytes(const uint8_t* data, size_t len) {
  if (!data || len == 0) fail("vision: empty image buffer");
  if (len > static_cast<size_t>(std::numeric_limits<int>::max()))
    fail("vision: image buffer too large ({} bytes)", len);

  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(data, static_cast<int>(len), &w, &h, &comp)) {
    const char* reason = stbi_failure_reason();
    fail("vision: unsupported or corrupt image ({})", reason ? reason : "unknown format");
  }
  if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      static_cast<int64_t>(w) * static_cast<int64_t>(h) > kMaxImagePixels) {
    fail("vision: image dimensions {}x{} exceed safety limits", w, h);
  }

  unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
  if (!pixels) {
    const char* reason = stbi_failure_reason();
    fail("vision: failed to decode image ({})", reason ? reason : "decode error");
  }
  RgbImage img;
  img.width = w;
  img.height = h;
  const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
  img.rgb.assign(pixels, pixels + nbytes);
  stbi_image_free(pixels);
  return img;
}

std::pair<std::vector<uint8_t>, RgbImage> load_image_file(const std::string& path, size_t max_bytes) {
  std::ifstream f(platform::utf8_path(path), std::ios::binary | std::ios::ate);
  if (!f) fail("vision: cannot open image file '{}'", path);
  const std::streamoff sz = f.tellg();
  if (sz <= 0) fail("vision: empty or unreadable image file '{}'", path);
  if (static_cast<uint64_t>(sz) > static_cast<uint64_t>(max_bytes))
    fail("vision: image file '{}' ({} bytes) exceeds {} byte limit", path, static_cast<uint64_t>(sz), max_bytes);
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw.data()), sz))
    fail("vision: failed reading image file '{}'", path);
  RgbImage img = decode_image_bytes(raw.data(), raw.size());
  return {std::move(raw), std::move(img)};
}

std::pair<int, int> smart_resize(int height, int width, int factor,
                                 int64_t min_pixels, int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0)
    fail("vision: invalid smart_resize input {}x{} (factor={})", width, height, factor);
  if (min_pixels <= 0) min_pixels = static_cast<int64_t>(factor) * factor;
  if (max_pixels < min_pixels) max_pixels = min_pixels;
  const double ratio = static_cast<double>(std::max(height, width)) /
                       static_cast<double>(std::min(height, width));
  if (ratio > 200.0) fail("vision: image aspect ratio {:.1f} exceeds 200:1 limit", ratio);

  auto round_factor = [&](double v) -> int64_t {
    return std::max<int64_t>(1, static_cast<int64_t>(std::llround(v / static_cast<double>(factor)))) * factor;
  };
  int64_t h_bar = round_factor(static_cast<double>(height));
  int64_t w_bar = round_factor(static_cast<double>(width));

  if (h_bar * w_bar > max_pixels) {
    const double beta = std::max(1.0, std::sqrt(static_cast<double>(height) * static_cast<double>(width) /
                                                static_cast<double>(max_pixels)));
    h_bar = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor))) * factor;
    w_bar = std::max<int64_t>(1, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor))) * factor;
    // If rounding the shorter edge up to `factor` still exceeds `max_pixels` (e.g. 16x3200 with max_pixels=65536),
    // clamp the longer edge so h_bar * w_bar <= max_pixels holds unconditionally.
    if (h_bar * w_bar > max_pixels) {
      if (w_bar >= h_bar) {
        w_bar = std::max<int64_t>(1, (max_pixels / h_bar) / factor) * factor;
      } else {
        h_bar = std::max<int64_t>(1, (max_pixels / w_bar) / factor) * factor;
      }
    }
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor))) * factor;
    w_bar = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor))) * factor;
  }
  return {static_cast<int>(h_bar), static_cast<int>(w_bar)};
}

RgbImage resize_bicubic_rgb(const RgbImage& src, int out_w, int out_h) {
  if (src.width <= 0 || src.height <= 0 || out_w <= 0 || out_h <= 0)
    fail("vision: invalid resize dimensions {}x{} -> {}x{}", src.width, src.height, out_w, out_h);
  if (src.width == out_w && src.height == out_h) return src;

  const int sw = src.width, sh = src.height;
  // Pass 1: horizontal resample [sh, sw, 3] -> [sh, out_w, 3] (FP32 intermediate)
  std::vector<float> tmp(static_cast<size_t>(sh) * static_cast<size_t>(out_w) * 3u, 0.f);
  {
    const double scale = static_cast<double>(sw) / static_cast<double>(out_w);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_fs = 1.0 / filter_scale;

    std::vector<int> kstart(static_cast<size_t>(out_w));
    std::vector<int> klen(static_cast<size_t>(out_w));
    std::vector<float> weights;
    std::vector<size_t> woff(static_cast<size_t>(out_w));
    for (int ox = 0; ox < out_w; ++ox) {
      const double center = (static_cast<double>(ox) + 0.5) * scale - 0.5;
      const int x0 = std::max(0, static_cast<int>(std::floor(center - support)));
      const int x1 = std::min(sw - 1, static_cast<int>(std::ceil(center + support)));
      kstart[static_cast<size_t>(ox)] = x0;
      klen[static_cast<size_t>(ox)] = x1 - x0 + 1;
      woff[static_cast<size_t>(ox)] = weights.size();
      double sum = 0.0;
      for (int ix = x0; ix <= x1; ++ix) {
        const double w = bicubic_weight((static_cast<double>(ix) - center) * inv_fs);
        weights.push_back(static_cast<float>(w));
        sum += w;
      }
      if (sum != 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (int k = 0; k < klen[static_cast<size_t>(ox)]; ++k)
          weights[woff[static_cast<size_t>(ox)] + static_cast<size_t>(k)] *= inv;
      }
    }

    for (int y = 0; y < sh; ++y) {
      const uint8_t* srow = src.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3u;
      float* drow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3u;
      for (int ox = 0; ox < out_w; ++ox) {
        const int x0 = kstart[static_cast<size_t>(ox)];
        const int len = klen[static_cast<size_t>(ox)];
        const float* wp = weights.data() + woff[static_cast<size_t>(ox)];
        float r = 0.f, g = 0.f, b = 0.f;
        for (int k = 0; k < len; ++k) {
          const float w = wp[k];
          const uint8_t* p = srow + static_cast<size_t>(x0 + k) * 3u;
          r += w * static_cast<float>(p[0]);
          g += w * static_cast<float>(p[1]);
          b += w * static_cast<float>(p[2]);
        }
        drow[static_cast<size_t>(ox) * 3u + 0] = r;
        drow[static_cast<size_t>(ox) * 3u + 1] = g;
        drow[static_cast<size_t>(ox) * 3u + 2] = b;
      }
    }
  }

  // Pass 2: vertical resample [sh, out_w, 3] -> [out_h, out_w, 3] (uint8 clamped)
  RgbImage dst;
  dst.width = out_w;
  dst.height = out_h;
  dst.rgb.resize(static_cast<size_t>(out_h) * static_cast<size_t>(out_w) * 3u);
  {
    const double scale = static_cast<double>(sh) / static_cast<double>(out_h);
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_fs = 1.0 / filter_scale;

    std::vector<float> row_acc(static_cast<size_t>(out_w) * 3u);
    std::vector<float> wy;
    for (int oy = 0; oy < out_h; ++oy) {
      const double center = (static_cast<double>(oy) + 0.5) * scale - 0.5;
      const int y0 = std::max(0, static_cast<int>(std::floor(center - support)));
      const int y1 = std::min(sh - 1, static_cast<int>(std::ceil(center + support)));
      const int len = y1 - y0 + 1;
      wy.resize(static_cast<size_t>(len));
      double sum = 0.0;
      for (int k = 0; k < len; ++k) {
        const double w = bicubic_weight((static_cast<double>(y0 + k) - center) * inv_fs);
        wy[static_cast<size_t>(k)] = static_cast<float>(w);
        sum += w;
      }
      if (sum != 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (int k = 0; k < len; ++k) wy[static_cast<size_t>(k)] *= inv;
      }
      std::fill(row_acc.begin(), row_acc.end(), 0.f);
      const size_t stride = static_cast<size_t>(out_w) * 3u;
      for (int k = 0; k < len; ++k) {
        const float w = wy[static_cast<size_t>(k)];
        const float* srow = tmp.data() + static_cast<size_t>(y0 + k) * stride;
        for (size_t i = 0; i < stride; ++i) row_acc[i] += w * srow[i];
      }
      uint8_t* drow = dst.rgb.data() + static_cast<size_t>(oy) * stride;
      for (size_t i = 0; i < stride; ++i) {
        const int v = static_cast<int>(std::lround(std::clamp(row_acc[i], 0.f, 255.f)));
        drow[i] = static_cast<uint8_t>(std::clamp(v, 0, 255));
      }
    }
  }
  return dst;
}

PatchBatch extract_spatial_merge_patches(const RgbImage& resized,
                                         int patch_size,
                                         int merge_size,
                                         const float mean[3],
                                         const float stdv[3]) {
  const int factor = patch_size * merge_size;
  if (resized.width <= 0 || resized.height <= 0 ||
      (resized.width % factor) != 0 || (resized.height % factor) != 0) {
    fail("vision: resized image {}x{} must be divisible by patch*merge={}",
         resized.width, resized.height, factor);
  }
  const int gh = resized.height / patch_size;
  const int gw = resized.width / patch_size;
  const int n_patches = gh * gw;
  const int pdim = 3 * patch_size * patch_size;

  PatchBatch out;
  out.grid_h = gh;
  out.grid_w = gw;
  out.patch_size = patch_size;
  out.merge_size = merge_size;
  out.patches.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(pdim));

  const float inv255 = 1.0f / 255.0f;
  const float inv_std[3] = {1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2]};

  int p = 0;
  for (int by = 0; by < gh / merge_size; ++by) {
    for (int bx = 0; bx < gw / merge_size; ++bx) {
      for (int dy = 0; dy < merge_size; ++dy) {
        for (int dx = 0; dx < merge_size; ++dx) {
          const int py = by * merge_size + dy;
          const int px = bx * merge_size + dx;
          float* dst = out.patches.data() + static_cast<size_t>(p) * static_cast<size_t>(pdim);
          for (int c = 0; c < 3; ++c) {
            float* cdst = dst + static_cast<size_t>(c) * static_cast<size_t>(patch_size * patch_size);
            for (int ky = 0; ky < patch_size; ++ky) {
              const int y = py * patch_size + ky;
              const uint8_t* srow = resized.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(resized.width) * 3u;
              for (int kx = 0; kx < patch_size; ++kx) {
                const int x = px * patch_size + kx;
                const float v = static_cast<float>(srow[static_cast<size_t>(x) * 3u + static_cast<size_t>(c)]) * inv255;
                cdst[static_cast<size_t>(ky * patch_size + kx)] = (v - mean[c]) * inv_std[c];
              }
            }
          }
          ++p;
        }
      }
    }
  }
  return out;
}

namespace {

bool starts_ci_sv(std::string_view str, std::string_view pfx) {
  if (str.size() < pfx.size()) return false;
  for (size_t i = 0; i < pfx.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(str[i])) !=
        std::tolower(static_cast<unsigned char>(pfx[i]))) {
      return false;
    }
  }
  return true;
}

bool is_ssrf_blocked_ipv4_bytes(const uint8_t b[4]) {
  const uint32_t v = (static_cast<uint32_t>(b[0]) << 24) | (static_cast<uint32_t>(b[1]) << 16) |
                     (static_cast<uint32_t>(b[2]) << 8) | static_cast<uint32_t>(b[3]);
  if ((v & 0xFF000000u) == 0x00000000u) return true;  // 0.0.0.0/8 (this network)
  if ((v & 0xFF000000u) == 0x0A000000u) return true;  // 10.0.0.0/8 (RFC1918)
  if ((v & 0xFFC00000u) == 0x64400000u) return true;  // 100.64.0.0/10 (CGNAT)
  if ((v & 0xFF000000u) == 0x7F000000u) return true;  // 127.0.0.0/8 (loopback)
  if ((v & 0xFFFF0000u) == 0xA9FE0000u) return true;  // 169.254.0.0/16 (link-local / cloud metadata)
  if ((v & 0xFFF00000u) == 0xAC100000u) return true;  // 172.16.0.0/12 (RFC1918)
  if ((v & 0xFFFFFF00u) == 0xC0000000u) return true;  // 192.0.0.0/24 (IETF protocol)
  if ((v & 0xFFFFFF00u) == 0xC0000200u) return true;  // 192.0.2.0/24 (TEST-NET-1)
  if ((v & 0xFFFF0000u) == 0xC0A80000u) return true;  // 192.168.0.0/16 (RFC1918)
  if ((v & 0xFFFE0000u) == 0xC6120000u) return true;  // 198.18.0.0/15 (benchmarking)
  if ((v & 0xFFFFFF00u) == 0xC6336400u) return true;  // 198.51.100.0/24 (TEST-NET-2)
  if ((v & 0xFFFFFF00u) == 0xCB007100u) return true;  // 203.0.113.0/24 (TEST-NET-3)
  if ((v & 0xF0000000u) == 0xE0000000u) return true;  // 224.0.0.0/4 (multicast)
  if ((v & 0xF0000000u) == 0xF0000000u) return true;  // 240.0.0.0/4 (reserved / broadcast)
  return false;
}

bool is_ssrf_blocked_ipv6_bytes(const uint8_t b[16]) {
  bool all_zero = true;
  for (int i = 0; i < 15; ++i) {
    if (b[i] != 0) { all_zero = false; break; }
  }
  if (all_zero && (b[15] == 0 || b[15] == 1)) return true;  // :: and ::1
  // IPv4-mapped ::ffff:a.b.c.d
  bool v4_mapped = true;
  for (int i = 0; i < 10; ++i) if (b[i] != 0) v4_mapped = false;
  if (v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu) {
    return is_ssrf_blocked_ipv4_bytes(b + 12);
  }
  // IPv4-translated ::ffff:0:0:0/96
  bool v4_trans = true;
  for (int i = 0; i < 8; ++i) if (b[i] != 0) v4_trans = false;
  if (v4_trans && b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0u && b[11] == 0u) {
    return is_ssrf_blocked_ipv4_bytes(b + 12);
  }
  // 64:ff9b::/96 (NAT64 well-known prefix -> embedded IPv4)
  if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) {
    bool mid_zero = true;
    for (int i = 4; i < 12; ++i) if (b[i] != 0) mid_zero = false;
    if (mid_zero) return is_ssrf_blocked_ipv4_bytes(b + 12);
  }
  // 64:ff9b:1::/48 (local-use NAT64)
  if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu &&
      b[4] == 0x00u && b[5] == 0x01u) {
    return true;
  }
  // 2002::/16 (6to4 embeds IPv4 in bytes 2..5)
  if (b[0] == 0x20u && b[1] == 0x02u) {
    if (is_ssrf_blocked_ipv4_bytes(b + 2)) return true;
  }
  if ((b[0] & 0xFEu) == 0xFCu) return true;                 // fc00::/7 (ULA private)
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return true; // fe80::/10 (link-local)
  if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return true; // fec0::/10 (site-local deprecated)
  if (b[0] == 0xFFu) return true;                            // ff00::/8 (multicast)
  if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x0Du && b[3] == 0xB8u) return true;  // 2001:db8::/32 (doc)
  if (b[0] == 0x01u && b[1] == 0u && b[2] == 0u && b[3] == 0u &&
      b[4] == 0u && b[5] == 0u && b[6] == 0u && b[7] == 0u) return true;  // 100::/64 (discard-only)
  return false;
}

struct ParsedUrl {
  std::string scheme;  // "http" or "https"
  std::string host;    // bare host (brackets stripped for IPv6)
  int port = 80;
  std::string path;    // starts with '/'
};

ParsedUrl parse_http_url(std::string_view raw) {
  for (unsigned char ch : raw) {
    if (ch <= 0x20u || ch == 0x7Fu) {
      fail("vision: image URL contains invalid control or whitespace character");
    }
  }
  ParsedUrl u;
  size_t off = 0;
  if (starts_ci_sv(raw, "https://")) {
    u.scheme = "https";
    u.port = 443;
    off = 8;
  } else if (starts_ci_sv(raw, "http://")) {
    u.scheme = "http";
    u.port = 80;
    off = 7;
  } else {
    fail("vision: remote image URL must use http:// or https://");
  }
  const std::string_view rest = raw.substr(off);
  const size_t path_pos = rest.find_first_of("/?#");
  const std::string_view authority = (path_pos == std::string_view::npos) ? rest : rest.substr(0, path_pos);
  if (authority.empty()) fail("vision: remote image URL missing host");
  if (authority.find('@') != std::string_view::npos) {
    fail("vision: remote image URL must not contain userinfo '@'");
  }
  if (authority.find('\\') != std::string_view::npos) {
    fail("vision: remote image URL authority must not contain backslashes");
  }
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string_view::npos || rb <= 1) fail("vision: malformed IPv6 host in URL");
    u.host = std::string(authority.substr(1, rb - 1));
    if (rb + 1 < authority.size()) {
      if (authority[rb + 1] != ':') fail("vision: malformed IPv6 authority in URL");
      const std::string_view ps = authority.substr(rb + 2);
      if (ps.empty()) fail("vision: empty port in URL");
      int p = 0;
      for (char c : ps) {
        if (c < '0' || c > '9') fail("vision: invalid port in URL");
        p = p * 10 + (c - '0');
        if (p > 65535) fail("vision: port out of range in URL");
      }
      if (p <= 0) fail("vision: invalid port 0 in URL");
      u.port = p;
    }
  } else {
    const size_t col = authority.rfind(':');
    if (col != std::string_view::npos) {
      u.host = std::string(authority.substr(0, col));
      const std::string_view ps = authority.substr(col + 1);
      if (ps.empty()) fail("vision: empty port in URL");
      int p = 0;
      for (char c : ps) {
        if (c < '0' || c > '9') fail("vision: invalid port in URL");
        p = p * 10 + (c - '0');
        if (p > 65535) fail("vision: port out of range in URL");
      }
      if (p <= 0) fail("vision: invalid port 0 in URL");
      u.port = p;
    } else {
      u.host = std::string(authority);
    }
  }
  if (u.host.empty()) fail("vision: empty host in remote image URL");
  const size_t frag = (path_pos == std::string_view::npos) ? std::string_view::npos : rest.find('#', path_pos);
  if (path_pos == std::string_view::npos) {
    u.path = "/";
  } else {
    const std::string_view pq = (frag == std::string_view::npos) ? rest.substr(path_pos)
                                                                 : rest.substr(path_pos, frag - path_pos);
    u.path = pq.empty() ? "/" : (pq.front() == '/' ? std::string(pq) : ("/" + std::string(pq)));
  }
  return u;
}

std::string resolve_and_validate_host_ip(const ParsedUrl& u, bool allow_private) {
#if defined(_WIN32)
  static std::once_flag wsa_once;
  std::call_once(wsa_once, [] {
    WSADATA wd{};
    (void)WSAStartup(MAKEWORD(2, 2), &wd);
  });
#endif
  struct addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo* res = nullptr;
  const std::string port_str = std::to_string(u.port);
  const int gai = ::getaddrinfo(u.host.c_str(), port_str.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    fail("vision: failed to resolve remote image host '{}'", u.host);
  }
  struct AddrGuard {
    struct addrinfo* p;
    ~AddrGuard() { if (p) ::freeaddrinfo(p); }
  } guard{res};

  std::string chosen_ip;
  for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    char buf[INET6_ADDRSTRLEN] = {};
    if (ai->ai_family == AF_INET) {
      const auto* sin = reinterpret_cast<const struct sockaddr_in*>(ai->ai_addr);
      if (!::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) continue;
    } else if (ai->ai_family == AF_INET6) {
      const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(ai->ai_addr);
      if (!::inet_ntop(AF_INET6, &sin6->sin6_addr, buf, sizeof(buf))) continue;
    } else {
      continue;
    }
    const std::string ip(buf);
    if (!allow_private && is_ssrf_blocked_ip(ip)) {
      fail("vision: remote image host '{}' resolved to blocked private/loopback/reserved IP '{}' (SSRF protection; pass --allow-private-image-urls to permit LAN URLs)",
           u.host, ip);
    }
    if (chosen_ip.empty()) chosen_ip = ip;
  }
  if (chosen_ip.empty()) {
    fail("vision: no usable IP address resolved for remote image host '{}'", u.host);
  }
  return chosen_ip;
}

struct CurlHopResult {
  int http_status = 0;
  std::string location;
  std::vector<uint8_t> body;
};

// Executes one pinned-IP HTTP(S) hop via system curl (no shell! direct execvp / CreateProcessW).
// Uses `-i` so headers + body arrive cleanly over stdout, and streams stdout with a hard byte cap.
CurlHopResult fetch_single_hop_curl(const ParsedUrl& u, const std::string& pinned_ip,
                                    const std::string& full_url, const RemoteImagePolicy& policy) {
  const int timeout_s = std::max(1, (policy.timeout_ms + 999) / 1000);
  const int connect_s = std::min(timeout_s, 5);
  const std::string host_for_resolve = (u.host.find(':') != std::string::npos) ? ("[" + u.host + "]") : u.host;
  const std::string ip_for_resolve = (pinned_ip.find(':') != std::string::npos) ? ("[" + pinned_ip + "]") : pinned_ip;
  const std::string resolve_arg = host_for_resolve + ":" + std::to_string(u.port) + ":" + ip_for_resolve;
  const size_t max_raw_bytes = policy.max_bytes + (64u << 10);  // room for HTTP headers

  std::vector<std::string> args = {
      "curl",
      "--silent",
      "--show-error",
      "--include",
      "--proto", "=http,https",
      "--noproxy", "*",
      "--max-redirs", "0",
      "--connect-timeout", std::to_string(connect_s),
      "--max-time", std::to_string(timeout_s),
      "--max-filesize", std::to_string(policy.max_bytes),
      "--resolve", resolve_arg,
      "--",
      full_url,
  };

  std::vector<uint8_t> raw;
  raw.reserve(65536);
  int exit_code = -1;

#if defined(_WIN32)
  auto quote_win = [](const std::string& s) -> std::string {
    std::string out = "\"";
    size_t bs = 0;
    for (char c : s) {
      if (c == '\\') {
        ++bs;
      } else if (c == '"') {
        out.append(bs * 2 + 1, '\\');
        out.push_back('"');
        bs = 0;
      } else {
        out.append(bs, '\\');
        out.push_back(c);
        bs = 0;
      }
    }
    out.append(bs * 2, '\\');
    out.push_back('"');
    return out;
  };
  std::string cmdline;
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(' ');
    cmdline += quote_win(i == 0 ? std::string("curl.exe") : args[i]);
  }
  const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, nullptr, 0);
  std::wstring wcmd(static_cast<size_t>(std::max(1, wlen)), L'\0');
  ::MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, wcmd.data(), wlen);

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE rd_h = nullptr, wr_h = nullptr;
  if (!::CreatePipe(&rd_h, &wr_h, &sa, 0)) fail("vision: CreatePipe failed for remote image fetch");
  (void)::SetHandleInformation(rd_h, HANDLE_FLAG_INHERIT, 0);

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = wr_h;
  si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);
  si.hStdInput = nullptr;
  PROCESS_INFORMATION pi{};
  const BOOL ok = ::CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  ::CloseHandle(wr_h);
  if (!ok) {
    ::CloseHandle(rd_h);
    fail("vision: failed to launch curl.exe for remote image fetch");
  }
  bool exceeded = false;
  uint8_t chunk[16384];
  DWORD got = 0;
  while (::ReadFile(rd_h, chunk, sizeof(chunk), &got, nullptr) && got > 0) {
    if (raw.size() + got > max_raw_bytes) {
      exceeded = true;
      ::TerminateProcess(pi.hProcess, 1);
      break;
    }
    raw.insert(raw.end(), chunk, chunk + got);
  }
  ::CloseHandle(rd_h);
  ::WaitForSingleObject(pi.hProcess, static_cast<DWORD>((timeout_s + 2) * 1000));
  DWORD ec = 1;
  ::GetExitCodeProcess(pi.hProcess, &ec);
  ::CloseHandle(pi.hThread);
  ::CloseHandle(pi.hProcess);
  exit_code = static_cast<int>(ec);
  if (exceeded) fail("vision: remote image exceeds {} byte limit", policy.max_bytes);
#else
  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) fail("vision: pipe() failed for remote image fetch");
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    fail("vision: fork() failed for remote image fetch");
  }
  if (pid == 0) {
    ::close(pipefd[0]);
    ::dup2(pipefd[1], STDOUT_FILENO);
    ::close(pipefd[1]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execvp("curl", argv.data());
    ::_exit(127);
  }
  ::close(pipefd[1]);
  bool exceeded = false;
  uint8_t chunk[16384];
  for (;;) {
    const ssize_t n = ::read(pipefd[0], chunk, sizeof(chunk));
    if (n <= 0) break;
    if (raw.size() + static_cast<size_t>(n) > max_raw_bytes) {
      exceeded = true;
      ::kill(pid, SIGKILL);
      break;
    }
    raw.insert(raw.end(), chunk, chunk + n);
  }
  ::close(pipefd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) exit_code = WEXITSTATUS(status);
  if (exceeded) fail("vision: remote image exceeds {} byte limit", policy.max_bytes);
#endif

  if (exit_code != 0 || raw.empty()) {
    fail("vision: remote image fetch failed for '{}' (curl exit={})", full_url, exit_code);
  }

  // Parse final HTTP response header block (handles any 100-continue prelude cleanly).
  size_t off = 0;
  CurlHopResult res;
  while (off < raw.size()) {
    const std::string_view sv(reinterpret_cast<const char*>(raw.data() + off), raw.size() - off);
    size_t hdr_end = sv.find("\r\n\r\n");
    size_t sep_len = 4;
    if (hdr_end == std::string_view::npos) {
      hdr_end = sv.find("\n\n");
      sep_len = 2;
    }
    if (hdr_end == std::string_view::npos) {
      fail("vision: malformed HTTP response fetching '{}'", full_url);
    }
    const std::string_view hdr = sv.substr(0, hdr_end);
    // Parse status line: HTTP/x.y NNN ...
    const size_t nl = hdr.find('\n');
    std::string_view st_line = (nl == std::string_view::npos) ? hdr : hdr.substr(0, nl);
    if (!st_line.empty() && st_line.back() == '\r') st_line.remove_suffix(1);
    const size_t sp1 = st_line.find(' ');
    int code = 0;
    if (sp1 != std::string_view::npos) {
      size_t k = sp1 + 1;
      while (k < st_line.size() && st_line[k] == ' ') ++k;
      while (k < st_line.size() && st_line[k] >= '0' && st_line[k] <= '9') {
        code = code * 10 + (st_line[k] - '0');
        ++k;
      }
    }
    res.http_status = code;
    res.location.clear();
    // Scan headers for Location:
    size_t pos = (nl == std::string_view::npos) ? hdr.size() : (nl + 1);
    while (pos < hdr.size()) {
      const size_t eol = hdr.find('\n', pos);
      std::string_view line = (eol == std::string_view::npos) ? hdr.substr(pos) : hdr.substr(pos, eol - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      if (starts_ci_sv(line, "location:")) {
        std::string_view val = line.substr(9);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
        while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
        res.location = std::string(val);
      }
      if (eol == std::string_view::npos) break;
      pos = eol + 1;
    }
    off += hdr_end + sep_len;
    if (code >= 100 && code < 200) continue;  // 100 Continue -> read actual response block next
    break;
  }
  if (off < raw.size()) {
    const size_t body_len = raw.size() - off;
    if (body_len > policy.max_bytes) fail("vision: remote image exceeds {} byte limit", policy.max_bytes);
    res.body.assign(raw.begin() + static_cast<std::ptrdiff_t>(off), raw.end());
  }
  return res;
}

}  // namespace

bool is_ssrf_blocked_ip(std::string_view ip_str) {
  std::string s(ip_str);
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') s = s.substr(1, s.size() - 2);
  // Strip IPv6 zone id (e.g. fe80::1%eth0)
  if (const size_t pct = s.find('%'); pct != std::string::npos) s.resize(pct);
  struct in_addr a4{};
  if (::inet_pton(AF_INET, s.c_str(), &a4) == 1) {
    uint8_t b[4];
    std::memcpy(b, &a4, 4);
    return is_ssrf_blocked_ipv4_bytes(b);
  }
  struct in6_addr a6{};
  if (::inet_pton(AF_INET6, s.c_str(), &a6) == 1) {
    uint8_t b[16];
    std::memcpy(b, &a6, 16);
    return is_ssrf_blocked_ipv6_bytes(b);
  }
  return true;  // fail closed on unparseable IP
}

std::vector<uint8_t> fetch_remote_image_url(std::string_view url, const RemoteImagePolicy& policy) {
  bool allow_remote = policy.enabled;
  if (const auto env_allow = platform::env_utf8("VX_ALLOW_REMOTE_IMAGES"); env_allow && !env_allow->empty()) {
    std::string lo = *env_allow;
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo == "0" || lo == "false" || lo == "no" || lo == "off") allow_remote = false;
  }
  if (!allow_remote) {
    fail("vision: remote http(s):// image URLs are disabled (--no-remote-images / VX_ALLOW_REMOTE_IMAGES=0); "
         "pass a base64 data:image/...;base64,... URI or enable remote images");
  }
  std::string cur_url(url);
  for (int hop = 0; hop <= std::max(0, policy.max_redirects); ++hop) {
    const ParsedUrl u = parse_http_url(cur_url);
    const std::string pinned_ip = resolve_and_validate_host_ip(u, policy.allow_private);
    CurlHopResult r = fetch_single_hop_curl(u, pinned_ip, cur_url, policy);
    if (r.http_status == 301 || r.http_status == 302 || r.http_status == 303 ||
        r.http_status == 307 || r.http_status == 308) {
      if (hop >= policy.max_redirects) {
        fail("vision: remote image URL exceeded max redirects ({})", policy.max_redirects);
      }
      if (r.location.empty()) fail("vision: HTTP {} redirect missing Location header", r.http_status);
      if (starts_ci_sv(r.location, "http://") || starts_ci_sv(r.location, "https://")) {
        cur_url = r.location;
      } else if (r.location.front() == '/') {
        const bool def_port = (u.scheme == "http" && u.port == 80) || (u.scheme == "https" && u.port == 443);
        const std::string host_fmt = (u.host.find(':') != std::string::npos) ? ("[" + u.host + "]") : u.host;
        cur_url = u.scheme + "://" + host_fmt + (def_port ? "" : (":" + std::to_string(u.port))) + r.location;
      } else {
        fail("vision: unsupported redirect Location '{}'", r.location);
      }
      continue;
    }
    if (r.http_status < 200 || r.http_status >= 300) {
      fail("vision: remote image URL returned HTTP {}", r.http_status);
    }
    if (r.body.empty()) fail("vision: remote image URL returned empty body");
    return r.body;
  }
  fail("vision: remote image fetch exceeded redirect limit");
}

std::vector<uint8_t> decode_image_source(std::string_view s, const RemoteImagePolicy& policy, size_t max_bytes) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  if (s.empty()) fail("vision: empty image_url");
  if (starts_ci_sv(s, "http://") || starts_ci_sv(s, "https://")) {
    RemoteImagePolicy p = policy;
    p.max_bytes = std::min(p.max_bytes, max_bytes);
    return fetch_remote_image_url(s, p);
  }
  return decode_data_uri_or_base64(s, max_bytes);
}

std::pair<int, int> aspect_ratio_preserving_size_gemma4(int height,
                                                        int width,
                                                        int patch_size,
                                                        int max_patches,
                                                        int pooling_kernel_size) {
  if (height <= 0 || width <= 0 || patch_size <= 0 || max_patches <= 0 || pooling_kernel_size <= 0) {
    fail("vision: invalid gemma4 resize inputs h={} w={} patch={} max_patches={} pool={}",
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
    fail("vision: gemma4 image {}x{} resizes to 0x0 with side_mult={}", height, width, side_mult);
  }

  const int pool_sq = pooling_kernel_size * pooling_kernel_size;
  const int max_side_length = std::max(1, max_patches / pool_sq) * side_mult;
  if (target_height == 0) {
    target_height = side_mult;
    target_width = std::clamp(
        static_cast<int>(std::floor(static_cast<double>(width) / static_cast<double>(height))) * side_mult,
        side_mult, max_side_length);
  } else if (target_width == 0) {
    target_width = side_mult;
    target_height = std::clamp(
        static_cast<int>(std::floor(static_cast<double>(height) / static_cast<double>(width))) * side_mult,
        side_mult, max_side_length);
  }
  if (static_cast<int64_t>(target_height) * target_width >
      static_cast<int64_t>(max_patches) * patch_size * patch_size) {
    fail("vision: gemma4 resize {}x{} -> {}x{} exceeds max_patches={}",
         height, width, target_height, target_width, max_patches);
  }
  return {target_height, target_width};
}

Gemma4PatchBatch preprocess_gemma4_image(const RgbImage& img,
                                         int patch_size,
                                         int pooling_kernel_size,
                                         int max_soft_tokens) {
  if (max_soft_tokens <= 0) fail("vision: gemma4 max_soft_tokens={} must be > 0", max_soft_tokens);
  const int pool_sq = pooling_kernel_size * pooling_kernel_size;
  const int max_patches = max_soft_tokens * pool_sq;
  const auto [dst_h, dst_w] = aspect_ratio_preserving_size_gemma4(
      img.height, img.width, patch_size, max_patches, pooling_kernel_size);
  const RgbImage resized = resize_bicubic_rgb(img, dst_w, dst_h);

  const int grid_h = dst_h / patch_size;
  const int grid_w = dst_w / patch_size;
  const int num_patches = grid_h * grid_w;
  const int patch_dim = 3 * patch_size * patch_size;

  Gemma4PatchBatch out;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.patch_size = patch_size;
  out.pooling_kernel_size = pooling_kernel_size;
  out.num_patches = num_patches;
  out.num_merged_tokens = num_patches / pool_sq;
  out.patch_dim = patch_dim;
  out.patches.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim));

  constexpr float kScale = 2.0f / 255.0f;
  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      const size_t p_idx = static_cast<size_t>(gh * grid_w + gw);
      float* dst = out.patches.data() + p_idx * static_cast<size_t>(patch_dim);
      for (int py = 0; py < patch_size; ++py) {
        const int y = gh * patch_size + py;
        const uint8_t* row = resized.rgb.data() +
                             (static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
                              static_cast<size_t>(gw * patch_size)) * 3u;
        float* dst_row = dst + static_cast<size_t>(py * patch_size) * 3u;
        for (int px = 0; px < patch_size; ++px) {
          dst_row[px * 3 + 0] = static_cast<float>(row[px * 3 + 0]) * kScale - 1.0f;
          dst_row[px * 3 + 1] = static_cast<float>(row[px * 3 + 1]) * kScale - 1.0f;
          dst_row[px * 3 + 2] = static_cast<float>(row[px * 3 + 2]) * kScale - 1.0f;
        }
      }
    }
  }
  return out;
}

PixtralPatchBatch preprocess_pixtral_image(const RgbImage& img,
                                           int patch_size,
                                           int spatial_merge_size,
                                           int longest_edge,
                                           int64_t max_pixels,
                                           const float mean[3],
                                           const float stdv[3]) {
  if (img.width <= 0 || img.height <= 0 || patch_size <= 0 || spatial_merge_size <= 0 || longest_edge <= 0) {
    fail("vision: invalid pixtral preprocess inputs {}x{} patch={} merge={} max_side={}",
         img.width, img.height, patch_size, spatial_merge_size, longest_edge);
  }
  constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const float* m = mean ? mean : kClipMean;
  const float* s = stdv ? stdv : kClipStd;

  int h = img.height;
  int w = img.width;
  double ratio = std::max(static_cast<double>(h) / static_cast<double>(longest_edge),
                          static_cast<double>(w) / static_cast<double>(longest_edge));
  if (max_pixels > 0) {
    const double px_ratio = std::sqrt((static_cast<double>(h) * static_cast<double>(w)) / static_cast<double>(max_pixels));
    if (px_ratio > ratio) ratio = px_ratio;
  }
  if (ratio > 1.0) {
    h = std::max(1, static_cast<int>(std::floor(static_cast<double>(h) / ratio)));
    w = std::max(1, static_cast<int>(std::floor(static_cast<double>(w) / ratio)));
  }

  // Pixtral `_num_image_tokens` uses ceil(dim / patch_size), rounded to spatial_merge_size,
  // while strictly honoring the merged-token budget derived from `max_pixels` (never exceeding `--vision-max-tokens`).
  const int factor = patch_size * spatial_merge_size;
  const int max_merged_side = std::max(1, longest_edge / factor);
  int mh = std::clamp((h + factor - 1) / factor, 1, max_merged_side);
  int mw = std::clamp((w + factor - 1) / factor, 1, max_merged_side);
  if (max_pixels > 0) {
    const int64_t factor_px = static_cast<int64_t>(factor) * static_cast<int64_t>(factor);
    const int64_t max_tok = std::max<int64_t>(1, max_pixels / factor_px);
    if (static_cast<int64_t>(mh) * static_cast<int64_t>(mw) > max_tok) {
      const double scale = std::sqrt(static_cast<double>(max_tok) /
                                     (static_cast<double>(mh) * static_cast<double>(mw)));
      mh = std::clamp(static_cast<int>(std::floor(static_cast<double>(mh) * scale)), 1, max_merged_side);
      mw = std::clamp(static_cast<int>(std::floor(static_cast<double>(mw) * scale)), 1, max_merged_side);
      while (static_cast<int64_t>(mh) * static_cast<int64_t>(mw) > max_tok && (mh > 1 || mw > 1)) {
        if (mw >= mh && mw > 1) --mw;
        else if (mh > 1) --mh;
        else break;
      }
      // Step up along the aspect-preserving axis when doing so stays strictly within `max_tok`.
      const double aspect = static_cast<double>(img.width) / static_cast<double>(img.height);
      for (;;) {
        const bool can_w = (mw + 1 <= max_merged_side) &&
                           (static_cast<int64_t>(mh) * static_cast<int64_t>(mw + 1) <= max_tok);
        const bool can_h = (mh + 1 <= max_merged_side) &&
                           (static_cast<int64_t>(mh + 1) * static_cast<int64_t>(mw) <= max_tok);
        if (!can_w && !can_h) break;
        const double cur_err = std::abs(static_cast<double>(mw) / static_cast<double>(mh) - aspect);
        const double err_w = can_w ? std::abs(static_cast<double>(mw + 1) / static_cast<double>(mh) - aspect) : 1e9;
        const double err_h = can_h ? std::abs(static_cast<double>(mw) / static_cast<double>(mh + 1) - aspect) : 1e9;
        if (can_w && (!can_h || err_w <= err_h) && err_w <= cur_err + 0.15) {
          ++mw;
        } else if (can_h && err_h <= cur_err + 0.15) {
          ++mh;
        } else {
          break;
        }
      }
    }
  }
  const int grid_h = mh * spatial_merge_size;
  const int grid_w = mw * spatial_merge_size;

  const int dst_h = grid_h * patch_size;
  const int dst_w = grid_w * patch_size;
  const RgbImage resized = (img.height == dst_h && img.width == dst_w) ? img : resize_bicubic_rgb(img, dst_w, dst_h);

  const int num_patches = grid_h * grid_w;
  const int p2 = patch_size * patch_size;
  const int patch_dim = 3 * p2;

  PixtralPatchBatch out;
  out.grid_h = grid_h;
  out.grid_w = grid_w;
  out.patch_size = patch_size;
  out.merge_size = spatial_merge_size;
  out.num_patches = num_patches;
  out.num_merged_tokens = (grid_h / spatial_merge_size) * (grid_w / spatial_merge_size);
  out.patch_dim = patch_dim;
  out.patches.resize(static_cast<size_t>(num_patches) * static_cast<size_t>(patch_dim));

  const float inv255 = 1.0f / 255.0f;
  const float inv_s[3] = {1.0f / s[0], 1.0f / s[1], 1.0f / s[2]};
  for (int gh = 0; gh < grid_h; ++gh) {
    for (int gw = 0; gw < grid_w; ++gw) {
      float* dst = out.patches.data() + static_cast<size_t>(gh * grid_w + gw) * static_cast<size_t>(patch_dim);
      for (int ky = 0; ky < patch_size; ++ky) {
        const int y = gh * patch_size + ky;
        const uint8_t* src_row = resized.rgb.data() +
                                 (static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
                                  static_cast<size_t>(gw * patch_size)) * 3u;
        for (int kx = 0; kx < patch_size; ++kx) {
          const int off = ky * patch_size + kx;
          dst[0 * p2 + off] = (static_cast<float>(src_row[kx * 3 + 0]) * inv255 - m[0]) * inv_s[0];
          dst[1 * p2 + off] = (static_cast<float>(src_row[kx * 3 + 1]) * inv255 - m[1]) * inv_s[1];
          dst[2 * p2 + off] = (static_cast<float>(src_row[kx * 3 + 2]) * inv255 - m[2]) * inv_s[2];
        }
      }
    }
  }
  return out;
}

}  // namespace vx::vision
