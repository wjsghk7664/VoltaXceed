// MTP drafter `.vxd` weight file builder, loader, and validator.
// Row quantization helpers (`quant_q8_0`, `quant_iq4_nl`, `quant_q4_k`) are adapted from
// ggml `ggml-quants.c` (https://github.com/ggml-org/ggml, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d),
// Copyright (c) 2023-2026 The ggml authors, used under the MIT License
// (see third_party/llama/LICENSE and THIRD_PARTY_NOTICES.md for the full license text).
#include "spec/drafter_file.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "core/parallel.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "serve/sha256.h"

namespace vx::spec {
namespace fs = std::filesystem;

uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t e8 = (x >> 23) & 0xffu;
  uint32_t mant = x & 0x7fffffu;
  if (e8 == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
  const int32_t exp = static_cast<int32_t>(e8) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t half = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;  // a carry rolls into the exponent, as it should
  return static_cast<uint16_t>(half);
}

std::string DrafterRecipe::describe() const {
  return std::format("dense {} experts {} head {}", ggml_type_name(dense), ggml_type_name(experts), head ? std::string(ggml_type_name(head)) : "main");
}

namespace {

// ---- quantizers (ggml MIT (c) 2023-2026 The ggml authors: quantize_row_q8_0_ref, quantize_row_iq4_nl_impl,
// quantize_row_q4_K_ref + make_qkx2_quants, written here from ggml-quants.c @ 3cf03257) ---------------------------------
inline int nearest_int(float fval) { return static_cast<int>(std::lrintf(fval)); }

void quant_q8_0(const float* x, uint8_t* out, int64_t n) {  // blocks of 32: fp16 d + 32 x int8
  for (int64_t b = 0; b < n / 32; ++b) {
    const float* xb = x + 32 * b;
    float amax = 0;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
    const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
    uint8_t* o = out + 34 * b;
    const uint16_t dh = f32_to_f16(d);
    std::memcpy(o, &dh, 2);
    for (int j = 0; j < 32; ++j) o[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(nearest_int(xb[j] * id)));
  }
}

const int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline int best_index_int8(int n, const int8_t* val, float x) {
  if (x <= val[0]) return 0;
  if (x >= val[n - 1]) return n - 1;
  int ml = 0, mu = n - 1;
  while (mu - ml > 1) {
    const int mav = (ml + mu) / 2;
    if (x < val[mav]) mu = mav;
    else ml = mav;
  }
  return x - val[mu - 1] < val[mu] - x ? mu - 1 : mu;
}
void quant_iq4_nl(const float* x, uint8_t* out, int64_t n) {  // blocks of 32: fp16 d + 16 bytes of 4-bit indices
  constexpr int ntry = 7;
  for (int64_t b = 0; b < n / 32; ++b) {
    const float* xb = x + 32 * b;
    uint8_t* o = out + 18 * b;
    float weight[32];
    uint8_t L[32];
    for (int j = 0; j < 32; ++j) weight[j] = xb[j] * xb[j];
    float amax = 0, max = 0;
    for (int j = 0; j < 32; ++j) {
      const float ax = std::fabs(xb[j]);
      if (ax > amax) amax = ax, max = xb[j];
    }
    float d = 0;
    if (amax >= 1e-15f) {
      d = -max / kIq4nl[0];
      float id = 1 / d, sumqx = 0, sumq2 = 0;
      for (int j = 0; j < 32; ++j) {
        const int l = best_index_int8(16, kIq4nl, id * xb[j]);
        const float q = kIq4nl[l], w = weight[j];
        sumqx += w * q * xb[j];
        sumq2 += w * q * q;
      }
      d = sumqx / sumq2;
      float best = d * sumqx;
      for (int itry = -ntry; itry <= ntry; ++itry) {
        id = (itry + kIq4nl[0]) / max;
        sumqx = sumq2 = 0;
        for (int j = 0; j < 32; ++j) {
          const int l = best_index_int8(16, kIq4nl, id * xb[j]);
          const float q = kIq4nl[l], w = weight[j];
          sumqx += w * q * xb[j];
          sumq2 += w * q * q;
        }
        if (sumq2 > 0 && sumqx * sumqx > best * sumq2) d = sumqx / sumq2, best = d * sumqx;
      }
    }
    const uint16_t dh = f32_to_f16(d);
    std::memcpy(o, &dh, 2);
    const float id = d ? 1 / d : 0;
    for (int j = 0; j < 32; ++j) L[j] = static_cast<uint8_t>(best_index_int8(16, kIq4nl, id * xb[j]));
    for (int j = 0; j < 16; ++j) o[2 + j] = static_cast<uint8_t>(L[j] | (L[16 + j] << 4));
  }
}

float make_qkx2_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min, uint8_t* Laux, float rmin,
                       float rdelta, int nstep) {
  float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
  for (int i = 1; i < n; ++i) {
    min = std::min(min, x[i]);
    max = std::max(max, x[i]);
    sum_w += weights[i];
    sum_x += weights[i] * x[i];
  }
  if (min > 0) min = 0;
  if (max == min) {
    for (int i = 0; i < n; ++i) L[i] = 0;
    *the_min = -min;
    return 0.f;
  }
  float iscale = nmax / (max - min), scale = 1 / iscale, best_mad = 0;
  for (int i = 0; i < n; ++i) {
    const int l = std::max(0, std::min(nmax, nearest_int(iscale * (x[i] - min))));
    L[i] = static_cast<uint8_t>(l);
    const float diff = scale * L[i] + min - x[i];
    best_mad += weights[i] * diff * diff;
  }
  for (int is = 0; is <= nstep; ++is) {
    iscale = (rmin + rdelta * is + nmax) / (max - min);
    float sum_l = 0, sum_l2 = 0, sum_xl = 0;
    for (int i = 0; i < n; ++i) {
      const int l = std::max(0, std::min(nmax, nearest_int(iscale * (x[i] - min))));
      Laux[i] = static_cast<uint8_t>(l);
      const float w = weights[i];
      sum_l += w * l;
      sum_l2 += w * l * l;
      sum_xl += w * l * x[i];
    }
    const float D = sum_w * sum_l2 - sum_l * sum_l;
    if (D > 0) {
      float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
      float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
      if (this_min > 0) {
        this_min = 0;
        this_scale = sum_xl / sum_l2;
      }
      float mad = 0;
      for (int i = 0; i < n; ++i) {
        const float diff = this_scale * Laux[i] + this_min - x[i];
        mad += weights[i] * diff * diff;
      }
      if (mad < best_mad) {
        for (int i = 0; i < n; ++i) L[i] = Laux[i];
        best_mad = mad;
        scale = this_scale;
        min = this_min;
      }
    }
  }
  *the_min = -min;
  return scale;
}
void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}
void quant_q4_k(const float* x, uint8_t* out, int64_t n) {  // blocks of 256: d, dmin (fp16), 12 scale bytes, 128 code bytes
  for (int64_t b = 0; b < n / 256; ++b, x += 256) {
    uint8_t* y = out + 144 * b;
    uint8_t L[256], Laux[32], scales_b[12] = {0};
    float weights[32], mins[8], scales[8], max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; ++j) {
      float sum_x2 = 0;
      for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
      const float av_x = std::sqrt(sum_x2 / 32);
      for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
      scales[j] = make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
      max_scale = std::max(max_scale, scales[j]);
      max_min = std::max(max_min, mins[j]);
    }
    const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f, inv_min = max_min > 0 ? 63.f / max_min : 0.f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t ls = static_cast<uint8_t>(std::min(63, nearest_int(inv_scale * scales[j])));
      const uint8_t lm = static_cast<uint8_t>(std::min(63, nearest_int(inv_min * mins[j])));
      if (j < 4) {
        scales_b[j] = ls;
        scales_b[j + 4] = lm;
      } else {
        scales_b[j + 4] = static_cast<uint8_t>((ls & 0xF) | ((lm & 0xF) << 4));
        scales_b[j - 4] |= static_cast<uint8_t>((ls >> 4) << 6);
        scales_b[j - 0] |= static_cast<uint8_t>((lm >> 4) << 6);
      }
    }
    const uint16_t dh = f32_to_f16(max_scale / 63.f), mh = f32_to_f16(max_min / 63.f);
    std::memcpy(y, &dh, 2);
    std::memcpy(y + 2, &mh, 2);
    std::memcpy(y + 4, scales_b, 12);
    const float dd = quant::f16_to_f32(dh), dm0 = quant::f16_to_f32(mh);
    for (int j = 0; j < 8; ++j) {
      uint8_t sc, m;
      get_scale_min_k4(j, scales_b, &sc, &m);
      const float d = dd * sc;
      if (!d) continue;
      const float dm = dm0 * m;
      for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = static_cast<uint8_t>(std::max(0, std::min(15, nearest_int((x[32 * j + ii] + dm) / d))));
    }
    uint8_t* q = y + 16;
    for (int j = 0; j < 256; j += 64, q += 32)
      for (int l = 0; l < 32; ++l) q[l] = static_cast<uint8_t>(L[j + l] | (L[j + l + 32] << 4));
  }
}

void quantize_row(uint32_t type, const float* x, uint8_t* out, int64_t n) {
  switch (type) {
    case 30:
      for (int64_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &x[i], 4);
        uint16_t b;
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
          b = static_cast<uint16_t>((u >> 16) | 0x0040u);  // preserve quiet NaN instead of overflowing into -0.0f
        } else {
          b = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        std::memcpy(out + 2 * i, &b, 2);
      }
      return;
    case 8: quant_q8_0(x, out, n); return;
    case 20: quant_iq4_nl(x, out, n); return;
    case 12: quant_q4_k(x, out, n); return;
    case 0: std::memcpy(out, x, static_cast<size_t>(n) * 4); return;
    default: fail("drafter: no quantizer for {}", ggml_type_name(type));
  }
}

// ---- source tensors ------------------------------------------------------------------------------------------------
struct SrcTensor {
  std::string name, file, sha256;
  std::vector<int64_t> shape;  // HF order: [rows, cols] / [E, rows, cols] / [n]
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  bool has_offset = false;
  bool has_nbytes = false;
};

fs::path resolve_confined_bin_path(const fs::path& dir, const std::string& rel_bin, const std::string& tensor_name) {
  if (rel_bin.empty()) fail("drafter: manifest entry {} has an empty file path", tensor_name);
  const std::string dir_u8 = platform::path_to_utf8(dir);
  const fs::path rel = platform::utf8_path(rel_bin);
  if (rel.is_absolute() || rel.has_root_name() || rel.has_root_directory())
    fail("drafter: manifest entry {} file '{}' must be relative to {}", tensor_name, rel_bin, dir_u8);
  for (const auto& part : rel) {
    if (part == "..")
      fail("drafter: manifest entry {} file '{}' escapes manifest directory {}", tensor_name, rel_bin, dir_u8);
  }
  const fs::path norm_dir = fs::weakly_canonical(dir);
  const fs::path full = fs::weakly_canonical(dir / rel);
  auto dit = norm_dir.begin();
  auto fit = full.begin();
  for (; dit != norm_dir.end(); ++dit, ++fit) {
    if (fit == full.end() || *dit != *fit)
      fail("drafter: manifest entry {} file '{}' escapes manifest directory {}", tensor_name, rel_bin, dir_u8);
  }
  return dir / rel;
}

std::vector<SrcTensor> read_manifests(const fs::path& dir) {
  std::vector<SrcTensor> out;
  for (const auto& ent : fs::directory_iterator(dir)) {
    const std::string fn = platform::path_to_utf8(ent.path().filename());
    if (fn.rfind("manifest", 0) != 0 || ent.path().extension() != ".json") continue;
    const std::string ent_u8 = platform::path_to_utf8(ent.path());
    std::ifstream f(ent.path());
    if (!f) fail("drafter: cannot open {}", ent_u8);
    std::stringstream ss;
    ss << f.rdbuf();
    if (f.bad()) fail("drafter: failed reading {}", ent_u8);
    const std::string s = ss.str();
    // minimal scan of [{"name": ..., "shape": [..], ..., "sha256": ...}, ...] (our fetch tool's output)
    size_t p = 0;
    while ((p = s.find("\"name\"", p)) != std::string::npos) {
      SrcTensor t;
      const size_t obj_beg = s.rfind('{', p);
      const size_t end = s.find('}', p);
      if (obj_beg == std::string::npos || end == std::string::npos)
        fail("drafter: malformed object in {}", ent_u8);
      auto str_after = [&](size_t from) {
        const size_t colon = s.find(':', from);
        if (colon == std::string::npos || colon >= end) fail("drafter: malformed string field in {}", ent_u8);
        const size_t a = s.find('"', colon + 1);
        const size_t b = a == std::string::npos ? std::string::npos : s.find('"', a + 1);
        if (a == std::string::npos || b == std::string::npos || b >= end)
          fail("drafter: unterminated string field in {}", ent_u8);
        return s.substr(a + 1, b - a - 1);
      };
      auto u64_after = [&](size_t from) -> uint64_t {
        const size_t colon = s.find(':', from);
        if (colon == std::string::npos || colon >= end) fail("drafter: malformed integer field in {}", ent_u8);
        size_t q = colon + 1;
        while (q < end && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r' || s[q] == '\n')) ++q;
        if (q >= end || s[q] < '0' || s[q] > '9')
          fail("drafter: expected non-negative integer in {} for {}", ent_u8, t.name);
        size_t q_end = q;
        while (q_end < end && s[q_end] >= '0' && s[q_end] <= '9') ++q_end;
        return std::stoull(s.substr(q, q_end - q));
      };
      t.name = str_after(obj_beg + (p - obj_beg));
      const size_t sp = s.find("\"shape\"", obj_beg);
      if (sp != std::string::npos && sp < end) {
        const size_t a = s.find('[', sp), b = a == std::string::npos ? std::string::npos : s.find(']', a);
        if (a == std::string::npos || b == std::string::npos || b >= end)
          fail("drafter: malformed shape array for {} in {}", t.name, ent_u8);
        std::stringstream sh(s.substr(a + 1, b - a - 1));
        std::string tok;
        while (std::getline(sh, tok, ',')) {
          size_t tb = tok.find_first_not_of(" \t\r\n");
          if (tb == std::string::npos) continue;
          t.shape.push_back(std::stoll(tok.substr(tb)));
        }
      }
      if (t.shape.empty()) fail("drafter: manifest entry {} has an empty shape", t.name);
      uint64_t elems = 1;
      for (int64_t d : t.shape) {
        if (d <= 0) fail("drafter: manifest entry {} has non-positive dimension {}", t.name, d);
        if (static_cast<uint64_t>(d) > ((1ULL << 40) / elems))
          fail("drafter: manifest entry {} shape overflows element limit", t.name);
        elems *= static_cast<uint64_t>(d);
      }
      const size_t fp = s.find("\"file\"", obj_beg);
      if (fp != std::string::npos && fp < end) t.file = str_after(fp);
      const size_t op = s.find("\"offset\"", obj_beg);
      if (op != std::string::npos && op < end) {
        t.offset = u64_after(op);
        t.has_offset = true;
      }
      const size_t np = s.find("\"nbytes\"", obj_beg);
      if (np != std::string::npos && np < end) {
        t.nbytes = u64_after(np);
        t.has_nbytes = true;
        if (t.nbytes != elems * 2)
          fail("drafter: manifest entry {} nbytes={} mismatches BF16 shape bytes {}", t.name, t.nbytes, elems * 2);
      }
      const size_t hp = s.find("\"sha256\"", obj_beg);
      if (hp != std::string::npos && hp < end) t.sha256 = str_after(hp);
      const std::string rel_bin = !t.file.empty() ? t.file : (t.name + ".bin");
      (void)resolve_confined_bin_path(dir, rel_bin, t.name);
      out.push_back(t);
      p = end;
    }
  }
  std::sort(out.begin(), out.end(), [](const SrcTensor& a, const SrcTensor& b) { return a.name < b.name; });
  if (out.empty()) fail("drafter: no manifest*.json in {}", platform::path_to_utf8(dir));
  // Validate shared-file non-overlapping byte slices so multiple tensors pointing to one file without distinct offsets fail fast.
  std::map<std::string, std::vector<std::tuple<uint64_t, uint64_t, bool, std::string>>> by_file;
  for (const auto& t : out) {
    uint64_t elems = 1;
    for (int64_t d : t.shape) elems *= static_cast<uint64_t>(d);
    const std::string rel_bin = !t.file.empty() ? t.file : (t.name + ".bin");
    if (t.offset > std::numeric_limits<uint64_t>::max() - elems * 2)
      fail("drafter: manifest entry {} offset {} + bytes {} overflows uint64", t.name, t.offset, elems * 2);
    by_file[rel_bin].emplace_back(t.offset, t.offset + elems * 2, t.has_offset, t.name);
  }
  for (auto& [fn, spans] : by_file) {
    if (spans.size() <= 1) continue;
    for (const auto& sp : spans) {
      if (!std::get<2>(sp))
        fail("drafter: multiple tensors share '{}' ({}) without explicit non-overlapping \"offset\" fields", fn, std::get<3>(sp));
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
      if (std::get<0>(spans[i]) < std::get<1>(spans[i - 1]))
        fail("drafter: overlapping byte ranges in '{}' between {} and {}", fn, std::get<3>(spans[i - 1]), std::get<3>(spans[i]));
    }
  }
  return out;
}

std::vector<uint16_t> read_bf16_slice(const fs::path& dir, const SrcTensor& st, uint64_t elems, bool shared_file) {
  const std::string rel_bin = !st.file.empty() ? st.file : (st.name + ".bin");
  const fs::path p = resolve_confined_bin_path(dir, rel_bin, st.name);
  const std::string p_u8 = platform::path_to_utf8(p);
  std::error_code ec;
  const uint64_t fsz = fs::file_size(p, ec);
  if (ec) fail("drafter: cannot stat {}: {}", p_u8, ec.message());
  const uint64_t want_bytes = elems * 2;
  if (st.offset > fsz || fsz - st.offset < want_bytes)
    fail("drafter: {} (size {} B) is shorter than offset {} + {} B for {}", p_u8, fsz, st.offset, want_bytes, st.name);
  if (!shared_file && !st.has_offset && fsz != want_bytes)
    fail("drafter: {} size {} B mismatches expected {} B for {}", p_u8, fsz, want_bytes, st.name);
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("drafter: cannot open {}", p_u8);
  if (st.offset > 0) {
    f.seekg(static_cast<std::streamoff>(st.offset), std::ios::beg);
    if (!f) fail("drafter: seek to {} failed on {}", st.offset, p_u8);
  }
  std::vector<uint16_t> v(elems);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(want_bytes));
  if (static_cast<uint64_t>(f.gcount()) != want_bytes)
    fail("drafter: {} is shorter than {} BF16 values", p_u8, elems);
  if (!st.sha256.empty()) {
    std::string want_hex = st.sha256;
    for (char& ch : want_hex) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const std::string got_hex = serve::sha256_hex(v.data(), static_cast<size_t>(want_bytes));
    if (got_hex != want_hex)
      fail("drafter: {} sha256 mismatch for {} (expected {}, got {})", p_u8, st.name, want_hex, got_hex);
  }
  return v;
}

uint64_t hash64(uint64_t h, const void* data, size_t n) {  // FNV-1a over bytes then a final mix (identity, not security)
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
  return h;
}
uint64_t hash_words(uint64_t h, const uint8_t* p, size_t n) {  // fast checksum of a big tensor (8-byte words)
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
  }
  return hash64(h, p + i, n - i);
}

// ---- GGUF v3 writer ------------------------------------------------------------------------------------------------
struct OutTensor {
  std::string name;
  uint32_t type;
  std::vector<uint64_t> ne;
  uint64_t bytes = 0, offset = 0;
};
class GgufWriter {
 public:
  explicit GgufWriter(uint64_t align) : align_(align) {}
  void kv_u32(const std::string& k, uint32_t v) { kvs_.push_back({k, 4, v, {}}); }
  void kv_str(const std::string& k, const std::string& v) { kvs_.push_back({k, 8, 0, v}); }
  void tensor(const std::string& name, uint32_t type, std::vector<uint64_t> ne) {
    uint64_t n = 1;
    for (auto e : ne) n *= e;
    const auto b = ggml_tensor_bytes(type, n);
    if (!b) fail("drafter: {} has {} elements, not whole {} blocks", name, n, ggml_type_name(type));
    OutTensor t{name, type, std::move(ne), *b, 0};
    t.offset = data_;
    data_ += (t.bytes + align_ - 1) / align_ * align_;
    ts_.push_back(std::move(t));
  }
  const std::vector<OutTensor>& tensors() const { return ts_; }
  void write_header(std::ofstream& f) {
    std::string h;
    auto u32 = [&](uint32_t v) { h.append(reinterpret_cast<const char*>(&v), 4); };
    auto u64 = [&](uint64_t v) { h.append(reinterpret_cast<const char*>(&v), 8); };
    auto str = [&](const std::string& s) {
      u64(s.size());
      h += s;
    };
    h += "GGUF";
    u32(3);
    u64(ts_.size());
    u64(kvs_.size() + 1);
    str("general.alignment");
    u32(4);
    u32(static_cast<uint32_t>(align_));
    for (const auto& kv : kvs_) {
      str(kv.key);
      u32(kv.type);
      if (kv.type == 4) u32(kv.u);
      else str(kv.s);
    }
    for (const auto& t : ts_) {
      str(t.name);
      u32(static_cast<uint32_t>(t.ne.size()));
      for (auto e : t.ne) u64(e);
      u32(t.type);
      u64(t.offset);
    }
    h.resize((h.size() + align_ - 1) / align_ * align_, '\0');
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    data_start_ = h.size();
  }
  void write_data(std::ofstream& f, size_t i, const std::vector<uint8_t>& bytes) {
    const OutTensor& t = ts_[i];
    if (bytes.size() != t.bytes) fail("drafter: {} produced {} bytes, expected {}", t.name, bytes.size(), t.bytes);
    f.seekp(static_cast<std::streamoff>(data_start_ + t.offset));
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  uint64_t total() const { return data_start_ + data_; }

 private:
  struct Kv {
    std::string key;
    uint32_t type;
    uint32_t u;
    std::string s;
  };
  uint64_t align_, data_ = 0, data_start_ = 0;
  std::vector<Kv> kvs_;
  std::vector<OutTensor> ts_;
};

// destination name, kind of each source tensor
enum class Kind { Norm, Hc, Dense, Bf16, Experts, IndexerQK };
struct Map {
  const char* src;
  const char* dst;
  Kind kind;
};
const Map kMap[] = {
    {"mtp.fc_embedding.weight", "mtp.fc_e", Kind::Dense},
    {"mtp.fc_hidden.weight", "mtp.fc_h", Kind::Dense},
    {"mtp.pre_fc_norm_embedding.weight", "mtp.norm_emb", Kind::Norm},
    {"mtp.pre_fc_norm_hidden.weight", "mtp.norm_hid", Kind::Norm},
    {"mtp.hyper_connection_mixer.hc_norm.weight", "mtp.hc_mix.norm", Kind::Norm},
    {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hc_mix.down", Kind::Hc},
    {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hc_mix.up", Kind::Hc},
    {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", "mtp.hc_attn.norm", Kind::Norm},
    {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "mtp.hc_attn.down", Kind::Hc},
    {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "mtp.hc_attn.up", Kind::Hc},
    {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "mtp.hc_attn.inject", Kind::Hc},
    {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "mtp.hc_ffn.norm", Kind::Norm},
    {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "mtp.hc_ffn.down", Kind::Hc},
    {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "mtp.hc_ffn.up", Kind::Hc},
    {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "mtp.hc_ffn.inject", Kind::Hc},
    {"mtp.layers.0.self_attn.q_proj.weight", "mtp.attn_q", Kind::Dense},
    {"mtp.layers.0.self_attn.k_proj.weight", "mtp.attn_k", Kind::Dense},
    {"mtp.layers.0.self_attn.v_proj.weight", "mtp.attn_v", Kind::Dense},
    {"mtp.layers.0.self_attn.o_proj.weight", "mtp.attn_o", Kind::Dense},
    {"mtp.layers.0.self_attn.q_norm.weight", "mtp.attn_q_norm", Kind::Norm},
    {"mtp.layers.0.self_attn.k_norm.weight", "mtp.attn_k_norm", Kind::Norm},
    {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "mtp.ix", Kind::IndexerQK},
    {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", "mtp.ix_q_norm", Kind::Norm},
    {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", "mtp.ix_k_norm", Kind::Norm},
    {"mtp.layers.0.mlp.gate.weight", "mtp.router", Kind::Bf16},
    {"mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.shexp_gate_inp", Kind::Bf16},
    {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", "mtp.shexp_gate", Kind::Dense},
    {"mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.shexp_up", Kind::Dense},
    {"mtp.layers.0.mlp.shared_expert.down_proj.weight", "mtp.shexp_down", Kind::Dense},
    {"mtp.layers.0.mlp.experts.gate_up_proj", "mtp.exp_gate_up", Kind::Experts},
    {"mtp.layers.0.mlp.experts.down_proj", "mtp.exp_down", Kind::Experts},
};

const uint32_t kF32 = 0, kBF16 = 30;

double rel_err(const float* x, const float* y, int64_t n) {
  double num = 0, den = 0;
  for (int64_t i = 0; i < n; ++i) num += (double(x[i]) - y[i]) * (double(x[i]) - y[i]), den += double(x[i]) * x[i];
  return den > 0 ? std::sqrt(num / den) : 0.0;
}

const gguf::TensorInfo* main_head(const gguf::ModelFiles& m) {
  const auto mh = resolve_main_head_tensor(m);
  if (!mh.tensor) fail("drafter: the main model has no output or tied token_embd tensor");
  return mh.tensor;
}

std::string model_tok_tag(const gguf::ModelFiles& m) {
  const auto* tk = m.kv("tokenizer.ggml.tokens");
  if (!tk || tk->type != gguf::ValueType::ARRAY || tk->strings.empty()) return {};
  uint64_t h = 0xCBF29CE484222325ull;
  const uint64_t n = static_cast<uint64_t>(tk->strings.size());
  h = hash64(h, &n, sizeof(n));
  for (const std::string& s : tk->strings) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    h = hash64(h, &len, sizeof(len));
    if (!s.empty()) h = hash64(h, s.data(), s.size());
  }
  return std::format("{:016x}", h);
}

}  // namespace

std::string drafter_fingerprint(const fs::path& mtp_dir, const gguf::ModelFiles& main, const DrafterRecipe& r) {
  uint64_t h = 0xCBF29CE484222325ull;
  const std::string head = std::format("vx-drafter {} {}", kDrafterFormat, r.describe());
  h = hash64(h, head.data(), head.size());
  for (const auto& t : read_manifests(mtp_dir)) {
    if (t.sha256.size() != 64) fail("drafter: manifest entry {} has no sha256", t.name);
    h = hash64(h, t.name.data(), t.name.size());
    h = hash64(h, t.sha256.data(), t.sha256.size());
  }
  if (r.head) {
    const auto* ht = main_head(main);
    h = hash_words(h, main.tensor_data(*ht), ht->nbytes);
  }
  return std::format("{:016x}", h);
}

ConvertReport convert_drafter(const fs::path& dir, const gguf::ModelFiles& main, const DrafterRecipe& r, const fs::path& out, int threads) {
  const auto t0 = std::chrono::steady_clock::now();
  ConvertReport rep;
  rep.fingerprint = drafter_fingerprint(dir, main, r);
  const auto src = read_manifests(dir);
  std::map<std::string, SrcTensor> by;
  for (const auto& t : src) by[t.name] = t;
  ThreadPool pool(threads);
  GgufWriter w(256);
  w.kv_u32("vx.drafter.format", kDrafterFormat);
  w.kv_str("vx.drafter.fingerprint", rep.fingerprint);
  w.kv_str("vx.drafter.recipe", r.describe());
  w.kv_str("vx.drafter.source", platform::path_to_utf8(dir.filename()));
  {
    const auto* mh = main.tensor("output.weight");
    if (!mh) mh = main.tensor("output");
    if (!mh) mh = main.tensor("token_embd.weight");
    if (!mh) mh = main.tensor("token_embd");
    if (mh && !mh->shape.empty() && mh->shape[0] > 0) {
      w.kv_u32("vx.drafter.n_embd", static_cast<uint32_t>(mh->shape[0]));
      w.kv_u32("vx.drafter.vocab", static_cast<uint32_t>(mh->n_elems / mh->shape[0]));
    }
    const std::string ttag = model_tok_tag(main);
    if (!ttag.empty()) w.kv_str("vx.drafter.tok_tag", ttag);
    if (const auto* ma = main.kv("general.architecture"); ma && ma->type == gguf::ValueType::STRING && !ma->s.empty()) {
      w.kv_str("vx.drafter.model_arch", ma->s);
    }
  }
  struct Job {
    const Map* m;
    const SrcTensor* s;
    std::vector<size_t> outs;  // writer indices
  };
  std::vector<Job> jobs;
  int64_t ix_heads_dim = 0;
  for (const auto& m : kMap) {
    const auto it = by.find(m.src);
    if (it == by.end()) fail("drafter: source tensor {} missing from the manifests", m.src);
    const SrcTensor& s = it->second;
    Job j{&m, &s, {}};
    const auto& sh = s.shape;
    switch (m.kind) {
      case Kind::Norm:
        if (sh.size() != 1) fail("drafter: {} expected 1D shape, got {}D", s.name, sh.size());
        j.outs.push_back(w.tensors().size());
        w.tensor(m.dst, kF32, {static_cast<uint64_t>(sh.back())});
        break;
      case Kind::Hc:
      case Kind::Bf16:
        if (sh.empty() || sh.size() > 2) fail("drafter: {} expected 1D/2D shape, got {}D", s.name, sh.size());
        j.outs.push_back(w.tensors().size());
        w.tensor(m.dst, kBF16, {static_cast<uint64_t>(sh.back()), static_cast<uint64_t>(sh.size() > 1 ? sh[0] : 1)});
        break;
      case Kind::Dense:
        if (sh.size() != 2) fail("drafter: {} expected 2D shape, got {}D", s.name, sh.size());
        j.outs.push_back(w.tensors().size());
        w.tensor(m.dst, r.dense, {static_cast<uint64_t>(sh[1]), static_cast<uint64_t>(sh[0])});
        break;
      case Kind::IndexerQK: {  // rows: ix_heads * ix_dim of q, then ix_dim of k (k = the last 128 rows)
        const int64_t kdim = 128;
        if (sh.size() != 2 || sh[0] <= kdim)
          fail("drafter: {} expected 2D shape with rows > {}, got {}D", s.name, kdim, sh.size());
        ix_heads_dim = sh[0] - kdim;
        j.outs.push_back(w.tensors().size());
        w.tensor("mtp.ix_q", r.dense, {static_cast<uint64_t>(sh[1]), static_cast<uint64_t>(ix_heads_dim)});
        j.outs.push_back(w.tensors().size());
        w.tensor("mtp.ix_k", r.dense, {static_cast<uint64_t>(sh[1]), static_cast<uint64_t>(kdim)});
        break;
      }
      case Kind::Experts:
        if (sh.size() != 3) fail("drafter: {} expected 3D shape, got {}D", s.name, sh.size());
        if (std::string(m.dst) == "mtp.exp_gate_up") {  // [E, 2F, H] -> gate [H, F, E], up [H, F, E]
          if (sh[1] % 2 != 0) fail("drafter: {} expected even 2*d_ff dim, got {}", s.name, sh[1]);
          const uint64_t E = static_cast<uint64_t>(sh[0]), F2 = static_cast<uint64_t>(sh[1]), H = static_cast<uint64_t>(sh[2]);
          j.outs.push_back(w.tensors().size());
          w.tensor("mtp.exp_gate", r.experts, {H, F2 / 2, E});
          j.outs.push_back(w.tensors().size());
          w.tensor("mtp.exp_up", r.experts, {H, F2 / 2, E});
        } else {  // [E, H, F] -> [F, H, E]
          j.outs.push_back(w.tensors().size());
          w.tensor("mtp.exp_down", r.experts, {static_cast<uint64_t>(sh[2]), static_cast<uint64_t>(sh[1]), static_cast<uint64_t>(sh[0])});
        }
        break;
    }
    jobs.push_back(std::move(j));
  }
  const gguf::TensorInfo* ht = r.head ? main_head(main) : nullptr;
  size_t head_out = 0;
  if (ht) {
    if (ht->shape.empty() || ht->shape[0] == 0) fail("drafter: invalid draft_head shape");
    head_out = w.tensors().size();
    w.tensor("draft_head", r.head, {ht->shape[0], ht->n_elems / ht->shape[0]});
  }
  fs::create_directories(out.parent_path().empty() ? fs::path(".") : out.parent_path());
  fs::path tmp = out;
  tmp += ".part";
  struct PartGuard {
    fs::path p;
    bool keep = false;
    ~PartGuard() {
      if (!keep) {
        std::error_code ec;
        fs::remove(p, ec);
      }
    }
  } part_guard{tmp, false};
  std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
  if (!f) fail("drafter: cannot write {}", platform::path_to_utf8(tmp));
  w.write_header(f);

  // matrix rows -> one quantized buffer, in parallel; returns the round-trip error of a few sampled rows
  auto quant_rows = [&](const std::vector<float>& x, int64_t rows, int64_t cols, uint32_t type, std::vector<uint8_t>& o) {
    const auto rb_opt = ggml_tensor_bytes(type, static_cast<uint64_t>(cols));
    if (!rb_opt)
      fail("drafter: unsupported tensor row layout (type={}, cols={})", ggml_type_name(type), cols);
    const uint64_t rb = *rb_opt;
    o.assign(static_cast<size_t>(rb * rows), 0);
    pool.parallel_for(rows, [&](int64_t b, int64_t e, int) {
      for (int64_t i = b; i < e; ++i) quantize_row(type, x.data() + i * cols, o.data() + rb * i, cols);
    });
    double err = 0;
    std::vector<float> y(static_cast<size_t>(cols));
    for (int64_t i = 0; i < rows; i += std::max<int64_t>(1, rows / 16)) {
      quant::dequant_row(type, o.data() + rb * i, y.data(), cols);
      err = std::max(err, rel_err(x.data() + i * cols, y.data(), cols));
    }
    return err;
  };
  auto to_f32 = [&](const std::vector<uint16_t>& b) {
    std::vector<float> x(b.size());
    pool.parallel_for(static_cast<int64_t>(b.size()), [&](int64_t s, int64_t e, int) {
      for (int64_t i = s; i < e; ++i) x[static_cast<size_t>(i)] = quant::bf16_to_f32(b[static_cast<size_t>(i)]);
    });
    return x;
  };
  std::map<std::string, int> file_ref_cnt;
  for (const auto& s : src) {
    const std::string rb = !s.file.empty() ? s.file : (s.name + ".bin");
    ++file_ref_cnt[rb];
  }
  for (const auto& j : jobs) {
    uint64_t n = 1;
    for (auto e : j.s->shape) n *= static_cast<uint64_t>(e);
    const std::string rel_bin = !j.s->file.empty() ? j.s->file : (j.s->name + ".bin");
    const auto raw = read_bf16_slice(dir, *j.s, n, file_ref_cnt[rel_bin] > 1);
    const auto& sh = j.s->shape;
    std::vector<uint8_t> o;
    switch (j.m->kind) {
      case Kind::Norm: {
        o.resize(n * 4);
        for (uint64_t i = 0; i < n; ++i) {
          const float v = 1.f + quant::bf16_to_f32(raw[i]);
          std::memcpy(o.data() + 4 * i, &v, 4);
        }
        w.write_data(f, j.outs[0], o);
        break;
      }
      case Kind::Hc:
      case Kind::Bf16:
        o.resize(n * 2);
        std::memcpy(o.data(), raw.data(), n * 2);
        w.write_data(f, j.outs[0], o);
        break;
      case Kind::Dense: {
        const auto x = to_f32(raw);
        rep.max_rel_err_dense = std::max(rep.max_rel_err_dense, quant_rows(x, sh[0], sh[1], r.dense, o));
        w.write_data(f, j.outs[0], o);
        break;
      }
      case Kind::IndexerQK: {
        const auto x = to_f32(raw);
        std::vector<float> xq(x.begin(), x.begin() + ix_heads_dim * sh[1]), xk(x.begin() + ix_heads_dim * sh[1], x.end());
        rep.max_rel_err_dense = std::max(rep.max_rel_err_dense, quant_rows(xq, ix_heads_dim, sh[1], r.dense, o));
        w.write_data(f, j.outs[0], o);
        rep.max_rel_err_dense = std::max(rep.max_rel_err_dense, quant_rows(xk, sh[0] - ix_heads_dim, sh[1], r.dense, o));
        w.write_data(f, j.outs[1], o);
        break;
      }
      case Kind::Experts: {
        const auto x = to_f32(raw);
        const int64_t E = sh[0], R = sh[1], C = sh[2];
        if (j.outs.size() == 2) {  // gate_up: rows [0, F) gate, [F, 2F) up of every expert
          const int64_t F = R / 2;
          std::vector<float> xg(static_cast<size_t>(E * F * C)), xu(xg.size());
          pool.parallel_for(E, [&](int64_t b, int64_t e2, int) {
            for (int64_t ex = b; ex < e2; ++ex) {
              std::memcpy(&xg[static_cast<size_t>(ex * F * C)], &x[static_cast<size_t>(ex * R * C)], sizeof(float) * F * C);
              std::memcpy(&xu[static_cast<size_t>(ex * F * C)], &x[static_cast<size_t>((ex * R + F) * C)], sizeof(float) * F * C);
            }
          });
          rep.max_rel_err_experts = std::max(rep.max_rel_err_experts, quant_rows(xg, E * F, C, r.experts, o));
          w.write_data(f, j.outs[0], o);
          rep.max_rel_err_experts = std::max(rep.max_rel_err_experts, quant_rows(xu, E * F, C, r.experts, o));
          w.write_data(f, j.outs[1], o);
        } else {
          rep.max_rel_err_experts = std::max(rep.max_rel_err_experts, quant_rows(x, E * R, C, r.experts, o));
          w.write_data(f, j.outs[0], o);
        }
        break;
      }
    }
  }
  if (ht) {  // the draft head from the main head's exact values
    const int64_t cols = static_cast<int64_t>(ht->shape[0]), rows = static_cast<int64_t>(ht->n_elems) / cols;
    const auto srb_opt = ggml_tensor_bytes(ht->type, static_cast<uint64_t>(cols));
    const auto drb_opt = ggml_tensor_bytes(r.head, static_cast<uint64_t>(cols));
    if (!srb_opt || !drb_opt)
      fail("drafter: unsupported draft_head row layout (src={}, dst={}, cols={})",
           ggml_type_name(ht->type), ggml_type_name(r.head), cols);
    const uint64_t srb = *srb_opt;
    const uint64_t drb = *drb_opt;
    std::vector<uint8_t> o(static_cast<size_t>(drb * rows));
    const uint8_t* base = main.tensor_data(*ht);
    std::vector<double> errs(static_cast<size_t>(pool.size()), 0.0);
    pool.parallel_for(rows, [&](int64_t b, int64_t e, int wk) {
      std::vector<float> x(static_cast<size_t>(cols)), y(static_cast<size_t>(cols));
      for (int64_t i = b; i < e; ++i) {
        quant::dequant_row(ht->type, base + srb * i, x.data(), cols);
        quantize_row(r.head, x.data(), o.data() + drb * i, cols);
        if (i % 4096 == 0) {
          quant::dequant_row(r.head, o.data() + drb * i, y.data(), cols);
          errs[static_cast<size_t>(wk)] = std::max(errs[static_cast<size_t>(wk)], rel_err(x.data(), y.data(), cols));
        }
      }
    });
    for (double e : errs) rep.max_rel_err_head = std::max(rep.max_rel_err_head, e);
    w.write_data(f, head_out, o);
  }
  f.close();
  if (!f) fail("drafter: write of {} failed", platform::path_to_utf8(tmp));
  fs::rename(tmp, out);
  part_guard.keep = true;
  rep.bytes = w.total();
  rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return rep;
}

namespace {

bool has_tensor_rank(const gguf::ModelFiles& mf, const std::string& name, size_t min_rank, size_t max_rank) {
  const auto* t = mf.tensor(name);
  if (!t) return false;
  return t->shape.size() >= min_rank && t->shape.size() <= max_rank && t->n_elems > 0;
}

bool has_row1_gate(const gguf::TensorInfo* t) {
  if (!t || t->n_elems == 0) return false;
  return t->shape.size() == 1 || (t->shape.size() == 2 && t->shape[1] == 1);
}

bool has_raw_duplicate_alias(const gguf::ModelFiles& mf, const std::string& base) {
  return mf.tensor(base + ".weight") != nullptr && mf.tensor(base) != nullptr;
}

bool has_raw_tensor_rank(const gguf::ModelFiles& mf, const std::string& base, size_t min_rank, size_t max_rank) {
  const auto* tw = mf.tensor(base + ".weight");
  const auto* tb = mf.tensor(base);
  if (tw && tb) return false;  // duplicate alias is ambiguous / invalid
  const auto* t = tw ? tw : tb;
  if (!t) return false;
  return t->shape.size() >= min_rank && t->shape.size() <= max_rank && t->n_elems > 0;
}

const gguf::TensorInfo* find_raw_tensor(const gguf::ModelFiles& mf, const std::string& base) {
  const auto* tw = mf.tensor(base + ".weight");
  const auto* tb = mf.tensor(base);
  if (tw && tb) return nullptr;
  return tw ? tw : tb;
}

bool is_exact_gguf_int_type(gguf::ValueType t) {
  return t == gguf::ValueType::U8 || t == gguf::ValueType::I8 ||
         t == gguf::ValueType::U16 || t == gguf::ValueType::I16 ||
         t == gguf::ValueType::U32 || t == gguf::ValueType::I32 ||
         t == gguf::ValueType::U64 || t == gguf::ValueType::I64;
}

void validate_drafter_metadata_structure(const gguf::ModelFiles& dmf, const std::string& drafter_path,
                                         bool check_raw_arch_meta = false, int mtp_layer = -1,
                                         bool is_embedded = false, const std::string& fallback_arch = "") {
  if (const auto* dh = dmf.kv("vx.drafter.n_embd")) {
    if (!is_exact_gguf_int_type(dh->type) || dh->as_int() <= 0)
      fail("drafter: {} vx.drafter.n_embd must be a positive integer", drafter_path);
  }
  if (const auto* dv = dmf.kv("vx.drafter.vocab")) {
    if (!is_exact_gguf_int_type(dv->type) || dv->as_int() <= 0)
      fail("drafter: {} vx.drafter.vocab must be a positive integer", drafter_path);
  }
  if (const auto* dt = dmf.kv("vx.drafter.tok_tag")) {
    if (dt->type != gguf::ValueType::STRING || dt->s.empty())
      fail("drafter: {} vx.drafter.tok_tag must be a non-empty string", drafter_path);
  }
  const auto* da_vxd = dmf.kv("vx.drafter.model_arch");
  if (da_vxd && (da_vxd->type != gguf::ValueType::STRING || da_vxd->s.empty()))
    fail("drafter: {} vx.drafter.model_arch must be a non-empty string", drafter_path);
  const auto* da_gen = dmf.kv("general.architecture");
  if (da_gen && (da_gen->type != gguf::ValueType::STRING || da_gen->s.empty()))
    fail("drafter: {} general.architecture must be a non-empty string", drafter_path);
  if (da_vxd && da_gen && da_vxd->s != da_gen->s)
    fail("drafter: {} conflicting architectures vx.drafter.model_arch='{}' vs general.architecture='{}'",
         drafter_path, da_vxd->s, da_gen->s);
  const std::string eff_arch = da_gen ? da_gen->s : fallback_arch;
  if (check_raw_arch_meta && !eff_arch.empty()) {
    const std::string& arch_s = eff_arch;
    if (const auto* hc_lr_kv = dmf.kv(arch_s + ".hyper_connection.low_rank")) {
      if (!is_exact_gguf_int_type(hc_lr_kv->type))
        fail("drafter: {} {}.hyper_connection.low_rank must be an integer", drafter_path, arch_s);
      const int64_t decl_lr = hc_lr_kv->as_int();
      if (decl_lr < 1 || decl_lr > 16384)
        fail("drafter: {} {}.hyper_connection.low_rank ({}) out of valid range [1..16384]",
             drafter_path, arch_s, decl_lr);
    }
    if (const auto* hc_cnt_kv = dmf.kv(arch_s + ".hyper_connection.count")) {
      if (!is_exact_gguf_int_type(hc_cnt_kv->type))
        fail("drafter: {} {}.hyper_connection.count must be an integer", drafter_path, arch_s);
      const int64_t decl_hc = hc_cnt_kv->as_int();
      if (decl_hc < 1 || decl_hc > 16)
        fail("drafter: {} {}.hyper_connection.count ({}) out of valid range [1..16]",
             drafter_path, arch_s, decl_hc);
    }
    const auto* cr_kv = dmf.kv(arch_s + ".attention.compress_ratios");
    if (!cr_kv) cr_kv = dmf.kv(arch_s + ".attention.compress_ratio");
    if (cr_kv) {
      if (is_exact_gguf_int_type(cr_kv->type)) {
        const int64_t raw = cr_kv->as_int();
        if (raw < 0 || raw > 64)
          fail("drafter: {} invalid attention.compress_ratios scalar {}", drafter_path, raw);
      } else if (cr_kv->type == gguf::ValueType::ARRAY) {
        if (!is_exact_gguf_int_type(cr_kv->elem) || cr_kv->ints.size() != cr_kv->count || cr_kv->ints.empty())
          fail("drafter: {} attention.compress_ratios must be a non-empty integer array", drafter_path);
        if (!is_embedded && mtp_layer >= 0) {
          int64_t raw = 0;
          if (static_cast<size_t>(mtp_layer) < cr_kv->ints.size()) {
            raw = cr_kv->ints[static_cast<size_t>(mtp_layer)];
          } else if (cr_kv->ints.size() == 1) {
            raw = cr_kv->ints[0];
          } else {
            fail("drafter: {} MTP layer {} exceeds attention.compress_ratios array length {}",
                 drafter_path, mtp_layer, cr_kv->ints.size());
          }
          if (raw < 0 || raw > 64)
            fail("drafter: {} invalid attention.compress_ratios element {}", drafter_path, raw);
        } else {
          for (int64_t raw : cr_kv->ints) {
            if (raw < 0 || raw > 64)
              fail("drafter: {} invalid attention.compress_ratios element {}", drafter_path, raw);
          }
        }
      } else {
        fail("drafter: {} attention.compress_ratios must be an integer scalar or array", drafter_path);
      }
    }
  }
}

bool has_mandatory_vxd_tensors(const gguf::ModelFiles& mf) {
  static const char* const kVec1D[] = {
      "mtp.norm_emb", "mtp.norm_hid",
      "mtp.hc_mix.norm", "mtp.hc_attn.norm", "mtp.hc_ffn.norm",
      "mtp.attn_q_norm", "mtp.attn_k_norm", "mtp.ix_q_norm", "mtp.ix_k_norm",
  };
  static const char* const kMat2D[] = {
      "mtp.fc_e", "mtp.fc_h",
      "mtp.hc_mix.down", "mtp.hc_mix.up",
      "mtp.hc_attn.down", "mtp.hc_attn.up", "mtp.hc_attn.inject",
      "mtp.hc_ffn.down", "mtp.hc_ffn.up", "mtp.hc_ffn.inject",
      "mtp.attn_q", "mtp.attn_k", "mtp.attn_v", "mtp.attn_o",
      "mtp.ix_q", "mtp.ix_k",
      "mtp.router", "mtp.shexp_gate", "mtp.shexp_up", "mtp.shexp_down",
  };
  static const char* const kExp3D[] = {
      "mtp.exp_gate", "mtp.exp_up", "mtp.exp_down",
  };
  for (const char* name : kVec1D) {
    if (!has_tensor_rank(mf, name, 1, 1)) return false;
  }
  for (const char* name : kMat2D) {
    if (!has_tensor_rank(mf, name, 2, 2)) return false;
  }
  if (!has_row1_gate(mf.tensor("mtp.shexp_gate_inp"))) return false;
  for (const char* name : kExp3D) {
    if (!has_tensor_rank(mf, name, 3, 3)) return false;
  }
  if (has_raw_duplicate_alias(mf, "draft_head")) return false;
  if (const auto* dh = find_raw_tensor(mf, "draft_head")) {
    if (dh->shape.size() != 2 || dh->n_elems == 0) return false;
  }
  return true;
}

bool has_mandatory_raw_mtp_tensors(const gguf::ModelFiles& mf, int mtp_layer) {
  if (mtp_layer < 0) return false;
  const std::string p = "blk." + std::to_string(mtp_layer) + ".";
  // Reject any duplicate foo / foo.weight alias inside blk.<mtp_layer>.* or global head roles.
  {
    std::set<std::string> seen_base;
    for (const auto* ti : mf.tensors()) {
      if (!ti) continue;
      if (ti->name.rfind(p, 0) != 0) continue;
      std::string base = ti->name;
      if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) base.resize(base.size() - 7);
      if (!seen_base.insert(base).second) return false;
    }
  }
  static const char* const kVec1D[] = {
      "nextn.enorm", "nextn.hnorm",
      "nextn.hc_head_norm", "hc_attn_norm", "hc_ffn_norm",
      "attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm",
  };
  static const char* const kMat2D[] = {
      "nextn.eh_proj",
      "nextn.hc_head_down", "nextn.hc_head_up",
      "hc_attn_up", "hc_ffn_up",
      "attn_q", "attn_k", "attn_v", "attn_output",
      "indexer.q_proj", "indexer.k_proj",
      "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
  };
  static const char* const kExp3D[] = {
      "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
  };
  for (const char* r : kVec1D) {
    if (!has_raw_tensor_rank(mf, p + r, 1, 1)) return false;
  }
  for (const char* r : kMat2D) {
    if (!has_raw_tensor_rank(mf, p + r, 2, 2)) return false;
  }
  if (!has_row1_gate(find_raw_tensor(mf, p + "ffn_gate_inp_shexp"))) return false;
  for (const char* r : kExp3D) {
    if (!has_raw_tensor_rank(mf, p + r, 3, 3)) return false;
  }
  // Exact same merged-vs-split precedence as load_drafter(): reject duplicate optional aliases explicitly.
  if (has_raw_duplicate_alias(mf, p + "hc_attn_down_inject") ||
      has_raw_duplicate_alias(mf, p + "hc_ffn_down_inject") ||
      has_raw_duplicate_alias(mf, "draft_head") ||
      has_raw_duplicate_alias(mf, "output") ||
      has_raw_duplicate_alias(mf, "token_embd")) {
    return false;
  }
  const auto* t_am = find_raw_tensor(mf, p + "hc_attn_down_inject");
  const bool attn_hc_ok = t_am ? (t_am->shape.size() == 2 && t_am->n_elems > 0)
                               : (has_raw_tensor_rank(mf, p + "hc_attn_down", 2, 2) &&
                                  has_raw_tensor_rank(mf, p + "hc_attn_inject", 2, 2));
  const auto* t_fm = find_raw_tensor(mf, p + "hc_ffn_down_inject");
  const bool ffn_hc_ok = t_fm ? (t_fm->shape.size() == 2 && t_fm->n_elems > 0)
                              : (has_raw_tensor_rank(mf, p + "hc_ffn_down", 2, 2) &&
                                 has_raw_tensor_rank(mf, p + "hc_ffn_inject", 2, 2));
  if (!attn_hc_ok || !ffn_hc_ok) return false;
  if (const auto* dh = find_raw_tensor(mf, "draft_head")) {
    if (dh->shape.size() != 2 || dh->n_elems == 0) return false;
  }
  if (const auto* oh = find_raw_tensor(mf, "output")) {
    if (oh->shape.size() != 2 || oh->n_elems == 0) return false;
  }
  return true;
}

std::string vxd_content_fingerprint(const gguf::ModelFiles& src, const gguf::ModelFiles* main_head_src) {
  uint64_t h = 0xCBF29CE484222325ull;
  auto mix_tensor = [&](const gguf::ModelFiles& mf, const gguf::TensorInfo* ti) {
    if (!ti) return;
    h = hash64(h, ti->name.data(), ti->name.size());
    h = hash64(h, &ti->type, sizeof(ti->type));
    h = hash64(h, &ti->nbytes, sizeof(ti->nbytes));
    for (uint64_t d : ti->shape) h = hash64(h, &d, sizeof(d));
    const uint8_t* p = mf.tensor_data(*ti);
    if (!p || ti->nbytes == 0) return;
    h = hash64(h, p, static_cast<size_t>(ti->nbytes));
  };
  std::vector<const gguf::TensorInfo*> sorted_ts;
  sorted_ts.reserve(src.tensors().size());
  for (const auto* ti : src.tensors()) {
    if (ti) sorted_ts.push_back(ti);
  }
  std::sort(sorted_ts.begin(), sorted_ts.end(),
            [](const gguf::TensorInfo* a, const gguf::TensorInfo* b) { return a->name < b->name; });
  for (const auto* ti : sorted_ts) mix_tensor(src, ti);
  const auto own_head = resolve_drafter_head_tensor(src, /*is_vxd=*/true, nullptr);
  if (main_head_src && !own_head.tensor) {
    const auto mh = resolve_main_head_tensor(*main_head_src);
    mix_tensor(*main_head_src, mh.tensor);
  }
  return std::format("vxd:{:016x}", h);
}

}  // namespace

int target_head_vocab(const gguf::ModelFiles& main, int fallback_vocab) {
  const auto mh = resolve_main_head_tensor(main);
  if (mh.tensor && !mh.tensor->shape.empty() && mh.tensor->shape[0] > 0) {
    return static_cast<int>(mh.tensor->n_elems / mh.tensor->shape[0]);
  }
  return fallback_vocab;
}

int find_gguf_mtp_layer(const gguf::ModelFiles& mf, int preferred_layer, int min_layer,
                        const DrafterTargetSpec* target, bool is_embedded) {
  const int eff_min = std::max(0, min_layer);
  std::string fallback_arch;
  if (target) {
    fallback_arch = target->arch;
    if (fallback_arch.empty() && target->main) {
      if (const auto* ma = target->main->kv("general.architecture");
          ma && ma->type == gguf::ValueType::STRING && !ma->s.empty()) {
        fallback_arch = ma->s;
      }
    }
  }
  const std::string label = is_embedded ? "@embedded" : "<gguf-mtp>";
  auto block_ok = [&](int idx) -> bool {
    if (idx < eff_min || !has_mandatory_raw_mtp_tensors(mf, idx)) return false;
    if (!target) return true;
    try {
      validate_drafter_metadata_structure(mf, label, /*check_raw_arch_meta=*/true, idx, is_embedded, fallback_arch);
      if (!is_embedded) check_raw_drafter_target_compat(mf, label, idx, *target);
      check_drafter_tensor_shapes(mf, label, idx, *target);
      return true;
    } catch (...) {
      return false;
    }
  };
  if (preferred_layer >= eff_min && block_ok(preferred_layer)) return preferred_layer;
  std::vector<int> cand_layers;
  for (const auto* t : mf.tensors()) {
    if (!t || t->name.rfind("blk.", 0) != 0) continue;
    const size_t dot = t->name.find('.', 4);
    if (dot == std::string::npos) continue;
    const std::string_view rest(t->name.data() + dot + 1, t->name.size() - dot - 1);
    if (rest == "nextn.eh_proj.weight" || rest == "nextn.eh_proj") {
      try {
        const int idx = std::stoi(t->name.substr(4, dot - 4));
        if (idx >= eff_min && idx != preferred_layer) cand_layers.push_back(idx);
      } catch (...) {
      }
    }
  }
  std::sort(cand_layers.begin(), cand_layers.end());
  cand_layers.erase(std::unique(cand_layers.begin(), cand_layers.end()), cand_layers.end());
  for (int idx : cand_layers) {
    if (block_ok(idx)) return idx;
  }
  return -1;
}

std::string resolve_unique_gguf_tensor_name(const gguf::ModelFiles& mf, const std::string& base,
                                            const std::string& context_path) {
  const bool has_w = mf.tensor(base + ".weight") != nullptr;
  const bool has_b = mf.tensor(base) != nullptr;
  if (has_w && has_b) {
    if (context_path.empty()) fail("drafter: duplicate tensor aliases '{}' and '{}.weight'", base, base);
    fail("drafter: {} has duplicate tensor aliases '{}' and '{}.weight'", context_path, base, base);
  }
  if (has_w) return base + ".weight";
  if (has_b) return base;
  return {};
}

ResolvedDrafterHead resolve_main_head_tensor(const gguf::ModelFiles& main) {
  ResolvedDrafterHead first{};
  for (const char* base : {"output", "token_embd"}) {
    const std::string n = resolve_unique_gguf_tensor_name(main, base);
    if (!n.empty() && !first.tensor) first = {&main, main.tensor(n), n};
  }
  return first;
}

ResolvedDrafterHead resolve_drafter_head_tensor(const gguf::ModelFiles& src, bool is_vxd,
                                                const gguf::ModelFiles* fallback_main) {
  if (is_vxd) {
    const std::string n = resolve_unique_gguf_tensor_name(src, "draft_head");
    if (!n.empty()) return {&src, src.tensor(n), n};
  } else {
    ResolvedDrafterHead first{};
    for (const char* base : {"draft_head", "output"}) {
      const std::string n = resolve_unique_gguf_tensor_name(src, base);
      if (!n.empty() && !first.tensor) first = {&src, src.tensor(n), n};
    }
    if (first.tensor) return first;
  }
  if (fallback_main) return resolve_main_head_tensor(*fallback_main);
  return {};
}

std::string gguf_drafter_content_fingerprint(const gguf::ModelFiles& src, int mtp_layer, bool is_embedded,
                                             const gguf::ModelFiles* main_head_src) {
  uint64_t h = 0xCBF29CE484222325ull;
  auto mix_tensor = [&](const gguf::ModelFiles& mf, const gguf::TensorInfo* ti) {
    if (!ti) return;
    h = hash64(h, ti->name.data(), ti->name.size());
    h = hash64(h, &ti->type, sizeof(ti->type));
    h = hash64(h, &ti->nbytes, sizeof(ti->nbytes));
    for (uint64_t d : ti->shape) h = hash64(h, &d, sizeof(d));
    const uint8_t* p = mf.tensor_data(*ti);
    if (!p || ti->nbytes == 0) return;
    h = hash64(h, p, static_cast<size_t>(ti->nbytes));
  };
  const std::string gpref = "blk." + std::to_string(mtp_layer) + ".";
  std::vector<const gguf::TensorInfo*> sorted_ts;
  sorted_ts.reserve(src.tensors().size());
  std::set<std::string> seen_base;
  for (const auto* ti : src.tensors()) {
    if (!ti) continue;
    if (is_embedded && ti->name.rfind(gpref, 0) != 0) continue;
    std::string base = ti->name;
    if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) base.resize(base.size() - 7);
    if (!seen_base.insert(base).second) {
      fail("drafter: duplicate tensor aliases '{}' and '{}.weight'", base, base);
    }
    sorted_ts.push_back(ti);
  }
  std::sort(sorted_ts.begin(), sorted_ts.end(),
            [](const gguf::TensorInfo* a, const gguf::TensorInfo* b) { return a->name < b->name; });
  for (const auto* ti : sorted_ts) mix_tensor(src, ti);
  const auto own_head = resolve_drafter_head_tensor(src, /*is_vxd=*/false, nullptr);
  const gguf::TensorInfo* mixed_own_head = nullptr;
  if (is_embedded && own_head.tensor && own_head.name.rfind(gpref, 0) != 0) {
    mix_tensor(src, own_head.tensor);
    mixed_own_head = own_head.tensor;
  }
  if (main_head_src) {
    const auto mh = resolve_main_head_tensor(*main_head_src);
    if (mh.tensor && !(main_head_src == &src && mh.tensor == mixed_own_head)) {
      mix_tensor(*main_head_src, mh.tensor);
    }
  }
  return std::format("{}:{:016x}", is_embedded ? "emb" : "gguf", h);
}

bool is_vxd_drafter(const gguf::ModelFiles& mf) {
  const auto* fmt = mf.kv("vx.drafter.format");
  if (!fmt || fmt->type == gguf::ValueType::BOOL || !fmt->is_int() || fmt->as_int() != kDrafterFormat) {
    return false;
  }
  return has_mandatory_vxd_tensors(mf);
}

bool has_usable_embedded_mtp(const gguf::ModelFiles& mf, int body_layers,
                             int expected_ix_ratio, int bound_nextn_ratio,
                             const DrafterTargetSpec* target) {
  const int min_l = std::max(0, body_layers);
  const int mtp_l = find_gguf_mtp_layer(mf, min_l, min_l, target, /*is_embedded=*/true);
  if (mtp_l < 0) return false;
  try {
    check_drafter_matches_model(mf, mf, "@embedded", mtp_l);
  } catch (...) {
    return false;
  }
  int body_r = expected_ix_ratio;
  const gguf::Value* cr_kv = nullptr;
  if (const auto* da_gen = mf.kv("general.architecture");
      da_gen && da_gen->type == gguf::ValueType::STRING && !da_gen->s.empty()) {
    cr_kv = mf.kv(da_gen->s + ".attention.compress_ratios");
    if (!cr_kv) cr_kv = mf.kv(da_gen->s + ".attention.compress_ratio");
  }
  if (body_r <= 0) {
    if (cr_kv && cr_kv->type == gguf::ValueType::ARRAY) {
      const size_t body_n = std::min(static_cast<size_t>(min_l), cr_kv->ints.size());
      for (size_t i = 0; i < body_n; ++i) {
        if (cr_kv->ints[i] > 0) {
          body_r = static_cast<int>(cr_kv->ints[i]);
          break;
        }
      }
    }
    if (body_r <= 0) body_r = 4;
  }
  if (bound_nextn_ratio >= 0 && bound_nextn_ratio > 0 && bound_nextn_ratio != body_r) {
    return false;
  }
  if (cr_kv) {
    if (cr_kv->type == gguf::ValueType::ARRAY) {
      const size_t body_n = std::min(static_cast<size_t>(min_l), cr_kv->ints.size());
      int nextn_r = 0;
      for (size_t i = body_n; i < cr_kv->ints.size(); ++i) {
        const int r = static_cast<int>(cr_kv->ints[i]);
        if (r > 0) {
          if (nextn_r > 0 && r != nextn_r) return false;
          nextn_r = r;
        }
      }
      if (nextn_r > 0 && nextn_r != body_r) return false;
    } else if (is_exact_gguf_int_type(cr_kv->type)) {
      const int nextn_r = static_cast<int>(cr_kv->as_int());
      if (nextn_r > 0 && nextn_r != body_r) return false;
    }
  }
  return true;
}

void check_raw_drafter_target_compat(const gguf::ModelFiles& dmf, const std::string& drafter_path,
                                     int mtp_layer, const DrafterTargetSpec& target) {
  std::string main_arch_s = target.arch;
  if (main_arch_s.empty() && target.main) {
    if (const auto* ma = target.main->kv("general.architecture");
        ma && ma->type == gguf::ValueType::STRING && !ma->s.empty()) {
      main_arch_s = ma->s;
    }
  }
  std::string arch_s;
  if (const auto* arch_kv = dmf.kv("general.architecture")) {
    if (arch_kv->type != gguf::ValueType::STRING || arch_kv->s.empty())
      fail("drafter: {} general.architecture must be a non-empty string", drafter_path);
    if (!main_arch_s.empty() && arch_kv->s != main_arch_s)
      fail("drafter: {} general.architecture '{}' mismatches target model architecture '{}'",
           drafter_path, arch_kv->s, main_arch_s);
    arch_s = arch_kv->s;
  } else {
    arch_s = main_arch_s;
  }
  if (arch_s.empty()) return;
  if (const auto* hc_lr_kv = dmf.kv(arch_s + ".hyper_connection.low_rank")) {
    if (!is_exact_gguf_int_type(hc_lr_kv->type))
      fail("drafter: {} {}.hyper_connection.low_rank must be an integer", drafter_path, arch_s);
    const int64_t decl_lr = hc_lr_kv->as_int();
    if (decl_lr < 1 || decl_lr > 16384 || (target.hc_low_rank > 0 && decl_lr != target.hc_low_rank))
      fail("drafter: {} {}.hyper_connection.low_rank ({}) mismatches target hc_low_rank ({})",
           drafter_path, arch_s, decl_lr, target.hc_low_rank);
  }
  if (const auto* hc_cnt_kv = dmf.kv(arch_s + ".hyper_connection.count")) {
    if (!is_exact_gguf_int_type(hc_cnt_kv->type))
      fail("drafter: {} {}.hyper_connection.count must be an integer", drafter_path, arch_s);
    const int64_t decl_hc = hc_cnt_kv->as_int();
    if (decl_hc < 1 || decl_hc > 16 || (target.hc_count > 0 && decl_hc != target.hc_count))
      fail("drafter: {} {}.hyper_connection.count ({}) mismatches target hc_count ({})",
           drafter_path, arch_s, decl_hc, target.hc_count);
  }
  const auto* cr_kv = dmf.kv(arch_s + ".attention.compress_ratios");
  if (!cr_kv) cr_kv = dmf.kv(arch_s + ".attention.compress_ratio");
  if (cr_kv) {
    int mr = 0;
    if (is_exact_gguf_int_type(cr_kv->type)) {
      const int64_t raw = cr_kv->as_int();
      if (raw < 0 || raw > 64)
        fail("drafter: {} invalid attention.compress_ratios scalar {}", drafter_path, raw);
      mr = static_cast<int>(raw);
    } else if (cr_kv->type == gguf::ValueType::ARRAY) {
      if (!is_exact_gguf_int_type(cr_kv->elem) || cr_kv->ints.size() != cr_kv->count || cr_kv->ints.empty())
        fail("drafter: {} attention.compress_ratios must be a non-empty integer array", drafter_path);
      int64_t raw = 0;
      if (mtp_layer >= 0 && static_cast<size_t>(mtp_layer) < cr_kv->ints.size()) {
        raw = cr_kv->ints[static_cast<size_t>(mtp_layer)];
      } else if (cr_kv->ints.size() == 1) {
        raw = cr_kv->ints[0];
      } else {
        fail("drafter: {} MTP layer {} exceeds attention.compress_ratios array length {}",
             drafter_path, mtp_layer, cr_kv->ints.size());
      }
      if (raw < 0 || raw > 64)
        fail("drafter: {} invalid attention.compress_ratios element {}", drafter_path, raw);
      mr = static_cast<int>(raw);
    } else {
      fail("drafter: {} attention.compress_ratios must be an integer scalar or array", drafter_path);
    }
    if (target.ix_ratio > 0 && mr > 0 && mr != target.ix_ratio) {
      fail("drafter: {} MTP layer {} attention.compress_ratios ({}) differs from target indexer ratio ({}); unsupported",
           drafter_path, mtp_layer, mr, target.ix_ratio);
    }
  }
}

void check_drafter_tensor_shapes(const gguf::ModelFiles& dmf, const std::string& drafter_path,
                                 int mtp_layer, const DrafterTargetSpec& target) {
  if (target.n_embd <= 0) return;
  const bool is_vxd = (mtp_layer < 0);
  const std::string gpref = is_vxd ? std::string() : ("blk." + std::to_string(mtp_layer) + ".");
  auto dt = [&](const std::string& name) -> const gguf::TensorInfo* {
    const auto* t = dmf.tensor(name);
    if (!t) fail("drafter: {} missing tensor {}", drafter_path, name);
    return t;
  };
  auto gname = [&](const std::string& base) -> std::string {
    const std::string n = resolve_unique_gguf_tensor_name(dmf, base, drafter_path);
    if (!n.empty()) return n;
    fail("drafter: {} missing GGUF MTP tensor {}[.weight]", drafter_path, base);
  };
  auto gname_opt = [&](const std::string& base) -> std::string {
    return resolve_unique_gguf_tensor_name(dmf, base, drafter_path);
  };

  const uint64_t main_h = static_cast<uint64_t>(target.n_embd);
  const std::string n_eh = is_vxd ? std::string() : gname(gpref + "nextn.eh_proj");
  const std::string n_ne = is_vxd ? "mtp.norm_emb" : gname(gpref + "nextn.enorm");
  const std::string n_nh = is_vxd ? "mtp.norm_hid" : gname(gpref + "nextn.hnorm");
  const std::string n_q = is_vxd ? "mtp.attn_q" : gname(gpref + "attn_q");
  const std::string n_k = is_vxd ? "mtp.attn_k" : gname(gpref + "attn_k");
  const std::string n_v = is_vxd ? "mtp.attn_v" : gname(gpref + "attn_v");
  const std::string n_o = is_vxd ? "mtp.attn_o" : gname(gpref + "attn_output");
  const std::string n_qn = is_vxd ? "mtp.attn_q_norm" : gname(gpref + "attn_q_norm");
  const std::string n_kn = is_vxd ? "mtp.attn_k_norm" : gname(gpref + "attn_k_norm");
  const std::string n_ixq = is_vxd ? "mtp.ix_q" : gname(gpref + "indexer.q_proj");
  const std::string n_ixk = is_vxd ? "mtp.ix_k" : gname(gpref + "indexer.k_proj");
  const std::string n_ixqn = is_vxd ? "mtp.ix_q_norm" : gname(gpref + "indexer.q_norm");
  const std::string n_ixkn = is_vxd ? "mtp.ix_k_norm" : gname(gpref + "indexer.k_norm");
  const std::string n_rt = is_vxd ? "mtp.router" : gname(gpref + "ffn_gate_inp");
  const std::string n_shgi = is_vxd ? "mtp.shexp_gate_inp" : gname(gpref + "ffn_gate_inp_shexp");
  const std::string n_shg = is_vxd ? "mtp.shexp_gate" : gname(gpref + "ffn_gate_shexp");
  const std::string n_shu = is_vxd ? "mtp.shexp_up" : gname(gpref + "ffn_up_shexp");
  const std::string n_shd = is_vxd ? "mtp.shexp_down" : gname(gpref + "ffn_down_shexp");
  const std::string n_eg = is_vxd ? "mtp.exp_gate" : gname(gpref + "ffn_gate_exps");
  const std::string n_eu = is_vxd ? "mtp.exp_up" : gname(gpref + "ffn_up_exps");
  const std::string n_ed = is_vxd ? "mtp.exp_down" : gname(gpref + "ffn_down_exps");

  auto check_uploadable_mat = [&](const gguf::TensorInfo* t, const std::string& name, uint64_t cols) {
    if ((cols % 32) != 0 || !ggml_deq32_supported(t->type) || !ggml_tensor_bytes(t->type, cols).has_value())
      fail("drafter: {} {} width {} invalid or unsupported for format {}",
           drafter_path, name, cols, ggml_type_name(t->type));
  };
  auto check_uploadable_vec = [&](const gguf::TensorInfo* t, const std::string& name, uint64_t elems) {
    if (!ggml_deq32_supported(t->type) || !ggml_tensor_bytes(t->type, elems).has_value())
      fail("drafter: {} {} uses unsupported vector format {} (len {})",
           drafter_path, name, ggml_type_name(t->type), elems);
  };

  const auto* d_ne = dt(n_ne);
  if (is_vxd) {
    const auto* d_fce = dt("mtp.fc_e");
    const auto* d_fch = dt("mtp.fc_h");
    if (d_fce->shape.size() != 2 || d_fce->shape[0] != main_h || d_fce->shape[1] != main_h ||
        d_fch->shape.size() != 2 || d_fch->shape[0] != main_h || d_fch->shape[1] != main_h ||
        d_ne->n_elems != main_h)
      fail("drafter: {} n_embd mismatch (drafter fc_e=[{},{}], norm_emb={}; main n_embd={})",
           drafter_path, d_fce->shape.empty() ? 0 : d_fce->shape[0],
           d_fce->shape.size() > 1 ? d_fce->shape[1] : 0, d_ne->n_elems, main_h);
    check_uploadable_mat(d_fce, "mtp.fc_e", main_h);
    check_uploadable_mat(d_fch, "mtp.fc_h", main_h);
  } else {
    const auto* d_eh = dt(n_eh);
    if (d_eh->shape.size() != 2 || d_eh->shape[0] != 2 * main_h || d_eh->shape[1] != main_h ||
        d_ne->n_elems != main_h)
      fail("drafter: {} eh_proj shape [{},{}] / enorm {} mismatches main n_embd={}",
           drafter_path, d_eh->shape.empty() ? 0 : d_eh->shape[0],
           d_eh->shape.size() > 1 ? d_eh->shape[1] : 0, d_ne->n_elems, main_h);
    check_uploadable_mat(d_eh, n_eh, 2 * main_h);
    check_uploadable_mat(d_eh, n_eh, main_h);
  }
  check_uploadable_vec(d_ne, n_ne, main_h);

  if (target.hc_count > 0) {
    const uint64_t hc = static_cast<uint64_t>(target.hc_count);
    const uint64_t want_hch = main_h * hc;
    const auto* d_nh = dt(n_nh);
    const uint64_t d_hc = main_h > 0 ? (d_nh->n_elems / main_h) : 0;
    if (d_nh->n_elems != want_hch)
      fail("drafter: {} hc_count mismatch (drafter norm_hid={} -> hc_count={}; main hc_count={}, HCH={})",
           drafter_path, d_nh->n_elems, d_hc, target.hc_count, want_hch);
    check_uploadable_vec(d_nh, n_nh, want_hch);
    const uint64_t max_lr = static_cast<uint64_t>(std::max({640, target.max_hc_low_rank, target.hc_low_rank}));
    const uint64_t exp_low = (target.hc_low_rank > 0) ? static_cast<uint64_t>(target.hc_low_rank) : 0ull;
    auto check_hc = [&](const std::string& tn_s, const std::string& td_s, const std::string& tu_s,
                        const std::string& ti_s, const std::string& tm_s, bool has_inj) {
      const auto* tn = dt(tn_s);
      const auto* tu = dt(tu_s);
      if (tn->n_elems != want_hch)
        fail("drafter: {} {} has {} elements (expected {})", drafter_path, tn_s, tn->n_elems, want_hch);
      check_uploadable_vec(tn, tn_s, want_hch);
      uint64_t low = 0;
      if (has_inj && !tm_s.empty()) {
        const auto* tm = dt(tm_s);
        const uint64_t tot = (tm->shape.size() == 2 && tm->shape[0] > 0) ? (tm->n_elems / tm->shape[0]) : 0;
        if (tm->shape.size() != 2 || tm->shape[0] != want_hch || tot <= hc)
          fail("drafter: {} {} shape invalid (expected [{}, lr+{}])", drafter_path, tm_s, want_hch, hc);
        check_uploadable_mat(tm, tm_s, want_hch);
        const auto rb = ggml_tensor_bytes(tm->type, want_hch);
        if (!rb || *rb == 0 || tot > tm->nbytes / *rb)
          fail("drafter: {} {} byte span exceeds tensor bytes ({})", drafter_path, tm_s, tm->nbytes);
        low = tot - hc;
      } else {
        const auto* td = dt(td_s);
        low = (td->shape.size() == 2 && td->shape[0] > 0) ? (td->n_elems / td->shape[0]) : 0;
        if (td->shape.size() != 2 || td->shape[0] != want_hch || low == 0 || low > max_lr)
          fail("drafter: {} {} shape invalid (expected [{}, <={}])", drafter_path, td_s, want_hch, max_lr);
        check_uploadable_mat(td, td_s, want_hch);
        if (has_inj) {
          const auto* ti = dt(ti_s);
          if (ti->shape.size() != 2 || ti->shape[0] != want_hch || (ti->n_elems / ti->shape[0]) != hc)
            fail("drafter: {} {} shape invalid (expected [{}, {}])", drafter_path, ti_s, want_hch, hc);
          check_uploadable_mat(ti, ti_s, want_hch);
        }
      }
      if (low == 0 || low > max_lr || (exp_low > 0 && low != exp_low))
        fail("drafter: {} HC low rank {} mismatches expected {}", drafter_path, low, exp_low > 0 ? exp_low : max_lr);
      if (tu->shape.size() != 2 || tu->shape[0] != low || (tu->n_elems / tu->shape[0]) != want_hch)
        fail("drafter: {} {} shape invalid (expected [{}, {}])", drafter_path, tu_s, low, want_hch);
      check_uploadable_mat(tu, tu_s, low);
    };
    if (is_vxd) {
      check_hc("mtp.hc_mix.norm", "mtp.hc_mix.down", "mtp.hc_mix.up", "", "", false);
      check_hc("mtp.hc_attn.norm", "mtp.hc_attn.down", "mtp.hc_attn.up", "mtp.hc_attn.inject", "", true);
      check_hc("mtp.hc_ffn.norm", "mtp.hc_ffn.down", "mtp.hc_ffn.up", "mtp.hc_ffn.inject", "", true);
    } else {
      const std::string n_hcm_n = gname(gpref + "nextn.hc_head_norm");
      const std::string n_hcm_d = gname(gpref + "nextn.hc_head_down");
      const std::string n_hcm_u = gname(gpref + "nextn.hc_head_up");
      const std::string n_hca_n = gname(gpref + "hc_attn_norm");
      const std::string n_hca_u = gname(gpref + "hc_attn_up");
      const std::string n_hca_m = gname_opt(gpref + "hc_attn_down_inject");
      const std::string n_hca_d = n_hca_m.empty() ? gname(gpref + "hc_attn_down") : std::string();
      const std::string n_hca_i = n_hca_m.empty() ? gname(gpref + "hc_attn_inject") : std::string();
      const std::string n_hcf_n = gname(gpref + "hc_ffn_norm");
      const std::string n_hcf_u = gname(gpref + "hc_ffn_up");
      const std::string n_hcf_m = gname_opt(gpref + "hc_ffn_down_inject");
      const std::string n_hcf_d = n_hcf_m.empty() ? gname(gpref + "hc_ffn_down") : std::string();
      const std::string n_hcf_i = n_hcf_m.empty() ? gname(gpref + "hc_ffn_inject") : std::string();
      check_hc(n_hcm_n, n_hcm_d, n_hcm_u, "", "", false);
      check_hc(n_hca_n, n_hca_d, n_hca_u, n_hca_i, n_hca_m, true);
      check_hc(n_hcf_n, n_hcf_d, n_hcf_u, n_hcf_i, n_hcf_m, true);
    }
  }

  auto check_mat = [&](const std::string& name, uint64_t cols, uint64_t rows) {
    const auto* t = dt(name);
    const uint64_t tc = t->shape.empty() ? 0 : t->shape[0];
    const uint64_t tr = tc > 0 ? (t->n_elems / tc) : 0;
    const bool dim_ok = (rows == 1) ? (t->shape.size() == 1 || t->shape.size() == 2) : (t->shape.size() == 2);
    if (!dim_ok || tc != cols || tr != rows)
      fail("drafter: {} {} shape [{}, {}] mismatches expected [{}, {}]", drafter_path, name, tc, tr, cols, rows);
    check_uploadable_mat(t, name, tc);
  };
  auto check_vec = [&](const std::string& name, uint64_t elems) {
    const auto* t = dt(name);
    if (t->n_elems != elems)
      fail("drafter: {} {} length {} mismatches expected {}", drafter_path, name, t->n_elems, elems);
    check_uploadable_vec(t, name, elems);
  };

  if (target.n_head > 0 && target.n_head_kv > 0 && target.head_dim > 0) {
    const uint64_t qq = static_cast<uint64_t>(target.n_head) * static_cast<uint64_t>(target.head_dim);
    const uint64_t kv_dim = static_cast<uint64_t>(target.n_head_kv) * static_cast<uint64_t>(target.head_dim);
    check_mat(n_q, main_h, 2 * qq);
    check_mat(n_k, main_h, kv_dim);
    check_mat(n_v, main_h, kv_dim);
    check_mat(n_o, qq, main_h);
    check_vec(n_qn, static_cast<uint64_t>(target.head_dim));
    check_vec(n_kn, static_cast<uint64_t>(target.head_dim));
  }
  if (target.ix_heads > 0 && target.ix_dim > 0) {
    check_mat(n_ixq, main_h, static_cast<uint64_t>(target.ix_heads) * static_cast<uint64_t>(target.ix_dim));
    check_mat(n_ixk, main_h, static_cast<uint64_t>(target.ix_dim));
    check_vec(n_ixqn, static_cast<uint64_t>(target.ix_dim));
    check_vec(n_ixkn, static_cast<uint64_t>(target.ix_dim));
  }
  if (target.n_expert > 0) {
    const auto* d_rt = dt(n_rt);
    if (d_rt->shape.size() != 2 || d_rt->shape[0] != main_h || d_rt->shape[1] != static_cast<uint64_t>(target.n_expert))
      fail("drafter: {} router shape [{},{}] mismatches main [hidden={}, n_expert={}]",
           drafter_path, d_rt->shape.empty() ? 0 : d_rt->shape[0],
           d_rt->shape.size() > 1 ? d_rt->shape[1] : 0, main_h, target.n_expert);
    check_uploadable_mat(d_rt, n_rt, main_h);
  }
  check_mat(n_shgi, main_h, 1);
  const auto* d_sg = dt(n_shg);
  const uint64_t sh_ff = (!d_sg->shape.empty() && d_sg->shape[0] > 0) ? (d_sg->n_elems / d_sg->shape[0]) : 0;
  if (d_sg->shape.size() != 2 || d_sg->shape[0] != main_h || sh_ff == 0 || sh_ff > 640 * 4 || (sh_ff % 32) != 0)
    fail("drafter: {} {} shape invalid (expected [{}, 32..2560] multiple of 32)", drafter_path, n_shg, main_h);
  check_uploadable_mat(d_sg, n_shg, main_h);
  check_mat(n_shu, main_h, sh_ff);
  check_mat(n_shd, sh_ff, main_h);
  if (target.n_expert > 0 && target.expert_ff > 0) {
    const auto* tg = dt(n_eg);
    const auto* tu = dt(n_eu);
    const auto* td = dt(n_ed);
    const uint64_t exp_ff = static_cast<uint64_t>(target.expert_ff);
    const uint64_t exp_n = static_cast<uint64_t>(target.n_expert);
    if (tg->shape.size() != 3 || tu->shape.size() != 3 || td->shape.size() != 3 ||
        tg->shape[0] != main_h || tg->shape[1] != exp_ff || tg->shape[2] != exp_n ||
        tu->shape != tg->shape ||
        td->shape[0] != exp_ff || td->shape[1] != main_h || td->shape[2] != exp_n)
      fail("drafter: {} routed expert shape mismatch against main [hidden={}, ff={}, n_expert={}]",
           drafter_path, main_h, exp_ff, exp_n);
    if (tg->type != tu->type || tg->nbytes != tu->nbytes)
      fail("drafter: {} routed expert gate and up differ in format/size ({} {}B vs {} {}B)",
           drafter_path, ggml_type_name(tg->type), tg->nbytes, ggml_type_name(tu->type), tu->nbytes);
    if (!ggml_routed_gate_up_supported(tg->type, main_h, exp_ff) || !ggml_tensor_bytes(tg->type, main_h).has_value())
      fail("drafter: {} {} shape [{}, {}] invalid or unsupported for routed expert gate/up format {}",
           drafter_path, n_eg, main_h, exp_ff, ggml_type_name(tg->type));
    check_uploadable_mat(td, n_ed, exp_ff);
  }
  const int eff_vocab = target.main ? target_head_vocab(*target.main, target.n_vocab) : target.n_vocab;
  if (eff_vocab > 0) {
    const uint64_t main_vocab = static_cast<uint64_t>(eff_vocab);
    const auto resolved_h = resolve_drafter_head_tensor(dmf, is_vxd, nullptr);
    const gguf::TensorInfo* dh = resolved_h.tensor;
    const std::string& hname_found = resolved_h.name;
    if (dh) {
      const uint64_t dh_h = dh->shape.empty() ? 0 : dh->shape[0];
      const uint64_t dh_v = (dh_h > 0) ? (dh->n_elems / dh_h) : 0;
      if (dh->shape.size() != 2 || dh_h != main_h || dh_v != main_vocab)
        fail("drafter: {} draft_head shape [{}, {}] mismatches main model [n_embd={}, vocab={}]",
             drafter_path, dh_h, dh_v, main_h, main_vocab);
      check_uploadable_mat(dh, hname_found, main_h);
    }
  }
}

gguf::ModelFiles open_drafter(const fs::path& path, const std::string& expect,
                              const gguf::ModelFiles* main_head_src,
                              std::string* computed_fingerprint_out,
                              int preferred_mtp_layer,
                              int* selected_mtp_layer_out,
                              const DrafterTargetSpec* target) {
  const std::string path_u8 = platform::path_to_utf8(path);
  std::string fallback_arch = target ? target->arch : std::string();
  const gguf::ModelFiles* arch_src = main_head_src ? main_head_src : (target ? target->main : nullptr);
  if (fallback_arch.empty() && arch_src) {
    if (const auto* ma = arch_src->kv("general.architecture");
        ma && ma->type == gguf::ValueType::STRING && !ma->s.empty()) {
      fallback_arch = ma->s;
    }
  }
  auto m = gguf::ModelFiles::open(path);
  const auto problems = m.validate();
  if (!problems.empty()) fail("drafter: {}: {}", path_u8, problems.front());
  if (selected_mtp_layer_out) *selected_mtp_layer_out = -1;
  if (is_vxd_drafter(m)) {
    validate_drafter_metadata_structure(m, path_u8, /*check_raw_arch_meta=*/false, -1, /*is_embedded=*/false);
    const auto* fp = m.kv("vx.drafter.fingerprint");
    std::string eff_fp = (fp && fp->type == gguf::ValueType::STRING) ? fp->s : std::string();
    if (eff_fp.empty() && (!expect.empty() || computed_fingerprint_out)) {
      eff_fp = vxd_content_fingerprint(m, main_head_src);
    }
    if (!expect.empty() && eff_fp != expect)
      fail("drafter: {} has fingerprint {}, the inputs give {} (rebuild it)", path_u8, eff_fp.empty() ? "none" : eff_fp, expect);
    if (computed_fingerprint_out) *computed_fingerprint_out = eff_fp;
  } else {
    const int mtp_l = find_gguf_mtp_layer(m, preferred_mtp_layer, 0, target, /*is_embedded=*/false);
    if (mtp_l < 0) {
      if (target) {
        const int raw_l = find_gguf_mtp_layer(m, preferred_mtp_layer, 0);
        if (raw_l >= 0) {
          validate_drafter_metadata_structure(m, path_u8, /*check_raw_arch_meta=*/true, raw_l, /*is_embedded=*/false, fallback_arch);
          check_raw_drafter_target_compat(m, path_u8, raw_l, *target);
          check_drafter_tensor_shapes(m, path_u8, raw_l, *target);
        }
      }
      if (m.tensor("mtp.fc_e") != nullptr) {
        const auto* fmt = m.kv("vx.drafter.format");
        const bool bad_fmt = !fmt || fmt->type == gguf::ValueType::BOOL || !fmt->is_int() || fmt->as_int() != kDrafterFormat;
        if (bad_fmt) fail("drafter: {} is not a format-{} drafter file", path_u8, kDrafterFormat);
        fail("drafter: {} is an incomplete format-{} drafter (.vxd missing mandatory tensors or invalid ranks)", path_u8, kDrafterFormat);
      }
      fail("drafter: {} is neither a complete format-{} drafter (.vxd) nor a complete GGUF MTP file", path_u8, kDrafterFormat);
    }
    validate_drafter_metadata_structure(m, path_u8, /*check_raw_arch_meta=*/true, mtp_l, /*is_embedded=*/false, fallback_arch);
    if (selected_mtp_layer_out) *selected_mtp_layer_out = mtp_l;
    if (!expect.empty() || computed_fingerprint_out) {
      const std::string actual = gguf_drafter_content_fingerprint(m, mtp_l, false, main_head_src);
      if (!expect.empty() && actual != expect)
        fail("drafter: {} has fingerprint {}, expected {}", path_u8, actual, expect);
      if (computed_fingerprint_out) *computed_fingerprint_out = actual;
    }
  }
  return m;
}

std::string pick_valid_drafter_file(const std::vector<fs::path>& candidates,
                                    const DrafterTargetSpec& target) {
  std::error_code ec;
  for (const auto& p : candidates) {
    if (p.empty() || !fs::exists(p, ec) || !fs::is_regular_file(p, ec)) continue;
    const uint64_t fsz = fs::file_size(p, ec);
    if (ec || fsz < target.min_file_bytes) continue;
    std::ifstream in(p, std::ios::binary);
    char magic[4] = {0, 0, 0, 0};
    if (!in.read(magic, 4)) continue;
    if (!(magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F')) continue;
    const std::string p_u8 = platform::path_to_utf8(p);
    try {
      const auto m = gguf::ModelFiles::open(p);
      if (!m.validate().empty()) continue;
      if (is_vxd_drafter(m)) {
        validate_drafter_metadata_structure(m, p_u8, /*check_raw_arch_meta=*/false, -1, /*is_embedded=*/false);
        check_drafter_tensor_shapes(m, p_u8, -1, target);
        if (target.main) check_drafter_matches_model(m, *target.main, p_u8, -1);
      } else {
        const int mtp_l = find_gguf_mtp_layer(m, target.preferred_mtp_layer, 0, &target, /*is_embedded=*/false);
        if (mtp_l < 0) continue;
        if (target.main) check_drafter_matches_model(m, *target.main, p_u8, mtp_l);
      }
    } catch (...) {
      continue;
    }
    return p_u8;
  }
  return "";
}

void check_drafter_matches_model(const gguf::ModelFiles& dmf, const gguf::ModelFiles& main,
                                 const std::string& drafter_path, int selected_mtp_layer) {
  const bool is_emb = (&dmf == &main);
  const bool is_vxd = !is_emb && is_vxd_drafter(dmf);
  std::string fallback_arch;
  if (const auto* ma = main.kv("general.architecture");
      ma && ma->type == gguf::ValueType::STRING && !ma->s.empty()) {
    fallback_arch = ma->s;
  }
  const int mtp_l = is_vxd ? -1 : (selected_mtp_layer >= 0 ? selected_mtp_layer : find_gguf_mtp_layer(dmf));
  validate_drafter_metadata_structure(dmf, drafter_path, /*check_raw_arch_meta=*/!is_vxd, mtp_l, is_emb, fallback_arch);
  const auto resolved_mh = resolve_main_head_tensor(main);
  const auto* mh = resolved_mh.tensor;
  if (!is_emb) {
    if (mh && !mh->shape.empty() && mh->shape[0] > 0) {
      const int64_t main_h = static_cast<int64_t>(mh->shape[0]);
      const int64_t main_v = static_cast<int64_t>(mh->n_elems / mh->shape[0]);
      if (const auto* dh = dmf.kv("vx.drafter.n_embd"); dh && dh->as_int() != main_h)
        fail("drafter: {} expects n_embd={}, target model has n_embd={}", drafter_path, dh->as_int(), main_h);
      if (const auto* dv = dmf.kv("vx.drafter.vocab"); dv && dv->as_int() != main_v)
        fail("drafter: {} expects vocab={}, target model has vocab={}", drafter_path, dv->as_int(), main_v);
    }
    if (const auto* dt = dmf.kv("vx.drafter.tok_tag")) {
      const std::string mtag = model_tok_tag(main);
      if (!mtag.empty() && dt->s != mtag)
        fail("drafter: {} tokenizer tag {} mismatches target model tokenizer tag {}", drafter_path, dt->s, mtag);
    }
    const auto* da_vxd = dmf.kv("vx.drafter.model_arch");
    const auto* da_gen = dmf.kv("general.architecture");
    const auto* ma = main.kv("general.architecture");
    const bool has_ma = (ma && ma->type == gguf::ValueType::STRING && !ma->s.empty());
    if (da_vxd && has_ma && da_vxd->s != ma->s)
      fail("drafter: {} architecture '{}' mismatches target model architecture '{}'", drafter_path, da_vxd->s, ma->s);
    if (da_gen && has_ma && da_gen->s != ma->s)
      fail("drafter: {} architecture '{}' mismatches target model architecture '{}'", drafter_path, da_gen->s, ma->s);
  }
  // Quantization-invariant weight identity check: compare deterministic sampled rows of draft_head (or GGUF MTP output head) vs. main LM head
  // so a corrupted or wrong-model drafter is rejected even without an explicit VX_DRAFTER_FINGERPRINT.
  // For embedded drafters, skip only when the resolved head IS the exact same tensor object as `main`'s output head.
  const char* skip_hc = std::getenv("VX_SKIP_DRAFTER_HEAD_CHECK");
  if (!(skip_hc && *skip_hc && std::atoi(skip_hc) != 0)) {
    const auto resolved_dh = resolve_drafter_head_tensor(dmf, is_vxd, nullptr);
    const auto* dh_t = resolved_dh.tensor;
    if (is_emb && dh_t == mh) return;
    if (dh_t && mh && !dh_t->shape.empty() && !mh->shape.empty() && dh_t->shape[0] == mh->shape[0] &&
        dh_t->n_elems == mh->n_elems && ggml_deq32_supported(dh_t->type) && ggml_deq32_supported(mh->type)) {
      const uint64_t cols = dh_t->shape[0];
      const uint64_t rows = dh_t->n_elems / cols;
      const auto d_rb = ggml_tensor_bytes(dh_t->type, cols);
      const auto m_rb = ggml_tensor_bytes(mh->type, cols);
      if (d_rb && m_rb && rows > 0 && cols > 0) {
        std::vector<float> dr(static_cast<size_t>(cols)), mr(static_cast<size_t>(cols));
        double dot = 0.0, nd = 0.0, nm = 0.0;
        const uint8_t* d_base = dmf.tensor_data(*dh_t);
        const uint8_t* m_base = main.tensor_data(*mh);
        const uint64_t n_samples = std::min<uint64_t>(rows, 16ULL);
        const uint64_t step_q = rows / n_samples;
        const uint64_t step_rem = rows % n_samples;
        for (uint64_t s = 0; s < n_samples; ++s) {
          // Guaranteed n_samples distinct rows spanning [0, rows) for all rows >= 1 (including small rows and rows == 9973).
          const uint64_t r_idx = (rows <= 16ULL) ? s : (s * step_q + (s * step_rem) / n_samples);
          quant::dequant_row(dh_t->type, d_base + r_idx * (*d_rb), dr.data(), static_cast<int64_t>(cols));
          quant::dequant_row(mh->type, m_base + r_idx * (*m_rb), mr.data(), static_cast<int64_t>(cols));
          for (size_t c = 0; c < static_cast<size_t>(cols); ++c) {
            dot += static_cast<double>(dr[c]) * static_cast<double>(mr[c]);
            nd += static_cast<double>(dr[c]) * static_cast<double>(dr[c]);
            nm += static_cast<double>(mr[c]) * static_cast<double>(mr[c]);
          }
        }
        if (!std::isfinite(dot) || !std::isfinite(nd) || !std::isfinite(nm)) {
          fail("drafter: {} {} contains non-finite sampled weights", drafter_path, resolved_dh.name);
        }
        if ((nd <= 1e-12) != (nm <= 1e-12)) {
          fail("drafter: {} {} sampled rows are degenerate (drafter norm2={:.3e}, target norm2={:.3e})",
               drafter_path, resolved_dh.name, nd, nm);
        }
        if (nd > 1e-12 && nm > 1e-12) {
          const double cos_sim = dot / (std::sqrt(nd) * std::sqrt(nm));
          if (!std::isfinite(cos_sim) || cos_sim < 0.80) {
            fail("drafter: {} {} weights do not match target model output head (sampled cosine={:.4f} < 0.80; rebuild drafter for this model)",
                 drafter_path, resolved_dh.name, cos_sim);
          }
        }
      }
    }
  }
}

}  // namespace vx::spec
