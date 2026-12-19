#pragma once
// Host-side reference-logits checks of vx-prefill (--kl-ref / --logits-out). No CUDA, so tests/gold_verify_input_fixture.cpp covers them.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include "core/error.h"
#include "platform/platform.h"

namespace vx::gpu::pf_host {

// KL(ref || this) over the whole vocabulary in double + both argmaxes (the formula of vx run --kl-ref)
struct Kl {
  double kl = 0;
  size_t am = 0, ar = 0;
  double lr = 0, lt = 0;  // log-sum-exp of the reference / tested logits
};
inline Kl kl_ref(const float* ref, const float* lg, size_t V) {
  if (V == 0) return {};
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j)
      if (v[j] > m) m = v[j], am = j;
    double s = 0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  Kl k;
  const double lr = lse(ref, k.ar), lt = lse(lg, k.am);
  k.lr = lr, k.lt = lt;
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - lr;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - lt));
  }
  return k;
}

inline std::string logits_out_path(const std::string& prefix, size_t i) {
  return std::format("{}.{}.f32", prefix, i);
}

// --kl-ref must not name a file that --logits-out writes in the same run: the reference would be overwritten
// before it is read and then compared with itself (KL 0).
inline void check_ref_not_logits_out(const std::vector<std::string>& refs, const std::string& out_prefix,
                                     size_t n_prompts, const std::string& dump = {}) {
  auto normalize = [](const std::string& s) -> std::filesystem::path {
    std::error_code ec;
    const auto abs = std::filesystem::absolute(platform::utf8_path(s));
    auto p = std::filesystem::weakly_canonical(abs, ec);
    if (ec) return abs.lexically_normal();
    return p;
  };
  auto same_file = [&](const std::string& a, const std::string& b) {
    if (normalize(a) == normalize(b)) return true;
    std::error_code ec;
    return std::filesystem::equivalent(platform::utf8_path(a), platform::utf8_path(b), ec);
  };
  if (!dump.empty()) {
    for (const auto& r : refs)
      if (same_file(r, dump)) fail("--kl-dump would overwrite --kl-ref {}", r);
  }
  for (size_t i = 0; i < n_prompts; ++i) {
    const auto out_str = logits_out_path(out_prefix, i);
    if (!dump.empty() && same_file(out_str, dump)) fail("--kl-dump conflicts with --logits-out {}", out_str);
    for (const auto& r : refs) {
      if (same_file(r, out_str)) {
        fail("--kl-ref {} is the file --logits-out writes for prompt {}: the reference would be overwritten before it is read", r, i);
      }
    }
  }
}

struct KlRefStats {
  size_t rows = 0;                     // positions the prefill produced
  size_t n = 0, agree = 0;             // positions compared / with equal argmax
  size_t first_dis = SIZE_MAX;         // first position whose argmax differs
  double sum = 0, mx = 0;              // KL sum / max over the compared positions
  std::vector<double> kls;             // KL per compared position, in position order
  std::uintmax_t ref_bytes = 0, want_bytes = 0;  // reference file size / rows x V x 4
  // every position was compared and the reference holds exactly those rows
  bool complete() const { return rows > 0 && n == rows && ref_bytes == want_bytes; }
  bool ok() const { return complete() && sum / static_cast<double>(n) <= 1e-3; }
};

// Compares each row of `lg` with the reference logits file (rows x V f32, the --logits-out format).
// on_pos(p, k, ref_row) runs for every compared position p (ref_row is a const std::vector<float>&).
template <class F>
KlRefStats kl_ref_compare(const std::string& ref_path, const std::vector<std::vector<float>>& lg, F&& on_pos) {
  std::ifstream f(platform::utf8_path(ref_path), std::ios::binary);
  if (!f) fail("cannot read {}", ref_path);
  const size_t V = lg.empty() ? 0 : lg[0].size();
  KlRefStats s;
  s.rows = lg.size();
  s.want_bytes = static_cast<std::uintmax_t>(s.rows) * V * 4;
  {
    std::error_code ec;
    s.ref_bytes = std::filesystem::file_size(platform::utf8_path(ref_path), ec);
    if (ec) s.ref_bytes = 0;
  }
  std::vector<float> rb(V);
  for (size_t p = 0; p < lg.size(); ++p) {
    if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) break;
    if (lg[p].size() != V) fail("kl-ref: inconsistent vocabulary width at position {}", p);
    const Kl k = kl_ref(rb.data(), lg[p].data(), V);
    on_pos(p, k, rb);
    s.sum += k.kl;
    s.mx = std::max(s.mx, k.kl);
    ++s.n;
    s.kls.push_back(k.kl);
    if (k.am == k.ar) ++s.agree;
    else if (s.first_dis == SIZE_MAX) s.first_dis = p;
  }
  return s;
}

}  // namespace vx::gpu::pf_host
