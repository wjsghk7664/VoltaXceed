#include "spec/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <numeric>

#include "core/error.h"

namespace vx::spec {

std::string SamplerConfig::describe() const {
  std::string s = greedy() ? std::string("greedy") : std::format("T={:g}", temperature);
  if (!greedy() && top_k > 0) s += std::format(" top_k={}", top_k);  // truncation does not change a greedy pick
  if (!greedy() && top_p < 1.f) s += std::format(" top_p={:g}", top_p);
  if (!greedy() && min_p > 0.f) s += std::format(" min_p={:g}", min_p);
  if (repeat_penalty != 1.f || presence_penalty != 0.f || frequency_penalty != 0.f)
    s += std::format(" pen(r={:g},p={:g},f={:g},n={})", repeat_penalty, presence_penalty, frequency_penalty, penalty_last_n);
  if (dry_multiplier > 0.f) s += std::format(" dry(m={:g},b={:g},len={})", dry_multiplier, dry_base, dry_allowed_length);
  if (!logit_bias.empty()) s += std::format(" logit_bias({})", logit_bias.size());
  if (grammar) s += " grammar";
  if (relaxed()) s += prose ? std::format(" relax(R={:g},prose R={:g})", relax_r, relax_r_prose) : std::format(" relax(R={:g})", relax_r);
  s += std::format(" seed={}", seed);
  return s;
}

double Dist::prob(int32_t t) const {
  const auto it = std::lower_bound(tok.begin(), tok.end(), t);
  return (it != tok.end() && *it == t) ? p[static_cast<size_t>(it - tok.begin())] : 0.0;
}

int32_t Dist::argmax() const {
  int32_t best = -1;
  double bp = -1.0;
  const size_t n = std::min(tok.size(), p.size());
  for (size_t i = 0; i < n; ++i)
    if (p[i] > bp || (p[i] == bp && (best < 0 || tok[i] < best))) bp = p[i], best = tok[i];  // ties: lower id
  return best;
}

SamplerState SamplerState::committed() const {
  if (!base) {
    if (nbase != 0) fail("spec: sampler state has null base with nbase {}", nbase);
    SamplerState s;
    s.base->reserve(tail.size());
    s.base->insert(s.base->end(), tail.begin(), tail.end());
    s.nbase = s.base->size();
    s.grammar_state = grammar_state;
    return s;
  }
  if (nbase > base->size())
    fail("spec: sampler state nbase {} exceeds base size {}", nbase, base->size());
  SamplerState s;
  if (base->size() == nbase) {  // nobody committed past us: append in place
    s.base = base;
  } else {
    s.base = std::make_shared<std::vector<int32_t>>();
    s.base->reserve(nbase + tail.size());
    s.base->insert(s.base->end(), base->begin(), base->begin() + static_cast<std::ptrdiff_t>(nbase));
  }
  s.base->insert(s.base->end(), tail.begin(), tail.end());
  s.nbase = s.base->size();
  s.grammar_state = grammar_state;
  return s;
}

namespace {

// DRY: for each candidate token t, the longest n such that the last n history tokens also occur earlier followed by t
// (appending t would repeat a sequence of n + 1). Z-function on the reversed window; breaker tokens never match, so a
// repeat cannot span one. Penalty multiplier * base^(n - allowed) for n >= allowed (llama.cpp semantics, single-token
// breakers).
void apply_dry(std::vector<float>& z, const SamplerConfig& cfg, const SamplerState& st) {
  const int64_t L = static_cast<int64_t>(st.size());
  const int64_t W = cfg.dry_last_n < 0 ? L : std::min<int64_t>(L, cfg.dry_last_n);
  if (W < 2) return;
  std::vector<int64_t> r(static_cast<size_t>(W));  // reversed window, breakers as unique negative symbols
  for (int64_t i = 0; i < W; ++i) {
    const int32_t t = st.at(static_cast<size_t>(L - 1 - i));
    const bool brk = std::find(cfg.dry_breakers.begin(), cfg.dry_breakers.end(), t) != cfg.dry_breakers.end();
    r[static_cast<size_t>(i)] = brk ? -1 - i : t;
  }
  std::vector<int64_t> zf(static_cast<size_t>(W), 0);
  for (int64_t i = 1, l = 0, rr = 0; i < W; ++i) {
    int64_t k = 0;
    if (i < rr) k = std::min(rr - i, zf[static_cast<size_t>(i - l)]);
    while (i + k < W && r[static_cast<size_t>(k)] == r[static_cast<size_t>(i + k)] && r[static_cast<size_t>(k)] >= 0) ++k;
    zf[static_cast<size_t>(i)] = k;
    if (i + k > rr) l = i, rr = i + k;
  }
  // a match of length m at shift k: history ending at L-1-k equals the suffix; the token after it is h[L-k]
  std::vector<std::pair<int32_t, int64_t>> best;  // (token, longest n)
  best.reserve(std::min<size_t>(static_cast<size_t>(W), 32));
  for (int64_t k = 1; k < W; ++k) {
    const int64_t m = zf[static_cast<size_t>(k)];
    if (m < cfg.dry_allowed_length) continue;
    const int32_t t = st.at(static_cast<size_t>(L - k));
    auto it = std::find_if(best.begin(), best.end(), [&](const auto& e) { return e.first == t; });
    if (it == best.end()) best.push_back({t, m});
    else it->second = std::max(it->second, m);
  }
  for (const auto& [t, n] : best) {
    if (t >= 0 && t < static_cast<int32_t>(z.size()) && std::isfinite(z[static_cast<size_t>(t)])) {
      const float exp_arg = static_cast<float>(std::min<int64_t>(n - cfg.dry_allowed_length, 64));
      const float p = cfg.dry_multiplier * std::pow(cfg.dry_base, exp_arg);
      if (std::isfinite(p)) z[static_cast<size_t>(t)] -= p;
      else z[static_cast<size_t>(t)] = -1e30f;
    }
  }
}

}  // namespace

void apply_mask_and_penalties(std::vector<float>& z, const SamplerConfig& cfg, const SamplerState& st) {
  const int32_t n = static_cast<int32_t>(z.size());
  constexpr float kNeg = -std::numeric_limits<float>::infinity();
  if (cfg.grammar) {
    std::vector<uint8_t> ok;
    cfg.grammar->allowed(st.grammar_state, ok);
    if (static_cast<int32_t>(ok.size()) != n) fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", ok.size(), n);
    // Grammar mask exhaustion guard (adapted from BASALT src/AirLLM/guard.cpp & GeulPUv2 commit 9680de93, MIT):
    // if the grammar masks out every finite token in `z`, fall back to the unmasked logits for this step instead of
    // crashing the server replica (when VX_STRICT_GRAMMAR_MASK=0; strict=1 by default).
    bool any_before = false, any_after = false;
    for (int32_t t = 0; t < n; ++t) {
      if (std::isfinite(z[static_cast<size_t>(t)])) {
        any_before = true;
        if (ok[static_cast<size_t>(t)]) {
          any_after = true;
          break;
        }
      }
    }
    static const bool strict_grammar = [] {
      const char* s = std::getenv("VX_STRICT_GRAMMAR_MASK");
      return !s || !*s || std::atoi(s) != 0;
    }();
    if (!any_before || any_after || strict_grammar) {
      for (int32_t t = 0; t < n; ++t)
        if (!ok[static_cast<size_t>(t)]) z[static_cast<size_t>(t)] = kNeg;
    } else {
      std::fprintf(stderr, "vx: warning: grammar mask rejected all finite tokens at history len %zu; falling back to unmasked logits for this step\n",
                   st.size());
    }
  }
  const bool pen = cfg.penalty_last_n != 0 &&
                   (cfg.repeat_penalty != 1.f || cfg.presence_penalty != 0.f || cfg.frequency_penalty != 0.f);
  if (pen) {
    const size_t L = st.size();
    const size_t W = cfg.penalty_last_n < 0 ? L : std::min<size_t>(L, static_cast<size_t>(cfg.penalty_last_n));
    std::vector<std::pair<int32_t, int32_t>> cnt;  // (token, count), in first-seen order
    cnt.reserve(std::min<size_t>(W, 64));
    for (size_t i = L - W; i < L; ++i) {
      const int32_t t = st.at(i);
      auto it = std::find_if(cnt.begin(), cnt.end(), [&](const auto& e) { return e.first == t; });
      if (it == cnt.end()) cnt.push_back({t, 1});
      else ++it->second;
    }
    const float rep_p = (std::isfinite(cfg.repeat_penalty) && cfg.repeat_penalty > 0.f) ? cfg.repeat_penalty : 1.f;
    for (const auto& [t, c] : cnt) {
      if (t < 0 || t >= n) continue;
      float& v = z[static_cast<size_t>(t)];
      if (!std::isfinite(v)) continue;
      v = v > 0.f ? v / rep_p : v * rep_p;
      v -= static_cast<float>(c) * cfg.frequency_penalty + cfg.presence_penalty;
    }
  }
  if (cfg.dry_multiplier > 0.f) apply_dry(z, cfg, st);
  for (const auto& [t, b] : cfg.logit_bias) {
    if (t >= 0 && t < n && std::isfinite(z[static_cast<size_t>(t)])) {
      if (std::isnan(b)) continue;
      if (std::isinf(b)) z[static_cast<size_t>(t)] = (b > 0.f) ? 1e30f : kNeg;
      else z[static_cast<size_t>(t)] += b;
    }
  }
}

Dist truncate_softmax(const std::vector<float>& z, const SamplerConfig& cfg) {
  const int32_t n = static_cast<int32_t>(z.size());
  Dist d;
  if (!std::isfinite(cfg.temperature))
    fail_request(-1, "sampler: temperature {} must be finite", cfg.temperature);
  if (cfg.greedy()) {
    int32_t best = -1;
    for (int32_t t = 0; t < n; ++t)
      if (std::isfinite(z[static_cast<size_t>(t)]) && (best < 0 || z[static_cast<size_t>(t)] > z[static_cast<size_t>(best)])) best = t;
    if (best < 0) fail_request(-1, "sampler: every token is masked");
    return point_mass(best);
  }
  if (!std::isfinite(cfg.top_p) || cfg.top_p < 0.f || cfg.top_p > 1.f)
    fail_request(-1, "sampler: top_p {} out of range [0, 1]", cfg.top_p);
  if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.f || cfg.min_p > 1.f)
    fail_request(-1, "sampler: min_p {} out of range [0, 1]", cfg.min_p);
  // temperature, then the finite candidates. One rank order for top-k and top-p: d(t) = fl(fl(z(t) * fl(1 / T)) - mx)
  // descending, ties to the lower id; e(t) = exp(double(d(t))) unnormalised (the largest is exp(0) = 1). The device
  // sampler (dsampler.h) computes the same float values.
  std::vector<int32_t> cand;
  cand.reserve(static_cast<size_t>(n));
  for (int32_t t = 0; t < n; ++t)
    if (std::isfinite(z[static_cast<size_t>(t)])) cand.push_back(t);
  if (cand.empty()) fail_request(-1, "sampler: every token is masked");
  const float inv_t = 1.f / cfg.temperature;
  float mx = -std::numeric_limits<float>::infinity();
  if (std::isfinite(inv_t)) {
    for (int32_t t : cand) mx = std::max(mx, z[static_cast<size_t>(t)] * inv_t);
  }
  const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
  float raw_mx = -std::numeric_limits<float>::infinity();
  if (scaled_inf) {
    for (int32_t t : cand) raw_mx = std::max(raw_mx, z[static_cast<size_t>(t)]);
  }
  auto dv = [&](int32_t t) {
    float delta;
    if (scaled_inf) {
      const float diff = z[static_cast<size_t>(t)] - raw_mx;
      delta = (diff == 0.f) ? 0.f : diff * inv_t;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    } else {
      const float zt = z[static_cast<size_t>(t)] * inv_t;
      delta = zt - mx;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    }
    return delta == 0.f ? 0.f : delta;  // -0 ranks as +0
  };
  auto by_rank = [&](int32_t a, int32_t b) { return dv(a) > dv(b) || (dv(a) == dv(b) && a < b); };
  if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < cand.size()) {
    std::nth_element(cand.begin(), cand.begin() + cfg.top_k, cand.end(), by_rank);
    cand.resize(static_cast<size_t>(cfg.top_k));
  }
  std::sort(cand.begin(), cand.end());  // ascending id: the summation order of every normalisation below
  std::vector<double> e(cand.size());
  double s = 0;
  for (size_t i = 0; i < cand.size(); ++i) s += (e[i] = std::exp(static_cast<double>(dv(cand[i]))));
  if (cfg.top_p >= 1.f && cfg.min_p <= 0.f && s > 0.0) {
    for (double& v : e) v /= s;
    d.tok = std::move(cand);
    d.p = std::move(e);
    return d;
  }
  std::vector<uint8_t> keep(cand.size(), 1);
  if (cfg.top_p < 1.f) {  // the shortest rank-order prefix with mass >= top_p
    std::vector<size_t> ord(cand.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return by_rank(cand[a], cand[b]); });
    std::fill(keep.begin(), keep.end(), uint8_t{0});
    const double thr = static_cast<double>(cfg.top_p) * s;
    double cum = 0;
    for (size_t j = 0; j < ord.size(); ++j) {
      keep[ord[j]] = 1;
      cum += e[ord[j]];
      if (cum >= thr) break;
    }
  }
  if (cfg.min_p > 0.f) {  // relative to the largest kept e (= 1)
    double emax = 0;
    for (size_t i = 0; i < cand.size(); ++i)
      if (keep[i]) emax = std::max(emax, e[i]);
    const double thr = static_cast<double>(cfg.min_p) * emax;
    for (size_t i = 0; i < cand.size(); ++i)
      if (keep[i] && e[i] < thr) keep[i] = 0;
  }
  double ks = 0;
  size_t kept = 0;
  for (size_t i = 0; i < cand.size(); ++i)
    if (keep[i]) {
      ks += e[i];
      ++kept;
    }
  if (!(ks > 0.0)) {
    const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
    d.tok.push_back(cand[best_i]);
    d.p.push_back(1.0);
    return d;
  }
  d.tok.reserve(kept);
  d.p.reserve(kept);
  for (size_t i = 0; i < cand.size(); ++i)
    if (keep[i]) {
      d.tok.push_back(cand[i]);
      d.p.push_back(e[i] / ks);
    }
  return d;
}

Dist make_dist(const float* logits, int32_t n, const SamplerConfig& cfg, const SamplerState& st) {
  if (n < 0) fail_request(-1, "sampler: negative vocabulary size {}", n);
  if (n > 0 && !logits) fail_request(-1, "sampler: null logits pointer");
  std::vector<float> z(logits, logits + n);
  apply_mask_and_penalties(z, cfg, st);
  return truncate_softmax(z, cfg);
}

int32_t sample_index(const Dist& d, double u) {
  if (d.empty()) fail_request(-1, "sampler: sampling from an empty distribution");
  double cum = 0;
  for (size_t i = 0; i < d.size(); ++i) {
    cum += d.p[i];
    if (u < cum) return static_cast<int32_t>(i);
  }
  for (size_t i = d.size(); i-- > 0;)  // u beyond the rounded total: the last token with mass
    if (d.p[i] > 0) return static_cast<int32_t>(i);
  return static_cast<int32_t>(d.size()) - 1;
}

Dist residual(const Dist& p, const Dist& q) {
  Dist r;
  r.tok.reserve(p.size());
  r.p.reserve(p.size());
  double s = 0;
  size_t jq = 0;
  const size_t nq = q.size();
  for (size_t i = 0; i < p.size(); ++i) {
    const int32_t tk = p.tok[i];
    while (jq < nq && q.tok[jq] < tk) ++jq;
    const double qp = (jq < nq && q.tok[jq] == tk) ? q.p[jq] : 0.0;
    const double v = p.p[i] - qp;
    if (v > 0) {
      r.tok.push_back(tk);
      r.p.push_back(v);
      s += v;
    }
  }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist remove_token(const Dist& p, int32_t t) {
  Dist r;
  r.tok.reserve(p.size());
  r.p.reserve(p.size());
  double s = 0;
  for (size_t i = 0; i < p.size(); ++i)
    if (p.tok[i] != t && p.p[i] > 0) {
      r.tok.push_back(p.tok[i]);
      r.p.push_back(p.p[i]);
      s += p.p[i];
    }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist restrict_to(const Dist& q, const std::vector<uint8_t>& keep) {
  Dist r;
  r.tok.reserve(q.size());
  r.p.reserve(q.size());
  double s = 0;
  for (size_t i = 0; i < q.size(); ++i) {
    const int32_t tk = q.tok[i];
    if (tk >= 0 && static_cast<size_t>(tk) < keep.size() && keep[static_cast<size_t>(tk)]) {
      r.tok.push_back(tk);
      r.p.push_back(q.p[i]);
      s += q.p[i];
    }
  }
  for (auto& v : r.p) v /= s;
  return r;
}

Dist point_mass(int32_t t) {
  Dist d;
  d.tok.push_back(t);
  d.p.push_back(1.0);
  return d;
}

SamplerState advance(const SamplerState& st, const SamplerConfig& cfg, int32_t token) {
  SamplerState s;
  s.base = st.base;
  s.nbase = st.nbase;
  s.tail.reserve(st.tail.size() + 1);
  s.tail.assign(st.tail.begin(), st.tail.end());
  s.tail.push_back(token);
  s.grammar_state = cfg.grammar ? cfg.grammar->advance(st.grammar_state, token) : st.grammar_state;
  return s;
}

}  // namespace vx::spec
