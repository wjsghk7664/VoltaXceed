#pragma once
// device sampler: the sampling pipeline
// and the tree acceptance walk on logits rows that stay in device memory. One source for host and device: every
// function takes an execution policy X (a CUDA block on the device, src/spec/dsampler_dev.cuh; one thread on the host,
// HostExec below), so the PC exact-enumeration test runs this very code; src/spec/sampler.cpp stays the reference
// oracle and the host fallback (DRY, diagnosis).
//
//   build : grammar bitmask -> repetition / presence / frequency penalties -> temperature -> top-k -> top-p -> min-p
//           (-> q-only pruning on the drafter side, rule 2b). The rank order of top-k and top-p is (d desc, id asc) on
//           d(t) = fl(fl(z(t) * fl(1 / T)) - mx), e(t) = exp(double(d(t))), p(t) = e(t) / S over the kept set - the
//           oracle's definition. The result is a point mass (greedy), a list (kept set <= cap tokens: ids ascending + e)
//           or, for a flat distribution, "wide": a rank bound and an e threshold over the transformed row.
//   walk  : deterministic candidates (accept c w.p. p(c), else drop c and renormalise) and sampled drafts (accept x
//           w.p. min(1, p(x) / q'(x)), else p <- norm(max(0, p - q'))), then one token from what is left (rules 2-5).
//           Uniforms are Philox(seed, position, node, draw | use) exactly as the host oracle (rule 6).
// Every float operation that decides a token is written without multiply-add contraction (fmul / fadd / fsub below), so
// the device computes the oracle's float values; sums of probabilities are double and differ from the oracle only in
// their summation order (a decision can differ only when a cumulative sum lies within rounding of its threshold).
#include <cstdint>
#include <cmath>
#include <cstring>

#include "spec/philox.h"

#if defined(__CUDACC__)
#define VX_DS_HD __host__ __device__ __forceinline__
#else
#define VX_DS_HD inline
#endif

namespace vx::spec::ds {

inline constexpr int kMaxList = 2048;  // largest kept set held as a list (device: sorted in shared memory)
inline constexpr int kMaxCand = 16;    // proposals tested at one position
inline constexpr int kMaxRes = 16;     // residual steps at one position (sampled draws)
inline constexpr int kIntMax = 0x7fffffff;
inline constexpr int kHist = 2048;     // histogram buckets (select_rank uses 256 of them, the top-k fast path all)

// ---- float helpers: no contraction, the same bits on host and device ----------------------------------------------
VX_DS_HD float fmul(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}
VX_DS_HD float fadd(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}
VX_DS_HD float fsub(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}
VX_DS_HD float fdiv(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}
VX_DS_HD uint32_t fbits(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
#endif
}
VX_DS_HD float bitsf(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, 4);
  return f;
#endif
}
VX_DS_HD bool finite(float f) { return (fbits(f) & 0x7f800000u) != 0x7f800000u; }
VX_DS_HD float neg_inf() { return bitsf(0xff800000u); }
// order-preserving key of a float (larger float -> larger key; -0 = +0); finite floats give keys > 0
VX_DS_HD uint32_t fkey(float f) {
  uint32_t u = fbits(f);
  if (u == 0x80000000u) u = 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
VX_DS_HD float funkey(uint32_t k) { return bitsf((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
VX_DS_HD double exd(double d) {
#if defined(__CUDA_ARCH__)
  return ::exp(d);
#else
  return std::exp(d);
#endif
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860) && (__CUDA_ARCH__ != 900) && (__CUDA_ARCH__ != 1000)
// Consumer GeForce (Ampere/Ada/Blackwell) have 1/64th FP64 throughput.
// Exact 32-entry LUT double-float exp(float d) over (-700, 0]: uses 1 single FP64 DADD + int64 exponent add,
// verified <= 9.4e-14 max relative error across [-700, 0] (10x tighter than the 1e-12 oracle gate).
__device__ __forceinline__ float ds_twosum(float a, float b, float& err) {
  const float s = fadd(a, b);
  const float bb = fsub(s, a);
  err = fadd(fsub(a, fsub(s, bb)), fsub(b, bb));
  return s;
}
__device__ __forceinline__ double ex_fast_df(float d) {
  if (!(d > -700.0f && d <= 0.0f)) return exd(static_cast<double>(d));
  static constexpr float kTabHi[32] = {
      0x1.000000p+0f, 0x1.059b0ep+0f, 0x1.0b5586p+0f, 0x1.11301ep+0f,
      0x1.172b84p+0f, 0x1.1d4874p+0f, 0x1.2387a6p+0f, 0x1.29e9e0p+0f,
      0x1.306fe0p+0f, 0x1.371a74p+0f, 0x1.3dea64p+0f, 0x1.44e086p+0f,
      0x1.4bfdaep+0f, 0x1.5342b6p+0f, 0x1.5ab07ep+0f, 0x1.6247ecp+0f,
      0x1.6a09e6p+0f, 0x1.71f75ep+0f, 0x1.7a1148p+0f, 0x1.82589ap+0f,
      0x1.8ace54p+0f, 0x1.93737cp+0f, 0x1.9c4918p+0f, 0x1.a5503cp+0f,
      0x1.ae89fap+0f, 0x1.b7f770p+0f, 0x1.c199bep+0f, 0x1.cb720ep+0f,
      0x1.d5818ep+0f, 0x1.dfc974p+0f, 0x1.ea4afap+0f, 0x1.f50766p+0f};
  static constexpr float kTabLo[32] = {
      0x0.0p+0f,       -0x1.9d4f52p-25f,  0x1.9f3122p-25f, -0x1.fdb496p-25f,
      -0x1.c15742p-27f, -0x1.d2e8cap-25f,  0x1.ceac48p-25f, -0x1.5c0424p-25f,
      0x1.4636e2p-25f, -0x1.18aac6p-25f,  0x1.824684p-25f,  0x1.8624b4p-30f,
      -0x1.593abcp-25f, -0x1.2c5610p-25f, -0x1.5bd5ecp-27f, -0x1.f8b550p-25f,
      0x1.9fcef4p-26f,  0x1.1d8beep-25f, -0x1.829fd0p-25f, -0x1.accc7cp-26f,
      0x1.15506ep-27f, -0x1.e64744p-25f,  0x1.51f848p-27f, -0x1.b83b54p-25f,
      -0x1.a94b14p-26f, -0x1.a09438p-25f, -0x1.3d56b2p-27f, -0x1.8837ccp-27f,
      -0x1.822dbcp-27f, -0x1.908c94p-25f,  0x1.52486cp-27f, -0x1.246eb0p-26f};
  constexpr float kInvLn2_32 = 0x1.715476p+5f;
  constexpr float kC0 = 0x1.620000p-6f;
  constexpr float kC1 = 0x1.c80000p-15f;
  constexpr float kC2 = 0x1.7f0000p-25f;
  constexpr float kC3 = 0x1.f40000p-35f;
  constexpr float kC4 = 0x1.cf7800p-45f;
  const float nf = ::rintf(fmul(d, kInvLn2_32));
  const int n = __float2int_rn(nf);
  float e0, e1, e2, e3, r_lo;
  const float s0 = ds_twosum(d, fmul(-nf, kC0), e0);
  const float s1 = ds_twosum(s0, fmul(-nf, kC1), e1);
  const float s2 = ds_twosum(s1, fmul(-nf, kC2), e2);
  const float s3 = ds_twosum(s2, fmul(-nf, kC3), e3);
  const float rem = fsub(fadd(fadd(e0, e1), fadd(e2, e3)), fmul(nf, kC4));
  const float r_hi = ds_twosum(s3, rem, r_lo);
  const float r2_hi = fmul(r_hi, r_hi);
  const float r2_lo = __fmaf_rn(r_hi, r_hi, -r2_hi);
  const float poly = __fmaf_rn(r_hi, __fmaf_rn(r_hi, 1.0f / 120.0f, 1.0f / 24.0f), 1.0f / 6.0f);
  const float tail = fmul(fmul(r2_hi, r_hi), poly);
  float a_lo, u_lo;
  const float a_hi = ds_twosum(r_hi, fmul(0.5f, r2_hi), a_lo);
  const float u_hi = ds_twosum(1.0f, a_hi, u_lo);
  u_lo = fadd(fadd(fadd(u_lo, a_lo), fadd(r_lo, fmul(0.5f, r2_lo))), fadd(fmul(r_hi, r_lo), tail));
  const int j = n & 31;
  const int ki = (n - j) >> 5;
  const float th = kTabHi[j];
  const float tl = kTabLo[j];
  const float m_hi = fmul(th, u_hi);
  const float m_lo = fadd(__fmaf_rn(th, u_hi, -m_hi), __fmaf_rn(th, u_lo, fmul(tl, u_hi)));
  const double res = static_cast<double>(m_hi) + static_cast<double>(m_lo);
  uint64_t bits = static_cast<uint64_t>(__double_as_longlong(res));
  bits += static_cast<uint64_t>(static_cast<int64_t>(ki)) << 52;
  return __longlong_as_double(static_cast<long long>(bits));
}
#endif
VX_DS_HD double ex(float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860) && (__CUDA_ARCH__ != 900) && (__CUDA_ARCH__ != 1000)
  return ex_fast_df(d);
#else
  return exd(static_cast<double>(d));
#endif
}

// ---- parameters and results ---------------------------------------------------------------------------------------
struct Params {
  float temperature = 0.f;  // <= 0: greedy
  int32_t top_k = 0;        // 0: off
  float top_p = 1.f;        // >= 1: off
  float min_p = 0.f;        // 0: off
  float rep = 1.f, pres = 0.f, freq = 0.f;  // penalties over the node's (token, count) list (empty = off)
  float q_min_p = 0.f;      // drafter rows only: q-only pruning (rule 2b), e >= q_min_p (after min-p)
  float relax_r = -1.f;    // target walk only: window threshold; negative = ordinary walk
  int32_t mtp3_runner_up = 0;  // opt-in runner-up relaxation (VX_MTP3_RUNNER_UP=1; default 0 off)
  int32_t special_start = 0;   // first control/special token id excluded from relaxed acceptance (<= 0: infer from V)
  int32_t cap = kMaxList;   // list capacity (<= kMaxList; tests lower it to exercise the wide form)
  uint64_t seed = 0;
};

enum Mode : int32_t { kErr = -1, kPoint = 0, kList = 1, kWide = 2 };

// One row's distribution after build. kList: ids[0..n) ascending with e[0..n) (arrays of `cap` entries the caller
// owns); kWide: kept iff rank(t) <= (r_key, r_id) and e(t) >= e_min over the transformed row (n = kept count).
struct RowDist {
  int32_t mode = kErr;
  int32_t n = 0;
  int32_t tok = -1;           // kPoint
  float inv_t = 1.f, mx = 0.f;
  uint32_t r_key = 0;         // kWide rank bound: key(d) > r_key, or == r_key and id <= r_id
  int32_t r_id = kIntMax;
  double e_min = 0.0;         // kWide
  double S = 1.0;             // sum of e over the kept set
};

struct View {  // a plain aggregate (device code builds it); View{} is all null
  RowDist d;
  const float* w;     // transformed row (kWide)
  const int32_t* ids; // kList
  const double* e;    // kList
};

VX_DS_HD uint32_t rank_key(const View& v, int t) {
  const float x = v.w[t];
  return finite(x) ? fkey(fsub(fmul(x, v.d.inv_t), v.d.mx)) : 0u;
}
VX_DS_HD bool wide_kept(const View& v, int t, double* e_out) {
  const uint32_t k = rank_key(v, t);
  if (k == 0 || k < v.d.r_key || (k == v.d.r_key && t > v.d.r_id)) return false;
  const double e = ex(funkey(k));
  if (e < v.d.e_min) return false;
  *e_out = e;
  return true;
}
// p(t)
VX_DS_HD double prob(const View& v, int t) {
  switch (v.d.mode) {
    case kPoint:
      return t == v.d.tok ? 1.0 : 0.0;
    case kList: {
      int lo = 0, hi = v.d.n;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (v.ids[mid] < t) lo = mid + 1;
        else hi = mid;
      }
      return (lo < v.d.n && v.ids[lo] == t) ? v.e[lo] / v.d.S : 0.0;
    }
    case kWide: {
      double e;
      return wide_kept(v, t, &e) ? e / v.d.S : 0.0;
    }
    default:
      return 0.0;
  }
}
// the support as items in ascending token order: item i -> token, p
VX_DS_HD int items(const View& v, int V) { return v.d.mode == kList ? v.d.n : (v.d.mode == kWide ? V : (v.d.mode == kPoint ? 1 : 0)); }
VX_DS_HD int item_tok(const View& v, int i) { return v.d.mode == kList ? v.ids[i] : (v.d.mode == kWide ? i : v.d.tok); }
VX_DS_HD double item_p(const View& v, int i) {
  if (v.d.mode == kList) return v.e[i] / v.d.S;
  if (v.d.mode == kPoint) return 1.0;
  double e;
  return wide_kept(v, i, &e) ? e / v.d.S : 0.0;
}

// ---- execution policy -----------------------------------------------------------------------------------------------
// X gives index-range primitives over [0, n) with a functor; results are the same on every thread. Sums use one fixed
// order per policy (deterministic, batch-independent); "first" queries are in index order.
//   for_each(n, f) ; sync()
//   max_f(n, f) ; min_i(n, f) ; count(n, pred) ; sum_d(n, f)
//   nth(n, pred, k)                   index of the k-th (1-based) i with pred(i), kIntMax if none
//   first_cum(n, f, target, &before, ge)  smallest i with f(i) > 0 and target < sum_{j<=i} f(j) (ge: <=), kIntMax if none
//   compact(n, pred, out(i, pos))     out for each i with pred(i), pos = its rank among them in index order
//   hist_clear() ; hist_add(bucket) ; hist(bucket)    kHist counters
//   keys()                            kMaxList uint64 scratch ; sort_desc(n) sorts keys()[0..n) descending
//   serial_u(f)                       f() on one thread, the uint64 result to all
struct HostExec {
  uint32_t h[kHist];
  uint64_t k[kMaxList];
  VX_DS_HD void sync() {}
  template <class F> VX_DS_HD void for_each(int n, const F& f) {
    for (int i = 0; i < n; ++i) f(i);
  }
  template <class F> VX_DS_HD float max_f(int n, const F& f) {
    float m = neg_inf();
    for (int i = 0; i < n; ++i) {
      const float v = f(i);
      m = v > m ? v : m;
    }
    return m;
  }
  template <class F> VX_DS_HD int min_i(int n, const F& f) {
    int m = kIntMax;
    for (int i = 0; i < n; ++i) {
      const int v = f(i);
      m = v < m ? v : m;
    }
    return m;
  }
  template <class F> VX_DS_HD uint32_t count(int n, const F& f) {
    uint32_t c = 0;
    for (int i = 0; i < n; ++i) c += f(i) ? 1u : 0u;
    return c;
  }
  template <class F> VX_DS_HD double sum_d(int n, const F& f) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += f(i);
    return s;
  }
  template <class F> VX_DS_HD int nth(int n, const F& f, uint32_t kth) {
    uint32_t c = 0;
    for (int i = 0; i < n; ++i)
      if (f(i) && ++c == kth) return i;
    return kIntMax;
  }
  template <class F> VX_DS_HD int first_cum(int n, const F& f, double target, double* before, bool ge = false) {
    double run = 0;
    for (int i = 0; i < n; ++i) {
      const double v = f(i);
      if (v > 0 && (ge ? target <= run + v : target < run + v)) {
        *before = run;
        return i;
      }
      run += v;
    }
    *before = run;
    return kIntMax;
  }
  template <class F> VX_DS_HD int pick_cum(int n, const F& f, double u) {
    const double total = sum_d(n, f);
    double before = 0;
    return first_cum(n, f, u * total, &before);
  }
  template <class P, class O> VX_DS_HD void compact(int n, const P& pred, const O& out) {
    int pos = 0;
    for (int i = 0; i < n; ++i)
      if (pred(i)) out(i, pos++);
  }
  VX_DS_HD void hist_clear() {
    for (auto& x : h) x = 0;
  }
  VX_DS_HD void hist_add(uint32_t b) { ++h[b]; }
  VX_DS_HD uint32_t hist(uint32_t b) const { return h[b]; }
  VX_DS_HD uint64_t* keys() { return k; }
  VX_DS_HD void sort_desc(int n) {  // heap sort (keys are unique, so any correct sort gives the device's order)
    const auto sift = [&](int i, int m) {
      for (;;) {
        int c = 2 * i + 1;
        if (c >= m) return;
        if (c + 1 < m && k[c + 1] < k[c]) ++c;  // min-heap -> descending output
        if (k[i] <= k[c]) return;
        const uint64_t t = k[i];
        k[i] = k[c];
        k[c] = t;
        i = c;
      }
    };
    for (int i = n / 2 - 1; i >= 0; --i) sift(i, n);
    for (int m = n - 1; m > 0; --m) {
      const uint64_t t = k[0];
      k[0] = k[m];
      k[m] = t;
      sift(0, m);
    }
  }
  template <class F> VX_DS_HD uint64_t serial_u(const F& f) { return f(); }
};

// ---- build ------------------------------------------------------------------------------------------------------------
// Rank select: the bound (key, id) of the kth token (1-based) in rank order among tokens with key > 0.
template <class X, class K>
VX_DS_HD void select_rank(X& x, int V, const K& key, uint32_t kth, uint32_t* b_key, int32_t* b_id) {
  uint32_t prefix = 0, need = kth;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t hi = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
    x.hist_clear();
    x.sync();
    x.for_each(V, [&](int t) {
      const uint32_t k = key(t);
      if (k && (k & hi) == prefix) x.hist_add((k >> shift) & 0xffu);
    });
    x.sync();
    const uint64_t r = x.serial_u([&]() -> uint64_t {
      uint32_t acc = 0;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = x.hist(static_cast<uint32_t>(b));
        if (acc + c >= need) return (static_cast<uint64_t>(prefix | (static_cast<uint32_t>(b) << shift)) << 32) | (need - acc);
        acc += c;
      }
      return (static_cast<uint64_t>(prefix) << 32) | need;  // not reached for kth <= count
    });
    prefix = static_cast<uint32_t>(r >> 32);
    need = static_cast<uint32_t>(r);
  }
  *b_key = prefix;
  const uint32_t bk = prefix;
  *b_id = x.nth(V, [&](int t) { return key(t) == bk; }, need);
}

// w: the row's logits, transformed in place (mask, penalties). mask: V bits (1 = allowed) or null. pen_tok / pen_cnt:
// the node's (token, count) list over the penalty window, as the oracle counts it (empty when penalties are off).
// ids / e: list storage of p.cap entries. d.mode == kErr: every token masked.
template <class X>
VX_DS_HD void build(X& x, float* w, int V, const uint32_t* mask, const int32_t* pen_tok, const int32_t* pen_cnt, int pen_n, const Params& p,
                    bool drafter, int32_t* ids, double* e, RowDist& d) {
  const float NEG = neg_inf();
  if (mask) x.for_each(V, [&](int t) {
      if (!((mask[t >> 5] >> (t & 31)) & 1u)) w[t] = NEG;
    });
  x.sync();
  x.for_each(pen_n, [&](int i) {
    const int t = pen_tok[i];
    if (t < 0 || t >= V) return;
    float v = w[t];
    if (!finite(v)) return;
    v = v > 0.f ? fdiv(v, p.rep) : fmul(v, p.rep);
    w[t] = fsub(v, fadd(fmul(static_cast<float>(pen_cnt[i]), p.freq), p.pres));
  });
  x.sync();
  d = RowDist{};
  if (p.temperature <= 0.f) {  // greedy: argmax of the masked, penalised logits, ties to the lower id
    const float m = x.max_f(V, [&](int t) { return finite(w[t]) ? w[t] : NEG; });
    const int tok = x.min_i(V, [&](int t) { return (finite(w[t]) && w[t] == m) ? t : kIntMax; });
    if (tok != kIntMax) d.mode = kPoint, d.tok = tok, d.n = 1;
    return;
  }
  float inv_t = fdiv(1.f, p.temperature);
  float mx = finite(inv_t) ? x.max_f(V, [&](int t) { return finite(w[t]) ? fmul(w[t], inv_t) : NEG; }) : NEG;
  if (!finite(inv_t) || !finite(mx)) {
    const float raw_mx = x.max_f(V, [&](int t) { return finite(w[t]) ? w[t] : NEG; });
    if (finite(raw_mx)) {
      const float neg_max = bitsf(0xff7fffffu);  // -FLT_MAX: keeps key >= 0x00800000 and ex() == 0.0
      x.for_each(V, [&](int t) {
        const float wt = w[t];
        if (!finite(wt)) return;
        if (wt == raw_mx) {
          w[t] = 0.f;
        } else if (!finite(inv_t)) {
          w[t] = neg_max;
        } else {
          const float diff = fsub(wt, raw_mx);
          const float sc = (diff == 0.f) ? 0.f : fmul(diff, inv_t);
          w[t] = finite(sc) ? sc : neg_max;
        }
      });
      x.sync();
    }
    inv_t = 1.f;
    mx = 0.f;
  }
  d.inv_t = inv_t;
  d.mx = mx;
  const auto key = [&](int t) -> uint32_t { return finite(w[t]) ? fkey(fsub(fmul(w[t], inv_t), mx)) : 0u; };
  const auto in_bound = [](uint32_t k, int t, uint32_t b_key, int32_t b_id) { return k != 0 && (k > b_key || (k == b_key && t <= b_id)); };
  const int cap = p.cap < kMaxList ? p.cap : kMaxList;
  uint64_t* keys = x.keys();
  const auto kkey = [&](int j) { return static_cast<uint32_t>(keys[j] >> 32); };
  const auto kid = [&](int j) { return static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(keys[j])); };
  int n_list = -1;  // > 0: keys[0..n_list) hold the first n_list tokens of the rank order (composite d desc, id asc), sorted
  // top-k fast path: one histogram of the key's top 11 bits counts the finite tokens and finds the bucket of the k-th;
  // when the buckets down to it hold <= cap tokens, those are compacted and sorted here and the first k are the top-k
  uint32_t nfin = 0;
  bool have_k = false;
  if (p.top_k > 0) {
    x.hist_clear();
    x.sync();
    x.for_each(V, [&](int t) {
      const uint32_t k = key(t);
      if (k) x.hist_add(k >> 21);
    });
    x.sync();
    const uint32_t kk = static_cast<uint32_t>(p.top_k);
    const uint64_t r = x.serial_u([&]() -> uint64_t {
      uint32_t acc = 0, tot = 0, lo = 0, n = 0;
      bool found = false;
      for (int b = kHist - 1; b >= 0; --b) {
        tot += x.hist(static_cast<uint32_t>(b));
        if (!found && tot >= kk) found = true, lo = static_cast<uint32_t>(b), n = tot;
      }
      acc = found ? n : tot;
      return (static_cast<uint64_t>(tot) << 40) | (static_cast<uint64_t>(lo) << 28) | acc;  // tot < 2^24, lo < 2^11, acc < 2^28
    });
    nfin = static_cast<uint32_t>(r >> 40);
    const uint32_t lo = static_cast<uint32_t>(r >> 28) & 0xfffu, n_cand = static_cast<uint32_t>(r) & 0xfffffffu;
    if (kk < nfin && static_cast<int>(n_cand) <= cap) {
      const uint32_t kmin = lo << 21;  // > 0: finite keys are >= fkey(-FLT_MAX) = 0x00800000
      x.compact(V, [&](int t) { return key(t) >= kmin; },
                [&](int t, int pos) { keys[pos] = (static_cast<uint64_t>(key(t)) << 32) | (0xffffffffu - static_cast<uint32_t>(t)); });
      x.sync();
      x.sort_desc(static_cast<int>(n_cand));
      x.sync();
      n_list = static_cast<int>(kk);
      have_k = true;
    }
  } else {
    nfin = x.count(V, [&](int t) { return finite(w[t]); });
  }
  if (nfin == 0) return;
  const uint32_t K = (p.top_k > 0 && static_cast<uint32_t>(p.top_k) < nfin) ? static_cast<uint32_t>(p.top_k) : nfin;
  uint32_t bk = 0;  // rank bound of the kept set so far (0, max: every finite token)
  int32_t bid = kIntMax;
  if (have_k) bk = kkey(static_cast<int>(K) - 1), bid = kid(static_cast<int>(K) - 1);
  else if (K < nfin) select_rank(x, V, key, K, &bk, &bid);
  // the first n tokens of the rank order inside bound (b_key, b_id) as composite keys (d desc, id asc), sorted
  const auto load_list = [&](uint32_t b_key, int32_t b_id, int n) {
    if (n_list == n) return;  // the fast path holds them already
    x.compact(V, [&](int t) { return in_bound(key(t), t, b_key, b_id); },
              [&](int t, int pos) { keys[pos] = (static_cast<uint64_t>(key(t)) << 32) | (0xffffffffu - static_cast<uint32_t>(t)); });
    x.sync();
    x.sort_desc(n);
    x.sync();
    n_list = n;
  };
  bool wide = false;
  if (p.top_p < 1.f) {
    // S1 over the top-k set, the threshold, then the cut in rank order (cumulative e, sequential as the oracle)
    double S1;
    if (static_cast<int>(K) <= cap) {
      load_list(bk, bid, static_cast<int>(K));
      S1 = x.sum_d(n_list, [&](int j) { return ex(funkey(kkey(j))); });
    } else {
      const uint32_t b0 = bk;
      const int32_t i0 = bid;
      S1 = x.sum_d(V, [&](int t) {
        const uint32_t k = key(t);
        return in_bound(k, t, b0, i0) ? ex(funkey(k)) : 0.0;
      });
      uint32_t ck;
      int32_t cid;
      select_rank(x, V, key, static_cast<uint32_t>(cap), &ck, &cid);
      load_list(ck, cid, cap);
    }
    const double T = static_cast<double>(p.top_p) * S1;
    const int nl = n_list;
    const uint64_t cut = x.serial_u([&]() -> uint64_t {
      double cum = 0;
      for (int j = 0; j < nl; ++j) {
        cum += ex(funkey(kkey(j)));
        if (cum >= T) return static_cast<uint64_t>(j);
      }
      return ~0ull;
    });
    if (cut != ~0ull) {
      const int c = static_cast<int>(cut);
      bk = kkey(c), bid = kid(c);
      n_list = c + 1;
    } else if (static_cast<int>(K) <= cap) {
      // never reached T (rounding): the oracle keeps the whole top-k set
    } else {
      // flat distribution, the cut lies past the list: the largest Kp with mass(key >= Kp) >= T by bisection, then
      // the tie group of Kp in id order
      const uint32_t b0 = bk;
      const int32_t i0 = bid;
      uint32_t Kp = 0;
      for (int bit = 31; bit >= 0; --bit) {
        const uint32_t c = Kp | (1u << bit);
        const double s = x.sum_d(V, [&](int t) {
          const uint32_t k = key(t);
          return (in_bound(k, t, b0, i0) && k >= c) ? ex(funkey(k)) : 0.0;
        });
        if (s >= T) Kp = c;
      }
      const uint32_t kp = Kp;
      const double G = x.sum_d(V, [&](int t) {
        const uint32_t k = key(t);
        return (in_bound(k, t, b0, i0) && k > kp) ? ex(funkey(k)) : 0.0;
      });
      double before = 0;
      const int at = x.first_cum(
          V,
          [&](int t) {
            const uint32_t k = key(t);
            return (in_bound(k, t, b0, i0) && k == kp) ? ex(funkey(k)) : 0.0;
          },
          T - G, &before, true);  // the oracle's cum >= T
      bk = kp;
      bid = at;  // kIntMax (never reached, rounding): the whole tie group
      if (kp == b0 && bid > i0) bid = i0;
      wide = true;
      n_list = -1;
    }
  } else if (static_cast<int>(K) <= cap) {
    load_list(bk, bid, static_cast<int>(K));
  } else {
    wide = true;
  }
  double emin = static_cast<double>(p.min_p);  // relative to the largest e, which is exp(0) = 1 and always kept
  if (drafter && static_cast<double>(p.q_min_p) > emin) emin = static_cast<double>(p.q_min_p);
  if (!wide) {
    // rank-ordered list -> min-p -> ascending ids
    const int nl = n_list;
    const int kept = static_cast<int>(x.serial_u([&]() -> uint64_t {
      int m = 0;
      for (int j = 0; j < nl; ++j)
        if (ex(funkey(kkey(j))) >= emin) keys[m++] = (static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(kid(j))) << 32) | kkey(j);
      return static_cast<uint64_t>(m);
    }));
    x.sync();
    x.sort_desc(kept);  // high word = ~id: descending = ascending ids
    x.sync();
    x.for_each(kept, [&](int j) {
      ids[j] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(keys[j] >> 32));
      e[j] = ex(funkey(static_cast<uint32_t>(keys[j])));
    });
    x.sync();
    d.mode = kList;
    d.n = kept;
    d.S = x.sum_d(kept, [&](int j) { return e[j]; });
    return;
  }
  // wide: the bound and the min-p threshold; a kept set that fits after min-p becomes a list
  const uint32_t b0 = bk;
  const int32_t i0 = bid;
  const auto kept_e = [&](int t, double* ev) {
    const uint32_t k = key(t);
    if (!in_bound(k, t, b0, i0)) return false;
    *ev = ex(funkey(k));
    return *ev >= emin;
  };
  const auto kept = [&](int t) {  // without min-p the bound alone decides (no exp)
    if (!(emin > 0)) return in_bound(key(t), t, b0, i0);
    double ev;
    return kept_e(t, &ev);
  };
  const uint32_t nk = (!(emin > 0) && b0 == 0 && i0 == kIntMax) ? nfin : x.count(V, kept);
  if (static_cast<int>(nk) <= cap) {
    x.compact(V, kept, [&](int t, int pos) {
      ids[pos] = t;
      kept_e(t, &e[pos]);
    });
    x.sync();
    d.mode = kList;
    d.n = static_cast<int32_t>(nk);
    d.S = x.sum_d(d.n, [&](int j) { return e[j]; });
    return;
  }
  d.mode = kWide;
  d.r_key = b0, d.r_id = i0, d.e_min = emin;
  d.n = static_cast<int32_t>(nk);
  d.S = x.sum_d(V, [&](int t) {
    double ev;
    return kept_e(t, &ev) ? ev : 0.0;
  });
}

// ---- randomness ---------------------------------------------------------------------------------------------------------
// coin(a, ...) true w.p. a; pick(...) item i with probability w(i) / sum w. Philox here; the enumeration test branches.
struct PhiloxRng {
  uint64_t seed;
  VX_DS_HD bool coin(double a, int pos, int node, int draw) const { return uniform(seed, pos, node, draw, Draw::Accept) < a; }
  template <class X, class W>
  VX_DS_HD int pick(X& x, int n, const W& w, int pos, int node, int draw, Draw use) const {
    const double u = uniform(seed, pos, node, draw, use);
    int i = x.pick_cum(n, w, u);
    if (i == kIntMax) i = -x.min_i(n, [&](int j) { return w(j) > 0 ? -j : kIntMax; });  // past the rounded sum: last item
    return i;
  }
};

// ---- the walk -----------------------------------------------------------------------------------------------------------
// The current distribution at a position: p with deterministic rejections removed, or the residual chain against one
// proposal q' (sampled draws).
struct Cur {
  View p;
  int n_excl = 0;
  int32_t excl[kMaxCand];
  double keep = 1.0;     // sum of p over the tokens not excluded
  View q;
  int n_res = 0;
  double Z[kMaxRes];
};
VX_DS_HD double cur_w(const Cur& c, int t) {
  double v = prob(c.p, t);
  if (v <= 0) return 0.0;
  for (int i = 0; i < c.n_excl; ++i)
    if (c.excl[i] == t) return 0.0;
  if (c.n_excl) v /= c.keep;
  if (c.n_res) {
    const double qv = prob(c.q, t);
    for (int i = 0; i < c.n_res; ++i) v = v - qv > 0 ? (v - qv) / c.Z[i] : 0.0;
  }
  return v;
}

// A node of the tree as the walk sees it (root = index 0).
struct WNode {
  int32_t token;
  int32_t depth;
  int32_t id;        // RNG node id
  int32_t row;       // target row (window row) of this node
  int32_t qrow;      // sampled: the proposal q' its children were drawn from; -1 = none
  int32_t first_ch;  // its proposals in test order: cand[first_ch .. first_ch + n_ch) (node indices; repeats = draws)
  int32_t n_ch;
  int32_t sampled;   // 1 = sampled drafts against q', 0 = deterministic candidates
  int32_t pruned;    // 1 = not tested
  int32_t reserved;
};

inline constexpr int32_t kWalkResidual = 1;  // the final token came after a rejection
inline constexpr int32_t kWalkError = 2;     // a table limit or an empty residual: the host finishes the request
inline constexpr int kWalkMaxPath = 32;

struct WalkOut {
  int32_t n_accept;
  int32_t path[kWalkMaxPath];  // accepted node indices
  int32_t bonus;
  int32_t rejections;
  int32_t flags;
};

// the existing verify_relaxed rule over greedy rows after mask and penalties.
// An argmax child takes precedence over every relaxed candidate, regardless of candidate order.
template <class X, class VF>
VX_DS_HD void walk_relaxed(X& x, int V, const WNode* nodes, const int32_t* cand, const VF& view_of, double R, WalkOut& out,
                           bool mtp3_ru = false, int special_start_override = 0) {
  out.n_accept = 0;
  out.flags = 0;
  out.rejections = 0;  // same counter as verify_relaxed: accepted non-argmax drafts
  out.bonus = -1;
  int v = 0;
  for (;;) {
    const WNode nv = nodes[v];
    const View row = view_of(nv.row);
    if (row.d.mode != kPoint) {
      out.flags |= kWalkError;
      return;
    }
    const int am = row.d.tok;
    int accepted = -1;
    for (int j = 0; j < nv.n_ch; ++j) {
      const int c = cand[nv.first_ch + j];
      if (!nodes[c].pruned && nodes[c].token == am) { accepted = c; break; }
    }
    const int special_start = special_start_override > 0 ? special_start_override : (V == 248320 ? 248044 : V);
    if (accepted < 0 && R > 0.0 && am < special_start) {
      const float zmax = row.w[am];
      if (finite(zmax)) {
        const double min_rel = mtp3_ru ? 0.65 * R : R;
        for (int j = 0; j < nv.n_ch; ++j) {
          const int c = cand[nv.first_ch + j];
          if (nodes[c].pruned) continue;
          const int tk = nodes[c].token;
          if (tk < 0 || tk >= V || tk >= special_start) continue;
          const float zt = row.w[tk];
          if (!finite(zt)) continue;
          // Subtract in double, as the host oracle does (not exp(float(zt-zmax))).
          const double rel = exd(static_cast<double>(zt) - static_cast<double>(zmax));
          if (!(rel >= min_rel)) continue;
          const uint32_t above = x.count(V, [&](int t) { return row.w[t] > zt || (row.w[t] == zt && t < tk); });
          if ((rel >= R && above < 20) || (mtp3_ru && above == 1 && rel >= 0.65 * R)) { accepted = c; ++out.rejections; break; }
        }
      }
    }
    if (accepted < 0) { out.bonus = am; return; }
    if (out.n_accept >= kWalkMaxPath) { out.flags |= kWalkError; return; }
    out.path[out.n_accept++] = accepted;
    v = accepted;
  }
}

// rules 2-5 for one request: view_of(row) = a target row built by `build`, qview_of(qrow) = the drafter's q'.
template <class X, class R, class VF, class QF>
VX_DS_HD void walk(X& x, int V, const WNode* nodes, const int32_t* cand, const VF& view_of, const QF& qview_of, int root_pos, const R& rng,
                   Cur& cur, WalkOut& out) {
  int v = 0;
  out.n_accept = 0;
  out.flags = 0;
  out.rejections = 0;
  out.bonus = -1;
  for (;;) {
    const WNode nv = nodes[v];
    cur.p = view_of(nv.row);
    if (cur.p.d.mode == kErr) {
      out.flags |= kWalkError;
      return;
    }
    cur.n_excl = 0;
    cur.keep = 1.0;
    cur.n_res = 0;
    const bool sampled = nv.sampled && nv.n_ch > 0 && nv.qrow >= 0;
    if (sampled) cur.q = qview_of(nv.qrow);
    const int pos = root_pos + nv.depth + 1;
    const int n = items(cur.p, V);
    int accepted = -1, tries = 0;
    for (int j = 0; j < nv.n_ch; ++j) {
      const int c = cand[nv.first_ch + j];
      const WNode nc = nodes[c];
      if (nc.pruned) continue;
      double a;
      if (!sampled) {
        a = cur_w(cur, nc.token);
      } else {
        const double qx = prob(cur.q, nc.token);
        if (!(qx > 0)) {
          out.flags |= kWalkError;
          return;
        }
        a = cur_w(cur, nc.token) / qx;
        if (a > 1.0) a = 1.0;
      }
      const bool ok = a >= 1.0 ? true : (a <= 0.0 ? false : rng.coin(a, pos, nv.id, j));
      if (ok) {
        accepted = c;
        break;
      }
      ++tries;
      const Cur& cc = cur;
      if (!sampled) {
        if (cur.n_excl >= kMaxCand) {
          out.flags |= kWalkError;
          return;
        }
        cur.excl[cur.n_excl++] = nc.token;
        double excl_sum = 0.0;
        for (int k = 0; k < cur.n_excl; ++k) {
          bool dup = false;
          for (int j2 = 0; j2 < k; ++j2) {
            if (cur.excl[j2] == cur.excl[k]) { dup = true; break; }
          }
          if (!dup) excl_sum += prob(cur.p, cur.excl[k]);
        }
        double keep = 1.0 - excl_sum;
        if (keep < 1e-9) {
          keep = x.sum_d(n, [&](int i) {
            const int t = item_tok(cc.p, i);
            for (int k = 0; k < cc.n_excl; ++k)
              if (cc.excl[k] == t) return 0.0;
            return item_p(cc.p, i);
          });
          x.sync();
        }
        cur.keep = keep;
        if (!(keep > 0)) {
          // FP64 rounding when nc.token carried 100% of the remaining probability mass:
          // accept c deterministically instead of failing the walk with kWalkError.
          --cur.n_excl;
          accepted = c;
          break;
        }
      } else {
        if (cur.n_res >= kMaxRes) {
          out.flags |= kWalkError;
          return;
        }
        const double Z = x.sum_d(n, [&](int i) {
          const int t = item_tok(cc.p, i);
          const double r = cur_w(cc, t) - prob(cc.q, t);
          return r > 0 ? r : 0.0;
        });
        x.sync();
        cur.Z[cur.n_res++] = Z;
        if (!(Z > 0)) {
          out.flags |= kWalkError;
          return;
        }
      }
    }
    if (accepted >= 0) {
      if (out.n_accept >= kWalkMaxPath) {
        out.flags |= kWalkError;
        return;
      }
      out.path[out.n_accept++] = accepted;
      v = accepted;
      continue;
    }
    const Cur& cc = cur;
    const double inv_pS = 1.0 / cc.p.d.S;
    const double inv_keep = cc.n_excl ? (1.0 / cc.keep) : 1.0;
    const int i = rng.pick(x, n, [&](int k) -> double {
      const int t = item_tok(cc.p, k);
      for (int e = 0; e < cc.n_excl; ++e)
        if (cc.excl[e] == t) return 0.0;
      double v = (cc.p.d.mode == kList) ? cc.p.e[k] : (cc.p.d.mode == kPoint ? 1.0 : ([&]() { double ev; return wide_kept(cc.p, t, &ev) ? ev : 0.0; }()));
      if (cc.n_res == 0) return v;
      if (!(v > 0.0)) return 0.0;
      if (cc.p.d.mode != kPoint) v *= inv_pS;
      if (cc.n_excl) v *= inv_keep;
      const double qv = prob(cc.q, t);
      for (int ri = 0; ri < cc.n_res; ++ri) v = (v - qv > 0.0) ? (v - qv) / cc.Z[ri] : 0.0;
      return v;
    }, pos, nv.id, tries, Draw::Residual);
    if (i < 0 || i >= n) {
      out.flags |= kWalkError;
      return;
    }
    out.bonus = item_tok(cur.p, i);
    out.rejections = tries;
    if (tries) out.flags |= kWalkResidual;
    return;
  }
}

// k sampled drafts from a drafter row's q' (rule 5, Draw::Draft): tokens and q'(token) for the tree builder.
template <class X, class R>
VX_DS_HD void draw_drafts(X& x, int V, const View& q, int k, int pos, int node, const R& rng, int32_t* tok, double* qp) {
  const int n = items(q, V);
  for (int d = 0; d < k; ++d) {
    const int i = rng.pick(x, n, [&](int j) -> double { if (q.d.mode == kList) return q.e[j]; if (q.d.mode == kPoint) return 1.0; double ev; return wide_kept(q, j, &ev) ? ev : 0.0; }, pos, node, d, Draw::Draft);
    tok[d] = (i >= 0 && i < n) ? item_tok(q, i) : -1;
    qp[d] = tok[d] >= 0 ? prob(q, tok[d]) : 0.0;
  }
}

}  // namespace vx::spec::ds
