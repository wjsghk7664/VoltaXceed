#pragma once
// Device sampler GPU self-check (declared in dsampler_gpu.h, included into the engine TU by engine_track.cuh).
//   1. rows : random rows (vocabulary 5 / 3000 / the model's, every pipeline option, masks, penalties, small and
//             large kept sets, list and wide forms) built by ds_build and by the host: same form, same kept set,
//             probabilities within 1e-12.
//   2. walks: random trees (deterministic candidates with pruning, sampled drafts drawn from q') walked by ds_walk and
//             by the host with the same Philox draws: same accepted rows and bonus token.
//   3. times: ds_build over R = 1 / 8 / 16 / 32 rows and ds_walk at the model vocabulary (cudaEvent, median), and the
//             bytes the host reads (VerifyOut) against full logits rows.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "spec/dsampler_dev.cuh"
#include "spec/dsampler_gpu.h"
#include "spec/tree.h"

namespace vx::spec {
namespace dsg {
using namespace vx::spec::ds;

inline uint64_t mixu(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
struct Rng {
  uint64_t h;
  uint64_t u() { return h = mixu(h); }
  double d() { return static_cast<double>(u() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return static_cast<int>(u() % static_cast<uint64_t>(n)); }
};

template <class T>
struct DBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DBuf(size_t count) : n(count) {
    if (n) VX_CK_ALLOC(cudaMalloc(&p, n * sizeof(T)));
  }
  ~DBuf() {
    if (p) cudaFree(p);
  }
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  void up(const std::vector<T>& v) {
    if (!v.empty()) VX_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void down(std::vector<T>& v) const {
    if (!v.empty()) VX_CK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

Params rand_params(Rng& r, bool allow_greedy) {
  Params p;
  const float temps[] = {0.f, 0.7f, 1.f, 1.5f};
  p.temperature = temps[allow_greedy ? r.below(4) : 1 + r.below(3)];
  const int32_t ks[] = {0, 1, 3, 20, 40, 2500};
  p.top_k = ks[r.below(6)];
  const float ps[] = {1.f, 0.95f, 0.8f, 0.5f, 0.999f};
  p.top_p = ps[r.below(5)];
  const float mps[] = {0.f, 0.05f, 0.3f};
  p.min_p = mps[r.below(3)];
  if (r.below(2)) p.rep = 1.3f, p.pres = 0.2f, p.freq = 0.1f;
  p.q_min_p = r.below(3) == 0 ? 0.2f : 0.f;
  p.cap = kMaxList;
  p.seed = r.u();
  return p;
}

struct RowSpec {
  std::vector<float> z;
  std::vector<uint32_t> mask;  // empty = none
  std::vector<int32_t> pt, pc;
  int32_t param = 0;
  bool drafter = false;
};

void rand_row(Rng& r, int V, RowSpec& s, bool quant, double scale) {
  s.z.resize(static_cast<size_t>(V));
  for (auto& v : s.z) {
    v = static_cast<float>(scale * (2 * r.d() - 1));
    if (quant) v = static_cast<float>(std::round(v * 2.f) / 2.f);
  }
  if (r.below(3) == 0) {
    s.mask.assign(static_cast<size_t>((V + 31) / 32), 0xffffffffu);
    for (int t = 1; t < V; ++t)
      if (r.below(4) == 0) s.mask[static_cast<size_t>(t >> 5)] &= ~(1u << (t & 31));
  }
  const int np = r.below(3) == 0 ? 0 : 1 + r.below(24);
  for (int k = 0; k < np; ++k) {
    const int32_t t = r.below(V);
    if (std::find(s.pt.begin(), s.pt.end(), t) != s.pt.end()) continue;
    s.pt.push_back(t);
    s.pc.push_back(1 + r.below(4));
  }
}

HostExec& hexec() {
  static HostExec x;
  return x;
}
struct HRow {
  std::vector<float> w;
  std::vector<int32_t> ids;
  std::vector<double> e;
  RowDist d;
  View view() const { return View{d, w.data(), ids.data(), e.data()}; }
};
HRow host_build(const RowSpec& s, const Params& p, int V) {
  HRow h;
  h.w = s.z;
  h.ids.resize(kMaxList);
  h.e.resize(kMaxList);
  build(hexec(), h.w.data(), V, s.mask.empty() ? nullptr : s.mask.data(), s.pt.data(), s.pc.data(), static_cast<int>(s.pt.size()), p, s.drafter,
        h.ids.data(), h.e.data(), h.d);
  return h;
}

// a set of rows on the device, built by ds_build
struct DevRows {
  int V, n;
  DBuf<float> rows;
  DBuf<uint32_t> masks;
  DBuf<int32_t> pt, pc;
  DBuf<BuildJob> jobs;
  DBuf<Params> params;
  DBuf<RowDist> dists;
  DBuf<int32_t> ids;
  DBuf<double> e;
  std::vector<float> zh;
  DevRows(const std::vector<RowSpec>& rs, const std::vector<Params>& ps, int vocab, size_t n_masks, size_t n_pen)
      : V(vocab), n(static_cast<int>(rs.size())), rows(rs.size() * static_cast<size_t>(vocab)), masks(std::max<size_t>(n_masks, 1) * ((vocab + 31) / 32)),
        pt(std::max<size_t>(n_pen, 1)), pc(std::max<size_t>(n_pen, 1)), jobs(rs.size()), params(ps.size()), dists(rs.size()),
        ids(rs.size() * kMaxList), e(rs.size() * kMaxList) {
    std::vector<uint32_t> mh;
    std::vector<int32_t> pth, pch;
    std::vector<BuildJob> jh;
    zh.reserve(rs.size() * static_cast<size_t>(V));
    for (size_t i = 0; i < rs.size(); ++i) {
      const RowSpec& s = rs[i];
      zh.insert(zh.end(), s.z.begin(), s.z.end());
      BuildJob j{};
      j.row = static_cast<int32_t>(i);
      j.mask = -1;
      if (!s.mask.empty()) {
        j.mask = static_cast<int32_t>(mh.size() / ((V + 31) / 32));
        mh.insert(mh.end(), s.mask.begin(), s.mask.end());
      }
      j.pen_off = static_cast<int32_t>(pth.size());
      j.pen_n = static_cast<int32_t>(s.pt.size());
      pth.insert(pth.end(), s.pt.begin(), s.pt.end());
      pch.insert(pch.end(), s.pc.begin(), s.pc.end());
      j.param = s.param;
      j.drafter = s.drafter ? 1 : 0;
      j.out = static_cast<int32_t>(i);
      jh.push_back(j);
    }
    rows.up(zh);
    masks.up(mh);
    pt.up(pth);
    pc.up(pch);
    jobs.up(jh);
    params.up(ps);
  }
  void reload() { rows.up(zh); }
  void build(cudaStream_t s = nullptr) {
    ds_build<<<n, kBuildBlock, 0, s>>>(jobs.p, params.p, rows.p, V, masks.p, pt.p, pc.p, dists.p, ids.p, e.p, kMaxList);
    VX_CK(cudaGetLastError());
  }
  RowSet set() const { return RowSet{dists.p, rows.p, ids.p, e.p, nullptr, kMaxList, V}; }
};

// device row r against the host row: form, kept set, probabilities
struct RowCmp {
  int64_t rows = 0, point = 0, list = 0, wide = 0, err = 0, bad = 0;
  double max_diff = 0;
};
void compare_rows(const std::vector<RowSpec>& rs, const std::vector<Params>& ps, const DevRows& dr, RowCmp& c, const char* tag) {
  std::vector<RowDist> dd(rs.size());
  dr.dists.down(dd);
  std::vector<int32_t> ids(rs.size() * kMaxList);
  std::vector<double> e(rs.size() * kMaxList);
  dr.ids.down(ids);
  dr.e.down(e);
  for (size_t i = 0; i < rs.size(); ++i) {
    const HRow h = host_build(rs[i], ps[static_cast<size_t>(rs[i].param)], dr.V);
    const RowDist& g = dd[i];
    ++c.rows;
    c.point += h.d.mode == kPoint, c.list += h.d.mode == kList, c.wide += h.d.mode == kWide, c.err += h.d.mode == kErr;
    bool ok = g.mode == h.d.mode && g.n == h.d.n;
    double md = 0;
    if (ok && h.d.mode == kPoint) ok = g.tok == h.d.tok;
    if (ok && h.d.mode == kList)
      for (int k = 0; k < h.d.n && ok; ++k) {
        ok = ids[i * kMaxList + static_cast<size_t>(k)] == h.ids[static_cast<size_t>(k)];
        md = std::max(md, std::fabs(e[i * kMaxList + static_cast<size_t>(k)] / g.S - h.e[static_cast<size_t>(k)] / h.d.S));
      }
    if (ok && h.d.mode == kWide) {
      ok = g.r_key == h.d.r_key && g.r_id == h.d.r_id && g.e_min == h.d.e_min;
      md = std::fabs(g.S - h.d.S) / h.d.S;
    }
    if (!ok || md > 1e-12) {
      if (c.bad < 5)
        std::printf("    %s row %zu mismatch: mode %d/%d n %d/%d tok %d/%d S %.17g/%.17g max|dp| %.3g (T %g k %d p %g minp %g qminp %g drafter %d)\n", tag, i,
                    g.mode, h.d.mode, g.n, h.d.n, g.tok, h.d.tok, g.S, h.d.S, md, ps[static_cast<size_t>(rs[i].param)].temperature,
                    ps[static_cast<size_t>(rs[i].param)].top_k, ps[static_cast<size_t>(rs[i].param)].top_p, ps[static_cast<size_t>(rs[i].param)].min_p,
                    ps[static_cast<size_t>(rs[i].param)].q_min_p, rs[i].drafter ? 1 : 0);
      ++c.bad;
    }
    c.max_diff = std::max(c.max_diff, md);
  }
}

// ---- part 2: random trees -------------------------------------------------------------------------------------------
struct WalkSet {
  std::vector<RowSpec> trows, qrows;
  std::vector<HRow> th, qh;     // host builds (candidate choice, draws, the host walk)
  std::vector<Params> params;
  std::vector<WNode> nodes;
  std::vector<int32_t> cand;
  std::vector<WalkJob> jobs;
};

void make_trial(Rng& r, int V, WalkSet& ws, bool relaxed = false) {
  Params p = rand_params(r, true);
  if (relaxed) {
    p.temperature = 0.f;
    constexpr float levels[] = {0.f, 0.1f, 0.3f, 1.f};
    p.relax_r = levels[r.below(4)];
  }
  const int pi = static_cast<int>(ws.params.size());
  ws.params.push_back(p);
  const int node0 = static_cast<int>(ws.nodes.size()), cand0 = static_cast<int>(ws.cand.size());
  const int root_pos = 100 + r.below(1000);
  std::vector<float> base(static_cast<size_t>(V));
  const double scale = 2.0 + 6.0 * r.d();
  for (auto& v : base) v = static_cast<float>(scale * (2 * r.d() - 1));
  struct N {
    WNode w;
    std::vector<int32_t> ch;
  };
  std::vector<N> loc;
  const auto add_node = [&](int32_t token, int32_t depth) {
    N n{};
    n.w.token = token;
    n.w.depth = depth;
    n.w.id = static_cast<int32_t>(loc.size());
    n.w.qrow = -1;
    RowSpec s;
    s.z = base;
    for (auto& v : s.z) v += static_cast<float>(1.5 * (2 * r.d() - 1));
    if (r.below(4) == 0) {
      s.mask.assign(static_cast<size_t>((V + 31) / 32), 0xffffffffu);
      for (int t = 1; t < V; ++t)
        if (r.below(5) == 0) s.mask[static_cast<size_t>(t >> 5)] &= ~(1u << (t & 31));
    }
    if (p.rep != 1.f)
      for (int k = 0; k < 8; ++k) {
        const int32_t t = r.below(V);
        if (std::find(s.pt.begin(), s.pt.end(), t) == s.pt.end()) s.pt.push_back(t), s.pc.push_back(1 + r.below(3));
      }
    s.param = pi;
    n.w.row = static_cast<int32_t>(ws.trows.size());
    ws.th.push_back(host_build(s, p, V));
    ws.trows.push_back(std::move(s));
    loc.push_back(std::move(n));
    return static_cast<int32_t>(loc.size()) - 1;
  };
  add_node(r.below(V), 0);
  const int max_nodes = 2 + r.below(14);
  for (size_t v = 0; v < loc.size() && static_cast<int>(loc.size()) < max_nodes; ++v) {
    if (loc[v].w.depth >= 4 || r.below(5) == 0) continue;
    const bool sampled = p.temperature > 0.f && r.below(2);
    const int k = 1 + r.below(3);
    if (!sampled) {
      std::vector<int32_t> picks;  // chosen before add_node grows ws.th
      {
        const View hv = ws.th[static_cast<size_t>(loc[v].w.row)].view();
        const int n = items(hv, V);
        if (relaxed) {
          std::vector<int32_t> rank(static_cast<size_t>(V));
          for (int t = 0; t < V; ++t) rank[static_cast<size_t>(t)] = t;
          std::partial_sort(rank.begin(), rank.begin() + std::min(V, 21), rank.end(), [&](int a, int b) {
            return hv.w[a] > hv.w[b] || (hv.w[a] == hv.w[b] && a < b);
          });
          for (int c = 0; c < k; ++c) picks.push_back(rank[static_cast<size_t>(r.below(std::min(V, 21)))]);
        } else {
          for (int c = 0; c < k; ++c) picks.push_back((r.below(3) && n > 0) ? item_tok(hv, r.below(std::min(n, 4))) : r.below(V));
        }
      }
      for (int c = 0; c < k && static_cast<int>(loc.size()) < max_nodes; ++c) {
        const int32_t tok = picks[static_cast<size_t>(c)];
        bool dup = false;
        for (int32_t ch : loc[v].ch) dup = dup || loc[static_cast<size_t>(ch)].w.token == tok;
        if (dup) continue;
        const int32_t ci = add_node(tok, loc[v].w.depth + 1);
        loc[static_cast<size_t>(ci)].w.pruned = r.below(7) == 0 ? 1 : 0;
        loc[v].ch.push_back(ci);
      }
    } else {
      RowSpec q;
      q.z = ws.trows[static_cast<size_t>(loc[v].w.row)].z;
      for (auto& x : q.z) x += static_cast<float>(1.0 * (2 * r.d() - 1));
      q.mask = ws.trows[static_cast<size_t>(loc[v].w.row)].mask;
      q.pt = ws.trows[static_cast<size_t>(loc[v].w.row)].pt;
      q.pc = ws.trows[static_cast<size_t>(loc[v].w.row)].pc;
      q.param = pi;
      q.drafter = true;
      HRow qh = host_build(q, p, V);
      if (qh.d.mode == kErr) continue;
      int32_t tk[kMaxCand];
      double qp[kMaxCand];
      const PhiloxRng rng{p.seed};
      draw_drafts(hexec(), V, qh.view(), k, root_pos + loc[v].w.depth + 1, loc[v].w.id, rng, tk, qp);
      loc[v].w.sampled = 1;
      loc[v].w.qrow = static_cast<int32_t>(ws.qrows.size());
      ws.qh.push_back(std::move(qh));
      ws.qrows.push_back(std::move(q));
      for (int d = 0; d < k; ++d) {
        int32_t ci = -1;
        for (int32_t ch : loc[v].ch)
          if (loc[static_cast<size_t>(ch)].w.token == tk[d]) ci = ch;
        if (ci < 0) ci = add_node(tk[d], loc[v].w.depth + 1);
        loc[v].ch.push_back(ci);  // the draw sequence keeps repeats
      }
    }
  }
  for (auto& n : loc) {
    n.w.first_ch = static_cast<int32_t>(ws.cand.size()) - cand0;
    n.w.n_ch = static_cast<int32_t>(n.ch.size());
    ws.cand.insert(ws.cand.end(), n.ch.begin(), n.ch.end());
    ws.nodes.push_back(n.w);
  }
  WalkJob j{};
  j.req = static_cast<int32_t>(ws.jobs.size());
  j.node0 = node0;
  j.cand0 = cand0;
  j.root_pos = root_pos;
  j.param = pi;
  ws.jobs.push_back(j);
}

// host views by slot (a plain functor: the host walk is a __host__ __device__ template)
struct ViewTable {
  const View* v;
  VX_DS_HD View operator()(int r) const { return v[r]; }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

// one sample of the target-distribution test per block: drafts (device Philox draws from q', or the fixed candidates), the walk at the
// node, the first token out
__global__ void __launch_bounds__(kBlock) chi_kernel(Params p, int ndraw, const int32_t* det, int ndet, RowSet tgt, RowSet qs, int root_pos,
                                                     int32_t* out) {
  __shared__ DevExec<kBlock>::Smem sm;
  DevExec<kBlock> x(sm);
  const PhiloxRng rng{p.seed + blockIdx.x};
  WNode nodes[kMaxCand + 1];
  int32_t cand[kMaxCand];
  int nn = 1, nc = 0;
  nodes[0] = WNode{};
  nodes[0].row = 0;
  nodes[0].qrow = ndraw > 0 ? 0 : -1;
  nodes[0].sampled = ndraw > 0 ? 1 : 0;
  int32_t toks[kMaxCand];
  if (ndraw > 0) {
    double qp[kMaxCand];
    draw_drafts(x, tgt.V, qs.view(0), ndraw, root_pos + 1, 0, rng, toks, qp);
  } else {
    for (int i = 0; i < ndet; ++i) toks[i] = det[i];
  }
  const int nt = ndraw > 0 ? ndraw : ndet;
  for (int i = 0; i < nt; ++i) {  // repeats merge into one child, the test order keeps them
    int c = -1;
    for (int j = 1; j < nn; ++j)
      if (nodes[j].token == toks[i]) c = j;
    if (c < 0) {
      c = nn++;
      nodes[c] = WNode{};
      nodes[c].token = toks[i];
      nodes[c].depth = 1;
      nodes[c].id = c;
      nodes[c].row = 0;  // never walked into: its row is not needed (the walk stops after the first position)
      nodes[c].qrow = -1;
    }
    cand[nc++] = c;
  }
  nodes[0].first_ch = 0;
  nodes[0].n_ch = nc;
  // walk only the first position: children have no proposals of their own, so an accepted child ends with its own
  // bonus draw - the first token out is the child's token either way
  Cur cur;
  WalkOut w;
  walk(x, tgt.V, nodes, cand, [&](int r) { return tgt.view(r); }, [&](int r) { return qs.view(r); }, root_pos, rng, cur, w);
  if (threadIdx.x == 0) out[blockIdx.x] = (w.flags & kWalkError) ? -1 : (w.n_accept > 0 ? nodes[w.path[0]].token : w.bonus);
}

}  // namespace dsg

std::vector<int32_t> dsampler_chi_tokens(const DsChiArgs& a) {
  using namespace dsg;
  if (a.draws < 0 || a.draws > kMaxCand) fail("dsampler: draws {} out of [0, {}]", a.draws, kMaxCand);
  if (a.det.size() > static_cast<size_t>(kMaxCand)) fail("dsampler: det size {} > {}", a.det.size(), kMaxCand);
  const int V = static_cast<int>(a.target.size());
  Params p;
  p.temperature = a.temperature, p.top_k = a.top_k, p.top_p = a.top_p, p.min_p = a.min_p, p.q_min_p = a.q_min_p;
  p.rep = a.rep, p.pres = a.pres, p.freq = a.freq, p.seed = a.seed;
  std::vector<RowSpec> rs(2);
  rs[0].z = a.target;
  rs[1].z = a.drafter;
  for (auto& r : rs) r.pt = a.pen_tok, r.pc = a.pen_cnt;
  rs[1].drafter = true;
  DevRows tg({rs[0]}, {p}, V, 0, a.pen_tok.size());
  DevRows dq({rs[1]}, {p}, V, 0, a.pen_tok.size());
  tg.build();
  dq.build();
  DBuf<int32_t> det(std::max<size_t>(a.det.size(), 1));
  det.up(a.det);
  DBuf<int32_t> out(static_cast<size_t>(a.samples));
  chi_kernel<<<static_cast<unsigned>(a.samples), kBlock>>>(p, a.draws, det.p, static_cast<int>(a.det.size()), tg.set(), dq.set(), a.root_pos, out.p);
  VX_CK(cudaGetLastError());
  VX_CK(cudaDeviceSynchronize());
  std::vector<int32_t> h(static_cast<size_t>(a.samples));
  out.down(h);
  return h;
}

int dsampler_gpu_check(const DsCheckArgs& a) {
  using namespace dsg;
  int fails = 0;
  Rng r{a.seed * 0x9E37u + 17};
  std::printf("device sampler GPU check (build block %d, walk block %d threads, list cap %d)\n", kBuildBlock, kBlock, kMaxList);
  // ---- 1. rows
  {
    const int Vs[] = {5, 3000, a.vocab};
    for (int vi = 0; vi < 3; ++vi) {
      const int V = Vs[vi];
      const int n = vi == 2 ? std::max(a.rows / 6, 8) : a.rows;
      std::vector<RowSpec> rs(static_cast<size_t>(n));
      std::vector<Params> ps;
      size_t nm = 0, np = 0;
      for (auto& s : rs) {
        ps.push_back(rand_params(r, true));
        s.param = static_cast<int32_t>(ps.size()) - 1;
        s.drafter = ps.back().q_min_p > 0 && r.below(2);
        rand_row(r, V, s, r.below(2) == 0, r.below(2) ? 3.0 : 12.0);
        nm += s.mask.empty() ? 0 : 1;
        np += s.pt.size();
      }
      DevRows dr(rs, ps, V, nm, np);
      dr.build();
      VX_CK(cudaDeviceSynchronize());
      RowCmp c;
      compare_rows(rs, ps, dr, c, "rows");
      std::printf("  [%s] build, vocabulary %d: %lld rows (point %lld, list %lld, wide %lld, masked-out %lld), %lld mismatched, max|dp| %.3g\n",
                  c.bad ? "FAIL" : "pass", V, static_cast<long long>(c.rows), static_cast<long long>(c.point), static_cast<long long>(c.list),
                  static_cast<long long>(c.wide), static_cast<long long>(c.err), static_cast<long long>(c.bad), c.max_diff);
      fails += c.bad ? 1 : 0;
    }
  }
  // ---- 2. walks
  {
    const int Vs[] = {3000, a.vocab};
    for (int vi = 0; vi < 2; ++vi) {
      const int V = Vs[vi];
      const int n = vi == 1 ? std::max(a.walks / 8, 8) : a.walks;
      WalkSet ws;
      for (int k = 0; k < n; ++k) make_trial(r, V, ws, k % 3 == 0);
      DevRows dt(ws.trows, ws.params, V, ws.trows.size(), ws.trows.size() * 8);
      std::vector<RowSpec> qr = ws.qrows;
      if (qr.empty()) qr.push_back(ws.trows[0]);
      DevRows dq(qr, ws.params, V, qr.size(), qr.size() * 8);
      dt.build();
      dq.build();
      DBuf<WNode> nd(ws.nodes.size());
      DBuf<int32_t> cd(std::max<size_t>(ws.cand.size(), 1));
      DBuf<WalkJob> jb(ws.jobs.size());
      DBuf<DeviceWalkOut> out(ws.jobs.size());
      nd.up(ws.nodes);
      cd.up(ws.cand);
      jb.up(ws.jobs);
      ds_walk<<<static_cast<int>(ws.jobs.size()), kBlock>>>(jb.p, nd.p, cd.p, dt.params.p, dt.set(), dq.set(), out.p);
      VX_CK(cudaGetLastError());
      VX_CK(cudaDeviceSynchronize());
      std::vector<DeviceWalkOut> got(ws.jobs.size());
      out.down(got);
      int64_t bad = 0, accepted = 0, residual = 0, host_flag = 0;
      std::vector<View> tv, qv;
      for (const auto& h : ws.th) tv.push_back(h.view());
      for (const auto& h : ws.qh) qv.push_back(h.view());
      if (qv.empty()) qv.push_back(View{});
      for (size_t k = 0; k < ws.jobs.size(); ++k) {
        const WalkJob& j = ws.jobs[k];
        const WNode* nn = ws.nodes.data() + j.node0;
        Cur cur;
        WalkOut w{};
        const Params& p = ws.params[static_cast<size_t>(j.param)];
        if (p.relax_r >= 0.f) {
          // Compare against the existing host relaxed-verify oracle, independently of walk_relaxed.
          const size_t end = k + 1 < ws.jobs.size() ? static_cast<size_t>(ws.jobs[k + 1].node0) : ws.nodes.size();
          DraftTree tree;
          tree.nodes.resize(end - static_cast<size_t>(j.node0));
          for (size_t v = 0; v < tree.nodes.size(); ++v) {
            auto& dn = tree.nodes[v];
            dn.token = nn[v].token;
            dn.pruned = nn[v].pruned != 0;
            for (int q = 0; q < nn[v].n_ch; ++q) dn.order.push_back(ws.cand[static_cast<size_t>(j.cand0 + nn[v].first_ch + q)]);
          }
          const auto ref = verify_relaxed(tree, [&](int32_t v) { return ws.th[static_cast<size_t>(nn[v].row)].w; }, p.relax_r);
          w.n_accept = static_cast<int32_t>(ref.path.size());
          for (int q = 0; q < w.n_accept; ++q) w.path[q] = ref.path[static_cast<size_t>(q)];
          w.bonus = ref.tokens.back();
          w.rejections = ref.rejections;
        } else {
          walk(hexec(), V, nn, ws.cand.data() + j.cand0, ViewTable{tv.data()}, ViewTable{qv.data()}, j.root_pos,
               PhiloxRng{p.seed}, cur, w);
        }
        const exec::VerifyOut& g = got[k].verify;
        bool ok = g.n_accept == w.n_accept && g.bonus == w.bonus && ((g.flags & exec::kVerifyHost) != 0) == ((w.flags & kWalkError) != 0);
        ok = ok && got[k].relaxed == (p.relax_r >= 0.f ? w.rejections : 0);
        for (int q = 0; ok && q < w.n_accept; ++q) ok = g.path[q] == nn[w.path[q]].row;
        accepted += w.n_accept;
        residual += (w.flags & kWalkResidual) ? 1 : 0;
        host_flag += (w.flags & kWalkError) ? 1 : 0;
        if (!ok) {
          if (bad < 5)
            std::printf("    walk %zu mismatch: n_accept %d/%d bonus %d/%d flags %u/%d\n", k, g.n_accept, w.n_accept, g.bonus, w.bonus, g.flags, w.flags);
          ++bad;
        }
      }
      std::printf("  [%s] walk, vocabulary %d: %zu trees (%zu nodes, %zu sampled q' rows), accepted %lld, finished after a rejection %lld, host fallback %lld, %lld mismatched\n",
                  bad ? "FAIL" : "pass", V, ws.jobs.size(), ws.nodes.size(), ws.qrows.size(), static_cast<long long>(accepted),
                  static_cast<long long>(residual), static_cast<long long>(host_flag), static_cast<long long>(bad));
      fails += bad ? 1 : 0;
    }
  }
  // ---- 3. times at the model vocabulary
  {
    const int V = a.vocab;
    struct Cfg {
      const char* name;
      float T;
      int32_t k;
      float p;
      bool grammar;
    };
    const Cfg cfgs[] = {{"greedy", 0.f, 0, 1.f, false}, {"prob T0.7 k20 p0.95", 0.7f, 20, 0.95f, false}, {"prob T1 (no truncation)", 1.f, 0, 1.f, false},
                        {"grammar + prob", 0.7f, 20, 0.95f, true}};
    std::printf("  times (vocabulary %d, median of %d): build = ds_build over R rows; walk = one request, chain of R-1 deterministic candidates (argmax, all accepted)\n",
                V, a.reps);
    std::printf("  | sampler | R | build us | walk us | host reads (VerifyOut) | full logits rows |\n|---|---|---|---|---|---|\n");
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    struct EvGuard {
      cudaEvent_t &a, &b, &c;
      ~EvGuard() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
        if (c) cudaEventDestroy(c);
      }
    } ev_guard{e0, e1, e2};
    VX_CK(cudaEventCreate(&e0));
    VX_CK(cudaEventCreate(&e1));
    VX_CK(cudaEventCreate(&e2));
    for (const auto& cf : cfgs)
      for (int R : {1, 8, 16, 32}) {
        std::vector<RowSpec> rs(static_cast<size_t>(R));
        Params p;
        p.temperature = cf.T, p.top_k = cf.k, p.top_p = cf.p, p.seed = 5;
        std::vector<Params> ps{p};
        size_t nm = 0;
        std::vector<float> base(static_cast<size_t>(V));
        for (auto& v : base) v = static_cast<float>(4.0 * (2 * r.d() - 1));
        for (auto& s : rs) {
          s.z = base;
          for (auto& v : s.z) v += static_cast<float>(2.0 * (2 * r.d() - 1));
          if (cf.grammar) {
            s.mask.assign(static_cast<size_t>((V + 31) / 32), 0u);
            for (int t = 0; t < V; ++t)
              if (r.below(2)) s.mask[static_cast<size_t>(t >> 5)] |= 1u << (t & 31);
            s.mask[0] |= 1u;
            ++nm;
          }
        }
        // chain: node i's candidate = the argmax of row i (host build) -> every candidate accepted under greedy
        WalkSet ws;
        for (int i = 0; i < R; ++i) {
          WNode w{};
          w.depth = i;
          w.id = i;
          w.row = i;
          w.qrow = -1;
          w.first_ch = i;
          w.n_ch = i + 1 < R ? 1 : 0;
          ws.nodes.push_back(w);
          if (i + 1 < R) ws.cand.push_back(i + 1);
        }
        for (int i = 1; i < R; ++i) {
          RowSpec s0 = rs[static_cast<size_t>(i - 1)];
          s0.param = 0;
          const HRow h = host_build(s0, p, V);
          int32_t best = 0;
          if (h.d.mode == kPoint) best = h.d.tok;
          if (h.d.mode == kList)
            for (int q = 1, b = 0; q <= h.d.n; ++q)
              if (q == h.d.n) best = h.ids[static_cast<size_t>(b)];
              else if (h.e[static_cast<size_t>(q)] > h.e[static_cast<size_t>(b)]) b = q;
          ws.nodes[static_cast<size_t>(i)].token = best;
        }
        WalkJob j{};
        j.root_pos = 1000;
        DevRows dr(rs, ps, V, nm, 0);
        DBuf<WNode> nd(ws.nodes.size());
        DBuf<int32_t> cd(std::max<size_t>(ws.cand.size(), 1));
        DBuf<WalkJob> jb(1);
        DBuf<DeviceWalkOut> out(1);
        nd.up(ws.nodes);
        cd.up(ws.cand);
        jb.up({j});
        std::vector<double> tb, tw;
        for (int rep = 0; rep < a.reps + 2; ++rep) {
          dr.reload();
          VX_CK(cudaEventRecord(e0));
          dr.build();
          VX_CK(cudaEventRecord(e1));
          ds_walk<<<1, kBlock>>>(jb.p, nd.p, cd.p, dr.params.p, dr.set(), dr.set(), out.p);
          VX_CK(cudaEventRecord(e2));
          VX_CK(cudaEventSynchronize(e2));
          float m1 = 0, m2 = 0;
          VX_CK(cudaEventElapsedTime(&m1, e0, e1));
          VX_CK(cudaEventElapsedTime(&m2, e1, e2));
          if (rep >= 2) tb.push_back(1000.0 * m1), tw.push_back(1000.0 * m2);
        }
        std::printf("  | %s | %d | %.1f | %.1f | %zu B | %.1f MB |\n", cf.name, R, median(tb), median(tw), sizeof(DeviceWalkOut),
                    static_cast<double>(R) * V * 4 / 1e6);
      }
  }
  std::printf("device sampler GPU check: %s (%d failing part%s)\n", fails ? "FAILED" : "all passed", fails, fails == 1 ? "" : "s");
  return fails;
}

}  // namespace vx::spec
