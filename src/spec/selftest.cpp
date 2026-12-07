// S2 distribution tests by exact enumeration: a small-vocabulary toy
// target and drafter where every random choice is enumerated with its probability, so the output distribution of a
// speculative window (drafting + verification + the target continuing to a fixed length) is computed exactly and
// compared with the target's own autoregressive distribution. Pass = every sequence within 1e-12. Broken variants
// (sampled drafts pruned by routing; acceptance with q instead of q') must fail, with exact probabilities 0.55 and 5/9.
#include "spec/selftest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "spec/dsampler.h"
#include "spec/enumerate.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::spec {
namespace {

using Seq = std::vector<int32_t>;

// ---- toy models --------------------------------------------------------------------------------------------------
uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
struct Toy {
  int32_t V = 5;
  uint64_t salt = 1;
  float scale = 2.5f;
  std::vector<float> logits(const Seq& ctx) const {  // the token after ctx
    uint64_t h = salt;
    for (int32_t t : ctx) h = mix(h ^ static_cast<uint64_t>(t + 17));
    std::vector<float> z(static_cast<size_t>(V));
    for (int32_t t = 0; t < V; ++t)
      z[static_cast<size_t>(t)] = scale * (static_cast<float>(mix(h + static_cast<uint64_t>(t)) >> 40) / 16777216.f * 2.f - 1.f);
    return z;
  }
};

// toy grammar: right after token s, token (s + 1) % V is forbidden (state = last token + 1, 0 = start)
class ToyGrammar final : public Grammar {
 public:
  explicit ToyGrammar(int32_t v) : v_(v) {}
  uint64_t start() const override { return 0; }
  void allowed(uint64_t state, std::vector<uint8_t>& ok) const override {
    ok.assign(static_cast<size_t>(v_), 1);
    if (state > 0) ok[static_cast<size_t>(static_cast<int32_t>(state) % v_)] = 0;
  }
  uint64_t advance(uint64_t, int32_t token) const override { return static_cast<uint64_t>(token) + 1; }

 private:
  int32_t v_;
};

struct Case {
  std::string name;
  SamplerConfig cfg;
  TreePolicy pol;
  bool exact_drafter = false;   // drafter logits = target logits
  float drafter_noise = 0.6f;
  int32_t length = 4;           // tokens compared (window + continuation)
  bool expect_fail = false;
  bool prune_sampled_by_routing = false;  // fault: drop sampled drafts whose token is not "resident"
  bool accept_with_raw_q = false;         // fault: accept with q before top-k / top-p / min-p instead of q'
  bool prune_det_by_routing = false;      // allowed: deterministic candidates dropped by routing
  bool prune_all_at_root = false;         // allowed: every candidate of the root dropped (p at the root)
  bool specfit = false;                   // allowed: SpecFit prefix choice (deterministic)
  bool device = false;                    // drafting draws, target rows and the walk by the device sampler code
  int32_t cap = ds::kMaxList;             // device sampler list capacity (small: the wide form)
};

struct Outcome {
  double max_diff = 0, mass = 0, p_full = 0, p_first_reject = 0, mean_tokens = 0;
  int64_t leaves = 0, seqs = 0;
};

// The toy world of one case: prompt, root, sampler state, the "routing" residency, drafter logits.
struct World {
  const Case& c;
  Toy target, noise;
  int32_t V = 5;
  Seq prompt{1, 3, 1, 2};
  int32_t root_token = 4, root_pos = 4;
  SamplerState root_st;
  std::vector<uint8_t> resident{1, 1, 0, 1, 0};  // "routing": tokens whose rows would not miss
  explicit World(const Case& cs) : c(cs) {
    target.salt = 0x5EED;
    noise.salt = 0xD8AF7;
    V = target.V;
    root_pos = static_cast<int32_t>(prompt.size());
    SamplerState st0;
    st0.base = std::make_shared<std::vector<int32_t>>(prompt);
    st0.nbase = prompt.size();
    if (c.cfg.grammar) {
      st0.grammar_state = c.cfg.grammar->start();
      for (int32_t t : prompt) st0.grammar_state = c.cfg.grammar->advance(st0.grammar_state, t);
    }
    root_st = advance(st0, c.cfg, root_token);
  }
  static Seq ctx_of(const SamplerState& s) {
    Seq ctx;
    for (size_t k = 0; k < s.size(); ++k) ctx.push_back(s.at(k));
    return ctx;
  }
  std::vector<float> drafter_logits(const Seq& ctx) const {
    auto z = target.logits(ctx);
    if (c.exact_drafter) return z;
    const auto n = noise.logits(ctx);
    for (size_t i = 0; i < z.size(); ++i) z[i] += c.drafter_noise * n[i];
    return z;
  }
  SamplerState state_of(const DraftTree& t, int32_t i) const {
    std::vector<int32_t> path;
    for (int32_t k = i; k > 0; k = t.nodes[static_cast<size_t>(k)].parent) path.push_back(t.nodes[static_cast<size_t>(k)].token);
    SamplerState s = root_st;
    for (size_t k = path.size(); k-- > 0;) s = advance(s, c.cfg, path[k]);
    return s;
  }
};

// the target's own autoregressive distribution over `length` tokens after the root (the oracle sampler)
std::map<Seq, double> reference(const Case& c, const World& W) {
  std::map<Seq, double> ref;
  std::function<void(const SamplerState&, Seq&, double)> rec = [&](const SamplerState& s, Seq& acc, double pr) {
    if (static_cast<int32_t>(acc.size()) == c.length) {
      ref[acc] += pr;
      return;
    }
    const auto z = W.target.logits(World::ctx_of(s));
    const Dist p = make_dist(z.data(), W.V, c.cfg, s);
    for (size_t i = 0; i < p.size(); ++i) {
      acc.push_back(p.tok[i]);
      rec(advance(s, c.cfg, p.tok[i]), acc, pr * p.p[i]);
      acc.pop_back();
    }
  };
  Seq acc;
  rec(W.root_st, acc, 1.0);
  return ref;
}

// max |difference| between the case's output distribution and the reference, over the union of sequences
void compare(const std::map<Seq, double>& ref, const std::map<Seq, double>& got, Outcome& o) {
  for (const auto& [sq, pr] : got) o.mass += pr;
  std::map<Seq, int> keys;
  for (const auto& [sq, pr] : ref) keys[sq] = 1;
  for (const auto& [sq, pr] : got) keys[sq] = 1;
  for (const auto& [sq, one] : keys) {
    const double x = ref.count(sq) ? ref.at(sq) : 0.0, y = got.count(sq) ? got.at(sq) : 0.0;
    o.max_diff = std::max(o.max_diff, std::fabs(x - y));
  }
  o.seqs = static_cast<int64_t>(keys.size());
}

Outcome run_case_device(const Case& c);

Outcome run_case(const Case& c) {
  if (c.device) return run_case_device(c);
  const World W(c);
  const Toy& target = W.target;
  const int32_t V = W.V;
  const int32_t root_token = W.root_token, root_pos = W.root_pos;
  const SamplerConfig& cfg = c.cfg;
  const SamplerState& root_st = W.root_st;
  const std::vector<uint8_t>& resident = W.resident;
  const auto ctx_of = [](const SamplerState& s) { return World::ctx_of(s); };
  const auto drafter_logits = [&](const Seq& ctx) { return W.drafter_logits(ctx); };
  const auto state_of = [&](const DraftTree& t, int32_t i) { return W.state_of(t, i); };
  const std::map<Seq, double> ref = reference(c, W);

  std::map<Seq, double> got;
  Outcome o;
  Seq last_out;
  int32_t last_tokens = 0;
  bool last_full = false, last_first_reject = false;
  const auto run = [&](Decider& dec) {
    const DrafterFn drafter = [&](const DraftTree& t, const std::vector<int32_t>& nodes, std::vector<Dist>& qs) {
      qs.clear();
      for (int32_t i : nodes) {
        const SamplerState s = state_of(t, i);
        const auto z = drafter_logits(ctx_of(s));
        qs.push_back(make_dist(z.data(), V, cfg, s));
      }
    };
    DraftTree t = build_tree(root_token, root_pos, c.pol, drafter, dec);
    if (c.prune_det_by_routing || c.prune_all_at_root)
      for (size_t i = 1; i < t.nodes.size(); ++i) {
        const auto& n = t.nodes[i];
        if (n.pruned) continue;
        const bool drop = c.prune_all_at_root ? n.parent == 0 : !resident[static_cast<size_t>(n.token)];
        if (drop) t.prune(static_cast<int32_t>(i));
      }
    if (c.specfit) specfit_select(t, [](int32_t n) { return 1.0 + 0.35 * n; });
    if (c.prune_sampled_by_routing)  // the fault: bypasses DraftTree::prune's guard on purpose
      for (size_t i = 1; i < t.nodes.size(); ++i)
        if (!resident[static_cast<size_t>(t.nodes[i].token)]) {
          std::vector<int32_t> stk{static_cast<int32_t>(i)};
          while (!stk.empty()) {
            const int32_t k = stk.back();
            stk.pop_back();
            t.nodes[static_cast<size_t>(k)].pruned = true;
            for (int32_t ch : t.nodes[static_cast<size_t>(k)].children) stk.push_back(ch);
          }
        }
    if (c.accept_with_raw_q)  // the fault: stored q' replaced by q before top-k / top-p / min-p
      for (size_t i = 0; i < t.nodes.size(); ++i) {
        auto& n = t.nodes[i];
        if (n.kind != ProposalMode::Sampled || n.order.empty()) continue;
        const SamplerState s = state_of(t, static_cast<int32_t>(i));
        const auto z = drafter_logits(ctx_of(s));
        SamplerConfig raw = cfg;
        raw.top_k = 0, raw.top_p = 1.f, raw.min_p = 0.f;
        n.qref = t.arena.store(make_dist(z.data(), V, raw, s), 1);
      }
    std::vector<Dist> pcache(t.nodes.size());
    std::vector<uint8_t> have(t.nodes.size(), 0);
    const TargetFn tgt = [&](int32_t i) -> const Dist& {
      if (!have[static_cast<size_t>(i)]) {
        const SamplerState s = state_of(t, i);
        const auto z = target.logits(ctx_of(s));
        pcache[static_cast<size_t>(i)] = make_dist(z.data(), V, cfg, s);
        have[static_cast<size_t>(i)] = 1;
      }
      return pcache[static_cast<size_t>(i)];
    };
    const AcceptResult r = verify_tree(t, tgt, dec);
    Seq out = r.tokens;
    if (static_cast<int32_t>(out.size()) > c.length) out.resize(static_cast<size_t>(c.length));
    SamplerState s = root_st;  // the target continues to `length` tokens (plain sampling)
    for (int32_t tk : out) s = advance(s, cfg, tk);
    while (static_cast<int32_t>(out.size()) < c.length) {
      const auto z = target.logits(ctx_of(s));
      const Dist p = make_dist(z.data(), V, cfg, s);
      const int32_t ix = dec.pick(p, root_pos + 1 + static_cast<int32_t>(out.size()), 0, 0, Draw::Plain);
      out.push_back(p.tok[static_cast<size_t>(ix)]);
      s = advance(s, cfg, out.back());
    }
    last_out = out;
    last_tokens = static_cast<int32_t>(r.tokens.size());
    last_full = t.max_depth() > 0 && static_cast<int32_t>(r.path.size()) == t.max_depth() && r.rejections == 0;
    last_first_reject = r.path.empty() && r.final_from_residual;
  };
  std::vector<int32_t> script;
  enumerate(
      run,
      [&](double pr) {
        got[last_out] += pr;
        o.mean_tokens += pr * last_tokens;
        if (last_full) o.p_full += pr;
        if (last_first_reject) o.p_first_reject += pr;
      },
      script, o.leaves);
  compare(ref, got, o);
  return o;
}

// ---- the device sampler code (dsampler.h, one host thread) on the same toy windows ------------------------------------
ds::Params ds_params(const SamplerConfig& cfg, float q_min_p, int32_t cap) {
  ds::Params p;
  p.temperature = cfg.temperature;
  p.top_k = cfg.top_k;
  p.top_p = cfg.top_p;
  p.min_p = cfg.min_p;
  p.rep = cfg.repeat_penalty;
  p.pres = cfg.presence_penalty;
  p.freq = cfg.frequency_penalty;
  p.q_min_p = q_min_p;
  p.cap = cap;
  p.seed = cfg.seed;
  return p;
}

// a sampler state as the device sees it: grammar bitmask and the (token, count) list of the penalty window
struct RowIn {
  std::vector<uint32_t> mask;
  std::vector<int32_t> pt, pc;
};
RowIn row_in(const SamplerConfig& cfg, const SamplerState& st, int32_t V) {
  RowIn r;
  if (cfg.grammar) {
    std::vector<uint8_t> ok;
    cfg.grammar->allowed(st.grammar_state, ok);
    r.mask.assign(static_cast<size_t>((V + 31) / 32), 0u);
    for (int32_t t = 0; t < V; ++t)
      if (ok[static_cast<size_t>(t)]) r.mask[static_cast<size_t>(t >> 5)] |= 1u << (t & 31);
  }
  if (cfg.penalty_last_n != 0 && (cfg.repeat_penalty != 1.f || cfg.presence_penalty != 0.f || cfg.frequency_penalty != 0.f)) {
    const size_t L = st.size();
    const size_t W = cfg.penalty_last_n < 0 ? L : std::min<size_t>(L, static_cast<size_t>(cfg.penalty_last_n));
    for (size_t i = L - W; i < L; ++i) {
      const int32_t t = st.at(i);
      size_t k = 0;
      while (k < r.pt.size() && r.pt[k] != t) ++k;
      if (k == r.pt.size()) r.pt.push_back(t), r.pc.push_back(0);
      ++r.pc[k];
    }
  }
  return r;
}

ds::HostExec& hx() {
  static ds::HostExec x;
  return x;
}

struct DRow {
  std::vector<float> w;
  std::vector<int32_t> ids;
  std::vector<double> e;
  ds::RowDist d;
  ds::View view() const { return ds::View{d, w.data(), ids.data(), e.data()}; }
};
DRow ds_row(std::vector<float> z, const SamplerConfig& cfg, const SamplerState& st, float q_min_p, int32_t cap, bool drafter) {
  DRow r;
  const int32_t V = static_cast<int32_t>(z.size());
  r.w = std::move(z);
  r.ids.resize(static_cast<size_t>(cap));
  r.e.resize(static_cast<size_t>(cap));
  const RowIn in = row_in(cfg, st, V);
  ds::build(hx(), r.w.data(), V, in.mask.empty() ? nullptr : in.mask.data(), in.pt.data(), in.pc.data(), static_cast<int>(in.pt.size()),
            ds_params(cfg, q_min_p, cap), drafter, r.ids.data(), r.e.data(), r.d);
  return r;
}
Dist to_dist(const DRow& r) {
  Dist d;
  const ds::View v = r.view();
  const int32_t V = static_cast<int32_t>(r.w.size());
  for (int i = 0; i < ds::items(v, V); ++i) {
    const double pi = ds::item_p(v, i);
    if (pi > 0) d.tok.push_back(ds::item_tok(v, i)), d.p.push_back(pi);
  }
  return d;
}

// the walk's randomness through a Decider, so ScriptDecider enumerates the device code's choices
struct EnumRng {
  Decider* dec;
  bool coin(double a, int pos, int node, int draw) const { return dec->coin(a, pos, node, draw); }
  template <class X, class W>
  int pick(X&, int n, const W& w, int pos, int node, int draw, Draw use) const {
    Dist d;
    double tot = 0;
    for (int i = 0; i < n; ++i) {
      const double v = w(i);
      if (v > 0) d.tok.push_back(i), d.p.push_back(v), tot += v;
    }
    for (auto& v : d.p) v /= tot;
    return d.tok[static_cast<size_t>(dec->pick(d, pos, node, draw, use))];
  }
};

Outcome run_case_device(const Case& c) {
  const World W(c);
  const SamplerConfig& cfg = c.cfg;
  const int32_t V = W.V;
  const std::map<Seq, double> ref = reference(c, W);
  std::map<Seq, double> got;
  Outcome o;
  Seq last_out;
  int32_t last_tokens = 0;
  bool last_full = false, last_first_reject = false;
  const auto run = [&](Decider& dec) {
    const EnumRng rng{&dec};
    ds::HostExec& x = hx();
    std::map<int32_t, DRow> qrows;  // q' of each expanded sampled node (the device keeps it for the walk)
    TreeBuilder b(W.root_token, W.root_pos, c.pol, dec);
    while (!b.done()) {
      const std::vector<int32_t> want = b.want();
      if (c.pol.kind == ProposalMode::Sampled) {
        std::vector<std::vector<std::pair<int32_t, double>>> drawn;
        for (size_t j = 0; j < want.size(); ++j) {
          const int32_t v = want[j];
          const SamplerState s = W.state_of(b.tree(), v);
          DRow q = ds_row(W.drafter_logits(World::ctx_of(s)), cfg, s, c.pol.q_min_p, c.cap, true);
          const int32_t k = b.draws()[j];
          const auto& nv = b.tree().nodes[static_cast<size_t>(v)];
          std::vector<int32_t> tk(static_cast<size_t>(k));
          std::vector<double> qp(static_cast<size_t>(k));
          ds::draw_drafts(x, V, q.view(), k, W.root_pos + nv.depth + 1, nv.id, rng, tk.data(), qp.data());
          drawn.emplace_back();
          for (int32_t d = 0; d < k; ++d) drawn.back().push_back({tk[static_cast<size_t>(d)], qp[static_cast<size_t>(d)]});
          qrows[v] = std::move(q);
        }
        b.feed_drawn(drawn);
      } else {
        std::vector<Dist> qs;
        for (int32_t v : want) {
          const SamplerState s = W.state_of(b.tree(), v);
          qs.push_back(to_dist(ds_row(W.drafter_logits(World::ctx_of(s)), cfg, s, 0.f, c.cap, true)));
        }
        b.feed(qs);
      }
    }
    DraftTree t = b.take();
    if (c.prune_det_by_routing || c.prune_all_at_root)
      for (size_t i = 1; i < t.nodes.size(); ++i) {
        const auto& n = t.nodes[i];
        if (n.pruned) continue;
        const bool drop = c.prune_all_at_root ? n.parent == 0 : !W.resident[static_cast<size_t>(n.token)];
        if (drop) t.prune(static_cast<int32_t>(i));
      }
    if (c.specfit) specfit_select(t, [](int32_t n) { return 1.0 + 0.35 * n; });
    if (c.accept_with_raw_q)  // the fault: the walk tests against q before top-k / top-p / min-p
      for (auto& [v, q] : qrows) {
        const SamplerState s = W.state_of(t, v);
        SamplerConfig raw = cfg;
        raw.top_k = 0, raw.top_p = 1.f, raw.min_p = 0.f;
        q = ds_row(W.drafter_logits(World::ctx_of(s)), raw, s, 0.f, c.cap, true);
      }
    // target rows (the verify window) and the walk table
    std::vector<DRow> rows(t.nodes.size());
    std::vector<ds::WNode> wn;
    std::vector<int32_t> cand;
    for (size_t i = 0; i < t.nodes.size(); ++i) {
      const auto& n = t.nodes[i];
      if (!n.pruned) {
        const SamplerState s = W.state_of(t, static_cast<int32_t>(i));
        rows[i] = ds_row(W.target.logits(World::ctx_of(s)), cfg, s, 0.f, c.cap, false);
      }
      ds::WNode w{};
      w.token = n.token;
      w.depth = n.depth;
      w.id = n.id;
      w.row = static_cast<int32_t>(i);
      w.sampled = n.kind == ProposalMode::Sampled ? 1 : 0;
      w.qrow = (w.sampled && !n.order.empty()) ? static_cast<int32_t>(i) : -1;
      w.first_ch = static_cast<int32_t>(cand.size());
      w.n_ch = static_cast<int32_t>(n.order.size());
      w.pruned = n.pruned ? 1 : 0;
      cand.insert(cand.end(), n.order.begin(), n.order.end());
      wn.push_back(w);
    }
    ds::Cur cur;
    ds::WalkOut out{};
    ds::walk(
        x, V, wn.data(), cand.data(), [&](int r) { return rows[static_cast<size_t>(r)].view(); }, [&](int r) { return qrows.at(r).view(); },
        W.root_pos, rng, cur, out);
    if (out.flags & ds::kWalkError) fail("device walk: error flag ({})", t.describe());
    Seq outs;
    for (int k = 0; k < out.n_accept; ++k) outs.push_back(t.nodes[static_cast<size_t>(out.path[k])].token);
    outs.push_back(out.bonus);
    last_tokens = static_cast<int32_t>(outs.size());
    if (static_cast<int32_t>(outs.size()) > c.length) outs.resize(static_cast<size_t>(c.length));
    SamplerState s = W.root_st;  // the target continues to `length` tokens (plain sampling, device code)
    for (int32_t tk : outs) s = advance(s, cfg, tk);
    while (static_cast<int32_t>(outs.size()) < c.length) {
      const DRow r = ds_row(W.target.logits(World::ctx_of(s)), cfg, s, 0.f, c.cap, false);
      const ds::View v = r.view();
      const int i = rng.pick(x, ds::items(v, V), [&](int k) { return ds::item_p(v, k); }, W.root_pos + 1 + static_cast<int>(outs.size()), 0, 0,
                             Draw::Plain);
      outs.push_back(ds::item_tok(v, i));
      s = advance(s, cfg, outs.back());
    }
    last_out = outs;
    last_full = t.max_depth() > 0 && out.n_accept == t.max_depth() && out.rejections == 0;
    last_first_reject = out.n_accept == 0 && (out.flags & ds::kWalkResidual);
  };
  std::vector<int32_t> script;
  enumerate(
      run,
      [&](double pr) {
        got[last_out] += pr;
        o.mean_tokens += pr * last_tokens;
        if (last_full) o.p_full += pr;
        if (last_first_reject) o.p_first_reject += pr;
      },
      script, o.leaves);
  compare(ref, got, o);
  return o;
}

// Row parity: the device build against the oracle's make_dist (and prune_min_p on the drafter side) on random rows:
// same kept set, every probability within 1e-12; ties from quantised logits; list and wide forms.
struct Parity {
  int64_t rows = 0, point = 0, list = 0, wide = 0, bad = 0;
  double max_diff = 0;
};
Parity row_parity() {
  Parity r;
  uint64_t h = 0xC0FFEE;
  const auto rnd = [&]() { return h = mix(h); };
  const auto uni = [&]() { return static_cast<double>(rnd() >> 11) * (1.0 / 9007199254740992.0); };
  const int32_t Vs[] = {5, 37, 3000};
  for (int it = 0; it < 6000; ++it) {
    const int32_t V = Vs[it % 3];
    SamplerConfig cfg;
    const float temps[] = {0.f, 0.7f, 1.f, 1.5f};
    cfg.temperature = temps[rnd() % 4];
    const int32_t ks[] = {0, 1, 3, 40, 2500};
    cfg.top_k = ks[rnd() % 5];
    const float ps[] = {1.f, 0.9f, 0.5f, 0.999f};
    cfg.top_p = ps[rnd() % 4];
    const float mps[] = {0.f, 0.05f, 0.3f};
    cfg.min_p = mps[rnd() % 3];
    if (rnd() % 2) cfg.repeat_penalty = 1.3f, cfg.presence_penalty = 0.2f, cfg.frequency_penalty = 0.1f;
    const float qmp = (rnd() % 3 == 0) ? 0.2f : 0.f;
    const bool drafter = qmp > 0;
    const int32_t caps[] = {ds::kMaxList, 8, 2};
    const int32_t cap = caps[rnd() % 3];
    const bool quant = rnd() % 2;
    std::vector<float> z(static_cast<size_t>(V));
    const double scale = (rnd() % 2) ? 3.0 : 12.0;
    for (auto& v : z) {
      v = static_cast<float>(scale * (2 * uni() - 1));
      if (quant) v = std::round(v * 2.f) / 2.f;
    }
    // history for the penalties; mask (keeps token 0)
    SamplerState st;
    st.base = std::make_shared<std::vector<int32_t>>();
    for (int k = 0; k < 30; ++k) st.base->push_back(static_cast<int32_t>(rnd() % static_cast<uint64_t>(V)));
    st.nbase = st.base->size();
    std::vector<uint32_t> mask(static_cast<size_t>((V + 31) / 32), 0xffffffffu);
    std::vector<float> zm = z;
    if (rnd() % 2)
      for (int32_t t = 1; t < V; ++t)
        if (rnd() % 5 == 0) mask[static_cast<size_t>(t >> 5)] &= ~(1u << (t & 31)), zm[static_cast<size_t>(t)] = -INFINITY;
    Dist want = make_dist(zm.data(), V, cfg, st);
    if (drafter) want = prune_min_p(want, qmp);
    DRow got;
    got.w = z;
    got.ids.resize(static_cast<size_t>(cap));
    got.e.resize(static_cast<size_t>(cap));
    const RowIn in = row_in(cfg, st, V);
    ds::build(hx(), got.w.data(), V, mask.data(), in.pt.data(), in.pc.data(), static_cast<int>(in.pt.size()), ds_params(cfg, qmp, cap), drafter,
              got.ids.data(), got.e.data(), got.d);
    ++r.rows;
    r.point += got.d.mode == ds::kPoint, r.list += got.d.mode == ds::kList, r.wide += got.d.mode == ds::kWide;
    const Dist g = to_dist(got);
    const bool ok = g.tok == want.tok;
    double md = 0;
    if (ok)
      for (size_t i = 0; i < g.size(); ++i) md = std::max(md, std::fabs(g.p[i] - want.p[i]));
    if (!ok || md > 1e-12) {
      if (r.bad < 3)
        std::printf("        parity mismatch: V %d %s qminp %g cap %d: support %zu vs %zu, max|diff| %.3g\n", V, cfg.describe().c_str(), qmp, cap,
                    g.size(), want.size(), md);
      ++r.bad;
    }
    r.max_diff = std::max(r.max_diff, md);
  }
  return r;
}

// Analytical single-position example: p = (1/2, 1/2), drafter q = (0.9, 0.1), one sampled draft.
struct Single {
  double correct, raw_q, prune_keep_a;
};
Single single_position_example() {
  Dist p;
  p.tok = {0, 1};
  p.p = {0.5, 0.5};
  Dist q;
  q.tok = {0, 1};
  q.p = {0.9, 0.1};
  const Dist qa = point_mass(0);  // q' when the transforms leave only A (e.g. top-k 1 on the drafter side)
  // P(output A) for: draw x ~ draw_from, accept w.p. min(1, p(x)/accept_q(x)), else residual norm(max(0, p - accept_q))
  const auto prob_a = [&](const Dist& draw_from, const Dist& accept_q) {
    double pa = 0;
    for (size_t i = 0; i < draw_from.size(); ++i) {
      const int32_t x = draw_from.tok[i];
      const double a = std::min(1.0, p.prob(x) / accept_q.prob(x));
      if (x == 0) pa += draw_from.p[i] * a;
      const Dist r = residual(p, accept_q);
      pa += draw_from.p[i] * (1 - a) * r.prob(0);
    }
    return pa;
  };
  Single s{};
  s.correct = prob_a(qa, qa);  // q' used for both: 1/2
  s.raw_q = prob_a(qa, q);     // drawn from q' = (1, 0), accepted with q: 5/9
  // pruning by routing: drafts of B are dropped (B's rows would miss); accept the survivors with q: draws of B leave no
  // candidate, so the position samples p.
  {
    double pa = 0;
    for (size_t i = 0; i < q.size(); ++i) {
      const int32_t x = q.tok[i];
      if (x == 1) {  // pruned: p at the position
        pa += q.p[i] * p.prob(0);
        continue;
      }
      const double a = std::min(1.0, p.prob(x) / q.prob(x));
      pa += q.p[i] * a + q.p[i] * (1 - a) * residual(p, q).prob(0);
    }
    s.prune_keep_a = pa;  // 0.55
  }
  return s;
}

bool philox_kat() {
  struct Kat {
    uint32_t c[4], k[2], out[4];
  };
  // Random123 kat_vectors, philox4x32_10
  const Kat kats[] = {
      {{0, 0, 0, 0}, {0, 0}, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
      {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, {0xffffffffu, 0xffffffffu}, {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
      {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, {0xa4093822u, 0x299f31d0u}, {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
  };
  bool ok = true;
  for (const auto& k : kats) {
    uint32_t c[4] = {k.c[0], k.c[1], k.c[2], k.c[3]};
    philox4x32_10(c, PhiloxKey{k.k[0], k.k[1]});
    const bool m = c[0] == k.out[0] && c[1] == k.out[1] && c[2] == k.out[2] && c[3] == k.out[3];
    std::printf("  philox4x32-10 KAT %08x..: %s (%08x %08x %08x %08x)\n", k.c[0], m ? "ok" : "MISMATCH", c[0], c[1], c[2], c[3]);
    ok = ok && m;
  }
  return ok;
}

template <class Fn>
bool expect_throws(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

bool test_proposal_arena() {
  ProposalArena arena;
  const Dist d_empty{};
  Dist d1;
  d1.tok = {2, 7, 11};
  d1.p = {0.2, 0.5, 0.3};
  Dist d2;
  d2.tok = {0, 4};
  d2.p = {0.25, 0.75};

  const exec::ProposalRef r0 = arena.store(d_empty, 0);
  const exec::ProposalRef r1 = arena.store(d1, 3);
  const exec::ProposalRef r2 = arena.store(d2, 9);

  bool ok = r0.kind == exec::ProposalKind::Stored && r0.off == 0 && r0.support == 0 && r0.xform == 0 &&
            r1.kind == exec::ProposalKind::Stored && r1.off == 0 && r1.support == 3 && r1.xform == 3 &&
            r2.kind == exec::ProposalKind::Stored && r2.off == 3 && r2.support == 2 && r2.xform == 9;

  const Dist l0 = arena.load(r0);
  const Dist l1 = arena.load(r1);
  const Dist l2 = arena.load(r2);
  ok = ok && l0.empty() && l1.tok == d1.tok && l1.p == d1.p && l2.tok == d2.tok && l2.p == d2.p;

  exec::ProposalRef non_stored_det{};
  non_stored_det.kind = exec::ProposalKind::Deterministic;
  exec::ProposalRef non_stored_rec{};
  non_stored_rec.kind = exec::ProposalKind::Recompute;
  ok = ok && expect_throws([&] { (void)arena.load(non_stored_det); });
  ok = ok && expect_throws([&] { (void)arena.load(non_stored_rec); });

  exec::ProposalRef oob_off{};
  oob_off.kind = exec::ProposalKind::Stored;
  oob_off.off = static_cast<uint32_t>(arena.tok.size() + 1);
  oob_off.support = 0;
  exec::ProposalRef oob_sup{};
  oob_sup.kind = exec::ProposalKind::Stored;
  oob_sup.off = static_cast<uint32_t>(arena.tok.size() - 1);
  oob_sup.support = 2;
  exec::ProposalRef wrap_ref{};
  wrap_ref.kind = exec::ProposalKind::Stored;
  wrap_ref.off = std::numeric_limits<uint32_t>::max();
  wrap_ref.support = 2;
  exec::ProposalRef max_sup_ref{};
  max_sup_ref.kind = exec::ProposalKind::Stored;
  max_sup_ref.off = 1;
  max_sup_ref.support = std::numeric_limits<uint32_t>::max();

  ok = ok && expect_throws([&] { (void)arena.load(oob_off); });
  ok = ok && expect_throws([&] { (void)arena.load(oob_sup); });
  ok = ok && expect_throws([&] { (void)arena.load(wrap_ref); });
  ok = ok && expect_throws([&] { (void)arena.load(max_sup_ref); });

  Dist bad_dist;
  bad_dist.tok = {1, 2};
  bad_dist.p = {1.0};
  ok = ok && expect_throws([&] { (void)arena.store(bad_dist, 0); });
  return ok;
}

bool test_draft_tree_bounds() {
  bool ok = true;
  PhiloxDecider dec(42);
  const Dist pm99 = point_mass(99);

  // Empty tree
  {
    DraftTree empty_tree;
    ok = ok && empty_tree.dfs_order().empty() && empty_tree.max_depth() == 0;
    ok = ok && expect_throws([&] { empty_tree.prune(0); });
    ok = ok && expect_throws([&] { empty_tree.prune(1); });
    ok = ok && expect_throws([&] { (void)verify_tree(empty_tree, [&](int32_t) -> const Dist& { return pm99; }, dec); });
    ok = ok && expect_throws([&] { (void)verify_relaxed(empty_tree, [](int32_t) { return std::vector<float>{0.f}; }, 0.3); });
  }

  // Single-root tree
  {
    DraftTree single;
    single.nodes.resize(1);
    single.nodes[0].token = 42;
    single.nodes[0].parent = -1;
    single.nodes[0].depth = 0;
    ok = ok && (single.dfs_order() == std::vector<int32_t>{0}) && single.max_depth() == 0;
    const AcceptResult r = verify_tree(single, [&](int32_t) -> const Dist& { return pm99; }, dec);
    ok = ok && r.path.empty() && (r.tokens == std::vector<int32_t>{99}) && !r.final_from_residual && r.rejections == 0;
  }

  // Full pruning of all non-root subtrees
  {
    DraftTree t;
    t.nodes.resize(5);
    t.nodes[0].token = 10;
    t.nodes[0].parent = -1;
    t.nodes[0].depth = 0;
    t.nodes[0].children = {1, 2};
    t.nodes[0].order = {1, 2};
    t.nodes[1].token = 11;
    t.nodes[1].parent = 0;
    t.nodes[1].depth = 1;
    t.nodes[1].children = {3};
    t.nodes[1].order = {3};
    t.nodes[2].token = 12;
    t.nodes[2].parent = 0;
    t.nodes[2].depth = 1;
    t.nodes[2].children = {4};
    t.nodes[2].order = {4};
    t.nodes[3].token = 13;
    t.nodes[3].parent = 1;
    t.nodes[3].depth = 2;
    t.nodes[4].token = 14;
    t.nodes[4].parent = 2;
    t.nodes[4].depth = 2;
    t.prune(1);
    t.prune(2);
    ok = ok && (t.dfs_order() == std::vector<int32_t>{0}) && t.max_depth() == 0;
    ok = ok && t.nodes[1].pruned && t.nodes[2].pruned && t.nodes[3].pruned && t.nodes[4].pruned;
    const AcceptResult r = verify_tree(t, [&](int32_t) -> const Dist& { return pm99; }, dec);
    ok = ok && r.path.empty() && (r.tokens == std::vector<int32_t>{99}) && !r.final_from_residual && r.rejections == 0;
  }

  // Deep chain DFS
  {
    constexpr int32_t kDepth = 32;
    DraftTree chain;
    chain.nodes.resize(static_cast<size_t>(kDepth + 1));
    chain.nodes[0].token = 0;
    chain.nodes[0].parent = -1;
    chain.nodes[0].depth = 0;
    for (int32_t i = 1; i <= kDepth; ++i) {
      chain.nodes[static_cast<size_t>(i)].token = i;
      chain.nodes[static_cast<size_t>(i)].parent = i - 1;
      chain.nodes[static_cast<size_t>(i)].depth = i;
      chain.nodes[static_cast<size_t>(i - 1)].children.push_back(i);
    }
    const std::vector<int32_t> dfs = chain.dfs_order();
    ok = ok && chain.max_depth() == kDepth && dfs.size() == static_cast<size_t>(kDepth + 1);
    for (int32_t i = 0; ok && i <= kDepth; ++i) ok = dfs[static_cast<size_t>(i)] == i;
  }

  // Wide branching DFS
  {
    DraftTree wide;
    wide.nodes.resize(11);
    const int32_t parents[] = {-1, 0, 0, 0, 0, 1, 1, 3, 3, 3, 7};
    const int32_t depths[] = {0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3};
    for (int32_t i = 0; i < 11; ++i) {
      wide.nodes[static_cast<size_t>(i)].token = i;
      wide.nodes[static_cast<size_t>(i)].parent = parents[i];
      wide.nodes[static_cast<size_t>(i)].depth = depths[i];
      if (parents[i] >= 0) wide.nodes[static_cast<size_t>(parents[i])].children.push_back(i);
    }
    const std::vector<int32_t> want_dfs{0, 1, 5, 6, 2, 3, 7, 10, 8, 9, 4};
    ok = ok && (wide.dfs_order() == want_dfs) && wide.max_depth() == 3;
  }

  // Verification boundaries: p=0 (det & sampled), q=0 (throws), p==q (accepted), relaxed R boundary
  {
    const Dist pm2 = point_mass(2);
    DraftTree det_p0;
    det_p0.nodes.resize(2);
    det_p0.nodes[0].token = 0;
    det_p0.nodes[0].kind = ProposalMode::Deterministic;
    det_p0.nodes[0].order = {1};
    det_p0.nodes[1].token = 1;
    det_p0.nodes[1].parent = 0;
    det_p0.nodes[1].depth = 1;
    const AcceptResult r_det0 = verify_tree(det_p0, [&](int32_t) -> const Dist& { return pm2; }, dec);
    ok = ok && r_det0.path.empty() && (r_det0.tokens == std::vector<int32_t>{2}) && r_det0.rejections == 1 && r_det0.final_from_residual;

    DraftTree smp_p0;
    smp_p0.nodes.resize(2);
    smp_p0.nodes[0].token = 0;
    smp_p0.nodes[0].kind = ProposalMode::Sampled;
    smp_p0.nodes[0].order = {1};
    Dist q12;
    q12.tok = {1, 2};
    q12.p = {0.5, 0.5};
    smp_p0.nodes[0].qref = smp_p0.arena.store(q12, 0);
    smp_p0.nodes[1].token = 1;
    smp_p0.nodes[1].parent = 0;
    smp_p0.nodes[1].depth = 1;
    const AcceptResult r_smp0 = verify_tree(smp_p0, [&](int32_t) -> const Dist& { return pm2; }, dec);
    ok = ok && r_smp0.path.empty() && (r_smp0.tokens == std::vector<int32_t>{2}) && r_smp0.rejections == 1 && r_smp0.final_from_residual;

    DraftTree smp_q0;
    smp_q0.nodes.resize(2);
    smp_q0.nodes[0].token = 0;
    smp_q0.nodes[0].kind = ProposalMode::Sampled;
    smp_q0.nodes[0].order = {1};
    smp_q0.nodes[0].qref = smp_q0.arena.store(pm2, 0);  // token 3 has q'=0
    smp_q0.nodes[1].token = 3;
    smp_q0.nodes[1].parent = 0;
    smp_q0.nodes[1].depth = 1;
    const Dist pm3 = point_mass(3);
    ok = ok && expect_throws([&] { (void)verify_tree(smp_q0, [&](int32_t) -> const Dist& { return pm3; }, dec); });

    DraftTree smp_eq;
    smp_eq.nodes.resize(3);
    Dist pq;
    pq.tok = {0, 1};
    pq.p = {0.4, 0.6};
    smp_eq.nodes[0].token = 0;
    smp_eq.nodes[0].kind = ProposalMode::Sampled;
    smp_eq.nodes[0].order = {1};
    smp_eq.nodes[0].qref = smp_eq.arena.store(pq, 0);
    smp_eq.nodes[1].token = 0;
    smp_eq.nodes[1].parent = 0;
    smp_eq.nodes[1].depth = 1;
    smp_eq.nodes[1].kind = ProposalMode::Sampled;
    smp_eq.nodes[1].order = {2};
    smp_eq.nodes[1].qref = smp_eq.arena.store(pq, 0);
    smp_eq.nodes[2].token = 1;
    smp_eq.nodes[2].parent = 1;
    smp_eq.nodes[2].depth = 2;
    smp_eq.nodes[2].kind = ProposalMode::Sampled;
    const AcceptResult r_eq = verify_tree(smp_eq, [&](int32_t) -> const Dist& { return pq; }, dec);
    ok = ok && (r_eq.path == std::vector<int32_t>{1, 2}) && r_eq.tokens.size() == 3 &&
         r_eq.tokens[0] == 0 && r_eq.tokens[1] == 1 && (r_eq.tokens[2] == 0 || r_eq.tokens[2] == 1) &&
         r_eq.rejections == 0 && !r_eq.final_from_residual;

    const std::vector<float> z_rel{0.0f, std::log(0.5f), -10.0f, -10.0f};
    const double rel = std::exp(static_cast<double>(z_rel[1]) - static_cast<double>(z_rel[0]));
    const AcceptResult rel_hit = verify_relaxed(det_p0, [&](int32_t) { return z_rel; }, rel, false);
    const AcceptResult rel_miss = verify_relaxed(det_p0, [&](int32_t) { return z_rel; }, std::nextafter(rel, 1.0), false);
    const AcceptResult rel_off = verify_relaxed(det_p0, [&](int32_t) { return z_rel; }, 0.0, false);
    ok = ok && (rel_hit.path == std::vector<int32_t>{1}) && (rel_hit.tokens == std::vector<int32_t>{1, 0}) && rel_hit.rejections == 1;
    ok = ok && rel_miss.path.empty() && (rel_miss.tokens == std::vector<int32_t>{0}) && rel_miss.rejections == 0;
    ok = ok && rel_off.path.empty() && (rel_off.tokens == std::vector<int32_t>{0}) && rel_off.rejections == 0;
  }

  return ok;
}

bool test_sampler_state_and_dist() {
  bool ok = true;
  const SamplerConfig cfg;

  // In-place commit vs branch copy (sibling immutability)
  {
    SamplerState root;
    root.base = std::make_shared<std::vector<int32_t>>(std::initializer_list<int32_t>{10, 20});
    root.nbase = 2;
    root.grammar_state = 7;

    const SamplerState sib_a = advance(root, cfg, 30);
    const SamplerState sib_b = advance(root, cfg, 40);
    const SamplerState comm_a = sib_a.committed();
    ok = ok && comm_a.base.get() == root.base.get() && comm_a.nbase == 3 && comm_a.tail.empty() &&
         comm_a.grammar_state == 7 && comm_a.size() == 3 &&
         comm_a.at(0) == 10 && comm_a.at(1) == 20 && comm_a.at(2) == 30;

    // Sibling b must copy-on-commit and leave comm_a intact
    const SamplerState comm_b = sib_b.committed();
    ok = ok && comm_b.base.get() != comm_a.base.get() && comm_b.nbase == 3 && comm_b.tail.empty() &&
         comm_b.size() == 3 && comm_b.at(0) == 10 && comm_b.at(1) == 20 && comm_b.at(2) == 40;
    ok = ok && comm_a.size() == 3 && comm_a.at(0) == 10 && comm_a.at(1) == 20 && comm_a.at(2) == 30;

    // Bounds & null-base guards
    SamplerState bad_nbase;
    bad_nbase.base = std::make_shared<std::vector<int32_t>>(std::initializer_list<int32_t>{1, 2});
    bad_nbase.nbase = 3;
    ok = ok && expect_throws([&] { (void)bad_nbase.committed(); });

    SamplerState bad_null;
    bad_null.base.reset();
    bad_null.nbase = 1;
    ok = ok && expect_throws([&] { (void)bad_null.committed(); });

    SamplerState ok_null;
    ok_null.base.reset();
    ok_null.nbase = 0;
    ok_null.tail = {5, 6};
    const SamplerState comm_null = ok_null.committed();
    ok = ok && comm_null.base != nullptr && comm_null.size() == 2 && comm_null.at(0) == 5 && comm_null.at(1) == 6;
  }

  // Dist::prob, Dist::argmax tie-breaking, and restrict_to bounds
  {
    const Dist empty_d;
    ok = ok && empty_d.prob(0) == 0.0 && empty_d.argmax() == -1;

    Dist tied;
    tied.tok = {3, 7, 12, 25};
    tied.p = {0.1, 0.4, 0.4, 0.1};
    ok = ok && tied.prob(3) == 0.1 && tied.prob(7) == 0.4 && tied.prob(12) == 0.4 && tied.prob(25) == 0.1;
    ok = ok && tied.prob(-1) == 0.0 && tied.prob(0) == 0.0 && tied.prob(8) == 0.0 && tied.prob(100) == 0.0;
    ok = ok && tied.argmax() == 7;

    Dist all_eq;
    all_eq.tok = {0, 5, 9};
    all_eq.p = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    ok = ok && all_eq.argmax() == 0;

    Dist q_oob;
    q_oob.tok = {-1, 0, 2, 10};
    q_oob.p = {0.2, 0.3, 0.3, 0.2};
    const std::vector<uint8_t> keep{1, 0, 1};
    const Dist restricted = restrict_to(q_oob, keep);
    ok = ok && (restricted.tok == std::vector<int32_t>{0, 2}) && restricted.p.size() == 2 &&
         std::fabs(restricted.p[0] - 0.5) < 1e-12 && std::fabs(restricted.p[1] - 0.5) < 1e-12;
  }

  return ok;
}

}  // namespace

int run_selftest(bool verbose) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int failures = 0;
  std::printf("S2 sampler self-test (exact enumeration, vocabulary 5)\n");
  if (!philox_kat()) ++failures;

  {  // device-shared walk against the unchanged host oracle (not a probability-equivalence test).
    int cases_p4 = 0, bad = 0;
    constexpr int V = 64;
    const float levels[] = {0.f, 0.1f, 0.3f, std::nextafter(0.3f, 0.f), std::nextafter(0.3f, 1.f), 1.f, 1.01f};
    for (int variant = 0; variant < 8; ++variant) {
      SamplerConfig cfg;
      if (variant == 3) cfg.repeat_penalty = 1.3f, cfg.presence_penalty = 0.2f, cfg.frequency_penalty = 0.1f;
      if (variant == 4) cfg.grammar = std::make_shared<ToyGrammar>(V);
      SamplerState st;
      st.base = std::make_shared<std::vector<int32_t>>(std::initializer_list<int32_t>{0, 3, 19, 3});
      st.nbase = st.base->size();
      if (cfg.grammar) st.grammar_state = cfg.grammar->start();
      DraftTree tree;
      tree.nodes.resize(7);
      const int32_t toks[] = {0, 20, 19, 3, 1, 4, 5};
      for (int v = 0; v < 7; ++v) tree.nodes[static_cast<size_t>(v)].token = toks[v];
      tree.nodes[0].order = {1, 2, 3};
      tree.nodes[1].order = {4, 5};
      tree.nodes[2].order = {6};
      if (variant == 5) for (int v = 1; v <= 3; ++v) tree.nodes[static_cast<size_t>(v)].pruned = true;
      if (variant == 6) tree.nodes[3].pruned = true;
      std::vector<DRow> built;
      std::vector<std::vector<float>> oracle;
      std::vector<ds::WNode> nodes(7);
      std::vector<int32_t> cand;
      for (int v = 0; v < 7; ++v) {
        std::vector<float> z(V);
        for (int t = 0; t < V; ++t) z[static_cast<size_t>(t)] = -0.02f * static_cast<float>(t);
        if (variant == 1) std::fill(z.begin(), z.end(), 0.f);  // tied rank 20/21
        if (variant == 2) { std::fill(z.begin(), z.end(), -8.f); z[0] = 0.f; z[19] = std::log(0.3f); }  // threshold neighbours inside top 20
        if (variant == 0 || variant == 6) z[3] = 1.f;  // argmax child follows a valid relaxed child
        if (variant == 7) { std::fill(z.begin(), z.end(), -8.f); z[19] = -0.5f; z[0] = 0.f; }
        built.push_back(ds_row(z, cfg, st, 0.f, ds::kMaxList, false));
        apply_mask_and_penalties(z, cfg, st);
        oracle.push_back(std::move(z));
        auto& n = nodes[static_cast<size_t>(v)];
        n.token = toks[v]; n.row = v; n.qrow = -1;
        n.pruned = tree.nodes[static_cast<size_t>(v)].pruned ? 1 : 0;
        n.first_ch = static_cast<int32_t>(cand.size());
        n.n_ch = static_cast<int32_t>(tree.nodes[static_cast<size_t>(v)].order.size());
        for (int32_t c : tree.nodes[static_cast<size_t>(v)].order) cand.push_back(c);
      }
      for (float R : levels) {
        const auto ref = verify_relaxed(tree, [&](int32_t v) { return oracle[static_cast<size_t>(v)]; }, R);
        ds::WalkOut got{};
        ds::walk_relaxed(hx(), V, nodes.data(), cand.data(), [&](int row) { return built[static_cast<size_t>(row)].view(); }, R, got);
        bool ok = got.flags == 0 && got.n_accept == static_cast<int32_t>(ref.path.size()) && got.bonus == ref.tokens.back() && got.rejections == ref.rejections;
        for (int i = 0; ok && i < got.n_accept; ++i) ok = got.path[i] == ref.path[static_cast<size_t>(i)];
        ++cases_p4;
        if (!ok) { ++bad; std::printf("    P4 mismatch variant=%d R=%.9g\n", variant, R); }
      }
    }
    if (bad) ++failures;
    std::printf("  [%s] P4 shared walk vs verify_relaxed: %d cases, %d mismatched (priority, rank ties, R boundaries, penalties, grammar, pruning, depth)\n", bad ? "FAIL" : "pass", cases_p4, bad);
  }

  const auto grammar = std::make_shared<ToyGrammar>(5);
  SamplerConfig greedy;
  SamplerConfig t1;
  t1.temperature = 1.f;
  t1.seed = 7;
  SamplerConfig full = t1;  // every transform in the pipeline
  full.temperature = 0.7f;
  full.top_k = 4;
  full.top_p = 0.9f;
  full.min_p = 0.05f;
  full.repeat_penalty = 1.3f;
  full.presence_penalty = 0.2f;
  full.frequency_penalty = 0.1f;
  full.dry_multiplier = 0.8f;
  full.dry_allowed_length = 1;
  full.dry_breakers = {0};
  full.grammar = grammar;
  SamplerConfig mid = t1;  // light truncation: many tokens survive, rejections are common
  mid.temperature = 1.2f;
  mid.top_p = 0.97f;
  mid.min_p = 0.02f;
  mid.repeat_penalty = 1.2f;
  mid.presence_penalty = 0.1f;
  mid.dry_multiplier = 0.5f;
  mid.dry_allowed_length = 1;
  mid.grammar = grammar;
  SamplerConfig hot = t1;
  hot.temperature = 1.5f;
  hot.grammar = grammar;

  const auto det = [](int32_t nodes, int32_t depth, int32_t branch, int32_t per_pass = 0) {
    TreePolicy p;
    p.kind = ProposalMode::Deterministic;
    p.max_nodes = nodes, p.max_depth = depth, p.branch = branch, p.per_pass = per_pass;
    return p;
  };
  const auto smp = [](int32_t nodes, int32_t depth, int32_t branch) {
    TreePolicy p;
    p.kind = ProposalMode::Sampled;
    p.max_nodes = nodes, p.max_depth = depth, p.branch = branch;
    return p;
  };

  std::vector<Case> cases;
  cases.push_back({"greedy target, deterministic tree n5 d3 b2", greedy, det(5, 3, 2)});
  cases.push_back({"greedy target, exact drafter: all accepted", greedy, det(3, 3, 1), true});
  cases.push_back({"T=1, chain 3 (deterministic candidates)", t1, det(3, 3, 1)});
  cases.push_back({"T=0.7 + top-k/p + min-p + penalties + DRY + grammar, det tree n4 d2 b2", full, det(4, 2, 2)});
  cases.push_back({"same, det tree n6 d3 b3 one node per pass", full, det(6, 3, 3, 1)});
  cases.push_back({"T=1.2 + top-p 0.97 + min-p + penalties + DRY + grammar, det tree n5 d3 b2", mid, det(5, 3, 2)});
  cases.push_back({"same transforms, sampled tree n4 d2 b2", mid, smp(4, 2, 2), false, 0.6f, 3});
  cases.push_back({"T=1, sampled multi-draft tree n4 d2 b2 (SpecInfer)", t1, smp(4, 2, 2), false, 0.6f, 3});
  cases.push_back({"T=1, sampled multi-draft root b3 (3 siblings, repeats possible)", t1, smp(3, 1, 3), false, 0.6f, 3});
  cases.push_back({"T=1.5 + grammar, sampled tree n4 d3 b2", hot, smp(4, 3, 2), false, 0.6f, 3});
  {
    Case k{"full transforms, sampled tree + q-only pruning (q min-p 0.3) + pre-draw expansion rule", full, smp(4, 3, 2)};
    k.length = 3;
    k.pol.q_min_p = 0.3f;
    k.pol.expand_min_path_q = 0.25;
    cases.push_back(k);
  }
  {
    Case k{"T=1, sampled, exact drafter (q' = p): all accepted", t1, smp(3, 3, 1), true};
    cases.push_back(k);
  }
  {
    Case k{"T=1, det tree n5 d3 b2, candidates pruned by routing (allowed: deterministic)", t1, det(5, 3, 2)};
    k.prune_det_by_routing = true;
    cases.push_back(k);
  }
  {
    Case k{"T=1, det tree, every root candidate pruned (position samples p)", t1, det(4, 2, 2)};
    k.prune_all_at_root = true;
    cases.push_back(k);
  }
  {
    Case k{"full transforms, det tree n8 d3 b3 + SpecFit prefix choice", full, det(8, 3, 3)};
    k.specfit = true;
    cases.push_back(k);
  }
  {
    Case k{"T=1, chain 3, drafter far from target (first rejection frequent)", t1, det(3, 3, 1)};
    k.drafter_noise = 3.0f;
    cases.push_back(k);
  }
  {
    Case k{"FAULT: sampled drafts pruned by routing, accepted with q", t1, smp(4, 2, 2)};
    k.length = 3;
    k.prune_sampled_by_routing = true;
    k.expect_fail = true;
    cases.push_back(k);
  }
  {
    Case k{"FAULT: drafts from q' (top-k/p, min-p), accepted with q before them", full, smp(4, 2, 2)};
    k.length = 3;
    k.accept_with_raw_q = true;
    k.expect_fail = true;
    cases.push_back(k);
  }

  // the same windows through the device sampler code (no DRY: the device sends DRY requests to the host)
  SamplerConfig full_nd = full;
  full_nd.dry_multiplier = 0.f;
  SamplerConfig mid_nd = mid;
  mid_nd.dry_multiplier = 0.f;
  SamplerConfig greedy_g = greedy;
  greedy_g.grammar = grammar;
  const auto devc = [](Case k, int32_t cap = ds::kMaxList) {
    k.name = (cap < ds::kMaxList ? std::format("[device, cap {}] ", cap) : std::string("[device] ")) + k.name;
    k.device = true;
    k.cap = cap;
    return k;
  };
  cases.push_back(devc({"greedy target + grammar, det tree n5 d3 b2", greedy_g, det(5, 3, 2)}));
  cases.push_back(devc({"T=1, chain 3", t1, det(3, 3, 1)}));
  cases.push_back(devc({"full transforms (no DRY), det tree n4 d2 b2", full_nd, det(4, 2, 2)}));
  cases.push_back(devc({"T=1.2 + top-p 0.97 + min-p + penalties + grammar, sampled tree n4 d2 b2", mid_nd, smp(4, 2, 2), false, 0.6f, 3}));
  cases.push_back(devc({"T=1, sampled multi-draft tree n4 d2 b2", t1, smp(4, 2, 2), false, 0.6f, 3}));
  cases.push_back(devc({"T=1, sampled root b3 (repeats)", t1, smp(3, 1, 3), false, 0.6f, 3}));
  cases.push_back(devc({"T=1.5 + grammar, sampled tree n4 d3 b2", hot, smp(4, 3, 2), false, 0.6f, 3}));
  {
    Case k{"full transforms (no DRY), sampled + q-only pruning 0.3 + pre-draw expansion", full_nd, smp(4, 3, 2)};
    k.length = 3;
    k.pol.q_min_p = 0.3f;
    k.pol.expand_min_path_q = 0.25;
    cases.push_back(devc(k));
  }
  cases.push_back(devc({"T=1, sampled, exact drafter: all accepted", t1, smp(3, 3, 1), true}));
  {
    Case k{"T=1, det tree n5 d3 b2, pruned by routing", t1, det(5, 3, 2)};
    k.prune_det_by_routing = true;
    cases.push_back(devc(k));
  }
  {
    Case k{"T=1, every root candidate pruned", t1, det(4, 2, 2)};
    k.prune_all_at_root = true;
    cases.push_back(devc(k));
  }
  {
    Case k{"full transforms (no DRY), det tree n8 d3 b3 + SpecFit", full_nd, det(8, 3, 3)};
    k.specfit = true;
    cases.push_back(devc(k));
  }
  cases.push_back(devc({"T=1.2 + top-p 0.97 + min-p + penalties + grammar, sampled tree n4 d2 b2", mid_nd, smp(4, 2, 2), false, 0.6f, 3}, 2));
  cases.push_back(devc({"T=1, sampled multi-draft tree n4 d2 b2", t1, smp(4, 2, 2), false, 0.6f, 3}, 2));
  cases.push_back(devc({"full transforms (no DRY), det tree n4 d2 b2", full_nd, det(4, 2, 2)}, 2));
  cases.push_back(devc({"T=1, chain 3, drafter far from target", t1, det(3, 3, 1), false, 3.0f}, 1));
  {
    Case k{"FAULT: drafts from q', walk tests against q before top-k/p, min-p", full_nd, smp(4, 2, 2)};
    k.length = 3;
    k.accept_with_raw_q = true;
    k.expect_fail = true;
    cases.push_back(devc(k));
  }

  for (const auto& c : cases) {
    const auto t0 = std::chrono::steady_clock::now();
    const Outcome o = run_case(c);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool exact = o.max_diff <= 1e-12 && std::fabs(o.mass - 1.0) <= 1e-12;
    const bool pass = c.expect_fail ? !exact : exact;
    if (!pass) ++failures;
    std::printf("  [%s] %s\n        %s | %s | max|diff| %.3g, mass %.15f, %lld seqs, %lld leaves, E[tokens/window] %.4f, P(all accepted) %.4f, P(first rejected) %.4f, %.1f s\n",
                pass ? "pass" : "FAIL", c.name.c_str(), c.cfg.describe().c_str(), c.pol.describe().c_str(), o.max_diff, o.mass,
                static_cast<long long>(o.seqs), static_cast<long long>(o.leaves), o.mean_tokens, o.p_full, o.p_first_reject, secs);
  }
  {
    const Single s = single_position_example();
    const bool ok = std::fabs(s.correct - 0.5) < 1e-15 && std::fabs(s.raw_q - 5.0 / 9.0) < 1e-15 && std::fabs(s.prune_keep_a - 0.55) < 1e-15;
    if (!ok) ++failures;
    std::printf("  [%s] analytical example p=(1/2,1/2), q=(0.9,0.1): P(A) with q' %.15f (want 1/2), drawn from q'=(1,0) but accepted with q %.15f (want 5/9 = %.15f), sampled B pruned by routing %.15f (want 0.55)\n",
                ok ? "pass" : "FAIL", s.correct, s.raw_q, 5.0 / 9.0, s.prune_keep_a);
  }
  {
    const auto t0 = std::chrono::steady_clock::now();
    const Parity pr = row_parity();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool ok = pr.bad == 0;
    if (!ok) ++failures;
    std::printf("  [%s] device sampler rows vs oracle make_dist: %lld rows (point %lld, list %lld, wide %lld), %lld mismatched, max|diff| %.3g, %.1f s\n",
                ok ? "pass" : "FAIL", static_cast<long long>(pr.rows), static_cast<long long>(pr.point), static_cast<long long>(pr.list),
                static_cast<long long>(pr.wide), static_cast<long long>(pr.bad), pr.max_diff, secs);
  }
  {  // the guard: DraftTree::prune refuses sampled drafts
    DraftTree t;
    t.nodes.resize(2);
    t.nodes[0].kind = ProposalMode::Sampled;
    t.nodes[1].parent = 0;
    t.nodes[1].depth = 1;
    bool threw = false;
    try {
      t.prune(1);
    } catch (const std::exception&) {
      threw = true;
    }
    if (!threw) ++failures;
    std::printf("  [%s] DraftTree::prune refuses a sampled draft\n", threw ? "pass" : "FAIL");
  }
  {  // Deployment safety guards: (1) strict all-masked grammar error by default, (2) special/control token guard in relaxed verify
    struct AllMaskedGrammar final : Grammar {
      uint64_t start() const override { return 0; }
      void allowed(uint64_t, std::vector<uint8_t>& allow) const override {
        allow.assign(4, uint8_t{0});
      }
      uint64_t advance(uint64_t s, int32_t) const override { return s; }
    };
    const float logits4[4] = {0.1f, 2.5f, 1.0f, -0.5f};
    SamplerConfig gcfg;
    gcfg.temperature = 0.0f;
    gcfg.grammar = std::make_shared<AllMaskedGrammar>();
    SamplerState gst;
    bool ok_gram = false;
    try {
      (void)make_dist(logits4, 4, gcfg, gst);
    } catch (const std::exception& e) {
      ok_gram = std::string(e.what()).find("every token is masked") != std::string::npos;
    }

    DraftTree st;
    st.nodes.resize(2);
    st.nodes[0].parent = -1;
    st.nodes[0].depth = 0;
    st.nodes[0].token = 10;
    st.nodes[0].kind = ProposalMode::Deterministic;
    st.nodes[0].order = {1};
    st.nodes[1].parent = 0;
    st.nodes[1].depth = 1;
    st.nodes[1].token = 248044;  // Qwen3.8 special/control token boundary
    st.nodes[1].kind = ProposalMode::Deterministic;
    std::vector<float> big_z(248320, -10.0f);  // Qwen3.8 padded vocabulary size (248,320)
    big_z[100] = 5.0f;           // true argmax = 100 (normal token)
    big_z[248044] = 4.9999f;     // special token within R=0.01 of argmax
    const AcceptResult ar = verify_relaxed(st, [&](int32_t) { return big_z; }, 0.01);
    // Reverse direction: never override a true argmax special/control token with a normal runner-up draft.
    DraftTree st_eos = st;
    st_eos.nodes[1].token = 100;
    std::vector<float> eos_z(248320, -10.0f);
    eos_z[248044] = 5.0f;        // true argmax = 248044 (EOS / control token)
    eos_z[100] = 4.9999f;        // normal draft within R=0.01 of argmax
    const AcceptResult ar_eos = verify_relaxed(st_eos, [&](int32_t) { return eos_z; }, 0.01);
    const bool ok_spec = ar.path.empty() && ar.tokens.size() == 1 && ar.tokens[0] == 100 && ar.rejections == 0 &&
                         ar_eos.path.empty() && ar_eos.tokens.size() == 1 && ar_eos.tokens[0] == 248044 && ar_eos.rejections == 0;
    const bool ok = ok_gram && ok_spec;
    if (!ok) ++failures;
    std::printf("  [%s] deployment safety guards (strict grammar mask error + special token >=248044 relaxed-verify guard)\n",
                ok ? "pass" : "FAIL");
  }
  {
    const bool ok_arena = test_proposal_arena();
    if (!ok_arena) ++failures;
    std::printf("  [%s] ProposalArena store/load, empty dist, non-Stored, and OOB/overflow guards\n",
                ok_arena ? "pass" : "FAIL");
    const bool ok_tree = test_draft_tree_bounds();
    if (!ok_tree) ++failures;
    std::printf("  [%s] DraftTree empty/root/pruned/deep/wide DFS and verify p=0/q=0/p==q/relaxed boundaries\n",
                ok_tree ? "pass" : "FAIL");
    const bool ok_state = test_sampler_state_and_dist();
    if (!ok_state) ++failures;
    std::printf("  [%s] SamplerState::committed in-place vs branch-copy and Dist::prob/argmax tie-breaking\n",
                ok_state ? "pass" : "FAIL");
  }
  (void)verbose;
  std::printf("S2 self-test: %s (%d failure%s)\n", failures ? "FAILED" : "all passed", failures, failures == 1 ? "" : "s");
  return failures;
}

}  // namespace vx::spec
