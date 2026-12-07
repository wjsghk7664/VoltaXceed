#include "spec/tree.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

#include "core/error.h"

namespace vx::spec {

exec::ProposalRef ProposalArena::store(const Dist& d, uint32_t xform) {
  if (d.tok.size() != d.p.size())
    fail("spec: proposal distribution tok/p size mismatch ({} vs {})", d.tok.size(), d.p.size());
  if (tok.size() != p.size())
    fail("spec: proposal arena tok/p size mismatch ({} vs {})", tok.size(), p.size());
  constexpr size_t kMaxU32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
  if (tok.size() > kMaxU32 || d.size() > kMaxU32 || d.size() > kMaxU32 - tok.size())
    fail("spec: proposal arena offset/support overflow");
  exec::ProposalRef r{};
  r.kind = exec::ProposalKind::Stored;
  r.xform = xform;
  r.off = static_cast<uint32_t>(tok.size());
  r.support = static_cast<uint32_t>(d.size());
  r.q_token = 0.f;
  tok.insert(tok.end(), d.tok.begin(), d.tok.end());
  p.insert(p.end(), d.p.begin(), d.p.end());
  return r;
}

Dist ProposalArena::load(const exec::ProposalRef& r) const {
  if (r.kind != exec::ProposalKind::Stored) fail("spec: proposal is not stored");
  if (tok.size() != p.size())
    fail("spec: proposal arena tok/p size mismatch ({} vs {})", tok.size(), p.size());
  const size_t off = static_cast<size_t>(r.off);
  const size_t sup = static_cast<size_t>(r.support);
  if (off > tok.size() || sup > tok.size() - off)
    fail("spec: proposal reference out of bounds (off={}, support={}, size={})", off, sup, tok.size());
  Dist d;
  const auto off_diff = static_cast<std::ptrdiff_t>(off);
  const auto end_diff = static_cast<std::ptrdiff_t>(off + sup);
  d.tok.assign(tok.begin() + off_diff, tok.begin() + end_diff);
  d.p.assign(p.begin() + off_diff, p.begin() + end_diff);
  return d;
}

int32_t DraftTree::max_depth() const {
  int32_t m = 0;
  for (const auto& n : nodes)
    if (!n.pruned) m = std::max(m, n.depth);
  return m;
}

std::vector<int32_t> DraftTree::dfs_order() const {
  std::vector<int32_t> out;
  if (nodes.empty()) return out;
  out.reserve(nodes.size());
  std::vector<int32_t> st;
  st.reserve(nodes.size());
  st.push_back(0);
  while (!st.empty()) {
    const int32_t i = st.back();
    st.pop_back();
    if (i < 0 || static_cast<size_t>(i) >= nodes.size())
      fail("spec: invalid node index {} in dfs_order", i);
    const DraftNode& node = nodes[static_cast<size_t>(i)];
    if (node.pruned) continue;
    out.push_back(i);
    const auto& ch = node.children;
    for (size_t k = ch.size(); k-- > 0;) st.push_back(ch[k]);
  }
  return out;
}

void DraftTree::prune(int32_t i) {
  if (i <= 0) fail("spec: the root cannot be pruned");
  if (static_cast<size_t>(i) >= nodes.size())
    fail("spec: invalid node index {} for prune", i);
  const int32_t par_idx = nodes[static_cast<size_t>(i)].parent;
  if (par_idx < 0 || static_cast<size_t>(par_idx) >= nodes.size())
    fail("spec: invalid parent index {} for prune", par_idx);
  const auto& par = nodes[static_cast<size_t>(par_idx)];
  if (par.kind != ProposalMode::Deterministic)
    fail("spec: pruning a sampled draft by its identity breaks the target distribution");
  std::vector<int32_t> st;
  st.reserve(nodes.size());
  st.push_back(i);
  while (!st.empty()) {
    const int32_t k = st.back();
    st.pop_back();
    if (k < 0 || static_cast<size_t>(k) >= nodes.size())
      fail("spec: invalid child index {} in prune", k);
    nodes[static_cast<size_t>(k)].pruned = true;
    for (int32_t c : nodes[static_cast<size_t>(k)].children) st.push_back(c);
  }
}

std::string DraftTree::describe() const {
  int32_t live = 0;
  for (size_t i = 1; i < nodes.size(); ++i) live += nodes[i].pruned ? 0 : 1;
  return std::format("tree root@{} nodes {} (live {}) depth {}", root_pos, draft_nodes(), live, max_depth());
}

bool DepthRule::keep(bool prose, int32_t depth, double path_q, double relax_r, double row_scale) const {
  size_t b = 0;
  while (b + 1 < edges.size() && path_q >= edges[b + 1]) ++b;
  const size_t d = static_cast<size_t>(depth);
  const double row = (d >= 1 && d < win_ms.size() ? win_ms[d] - win_ms[d - 1] : row_ms) * (row_scale > 0.0 ? row_scale : 1.0);
  const double p_base = p[prose ? 1 : 0][b];
  const double p_eff = relax_r > 0.0 ? std::min(1.0, p_base * (1.0 + 0.42 * (1.0 - relax_r) * static_cast<double>(depth))) : p_base;
  return p_eff * tok_ms >= row + (depth >= 2 ? pass_ms : 0.0);
}

std::string DepthRule::describe() const {
  std::string w;
  for (double x : win_ms) w += std::format("{}{:.2f}", w.empty() ? "" : " ", x);
  return std::format("depth rule (row {:g} ms, pass {:g} ms, token {:g} ms, {} bins{})", row_ms, pass_ms, tok_ms, edges.size(),
                     w.empty() ? "" : ", window ms by rows " + w);
}

std::shared_ptr<const DepthRule> DepthRule::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("spec: cannot read depth rule {}", path);
  auto r = std::make_shared<DepthRule>();
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key) || key[0] == '#') continue;
    std::vector<double> v;
    for (double x; ss >> x;) v.push_back(x);
    if (key == "row_ms" && v.size() == 1) r->row_ms = v[0];
    else if (key == "pass_ms" && v.size() == 1) r->pass_ms = v[0];
    else if (key == "tok_ms" && v.size() == 1) r->tok_ms = v[0];
    else if (key == "edges") r->edges = v;
    else if (key == "p0") r->p[0] = v;
    else if (key == "p1") r->p[1] = v;
    else if (key == "win_ms") r->win_ms = v;
    else fail("spec: depth rule {}: bad line '{}'", path, line);
  }
  const auto& e = r->edges;
  if (e.empty() || e[0] != 0.0 || !std::is_sorted(e.begin(), e.end()) || std::adjacent_find(e.begin(), e.end()) != e.end())
    fail("spec: depth rule {}: edges must start at 0 and rise", path);
  for (const auto& pv : r->p)
    if (pv.size() != e.size() || std::any_of(pv.begin(), pv.end(), [](double x) { return !(x >= 0.0 && x <= 1.0); }))
      fail("spec: depth rule {}: p0 / p1 need one probability in [0, 1] per bin", path);
  if (!(r->row_ms >= 0.0) || !(r->pass_ms >= 0.0) || !(r->tok_ms > 0.0)) fail("spec: depth rule {}: costs must be >= 0, token > 0", path);
  if (std::any_of(r->win_ms.begin(), r->win_ms.end(), [](double x) { return !(x > 0.0); }))
    fail("spec: depth rule {}: win_ms needs positive window times", path);
  return r;
}

std::shared_ptr<const DepthRule> DepthRule::default_16g() {
  static const std::shared_ptr<const DepthRule> kRule = [] {
    auto r = std::make_shared<DepthRule>();
    r->row_ms = 6.974;
    r->pass_ms = 0.616;
    r->tok_ms = 14.591;
    r->win_ms = {20.366, 23.600, 26.234, 30.068, 38.093, 45.123, 50.879, 63.519};
    r->edges = {0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95};
    r->p[0] = {0.011255, 0.032520, 0.080472, 0.138418, 0.224369, 0.308266,
               0.427447, 0.534551, 0.599935, 0.701444, 0.787417, 0.973847};
    r->p[1] = {0.001693, 0.020272, 0.049311, 0.092279, 0.160410, 0.241410,
               0.308235, 0.382293, 0.478952, 0.639651, 0.695825, 0.913957};
    return r;
  }();
  return kRule;
}

std::string TreePolicy::describe() const {
  const std::string conf = q_conf > 0 ? std::format(" conf{:g}", q_conf) : "";
  if (chain()) return std::format("chain {}{}{}", max_depth, conf, depth_rule ? " + " + depth_rule->describe() : "");
  return std::format("{} tree n{} d{} b{}{}{}{}", kind == ProposalMode::Deterministic ? "det" : "sampled", max_nodes, max_depth,
                     branch, conf, q_min_p > 0 ? std::format(" qminp{:g}", q_min_p) : "",
                     expand_min_path_q > 0 ? std::format(" expand>={:g}", expand_min_path_q) : "");
}

Dist prune_min_p(const Dist& q, float ratio) {
  if (ratio <= 0.f || q.empty()) return q;
  double mx = 0;
  for (double v : q.p) mx = std::max(mx, v);
  const double thr = static_cast<double>(ratio) * mx;
  Dist r;
  r.tok.reserve(q.size());
  r.p.reserve(q.size());
  double s = 0;
  for (size_t i = 0; i < q.size(); ++i)
    if (q.p[i] >= thr) {
      r.tok.push_back(q.tok[i]);
      r.p.push_back(q.p[i]);
      s += q.p[i];
    }
  for (auto& v : r.p) v /= s;
  return r;
}

bool PhiloxDecider::coin(double a, int32_t pos, int32_t node, int32_t draw) {
  return uniform(seed_, pos, node, draw, Draw::Accept) < a;
}
int32_t PhiloxDecider::pick(const Dist& d, int32_t pos, int32_t node, int32_t draw, Draw use) {
  return sample_index(d, uniform(seed_, pos, node, draw, use));
}

namespace {

DraftNode& add_node(DraftTree& t, int32_t parent, int32_t token, double path_q) {
  DraftNode n;
  n.token = token;
  n.parent = parent;
  n.depth = t.nodes[static_cast<size_t>(parent)].depth + 1;
  n.id = static_cast<int32_t>(t.nodes.size());
  n.path_q = path_q;
  t.nodes.push_back(n);
  const int32_t idx = static_cast<int32_t>(t.nodes.size()) - 1;
  t.nodes[static_cast<size_t>(parent)].children.push_back(idx);
  t.inclusion.push_back(idx);
  return t.nodes.back();
}

// top-n tokens of q after optional q_min_p and confidence filtering (probability descending, ties: lower id)
std::vector<std::pair<int32_t, double>> filter_top_tokens(const Dist& q, int32_t n, bool use_min_p, double min_p_thr,
                                                          bool use_conf, double qc, double path_q, double min_pq) {
  std::vector<std::pair<int32_t, double>> v;
  if (n <= 0 || q.empty()) return v;
  v.reserve(q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    const double qp = q.p[i];
    if (use_min_p && !(qp >= min_p_thr)) continue;
    if (use_conf && !(qp >= qc && path_q * qp >= min_pq)) continue;
    v.push_back({q.tok[i], qp});
  }
  const auto cmp = [](const auto& a, const auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); };
  if (static_cast<int32_t>(v.size()) > n) {
    std::partial_sort(v.begin(), v.begin() + n, v.end(), cmp);
    v.resize(static_cast<size_t>(n));
  } else {
    std::sort(v.begin(), v.end(), cmp);
  }
  return v;
}

}  // namespace

// Deterministic best-first, exact: a candidate (parent, token) enters the tree in strict order of path q. Each pass the
// drafter expands the best `w` candidates that may still have children (a candidate gets its node - and its drafter
// step - when it is expanded, before it is added, so its children are known when it is popped); popping stops at the
// first candidate that could have children but is not expanded yet. Expanded candidates that never get in stay as
// pruned nodes (not tested, no rows).
// Sampled: each pass draws k children (k from pre-draw information only: branch, the budget reserved in pre-draw
// order) for the frontier nodes in order of cumulative q; every draw is kept (repeats merge into one node, the draw
// sequence keeps the multiplicity).
TreeBuilder::TreeBuilder(int32_t root_token, int32_t root_pos, const TreePolicy& pol, Decider& dec) : pol_(pol), dec_(dec) {
  t_.root_pos = root_pos;
  DraftNode root;
  root.token = root_token;
  root.kind = pol.kind;
  t_.nodes.push_back(root);
  if (pol.max_nodes > 0 && pol.max_depth > 0) {
    want_ = {0};
    if (pol.kind == ProposalMode::Sampled) ks_ = {std::min(pol.branch, pol.max_nodes)}, reserved_ = ks_[0];
  }
}

bool TreeBuilder::may_expand(const Pending& c) const {
  const int32_t depth = t_.nodes[static_cast<size_t>(c.parent)].depth + 1;
  const bool in_burst = pol_.burst_max_nodes > pol_.max_nodes && pol_.chain() && depth >= pol_.max_depth;
  const int32_t eff_max_depth = in_burst ? pol_.burst_max_nodes : pol_.max_depth;
  if (depth >= eff_max_depth || c.pq < pol_.expand_min_path_q) return false;
  if (in_burst) {
    const double req_pq = depth == pol_.max_depth
                              ? pol_.burst_path_q
                              : pol_.burst_path_q * std::pow(std::max(0.5, static_cast<double>(pol_.burst_q_conf)),
                                                             static_cast<double>(depth - pol_.max_depth));
    if (c.pq < req_pq) return false;
  }
  if (pol_.depth_rule && pol_.chain()) {
    static const double q_cap = [] {
      const char* s = std::getenv("VX_EXPAND_Q_CAP");
      return s && *s ? std::stod(s) : 1.0;
    }();
    if (q_cap > 0.0 && !pol_.depth_rule->keep(pol_.prose_now, depth + 1, c.pq * q_cap, pol_.relax_r, pol_.row_scale)) return false;
  }
  return true;
}

void TreeBuilder::feed(const std::vector<Dist>& qs) {
  if (qs.size() != want_.size()) fail("spec: builder fed {} distributions for {} nodes", qs.size(), want_.size());
  std::vector<int32_t> asked;
  asked.swap(want_);
  if (pol_.kind == ProposalMode::Deterministic) feed_deterministic(asked, qs);
  else feed_sampled(asked, qs);
}

void TreeBuilder::feed_deterministic(const std::vector<int32_t>& asked, const std::vector<Dist>& qs) {
  const auto order = [](const Pending& a, const Pending& b) { return a.pq > b.pq || (a.pq == b.pq && a.seq < b.seq); };
  for (size_t k = 0; k < asked.size(); ++k) {
    const int32_t v = asked[k];
    t_.nodes[static_cast<size_t>(v)].expanded = true;
    const DraftNode& nv = t_.nodes[static_cast<size_t>(v)];
    const bool burst_step = pol_.burst_max_nodes > pol_.max_nodes && pol_.chain() && nv.depth >= pol_.max_depth;
    const float eff_q_conf = burst_step ? std::max(pol_.q_conf, pol_.burst_q_conf) : pol_.q_conf;
    // deterministic candidates: any rule is exact (rule 3); q-only filtering without renormalising keeps path q honest
    const Dist& q_src = qs[k];
    double min_p_thr = 0.0;
    const bool use_min_p = pol_.q_min_p > 0.f;
    if (use_min_p) {
      double mx = 0;
      for (double p : q_src.p) mx = std::max(mx, p);
      min_p_thr = static_cast<double>(pol_.q_min_p) * mx;
    }
    bool use_conf = false;
    double qc = 0.0, min_pq = 0.0;
    if (eff_q_conf > 0.f) {
      static const double dr_qconf = [] {
        const char* s = std::getenv("VX_DR_QCONF");
        return s && *s ? std::stod(s) : 0.0;
      }();
      static const double env_d2 = [] {
        const char* s = std::getenv("VX_PW_D2_QCONF");
        return (s && *s) ? std::stod(s) : -1.0;
      }();
      static const double env_d3 = [] {
        const char* s = std::getenv("VX_PW_D3_QCONF");
        return (s && *s) ? std::stod(s) : -1.0;
      }();
      static const double env_d3p = [] {
        const char* s = std::getenv("VX_PW_D3_PATH_Q");
        return (s && *s) ? std::stod(s) : -1.0;
      }();
      const double d2_qconf = pol_.d2_qconf >= 0.0 ? pol_.d2_qconf : env_d2;
      const double d3_qconf = pol_.d3_qconf >= 0.0 ? pol_.d3_qconf : env_d3;
      const double d3_path_q = pol_.d3_path_q >= 0.0 ? pol_.d3_path_q : env_d3p;
      qc = (!burst_step && pol_.depth_rule && pol_.chain() && dr_qconf >= 0.0)
               ? dr_qconf
               : static_cast<double>(eff_q_conf);
      if (!burst_step && pol_.chain()) {
        if (nv.depth == 1 && d2_qconf > qc) qc = d2_qconf;
        if (nv.depth == 2 && d3_qconf > qc) qc = d3_qconf;
      }
      min_pq = (!burst_step && pol_.chain() && nv.depth == 2 && d3_path_q > 0.0) ? d3_path_q : 0.0;
      use_conf = qc > 0.0 || min_pq > 0.0;
    }
    auto kids = filter_top_tokens(q_src, pol_.branch, use_min_p, min_p_thr, use_conf, qc, nv.path_q, min_pq);
    if (pol_.depth_rule && pol_.chain()) {  // a draft enters only if its expected value covers its row (+ pass)
      std::erase_if(kids, [&](const auto& kp) { return !pol_.depth_rule->keep(pol_.prose_now, nv.depth + 1, nv.path_q * kp.second, pol_.relax_r, pol_.row_scale); });
    }
    if (v == 0) {
      pend_.reserve(pend_.size() + kids.size());
      for (const auto& [tk, p] : kids) pend_.push_back({p, 0, tk, seq_++, -1, {}});
    } else {
      for (auto& c : pend_)
        if (c.node == v) {
          c.kids = std::move(kids);
          break;
        }
    }
  }
  const int32_t eff_max_nodes = (pol_.burst_max_nodes > pol_.max_nodes && pol_.chain()) ? pol_.burst_max_nodes : pol_.max_nodes;
  const int32_t w = pol_.per_pass > 0 ? pol_.per_pass : eff_max_nodes;
  std::sort(pend_.begin(), pend_.end(), order);
  // pop while the best is ready: expanded, or a node that will never have children (or no budget left for them)
  while (!pend_.empty() && included_ < eff_max_nodes) {
    const bool last = included_ + 1 >= eff_max_nodes;
    const bool ready = pend_.front().node >= 0 ? t_.nodes[static_cast<size_t>(pend_.front().node)].expanded : false;
    if (!ready && may_expand(pend_.front()) && !last) break;
    Pending c = std::move(pend_.front());
    pend_.erase(pend_.begin());
    int32_t idx = c.node;
    if (idx < 0) idx = add_node(t_, c.parent, c.token, c.pq).id;
    else t_.inclusion.push_back(idx);
    t_.nodes[static_cast<size_t>(idx)].pruned = false;
    t_.nodes[static_cast<size_t>(idx)].kind = ProposalMode::Deterministic;
    t_.nodes[static_cast<size_t>(c.parent)].order.push_back(idx);
    ++included_;
    if (ready && !last && !c.kids.empty()) {
      for (const auto& [tk, p] : c.kids) pend_.push_back({c.pq * p, idx, tk, seq_++, -1, {}});
      std::sort(pend_.begin(), pend_.end(), order);
    }
  }
  if (included_ >= eff_max_nodes || pend_.empty()) return;
  // the next drafter pass: the best w expandable candidates (they get their nodes now, pruned until popped). Only the
  // first (budget left) candidates of the order can still get in - the ones above them, or their children, fill the
  // budget first - so nothing past them is expanded (the tree is the same, the passes are shorter)
  const size_t can_enter = static_cast<size_t>(eff_max_nodes - included_);
  for (size_t k = 0; k < pend_.size() && k < can_enter && static_cast<int32_t>(want_.size()) < w; ++k)
    if (pend_[k].node < 0 && may_expand(pend_[k])) {
      DraftNode& n = add_node(t_, pend_[k].parent, pend_[k].token, pend_[k].pq);
      n.pruned = true;
      t_.inclusion.pop_back();
      pend_[k].node = n.id;
      want_.push_back(n.id);
    }
}

void TreeBuilder::feed_sampled(const std::vector<int32_t>& asked, const std::vector<Dist>& qs) {
  for (size_t j = 0; j < asked.size(); ++j) {
    const int32_t v = asked[j];
    const Dist q = prune_min_p(qs[j], pol_.q_min_p);
    {
      auto& nv = t_.nodes[static_cast<size_t>(v)];
      nv.expanded = true;
      nv.kind = ProposalMode::Sampled;
      nv.qref = t_.arena.store(q, 0);
    }
    if (!q.empty()) {
      const int32_t pos = t_.root_pos + t_.nodes[static_cast<size_t>(v)].depth + 1, id = t_.nodes[static_cast<size_t>(v)].id;
      for (int32_t d = 0; d < ks_[j]; ++d) {
        const int32_t ix = dec_.pick(q, pos, id, d, Draw::Draft);
        add_draw(v, q.tok[static_cast<size_t>(ix)], q.p[static_cast<size_t>(ix)]);
      }
    }
  }
  next_sampled_pass();
}

void TreeBuilder::feed_drawn(const std::vector<std::vector<std::pair<int32_t, double>>>& drawn) {
  if (pol_.kind != ProposalMode::Sampled) fail("spec: feed_drawn is for sampled trees");
  if (drawn.size() != want_.size()) fail("spec: builder fed draws for {} nodes, {} asked", drawn.size(), want_.size());
  std::vector<int32_t> asked;
  asked.swap(want_);
  for (size_t j = 0; j < asked.size(); ++j) {
    const int32_t v = asked[j];
    if (static_cast<int32_t>(drawn[j].size()) != ks_[j]) fail("spec: node {} got {} draws, {} asked", v, drawn[j].size(), ks_[j]);
    auto& nv = t_.nodes[static_cast<size_t>(v)];
    nv.expanded = true;
    nv.kind = ProposalMode::Sampled;
    nv.qref = exec::ProposalRef{};
    nv.qref.kind = exec::ProposalKind::Recompute;
    nv.qref.off = static_cast<uint32_t>(v);
    for (const auto& [tk, q] : drawn[j]) {
      if (tk < 0 || !(q > 0)) continue;
      add_draw(v, tk, q);
    }
  }
  next_sampled_pass();
}

// one draw at node v: repeats merge into one child, the draw sequence keeps the multiplicity
void TreeBuilder::add_draw(int32_t v, int32_t tk, double q) {
  int32_t child = -1;
  for (int32_t c : t_.nodes[static_cast<size_t>(v)].children)
    if (t_.nodes[static_cast<size_t>(c)].token == tk) child = c;
  if (child < 0) {
    const double pq = t_.nodes[static_cast<size_t>(v)].path_q * q;
    child = add_node(t_, v, tk, pq).id;
    t_.nodes[static_cast<size_t>(child)].kind = ProposalMode::Sampled;
    if (t_.nodes[static_cast<size_t>(child)].depth < pol_.max_depth && pq >= pol_.expand_min_path_q) frontier_.push_back(child);
  }
  t_.nodes[static_cast<size_t>(v)].order.push_back(child);
}

// the next pass: frontier in pre-draw order (cumulative q, then id), k from the budget reserved so far
void TreeBuilder::next_sampled_pass() {
  std::sort(frontier_.begin(), frontier_.end(), [&](int32_t a, int32_t b) {
    const auto& na = t_.nodes[static_cast<size_t>(a)];
    const auto& nb = t_.nodes[static_cast<size_t>(b)];
    return na.path_q > nb.path_q || (na.path_q == nb.path_q && na.id < nb.id);
  });
  ks_.clear();
  size_t used = 0;
  for (int32_t v : frontier_) {
    if (pol_.per_pass > 0 && static_cast<int32_t>(want_.size()) >= pol_.per_pass) break;
    const int32_t k = std::min(pol_.branch, pol_.max_nodes - reserved_);
    if (k <= 0) break;
    reserved_ += k;
    want_.push_back(v);
    ks_.push_back(k);
    ++used;
  }
  frontier_.erase(frontier_.begin(), frontier_.begin() + static_cast<std::ptrdiff_t>(used));
  if (want_.empty()) frontier_.clear();
}

DraftTree build_tree(int32_t root_token, int32_t root_pos, const TreePolicy& pol, const DrafterFn& drafter, Decider& dec) {
  TreeBuilder b(root_token, root_pos, pol, dec);
  while (!b.done()) {
    std::vector<Dist> qs;
    drafter(b.tree(), b.want(), qs);
    b.feed(qs);
  }
  return b.take();
}

int32_t specfit_select(DraftTree& t, const std::function<double(int32_t)>& cost) {
  for (const auto& n : t.nodes)
    if (n.kind != ProposalMode::Deterministic) fail("spec: SpecFit subtree choice is for deterministic candidates only");
  const int32_t N = static_cast<int32_t>(t.inclusion.size());
  double e = 1.0, best = 1.0 / cost(0);
  int32_t keep = 0;
  for (int32_t n = 1; n <= N; ++n) {
    e += t.nodes[static_cast<size_t>(t.inclusion[static_cast<size_t>(n - 1)])].path_q;
    const double r = e / cost(n);
    if (r > best) best = r, keep = n;
  }
  for (int32_t n = keep; n < N; ++n) {
    const int32_t i = t.inclusion[static_cast<size_t>(n)];
    if (!t.nodes[static_cast<size_t>(i)].pruned) t.prune(i);
  }
  return keep;
}

AcceptResult verify_tree(const DraftTree& t, const TargetFn& target, Decider& dec) {
  if (t.nodes.empty()) fail("spec: cannot verify an empty draft tree");
  AcceptResult res;
  int32_t v = 0;
  for (;;) {
    const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
    const Dist& p_init = target(v);
    Dist p_mut;
    const Dist* p_cur = &p_init;
    const int32_t pos = t.root_pos + nv.depth + 1;
    int32_t accepted = -1, tries = 0;
    Dist q;
    if (nv.kind == ProposalMode::Sampled && !nv.order.empty()) q = t.arena.load(nv.qref);
    for (size_t j = 0; j < nv.order.size(); ++j) {
      const int32_t c = nv.order[j];
      const DraftNode& nc = t.nodes[static_cast<size_t>(c)];
      if (nc.pruned) continue;
      double a;
      if (nv.kind == ProposalMode::Deterministic) {
        a = p_cur->prob(nc.token);
      } else {
        const double qx = q.prob(nc.token);
        if (qx <= 0) fail("spec: sampled draft {} has q' = 0", nc.token);
        a = std::min(1.0, p_cur->prob(nc.token) / qx);
      }
      const bool ok = a >= 1.0 ? true : (a <= 0.0 ? false : dec.coin(a, pos, nv.id, static_cast<int32_t>(j)));
      if (ok) {
        accepted = c;
        break;
      }
      ++tries;
      p_mut = nv.kind == ProposalMode::Deterministic ? remove_token(*p_cur, nc.token) : residual(*p_cur, q);
      p_cur = &p_mut;
      if (p_cur->empty()) fail("spec: empty residual after a rejection of positive probability");
    }
    if (accepted >= 0) {
      res.path.push_back(accepted);
      res.tokens.push_back(t.nodes[static_cast<size_t>(accepted)].token);
      v = accepted;
      continue;
    }
    const int32_t ix = dec.pick(*p_cur, pos, nv.id, tries, Draw::Residual);
    res.tokens.push_back(p_cur->tok[static_cast<size_t>(ix)]);
    res.final_from_residual = tries > 0;
    res.rejections = tries;
    return res;
  }
}

AcceptResult verify_relaxed(const DraftTree& t, const std::function<std::vector<float>(int32_t)>& zrow, double R,
                            std::optional<bool> mtp3_runner_up_override) {
  if (t.nodes.empty()) fail("spec: cannot verify an empty draft tree");
  const bool mtp3_ru = mtp3_runner_up_override.has_value() ? *mtp3_runner_up_override : [] {
    const char* s = std::getenv("VX_MTP3_RUNNER_UP");
    return s && *s && std::atoi(s) != 0;
  }();
  AcceptResult res;
  int32_t v = 0;
  for (;;) {
    const DraftNode& nv = t.nodes[static_cast<size_t>(v)];
    const std::vector<float> z = zrow(v);
    if (z.empty()) fail_request(-1, "verify_relaxed: empty logits");
    int32_t am = -1;  // argmax over finite logits, ties: the lower id
    for (int32_t i = 0; i < static_cast<int32_t>(z.size()); ++i) {
      const float zi = z[static_cast<size_t>(i)];
      if (std::isfinite(zi) && (am < 0 || zi > z[static_cast<size_t>(am)])) am = i;
    }
    if (am < 0) fail_request(-1, "verify_relaxed: all logits are masked or non-finite");
    const float zmax = z[static_cast<size_t>(am)];
    // in the top 20 (rank by logit, ties: lower id) with p(t) >= R x p_max
    // Control/special token guard: never accept a non-argmax special/control token (or override a true
    // argmax special/control token, id >= 248044 in Qwen3.8) via relaxed verification.
    const int32_t special_start = z.size() == 248320 ? 248044 : static_cast<int32_t>(z.size());
    auto passes = [&](int32_t tk) {
      if (tk < 0 || tk >= static_cast<int32_t>(z.size())) return false;
      if (am >= special_start || tk >= special_start) return false;
      const float zt = z[static_cast<size_t>(tk)];
      if (!(R > 0.0) || !std::isfinite(zt) || !std::isfinite(zmax)) return false;
      const double rel = std::exp(static_cast<double>(zt) - static_cast<double>(zmax));
      const double r_min = mtp3_ru ? 0.65 * R : R;
      if (!(rel >= r_min)) return false;
      int above = 0;
      for (int32_t i = 0; i < static_cast<int32_t>(z.size()) && above < 20; ++i)
        above += (z[static_cast<size_t>(i)] > zt || (z[static_cast<size_t>(i)] == zt && i < tk)) ? 1 : 0;
      return (rel >= R && above < 20) || (mtp3_ru && above == 1 && rel >= r_min);
    };
    int32_t accepted = -1;
    for (int32_t c : nv.order)
      if (!t.nodes[static_cast<size_t>(c)].pruned && t.nodes[static_cast<size_t>(c)].token == am) {
        accepted = c;
        break;
      }
    if (accepted < 0)
      for (int32_t c : nv.order)
        if (!t.nodes[static_cast<size_t>(c)].pruned && passes(t.nodes[static_cast<size_t>(c)].token)) {
          accepted = c;
          ++res.rejections;
          break;
        }
    if (accepted >= 0) {
      res.path.push_back(accepted);
      res.tokens.push_back(t.nodes[static_cast<size_t>(accepted)].token);
      v = accepted;
      continue;
    }
    res.tokens.push_back(am);
    return res;
  }
}

}  // namespace vx::spec
