// S5 RAM market and use model, see ram_market.h.
#include "tier/ram_market.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>

namespace vx::tier {

namespace {
struct PowLut {
  double d = 0.0;
  double tab[4096];
  double eval(double factor, uint64_t dt) {
    if (d != factor) {
      d = factor;
      for (int k = 0; k < 4096; ++k) {
        tab[k] = std::pow(factor, static_cast<double>(k));
      }
    }
    return dt < 4096 ? tab[dt] : std::pow(factor, static_cast<double>(dt));
  }
};
}  // namespace

// ---- UseModel ---------------------------------------------------------------------------------------------------------
UseModel::UseModel(size_t n_items, const UseParams& p)
    : p_(p),
      ds_(0.5),
      dl_(0.5),
      alpha_(0.5) {
  p_.h_short = (std::isfinite(p.h_short) && p.h_short > 0.0) ? std::clamp(p.h_short, 0.05, 1e9) : 1.0;
  p_.h_long = (std::isfinite(p.h_long) && p.h_long > 0.0) ? std::clamp(p.h_long, 0.05, 1e9) : 1.0;
  p_.conv_tau = (std::isfinite(p.conv_tau) && p.conv_tau > 0.0) ? std::clamp(p.conv_tau, 0.05, 1e9) : 1.0;
  p_.alpha0 = std::isfinite(p.alpha0) ? std::clamp(p.alpha0, 0.05, 0.95) : 0.5;
  ds_ = std::exp2(-1.0 / p_.h_short);
  dl_ = std::exp2(-1.0 / p_.h_long);
  alpha_ = p_.alpha0;
  long_.assign(n_items, {});
  long_last_.assign(n_items, 0);
  ghost_cap_ = p.ghosts ? p.ghosts : std::max<size_t>(64, n_items / 8);
}

double UseModel::decayed(const Count& c, double d) const {
  if (c.v == 0.0f) return 0.0;
  thread_local PowLut lut_s, lut_l;
  const uint64_t dt = w_ - c.w;
  const double f = (d == ds_) ? lut_s.eval(d, dt) : lut_l.eval(d, dt);
  return static_cast<double>(c.v) * f;
}

void UseModel::bump(Count& c, double d) {
  c.v = static_cast<float>(decayed(c, d) + 1.0);
  c.w = static_cast<uint32_t>(w_);
}

void UseModel::set_prior(size_t item, double p) {
  if (item >= long_.size()) return;
  const double cp = std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0;
  long_[item].v = static_cast<float>(cp * dl_ / (1.0 - dl_));  // rate_long() reads p back
  long_[item].w = static_cast<uint32_t>(w_);
}

void UseModel::begin_window() {
  double total = 0;
  for (auto& [id, c] : conv_) {
    if (std::isfinite(c.rows_now) && c.rows_now > 0.0) total += c.rows_now;
  }
  const double a = 1.0 - std::exp(-1.0 / p_.conv_tau);
  const bool valid_total = std::isfinite(total) && total > 0.0;
  for (auto& [id, c] : conv_) {
    const double rn = (std::isfinite(c.rows_now) && c.rows_now > 0.0) ? c.rows_now : 0.0;
    const double s = valid_total ? std::clamp(rn / total, 0.0, 1.0) : 0.0;
    c.share = c.share > 0 || s > 0 ? c.share + a * (s - c.share) : 0.0;
    if (!std::isfinite(c.share)) c.share = s;
    if (c.share <= 0 && s > 0) c.share = s;
    c.rows_now = 0;
  }
  ++w_;
}

void UseModel::use(size_t item, int conv) {
  if (item >= long_.size()) return;
  const uint32_t tag = static_cast<uint32_t>(w_ + 1);
  if (long_last_[item] != tag) {
    bump(long_[item], dl_);
    long_last_[item] = tag;
  }
  Conv& c = conv_[conv];
  if (c.s.empty()) {
    c.s.assign(long_.size(), {});
    c.last_use.assign(long_.size(), 0);
  }
  if (c.last_use[item] != tag) {
    bump(c.s[item], ds_);
    c.last_use[item] = tag;
  }
}

void UseModel::activity(int conv, double rows) {
  if (!std::isfinite(rows) || rows <= 0.0) return;
  Conv& c = conv_[conv];
  if (c.s.empty()) {
    c.s.assign(long_.size(), {});
    c.last_use.assign(long_.size(), 0);
  }
  c.rows_now += rows;
  if (c.share <= 0) c.share = 1e-6;  // a new conversation counts from its first window
}

void UseModel::end_conversation(int conv) {
  conv_.erase(conv);
  if (conv_.empty()) std::fill(long_last_.begin(), long_last_.end(), 0u);
}

double UseModel::rate_short(size_t item) const {
  if (item >= long_.size()) return 0.0;
  if (conv_.size() == 1) {
    const Conv& c = conv_.begin()->second;
    return c.share > 0 && item < c.s.size() ? std::min(1.0, decayed(c.s[item], ds_) * (1.0 - ds_) / ds_) : 0.0;
  }
  double num = 0, den = 0;
  for (const auto& [id, c] : conv_) {
    if (c.share <= 0 || item >= c.s.size()) continue;
    num += c.share * decayed(c.s[item], ds_);
    den += c.share;
  }
  // counts were last bumped in the window that just ended (begin_window has moved the clock on): / d undoes that step
  return den > 0 ? std::min(1.0, num / den * (1.0 - ds_) / ds_) : 0.0;
}

double UseModel::rate_long(size_t item) const {
  if (item >= long_.size()) return 0.0;
  return std::min(1.0, decayed(long_[item], dl_) * (1.0 - dl_) / dl_);
}

double UseModel::p_use(size_t item) const {
  if (item >= long_.size()) return 0.0;
  const double raw = alpha_ * rate_short(item) + (1.0 - alpha_) * rate_long(item);
  return std::isfinite(raw) ? std::clamp(raw, 0.0, 1.0) : 0.0;
}

void UseModel::evicted(size_t item) {
  if (item >= long_.size()) return;
  const uint8_t label = alpha_ * rate_short(item) >= (1.0 - alpha_) * rate_long(item) ? 1 : 2;
  const auto existing = ghost_.find(item);
  if (existing != ghost_.end()) {
    existing->second.label = label;
    return;  // already in the FIFO: keep its place
  }
  ghost_fifo_.push_back(item);
  auto node = std::prev(ghost_fifo_.end());
  ghost_.emplace(item, GhostEntry{label, node});
  while (ghost_fifo_.size() > ghost_cap_) {
    ghost_.erase(ghost_fifo_.front());
    ghost_fifo_.pop_front();
  }
}

void UseModel::demand_miss(size_t item) {
  const auto it = ghost_.find(item);
  if (it == ghost_.end()) return;
  size_t nr = 0, nf = 0;
  for (const auto& [k, ge] : ghost_) (ge.label == 1 ? nr : nf) += 1;
  const double c = static_cast<double>(ghost_cap_);
  if (it->second.label == 1) {
    alpha_ = std::min(0.95, alpha_ + std::max(1.0, static_cast<double>(nf) / std::max<size_t>(1, nr)) / c);
    ++gh_r_;
  } else {
    alpha_ = std::max(0.05, alpha_ - std::max(1.0, static_cast<double>(nr) / std::max<size_t>(1, nf)) / c);
    ++gh_f_;
  }
  ghost_fifo_.erase(it->second.it);
  ghost_.erase(it);
}

// ---- RamMarket ---------------------------------------------------------------------------------------------------------
RamMarket::RamMarket(std::string name, std::vector<RamClass> classes, size_t n_items, std::function<int(size_t)> item_class,
                     std::function<size_t(const mem::Item&)> index_of, std::function<mem::Item(size_t)> item_of)
    : name_(std::move(name)), cls_(std::move(classes)), cls_of_(std::move(item_class)), index_of_(std::move(index_of)), item_of_(std::move(item_of)) {
  owner_.resize(cls_.size());
  gen_.resize(cls_.size());
  free_.resize(cls_.size());
  for (size_t c = 0; c < cls_.size(); ++c) {
    owner_[c].assign(static_cast<size_t>(cls_[c].n_slots), -1);
    gen_[c].assign(static_cast<size_t>(cls_[c].n_slots), 0);
    for (int s = cls_[c].n_slots - 1; s >= 0; --s) free_[c].push_back(s);
    cap_ += cls_[c].bytes * static_cast<uint64_t>(cls_[c].n_slots);
  }
  slot_.assign(n_items, -1);
  st_.assign(n_items, mem::State::Absent);
  leases_.assign(n_items, 0);
  val_.assign(n_items, 0.0);
  admit_.assign(n_items, 0u);
  last_use_.assign(n_items, 0u);
  if (const char* s_rp = std::getenv("VX_S5_RECENCY_PIN"))
    if (*s_rp) set_recency_pin(std::atoi(s_rp));
  s3_fifo_on_ = vx::offload::env_s3_fifo_mode() > 0;
  if (s3_fifo_on_) {
    std::vector<size_t> caps;
    caps.reserve(cls_.size());
    for (const auto& rc : cls_) caps.push_back(static_cast<size_t>(std::max(0, rc.n_slots)));
    s3_fifo_.init(n_items, caps);
  }
}

double RamMarket::per_byte(size_t item) const {
  const uint64_t bytes = cls_[static_cast<size_t>(cls_of_(item))].bytes;
  if (bytes == 0) return 0.0;
  const double v = val_[item];
  if (!std::isfinite(v) || v < 0.0) return 0.0;
  const double pb = v / static_cast<double>(bytes);
  return std::isfinite(pb) ? pb : 0.0;
}

bool RamMarket::take_slot(size_t item, int s) {
  const size_t c = static_cast<size_t>(cls_of_(item));
  owner_[c][static_cast<size_t>(s)] = static_cast<int>(item);
  ++gen_[c][static_cast<size_t>(s)];
  slot_[item] = s;
  st_[item] = mem::State::Reserved;
  used_ += cls_[c].bytes;
  admit_[item] = ticking_ ? tick_ + 1 : 0u;
  last_use_[item] = admit_[item];
  if (s3_fifo_on_) {
    if (!ticking_) s3_fifo_.seed_core_resident(item, c, 2);
    else s3_fifo_.on_miss_insert(item, c, static_cast<int>(tick_ + 1));
  }
  return true;
}

void RamMarket::drop(size_t item, bool record_ghost) {
  const size_t c = static_cast<size_t>(cls_of_(item));
  const int s = slot_[item];
  if (s < 0) return;
  owner_[c][static_cast<size_t>(s)] = -1;
  free_[c].push_back(s);
  slot_[item] = -1;
  st_[item] = mem::State::Absent;
  used_ -= cls_[c].bytes;
  ++stats_.evicted;
  if (s3_fifo_on_) s3_fifo_.on_evict_external(item, record_ghost);
  if (evicted_fn_) evicted_fn_(item, record_ghost);
}

bool RamMarket::bid(const mem::Bid& b) { return bid_keep(b, 0); }

bool RamMarket::bid_keep(const mem::Bid& b, int keep_free) {
  const size_t item = index_of_(b.item);
  if (item >= slot_.size()) {
    ++stats_.refused;
    return false;
  }
  if (slot_[item] >= 0) return true;
  val_[item] = (std::isfinite(b.value) && b.value >= 0.0) ? b.value : 0.0;
  const size_t c = static_cast<size_t>(cls_of_(item));
  const int kf = std::max(0, keep_free);
  if (!free_[c].empty() && static_cast<int>(free_[c].size()) > kf) {
    const int s = free_[c].back();
    free_[c].pop_back();
    ++stats_.admitted;
    return take_slot(item, s);
  }
  // the cheapest unleased Ready resident of the class, if the bid beats it by the hysteresis
  if (s3_fifo_on_) s3_fifo_.sweep_small(c);
  const double pb = per_byte(item);
  int best = -1;
  double best_pb = pb / (1.0 + hyst_);
  for (size_t s = 0; s < owner_[c].size(); ++s) {
    const int o = owner_[c][s];
    if (o < 0 || leases_[static_cast<size_t>(o)] || st_[static_cast<size_t>(o)] != mem::State::Ready ||
        guarded(static_cast<size_t>(o))) continue;
    const double base_q = per_byte(static_cast<size_t>(o));
    const double q = s3_fifo_on_ ? s3_fifo_.effective_price(static_cast<size_t>(o), base_q) : base_q;
    if (std::isfinite(q) && q < best_pb) best_pb = q, best = static_cast<int>(s);
  }
  if (best < 0) {
    ++stats_.refused;
    return false;
  }
  const size_t victim = static_cast<size_t>(owner_[c][static_cast<size_t>(best)]);
  drop(victim);
  // drop pushed the slot on the free list: take it back
  free_[c].pop_back();
  ++stats_.admitted;
  return take_slot(item, best);
}

bool RamMarket::bid_demand(size_t item, double value_us) {
  if (item >= slot_.size()) {
    ++stats_.demand_no_room;
    return false;
  }
  if (slot_[item] >= 0) return true;
  const size_t c = static_cast<size_t>(cls_of_(item));
  if (free_[c].empty()) {
    ++stats_.demand_no_room;
    return false;
  }
  val_[item] = (std::isfinite(value_us) && value_us >= 0.0) ? value_us : 0.0;
  const int s = free_[c].back();
  free_[c].pop_back();
  ++stats_.demand;
  return take_slot(item, s);
}

double RamMarket::class_rent(int c) const {
  if (!free_[static_cast<size_t>(c)].empty()) return 0.0;
  return cheapest_resident(c);
}

double RamMarket::cheapest_resident(int c) const {
  bool have = false;
  double r = -1.0;
  for (const int o : owner_[static_cast<size_t>(c)]) {
    if (o < 0 || leases_[static_cast<size_t>(o)] || st_[static_cast<size_t>(o)] != mem::State::Ready) continue;
    const double base_q = per_byte(static_cast<size_t>(o));
    const double q = s3_fifo_on_ ? s3_fifo_.effective_price(static_cast<size_t>(o), base_q) : base_q;
    if (!std::isfinite(q)) continue;
    if (!have || q < r) { r = q; have = true; }
  }
  return r;
}

double RamMarket::rent() const {
  bool have = false;
  double r = 0.0;
  for (int c = 0; c < n_classes(); ++c) {
    const double q = class_rent(c);
    if (std::isfinite(q) && q >= 0.0 && (!have || q < r)) { r = q; have = true; }
  }
  return have ? r : 0.0;
}

void RamMarket::make_free(const std::vector<int>& want, std::vector<size_t>* out,
                          const std::vector<uint8_t>* zero_core, CoreZeroStats* core_stats) {
  for (size_t c = 0; c < cls_.size() && c < want.size(); ++c) {
    if (want[c] <= 0 || static_cast<size_t>(want[c]) <= free_[c].size()) continue;
    const size_t need = static_cast<size_t>(want[c]) - free_[c].size();
    if (s3_fifo_on_) s3_fifo_.sweep_small(c);
    std::vector<std::pair<double, size_t>> cand, held;  // held: guarded residents, taken only if cand runs short
    for (const int o : owner_[c]) {
      if (o < 0 || leases_[static_cast<size_t>(o)] || st_[static_cast<size_t>(o)] != mem::State::Ready) continue;
      const double base_pb = per_byte(static_cast<size_t>(o));
      const double eff_pb = s3_fifo_on_ ? s3_fifo_.effective_price(static_cast<size_t>(o), base_pb) : base_pb;
      const bool s3_probation = s3_fifo_on_ && s3_fifo_.tag(static_cast<size_t>(o)) == S3FifoPolicy::kSmall &&
                                (s3_fifo_.small_size(c) < static_cast<size_t>(std::max(1, cls_[c].n_slots / 10)) ||
                                 (ticking_ && admit_[static_cast<size_t>(o)] && tick_ < admit_[static_cast<size_t>(o)] + 3));
      (guarded(static_cast<size_t>(o)) || s3_probation ? held : cand).push_back({eff_pb, static_cast<size_t>(o)});
    }
    // Same temporary scoring as the measured S4b diagnostic; original cand/held and pair tie remain intact.
    bool core_applied = zero_core && zero_core->size() == slot_.size();
    if (core_applied) {
      for (const auto& x : cand) core_applied = core_applied && std::isfinite(x.first);
      for (const auto& x : held) core_applied = core_applied && std::isfinite(x.first);
      if (core_applied) {
        for (auto& x : cand) if (((*zero_core)[x.second] & 3u) == 3u) {
          x.first = 0.0;
          if (core_stats) ++core_stats->eligible;
        }
        for (auto& x : held) if (((*zero_core)[x.second] & 3u) == 3u) {
          x.first = 0.0;
          if (core_stats) ++core_stats->eligible;
        }
        if (core_stats) ++core_stats->classes;
      } else if (core_stats) ++core_stats->nonfinite;
    }
    auto sanitize_pb = [](double& v) {
      if (!std::isfinite(v)) v = (std::isinf(v) && v > 0.0) ? std::numeric_limits<double>::max() : 0.0;
    };
    for (auto& x : cand) sanitize_pb(x.first);
    for (auto& x : held) sanitize_pb(x.first);
    std::vector<std::pair<double, size_t>> pinned;
    if (recency_pin_ > 0) {
      std::vector<std::pair<double, size_t>> unpinned;
      unpinned.reserve(cand.size());
      for (const auto& x : cand) {
        const bool zeroed_core = core_applied && ((*zero_core)[x.second] & 3u) == 3u;
        if (!zeroed_core && recency_pinned(x.second)) pinned.push_back(x);
        else unpinned.push_back(x);
      }
      cand.swap(unpinned);
      stats_.recency_pin_held += pinned.size();
    }
    const size_t k = std::min(cand.size(), static_cast<size_t>(need));
    if (k) std::nth_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k - 1), cand.end());
    if (k && !pinned.empty()) {
      const auto cut = *std::max_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k));
      for (const auto& x : pinned)
        if (x < cut) ++stats_.recency_pin_deflected;
    }
    const size_t kp = std::min(pinned.size(), static_cast<size_t>(need) - k);
    if (kp) std::nth_element(pinned.begin(), pinned.begin() + static_cast<std::ptrdiff_t>(kp - 1), pinned.end());
    stats_.recency_pin_fallback += kp;
    const size_t kh = std::min(held.size(), static_cast<size_t>(need) - k - kp);
    if (kh) std::nth_element(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(kh - 1), held.end());
    stats_.guard_fallback += kh;
    static const bool alpha_guard = [] {
      const char* s_ag = std::getenv("VX_S4B_ALPHA_GUARD");
      return (!s_ag || !*s_ag) ? true : (std::atoi(s_ag) > 0);
    }();
    for (size_t i = 0; i < k + kp + kh; ++i) {
      const size_t v = i < k ? cand[i].second : (i < k + kp ? pinned[i - k].second : held[i - k - kp].second);
      const bool zeroed = core_applied && ((*zero_core)[v] & 3u) == 3u;
      if (zeroed && core_stats) ++core_stats->selected;
      if (out) out->push_back(v);
      drop(v, !(alpha_guard && zeroed));
    }
  }
}

size_t RamMarket::residents() const {
  size_t n = 0;
  for (size_t i = 0; i < slot_.size(); ++i) n += slot_[i] >= 0 ? 1u : 0u;
  return n;
}

mem::State RamMarket::state(const mem::Item& it) const {
  const size_t i = index_of_(it);
  if (i >= slot_.size()) return mem::State::Absent;
  return leases_[i] && st_[i] == mem::State::Ready ? mem::State::Leased : st_[i];
}

mem::Acquire RamMarket::acquire(const mem::Item& it, uint32_t epoch, mem::Lease* out) {
  const size_t i = index_of_(it);
  if (i >= slot_.size()) return mem::Acquire::Absent;
  switch (st_[i]) {
    case mem::State::Absent: return mem::Acquire::Absent;
    case mem::State::Reserved:
    case mem::State::Moving: return mem::Acquire::NotReady;
    case mem::State::Evicting: return mem::Acquire::Evicting;
    default: break;
  }
  ++leases_[i];
  if (s3_fifo_on_) s3_fifo_.on_access(i, static_cast<int>(tick_ + 1));
  const size_t c = static_cast<size_t>(cls_of_(i));
  const uint32_t g = gen_[c][static_cast<size_t>(slot_[i])];
  epoch_leases_[epoch].emplace_back(i, g);
  if (out) *out = {it, mem::Tier::Ram, g, static_cast<uint64_t>(slot_[i]), epoch};
  return mem::Acquire::Ok;
}

void RamMarket::release(const mem::Lease& l) {
  if (l.tier != mem::Tier::Ram) return;
  const size_t i = index_of_(l.item);
  if (i >= leases_.size() || leases_[i] == 0 || slot_[i] < 0) return;
  if (static_cast<uint64_t>(slot_[i]) != l.slot) return;
  const size_t c = static_cast<size_t>(cls_of_(i));
  if (gen_[c][static_cast<size_t>(slot_[i])] != l.gen) return;
  auto e = epoch_leases_.find(l.epoch);
  if (e == epoch_leases_.end()) return;
  auto& v = e->second;
  bool found = false;
  for (size_t k = 0; k < v.size(); ++k)
    if (v[k].first == i && v[k].second == l.gen) {
      v.erase(v.begin() + static_cast<std::ptrdiff_t>(k));
      --leases_[i];
      found = true;
      break;
    }
  if (found && v.empty()) epoch_leases_.erase(e);
}

void RamMarket::release_epoch(uint32_t epoch) {
  const auto e = epoch_leases_.find(epoch);
  if (e == epoch_leases_.end()) return;
  for (const auto& [i, g] : e->second) {
    if (slot_[i] < 0 || leases_[i] == 0) continue;
    const size_t c = static_cast<size_t>(cls_of_(i));
    if (gen_[c][static_cast<size_t>(slot_[i])] == g) --leases_[i];
  }
  epoch_leases_.erase(e);
}

void RamMarket::moving(const mem::Item& it) {
  const size_t i = index_of_(it);
  if (i >= slot_.size()) return;
  if (st_[i] == mem::State::Reserved) st_[i] = mem::State::Moving;
}

void RamMarket::ready(const mem::Item& it, bool ok) {
  const size_t i = index_of_(it);
  if (i >= slot_.size()) return;
  if (st_[i] != mem::State::Moving && st_[i] != mem::State::Reserved) return;
  if (ok) {
    st_[i] = mem::State::Ready;
    return;
  }
  // the read failed: the SSD copy stays authoritative, the slot is free again
  const size_t c = static_cast<size_t>(cls_of_(i));
  owner_[c][static_cast<size_t>(slot_[i])] = -1;
  free_[c].push_back(slot_[i]);
  used_ -= cls_[c].bytes;
  slot_[i] = -1;
  st_[i] = mem::State::Absent;
  if (s3_fifo_on_) s3_fifo_.on_evict_external(i, false);
}

bool RamMarket::evict(const mem::Item& it, mem::Tier) {
  const size_t i = index_of_(it);
  if (i >= slot_.size()) return false;
  if (leases_[i] || st_[i] != mem::State::Ready) return false;
  drop(i);
  return true;
}

}  // namespace vx::tier
