// S5 expert tier (host side), see expert_tier.h.
#include "tier/expert_tier.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <unordered_set>

#include "core/error.h"
#include "kern/expert_lane_layout.h"
#include "platform/ram_probe.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VX_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
#include <intrin.h>
#define VX_PAUSE() __yield()
#else
#define VX_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#endif
#else
#define VX_PAUSE() ((void)0)
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vx::tier {
namespace {
template <class T>
T ld_acquire(const T* p) {
  return std::atomic_ref<T>(*const_cast<T*>(p)).load(std::memory_order_acquire);
}
template <class T>
void st_release(T* p, T v) {
  std::atomic_ref<T>(*p).store(v, std::memory_order_release);
}
int slab_lane_base(const ExpertSource& s) {
  if (s.t_gu != 0) return s.lane_from_canon ? kern::lane::base(static_cast<int>(s.t_gu)) : 0;
  if (kern::lane::disable_lane_layout().load(std::memory_order_acquire) || kern::lane::lane_layout_mode() <= 0) return 0;
  const uint64_t r = s.rows > 0 ? static_cast<uint64_t>(s.rows) : 640ull;
  return s.slab_gu == r * 10 * 110 ? 21 : s.slab_gu == r * 10 * 98 ? 18 : s.slab_gu == r * 10 * 82 ? 22 : 0;
}
}  // namespace

ExpertTier::ExpertTier(const TierConfig& cfg, int n_layers, int n_expert, std::vector<ExpertSource> layers,
                       std::vector<std::filesystem::path> files, DeviceOps ops, bool defer_pool)
    : cfg_(cfg), NL_(n_layers), E_(n_expert), src_(std::move(layers)), files_(std::move(files)), ops_(std::move(ops)),
      use_(static_cast<size_t>(n_layers) * n_expert, cfg.use) {
  if (static_cast<int>(src_.size()) != NL_) fail("tier: {} layer sources for {} layers", src_.size(), NL_);
  if (E_ % 32) fail("tier: {} experts (not a multiple of 32)", E_);
  cfg_.idle_ms = (std::isfinite(cfg_.idle_ms) && cfg_.idle_ms >= 0.0) ? std::min(cfg_.idle_ms, 1e9) : 50.0;
  cfg_.idle_chunk_ms = (std::isfinite(cfg_.idle_chunk_ms) && cfg_.idle_chunk_ms > 0.0) ? std::clamp(cfg_.idle_chunk_ms, 1e-3, 1e6) : 10.0;
  cfg_.ssd_fallback_gbs = (std::isfinite(cfg_.ssd_fallback_gbs) && cfg_.ssd_fallback_gbs > 0.0) ? std::clamp(cfg_.ssd_fallback_gbs, 1e-3, 1e4) : 0.5;
  cfg_.hysteresis = (std::isfinite(cfg_.hysteresis) && cfg_.hysteresis >= 0.0) ? std::min(cfg_.hysteresis, 1e6) : 0.10;
  cfg_.reserve_margin = (std::isfinite(cfg_.reserve_margin) && cfg_.reserve_margin >= 0.0) ? std::min(cfg_.reserve_margin, 1e4) : 1.5;
  cfg_.read_lat_us = (std::isfinite(cfg_.read_lat_us) && cfg_.read_lat_us >= 0.0) ? std::min(cfg_.read_lat_us, 1e9) : 100.0;
  // size classes = distinct blob sizes (as S3's VRAM arenas); slot stride rounded to 4 KiB
  std::vector<uint64_t> cls_blob;
  cls_of_layer_.assign(static_cast<size_t>(NL_), 0);
  for (int l = 0; l < NL_; ++l) {
    const uint64_t b = src_[static_cast<size_t>(l)].blob();
    auto it = std::find(cls_blob.begin(), cls_blob.end(), b);
    if (it == cls_blob.end()) {
      cls_blob.push_back(b);
      cls_of_layer_[static_cast<size_t>(l)] = static_cast<int>(cls_blob.size()) - 1;
    } else {
      cls_of_layer_[static_cast<size_t>(l)] = static_cast<int>(it - cls_blob.begin());
    }
  }
  const size_t nc = cls_blob.size();
  std::vector<uint64_t> items_c(nc, 0);
  for (int l = 0; l < NL_; ++l) items_c[static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)])] += static_cast<uint64_t>(E_);
  cls_stride_.resize(nc);
  for (size_t c = 0; c < nc; ++c) cls_stride_[c] = align_up(cls_blob[c]);
  // slot plan for a RAM budget: transients (one decode window's worth per class unless set, at most 1/8 of the budget),
  // then resident slots split by the bytes each class would need for all its items. Returns the arena bytes.
  std::vector<RamClass> rc(nc);
  uint64_t total_item_bytes = 0, one_tr_bytes = 0;
  for (size_t c = 0; c < nc; ++c) {
    total_item_bytes += items_c[c] * cls_stride_[c];
    one_tr_bytes += cls_stride_[c];
  }
  auto plan_slots = [&](uint64_t ram) -> uint64_t { return plan_slots_for_budget(ram, rc); };
  uint64_t init_avail_phys = 0;
#if defined(_WIN32)
  const char* s_win_buf_init = std::getenv("VX_WIN_BUFFERED_IO");
  const bool win_buffered_init = !(s_win_buf_init && *s_win_buf_init && std::atoi(s_win_buf_init) == 0);
  const char* s_win_dc_init = std::getenv("VX_WIN_DIRECT_COLD");
  const bool win_direct_cold_init = s_win_dc_init && *s_win_dc_init && std::atoi(s_win_dc_init) != 0;
  const char* s_win_os_sb_init = std::getenv("VX_WIN_OS_STANDBY");
  const bool force_os_standby_init = s_win_os_sb_init && *s_win_os_sb_init && std::atoi(s_win_os_sb_init) > 0;
  {
    const auto mi0 = platform::memory_info();
    const uint64_t rp0 = platform::ram_probe().avail;
    init_avail_phys = mi0.available > 0 ? mi0.available : rp0;
  }
  const bool cold_over_avail_init =
      win_direct_cold_init && !force_os_standby_init && init_avail_phys > 0 && total_item_bytes > init_avail_phys + 2'000'000'000ULL;
  use_os_standby_ = win_buffered_init && !cold_over_avail_init;
  if (const char* s_cap = std::getenv("VX_WIN_PIN_CAP_GB")) {
    if (*s_cap) {
      const double cap_gb = std::atof(s_cap);
      if (std::isfinite(cap_gb) && cap_gb > 0.0 && cap_gb <= 1e6) {
        const uint64_t win_pin_cap = static_cast<uint64_t>(cap_gb * 1e9);
        if (cfg_.ram_bytes > win_pin_cap) {
          if (use_os_standby_) cfg_.l2_bytes += cfg_.ram_bytes - win_pin_cap;
          cfg_.ram_bytes = win_pin_cap;
        }
      }
    }
  } else {
    // Dynamic host RAM sizing: never back the L1 pinned in-RAM expert cache with pagefile.sys swap,
    // and when explicit unpinned L2 is used (!use_os_standby_), bound L1 + L2 together within physical available RAM.
    const auto mi = platform::memory_info();
    const uint64_t rp_avail = platform::ram_probe().avail;
    const uint64_t pin_avail = rp_avail > 0 ? std::min(mi.available > 0 ? mi.available : rp_avail, rp_avail) : mi.available;
    if (pin_avail > 0) {
      constexpr uint64_t kWinHostMargin = 3'500'000'000ULL;  // MTP host table (~1.42 GB) + PLE (~0.5 GB) + OS working set headroom
      const uint64_t safe_phys = pin_avail > kWinHostMargin ? pin_avail - kWinHostMargin : (pin_avail * 3) / 4;
      double pin_frac = 0.42;
      if (const char* s_pf = std::getenv("VX_WIN_PIN_CAP_FRAC"); s_pf && *s_pf) {
        const double pf_v = std::atof(s_pf);
        if (std::isfinite(pf_v) && pf_v > 0.05) pin_frac = std::clamp(pf_v, 0.10, 0.48);
      }
      uint64_t wddm_pin_max = mi.total > 0
                                  ? static_cast<uint64_t>(pin_frac * static_cast<double>(mi.total))
                                  : safe_phys;
      if (const char* s_pincap = std::getenv("VX_WIN_PIN_CAP_GB"); s_pincap && *s_pincap) {
        const double pc_v = std::atof(s_pincap);
        if (std::isfinite(pc_v) && pc_v > 0.0 && pc_v <= 1e6) {
          wddm_pin_max = static_cast<uint64_t>(pc_v * 1e9);
        }
      }
      const uint64_t l1_cap = std::min<uint64_t>(safe_phys, wddm_pin_max);
      if (use_os_standby_) {
        if (cfg_.ram_bytes > l1_cap) {
          cfg_.l2_bytes += cfg_.ram_bytes - l1_cap;
          cfg_.ram_bytes = l1_cap;
        }
      } else {
        const uint64_t phys_only = mi.available > kWinHostMargin ? mi.available - kWinHostMargin : 0ULL;
        const uint64_t total_want = std::min<uint64_t>(cfg_.ram_bytes + cfg_.l2_bytes, std::min<uint64_t>(safe_phys, phys_only));
        cfg_.ram_bytes = std::min<uint64_t>(total_want, l1_cap);
        cfg_.l2_bytes = total_want > cfg_.ram_bytes ? total_want - cfg_.ram_bytes : 0;
      }
    }
  }
#else
  use_os_standby_ = false;
#endif
  const uint64_t arena_request = plan_slots(cfg_.ram_bytes);
  constexpr uint64_t pinned_page = 2ull << 20;  // PinnedArena rounds its allocation to 2 MiB.
  planned_ram_bytes_ = (arena_request + pinned_page - 1) / pinned_page * pinned_page;
  auto plan_l2_slots = [&](uint64_t l2_b) { plan_l2_slots_for_budget(l2_b); };
  if (cfg_.l2_bytes > 0) plan_l2_slots(cfg_.l2_bytes);
  tr_.assign(nc, std::vector<Transient>(static_cast<size_t>(n_tr_)));
  // gate region (registered before the multi-GB expert arena so WDDM pin limits never starve the 64 KB ring)
  gate_arena_ = PinnedArena(sizeof(GateRegion), {}, 1);
  std::memset(gate_arena_.base(), 0, gate_arena_.bytes());
  if (ops_.reg.reg && !gate_arena_.register_with(ops_.reg)) fail("tier: cudaHostRegister of the gate ring failed");
  gate_ = reinterpret_cast<GateRegion*>(gate_arena_.base());
  gate_dev_ = gate_arena_.dev();
  if (cfg_.prefetch) {  // s3:ssd_pf only: no region, counter or device bytes otherwise
    pf_arena_ = PinnedArena(sizeof(PfRegion), {}, 1);
    std::memset(pf_arena_.base(), 0, pf_arena_.bytes());
    if (ops_.reg.reg && !pf_arena_.register_with(ops_.reg)) fail("tier: cudaHostRegister of the prefetch ring failed");
    pf_ = reinterpret_cast<PfRegion*>(pf_arena_.base());
    pf_dev_ = pf_arena_.dev();
  }
  if (!defer_pool) {
    arena_ = PinnedArena(arena_request, cfg_.touch_cpus);
    if (ops_.reg.reg && !arena_.register_with(ops_.reg)) {
      // Pinned registration limit fallback: probe the largest prefix the driver accepts and replan slots to fit
      const RegisterLimit lim = probe_register_limit(arena_, ops_.reg, std::clamp<uint64_t>(arena_.bytes() / 64, 2ull << 20, 256ull << 20));
      reg_note_ = lim.note;
      const uint64_t margin = std::min<uint64_t>(256ull << 20, lim.ok / 16);  // the plan stays below the limit it found
      const uint64_t fit = lim.ok > margin ? lim.ok - margin : 0;
      if (!fit) fail("tier: the driver refuses to pin even {:.2f} GB for the expert arena ({})", static_cast<double>(lim.ok) / 1e9, lim.note);
      arena_ = PinnedArena(plan_slots(fit), cfg_.touch_cpus);
      if (!arena_.register_with(ops_.reg))
        fail("tier: cudaHostRegister of the {:.2f} GB expert arena failed after the limit probe ({})", static_cast<double>(arena_.bytes()) / 1e9, lim.note);
      // Absorb the unpinned remainder of cfg_.ram_bytes into L2 unpinned RAM so it never spills to SSD.
      const uint64_t unpinned_extra = cfg_.ram_bytes > arena_.bytes() ? cfg_.ram_bytes - arena_.bytes() : 0;
      if (unpinned_extra >= (64ull << 20)) {
        plan_l2_slots(cfg_.l2_bytes + unpinned_extra);
        reg_note_ += std::format("; {:.2f} GB unpinned RAM absorbed into L2", static_cast<double>(unpinned_extra) / 1e9);
      }
    }
    planned_ram_bytes_ = arena_.bytes();  // legacy registration-limit fallback can change its unsealed plan
    if (planned_l2_bytes_ > 0 && !use_os_standby_) l2_arena_ = PinnedArena(planned_l2_bytes_, cfg_.touch_cpus);
    pool_materialized_ = true;
    tr_.assign(nc, std::vector<Transient>(static_cast<size_t>(n_tr_)));
  }
  struct CtorCleanup {
    ExpertTier* self;
    bool armed = true;
    ~CtorCleanup() {
      if (!armed) return;
      if (self->log_) { std::fclose(self->log_); self->log_ = nullptr; }
      try { self->q_.reset(); } catch (...) {}
      for (uint8_t* b : self->bounce_) platform::free_aligned_bytes(b);
      self->bounce_.clear();
      if (self->ops_.dfree) {
        for (uint64_t p : {self->dev_tab_, self->dev_bits_, self->dev_conv_, self->dev_seq_, self->dev_pf_seq_}) {
          if (p) {
            try { self->ops_.dfree(p); } catch (...) {}
          }
        }
      }
      self->dev_tab_ = self->dev_bits_ = self->dev_conv_ = self->dev_seq_ = self->dev_pf_seq_ = 0;
    }
  } ctor_cleanup{this};

  // device tables
  const size_t n = items();
  if (ops_.dalloc) {
    auto alloc = [&](size_t bytes) {
      const uint64_t p = ops_.dalloc(bytes);
      if (p) device_bytes_ += bytes;
      return p;
    };
    dev_tab_ = alloc(n * sizeof(uint64_t));
    dev_bits_ = alloc(static_cast<size_t>(NL_) * (E_ / 32) * sizeof(uint32_t));
    dev_conv_ = alloc(static_cast<size_t>(kMaxConv) * NL_ * (E_ / 32) * sizeof(uint32_t));
    dev_seq_ = alloc(64);
    if (cfg_.prefetch) dev_pf_seq_ = alloc(64);
  }
  host_tab_ = std::make_unique<std::atomic<const uint8_t*>[]>(n);
  for (size_t i = 0; i < n; ++i) host_tab_[i].store(nullptr, std::memory_order_relaxed);
  dev_mirror_.assign(n, 0);
  conv_bits_host_.assign(static_cast<size_t>(kMaxConv), {});
  // RAM market
  rebuild_market(rc);
  // SSD queue and bounce buffers (one per read in flight: the widest slab/coalesced span + one page at each end)
  coalesce_gap_ = cfg_.coalesce_gap;
  if (const char* ev = std::getenv("VX_TIER_COALESCE")) coalesce_on_ = !(*ev && std::atoi(ev) == 0);
  if (const char* ev = std::getenv("VX_TIER_COALESCE_GAP")) {
    if (*ev) {
      const char* p = ev;
      while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
      if (*p && *p != '-') {
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 10);
        if (errno == 0 && end != p && *end == '\0') {
          coalesce_gap_ = std::min<uint64_t>(static_cast<uint64_t>(v), 32ull << 20);
        }
      }
    }
  }
  cfg_.qd = std::clamp(cfg_.qd, 16, 4096);
  cfg_.pf_keep = std::clamp(cfg_.pf_keep, 0, 4096);
  cfg_.transient_per_class = std::clamp(cfg_.transient_per_class, 0, 4096);
  q_ = std::make_unique<SsdQueue>(cfg_.qd, cfg_.sync_io);
  q_->meter().set_fallback(cfg_.ssd_fallback_gbs);
  q_->set_working_set_bytes(total_item_bytes);
  q_->set_avail_ram_bytes(init_avail_phys);
  q_->set_os_standby_l2_bytes(use_os_standby_ ? planned_l2_bytes_ : 0);
  if (!cfg_.stripe_paths.empty()) q_->add_stripe_paths(cfg_.stripe_paths);
  (void)q_->configure_gds(cfg_.gds);
  for (const auto& f : files_) qfile_.push_back(q_->open(f));
  if (!cfg_.shadow.empty()) {
    for (const auto& f : files_) own_maps_.emplace_back(f);
    shadow_file_ = q_->open(cfg_.shadow);
    shadow_size_ = q_->file_size(shadow_file_);
    if (shadow_size_ < (64ull << 20)) fail("tier: shadow file {} too small", cfg_.shadow.string());
  }
  uint64_t widest = 0;
  for (const auto& s : src_) {
    widest = std::max({widest, s.slab_gu, s.slab_down});
    if (coalesce_on_ && E_ > 0) {
      for (const size_t ep : {size_t{0}, static_cast<size_t>(E_ - 1)}) {
        struct SpanProbe { int f; uint64_t b, e; };
        SpanProbe sp[3] = {
            {s.slab_file(0), s.off_gate + ep * s.slab_gu, s.off_gate + (ep + 1) * s.slab_gu},
            {s.slab_file(1), s.off_up + ep * s.slab_gu, s.off_up + (ep + 1) * s.slab_gu},
            {s.slab_file(2), s.off_down + ep * s.slab_down, s.off_down + (ep + 1) * s.slab_down},
        };
        std::sort(sp, sp + 3, [](const SpanProbe& x, const SpanProbe& y) { return x.f != y.f ? x.f < y.f : x.b < y.b; });
        SpanProbe cur = sp[0];
        for (int m = 1; m < 3; ++m) {
          const uint64_t mend = std::max(cur.e, sp[m].e);
          if (sp[m].f == cur.f && sp[m].b >= cur.e && (sp[m].b - cur.e) <= coalesce_gap_ && (mend - cur.b) <= (32ull << 20)) {
            cur.e = mend;
          } else {
            widest = std::max(widest, cur.e - cur.b);
            cur = sp[m];
          }
        }
        widest = std::max(widest, cur.e - cur.b);
      }
    }
  }
  bounce_bytes_ = align_up(widest) + 2 * kAlign;
  const int nb = q_->depth();
  for (int b = 0; b < nb; ++b) {
    bounce_.push_back(static_cast<uint8_t*>(platform::aligned_bytes(bounce_bytes_, kAlign)));
    bounce_free_.push_back(b);
  }
  register_uring_buffers();
  bpart_.resize(static_cast<size_t>(nb));
  bdemand_.assign(static_cast<size_t>(nb), 0);
  bpf_.assign(static_cast<size_t>(nb), 0);
  peak_demand_.assign(nc, 0.0);
  demand_now_.assign(nc, 0);
  peak_pf_.assign(nc, 0.0);
  pf_now_.assign(nc, 0);
  pf_floor_.assign(nc, cfg_.min_reserve);
  last_read_w_.assign(n, 0u);
  last_read_tr_.assign(n, 0);
  if (!cfg_.log.empty()) {
#if defined(_WIN32)
    log_ = _wfopen(cfg_.log.c_str(), L"wb");
#else
    log_ = std::fopen(cfg_.log.c_str(), "wb");
#endif
    if (!log_) fail("tier: cannot write the tier_log {}", platform::path_to_utf8(cfg_.log));
  }
  ctor_cleanup.armed = false;
}

uint64_t ExpertTier::plan_slots_for_budget(uint64_t ram, std::vector<RamClass>& rc) {
  const size_t nc = cls_stride_.size();
  rc.resize(nc);
  std::vector<uint64_t> items_c(nc, 0);
  for (int l = 0; l < NL_; ++l) items_c[static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)])] += static_cast<uint64_t>(E_);
  uint64_t total_item_bytes = 0, one_tr_bytes = 0;
  for (size_t c = 0; c < nc; ++c) {
    total_item_bytes += items_c[c] * cls_stride_[c];
    one_tr_bytes += cls_stride_[c];
  }
  const int want_tr = cfg_.transient_per_class > 0 ? std::clamp(cfg_.transient_per_class, 1, 4096) : 80;
  if (one_tr_bytes > 0 && ram >= total_item_bytes && (ram - total_item_bytes) / one_tr_bytes >= 4) {
    // Adaptive n_tr_: if all items fit in RAM, do not evict residents to SSD just to reserve transient slots.
    const uint64_t fit_tr = std::min<uint64_t>(static_cast<uint64_t>(want_tr), (ram - total_item_bytes) / one_tr_bytes);
    n_tr_ = std::max<int>(4, static_cast<int>(fit_tr));
  } else {
    n_tr_ = want_tr;
  }
  const int min_tr = (one_tr_bytes > 0 && 80ull * one_tr_bytes <= (ram * 4) / 5) ? 80
                   : (one_tr_bytes > 0 && 64ull * one_tr_bytes <= (ram * 4) / 5) ? 64
                   : (one_tr_bytes > 0 && 32ull * one_tr_bytes <= (ram * 4) / 5) ? 32 : 4;
  const uint64_t tr_cap = std::max(cfg_.transient_per_class > 80 ? ram / 5 : ram / 8, static_cast<uint64_t>(min_tr) * one_tr_bytes);
  uint64_t tr_bytes = one_tr_bytes * static_cast<uint64_t>(n_tr_);
  if (one_tr_bytes > 0 && ram < total_item_bytes + tr_bytes && n_tr_ > min_tr && tr_bytes > tr_cap) {
    const uint64_t cap_n = tr_cap / one_tr_bytes;
    n_tr_ = std::max(min_tr, static_cast<int>(std::min<uint64_t>(cap_n, static_cast<uint64_t>(n_tr_))));
    tr_bytes = one_tr_bytes * static_cast<uint64_t>(n_tr_);
  }
  const uint64_t budget = ram > tr_bytes ? ram - tr_bytes : 0;
  double wsum = 0;
  for (size_t c = 0; c < nc; ++c) wsum += static_cast<double>(items_c[c] * cls_stride_[c]);
  cls_slots_.assign(nc, 0);
  cls_base_.assign(nc, 0);
  tr_base_.assign(nc, 0);
  uint64_t used_budget = 0;
  std::vector<double> frac_rem(nc, 0.0);
  for (size_t c = 0; c < nc; ++c) {
    const double share = wsum > 0 ? static_cast<double>(items_c[c] * cls_stride_[c]) / wsum : 0.0;
    const double exact_n = static_cast<double>(budget) * share / static_cast<double>(cls_stride_[c]);
    uint64_t n = static_cast<uint64_t>(std::floor(exact_n));
    n = std::min<uint64_t>(n, items_c[c]);
    cls_slots_[c] = static_cast<int>(n);
    used_budget += n * cls_stride_[c];
    frac_rem[c] = n < items_c[c] ? (exact_n - static_cast<double>(n)) : -1.0;
  }
  // Water-fill leftover bytes from floor() rounding into classes that still have non-resident items.
  uint64_t rem_budget = budget > used_budget ? budget - used_budget : 0;
  for (;;) {
    int best_c = -1;
    double best_f = -1.0;
    for (size_t c = 0; c < nc; ++c) {
      if (static_cast<uint64_t>(cls_slots_[c]) < items_c[c] && cls_stride_[c] <= rem_budget && frac_rem[c] > best_f) {
        best_f = frac_rem[c];
        best_c = static_cast<int>(c);
      }
    }
    if (best_c < 0) break;
    const size_t bc = static_cast<size_t>(best_c);
    ++cls_slots_[bc];
    rem_budget -= cls_stride_[bc];
    frac_rem[bc] = static_cast<uint64_t>(cls_slots_[bc]) < items_c[bc] ? 0.0 : -1.0;
  }
  total_cls_slots_ = 0;
  uint64_t off = 0;
  for (size_t c = 0; c < nc; ++c) {
    total_cls_slots_ += cls_slots_[c];
    const uint64_t n = static_cast<uint64_t>(cls_slots_[c]);
    rc[c] = {cls_stride_[c], static_cast<int>(n)};
    cls_base_[c] = off;
    off += n * cls_stride_[c];
    tr_base_[c] = off;
    off += static_cast<uint64_t>(n_tr_) * cls_stride_[c];
  }
  return off + kAlign;
}

void ExpertTier::plan_l2_slots_for_budget(uint64_t l2_b) {
  constexpr uint64_t pinned_page = 2ull << 20;
  const size_t nc = cls_stride_.size();
  std::vector<uint64_t> items_c(nc, 0);
  for (int l = 0; l < NL_; ++l) items_c[static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)])] += static_cast<uint64_t>(E_);
  double wsum = 0;
  for (size_t c = 0; c < nc; ++c) wsum += static_cast<double>(items_c[c] * cls_stride_[c]);
  l2_cls_slots_.assign(nc, 0);
  l2_cls_base_.assign(nc, 0);
  l2_owner_.assign(nc, {});
  l2_pin_.assign(nc, {});
  l2_free_.assign(nc, {});
  l2_hand_.assign(nc, 0);
  uint64_t used_l2 = 0;
  std::vector<double> frac_rem(nc, 0.0);
  for (size_t c = 0; c < nc; ++c) {
    const double share = wsum > 0 ? static_cast<double>(items_c[c] * cls_stride_[c]) / wsum : 0.0;
    const double exact_n = static_cast<double>(l2_b) * share / static_cast<double>(cls_stride_[c]);
    uint64_t n_s = static_cast<uint64_t>(std::floor(exact_n));
    const uint64_t max_l2_c = items_c[c] > static_cast<uint64_t>(cls_slots_[c]) ? items_c[c] - static_cast<uint64_t>(cls_slots_[c]) : 0;
    n_s = std::min<uint64_t>(n_s, max_l2_c);
    l2_cls_slots_[c] = static_cast<int>(n_s);
    used_l2 += n_s * cls_stride_[c];
    frac_rem[c] = n_s < max_l2_c ? (exact_n - static_cast<double>(n_s)) : -1.0;
  }
  uint64_t rem_l2 = l2_b > used_l2 ? l2_b - used_l2 : 0;
  for (;;) {
    int best_c = -1;
    double best_f = -1.0;
    for (size_t c = 0; c < nc; ++c) {
      const uint64_t max_l2_c = items_c[c] > static_cast<uint64_t>(cls_slots_[c]) ? items_c[c] - static_cast<uint64_t>(cls_slots_[c]) : 0;
      if (static_cast<uint64_t>(l2_cls_slots_[c]) < max_l2_c && cls_stride_[c] <= rem_l2 && frac_rem[c] > best_f) {
        best_f = frac_rem[c];
        best_c = static_cast<int>(c);
      }
    }
    if (best_c < 0) break;
    const size_t bc = static_cast<size_t>(best_c);
    ++l2_cls_slots_[bc];
    rem_l2 -= cls_stride_[bc];
    const uint64_t max_l2_bc = items_c[bc] > static_cast<uint64_t>(cls_slots_[bc]) ? items_c[bc] - static_cast<uint64_t>(cls_slots_[bc]) : 0;
    frac_rem[bc] = static_cast<uint64_t>(l2_cls_slots_[bc]) < max_l2_bc ? 0.0 : -1.0;
  }
  uint64_t off = 0;
  for (size_t c = 0; c < nc; ++c) {
    const uint64_t n_s = static_cast<uint64_t>(l2_cls_slots_[c]);
    l2_cls_base_[c] = off;
    off += n_s * cls_stride_[c];
    l2_owner_[c].assign(static_cast<size_t>(n_s), -1);
    l2_pin_[c].assign(static_cast<size_t>(n_s), 0u);
    for (int s = static_cast<int>(n_s) - 1; s >= 0; --s) l2_free_[c].push_back(s);
  }
  if (off > 0) {
    planned_l2_bytes_ = (off + kAlign + pinned_page - 1) / pinned_page * pinned_page;
    l2_slot_.assign(items(), -1);
  } else {
    planned_l2_bytes_ = 0;
    l2_slot_.clear();
  }
}

void ExpertTier::rebuild_market(const std::vector<RamClass>& rc) {
  const size_t n = items();
  auto cls_of_item = [this](size_t i) { return cls_of_layer_[i / static_cast<size_t>(E_)]; };
  auto index_of = [this](const mem::Item& it) -> size_t {
    if (it.kind != mem::ItemKind::Expert || it.layer < 0 || it.layer >= NL_ || it.id < 0 || it.id >= E_)
      return std::numeric_limits<size_t>::max();
    return static_cast<size_t>(it.layer) * static_cast<size_t>(E_) + static_cast<size_t>(it.id);
  };
  auto item_of = [this](size_t i) { return mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)), static_cast<int32_t>(i % static_cast<size_t>(E_))}; };
  mk_ = std::make_unique<RamMarket>("ram-experts", rc, n, cls_of_item, index_of, item_of);
  mk_->set_hysteresis(cfg_.hysteresis);
  mk_->set_guard(cfg_.guard);
  mk_->on_evicted([this](size_t i, bool record_ghost) {
    const uint8_t* l1_ptr = host_tab_[i].load(std::memory_order_relaxed);
    if (l1_ptr && l2_arena_.base() && !closing_ && !filling_) l2_put(i, l1_ptr);
    host_tab_[i].store(nullptr, std::memory_order_release);
    if (dev_mirror_[i]) patch_idx_.push_back(static_cast<uint32_t>(i));
    dev_mirror_[i] = 0;
    if (record_ghost) use_.evicted(i);
    ++st_.evictions;
    if (log_) log_evict(i, 0);
  });
}

void ExpertTier::register_uring_buffers() {
  if (!q_ || bounce_.empty()) return;
  std::vector<std::pair<void*, size_t>> bounce_bufs;
  bounce_bufs.reserve(bounce_.size() + 1);
  for (uint8_t* b : bounce_) {
    if (b && bounce_bytes_ > 0) bounce_bufs.push_back({b, static_cast<size_t>(bounce_bytes_)});
  }
  if (bounce_bufs.empty()) return;
  if (arena_.base() && arena_.bytes() > 0) {
    auto all_bufs = bounce_bufs;
    all_bufs.push_back({arena_.base(), static_cast<size_t>(arena_.bytes())});
    if (q_->register_fixed_buffers(all_bufs)) return;
  }
  (void)q_->register_fixed_buffers(bounce_bufs);
}

void ExpertTier::materialize_pool() {
  std::lock_guard<std::mutex> g(mu_);
  if (closing_ || svc_.joinable() || ever_window_)
    fail("tier: materialize expert pool after service/window/close");
  if (pool_materialized_) return;
  PinnedArena arena(planned_ram_bytes_, cfg_.touch_cpus);
  if (arena.bytes() != planned_ram_bytes_)
    fail("tier: materialized expert pool differs from the sealed slot plan");
  if (ops_.reg.reg && !arena.register_with(ops_.reg)) {
    const RegisterLimit lim = probe_register_limit(arena, ops_.reg, std::clamp<uint64_t>(arena.bytes() / 64, 2ull << 20, 256ull << 20));
    reg_note_ = lim.note;
    const uint64_t margin = std::min<uint64_t>(256ull << 20, lim.ok / 16);
    const uint64_t fit = lim.ok > margin ? lim.ok - margin : 0;
    if (!fit) fail("tier: the driver refuses to pin even {:.2f} GB for the expert arena ({})", static_cast<double>(lim.ok) / 1e9, lim.note);
    std::vector<RamClass> rc(cls_stride_.size());
    arena = PinnedArena(plan_slots_for_budget(fit, rc), cfg_.touch_cpus);
    if (!arena.register_with(ops_.reg))
      fail("tier: cudaHostRegister of the {:.2f} GB expert arena failed after the limit probe ({})", static_cast<double>(arena.bytes()) / 1e9, lim.note);
    planned_ram_bytes_ = arena.bytes();
    const uint64_t unpinned_extra = cfg_.ram_bytes > arena.bytes() ? cfg_.ram_bytes - arena.bytes() : 0;
    if (unpinned_extra >= (64ull << 20)) {
      plan_l2_slots_for_budget(cfg_.l2_bytes + unpinned_extra);
      reg_note_ += std::format("; {:.2f} GB unpinned RAM absorbed into L2", static_cast<double>(unpinned_extra) / 1e9);
    }
    tr_.assign(cls_stride_.size(), std::vector<Transient>(static_cast<size_t>(n_tr_)));
    rebuild_market(rc);
  }
  arena_ = std::move(arena);
  if (planned_l2_bytes_ > 0 && !use_os_standby_ && !l2_arena_.bytes())
    l2_arena_ = PinnedArena(planned_l2_bytes_, cfg_.touch_cpus);
  if (q_) q_->set_os_standby_l2_bytes(use_os_standby_ ? planned_l2_bytes_ : 0);
  pool_materialized_ = true;
  register_uring_buffers();
}

ExpertTier::~ExpertTier() {
  begin_close();
  io_hold_for_test_.store(false, std::memory_order_release);
  stop_.store(true, std::memory_order_release);
  if (svc_.joinable()) svc_.join();
  if (!xform_threads_.empty()) {
    {
      std::lock_guard<std::mutex> xlk(xform_mu_);
      xform_stop_ = true;
    }
    xform_cv_work_.notify_all();
    for (auto& t : xform_threads_)
      if (t.joinable()) t.join();
    xform_threads_.clear();
  }
  // If destroyed without proven drain (e.g. GPU fell off the bus), retain arenas
  // and bounce buffers rather than unmapping memory or crashing the process.
  if (ever_window_ && !joined_drained_) {
    std::fprintf(stderr, "tier: ExpertTier destroyed without proven drain; retaining arenas\n");
    arena_.leak();
    l2_arena_.leak();
    gate_arena_.leak();
    pf_arena_.leak();
    gate_ = nullptr;
    pf_ = nullptr;
    bounce_.clear();
    (void)q_.release();
    if (log_) { std::fclose(log_); log_ = nullptr; }
    return;
  }
  bool drain_failed = false;
  try {
    stop();
    std::unique_lock<std::mutex> lk(mu_);
    // in-flight reads write into bounce buffers: drain all pending I/O before freeing them
    // Load-only callers have no GPU/CPU readers. Reap queued AND submitted IO,
    // retain pending destinations, run completion accounting before freeing.
    while (q_ && (!pending_.empty() || !retired_pending_.empty() || !l2_queue_.empty() ||
           !parts_queue0_.empty() || !parts_queue_pf_.empty() || !parts_queue_bg_.empty() ||
           q_->queued() || q_->in_flight() || inflight_transforms_ > 0)) {
      if (inflight_transforms_ > 0 && q_->in_flight() == 0 && q_->queued() == 0 && l2_queue_.empty() &&
          parts_queue0_.empty() && parts_queue_pf_.empty() && parts_queue_bg_.empty()) {
        io_pump_cv_.wait(lk, [this] { return inflight_transforms_ == 0; });
      } else {
        pump_unlocked(lk, true);
      }
    }
  } catch (...) {
    drain_failed = true;
  }
  if (drain_failed && ((q_ && q_->in_flight() > 0) || inflight_transforms_ > 0)) {
    std::fprintf(stderr, "tier: ExpertTier drain failed in destructor; retaining active IO buffers\n");
    arena_.leak();
    l2_arena_.leak();
    gate_arena_.leak();
    pf_arena_.leak();
    gate_ = nullptr;
    pf_ = nullptr;
    bounce_.clear();
    (void)q_.release();
    if (log_) { std::fclose(log_); log_ = nullptr; }
    return;
  }
  q_.reset();
  for (uint8_t* b : bounce_) platform::free_aligned_bytes(b);
  if (ops_.dfree) {
    for (uint64_t p : {dev_tab_, dev_bits_, dev_conv_, dev_seq_, dev_pf_seq_})
      if (p) {
        try { ops_.dfree(p); } catch (...) {}
      }
  }
  if (log_) std::fclose(log_);
}

uint8_t* ExpertTier::slot_host(int cls, int slot) const {
  return arena_.base() + cls_base_[static_cast<size_t>(cls)] + cls_stride_[static_cast<size_t>(cls)] * static_cast<uint64_t>(slot);
}
uint64_t ExpertTier::slot_dev(int cls, int slot) const {
  return arena_.dev() ? arena_.dev() + cls_base_[static_cast<size_t>(cls)] + cls_stride_[static_cast<size_t>(cls)] * static_cast<uint64_t>(slot)
                      : reinterpret_cast<uint64_t>(slot_host(cls, slot));
}
uint8_t* ExpertTier::l2_slot_host(int cls, int slot) const {
  return l2_arena_.base() + l2_cls_base_[static_cast<size_t>(cls)] + cls_stride_[static_cast<size_t>(cls)] * static_cast<uint64_t>(slot);
}
void ExpertTier::l2_drop(size_t item) {
  if (item >= l2_slot_.size()) return;
  const int s = l2_slot_[item];
  if (s < 0) return;
  const int c = cls_of_layer_[item / static_cast<size_t>(E_)];
  l2_slot_[item] = -1;
  if (static_cast<size_t>(c) < l2_pin_.size() && static_cast<size_t>(s) < l2_pin_[static_cast<size_t>(c)].size() &&
      l2_pin_[static_cast<size_t>(c)][static_cast<size_t>(s)] > 0) {
    l2_owner_[static_cast<size_t>(c)][static_cast<size_t>(s)] = -2;
  } else {
    l2_owner_[static_cast<size_t>(c)][static_cast<size_t>(s)] = -1;
    l2_free_[static_cast<size_t>(c)].push_back(s);
  }
}
void ExpertTier::l2_put(size_t item, const uint8_t* src) {
  if (!src || !l2_arena_.base() || item >= l2_slot_.size() || l2_slot_[item] >= 0) return;
  const int l = static_cast<int>(item / static_cast<size_t>(E_));
  const int c = cls_of_layer_[static_cast<size_t>(l)];
  if (static_cast<size_t>(c) >= l2_cls_slots_.size() || l2_cls_slots_[static_cast<size_t>(c)] <= 0) return;
  int s = -1;
  if (!l2_free_[static_cast<size_t>(c)].empty()) {
    s = l2_free_[static_cast<size_t>(c)].back();
    l2_free_[static_cast<size_t>(c)].pop_back();
  } else {
    const auto& own = l2_owner_[static_cast<size_t>(c)];
    const auto& pin = l2_pin_[static_cast<size_t>(c)];
    const size_t n_own = own.size();
    const size_t probes = std::min<size_t>(16, n_own);
    double worst_v = 1e300;
    int worst_s = -1;
    size_t& hand = l2_hand_[static_cast<size_t>(c)];
    for (size_t p = 0; p < probes; ++p) {
      const size_t k = (hand + p) % n_own;
      if (k < pin.size() && pin[k] > 0) continue;
      const int o = own[k];
      if (o == -2) continue;
      if (o < 0) { worst_s = static_cast<int>(k); break; }
      const size_t oi = static_cast<size_t>(o);
      if (oi == l2_protect_ || pending_.count(oi)) continue;
      const double v = mk_->value(oi);
      if (v < worst_v) { worst_v = v; worst_s = static_cast<int>(k); }
    }
    hand = (hand + probes) % std::max<size_t>(1, n_own);
    if (worst_s < 0) return;
    if (worst_v < 1e299 && mk_->value(item) < worst_v * 0.90) return;
    const int o = own[static_cast<size_t>(worst_s)];
    if (o >= 0) {
      l2_slot_[static_cast<size_t>(o)] = -1;
      l2_owner_[static_cast<size_t>(c)][static_cast<size_t>(worst_s)] = -1;
    }
    s = worst_s;
  }
  const uint64_t t0 = platform::now_ns();
  std::memcpy(l2_slot_host(c, s), src, blob(l));
  st_.memcpy_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
  l2_owner_[static_cast<size_t>(c)][static_cast<size_t>(s)] = static_cast<int>(item);
  l2_slot_[item] = s;
  ++st_.l2_saves;
}

double ExpertTier::ssd_gbs_unlocked() const { return q_ ? q_->meter().service_gbs() : cfg_.ssd_fallback_gbs; }

double ExpertTier::ssd_gbs() const {
  std::lock_guard<std::mutex> g(mu_);
  return ssd_gbs_unlocked();
}

double ExpertTier::ssd_us_unlocked(int layer) const {
  const double gbs = std::max(0.01, ssd_gbs_unlocked());
  return static_cast<double>(blob(layer)) / (gbs * 1e3) + cfg_.read_lat_us;
}

double ExpertTier::ssd_us(int layer) const {
  std::lock_guard<std::mutex> g(mu_);
  return ssd_us_unlocked(layer);
}

double ExpertTier::value_of(size_t item, bool vram, double leave) const {
  const double p = use_.p_use(item);
  const double away = vram ? std::clamp(leave, 0.0, 1.0) : 1.0;
  return p * away * ssd_us_unlocked(static_cast<int>(item / static_cast<size_t>(E_))) * exposure_;
}

void ExpertTier::set_prior(const std::vector<double>& p) {
  for (size_t i = 0; i < std::min(p.size(), items()); ++i) use_.set_prior(i, p[i]);
}

void ExpertTier::end_conversation(int conv) {
  std::lock_guard<std::mutex> g(mu_);
  if (in_window_) fail("tier: conversation {} closed before after_window", conv);
  use_.end_conversation(conv);  // only this conversation's short state; long prior, alpha and ghosts are unchanged
  if (mk_) mk_->clear_guard_history();
}

// ---- reads ------------------------------------------------------------------------------------------------------------
void ExpertTier::issue(size_t item, uint8_t* dst, uint64_t dev, int grade, bool resident, int transient, std::function<void(size_t)> done,
                       bool caller) {
  if (pending_.count(item)) fail("tier: duplicate pending item {}", item);
  Pending p;
  p.read_id = ++next_read_id_;
  p.req_epoch = cur_epoch_;
  if (transient >= 0) p.slot_generation = tr_[static_cast<size_t>(cls_of_layer_[item / static_cast<size_t>(E_)])][static_cast<size_t>(transient)].generation;
  p.caller = caller;
  p.item = item;
  p.dst = dst;
  p.dev = dev;
  p.grade = grade;
  p.resident = resident;
  p.transient = transient;
  p.t0 = platform::now_ns();
  p.done = std::move(done);
  if (!caller && l2_arena_.base() && item < l2_slot_.size() && l2_slot_[item] >= 0) {
    p.parts_left = 1;
    pending_[item] = std::move(p);
    l2_queue_.push_back(item);
    return;
  }
  const size_t l = item / static_cast<size_t>(E_), e = item % static_cast<size_t>(E_);
  const ExpertSource& s = src_[l];
  struct SlabDesc {
    int file;
    uint64_t beg, end;
    uint8_t mask;
    int first_slab;
  };
  SlabDesc sl[3] = {
      {s.slab_file(0), s.off_gate + e * s.slab_gu, s.off_gate + (e + 1) * s.slab_gu, 1u, 0},
      {s.slab_file(1), s.off_up + e * s.slab_gu, s.off_up + (e + 1) * s.slab_gu, 2u, 1},
      {s.slab_file(2), s.off_down + e * s.slab_down, s.off_down + (e + 1) * s.slab_down, 4u, 2},
  };
  std::sort(sl, sl + 3, [](const SlabDesc& a, const SlabDesc& b) {
    return a.file != b.file ? a.file < b.file : a.beg < b.beg;
  });
  SlabDesc spans[3];
  int n_spans = 0;
  spans[n_spans++] = sl[0];
  for (int m = 1; m < 3; ++m) {
    SlabDesc& cur = spans[n_spans - 1];
    const uint64_t merged_end = std::max(cur.end, sl[m].end);
    if (coalesce_on_ && sl[m].file == cur.file && sl[m].beg >= cur.end &&
        (sl[m].beg - cur.end) <= coalesce_gap_ &&
        (align_up(merged_end) - align_down(cur.beg)) <= bounce_bytes_) {
      cur.end = merged_end;
      cur.mask = static_cast<uint8_t>(cur.mask | sl[m].mask);
      ++st_.coalesced_reads;
    } else {
      spans[n_spans++] = sl[m];
    }
  }
  p.parts_left = n_spans;
  const uint64_t rid = p.read_id;
  pending_[item] = std::move(p);
  auto& q = grade == 0 ? parts_queue0_ : grade == 1 ? parts_queue_pf_ : parts_queue_bg_;  // 1 = SSD prefetch (s3:ssd_pf)
  for (int m = 0; m < n_spans; ++m) {
    Part pt;
    pt.item = item;
    pt.slab = spans[m].first_slab;
    pt.bounce = -1;
    pt.read_id = rid;
    pt.retries = 0;
    pt.slab_mask = spans[m].mask;
    pt.span_file = spans[m].file;
    pt.span_beg = spans[m].beg;
    pt.span_end = spans[m].end;
    q.push_back(pt);
  }
}

void ExpertTier::extract_l2_jobs(std::vector<XformJob>& jobs) {
  while (!l2_queue_.empty()) {
    const size_t item = l2_queue_.front();
    l2_queue_.pop_front();
    auto it = pending_.find(item);
    if (it == pending_.end()) continue;
    Pending& pd = it->second;
    const int l = static_cast<int>(item / static_cast<size_t>(E_));
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    if (!pd.failed && !closing_ && pd.dst != nullptr && l2_arena_.base() && item < l2_slot_.size() && l2_slot_[item] >= 0) {
      const int s = l2_slot_[item];
      ++l2_pin_[static_cast<size_t>(c)][static_cast<size_t>(s)];
      XformJob j;
      j.is_l2 = true;
      j.item = item;
      j.read_id = pd.read_id;
      j.dst = pd.dst;
      j.l2_src = l2_slot_host(c, s);
      j.l2_bytes = blob(l);
      j.l2_cls = c;
      j.l2_slot = s;
      jobs.push_back(j);
    } else {
      if (!closing_) {
        pd.failed = true;
        io_fault_ = true;
      }
      Pending done_pd = std::move(pd);
      pending_.erase(it);
      finish(done_pd);
    }
  }
}

void ExpertTier::feed() {
  const int nb = static_cast<int>(bounce_.size());
  while (!bounce_free_.empty()) {
    Part p;
    bool demand = false, pf = false;
    const bool busy = inflight_demand_ > 0 || running_.load(std::memory_order_acquire);
    if (!parts_queue0_.empty()) {
      if (parts_queue0_.size() > 3) {
        std::sort(parts_queue0_.begin(), parts_queue0_.end(), [this](const Part& a, const Part& b) {
          const size_t la = a.item / static_cast<size_t>(E_), lb = b.item / static_cast<size_t>(E_);
          if (la != lb) return la < lb;
          if (a.span_file != b.span_file) return a.span_file < b.span_file;
          return a.span_beg < b.span_beg;
        });
      }
      p = parts_queue0_.front();
      parts_queue0_.pop_front();
      demand = true;
    } else if (!parts_queue_pf_.empty() && !(busy && inflight_pf_ >= std::max(1, cfg_.pf_inflight))) {
      // SSD prefetch (s3:ssd_pf): after demand, before the background; bounded like it while a window runs
      p = parts_queue_pf_.front();
      parts_queue_pf_.pop_front();
      pf = true;
    } else if (!parts_queue_bg_.empty()) {
      // Background reads (demand first, bounded prefetch): while a window is active or demand reads are in flight,
      // cap concurrent background device reads at bg_window_inflight so incoming demand misses never stall behind a
      // saturated SSD queue.
      const int bg_inflight = nb - static_cast<int>(bounce_free_.size()) - inflight_demand_ - inflight_pf_;
      if (busy && bg_inflight >= std::max(1, cfg_.bg_window_inflight)) break;
      p = parts_queue_bg_.front();
      parts_queue_bg_.pop_front();
    } else {
      break;
    }
    const int b = bounce_free_.back();
    bounce_free_.pop_back();
    const size_t l = p.item / static_cast<size_t>(E_), e = p.item % static_cast<size_t>(E_);
    const ExpertSource& s = src_[l];
    const uint64_t a = align_down(p.span_beg), z = align_up(p.span_end);
    const uint64_t span_len = p.span_end - p.span_beg;
    const uint64_t off_g = s.off_gate + e * s.slab_gu;
    const uint64_t off_u = s.off_up + e * s.slab_gu;
    const uint64_t off_d = s.off_down + e * s.slab_down;
    uint64_t dst_off = 0;
    bool dst_contig = false;
    if (p.slab_mask == 1u) {
      dst_off = 0;
      dst_contig = (span_len == s.slab_gu);
    } else if (p.slab_mask == 2u) {
      dst_off = s.slab_gu;
      dst_contig = (span_len == s.slab_gu);
    } else if (p.slab_mask == 4u) {
      dst_off = 2 * s.slab_gu;
      dst_contig = (span_len == s.slab_down);
    } else if (p.slab_mask == 3u) {
      dst_off = 0;
      dst_contig = (off_g == p.span_beg && off_u == off_g + s.slab_gu && span_len == 2 * s.slab_gu);
    } else if (p.slab_mask == 6u) {
      dst_off = s.slab_gu;
      dst_contig = (off_u == p.span_beg && off_d == off_u + s.slab_gu && span_len == s.slab_gu + s.slab_down);
    } else if (p.slab_mask == 7u) {
      dst_off = 0;
      dst_contig = (off_g == p.span_beg && off_u == off_g + s.slab_gu && off_d == off_u + s.slab_gu &&
                    span_len == 2 * s.slab_gu + s.slab_down);
    }
    const int lt = slab_lane_base(s);
    const bool needs_l4 = ((p.slab_mask & 3u) != 0) && lt != 0 && kern::lane::served(lt);
    const int qf = qfile_[static_cast<size_t>(p.span_file)];
#if defined(_WIN32)
    static const bool win_direct_fill = [] {
      const char* ev = std::getenv("VX_WIN_DIRECT_FILL");
      return ev && std::atoi(ev) != 0;
    }();
    const bool buffered_direct_ok =
        q_->uring() && q_->buffered_io() && !q_->prefer_aligned_direct() && !(win_direct_fill && !(demand || pf));
#else
    const bool buffered_direct_ok = !q_->direct_io(qf);
#endif
    auto pit = pending_.find(p.item);
    const bool valid_slot_dst = shadow_file_ < 0 && !needs_l4 && dst_contig &&
                                pit != pending_.end() && !pit->second.caller && pit->second.dst != nullptr;
    uint64_t direct_len = span_len;
    bool aligned_for_odirect = false;
    if (valid_slot_dst) {
      const uint8_t* dst_ptr = pit->second.dst + dst_off;
      const bool dst_aligned = (reinterpret_cast<uintptr_t>(dst_ptr) % kAlign) == 0;
      const bool full_slot_pad_ok = (p.slab_mask == 7u && dst_off == 0);
      if ((p.span_beg % kAlign) == 0 && dst_aligned && ((span_len % kAlign) == 0 || full_slot_pad_ok)) {
        direct_len = (span_len % kAlign) == 0 ? span_len : align_up(span_len);
        aligned_for_odirect = true;
      }
    }
    const bool can_direct = valid_slot_dst && (aligned_for_odirect || buffered_direct_ok);
    p.bounce = b;
    bpart_[static_cast<size_t>(b)] = p;
    bdemand_[static_cast<size_t>(b)] = static_cast<uint8_t>((demand ? 1u : 0u) | (can_direct ? 2u : 0u));
    bpf_[static_cast<size_t>(b)] = pf ? 1 : 0;
    inflight_demand_ += demand ? 1 : 0;
    inflight_pf_ += pf ? 1 : 0;
    SsdRead r;
    r.file = qf;
    if (can_direct) {
      r.off = p.span_beg;
      r.len = static_cast<uint32_t>(aligned_for_odirect ? direct_len : span_len);
      r.dst = pit->second.dst + dst_off;
      ++st_.direct_slot_reads;
    } else {
      r.off = a;
      if (shadow_file_ >= 0) {  // device emulation: the same 4096-aligned bounding read on the shadow device
        r.file = shadow_file_;
        const uint64_t tail_guard = std::min<uint64_t>(shadow_size_ / 2, std::max<uint64_t>(8ull << 20, bounce_bytes_ + kAlign));
        r.off = align_down(a % std::max<uint64_t>(kAlign, shadow_size_ - tail_guard));
      }
      r.len = static_cast<uint32_t>(z - a);
      r.dst = bounce_[static_cast<size_t>(b)];
    }
    r.tag = static_cast<uint64_t>(b);
    r.grade = demand ? 0 : pf ? 1 : 2;
    q_->submit(r);
  }
}

void ExpertTier::latch_scoped_io_fault(const Pending& pd, int64_t io_res) {
  if (io_res == -EBADF || io_res == -ENOENT) {
    io_fault_ = true;
    return;
  }
  if (in_window_ && !pd.retired_demand && !pd.retired_transient &&
      (pd.grade == 0 || !pd.acks.empty() || pd.transient >= 0) && pd.req_epoch == cur_epoch_) {
    window_io_fault_ = true;
  }
  if (filling_ || caller_reading_ || pd.caller) batch_io_fault_ = true;
}

void ExpertTier::extract_completion(const SsdDone& d, std::vector<XformJob>& jobs) {
  const int b = static_cast<int>(d.tag);
  const Part p = bpart_[static_cast<size_t>(b)];
  const uint8_t bflags = bdemand_[static_cast<size_t>(b)];
  const bool was_pf = bpf_[static_cast<size_t>(b)] != 0;
  const bool direct_dst = (bflags & 2u) != 0;
  if (bflags & 1u) --inflight_demand_;
  if (was_pf) --inflight_pf_, bpf_[static_cast<size_t>(b)] = 0;
  const size_t l = p.item / static_cast<size_t>(E_), e = p.item % static_cast<size_t>(E_);
  const uint64_t a = align_down(p.span_beg);
  auto it = pending_.find(p.item);
  if (it == pending_.end() || it->second.read_id != p.read_id) {
    auto rit = retired_pending_.find(p.read_id);
    if (rit != retired_pending_.end()) {
      bounce_free_.push_back(b);
      Pending& rpd = rit->second;
      if (--rpd.parts_left == 0) {
        Pending done_rpd = std::move(rpd);
        retired_pending_.erase(rit);
        release_retired_transient_locked(done_rpd);
      }
      return;
    }
    bounce_free_.push_back(b);
    io_fault_ = service_fault_ = true;
    reject_pending_acks();
    return;  // never publish into another read/generation
  }
  Pending& pd = it->second;
  if (pd.transient >= 0 && pd.slot_generation != tr_[static_cast<size_t>(cls_of_layer_[l])][static_cast<size_t>(pd.transient)].generation)
    pd.failed = true;
  const uint64_t need_res = direct_dst ? (p.span_end - p.span_beg) : (p.span_end - a);
  if (d.res < 0 || static_cast<uint64_t>(d.res) < need_res) {
    const bool perm_fd_err = (d.res == -EBADF || d.res == -ENOENT);
    if (!closing_ && !pd.failed && !perm_fd_err && p.retries < 3) {
      Part retry_p = p;
      ++retry_p.retries;
      if (bflags & 1u) parts_queue0_.push_front(retry_p);
      else if (was_pf) parts_queue_pf_.push_front(retry_p);
      else parts_queue_bg_.push_front(retry_p);
      bounce_free_.push_back(b);
      feed();
      return;
    }
    if (!pd.failed)
      std::fprintf(stderr, "tier: IO completion failed for layer %zu expert %zu mask 0x%x (file %d, off %llu, need %llu, res %lld%s)\n",
                   l, e, static_cast<unsigned>(p.slab_mask), p.span_file, static_cast<unsigned long long>(p.span_beg),
                   static_cast<unsigned long long>(need_res), static_cast<long long>(d.res),
                   d.res < 0 ? " [OS error=-res]" : " [short read]");
    pd.failed = true;
  }
  if (pd.failed) latch_scoped_io_fault(pd, d.res);
  if (!direct_dst && !pd.failed && !closing_ && pd.dst != nullptr) {
    XformJob j;
    j.is_l2 = false;
    j.item = p.item;
    j.read_id = p.read_id;
    j.bounce = b;
    j.slab_mask = p.slab_mask;
    j.a_aligned = a;
    j.dst = pd.dst;
    jobs.push_back(j);
    return;
  }
  bounce_free_.push_back(b);
  if (--pd.parts_left == 0) {
    Pending done = std::move(pd);
    pending_.erase(it);
    finish(done);
  }
}

void ExpertTier::exec_xform_unit(const XformUnit& u) const {
  const XformJob& j = *u.job;
  if (j.is_l2) {
    if (j.dst && j.l2_src && j.l2_bytes) std::memcpy(j.dst, j.l2_src, static_cast<size_t>(j.l2_bytes));
    return;
  }
  if (!j.dst || u.slab < 0 || u.slab > 2) return;
  const size_t l = j.item / static_cast<size_t>(E_), e = j.item % static_cast<size_t>(E_);
  const ExpertSource& s = src_[l];
  const int k = u.slab;
  const uint64_t off = k == 0 ? s.off_gate + e * s.slab_gu : k == 1 ? s.off_up + e * s.slab_gu : s.off_down + e * s.slab_down;
  const uint64_t len = k == 2 ? s.slab_down : s.slab_gu;
  const uint64_t at = k == 0 ? 0 : k == 1 ? s.slab_gu : 2 * s.slab_gu;
  const uint8_t* raw = shadow_file_ >= 0 ? own_maps_[static_cast<size_t>(s.slab_file(k))].data() + off
                                         : bounce_[static_cast<size_t>(j.bounce)] + (off - j.a_aligned);
  const int rows = s.rows > 0 ? s.rows : 640;
  const int lt = k < 2 ? slab_lane_base(s) : 0;
  if (lt && kern::lane::served(lt))
    kern::lane::to_lane_matrix(lt, raw, j.dst + at, rows, static_cast<int64_t>(s.slab_gu / static_cast<uint64_t>(rows)));
  else
    std::memcpy(j.dst + at, raw, static_cast<size_t>(len));
}

void ExpertTier::xform_worker_loop() {
  uint64_t seen_gen = 0;
  for (;;) {
    const XformUnit* units = nullptr;
    size_t n_units = 0;
    {
      std::unique_lock<std::mutex> lk(xform_mu_);
      xform_cv_work_.wait(lk, [&] { return xform_stop_ || xform_gen_ != seen_gen; });
      if (xform_stop_) return;
      seen_gen = xform_gen_;
      units = xform_units_;
      n_units = xform_n_units_;
    }
    try {
      for (;;) {
        const size_t idx = xform_next_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_units) break;
        exec_xform_unit(units[idx]);
      }
    } catch (...) {
      xform_next_.store(n_units, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lk(xform_mu_);
      if (!xform_err_) xform_err_ = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lk(xform_mu_);
      if (--xform_active_ == 0) xform_cv_done_.notify_one();
    }
  }
}

double ExpertTier::run_xform_batch(const std::vector<XformJob>& jobs) {
  if (jobs.empty()) return 0.0;
  std::vector<XformUnit> units;
  units.reserve(jobs.size() * 3);
  for (const auto& j : jobs) {
    if (j.is_l2) {
      units.push_back({&j, -1});
    } else {
      for (int k = 0; k < 3; ++k) {
        if (j.slab_mask & static_cast<uint8_t>(1u << k)) units.push_back({&j, k});
      }
    }
  }
  if (units.empty()) return 0.0;
  const uint64_t t0 = platform::now_ns();
  if (units.size() == 1) {
    exec_xform_unit(units[0]);
    return static_cast<double>(platform::now_ns() - t0) * 1e-3;
  }
  static const int env_xform_threads = [] {
    const char* ev = std::getenv("VX_TIER_XFORM_THREADS");
    return (ev && *ev) ? std::atoi(ev) : -1;
  }();
  const int default_pool = std::clamp<int>(
      cfg_.touch_cpus.empty() ? 4 : static_cast<int>(cfg_.touch_cpus.size()), 2, 8);
  const int want_pool = env_xform_threads >= 0 ? std::min(env_xform_threads, 16) : default_pool;
  bool dispatched_pool = false;
  // During an active decode window (`in_window_ == true`), `CpuLane` workers occupy the pinned worker cores;
  // waking unpinned `xform_threads_` via condition variable causes CFS preemption stalls on both
  // `CpuLane` and `service_loop`, so run demand transforms inline unless `VX_TIER_XFORM_THREADS > 0`.
  // Outside active windows (load-time `fill()` and S4 prefill `read_into()`), `0x80u` marks pool-eligible batches.
  const bool outside_window = (jobs[0].slab_mask & 0x80u) != 0;
  const bool allow_pool = (env_xform_threads > 0 && want_pool >= 2) ||
                          (outside_window && want_pool >= 2 && units.size() >= 4);
  if (allow_pool) {
    std::unique_lock<std::mutex> xlk(xform_mu_);
    if (!xform_busy_ && !xform_stop_) {
      if (xform_threads_.empty()) {
        const int n_spawn = std::min<int>(want_pool - 1, 7);
        xform_threads_.reserve(static_cast<size_t>(n_spawn));
        for (int w = 0; w < n_spawn; ++w) xform_threads_.emplace_back([this] { xform_worker_loop(); });
      }
      if (!xform_threads_.empty()) {
        xform_busy_ = true;
        xform_err_ = nullptr;
        xform_units_ = units.data();
        xform_n_units_ = units.size();
        xform_next_.store(0, std::memory_order_relaxed);
        xform_active_ = static_cast<int>(xform_threads_.size());
        ++xform_gen_;
        dispatched_pool = true;
        xlk.unlock();
        xform_cv_work_.notify_all();
        std::exception_ptr local_err;
        try {
          for (;;) {
            const size_t idx = xform_next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= units.size()) break;
            exec_xform_unit(units[idx]);
          }
        } catch (...) {
          xform_next_.store(units.size(), std::memory_order_relaxed);
          local_err = std::current_exception();
        }
        xlk.lock();
        xform_cv_done_.wait(xlk, [this] { return xform_active_ == 0; });
        std::exception_ptr worker_err = xform_err_;
        xform_err_ = nullptr;
        xform_units_ = nullptr;
        xform_n_units_ = 0;
        xform_busy_ = false;
        xlk.unlock();
        if (local_err) std::rethrow_exception(local_err);
        if (worker_err) std::rethrow_exception(worker_err);
      }
    }
  }
  if (!dispatched_pool) {
    for (const auto& u : units) exec_xform_unit(u);
  }
  return static_cast<double>(platform::now_ns() - t0) * 1e-3;
}

void ExpertTier::finalize_xform_jobs(const std::vector<XformJob>& jobs, double batch_us) {
  st_.memcpy_us += batch_us;
  inflight_transforms_ -= jobs.size();
  if (inflight_transforms_ == 0) io_pump_cv_.notify_all();
  std::vector<Pending> ready;
  ready.reserve(jobs.size());
  for (const auto& j : jobs) {
    if (j.is_l2) {
      if (j.l2_cls >= 0 && static_cast<size_t>(j.l2_cls) < l2_pin_.size() &&
          j.l2_slot >= 0 && static_cast<size_t>(j.l2_slot) < l2_pin_[static_cast<size_t>(j.l2_cls)].size()) {
        uint32_t& pin = l2_pin_[static_cast<size_t>(j.l2_cls)][static_cast<size_t>(j.l2_slot)];
        if (pin > 0 && --pin == 0 && l2_owner_[static_cast<size_t>(j.l2_cls)][static_cast<size_t>(j.l2_slot)] == -2) {
          l2_owner_[static_cast<size_t>(j.l2_cls)][static_cast<size_t>(j.l2_slot)] = -1;
          l2_free_[static_cast<size_t>(j.l2_cls)].push_back(j.l2_slot);
        }
      }
      auto it = pending_.find(j.item);
      if (it == pending_.end() || it->second.read_id != j.read_id) {
        auto rit = retired_pending_.find(j.read_id);
        if (rit != retired_pending_.end()) {
          Pending done_rpd = std::move(rit->second);
          retired_pending_.erase(rit);
          release_retired_transient_locked(done_rpd);
        }
        continue;
      }
      Pending done_pd = std::move(it->second);
      pending_.erase(it);
      if (!done_pd.failed && !closing_) {
        if (done_pd.resident) l2_drop(j.item);
        ++st_.l2_hits;
        done_pd.from_l2 = true;
      }
      ready.push_back(std::move(done_pd));
    } else {
      bounce_free_.push_back(j.bounce);
      auto it = pending_.find(j.item);
      if (it == pending_.end() || it->second.read_id != j.read_id) {
        auto rit = retired_pending_.find(j.read_id);
        if (rit != retired_pending_.end()) {
          Pending& rpd = rit->second;
          if (--rpd.parts_left == 0) {
            Pending done_rpd = std::move(rpd);
            retired_pending_.erase(rit);
            release_retired_transient_locked(done_rpd);
          }
          continue;
        }
        io_fault_ = service_fault_ = true;
        reject_pending_acks();
        continue;
      }
      Pending& pd = it->second;
      const size_t l = j.item / static_cast<size_t>(E_);
      if (pd.transient >= 0 && pd.slot_generation != tr_[static_cast<size_t>(cls_of_layer_[l])][static_cast<size_t>(pd.transient)].generation)
        pd.failed = true;
      if (pd.failed) latch_scoped_io_fault(pd);
      if (--pd.parts_left == 0) {
        Pending done_pd = std::move(pd);
        pending_.erase(it);
        ready.push_back(std::move(done_pd));
      }
    }
  }
  if (!closing_ && !service_fault_) feed();
  std::exception_ptr first_err;
  for (auto& done_pd : ready) {
    try {
      finish(done_pd);
    } catch (...) {
      if (!first_err) first_err = std::current_exception();
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

bool ExpertTier::publish_transient(const Pending& p) {
  const size_t l = p.item / static_cast<size_t>(E_);
  if (p.caller || p.resident || p.transient < 0 || l >= static_cast<size_t>(NL_) ||
      !in_window_ || !drain_.owner || !drain_.source.publish) return false;
  auto& slots = tr_[static_cast<size_t>(cls_of_layer_[l])];
  if (static_cast<size_t>(p.transient) >= slots.size()) return false;
  Transient& x = slots[static_cast<size_t>(p.transient)];
  if (x.item != static_cast<int64_t>(p.item) || x.layer != static_cast<int>(l) || x.epoch != cur_epoch_ ||
      !p.slot_generation || x.generation != p.slot_generation || exec::valid_source_publication(x.publication)) return false;
  exec::LayerSourcePublication publication;
  publication.engine = drain_.engine;
  publication.owner_generation = drain_.owner_generation;
  publication.slot_generation = p.slot_generation;
  publication.host_ptr = reinterpret_cast<uint64_t>(p.dst);
  publication.device_ptr = p.dev;
  publication.bytes = blob(static_cast<int>(l));
  publication.lane = drain_.lane;
  publication.epoch = x.epoch;
  publication.global_layer = drain_.global_layer_begin + x.layer;
  publication.expert = static_cast<int32_t>(p.item % static_cast<size_t>(E_));
  if (!exec::valid_source_publication(publication)) return false;
  ++callbacks_;
  bool accepted = false;
  try { accepted = drain_.source.publish(drain_.source.context, publication); }
  catch (...) { accepted = false; }
  --callbacks_;
  if (!accepted) return false;
  x.publication = publication;
  return true;
}

void ExpertTier::finish(Pending& p) {
  const size_t i = p.item;
  if (!p.caller && !p.resident && p.transient >= 0) {
    const size_t l = i / static_cast<size_t>(E_);
    if (l < cls_of_layer_.size()) {
      auto& slots = tr_[static_cast<size_t>(cls_of_layer_[l])];
      if (static_cast<size_t>(p.transient) < slots.size()) {
        Transient& tx = slots[static_cast<size_t>(p.transient)];
        if (tx.generation == p.slot_generation) tx.io_busy = false;
      }
    }
  }
  if (p.retired_transient) {
    release_retired_transient_locked(p);
    return;
  }
  const uint64_t bytes = blob(static_cast<int>(i / static_cast<size_t>(E_)));
  if (!p.failed && !closing_ && p.transient >= 0 && (io_fault_ || window_io_fault_ || !publish_transient(p))) {
    p.failed = true;
    if (in_window_ && p.req_epoch == cur_epoch_) window_io_fault_ = true;
  }
  if (p.failed || closing_) {
    if (!p.caller && p.resident)
      mk_->ready(mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)), static_cast<int32_t>(i % static_cast<size_t>(E_))}, false);
    if (!p.caller && p.transient >= 0) {
      const size_t l = i / static_cast<size_t>(E_);
      if (l < cls_of_layer_.size()) {
        auto& slots = tr_[static_cast<size_t>(cls_of_layer_[l])];
        if (static_cast<size_t>(p.transient) < slots.size()) {
          Transient& tx = slots[static_cast<size_t>(p.transient)];
          if (tx.item == static_cast<int64_t>(i) && tx.generation == p.slot_generation &&
              !exec::valid_source_publication(tx.publication)) {
            tx.item = -1;
            tx.token_bound = false;
          }
        }
      }
    }
    for (uint32_t seq : p.acks) ack(seq, 0, -1, kAckError);
    st_.demand_errors += p.acks.size();
    // complete() already removed this Pending from the map. Supply its ACKs
    // here even if the publication callback rejected or threw.
    return;  // cancelled/failed destination is never published or called successful
  }
  if (p.caller) {  // read_into: a caller buffer
    st_.fill_reads++, st_.fill_bytes += bytes;
    if (p.done) {
      ++callbacks_;
      try { p.done(i); } catch (...) { --callbacks_; batch_io_fault_ = true; throw; }
      --callbacks_;
    }
    return;
  }
  host_tab_[i].store(p.dst, std::memory_order_release);
  if (p.resident) mk_->ready(mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)), static_cast<int32_t>(i % static_cast<size_t>(E_))}, true);
  if (p.grade == 0 || !p.acks.empty()) {
    if (!p.from_l2) {
      st_.demand_reads++, st_.demand_bytes += bytes;
      st_.demand_service_us += static_cast<double>(platform::now_ns() - p.t0) * 1e-3;
      ssd_read_us_ += static_cast<double>(platform::now_ns() - p.t0) * 1e-3;
    }
    dev_mirror_[i] = p.dev;  // the gate writes the device entry
    for (const uint32_t seq : p.acks) ack(seq, p.dev, -2, 0);
    if (!p.from_l2 && !p.resident && p.dst && l2_arena_.base() && !closing_ && !filling_) l2_put(i, p.dst);
    if (log_ && !p.from_l2) log_read(p, 0, bytes);
    return;
  }
  if (filling_) st_.fill_reads++, st_.fill_bytes += bytes;
  else if (p.grade != 1) st_.bg_reads++, st_.bg_bytes += bytes;  // grade 1 = s3:ssd_pf, counted when issued
  if (log_ && !filling_) log_read(p, p.grade == 1 ? 2 : 1, bytes);
  landed_.push_back(i);  // published at the next window boundary
}

void ExpertTier::ack(uint32_t seq, uint64_t ptr, int32_t clear, uint32_t flags) {
  GateAck& a = gate_->ack[seq % kGateRing];
  if (clear == -2) {  // a transient: the stale entry it replaces was recorded when the slot was taken
    auto f = clear_of_.find(seq);
    clear = f == clear_of_.end() ? -1 : f->second;
    if (f != clear_of_.end()) clear_of_.erase(f);
  }
  a.ptr = ptr;
  a.clear = clear;
  a.flags = flags;
  st_release(&a.seq, seq);
  if (flags) clear_of_.erase(seq);
}

bool ExpertTier::transient_drained(Transient& x) {
  if (x.item < 0) return true;
  if (!drain_.owner || !drain_.cpu.capture || !drain_.cpu.poll || !drain_.source.readers_done) return false;
  const auto& publication = x.publication;
  if (!exec::valid_source_publication(publication) || publication.engine != drain_.engine ||
      publication.owner_generation != drain_.owner_generation || publication.lane != drain_.lane ||
      publication.slot_generation != x.generation || publication.epoch != x.epoch ||
      publication.global_layer != drain_.global_layer_begin + x.layer ||
      publication.expert != x.item % E_) return false;
  try {
  if (!x.token_bound) {
    exec::LayerDrainToken token;
    if (!drain_.cpu.capture(drain_.cpu.context, x.epoch, drain_.global_layer_begin + x.layer, token)) return false;
    const auto& id = token.id;
    if (!exec::valid_identity(id) || id.engine != drain_.engine || id.owner_generation != drain_.owner_generation ||
        id.lane != drain_.lane || id.epoch != x.epoch || id.global_layer != drain_.global_layer_begin + x.layer) return false;
    x.token = token;
    x.token_bound = true;
  }
  return exec::cpu_drained(x.token, drain_.cpu.poll(drain_.cpu.context, x.token)) &&
         drain_.source.readers_done(drain_.source.context, x.token, publication);
  } catch (...) {
    io_fault_ = true;
    return false;  // retain the source on a broken owner endpoint
  }
}

int ExpertTier::take_transient(std::unique_lock<std::mutex>& lk, int cls, int layer, uint32_t epoch, int32_t* clear) {
  *clear = -1;
  auto& v = tr_[static_cast<size_t>(cls)];
  int best = -1;
  const uint64_t t_start = platform::now_ns();
  for (int attempt = 0;; ++attempt) {
    bool has_earlier_inflight = false;
    for (int t = 0; t < static_cast<int>(v.size()); ++t) {
      Transient& x = v[static_cast<size_t>(t)];
      if (x.io_busy) {
        if (x.epoch == epoch && x.layer < layer && best < 0) {
          has_earlier_inflight = true;
          (void)pump_unlocked(lk, false);
          if (!x.io_busy && (x.item < 0 || transient_drained(x))) best = t;
        }
        continue;
      }
      if (x.item < 0) {
        best = t;
        break;
      }
      // Stream order alone does not retire a CPU raw-source reader. Consume the
      // retained exact publication receipt plus all other source readers.
      if (x.epoch == epoch && x.layer < layer && best < 0) {
        if (pending_.count(static_cast<size_t>(x.item))) {
          has_earlier_inflight = true;
          (void)pump_unlocked(lk, false);
          if (!x.io_busy && !pending_.count(static_cast<size_t>(x.item)) && transient_drained(x)) best = t;
        } else if (transient_drained(x)) {
          best = t;
        } else {
          if (attempt == 0) ++blocked_reuse_;
          has_earlier_inflight = true;
        }
      }
    }
    if (best >= 0 || !has_earlier_inflight || closing_ || !in_window_ || io_fault_ || window_io_fault_ || cur_epoch_ != epoch) break;
    if (platform::now_ns() - t_start > 500'000'000ULL) break;
    if (attempt < 256) VX_PAUSE();
    else std::this_thread::yield();
  }
  if (best < 0 || closing_ || !in_window_ || io_fault_ || window_io_fault_ || cur_epoch_ != epoch) return -1;
  Transient& x = v[static_cast<size_t>(best)];
  if (x.item >= 0) {
    *clear = static_cast<int32_t>(x.item);
    host_tab_[static_cast<size_t>(x.item)].store(nullptr, std::memory_order_release);
    dev_mirror_[static_cast<size_t>(x.item)] = 0;
    patch_idx_.push_back(static_cast<uint32_t>(x.item));
  }
  x.layer = layer;
  x.epoch = epoch;
  x.generation = ++next_slot_generation_;
  x.publication = {};
  x.token = {};
  x.token_bound = false;
  return best;
}

bool ExpertTier::serve_gate(std::unique_lock<std::mutex>& lk) {
  if (!gate_) return false;
#if defined(VX_ENABLE_TEST_HOOKS)
  static std::atomic<int> inject_gate_fail = [] {
    const char* ev = std::getenv("VX_TEST_FAIL_SSD_GATE_ONCE");
    return (ev && *ev) ? std::max(0, std::atoi(ev)) : 0;
  }();
  static std::atomic<int> inject_tr_fail = [] {
    const char* ev = std::getenv("VX_TEST_FAIL_TRANSIENT_ONCE");
    return (ev && *ev) ? std::max(0, std::atoi(ev)) : 0;
  }();
#endif
  const uint32_t head = ld_acquire(&gate_->w.head);
  bool any = false;
  while (seen_seq_ != head) {
    const uint32_t seq = seen_seq_ + 1;
    const GateReq& r = gate_->req[seq % kGateRing];
    if (ld_acquire(&r.seq) != seq) break;  // not visible yet (the head is written after the requests)
    seen_seq_ = seq;
    any = true;
    struct GateAckGuard {
      ExpertTier* self;
      uint32_t seq;
      bool armed = true;
      ~GateAckGuard() noexcept {
        if (!armed) return;
        self->ack(seq, 0, -1, kAckError);
        ++self->st_.demand_errors;
      }
    } ack_guard{this, seq, true};
    const int l = r.layer, e = r.expert;
    const uint32_t req_epoch = r.epoch;
    if (closing_ || io_fault_ || window_io_fault_ || !in_window_ || req_epoch != cur_epoch_ || l < 0 || l >= NL_ || e < 0 || e >= E_) {
      ack_guard.armed = false;
      ack(seq, 0, -1, kAckError);
      ++st_.demand_errors;
      continue;
    }
#if defined(VX_ENABLE_TEST_HOOKS)
    if (inject_gate_fail.load(std::memory_order_relaxed) > 0 &&
        inject_gate_fail.fetch_sub(1, std::memory_order_acq_rel) > 0) {
      ack_guard.armed = false;
      ack(seq, 0, -1, kAckError);
      ++st_.demand_errors;
      window_io_fault_ = true;
      continue;
    }
#endif
    const size_t i = static_cast<size_t>(l) * static_cast<size_t>(E_) + static_cast<size_t>(e);
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    if (dev_mirror_[i]) {  // already in RAM and published (the gate's bits were older)
      ack_guard.armed = false;
      ack(seq, dev_mirror_[i], -1, 0);
      continue;
    }
    if (mk_->resident(i)) {  // a background read landed, not published yet: publish now (its slot was free)
      const uint64_t d = slot_dev(c, mk_->slot_of(i));
      dev_mirror_[i] = d;
      ack_guard.armed = false;
      ack(seq, d, -1, 0);
      ++st_.demand_merged;
      if (pf_items_.erase(i)) ++st_.pf_used;  // s3:ssd_pf: the prefetch read landed before this layer asked
      continue;
    }
    use_.demand_miss(i);
    const bool in_l2 = l2_arena_.base() && i < l2_slot_.size() && l2_slot_[i] >= 0;
    if (!in_l2) ++demand_now_[static_cast<size_t>(c)];
    auto pit = pending_.find(i);
    if (pit != pending_.end()) {  // a background read is already in flight: promote its priority to grade 0
      pit->second.acks.push_back(seq);
      ack_guard.armed = false;
      pit->second.grade = 0;
      pit->second.req_epoch = cur_epoch_;
      pit->second.retired_demand = false;
      for (auto* bq : {&parts_queue_bg_, &parts_queue_pf_})
        for (auto q = bq->begin(); q != bq->end();)
          if (q->item == i) parts_queue0_.push_back(*q), q = bq->erase(q);
          else ++q;
      ++st_.demand_merged;
      if (pf_items_.erase(i)) ++st_.pf_used;  // s3:ssd_pf: the rest of the read waits less
      continue;
    }
    uint8_t log_rr = 0;  // s3:tier_log flag 2
    if (!in_l2) {  // byte split diagnostic: how long ago this expert was last read from the SSD (a re-read of a dropped copy)
      const uint32_t now = static_cast<uint32_t>(st_.windows) + 1, last = last_read_w_[i];
      log_rr = last ? 2 : 0;
      const uint32_t d = now - last;
      ++st_.reread[!last ? 0 : d <= 1 ? 1 : d <= 4 ? 2 : d <= 16 ? 3 : d <= 64 ? 4 : 5];
      if (last && d == 0) ++st_.reread_same;
      if (last && d <= 1) ++st_.reread_near[last_read_tr_[i]];  // the dropped copy was transient (1) or resident (0)
      last_read_w_[i] = now;
      last_read_tr_[i] = 0;
    }
#if defined(VX_ENABLE_TEST_HOOKS)
    const bool force_tr_exhaust =
        inject_tr_fail.load(std::memory_order_relaxed) > 0 &&
        inject_tr_fail.fetch_sub(1, std::memory_order_acq_rel) > 0;
#else
    constexpr bool force_tr_exhaust = false;
#endif
    const double v = value_of(i, false, 1.0);
    l2_protect_ = i;
    const bool bid_ok1 = !force_tr_exhaust && !cfg_.static_ram && (n_tr_ < 32 || v > 0.0) && mk_->bid_demand(i, v);
    l2_protect_ = static_cast<size_t>(-1);
    if (bid_ok1) {
      const int s = mk_->slot_of(i);
      mk_->moving(mem::Item{mem::ItemKind::Expert, l, e});
      issue(i, slot_host(c, s), slot_dev(c, s), 0, true, -1, {});
      pending_[i].acks.push_back(seq);
      ack_guard.armed = false;
      pending_[i].log_flags = log_rr;
      continue;
    }
    int32_t clear = -1;
    const int t = force_tr_exhaust ? -1 : take_transient(lk, c, l, req_epoch, &clear);
    if (closing_ || !in_window_ || io_fault_ || window_io_fault_ || cur_epoch_ != req_epoch) {
      if (t >= 0) {
        Transient& rx = tr_[static_cast<size_t>(c)][static_cast<size_t>(t)];
        rx.item = -1;
        rx.io_busy = false;
        rx.publication = {};
        rx.token = {};
        rx.token_bound = false;
      }
      ack_guard.armed = false;
      ack(seq, 0, -1, kAckError);
      ++st_.demand_errors;
      continue;
    }
    // take_transient() may pump completions and release lk; re-check whether i landed or entered pending_.
    if (dev_mirror_[i] || mk_->resident(i) || pending_.count(i)) {
      if (t >= 0) {
        Transient& rx = tr_[static_cast<size_t>(c)][static_cast<size_t>(t)];
        rx.item = -1;
        rx.io_busy = false;
        rx.publication = {};
        rx.token = {};
        rx.token_bound = false;
      }
      if (dev_mirror_[i]) {
        ack_guard.armed = false;
        ack(seq, dev_mirror_[i], clear, 0);
        continue;
      }
      if (mk_->resident(i)) {
        const uint64_t d = slot_dev(c, mk_->slot_of(i));
        dev_mirror_[i] = d;
        ack_guard.armed = false;
        ack(seq, d, clear, 0);
        ++st_.demand_merged;
        if (pf_items_.erase(i)) ++st_.pf_used;
        continue;
      }
      auto pit2 = pending_.find(i);
      if (pit2 != pending_.end()) {
        pit2->second.acks.push_back(seq);
        ack_guard.armed = false;
        pit2->second.grade = 0;
        pit2->second.req_epoch = cur_epoch_;
        pit2->second.retired_demand = false;
        if (clear >= 0) clear_of_[seq] = clear;
        for (auto* bq : {&parts_queue_bg_, &parts_queue_pf_})
          for (auto q = bq->begin(); q != bq->end();)
            if (q->item == i) parts_queue0_.push_back(*q), q = bq->erase(q);
            else ++q;
        ++st_.demand_merged;
        if (pf_items_.erase(i)) ++st_.pf_used;
        continue;
      }
    }
    if (t < 0 && !force_tr_exhaust && !cfg_.static_ram) {
      l2_protect_ = i;
      const bool bid_ok2 = mk_->bid_demand(i, v);
      l2_protect_ = static_cast<size_t>(-1);
      if (bid_ok2) {
        const int s = mk_->slot_of(i);
        mk_->moving(mem::Item{mem::ItemKind::Expert, l, e});
        issue(i, slot_host(c, s), slot_dev(c, s), 0, true, -1, {});
        pending_[i].acks.push_back(seq);
        ack_guard.armed = false;
        pending_[i].log_flags = log_rr;
        continue;
      }
    }
    if (t < 0) {
      ack_guard.armed = false;
      ack(seq, 0, -1, kAckError);
      ++st_.demand_errors;
      window_io_fault_ = true;
      continue;
    }
    Transient& tx = tr_[static_cast<size_t>(c)][static_cast<size_t>(t)];
    tx.item = static_cast<int64_t>(i);
    tx.io_busy = true;
    struct TrGuard {
      Transient* slot;
      bool armed = true;
      ~TrGuard() noexcept {
        if (!armed) return;
        slot->item = -1;
        slot->io_busy = false;
        slot->publication = {};
        slot->token = {};
        slot->token_bound = false;
      }
    } tr_guard{&tx, true};
    uint8_t* h = arena_.base() + tr_base_[static_cast<size_t>(c)] + cls_stride_[static_cast<size_t>(c)] * static_cast<uint64_t>(t);
    const uint64_t d = (arena_.dev() ? arena_.dev() : reinterpret_cast<uint64_t>(arena_.base())) + (h - arena_.base());
    issue(i, h, d, 0, false, t, {});
    pending_[i].acks.push_back(seq);
    ack_guard.armed = false;
    tr_guard.armed = false;
    pending_[i].log_flags = log_rr;
    clear_of_[seq] = clear;
    ++st_.demand_transient;
    if (!in_l2) last_read_tr_[i] = 1;
  }
  return any;
}

// s3:ssd_pf: the predictor's SSD-only picks of a later layer (k_ssd_pf). No acks: that layer's gate request merges with
// the read or finds it landed (serve_gate). A pick takes a free resident slot only while more than min_reserve + pf_keep
// of its class are free; a stale or malformed request is skipped, never an error (a prefetch only moves a read earlier).
bool ExpertTier::serve_pf() {
  if (!pf_) return false;
  const uint32_t head = ld_acquire(&pf_->w.head);
  if (head - pf_seen_ > static_cast<uint32_t>(kPfRing)) pf_seen_ = head - static_cast<uint32_t>(kPfRing);  // lapped: oldest lost
  bool any = false;
  while (pf_seen_ != head) {
    const uint32_t seq = pf_seen_ + 1;
    const GateReq& r = pf_->req[seq % kPfRing];
    if (ld_acquire(&r.seq) != seq) break;  // not visible yet
    pf_seen_ = seq;
    any = true;
    ++st_.pf_posted;
    const int l = r.layer, e = r.expert;
    const uint32_t req_epoch = r.epoch;
    if (closing_ || io_fault_ || window_io_fault_ || !in_window_ || req_epoch != cur_epoch_ || l < 0 || l >= NL_ || e < 0 || e >= E_) {
      ++st_.pf_skipped;
      continue;
    }
    const size_t i = static_cast<size_t>(l) * static_cast<size_t>(E_) + static_cast<size_t>(e);
    if (dev_mirror_[i] || mk_->placed(i) || pending_.count(i) || wb_.count(i)) {
      ++st_.pf_skipped;
      continue;
    }
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    l2_protect_ = i;
    const bool pf_bid = !cfg_.static_ram && mk_->free_slots(c) > pf_floor_[static_cast<size_t>(c)] && mk_->bid_demand(i, value_of(i, false, 1.0));
    l2_protect_ = static_cast<size_t>(-1);
    if (!pf_bid) {
      ++st_.pf_noroom;
      continue;
    }
    const int s = mk_->slot_of(i);
    mk_->moving(mem::Item{mem::ItemKind::Expert, l, e});
    issue(i, slot_host(c, s), slot_dev(c, s), 1, true, -1, {});
    pf_items_[i] = cur_epoch_;
    ++pf_now_[static_cast<size_t>(c)];
    ++st_.pf_reads;
    st_.pf_bytes += blob(l);
  }
  return any;
}

// ---- exclusive placement: the return path of VRAM experts without a RAM copy (s3:excl) -------------------------------
void ExpertTier::writeback_worth(const std::vector<size_t>& list, std::vector<uint8_t>& worth) const {
  std::lock_guard<std::mutex> g(mu_);
  std::vector<double> rent(cls_slots_.size());
  for (size_t c = 0; c < rent.size(); ++c) rent[c] = mk_->cheapest_resident(static_cast<int>(c));  // < 0: none
  worth.assign(list.size(), 0);
  for (size_t k = 0; k < list.size(); ++k) {
    const size_t i = list[k];
    if (i >= items() || mk_->placed(i)) continue;
    const size_t c = static_cast<size_t>(cls_of_layer_[i / static_cast<size_t>(E_)]);
    const double pb = value_of(i, false, 1.0) / static_cast<double>(cls_stride_[c]);
    worth[k] = pb > 0 && (rent[c] < 0 || pb > rent[c] * (1.0 + cfg_.hysteresis)) ? 1 : 0;
  }
}

uint8_t* ExpertTier::writeback_begin(size_t item) {
  std::lock_guard<std::mutex> g(mu_);
  if (closing_ || io_fault_ || in_window_ || !pool_materialized_ || item >= items()) return nullptr;
  if (mk_->placed(item) || pending_.count(item) || wb_.count(item)) return nullptr;
  const int l = static_cast<int>(item / static_cast<size_t>(E_));
  const int c = cls_of_layer_[static_cast<size_t>(l)];
  mem::Bid b;
  b.item = {mem::ItemKind::Expert, l, static_cast<int32_t>(item % static_cast<size_t>(E_))};
  b.bytes = cls_stride_[static_cast<size_t>(c)];
  b.value = value_of(item, false, 1.0);
  // a free slot beyond the demand reserve, else the cheapest resident it beats by the hysteresis (dropped: SSD-only)
  l2_protect_ = item;
  const bool ok_bid = !cfg_.static_ram && mk_->bid_keep(b, cfg_.min_reserve);
  l2_protect_ = static_cast<size_t>(-1);
  if (!ok_bid) {
    ++st_.writeback_refused;
    return nullptr;
  }
  l2_drop(item);
  mk_->moving(b.item);
  const int s = mk_->slot_of(item);
  wb_[item] = s;
  return slot_host(c, s);
}

void ExpertTier::writeback_end(size_t item, bool ok) {
  std::lock_guard<std::mutex> g(mu_);
  const auto it = wb_.find(item);
  if (it == wb_.end()) fail("tier: write-back end of item {} without its begin", item);
  wb_.erase(it);
  const int l = static_cast<int>(item / static_cast<size_t>(E_));
  const mem::Item x{mem::ItemKind::Expert, l, static_cast<int32_t>(item % static_cast<size_t>(E_))};
  const bool good = ok && !closing_ && !io_fault_;
  mk_->ready(x, good);  // not good: the slot is free again (the VRAM copy and the SSD stay)
  if (!good) return;
  host_tab_[item].store(slot_host(cls_of_layer_[static_cast<size_t>(l)], mk_->slot_of(item)), std::memory_order_release);
  landed_.push_back(item);  // the device entry at the next prepare_window
  ++st_.writebacks;
  st_.writeback_bytes += blob(l);
  if (log_) log_evict(item, 1);
}

bool ExpertTier::writeback_pending(size_t item) const {
  std::lock_guard<std::mutex> g(mu_);
  return wb_.count(item) != 0;
}

void ExpertTier::set_io_hold_for_test(bool hold) noexcept {
  io_hold_for_test_.store(hold, std::memory_order_release);
}

bool ExpertTier::pump_unlocked(std::unique_lock<std::mutex>& lk, bool wait) {
  feed();
  if (io_hold_for_test_.load(std::memory_order_acquire)) return false;
  const bool had_l2 = !l2_queue_.empty();
  std::vector<XformJob> jobs;
  if (had_l2) extract_l2_jobs(jobs);
  std::vector<SsdDone> done;
  q_->poll(done, wait && jobs.empty() && q_->in_flight() > 0);
  for (const auto& d : done) extract_completion(d, jobs);
  if (!jobs.empty()) {
    if (!in_window_) jobs[0].slab_mask |= 0x80u;
    inflight_transforms_ += jobs.size();
    lk.unlock();
    double batch_us = 0.0;
    std::exception_ptr xform_err;
    try {
      batch_us = run_xform_batch(jobs);
    } catch (...) {
      xform_err = std::current_exception();
    }
    lk.lock();
    if (xform_err) {
      batch_io_fault_ = true;
      for (const auto& j : jobs) {
        auto it = pending_.find(j.item);
        if (it != pending_.end() && it->second.read_id == j.read_id) it->second.failed = true;
      }
      try {
        finalize_xform_jobs(jobs, 0.0);
      } catch (...) {
      }
      std::rethrow_exception(xform_err);
    }
    finalize_xform_jobs(jobs, batch_us);
    return true;
  }
  if (wait && done.empty() && !had_l2 && q_->in_flight() == 0 && q_->queued() == 0 && inflight_transforms_ > 0) {
    io_pump_cv_.wait(lk, [this] { return inflight_transforms_ == 0; });
    return true;
  }
  return had_l2 || !done.empty();
}

bool ExpertTier::slab_cached(int file, uint64_t off, uint64_t len) const {
  const auto& m = pc_map_[static_cast<size_t>(file)];
  for (uint64_t p = off / kAlign; p <= (off + len - 1) / kAlign; ++p)
    if (p >= m.size() || !m[p]) return false;
  return true;
}

std::vector<uint8_t> ExpertTier::read_cached(const std::vector<std::pair<size_t, uint8_t*>>& items) {
  std::vector<uint8_t> done(items.size(), 0);
  if (!cfg_.page_cache || items.empty()) return done;
  if (!pc_ready_) {  // the cached-page maps (mincore; nothing is read in or pushed out)
    for (const auto& f : files_) {
      const uint64_t sz = std::filesystem::file_size(f);
      const Residency r = residency(f, 0, sz, kAlign);
      pc_map_.push_back(r.known ? r.cached : std::vector<uint8_t>{});
      pc_file_.push_back(std::make_unique<BufferedFile>(f));
    }
    pc_ready_ = true;
  }
  std::vector<size_t> idx;
  for (size_t k = 0; k < items.size(); ++k) {
    const size_t i = items[k].first;
    const ExpertSource& s = src_[i / static_cast<size_t>(E_)];
    const uint64_t e = i % static_cast<size_t>(E_);
    if (slab_cached(s.slab_file(0), s.off_gate + e * s.slab_gu, s.slab_gu) &&
        slab_cached(s.slab_file(1), s.off_up + e * s.slab_gu, s.slab_gu) &&
        slab_cached(s.slab_file(2), s.off_down + e * s.slab_down, s.slab_down))
      idx.push_back(k);
  }
  if (idx.empty()) return done;
  const uint64_t t0 = platform::now_ns();
  std::atomic<size_t> next{0};
  std::mutex err_mu;
  std::exception_ptr first_err;
  const int nt = std::max(1, std::min(16, static_cast<int>(cfg_.touch_cpus.empty() ? 8 : cfg_.touch_cpus.size())));
  std::vector<std::thread> th;
  struct JoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<size_t>& next_idx;
    size_t stop_val;
    ~JoinGuard() {
      next_idx.store(stop_val, std::memory_order_relaxed);
      for (auto& x : threads)
        if (x.joinable()) x.join();
    }
  } join_guard{th, next, idx.size()};
  th.reserve(static_cast<size_t>(nt));
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      try {
        if (!cfg_.touch_cpus.empty()) platform::pin_current_thread(cfg_.touch_cpus[static_cast<size_t>(t) % cfg_.touch_cpus.size()]);
        std::vector<uint8_t> tmp;
        for (;;) {
          const size_t q = next.fetch_add(1);
          if (q >= idx.size()) break;
          const auto& [i, dst] = items[idx[q]];
          const ExpertSource& s = src_[i / static_cast<size_t>(E_)];
          const uint64_t e = i % static_cast<size_t>(E_);
          const BufferedFile& fg = *pc_file_[static_cast<size_t>(s.slab_file(0))];
          const BufferedFile& fu = *pc_file_[static_cast<size_t>(s.slab_file(1))];
          const BufferedFile& fd = *pc_file_[static_cast<size_t>(s.slab_file(2))];
          const uint64_t rg = fg.read(s.off_gate + e * s.slab_gu, s.slab_gu, dst);
          if (rg != s.slab_gu) fail("tier: short cached read on gate slab (got {} of {} bytes)", rg, s.slab_gu);
          const uint64_t ru = fu.read(s.off_up + e * s.slab_gu, s.slab_gu, dst + s.slab_gu);
          if (ru != s.slab_gu) fail("tier: short cached read on up slab (got {} of {} bytes)", ru, s.slab_gu);
          const uint64_t rd = fd.read(s.off_down + e * s.slab_down, s.slab_down, dst + 2 * s.slab_gu);
          if (rd != s.slab_down) fail("tier: short cached read on down slab (got {} of {} bytes)", rd, s.slab_down);
          const int rows = s.rows > 0 ? s.rows : 640;
          const int lt = slab_lane_base(s);
          if (lt && kern::lane::served(lt)) kern::lane::to_lane_blob(lt, dst, static_cast<int64_t>(s.slab_gu), rows, tmp);
          if (cfg_.page_cache_drop) {
            fg.drop(s.off_gate + e * s.slab_gu, s.slab_gu), fu.drop(s.off_up + e * s.slab_gu, s.slab_gu);
            fd.drop(s.off_down + e * s.slab_down, s.slab_down);
          }
        }
      } catch (...) {
        next.store(idx.size(), std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  for (auto& x : th)
    if (x.joinable()) x.join();
  if (first_err) std::rethrow_exception(first_err);
  for (size_t k : idx) {
    done[k] = 1;
    ++st_.pc_reads;
    st_.pc_bytes += blob(static_cast<int>(items[k].first / static_cast<size_t>(E_)));
  }
  st_.pc_s += static_cast<double>(platform::now_ns() - t0) * 1e-9;
  return done;
}

size_t ExpertTier::fill(const std::vector<size_t>& list) {
  std::unique_lock<std::mutex> lk(mu_);
  if (!pool_materialized_) fail("tier: fill before expert pool materialization");
  if (closing_) fail("tier: fill after closing");
  if (io_fault_ || service_fault_) fail("tier: fill after permanent IO/service failure");
  batch_io_fault_ = false;
  size_t n = 0;
  struct FillingScope {
    bool& flag;
    ~FillingScope() { flag = false; }
  } filling_scope{filling_};
  filling_ = true;
  std::vector<std::pair<size_t, uint8_t*>> placed;
  // keep the demand reserve free in classes that cannot hold all their items (an SSD tier exists there)
  std::vector<int> keep(cls_slots_.size(), 0);
  {
    std::vector<uint64_t> items_c(cls_slots_.size(), 0);
    for (int l = 0; l < NL_; ++l) items_c[static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)])] += static_cast<uint64_t>(E_);
    for (size_t c = 0; c < keep.size(); ++c) keep[c] = static_cast<uint64_t>(cls_slots_[c]) < items_c[c] ? cfg_.min_reserve : 0;
  }
  for (const size_t i : list) {
    if (i >= items() || mk_->placed(i)) continue;
    const int l = static_cast<int>(i / static_cast<size_t>(E_));
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    const double val = value_of(i, false, 1.0);
    mk_->set_value(i, val);
    if (mk_->free_slots(c) <= keep[static_cast<size_t>(c)]) continue;
    mem::Bid b;
    b.item = {mem::ItemKind::Expert, l, static_cast<int32_t>(i % static_cast<size_t>(E_))};
    b.bytes = cls_stride_[static_cast<size_t>(c)];
    b.value = val;
    if (mk_->free_slots(c) == 0 || !mk_->bid(b)) continue;
    l2_drop(i);
    mk_->moving(b.item);
    ++n;
    placed.push_back({i, slot_host(c, mk_->slot_of(i))});
  }
  std::vector<uint8_t> cached;
  try {
    cached = read_cached(placed);
  } catch (...) {
    for (const auto& [i, _] : placed) {
      mk_->ready(mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)),
                           static_cast<int32_t>(i % static_cast<size_t>(E_))},
                 false);
    }
    throw;
  }
  size_t l1_issued = 0;
  try {
    for (size_t k = 0; k < placed.size(); ++k) {
      const size_t i = placed[k].first;
      const int c = cls_of_layer_[i / static_cast<size_t>(E_)];
      const int s = mk_->slot_of(i);
      if (cached[k]) {  // in the slot already: as if its read had finished
        host_tab_[i].store(placed[k].second, std::memory_order_release);
        mk_->ready(mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)), static_cast<int32_t>(i % static_cast<size_t>(E_))}, true);
        l1_issued = k + 1;
        landed_.push_back(i);
        continue;
      }
      issue(i, placed[k].second, slot_dev(c, s), 2, true, -1, {});
      l1_issued = k + 1;
    }
  } catch (...) {
    for (size_t k = l1_issued; k < placed.size(); ++k) {
      const size_t i = placed[k].first;
      if (!pending_.count(i)) {
        mk_->ready(mem::Item{mem::ItemKind::Expert, static_cast<int32_t>(i / static_cast<size_t>(E_)),
                             static_cast<int32_t>(i % static_cast<size_t>(E_))},
                   false);
      }
    }
    throw;
  }
  while (!pending_.empty() || !l2_queue_.empty()) (void)pump_unlocked(lk, true);
  if (l2_arena_.base()) {
    struct L2Cand {
      size_t item;
      int cls;
      int slot;
      uint8_t* dst;
    };
    std::vector<L2Cand> l2_cands;
    std::vector<std::pair<size_t, uint8_t*>> l2_placed;
    std::unordered_set<size_t> l2_seen;
    for (const size_t i : list) {
      if (i >= items() || mk_->placed(i) || l2_slot_[i] >= 0) continue;
      if (!l2_seen.insert(i).second) continue;
      const int l = static_cast<int>(i / static_cast<size_t>(E_));
      const int c = cls_of_layer_[static_cast<size_t>(l)];
      if (l2_free_[static_cast<size_t>(c)].empty()) continue;
      const int s = l2_free_[static_cast<size_t>(c)].back();
      l2_free_[static_cast<size_t>(c)].pop_back();
      l2_cands.push_back({i, c, s, l2_slot_host(c, s)});
      l2_placed.push_back({i, l2_slot_host(c, s)});
    }
    if (!l2_placed.empty()) {
      std::vector<uint8_t> l2_cached;
      try {
        l2_cached = read_cached(l2_placed);
      } catch (...) {
        for (const auto& lc : l2_cands) l2_free_[static_cast<size_t>(lc.cls)].push_back(lc.slot);
        throw;
      }
      // Publish only entries whose cached or SSD read succeeded; return unissued or failed slots to l2_free_.
      std::vector<uint8_t> l2_done(l2_cands.size(), 0);
      size_t k = 0;
      try {
        while ((k < l2_cands.size() && !io_fault_ && !batch_io_fault_) || !pending_.empty()) {
          while (k < l2_cands.size() && !io_fault_ && !batch_io_fault_ && pending_.size() < static_cast<size_t>(q_->depth())) {
            const auto& lc = l2_cands[k];
            if (l2_cached[k]) {
              l2_owner_[static_cast<size_t>(lc.cls)][static_cast<size_t>(lc.slot)] = static_cast<int>(lc.item);
              l2_slot_[lc.item] = lc.slot;
              l2_done[k] = 1;
              ++st_.l2_fills;
              ++k;
              continue;
            }
            const size_t idx_cur = k++;
            issue(lc.item, lc.dst, 0, 2, false, -1, {}, true);
            l2_done[idx_cur] = 2;  // issued via SSD
          }
          (void)pump_unlocked(lk, true);
        }
      } catch (...) {
        if (!lk.owns_lock()) lk.lock();
        if (inflight_transforms_ > 0) io_pump_cv_.wait(lk, [this] { return inflight_transforms_ == 0; });
        batch_io_fault_ = true;
        bool unretired_l2_io = false;
        for (auto& [it_id, pd] : pending_) {
          (void)it_id;
          if (pd.caller) {
            pd.failed = true;
            pd.dst = nullptr;
            pd.done = {};
            unretired_l2_io = true;
          }
        }
        if (unretired_l2_io) io_fault_ = service_fault_ = true;
        for (size_t j = 0; j < l2_cands.size(); ++j) {
          if (l2_done[j] != 1) l2_free_[static_cast<size_t>(l2_cands[j].cls)].push_back(l2_cands[j].slot);
        }
        throw;
      }
      const bool had_l2_err = io_fault_ || batch_io_fault_;
      for (size_t j = 0; j < l2_cands.size(); ++j) {
        const auto& lc = l2_cands[j];
        if (l2_done[j] == 2 && !had_l2_err) {
          l2_owner_[static_cast<size_t>(lc.cls)][static_cast<size_t>(lc.slot)] = static_cast<int>(lc.item);
          l2_slot_[lc.item] = lc.slot;
          ++st_.l2_fills;
        } else if (l2_done[j] != 1) {
          l2_free_[static_cast<size_t>(lc.cls)].push_back(lc.slot);
        }
      }
    }
  } else if (planned_l2_bytes_ > 0) {
    // Windows OS Standby List L2 pre-warm (VX_WIN_BUFFERED_IO=1): L1 was loaded via FILE_FLAG_NO_BUFFERING (grade 2),
    // so 0 bytes of L1 are in the OS Standby List. Now read the next planned_l2_bytes_ popular experts via grade 1
    // (FILE_FLAG_RANDOM_ACCESS) with dst=nullptr to populate the OS Standby List without committing private RAM.
    std::vector<size_t> l2_warm;
    std::unordered_set<size_t> warm_seen;
    uint64_t warm_b = 0;
    for (const size_t i : list) {
      if (i >= items() || mk_->placed(i)) continue;
      if (!warm_seen.insert(i).second) continue;
      const int l = static_cast<int>(i / static_cast<size_t>(E_));
      const uint64_t b = blob(l);
      if (warm_b + b > planned_l2_bytes_) continue;
      warm_b += b;
      l2_warm.push_back(i);
      ++st_.l2_fills;
    }
    size_t k = 0;
    while ((k < l2_warm.size() && !io_fault_ && !batch_io_fault_) || !pending_.empty()) {
      while (k < l2_warm.size() && !io_fault_ && !batch_io_fault_ && pending_.size() < static_cast<size_t>(q_->depth())) {
        issue(l2_warm[k++], nullptr, 0, 1, false, -1, {}, true);
      }
      (void)pump_unlocked(lk, true);
    }
  }
  if (io_fault_ || batch_io_fault_) {
    filling_ = false;
    fail_resource(-1, "tier: fill IO failed after retries");
  }
  // publish everything now (no window runs yet)
  for (const size_t i : landed_) {
    const int c = cls_of_layer_[i / static_cast<size_t>(E_)];
    dev_mirror_[i] = slot_dev(c, mk_->slot_of(i));
  }
  landed_.clear();
  filling_ = false;
  patch_idx_.clear();
  if (ops_.h2d && dev_tab_) ops_.h2d(dev_tab_, dev_mirror_.data(), dev_mirror_.size() * sizeof(uint64_t));
  return n;
}

void ExpertTier::read_into(const std::vector<std::pair<size_t, uint8_t*>>& jobs, const std::function<void(size_t)>& done) {
  std::unique_lock<std::mutex> lk(mu_);
  if (!pool_materialized_) fail("tier: read_into before expert pool materialization");
  if (closing_) fail("tier: read_into after closing");
  if (in_window_) fail("tier: synchronous read_into during an active S3 window is unsupported");
  if (io_fault_ || service_fault_) fail("tier: read_into after IO/service failure");
  batch_io_fault_ = false;
  // Validate the whole batch before the page-cache path can write any destination.
  std::vector<size_t> ids;
  ids.reserve(jobs.size());
  for (const auto& [i, dst] : jobs) {
    if (i >= items() || !dst) fail("tier: read_into invalid item {} or null destination", i);
    ids.push_back(i);
  }
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) fail("tier: read_into duplicate caller item");

  struct CallerScope {
    bool& active;
    ~CallerScope() { active = false; }
  } caller_scope{caller_reading_};
  caller_reading_ = true;

  std::exception_ptr callback_error;
  const auto complete_caller = [&](size_t i) {
    if (callback_error || io_fault_ || batch_io_fault_) return;
    try { done(i); } catch (...) { callback_error = std::current_exception(); }
  };
  try {
    // Serve items already resident in L1 (host_tab_) or L2 (l2_arena_) before touching page cache or SSD.
    std::vector<uint8_t> satisfied(jobs.size(), 0);
    std::vector<std::pair<size_t, uint8_t*>> miss_jobs;
    std::vector<size_t> miss_map;
    miss_jobs.reserve(jobs.size());
    miss_map.reserve(jobs.size());
    for (size_t q = 0; q < jobs.size() && !callback_error; ++q) {
      const auto& [i, dst] = jobs[q];
      const int l = static_cast<int>(i / static_cast<size_t>(E_));
      const uint64_t b = blob(l);
      if (const uint8_t* l1 = host_tab_[i].load(std::memory_order_acquire)) {
        const uint64_t t0 = platform::now_ns();
        std::memcpy(dst, l1, b);
        st_.memcpy_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
        satisfied[q] = 1;
        if (done) {
          ++callbacks_;
          complete_caller(i);
          --callbacks_;
        }
        continue;
      }
      if (l2_arena_.base() && i < l2_slot_.size() && l2_slot_[i] >= 0) {
        const int c = cls_of_layer_[static_cast<size_t>(l)];
        const uint64_t t0 = platform::now_ns();
        std::memcpy(dst, l2_slot_host(c, l2_slot_[i]), b);
        st_.memcpy_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
        ++st_.l2_hits;
        satisfied[q] = 1;
        if (done) {
          ++callbacks_;
          complete_caller(i);
          --callbacks_;
        }
        continue;
      }
      miss_jobs.push_back(jobs[q]);
      miss_map.push_back(q);
    }
    if (!miss_jobs.empty() && !callback_error) {
      // Wait only when an item in miss_jobs has an already-queued background read in pending_.
      auto any_miss_pending = [&]() {
        for (const auto& [i, dst] : miss_jobs) {
          (void)dst;
          if (pending_.count(i)) return true;
        }
        return false;
      };
      while (any_miss_pending() && !io_fault_ && !batch_io_fault_) (void)pump_unlocked(lk, true);
      if (io_fault_ || batch_io_fault_) fail_resource(-1, "tier: read_into prior IO failed");
      // Check if any awaited background read just populated host_tab_[i].
      std::vector<std::pair<size_t, uint8_t*>> rem_jobs;
      rem_jobs.reserve(miss_jobs.size());
      for (size_t m = 0; m < miss_jobs.size() && !callback_error; ++m) {
        const auto& [i, dst] = miss_jobs[m];
        const int l = static_cast<int>(i / static_cast<size_t>(E_));
        if (const uint8_t* l1 = host_tab_[i].load(std::memory_order_acquire)) {
          const uint64_t t0 = platform::now_ns();
          std::memcpy(dst, l1, blob(l));
          st_.memcpy_us += static_cast<double>(platform::now_ns() - t0) * 1e-3;
          satisfied[miss_map[m]] = 1;
          if (done) {
            ++callbacks_;
            complete_caller(i);
            --callbacks_;
          }
          continue;
        }
        rem_jobs.push_back(miss_jobs[m]);
      }
      const auto cached = read_cached(rem_jobs);
      for (size_t q = 0; q < rem_jobs.size() && !callback_error; ++q)
        if (cached[q] && done) {
          ++callbacks_;
          complete_caller(rem_jobs[q].first);
          --callbacks_;
        }
      auto has_caller_pending = [&]() {
        for (const auto& [i, p] : pending_) {
          (void)i;
          if (p.caller) return true;
        }
        return false;
      };
      size_t k = 0;
      while ((k < rem_jobs.size() && !callback_error && !io_fault_ && !batch_io_fault_) || has_caller_pending()) {
        while (k < rem_jobs.size() && !callback_error && !io_fault_ && !batch_io_fault_ && pending_.size() < static_cast<size_t>(q_->depth())) {
          if (cached[k]) { ++k; continue; }
          const auto& [i, dst] = rem_jobs[k++];
          issue(i, dst, 0, 2, false, -1, done ? std::function<void(size_t)>(complete_caller) : std::function<void(size_t)>(), true);
        }
        // A user callback cannot unwind this loop midway through a polled completion batch.
        (void)pump_unlocked(lk, true);
      }
    }
    if (callback_error) std::rethrow_exception(callback_error);
    if (io_fault_ || batch_io_fault_) fail_resource(-1, "tier: read_into IO failed after retries");
  } catch (...) {
    if (!lk.owns_lock()) lk.lock();
    if (inflight_transforms_ > 0) io_pump_cv_.wait(lk, [this] { return inflight_transforms_ == 0; });
    batch_io_fault_ = true;
    // Physical reads target S5 bounce buffers. Never copy into or call a caller
    // after its stack unwinds, even when a queue failure leaves IO unproved.
    bool unretired_caller_io = false;
    for (auto& [i, p] : pending_) {
      (void)i;
      if (p.caller) {
        p.failed = true;
        p.dst = nullptr;
        p.done = {};
        unretired_caller_io = true;
      }
    }
    if (unretired_caller_io) io_fault_ = service_fault_ = true;
    throw;
  }
}

bool ExpertTier::gds_active() const {
  return q_ && q_->gds_active() && shadow_file_ < 0;
}

bool ExpertTier::read_into_vram(size_t item, uint64_t vram_dst, bool register_buf) {
  std::unique_lock<std::mutex> lk(mu_);
  if (!gds_active() || closing_ || in_window_ || io_fault_ || service_fault_ || item >= items() || vram_dst == 0) return false;
  const size_t l = item / static_cast<size_t>(E_), e = item % static_cast<size_t>(E_);
  const ExpertSource& s = src_[l];
  const int lt = slab_lane_base(s);
  if (lt != 0 && kern::lane::served(lt)) return false;
  struct CallerScope {
    bool& active;
    ~CallerScope() { active = false; }
  } caller_scope{caller_reading_};
  caller_reading_ = true;
  while ((!pending_.empty() || !l2_queue_.empty() || q_->in_flight() > 0 || q_->queued() > 0 || inflight_transforms_ > 0) && !io_fault_) {
    (void)pump_unlocked(lk, true);
  }
  if (io_fault_) return false;
  void* dev_base = reinterpret_cast<void*>(static_cast<uintptr_t>(vram_dst));
  const uint64_t total_b = blob(static_cast<int>(l));
  struct RegGuard {
    SsdQueue* q;
    void* buf;
    bool armed;
    ~RegGuard() {
      if (armed) q->unregister_gds_buffer(buf);
    }
  } reg_guard{q_.get(), dev_base, false};
  if (register_buf) {
    reg_guard.armed = q_->register_gds_buffer(dev_base, static_cast<size_t>(total_b));
  }
  const uint64_t off_g = s.off_gate + e * s.slab_gu;
  const uint64_t off_u = s.off_up + e * s.slab_gu;
  const uint64_t off_d = s.off_down + e * s.slab_down;
  const int fg = qfile_[static_cast<size_t>(s.slab_file(0))];
  const int fu = qfile_[static_cast<size_t>(s.slab_file(1))];
  const int fd = qfile_[static_cast<size_t>(s.slab_file(2))];
  uint64_t n_reads = 0;
  bool ok = false;
  if (fg == fu && fu == fd && off_u == off_g + s.slab_gu && off_d == off_u + s.slab_gu) {
    const int64_t r = q_->gds_read_sync(fg, off_g, dev_base, 0, static_cast<size_t>(total_b));
    n_reads = 1;
    ok = (r == static_cast<int64_t>(total_b));
  } else {
    const int64_t r0 = q_->gds_read_sync(fg, off_g, dev_base, 0, static_cast<size_t>(s.slab_gu));
    const int64_t r1 = r0 == static_cast<int64_t>(s.slab_gu)
                           ? q_->gds_read_sync(fu, off_u, dev_base, s.slab_gu, static_cast<size_t>(s.slab_gu))
                           : -1;
    const int64_t r2 = r1 == static_cast<int64_t>(s.slab_gu)
                           ? q_->gds_read_sync(fd, off_d, dev_base, 2 * s.slab_gu, static_cast<size_t>(s.slab_down))
                           : -1;
    n_reads = 3;
    ok = (r2 == static_cast<int64_t>(s.slab_down));
  }
  if (ok) {
    st_.gds_reads += n_reads;
    st_.gds_bytes += total_b;
  }
  return ok;
}

bool ExpertTier::read_into_vram(const std::vector<std::pair<size_t, uint64_t>>& jobs) {
  if (jobs.empty()) return true;
  if (!gds_active()) return false;
  for (const auto& [i, vram_dst] : jobs) {
    if (i >= items() || vram_dst == 0) return false;
    const ExpertSource& s = src_[i / static_cast<size_t>(E_)];
    const int lt = slab_lane_base(s);
    if (lt != 0 && kern::lane::served(lt)) return false;
  }
  if (jobs.size() == 1) return read_into_vram(jobs[0].first, jobs[0].second, false);
  std::unique_lock<std::mutex> lk(mu_);
  if (closing_ || in_window_ || io_fault_ || service_fault_) return false;
  struct CallerScope {
    bool& active;
    ~CallerScope() { active = false; }
  } caller_scope{caller_reading_};
  caller_reading_ = true;
  while ((!pending_.empty() || !l2_queue_.empty() || q_->in_flight() > 0 || q_->queued() > 0 || inflight_transforms_ > 0) && !io_fault_) {
    (void)pump_unlocked(lk, true);
  }
  if (io_fault_) return false;
  struct GdsReq {
    int qf;
    uint64_t file_off;
    void* dev_base;
    uint64_t dev_off;
    uint32_t len;
  };
  std::vector<GdsReq> reqs;
  reqs.reserve(jobs.size() * 3);
  uint64_t total_bytes = 0;
  for (const auto& [item, vram_dst] : jobs) {
    const size_t l = item / static_cast<size_t>(E_), e = item % static_cast<size_t>(E_);
    const ExpertSource& s = src_[l];
    void* dev_base = reinterpret_cast<void*>(static_cast<uintptr_t>(vram_dst));
    const uint64_t off_g = s.off_gate + e * s.slab_gu;
    const uint64_t off_u = s.off_up + e * s.slab_gu;
    const uint64_t off_d = s.off_down + e * s.slab_down;
    const int fg = qfile_[static_cast<size_t>(s.slab_file(0))];
    const int fu = qfile_[static_cast<size_t>(s.slab_file(1))];
    const int fd = qfile_[static_cast<size_t>(s.slab_file(2))];
    const uint64_t tb = blob(static_cast<int>(l));
    total_bytes += tb;
    if (fg == fu && fu == fd && off_u == off_g + s.slab_gu && off_d == off_u + s.slab_gu) {
      reqs.push_back({fg, off_g, dev_base, 0, static_cast<uint32_t>(tb)});
    } else {
      reqs.push_back({fg, off_g, dev_base, 0, static_cast<uint32_t>(s.slab_gu)});
      reqs.push_back({fu, off_u, dev_base, s.slab_gu, static_cast<uint32_t>(s.slab_gu)});
      reqs.push_back({fd, off_d, dev_base, 2 * s.slab_gu, static_cast<uint32_t>(s.slab_down)});
    }
  }
  size_t issued = 0, completed = 0;
  bool all_ok = true;
  std::vector<SsdDone> done;
  struct GdsDrainGuard {
    SsdQueue* q;
    size_t& issued;
    size_t& completed;
    ~GdsDrainGuard() {
      std::vector<SsdDone> tmp;
      while (completed < issued && (q->in_flight() > 0 || q->queued() > 0)) {
        tmp.clear();
        try {
          const int n = q->poll(tmp, q->in_flight() > 0);
          completed += tmp.size();
          if (n <= 0 && q->in_flight() == 0 && q->queued() == 0) break;
        } catch (...) {
          break;
        }
      }
    }
  } drain_guard{q_.get(), issued, completed};
  while (completed < reqs.size()) {
    while (issued < reqs.size() && q_->in_flight() + static_cast<int>(q_->queued()) < q_->depth()) {
      const GdsReq& gr = reqs[issued];
      SsdRead r;
      r.file = gr.qf;
      r.off = gr.file_off;
      r.len = gr.len;
      r.dst = nullptr;
      r.tag = static_cast<uint64_t>(issued);
      r.grade = 0;
      r.gds_dev_base = gr.dev_base;
      r.gds_dev_off = gr.dev_off;
      q_->submit(r);
      ++issued;
    }
    done.clear();
    q_->poll(done, q_->in_flight() > 0);
    for (const auto& d : done) {
      ++completed;
      if (d.tag >= reqs.size() || d.res != static_cast<int64_t>(reqs[static_cast<size_t>(d.tag)].len)) all_ok = false;
    }
  }
  if (all_ok) {
    st_.gds_reads += reqs.size();
    st_.gds_bytes += total_bytes;
  }
  return all_ok;
}

void ExpertTier::warm(const std::vector<std::pair<size_t, double>>& iv) {
  std::lock_guard<std::mutex> g(mu_);
  if (!pool_materialized_) fail("tier: warm before expert pool materialization");
  if (closing_) fail("tier: warm after closing");
  std::vector<std::pair<size_t, double>> v = iv;
  std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
    const double av = std::isfinite(a.second) ? a.second : -std::numeric_limits<double>::infinity();
    const double bv = std::isfinite(b.second) ? b.second : -std::numeric_limits<double>::infinity();
    return av > bv;
  });
  for (const auto& [i, val] : v) {
    if (cfg_.static_ram && !filling_) break;
    if (i >= items() || mk_->placed(i) || pending_.count(i)) continue;
    const int l = static_cast<int>(i / static_cast<size_t>(E_));
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    mem::Bid b;
    b.item = {mem::ItemKind::Expert, l, static_cast<int32_t>(i % static_cast<size_t>(E_))};
    b.bytes = cls_stride_[static_cast<size_t>(c)];
    b.value = val;
    // background bids never use the free reserve the demand path needs (they evict a cheaper resident instead)
    l2_protect_ = i;
    const bool ok_bid = mk_->bid_keep(b, cfg_.min_reserve);
    l2_protect_ = static_cast<size_t>(-1);
    if (!ok_bid) continue;
    mk_->moving(b.item);
    const int s = mk_->slot_of(i);
    issue(i, slot_host(c, s), slot_dev(c, s), 2, true, -1, {});
  }
}

// ---- service thread ---------------------------------------------------------------------------------------------------
void ExpertTier::warm_prior(const std::function<bool(size_t)>& in_vram) {
  std::vector<std::pair<size_t, double>> v;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (!pool_materialized_) fail("tier: warm_prior before expert pool materialization");
    for (size_t i = 0; i < items(); ++i)
      if (!(in_vram && in_vram(i))) v.push_back({i, value_of(i, false, 1.0)});
    warming_ = true;
    warm_done_s_ = -1;
  }
  warm(v);
}

void ExpertTier::prefill_routing(int layer, const uint32_t* counts, int conv) {
  std::vector<std::pair<size_t, double>> v;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (!pool_materialized_) fail("tier: prefill routing before expert pool materialization");
    for (int e = 0; e < E_; ++e) {
      if (!counts[e]) continue;
      const size_t i = static_cast<size_t>(layer) * static_cast<size_t>(E_) + static_cast<size_t>(e);
      use_.use(i, conv);
      if (!mk_->placed(i)) v.push_back({i, value_of(i, false, 1.0)});
    }
  }
  warm(v);
}

void ExpertTier::start() {
  if (!pool_materialized_) fail("tier: start before expert pool materialization");
  if (closing_) fail("tier: start after closing");
  if (svc_.joinable()) return;
  t_start_ = static_cast<double>(platform::now_ns()) * 1e-9;
  stop_.store(false);
  svc_ = std::thread([this] { service_loop(); });
}

void ExpertTier::stop() {
  if (ever_window_ && !joined_drained_) fail("tier: stop is not drain; use begin_close/try_join_drained with owner quiescence");
  stop_.store(true);
  if (svc_.joinable()) svc_.join();
  if (!cfg_.stats_out.empty() && !stats_saved_) save_popularity(cfg_.stats_out), stats_saved_ = true;
}

void ExpertTier::bind_drain_source(TierDrainBinding binding) {
  std::lock_guard<std::mutex> g(mu_);
  if (svc_.joinable() || ever_window_ || drain_.owner || closing_) fail("tier: drain source must bind once before start");
  if (!binding.engine || !binding.owner_generation || binding.global_layer_begin < 0 || !binding.owner ||
      binding.owner.get() != binding.cpu.context || !binding.cpu.capture || !binding.cpu.poll ||
      binding.source.context != binding.cpu.context || !binding.source.publish ||
      !binding.source.readers_done || !binding.source.quiescent) fail("tier: incomplete drain owner binding");
  drain_ = std::move(binding);
}

void ExpertTier::begin_close() {
  std::lock_guard<std::mutex> g(mu_);
  closing_ = true;  // do NOT stop service: GPU gate may still be waiting for ACK
}

void ExpertTier::release_retired_transient_locked(const Pending& p) noexcept {
  if (p.caller || p.resident || p.transient < 0) return;
  const size_t l = p.item / static_cast<size_t>(E_);
  if (l >= cls_of_layer_.size()) return;
  auto& slots = tr_[static_cast<size_t>(cls_of_layer_[l])];
  if (static_cast<size_t>(p.transient) >= slots.size()) return;
  Transient& tx = slots[static_cast<size_t>(p.transient)];
  if (tx.generation == p.slot_generation) {
    tx.io_busy = false;
    if (!exec::valid_source_publication(tx.publication)) {
      tx.item = -1;
      tx.token_bound = false;
    }
  }
}

void ExpertTier::retire_window_demands_locked() {
  std::vector<size_t> erase_items;
  for (auto& [item, p] : pending_) {
    if (p.caller) continue;
    for (uint32_t seq : p.acks) clear_of_.erase(seq);
    p.acks.clear();
    if (!p.resident && p.transient >= 0) {
      p.retired_transient = true;
      p.retired_demand = true;
      auto strip_q = [&](std::deque<Part>& dq) {
        for (auto it = dq.begin(); it != dq.end();) {
          if (it->item == item && it->read_id == p.read_id) {
            it = dq.erase(it);
            if (p.parts_left > 0) --p.parts_left;
          } else {
            ++it;
          }
        }
      };
      strip_q(parts_queue0_);
      strip_q(parts_queue_pf_);
      strip_q(parts_queue_bg_);
      for (auto it = l2_queue_.begin(); it != l2_queue_.end();) {
        if (*it == item) {
          it = l2_queue_.erase(it);
          if (p.parts_left > 0) --p.parts_left;
        } else {
          ++it;
        }
      }
      if (p.parts_left == 0) {
        release_retired_transient_locked(p);
      } else {
        const uint64_t rid = p.read_id;
        retired_pending_.emplace(rid, std::move(p));
      }
      erase_items.push_back(item);
    } else if (p.grade == 0 || p.retired_demand) {
      p.grade = 2;
      p.retired_demand = true;
      for (auto it = parts_queue0_.begin(); it != parts_queue0_.end();) {
        if (it->item == item && it->read_id == p.read_id) {
          parts_queue_bg_.push_back(*it);
          it = parts_queue0_.erase(it);
        } else {
          ++it;
        }
      }
    }
  }
  for (size_t item : erase_items) pending_.erase(item);
}

void ExpertTier::reject_pending_acks() {
  for (auto& [i, p] : pending_) {
    (void)i;
    for (uint32_t seq : p.acks) ack(seq, 0, -1, kAckError);
    st_.demand_errors += p.acks.size();
    p.acks.clear();
  }
}

TierDrainSnapshot ExpertTier::drain_snapshot_locked() const {
  TierDrainSnapshot s;
  s.queued_parts = parts_queue0_.size() + parts_queue_pf_.size() + parts_queue_bg_.size() + l2_queue_.size();
  s.queued_io = q_->queued();
  s.pending_reads = pending_.size() + retired_pending_.size();
  s.inflight_io = static_cast<uint64_t>(q_->in_flight()) + inflight_transforms_;
  for (const auto& [i, p] : pending_) { (void)i; s.pending_acks += p.acks.size(); }
  s.callbacks = callbacks_;
  s.stale_clear_entries = clear_of_.size();
  s.pending_writebacks = wb_.size();
  s.blocked_reuse = blocked_reuse_;
  s.epoch = cur_epoch_;
  s.gate_head = ld_acquire(&gate_->w.head);
  s.gate_seen = seen_seq_;
  s.closing = closing_;
  s.joined = joined_drained_;
  s.io_fault = io_fault_ || window_io_fault_ || batch_io_fault_;
  s.service_stalled = service_fault_;
  return s;
}

TierDrainSnapshot ExpertTier::drain_snapshot() const {
  std::lock_guard<std::mutex> g(mu_);
  return drain_snapshot_locked();
}

bool ExpertTier::try_join_drained(uint32_t epoch, uint32_t final_gate_head) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (joined_drained_) return epoch == cur_epoch_ && final_gate_head == seen_seq_;
    if (!closing_ || epoch != cur_epoch_ || service_fault_) return false;
    const auto s = drain_snapshot_locked();
    if (!s.io_empty() || s.gate_head != final_gate_head) return false;
    if (ever_window_ && (!drain_.owner || !drain_.source.quiescent(drain_.source.context, epoch))) return false;
    stop_.store(true, std::memory_order_release);
  }
  // Only the serialized owner calls close/join; never wait with the IO mutex held.
  if (svc_.joinable()) svc_.join();
  {
    std::lock_guard<std::mutex> g(mu_);
    joined_drained_ = true;
  }
  if (!cfg_.stats_out.empty() && !stats_saved_) save_popularity(cfg_.stats_out), stats_saved_ = true;
  return true;
}

void ExpertTier::save_popularity(const std::filesystem::path& p) const {
  std::lock_guard<std::mutex> g(mu_);
  std::ofstream f(p);
  if (!f) return;
  f << "# S5 tier statistics: P(used in a window) x 1e6 per expert (conversation-weighted ARC estimate), windows " << st_.windows << "\n";
  for (size_t i = 0; i < items(); ++i) {
    const double v = use_.p_use(i);
    if (v > 0)
      f << (cfg_.global_layer_begin + static_cast<int>(i / static_cast<size_t>(E_))) << ' '
        << (i % static_cast<size_t>(E_)) << ' ' << static_cast<long long>(v * 1e6 + 0.5) << "\n";
  }
}

void ExpertTier::service_loop() {
  if (cfg_.service_cpu >= 0) {
    platform::LogicalCpu c;
    c.id = cfg_.service_cpu;
    platform::pin_current_thread(c);
  }
  int idle = 0;
  bool has_inflight = false;
  while (!stop_.load(std::memory_order_acquire)) {
    bool work = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      try {
        work |= serve_gate(lk);
        work |= serve_pf();
        if (!service_fault_ && !caller_reading_) {
          work |= pump_unlocked(lk, false);
        }
      } catch (...) {
        if (!lk.owns_lock()) lk.lock();
        io_fault_ = service_fault_ = true;
        reject_pending_acks();  // responses continue, but unproved IO stays owned
      }
      has_inflight = q_->in_flight() > 0 || inflight_transforms_ > 0;
      if (warming_) {
        bool bg_left = !parts_queue_bg_.empty();
        for (const auto& [i, p] : pending_) { (void)i; bg_left |= p.grade != 0; }
        if (!bg_left) warming_ = false, warm_done_s_ = static_cast<double>(platform::now_ns()) * 1e-9 - t_start_;
      }
    }
    if (work) {
      idle = 0;
      continue;
    }
    // a window may post a demand any moment: spin while one runs or reads are in flight, nap otherwise
    if (running_.load(std::memory_order_acquire) || has_inflight) {
      if (++idle < 4096) {
        VX_PAUSE();
        continue;
      }
      std::this_thread::yield();
      continue;
    }
    if (cfg_.idle_relayout && !cfg_.static_ram) {
      std::lock_guard<std::mutex> g(mu_);
      // here no window runs and no read is in flight: one more chunk while the idle lasts
      if (!closing_ && !service_fault_ && !caller_reading_ && !relaid_ && !in_window_ && last_end_ns_ &&
          !running_.load(std::memory_order_acquire) &&
          static_cast<double>(platform::now_ns() - last_end_ns_) * 1e-6 > cfg_.idle_ms) {
        if (relayout() == 0) relaid_ = true;
        continue;
      }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

int ExpertTier::relayout() {
  // values are those of the last after_window (conversation-weighted P(used) x SSD time): the best items outside RAM
  // bid against the cheapest residents; bid_keep leaves the demand reserve free. One chunk: idle_chunk_ms of SSD time
  std::vector<std::pair<double, size_t>> cand;
  for (size_t i = 0; i < items(); ++i)
    if (!mk_->placed(i) && !pending_.count(i) && mk_->value(i) > 0) cand.push_back({mk_->per_byte(i), i});
  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  const double budget = std::max(1.0, ssd_gbs_unlocked() * 1e9 * cfg_.idle_chunk_ms * 1e-3);
  double issued = 0;
  int bids = 0;
  std::vector<uint8_t> class_exhausted(cls_slots_.size(), 0);
  size_t exhausted_classes = 0;
  for (const auto& [pb, i] : cand) {
    if (issued >= budget || exhausted_classes >= class_exhausted.size()) break;
    const int l = static_cast<int>(i / static_cast<size_t>(E_));
    const int c = cls_of_layer_[static_cast<size_t>(l)];
    if (class_exhausted[static_cast<size_t>(c)]) continue;
    mem::Bid b;
    b.item = {mem::ItemKind::Expert, l, static_cast<int32_t>(i % static_cast<size_t>(E_))};
    b.bytes = cls_stride_[static_cast<size_t>(c)];
    b.value = mk_->value(i);
    l2_protect_ = i;
    const bool won = mk_->bid_keep(b, cfg_.min_reserve);
    l2_protect_ = SIZE_MAX;
    if (!won) {
      // cand is sorted by per_byte descending: once a candidate in class c fails bid_keep, no later candidate of class c can win.
      class_exhausted[static_cast<size_t>(c)] = 1;
      ++exhausted_classes;
      continue;
    }
    mk_->moving(b.item);
    const int s = mk_->slot_of(i);
    issue(i, slot_host(c, s), slot_dev(c, s), 3, true, -1, {});
    ++st_.relayout_bids;
    ++bids;
    issued += static_cast<double>(b.bytes);
  }
  if (bids) ++st_.relayouts;
  return bids;
}

// ---- window protocol --------------------------------------------------------------------------------------------------
void ExpertTier::prepare_window(uint32_t epoch, const std::vector<uint8_t>* /*core*/, uint32_t /*core_epoch*/) {
  std::lock_guard<std::mutex> g(mu_);
  if (!pool_materialized_) fail("tier: window before expert pool materialization");
  if (closing_ || io_fault_ || service_fault_ || in_window_ || !drain_.owner || (ever_window_ && epoch <= cur_epoch_))
    fail("tier: window requires a bound drain owner and retired previous epoch; epoch wrap/reuse is refused");
  window_io_fault_ = false;
  cur_epoch_ = epoch;
  ever_window_ = true;
  in_window_ = true;  // no re-layout until after_window: a drop now would leave a stale device entry for this window
  // background landings become visible
  for (const size_t i : landed_)
    if (mk_->resident(i) && !dev_mirror_[i]) {
      const int c = cls_of_layer_[i / static_cast<size_t>(E_)];
      dev_mirror_[i] = slot_dev(c, mk_->slot_of(i));
      patch_idx_.push_back(static_cast<uint32_t>(i));
      ++st_.published;
    }
  landed_.clear();
  // the free reserve for this window's demand reads
  std::vector<int> want(cls_slots_.size());
  for (size_t c = 0; c < want.size(); ++c) {
    const double dem_d = (std::isfinite(cfg_.reserve_margin) && std::isfinite(peak_demand_[c]))
                             ? std::clamp(std::ceil(cfg_.reserve_margin * peak_demand_[c]), 0.0, static_cast<double>(cls_slots_[c]))
                             : 0.0;
    const int64_t raw_demand = std::max<int64_t>(std::max(0, cfg_.min_reserve), static_cast<int64_t>(dem_d));
    const int64_t demand = n_tr_ >= 80
                               ? std::min<int64_t>(raw_demand, std::max<int64_t>(std::max(0, cfg_.min_reserve), cls_slots_[c] / 32))
                               : raw_demand;
    // s3:ssd_pf: reserve additional free slots above the demand reserve for prefetches; a prefetch may claim a slot
    // as long as free slots remain above the demand floor (pf_floor_)
    if (pf_) pf_floor_[c] = static_cast<int>(std::clamp<int64_t>(demand, 0, cls_slots_[c]));
    const double pf_peak_d = std::isfinite(peak_pf_[c])
                                 ? std::clamp(std::ceil(peak_pf_[c]), 0.0, static_cast<double>(cls_slots_[c]))
                                 : 0.0;
    const int64_t pf_extra = pf_ ? (static_cast<int64_t>(std::max(0, cfg_.pf_keep)) + static_cast<int64_t>(pf_peak_d)) : 0;
    want[c] = static_cast<int>(std::clamp<int64_t>(demand + pf_extra, 0, cls_slots_[c]));
  }
  if (!cfg_.static_ram) mk_->make_free(want, nullptr);
  // device table patches (between windows: no kernel reads the table)
  if (ops_.h2d && dev_tab_ && !patch_idx_.empty()) {
    std::sort(patch_idx_.begin(), patch_idx_.end());
    patch_idx_.erase(std::unique(patch_idx_.begin(), patch_idx_.end()), patch_idx_.end());
    if (patch_idx_.size() > 256) {
      ops_.h2d(dev_tab_, dev_mirror_.data(), dev_mirror_.size() * sizeof(uint64_t));
    } else {
      for (size_t k = 0; k < patch_idx_.size();) {  // contiguous runs
        size_t j = k;
        while (j + 1 < patch_idx_.size() && patch_idx_[j + 1] == patch_idx_[j] + 1) ++j;
        ops_.h2d(dev_tab_ + patch_idx_[k] * sizeof(uint64_t), dev_mirror_.data() + patch_idx_[k], (j - k + 1) * sizeof(uint64_t));
        k = j + 1;
      }
    }
  }
  patch_idx_.clear();
}

void ExpertTier::start_window(const std::function<bool(size_t)>& in_vram) {
  std::lock_guard<std::mutex> g(mu_);
  if (closing_ || !in_window_) fail("tier: start_window without open owner window");
  // SSD-only bitmap for this window (gate + Q2): items absent from both dev_mirror_ and VRAM. A background read that
  // completed after prepare_window is resident in host memory but not yet published in dev_tab_, so it must remain marked
  // SSD-only here to ensure the gate requests and publishes its device pointer before any kernel reads dev_tab_.
  const size_t words = static_cast<size_t>(NL_) * (E_ / 32);
  std::vector<uint32_t> bits(words, 0);
  for (size_t i = 0; i < items(); ++i)
    if (!dev_mirror_[i] && !(in_vram && in_vram(i)) && !(l2_arena_.base() && i < l2_slot_.size() && l2_slot_[i] >= 0))
      bits[i / 32] |= 1u << (i % 32);
  if (ops_.h2d && dev_bits_) ops_.h2d(dev_bits_, bits.data(), words * sizeof(uint32_t));
  std::fill(demand_now_.begin(), demand_now_.end(), 0);
  std::fill(pf_now_.begin(), pf_now_.end(), 0);
  ssd_read_us_ = 0;
  st_release(&gate_->w.err, 0u);
  gate_->w.wait_ns = 0;
  gate_->w.n_wait = 0;
  gate_->w.n_elided = 0;
  gate_->w.n_r7only = 0;
  gate_->w.n_live = 0;
  gate_->w.n_live_cells = 0;
  running_.store(true, std::memory_order_release);
}

void ExpertTier::abort_window() noexcept {
  std::lock_guard<std::mutex> g(mu_);
  running_.store(false, std::memory_order_release);
  in_window_ = false;
  window_io_fault_ = false;
  retire_window_demands_locked();
  for (auto& v : tr_)
    for (Transient& t : v)
      if (t.item >= 0 && !t.io_busy && !pending_.count(static_cast<size_t>(t.item)) &&
          (!exec::valid_source_publication(t.publication) || transient_drained(t))) {
        const size_t i = static_cast<size_t>(t.item);
        if (exec::valid_source_publication(t.publication)) {
          host_tab_[i].store(nullptr, std::memory_order_release);
          dev_mirror_[i] = 0;
          patch_idx_.push_back(static_cast<uint32_t>(i));
        }
        t.item = -1;
        t.publication = {};
        t.token = {};
        t.token_bound = false;
      }
  if (gate_) gate_->w.err = 0;
}

void ExpertTier::after_window(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                              const std::function<bool(size_t)>& in_vram, double leave) {
  after_window_impl(epoch, used_bits, conv_rows, in_vram, [leave](size_t) { return leave; }, false);
}

void ExpertTier::after_window(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                              const std::function<bool(size_t)>& in_vram, const std::function<double(size_t)>& leave_of) {
  after_window_impl(epoch, used_bits, conv_rows, in_vram, leave_of, true);
}

void ExpertTier::after_window_impl(uint32_t epoch, const uint32_t* used_bits, const std::vector<std::pair<int, double>>& conv_rows,
                                   const std::function<bool(size_t)>& in_vram, const std::function<double(size_t)>& leave_of,
                                   bool excl) {
  std::lock_guard<std::mutex> g(mu_);
  if (closing_ || !in_window_ || epoch != cur_epoch_ ||
      !drain_.source.quiescent(drain_.source.context, epoch)) fail("tier: after_window before matching owner drain");
  bool transient_undrained = false;
  for (auto& v : tr_)
    for (Transient& t : v)
      if (t.item >= 0) {
        if (t.epoch == epoch
                ? (t.io_busy || pending_.count(static_cast<size_t>(t.item)) ||
                   (exec::valid_source_publication(t.publication) && !transient_drained(t)))
                : (exec::valid_source_publication(t.publication) && !transient_drained(t))) {
          transient_undrained = true;
        }
      }
  running_.store(false, std::memory_order_release);
  in_window_ = false;
  window_io_fault_ = false;
  retire_window_demands_locked();
  ++st_.windows;
  mk_->set_tick(static_cast<uint32_t>(st_.windows));  // s3:tier_guard ages
  // Drained transients leave the tables; any still-pending transient stays quarantined in its slot.
  for (auto& v : tr_)
    for (Transient& t : v)
      if (t.item >= 0 && !t.io_busy && !pending_.count(static_cast<size_t>(t.item)) &&
          (!exec::valid_source_publication(t.publication) || transient_drained(t))) {
        const size_t i = static_cast<size_t>(t.item);
        if (exec::valid_source_publication(t.publication)) {
          host_tab_[i].store(nullptr, std::memory_order_release);
          dev_mirror_[i] = 0;
          patch_idx_.push_back(static_cast<uint32_t>(i));
        }
        t.item = -1;
        t.publication = {};
        t.token = {};
        t.token_bound = false;
      }
  if (transient_undrained) {
    fail_resource(-1, "tier: after_window before transient source drain (SSD demand read still pending after gate timeout)");
  }
  // uses: per conversation from the gate's bits, else the window's bits for every conversation of the window.
  // Conversations absent from conv_rows (e.g. round-robin / alternating-lane windows) keep their UseModel state
  // until explicit end_conversation(conv) on request close; entries with rows <= 0 are non-participating holds.
  const size_t words = static_cast<size_t>(NL_) * (E_ / 32);
  const std::vector<std::pair<int, double>> fallback_conv{{0, 1.0}};
  const auto& active_convs = (conv_rows.empty() && used_bits) ? fallback_conv : conv_rows;
  bool per_conv = false;
  if (ops_.d2h && dev_conv_ && !conv_rows.empty()) {
    for (const auto& [conv, rows] : conv_rows) {
      if (!std::isfinite(rows) || rows <= 0.0 || conv < 0 || conv >= kMaxConv) continue;
      auto& h = conv_bits_host_[static_cast<size_t>(conv)];
      h.assign(words, 0);
      ops_.d2h(h.data(), dev_conv_ + static_cast<uint64_t>(conv) * words * sizeof(uint32_t), words * sizeof(uint32_t));
      for (size_t w = 0; w < words; ++w) per_conv |= h[w] != 0;
    }
  }
  for (const auto& [conv, rows] : active_convs) {
    if (!std::isfinite(rows) || rows <= 0.0) continue;
    use_.activity(conv, rows);
    const uint32_t* b = per_conv && conv >= 0 && conv < kMaxConv ? conv_bits_host_[static_cast<size_t>(conv)].data() : used_bits;
    if (!b) continue;
    for (size_t w = 0; w < words; ++w)
      for (uint32_t m = b[w]; m; m &= m - 1) use_.use(w * 32 + static_cast<size_t>(std::countr_zero(m)), conv);
  }
  if (per_conv && ops_.h2d) {  // zero the bits the gate set
    std::vector<uint32_t> z(words, 0);
    for (const auto& [conv, rows] : conv_rows)
      if (std::isfinite(rows) && rows > 0.0 && conv >= 0 && conv < kMaxConv)
        ops_.h2d(dev_conv_ + static_cast<uint64_t>(conv) * words * sizeof(uint32_t), z.data(), words * sizeof(uint32_t));
  }
  use_.begin_window();
  // exposure: ratio of gate ACK wait time to demand-read service time (critical-path fraction of SSD I/O)
  const double wait_us = static_cast<double>(ld_acquire(&gate_->w.wait_ns)) * 1e-3;
  st_.gate_wait_us += wait_us;
  st_.gate_layers += ld_acquire(&gate_->w.n_wait);
  st_.gate_elided += ld_acquire(&gate_->w.n_elided);
  st_.r7only += ld_acquire(&gate_->w.n_r7only);
  st_.q2_live += ld_acquire(&gate_->w.n_live);
  st_.q2_live_cells += ld_acquire(&gate_->w.n_live_cells);
  if (ssd_read_us_ > 100) exposure_ += 0.1 * (std::clamp(wait_us / ssd_read_us_, 0.0, 1.0) - exposure_);
  // peaks of demand per window and class (the reserve follows them)
  for (size_t c = 0; c < peak_demand_.size(); ++c)
    peak_demand_[c] = std::max(static_cast<double>(demand_now_[c]), peak_demand_[c] * 0.97);
  if (pf_) {  // s3:ssd_pf: the reserve's room for prefetch reads; picks of this window nobody asked for
    for (size_t c = 0; c < peak_pf_.size(); ++c) peak_pf_[c] = std::max(static_cast<double>(pf_now_[c]), peak_pf_[c] * 0.97);
    for (auto it = pf_items_.begin(); it != pf_items_.end();)
      if (it->second == epoch) ++st_.pf_wasted, it = pf_items_.erase(it);
      else ++it;
  }
  // values (RAM: P(used) x P(not in VRAM) x SSD time x exposure). s3:excl: P(leaves VRAM) per expert; an expert in VRAM
  // without a RAM copy is no SSD read candidate (it returns by write-back of its VRAM copy)
  uint64_t dup = 0;  // byte split diagnostic: RAM slots holding a copy of an expert that is in VRAM
  for (int l = 0; l < NL_; ++l) {
    const double layer_ssd_exp = ssd_us_unlocked(l) * exposure_;
    const uint64_t stride = cls_stride_[static_cast<size_t>(cls_of_layer_[static_cast<size_t>(l)])];
    const size_t base = static_cast<size_t>(l) * static_cast<size_t>(E_);
    for (int e = 0; e < E_; ++e) {
      const size_t i = base + static_cast<size_t>(e);
      mk_->set_last_use(i, use_.last_use_window(i));
      const bool v = in_vram && in_vram(i);
      if (v && mk_->placed(i)) dup += stride;
      if (excl && v && !mk_->placed(i)) {
        mk_->set_value(i, 0.0);
        continue;
      }
      const double lv = v ? std::clamp(leave_of(i), 0.0, 1.0) : 1.0;
      mk_->set_value(i, use_.p_use(i) * lv * layer_ssd_exp);
    }
  }
  st_.dup_gb_sum += static_cast<double>(dup) / 1e9;
  if (log_) log_window(epoch, wait_us);
  last_end_ns_ = platform::now_ns();
  relaid_ = false;
}

// ---- s3:tier_log (diagnostic): packed little-endian records, layout in TierConfig::log --------------------------------
namespace {
template <class T> void put(std::vector<uint8_t>& b, T v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + sizeof(T));
}
}  // namespace

void ExpertTier::log_read(const Pending& p, uint8_t kind, uint64_t bytes) {
  put(log_rd_, static_cast<uint16_t>(p.item / static_cast<size_t>(E_)));
  put(log_rd_, static_cast<uint16_t>(p.item % static_cast<size_t>(E_)));
  put(log_rd_, kind);
  put(log_rd_, static_cast<uint8_t>((p.acks.empty() ? 0 : 1) | p.log_flags));
  put(log_rd_, p.t0);
  put(log_rd_, platform::now_ns());
  ++log_nrd_;
  (kind == 0 ? log_bd_ : log_bb_) += bytes;
}

void ExpertTier::log_evict(size_t item, uint8_t to) {
  put(log_ev_, static_cast<uint16_t>(item / static_cast<size_t>(E_)));
  put(log_ev_, static_cast<uint16_t>(item % static_cast<size_t>(E_)));
  put(log_ev_, to);
  put(log_ev_, static_cast<uint8_t>(0));
  ++log_nev_;
}

void ExpertTier::log_window(uint32_t epoch, double gate_wait_us) {
  uint64_t free_b = 0;
  for (size_t c = 0; c < cls_slots_.size(); ++c)
    free_b += static_cast<uint64_t>(mk_->free_slots(static_cast<int>(c))) * cls_stride_[c];
  std::vector<uint8_t> b;
  b.reserve(64 + log_rd_.size() + log_ev_.size());
  put(b, uint32_t{9}), put(b, epoch), put(b, log_nrd_), put(b, log_nev_);
  put(b, log_bd_), put(b, log_bb_);
  put(b, ssd_read_us_), put(b, gate_wait_us), put(b, static_cast<double>(free_b) / 1e9),
      put(b, static_cast<double>(planned_ram_bytes_) / 1e9);
  b.insert(b.end(), log_rd_.begin(), log_rd_.end());
  b.insert(b.end(), log_ev_.begin(), log_ev_.end());
  const size_t words = static_cast<size_t>(NL_) * (static_cast<size_t>(E_) / 32);
  std::vector<uint32_t> bits(words, 0);
  for (size_t i = 0; i < items(); ++i)
    if (mk_->resident(i)) bits[i / 32] |= 1u << (i % 32);
  put(b, uint32_t{10}), put(b, epoch);
  const auto* w = reinterpret_cast<const uint8_t*>(bits.data());
  b.insert(b.end(), w, w + words * sizeof(uint32_t));
  if (std::fwrite(b.data(), 1, b.size(), log_) != b.size()) fail("tier: tier_log write failed");
  log_rd_.clear(), log_ev_.clear();
  log_nrd_ = log_nev_ = 0;
  log_bd_ = log_bb_ = 0;
}

uint64_t ExpertTier::ssd_only_count() const {
  std::lock_guard<std::mutex> g(mu_);
  uint64_t n = 0;
  for (size_t i = 0; i < items(); ++i) n += dev_mirror_[i] == 0 && !mk_->resident(i) ? 1u : 0u;
  return n;
}

TierStats ExpertTier::stats() const {
  std::lock_guard<std::mutex> g(mu_);
  TierStats out = st_;
  if (q_) {
    out.meter_bytes = q_->meter().bytes();
    out.meter_busy_s = q_->meter().busy_s();
  }
  return out;
}

std::string ExpertTier::describe() const {
  std::string s = std::format("expert tier: RAM arena {:.2f} GB ({} touch {:.2f} s, register {:.2f} s), {} classes", static_cast<double>(arena_.bytes()) / 1e9,
                              arena_.registered() ? "pinned" : "unpinned", arena_.touch_s(), arena_.register_s(), cls_slots_.size());
  for (size_t c = 0; c < cls_slots_.size(); ++c)
    s += std::format(" [{:.3f} MB x {} + {} transient]", static_cast<double>(cls_stride_[c]) / 1e6, cls_slots_[c], n_tr_);
  if (l2_arena_.bytes() > 0)
    s += std::format("\n  L2 unpinned RAM arena {:.2f} GB ({} slots)", static_cast<double>(l2_arena_.bytes()) / 1e9,
                     std::accumulate(l2_cls_slots_.begin(), l2_cls_slots_.end(), 0));
  else if (planned_l2_bytes_ > 0)
    s += std::format("\n  L2 OS Standby List target {:.2f} GB ({} slots)", static_cast<double>(planned_l2_bytes_) / 1e9,
                     std::accumulate(l2_cls_slots_.begin(), l2_cls_slots_.end(), 0));
  s += std::format("\n  {}", q_->describe());
  if (!reg_note_.empty()) s += "\n  " + reg_note_ + " (the arena was planned for that)";
  if (shadow_file_ >= 0) s += std::format("\n  device emulation: reads go to {} ({:.1f} GB), bytes from the model's mapping", cfg_.shadow.string(),
                                         static_cast<double>(shadow_size_) / 1e9);
  return s;
}

std::string ExpertTier::status() const {
  std::lock_guard<std::mutex> g(mu_);
  return std::format(
      "tier: RAM {}/{} resident, rent {:.3g} us/B, alpha {:.2f}, SSD {:.3f} GB/s, exposure {:.2f}, demand {} ({:.1f} MB, {} transient, {} merged, {} errors), "
      "bg {} ({:.1f} MB), evictions {}, demand service {:.0f} us/read; per window: SSD wait {:.0f} us ({:.1f} layers), demand {:.2f} reads "
      "{:.2f} MB; fill {} ({:.2f} GB, {} from the page cache {:.2f} GB in {:.1f} s); SSD busy {:.1f} s, memcpy {:.1f} s; cold-start RAM fill {}; "
      "idle re-layouts {} ({} reads)",
      mk_->residents(), std::accumulate(cls_slots_.begin(), cls_slots_.end(), 0), mk_->rent(), use_.alpha(), q_->meter().service_gbs(), exposure_,
      st_.demand_reads, static_cast<double>(st_.demand_bytes) / 1e6, st_.demand_transient, st_.demand_merged, st_.demand_errors, st_.bg_reads,
      static_cast<double>(st_.bg_bytes) / 1e6, st_.evictions, st_.demand_reads ? st_.demand_service_us / static_cast<double>(st_.demand_reads) : 0.0,
      st_.windows ? st_.gate_wait_us / static_cast<double>(st_.windows) : 0.0,
      st_.windows ? static_cast<double>(st_.gate_layers) / static_cast<double>(st_.windows) : 0.0,
      st_.windows ? static_cast<double>(st_.demand_reads) / static_cast<double>(st_.windows) : 0.0,
      st_.windows ? static_cast<double>(st_.demand_bytes) / 1e6 / static_cast<double>(st_.windows) : 0.0, st_.fill_reads,
      static_cast<double>(st_.fill_bytes) / 1e9, st_.pc_reads, static_cast<double>(st_.pc_bytes) / 1e9, st_.pc_s, q_->meter().busy_s(),
      st_.memcpy_us * 1e-6,
      !cfg_.cold ? std::string("-") : warm_done_s_ >= 0 ? std::format("done {:.1f} s after start", warm_done_s_) : std::string("not done"),
      st_.relayouts, st_.relayout_bids) +
      std::format("; byte split: gate rank>=7-only candidates {} ({:.1f} % of demand reads), by distance to the last SSD read first {} / <=1 {} / "
                  "<=4 {} / <=16 {} / <=64 {} / >64 {} windows, RAM copies of VRAM experts {:.2f} GB on average",
                  st_.r7only, st_.demand_reads ? 100.0 * static_cast<double>(st_.r7only) / static_cast<double>(st_.demand_reads) : 0.0,
                  st_.reread[0], st_.reread[1], st_.reread[2], st_.reread[3], st_.reread[4], st_.reread[5],
                  st_.windows ? st_.dup_gb_sum / static_cast<double>(st_.windows) : 0.0) +
      std::format(", same-window re-reads {}, <=1-window re-reads after a transient / a resident copy {} / {}",
                  st_.reread_same, st_.reread_near[1], st_.reread_near[0]) +
      (cfg_.guard > 0 ? std::format("; admission guard (s3:tier_guard={}): {} boundary evictions had to take a guarded resident",
                                    cfg_.guard, mk_->stats().guard_fallback)
                      : std::string()) +
      (mk_->recency_pin() > 0
           ? std::format("; recency pin (VX_S5_RECENCY_PIN={}): {} held, {} deflected, {} fallback",
                         mk_->recency_pin(), mk_->stats().recency_pin_held, mk_->stats().recency_pin_deflected,
                         mk_->stats().recency_pin_fallback)
           : std::string()) +
      (st_.gate_elided ? std::format("; gate elision (s3:gate_elide): {} SSD reads not made ({:.2f} per window)", st_.gate_elided,
                                     st_.windows ? static_cast<double>(st_.gate_elided) / static_cast<double>(st_.windows) : 0.0)
                       : std::string()) +
      (st_.q2_live ? std::format("; Q2 live set (s3:q2_live): {} SSD reads not made ({:.2f} per window), {} cells skipped", st_.q2_live,
                                 st_.windows ? static_cast<double>(st_.q2_live) / static_cast<double>(st_.windows) : 0.0, st_.q2_live_cells)
                   : std::string()) +
      (st_.writebacks || st_.writeback_refused || !wb_.empty()
           ? std::format("; write-backs (s3:excl) {} ({:.1f} MB), refused {}, open {}", st_.writebacks,
                         static_cast<double>(st_.writeback_bytes) / 1e6, st_.writeback_refused, wb_.size())
           : std::string()) +
      (pf_ ? std::format("; SSD prefetch (s3:ssd_pf): requests {}, reads {} ({:.1f} MB), used {}, wasted {}, skipped {}, no room {}",
                         st_.pf_posted, st_.pf_reads, static_cast<double>(st_.pf_bytes) / 1e6, st_.pf_used, st_.pf_wasted,
                         st_.pf_skipped, st_.pf_noroom)
           : std::string()) +
      (l2_arena_.bytes() > 0 || planned_l2_bytes_ > 0
           ? std::format("; L2 host RAM (s3:tier_l2_gb): hits {}, saves {}, fills {}", st_.l2_hits, st_.l2_saves, st_.l2_fills)
           : std::string()) +
      (st_.coalesced_reads || st_.direct_slot_reads || st_.gds_reads
           ? std::format("; S5 IO fastpath: coalesced {} slabs, direct-slot {} reads, GDS {} reads ({:.1f} MB)",
                         st_.coalesced_reads, st_.direct_slot_reads, st_.gds_reads, static_cast<double>(st_.gds_bytes) / 1e6)
           : std::string()) +
      (mk_->s3_fifo_on()
           ? std::format("; S3-FIFO (VX_S3_FIFO): hits S {} / M {}, ghost {}, prom {}, evict S {} / M {}",
                         mk_->s3_fifo().stats().hits_small, mk_->s3_fifo().stats().hits_main,
                         mk_->s3_fifo().stats().ghost_hits, mk_->s3_fifo().stats().promotions_s_to_m,
                         mk_->s3_fifo().stats().evictions_small, mk_->s3_fifo().stats().evictions_main)
           : std::string());
}

}  // namespace vx::tier
