#pragma once
// Actual S3 owner for S1 exec/layer_drain.h ABI1. Only existing fin proves worker completion.
#include <atomic>
#include <stdexcept>
#include <mutex>
#include <vector>
#include "offload/layer_drain_shared.h"
#include "offload/shared.h"

namespace vx::offload {
class LayerDrainOwner {
 public:
  struct CloseBatch { uint32_t publication = 0, first = 0, end = 0; uint64_t generation = 0; };
  LayerDrainOwner(View v, LayerDrainRecord* records, int layers, exec::LayerDrainIdentity owner)
      : v_(v), records_(records), layers_(layers), owner_(owner) {
    if (!records || layers <= 0 || layers > 64 || !owner.engine || !owner.owner_generation || owner.lane != 0 || owner.global_layer < 0)
      throw std::invalid_argument("S3 layer drain: valid engine/owner, lane0 and global layer range required");
  }
  exec::LayerDrainSource source() { return {this, capture_fn, poll_fn}; }
  exec::LayerDrainIdentity identity() const { return owner_; }  // owner key available before the first GPU publication
  // Called once before the S5 service starts. Source callbacks share this actual
  // owner context with CPU drain; storage is retained by MoeStage's alias owner.
  void configure_sources(LayerSourceWindow* window, int experts, const std::vector<uint64_t>& bytes) {
    if (source_window_ || !window || experts <= 0 || bytes.size() != static_cast<size_t>(layers_))
      throw std::invalid_argument("S3 source endpoint: invalid or duplicate storage binding");
    for (const auto b : bytes) if (!b) throw std::invalid_argument("S3 source endpoint: empty expert blob");
    source_bytes_ = bytes;
    source_publications_.resize(static_cast<size_t>(layers_) * static_cast<size_t>(experts));
    source_experts_ = experts;
    source_window_ = window;
  }
  exec::LayerSourceEndpoint source_endpoint() {
    return source_window_ ? exec::LayerSourceEndpoint{this, source_publish_fn, source_readers_fn, source_quiescent_fn}
                          : exec::LayerSourceEndpoint{};
  }
  // Main owner only, before prepare/start_window can expose a new demand. S5
  // clears old transient pointers before this next-window publication.
  void open_sources(uint32_t epoch) {
    if (!source_window_) return;
    const uint64_t key = static_cast<uint64_t>(epoch) + 1;
    const uint64_t old = get(source_window_->opened_key);
    if (old && (key <= old || get(source_window_->host_closed_key) != old))
      throw std::logic_error("S3 source endpoint: preceding epoch is not quiescent");
    put(source_window_->host_closed_key, uint64_t{0});
    put(source_window_->opened_key, key);
  }
  void abort_unlaunched_sources() noexcept {
    if (!source_window_) return;
    const uint64_t key = get(source_window_->opened_key);
    if (!key || get(source_window_->host_closed_key) == key) return;
    put(source_window_->host_closed_key, key);
  }
  bool publish_source(const exec::LayerSourcePublication& p) {
    if (!source_window_ || !exec::valid_source_publication(p) ||
        p.engine != owner_.engine || p.owner_generation != owner_.owner_generation || p.lane != owner_.lane ||
        p.global_layer < owner_.global_layer || p.expert < 0 || p.expert >= source_experts_) return false;
    const int l = p.global_layer - owner_.global_layer;
    const uint64_t key = static_cast<uint64_t>(p.epoch) + 1;
    if (l >= layers_ || p.bytes != source_bytes_[static_cast<size_t>(l)] ||
        get(source_window_->opened_key) != key || get(source_window_->host_closed_key) != 0) return false;
    // S5 calls under its owner mutex. A concurrent caller fails closed without
    // blocking or reentering S5; no allocation occurs in a publication callback.
    std::unique_lock<std::mutex> lock(source_mu_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    const auto& r = records_[l];
    if (get(r.ready) == 1 && r.token.id.epoch == p.epoch && get(r.gpu_read_generation) != 0) return false;
    auto& saved = source_publications_[static_cast<size_t>(l) * static_cast<size_t>(source_experts_) + static_cast<size_t>(p.expert)];
    if (exec::valid_source_publication(saved)) {
      if (saved.epoch == p.epoch) return exec::same_source_publication(saved, p);
      if (saved.epoch > p.epoch || saved.slot_generation >= p.slot_generation) return false;
    }
    saved = p;  // S5 publishes host/device source pointers only after this returns true
    return true;
  }
  bool source_readers_done(const exec::LayerDrainToken& t, const exec::LayerSourcePublication& p) const {
    if (!source_window_ || !exec::valid_source_publication(p) || !owned(t.id) ||
        p.engine != t.id.engine || p.owner_generation != t.id.owner_generation || p.lane != t.id.lane ||
        p.epoch != t.id.epoch || p.global_layer != t.id.global_layer || p.expert < 0 || p.expert >= source_experts_) return false;
    const int l = p.global_layer - owner_.global_layer;
    if (l < 0 || l >= layers_ || get(source_window_->opened_key) != static_cast<uint64_t>(p.epoch) + 1) return false;
    std::unique_lock<std::mutex> lock(source_mu_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    const auto& saved = source_publications_[static_cast<size_t>(l) * static_cast<size_t>(source_experts_) + static_cast<size_t>(p.expert)];
    if (!exec::same_source_publication(saved, p)) return false;
    exec::LayerDrainToken actual;
    if (!capture(p.epoch, p.global_layer, actual) || !exec::same_identity(actual.id, t.id) ||
        actual.area != t.area || actual.expected_units != t.expected_units || !exec::cpu_drained(t, poll(t))) return false;
    // This marker is emitted after demand/in-place/fallback/assemble kernels and
    // an event edge from side readers, never from CPU fin or a timing timestamp.
    return get(records_[l].gpu_read_generation) == t.id.area_generation;
  }
  // Normal end / stopped-GPU close: no host-synthesized GPU completion. A missing
  // device end or layer marker leaves ownership live, even when CPU fin is done.
  bool close_sources_after_sync() {
    if (!source_window_) return true;
    const uint64_t key = get(source_window_->opened_key);
    if (!key || get(source_window_->host_closed_key) == key) return true;
    if (get(source_window_->gpu_done_key) != key) return false;
    const uint32_t epoch = static_cast<uint32_t>(key - 1);
    for (int l = 0; l < layers_; ++l) {
      exec::LayerDrainToken t;
      if (!capture(epoch, owner_.global_layer + l, t) || !exec::cpu_drained(t, poll(t)) ||
          get(records_[l].gpu_read_generation) != t.id.area_generation) return false;
    }
    put(source_window_->host_closed_key, key);
    return true;
  }
  bool source_quiescent(uint32_t epoch) const {
    if (!source_window_) return false;
    const uint64_t key = static_cast<uint64_t>(epoch) + 1;
    return get(source_window_->opened_key) == key && get(source_window_->gpu_done_key) == key &&
           get(source_window_->host_closed_key) == key;
  }
  // Cancellation/cleanup boundary only: caller has stopped GPU publishers and consumers, not CPU services.
  bool close_after_sync(const exec::LayerDrainToken& t) {
    exec::LayerDrainToken live;
    if (!capture(t.id.epoch, t.id.global_layer, live) || !exec::same_identity(t.id, live.id) ||
        t.area != live.area || t.expected_units != live.expected_units) return false;
    auto& r = records_[t.id.global_layer - owner_.global_layer];
    if (get(r.completed_generation) == t.id.area_generation) return exec::cpu_drained(t, poll(t));
    if (t.expected_units) {
      auto* h = v_.hdr(static_cast<int>(t.area));
      if (!matches(r, *h, static_cast<int>(t.area), t.id.publication)) return false;
      put(r.close_request, uint32_t{1});
      put(h->close_request, uint32_t{1});
    } else put(r.close_request, uint32_t{1});
    return true;
  }
  bool capture(uint32_t epoch, int32_t global_layer, exec::LayerDrainToken& out) const {
    if (global_layer < owner_.global_layer) return false;
    const int l = global_layer - owner_.global_layer;
    if (l < 0 || l >= layers_) return false;
    const auto& r = records_[l];
    if (get(r.ready) != 1) return false;
    const auto token = r.token;
    if (!owned(token.id) || token.id.epoch != epoch || token.id.global_layer != global_layer ||
        !exec::valid_identity(token.id) || token.area >= kAreas || token.expected_units > kMaxItems * kMaxChunks) return false;
    if (get(r.ready) != 1 || !exec::same_identity(r.token.id, token.id)) return false;
    out = token;
    return true;
  }
  exec::LayerDrainPoll poll(const exec::LayerDrainToken& t) const {
    using exec::DrainState;
    if (!exec::valid_identity(t.id) || !owned(t.id) || t.area >= kAreas || t.id.global_layer < owner_.global_layer) return {DrainState::Stale};
    const int l = t.id.global_layer - owner_.global_layer;
    if (l < 0 || l >= layers_) return {DrainState::Stale};
    const auto& r = records_[l];
    if (get(r.ready) != 1) return {DrainState::Missing};
    if (!exec::same_identity(t.id, r.token.id) || t.area != r.token.area || t.expected_units != r.token.expected_units)
      return {DrainState::Stale};
    if (get(r.fault) || get(r.publisher_fault)) return {DrainState::Failed};
    if (get(r.close_request) != 1) return {DrainState::Pending};
    if (t.expected_units == 0) return {DrainState::Complete, 0, 0, 0};  // explicit GPU CPU0 record, not a missing header
    // Cached proof survives reuse of the rotating area by a DIFFERENT layer.
    const auto receipt = [&]() -> exec::LayerDrainPoll {
      if (get(r.completed_generation) != t.id.area_generation) return {DrainState::Pending};
      exec::LayerDrainPoll p{DrainState::Complete, get(r.claimed), get(r.retired), get(r.finished)};
      if (!exec::cpu_drained(t, p)) p.state = DrainState::Failed;
      return p;
    };
    const auto cached = receipt();
    if (cached.state != DrainState::Pending) return cached;
    const auto stale_or_receipt = [&]() {
      const auto last = receipt();
      return last.state == DrainState::Pending ? exec::LayerDrainPoll{DrainState::Stale} : last;
    };
    const auto* h = v_.hdr(static_cast<int>(t.area));
    if (get(h->prog) != t.id.publication || h->area_generation != t.id.area_generation ||
        h->epoch != t.id.epoch || h->layer + owner_.global_layer != t.id.global_layer || h->n_units != t.expected_units)
      return stale_or_receipt();  // cache may have become visible between our first read and area reuse
    const uint64_t fin = get(*v_.fin(static_cast<int>(t.area)));
    if (static_cast<uint32_t>(fin >> 32) != t.id.publication) return stale_or_receipt();
    if (static_cast<uint32_t>(fin) > t.expected_units) return {DrainState::Failed};
    uint64_t claim = get(*v_.claim(static_cast<int>(t.area)));
    if (static_cast<uint32_t>(claim >> 32) == t.id.publication &&
        !(static_cast<uint32_t>(claim) & exec::kClaimClosed) &&
        static_cast<uint32_t>(fin) == t.expected_units &&
        (static_cast<uint32_t>(claim) & exec::kClaimCountMask) == t.expected_units) {
      CloseBatch batch;
      const_cast<LayerDrainOwner*>(this)->try_close(static_cast<int>(t.area), t.id.publication, batch);
      claim = get(*v_.claim(static_cast<int>(t.area)));
    }
    exec::LayerDrainPoll p{DrainState::Pending, get(r.claimed), get(r.retired), static_cast<uint32_t>(fin)};
    if (static_cast<uint32_t>(claim >> 32) == t.id.publication && (static_cast<uint32_t>(claim) & exec::kClaimClosed) &&
        p.finished == t.expected_units && p.claimed == (static_cast<uint32_t>(claim) & exec::kClaimCountMask) &&
        p.claimed <= t.expected_units && p.retired == t.expected_units - p.claimed) p.state = DrainState::Complete;
    if (p.state == DrainState::Pending) {
      const auto last = receipt();
      if (last.state != DrainState::Pending) return last;
    }
    return p;
  }
  // Called by CpuLane workers before taking more work. The winning host CAS alone retires [first,end).
  bool try_close(int area, uint32_t pub, CloseBatch& out) {
    AreaHdr* h = v_.hdr(area);
    if (get(h->prog) != pub || get(h->close_request) != 1) return false;
    std::atomic_ref<uint64_t> cl(*v_.claim(area));
    uint64_t c = cl.load(std::memory_order_acquire);
    for (;;) {
      if (static_cast<uint32_t>(c >> 32) != pub) return false;
      const uint32_t low = static_cast<uint32_t>(c);
      if (low & exec::kClaimClosed) return false;
      const uint64_t sealed = c | exec::kClaimClosed;
      if (cl.compare_exchange_weak(c, sealed, std::memory_order_acq_rel, std::memory_order_acquire)) {
        // Only the closer may inspect mutable shape or fault this publication.
        // Reuse cannot pass its claimed-count check until we publish r.claimed;
        // with low == 0, nonempty work still has to retire through the existing fin.
        const int l = h->layer;
        if (l < 0 || l >= layers_) return false;
        auto& r = records_[l];
        if (!matches(r, *h, area, pub) || get(r.close_request) != 1) return false;
        const uint64_t generation = h->area_generation;
        const uint32_t n = h->n_units;
        if (n > kMaxItems * kMaxChunks || h->n_chunks == 0 || h->n_chunks > static_cast<uint32_t>(v_.L.NC) ||
            h->n_items > kMaxItems || n != h->n_items * h->n_chunks) {
          fault(r, kDrainBadShape); return false;
        }
        if (low > n) { fault(r, kDrainOvercount); return false; }
        out = {pub, low, n, generation};
        put(r.claimed, low);  // no area access after this publication when every unit was already finished
        return true;
      }
    }
  }
  void retired_unit(int area, uint32_t pub, uint64_t generation) {
    auto* r = current(area, pub, generation);
    if (r) std::atomic_ref<uint32_t>(r->retired).fetch_add(1, std::memory_order_release);
  }
  void report_fault(int area, uint32_t pub, uint64_t generation, uint32_t code) {
    if (auto* r = current(area, pub, generation)) fault(*r, code);
  }
  // Host cache writer only while GPU publishers/consumers are stopped (after_sync).
  // During a window the GPU records the same existing-fin proof immediately before area reuse.
  bool cache_after_sync(const exec::LayerDrainToken& t) {
    const auto p = poll(t);
    if (!exec::cpu_drained(t, p)) return false;
    auto& r = records_[t.id.global_layer - owner_.global_layer];
    put(r.finished, p.finished);
    put(r.completed_generation, t.id.area_generation);
    return true;
  }
 private:
  template<class T> static T get(const T& v) { return std::atomic_ref<T>(const_cast<T&>(v)).load(std::memory_order_acquire); }
  template<class T> static void put(T& v, T x) { std::atomic_ref<T>(v).store(x, std::memory_order_release); }
  static void fault(LayerDrainRecord& r, uint32_t code) { std::atomic_ref<uint32_t>(r.fault).fetch_or(code, std::memory_order_release); }
  bool owned(const exec::LayerDrainIdentity& id) const {
    return id.engine == owner_.engine && id.owner_generation == owner_.owner_generation && id.lane == owner_.lane;
  }
  bool matches(const LayerDrainRecord& r, const AreaHdr& h, int area, uint32_t pub) const {
    return get(r.ready) == 1 && owned(r.token.id) && r.token.id.publication == pub &&
      r.token.id.epoch == h.epoch && r.token.id.global_layer == h.layer + owner_.global_layer &&
      r.token.id.area_generation == h.area_generation && r.token.area == static_cast<uint32_t>(area) &&
      r.token.expected_units == h.n_units;
  }
  LayerDrainRecord* current(int area, uint32_t pub, uint64_t generation) {
    const auto* h = v_.hdr(area);
    if (get(h->prog) != pub || h->area_generation != generation || h->layer < 0 || h->layer >= layers_) return nullptr;
    auto& r = records_[h->layer];
    return matches(r, *h, area, pub) ? &r : nullptr;
  }
  static bool capture_fn(void* p, uint32_t epoch, int32_t gl, exec::LayerDrainToken& out) { return static_cast<LayerDrainOwner*>(p)->capture(epoch, gl, out); }
  static exec::LayerDrainPoll poll_fn(void* p, const exec::LayerDrainToken& t) { return static_cast<LayerDrainOwner*>(p)->poll(t); }
  static bool source_publish_fn(void* p, const exec::LayerSourcePublication& x) { return static_cast<LayerDrainOwner*>(p)->publish_source(x); }
  static bool source_readers_fn(void* p, const exec::LayerDrainToken& t, const exec::LayerSourcePublication& x) { return static_cast<LayerDrainOwner*>(p)->source_readers_done(t, x); }
  static bool source_quiescent_fn(void* p, uint32_t epoch) { return static_cast<LayerDrainOwner*>(p)->source_quiescent(epoch); }
  LayerSourceWindow* source_window_ = nullptr;
  int source_experts_ = 0;
  std::vector<uint64_t> source_bytes_;
  std::vector<exec::LayerSourcePublication> source_publications_;
  mutable std::mutex source_mu_;
  View v_;
  LayerDrainRecord* records_ = nullptr;
  int layers_ = 0;
  exec::LayerDrainIdentity owner_;
};
}  // namespace vx::offload
