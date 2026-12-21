#pragma once
// Pure-C++20 host-testable policy & state-machine helpers for TP+EP cuBLAS prefill (v0.4.3).
// Zero CUDA headers required — included by both CUDA prefill/Mistral5 TUs and host CTest fixtures.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace vx::gpu {

constexpr size_t kTpCublasMaxWElemsRoomy = 64ULL << 20;  // 128 MiB FP16 max weight buffer (skips lm_head)
constexpr size_t kTpCublasMaxWElemsTight = 8ULL << 20;   //  16 MiB FP16 tight-VRAM cap (< 320 MiB free)

// Compute tight-VRAM prewarm retry target (<= 8M elems) when the full max_w_elems allocation fails
// or is rejected on !roomy ranks, so small quantized matrices (e.g. HC 320x10240) keep cuBLAS active.
inline size_t compute_tpep_prewarm_tight_w_elems(size_t max_w_elems, size_t max_small_w_elems) noexcept {
  const size_t full = std::min(max_w_elems, kTpCublasMaxWElemsRoomy);
  const size_t small = std::min(max_small_w_elems, kTpCublasMaxWElemsTight);
  if (small > 0 && small < full) return small;
  if (small == 0 && full > kTpCublasMaxWElemsTight) return kTpCublasMaxWElemsTight;
  return 0;
}

// Exact single-source-of-truth MoE expert padding alignment shared between Prefiller::Impl::alloc_workspace()
// and pf_executor() est_tpep_ws() VRAM budgeting.
inline int compute_tpep_moe_pad_align(bool ep_local_ok, int n_ep_local, int n_expert) noexcept {
  if (!ep_local_ok || n_ep_local <= 0 || n_expert <= 0) return 8;
  const size_t n_loc = static_cast<size_t>(n_ep_local);
  const size_t max_pad = 8u * static_cast<size_t>(n_expert);
  if (n_loc * 32u <= max_pad) return 32;
  if (n_loc * 16u <= max_pad) return 16;
  return 8;
}

// Model-aware cuBLAS VRAM headroom reservation for TP+EP chunk/sub auto-sizing.
// Accounts for D.ws (<= 32 MiB) + D.gemm_ws (<= 12 MiB) + D.w_f16 + D.x_hi[/x_lo] + FITQ/VTQ MoE
// S.w_f16 / S.w_dn_f16 so 32 GB GPUs at 64K context never oversubscribe VRAM, while tight 16 GB cards
// preserve multi-batch headroom without cliff-dropping chunk/sub.
inline size_t compute_tpep_cublas_headroom_bytes(size_t free_b, bool is_hybrid_suffix, bool hilo,
                                                 bool fitq_moe, int n_ep_local, int H, int ff,
                                                 size_t max_dense_w_elems) noexcept {
  constexpr size_t kMiB = 1ULL << 20;
  const size_t w_f16_b = std::clamp<size_t>(max_dense_w_elems * 2u, 16u * kMiB, 64u * kMiB);
  const size_t x_f16_b = hilo ? (64u * kMiB) : (32u * kMiB);
  const size_t dense_b = (32u * kMiB) + (12u * kMiB) + w_f16_b + x_f16_b + (32u * kMiB);

  size_t headroom = 0;
  if (is_hybrid_suffix) {
    headroom = std::max<size_t>(144u * kMiB, dense_b);
  } else if (!hilo && fitq_moe && n_ep_local > 0 && H > 0 && ff > 0) {
    const size_t full_gu_b = static_cast<size_t>(n_ep_local) * static_cast<size_t>(2 * ff) * static_cast<size_t>(H) * 2u;
    const size_t full_dn_b = static_cast<size_t>(n_ep_local) * static_cast<size_t>(H) * static_cast<size_t>(ff) * 2u;
    if (free_b >= full_gu_b + full_dn_b + (1536u * kMiB)) {
      headroom = dense_b + full_gu_b + full_dn_b + (64u * kMiB);
    } else if (free_b >= full_gu_b + (768u * kMiB)) {
      headroom = dense_b + full_gu_b + (64u * kMiB);
    } else {
      const size_t mb_gu = std::min<size_t>(full_gu_b / 4u, 160u * kMiB);
      headroom = std::max<size_t>(224u * kMiB, dense_b + mb_gu);
    }
  } else {
    headroom = (free_b >= (2200u * kMiB)) ? std::max<size_t>(360u * kMiB, dense_b)
                                          : std::max<size_t>(224u * kMiB, dense_b);
  }
  // Never reserve more than half of free VRAM so workspace sizing always keeps feasible chunk/sub headroom.
  if (free_b > (128u * kMiB)) {
    headroom = std::min<size_t>(headroom, free_b / 2u);
  }
  return headroom;
}

// Compute bounded w_cache prewarm slab size (leaving >= 1 GiB free headroom on roomy >= 14 GiB cards
// unless overridden via explicit margin_override_mb >= 128).
inline size_t compute_tpep_wcache_prealloc_bytes(size_t free_b, size_t total_b, size_t est_wcache_bytes,
                                                 size_t existing_cap_bytes,
                                                 int64_t margin_override_mb = -1) noexcept {
  constexpr size_t kMiB = 1ULL << 20;
  constexpr size_t kSlabAlign = 16u * kMiB;
  constexpr size_t kMaxTotalCache = 2048u * kMiB;  // 2 GiB hard cap protects 64K KV + DFlash2
  if (est_wcache_bytes == 0 || existing_cap_bytes >= kMaxTotalCache) return 0;
  const size_t default_margin = (total_b >= (14ULL << 30)) ? (1024u * kMiB) : (512u * kMiB);
  const size_t margin_b = (margin_override_mb > 0)
                              ? (static_cast<size_t>(std::max<int64_t>(128, margin_override_mb)) * kMiB)
                              : default_margin;
  if (free_b <= margin_b + kSlabAlign) return 0;
  const size_t avail_b = free_b - margin_b;
  const size_t want_total = std::min<size_t>(kMaxTotalCache, est_wcache_bytes + (4u * kMiB));
  if (existing_cap_bytes >= want_total) return 0;
  const size_t need_add = want_total - existing_cap_bytes;
  const size_t cap_add = std::min<size_t>(avail_b, kMaxTotalCache - existing_cap_bytes);
  const size_t raw = std::min<size_t>(need_add, cap_add);
  const size_t aligned = ((raw + kSlabAlign - 1u) / kSlabAlign) * kSlabAlign;
  return (aligned <= cap_add) ? aligned : (cap_add & ~(kSlabAlign - 1u));
}

// Thread-safe one-time loader gate (0 = uninitialized, 1 = ok, -1 = failed).
// Acquire-release publication ensures all initialized function pointers happen-before readers observe state > 0.
struct CublasOnceLoader {
  std::mutex mu;
  std::atomic<int> state{0};

  template <class LoadFn>
  bool ensure_loaded(LoadFn&& load_fn) {
    int st = state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    std::lock_guard<std::mutex> lk(mu);
    st = state.load(std::memory_order_relaxed);
    if (st != 0) return st > 0;
    const bool ok = static_cast<bool>(load_fn());
    state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
  }

  int raw_state() const noexcept { return state.load(std::memory_order_acquire); }
};

// Stream-to-workspace binding invariant tracker for cuBLAS handles.
// cublasSetStream_v2 resets any user workspace previously attached via cublasSetWorkspace_v2,
// so stream binding and workspace re-attachment MUST be performed together and ONLY when
// !ws_bound || ws_stream != target_stream.
template <class StreamT>
struct CublasStreamBindState {
  void* ws = nullptr;
  size_t ws_bytes = 0;
  StreamT ws_stream{};
  bool ws_bound = false;

  void set_workspace(void* ptr, size_t bytes) noexcept {
    ws = ptr;
    ws_bytes = bytes;
    ws_stream = StreamT{};
    ws_bound = false;
  }

  void on_stream_destroyed(StreamT dying_stream) noexcept {
    if (dying_stream == StreamT{} || ws_stream == dying_stream) {
      ws_stream = StreamT{};
      ws_bound = false;
    }
  }

  template <class SetStreamFn, class SetWsFn>
  bool bind(StreamT s, SetStreamFn&& set_stream_fn, SetWsFn&& set_ws_fn) {
    if (ws_bound && ws_stream == s) return true;
    if (set_stream_fn(s) != 0) {
      ws_stream = StreamT{};
      ws_bound = false;
      return false;
    }
    if (ws != nullptr && ws_bytes > 0) {
      if (set_ws_fn(ws, ws_bytes) != 0) {
        ws_stream = StreamT{};
        ws_bound = false;
        return false;
      }
    }
    ws_stream = s;
    ws_bound = true;
    return true;
  }
};

// Track w_cache producer stream & event validity across sibling Prefiller lifetimes (P0-6 + Codex R1 P0).
struct WCacheClearPlan {
  bool clear_lookup = false;  // invalidate D.w_cache map so reused weight GPU addresses never hit stale FP16 slabs
  bool free_slabs = false;    // safe to cudaFree backing slabs (only when no sibling Prefiller remains live)
};

template <class StreamT>
struct WCacheStreamState {
  StreamT stream{};
  bool ev_valid = false;

  void on_commit(StreamT producer_stream, bool event_recorded) noexcept {
    stream = producer_stream;
    ev_valid = event_recorded;
  }

  // ALWAYS invalidates cache lookup entries (clear_lookup=true) when any Prefiller closes so a replacement
  // engine reusing freed CUDA weight addresses cannot hit stale FP16 weights.
  // ALWAYS clears dangling stream/event validity when dying_stream matches (or is null), while keeping
  // backing slabs allocated (free_slabs=false) until the last live Prefiller exits (live_prefillers <= 0).
  WCacheClearPlan on_clear(StreamT dying_stream, int live_prefillers) noexcept {
    if (dying_stream == StreamT{} || stream == dying_stream) {
      stream = StreamT{};
      ev_valid = false;
    }
    if (live_prefillers > 0) {
      return WCacheClearPlan{true, false};
    }
    stream = StreamT{};
    ev_valid = false;
    return WCacheClearPlan{true, true};
  }
};

}  // namespace vx::gpu
