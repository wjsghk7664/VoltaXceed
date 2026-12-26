#include "prefill/tpep_cublas_policy.h"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;

void check(bool value, const std::source_location loc = std::source_location::current()) {
  ++g_checks;
  if (!value) {
    std::cerr << "FAIL at check " << g_checks << " (" << loc.file_name() << ":" << loc.line() << ")" << std::endl;
    throw std::runtime_error("check " + std::to_string(g_checks));
  }
}

void test_cublas_once_loader_concurrent_success() {
  vx::gpu::CublasOnceLoader loader;
  std::atomic<int> load_calls{0};
  std::atomic<int> payload{0};
  std::atomic<bool> go{false};
  std::atomic<int> ok_count{0};
  std::atomic<int> payload_seen_ok{0};

  constexpr int kThreads = 12;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      const bool ok = loader.ensure_loaded([&] {
        load_calls.fetch_add(1, std::memory_order_relaxed);
        payload.store(0x42C0FFEE, std::memory_order_relaxed);
        return true;
      });
      if (ok) {
        ok_count.fetch_add(1, std::memory_order_relaxed);
        if (payload.load(std::memory_order_relaxed) == 0x42C0FFEE) {
          payload_seen_ok.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();

  check(load_calls.load() == 1);
  check(ok_count.load() == kThreads);
  check(payload_seen_ok.load() == kThreads);
  check(loader.raw_state() == 1);
}

void test_cublas_once_loader_concurrent_failure() {
  vx::gpu::CublasOnceLoader loader;
  std::atomic<int> load_calls{0};
  std::atomic<bool> go{false};
  std::atomic<int> fail_count{0};

  constexpr int kThreads = 8;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      const bool ok = loader.ensure_loaded([&] {
        load_calls.fetch_add(1, std::memory_order_relaxed);
        return false;
      });
      if (!ok) fail_count.fetch_add(1, std::memory_order_relaxed);
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();

  check(load_calls.load() == 1);
  check(fail_count.load() == kThreads);
  check(loader.raw_state() == -1);
}

void test_stream_bind_state_reattaches_workspace() {
  using StreamId = uintptr_t;
  vx::gpu::CublasStreamBindState<StreamId> st;
  int dummy_ws = 0;
  constexpr size_t kWsBytes = 32ULL << 20;
  st.set_workspace(&dummy_ws, kWsBytes);
  check(!st.ws_bound);
  check(st.ws_stream == 0);

  std::vector<std::string> log;
  auto set_stream_ok = [&](StreamId s) -> int {
    log.push_back("stream:" + std::to_string(s));
    return 0;
  };
  auto set_ws_ok = [&](void* ptr, size_t bytes) -> int {
    check(ptr == &dummy_ws);
    check(bytes == kWsBytes);
    log.push_back("ws:" + std::to_string(bytes));
    return 0;
  };

  // First bind on stream 101: MUST bind stream first, THEN attach workspace.
  check(st.bind(101, set_stream_ok, set_ws_ok));
  check(st.ws_bound && st.ws_stream == 101);
  check(log.size() == 2);
  check(log[0] == "stream:101");
  check(log[1] == "ws:" + std::to_string(kWsBytes));

  // Repeated bind on same stream 101: MUST be a no-op (zero cuBLAS calls, avoiding workspace reset).
  check(st.bind(101, set_stream_ok, set_ws_ok));
  check(log.size() == 2);

  // Switch to stream 202: MUST bind stream 202 AND immediately re-attach workspace.
  check(st.bind(202, set_stream_ok, set_ws_ok));
  check(st.ws_bound && st.ws_stream == 202);
  check(log.size() == 4);
  check(log[2] == "stream:202");
  check(log[3] == "ws:" + std::to_string(kWsBytes));

  // Destroying an unrelated stream 101 MUST keep stream 202 bound.
  st.on_stream_destroyed(101);
  check(st.ws_bound && st.ws_stream == 202);

  // Destroying active stream 202 MUST invalidate ws_bound even if the handle address is later reused.
  st.on_stream_destroyed(202);
  check(!st.ws_bound && st.ws_stream == 0);
  check(st.bind(202, set_stream_ok, set_ws_ok));
  check(log.size() == 6);
  check(log[4] == "stream:202");
  check(log[5] == "ws:" + std::to_string(kWsBytes));

  // Failure in set_stream_fn rolls back binding state cleanly.
  auto set_stream_fail = [&](StreamId) -> int { return 13; };
  check(!st.bind(303, set_stream_fail, set_ws_ok));
  check(!st.ws_bound && st.ws_stream == 0);

  // Failure in set_ws_fn also rolls back ws_bound so subsequent call retries both.
  auto set_ws_fail = [&](void*, size_t) -> int { return 7; };
  check(!st.bind(303, set_stream_ok, set_ws_fail));
  check(!st.ws_bound && st.ws_stream == 0);

  // Recovery after failure succeeds and re-attaches workspace.
  check(st.bind(303, set_stream_ok, set_ws_ok));
  check(st.ws_bound && st.ws_stream == 303);

  // Null stream destroy invalidates unconditionally.
  st.on_stream_destroyed(0);
  check(!st.ws_bound && st.ws_stream == 0);
}

void test_wcache_stream_clear_prevents_dangling_stream_uaf() {
  using StreamId = uintptr_t;
  vx::gpu::WCacheStreamState<StreamId> wc;
  wc.on_commit(777, true);
  check(wc.stream == 777 && wc.ev_valid);

  // Unrelated sibling stream dying while 1 live prefiller remains:
  // MUST still invalidate lookup entries (clear_lookup=true, preventing stale hits on reused weight addresses),
  // while keeping producer stream 777 & backing slabs alive (free_slabs=false).
  {
    const auto p = wc.on_clear(888, /*live_prefillers=*/1);
    check(p.clear_lookup && !p.free_slabs);
    check(wc.stream == 777 && wc.ev_valid);
  }

  // Producer stream 777 dying while 1 sibling prefiller remains live (Codex R1 P0 + P0-6):
  // MUST invalidate lookup entries (clear_lookup=true), clear dangling stream 777 + ev_valid,
  // and keep slabs alive (free_slabs=false) until sibling finishes.
  {
    const auto p = wc.on_clear(777, /*live_prefillers=*/1);
    check(p.clear_lookup && !p.free_slabs);
    check(wc.stream == 0 && !wc.ev_valid);
  }

  // New producer commits on stream 999; when last prefiller leaves (live=0), clear lookup AND allow slab free.
  wc.on_commit(999, true);
  check(wc.stream == 999 && wc.ev_valid);
  {
    const auto p = wc.on_clear(999, /*live_prefillers=*/0);
    check(p.clear_lookup && p.free_slabs);
    check(wc.stream == 0 && !wc.ev_valid);
  }

  // Null dying_stream always invalidates lookup and clears dangling stream even with live sibling prefillers.
  wc.on_commit(555, true);
  {
    const auto p = wc.on_clear(0, /*live_prefillers=*/2);
    check(p.clear_lookup && !p.free_slabs);
    check(wc.stream == 0 && !wc.ev_valid);
  }
}

void test_tight_vram_prewarm_small_matrix_fallback() {
  // Codex R1 P1: tight VRAM (< 320 MiB free -> roomy=false, 8M cap) where largest matrix is 10240x2560 (26.2M > 8M)
  // and largest small matrix is HC 320x10240 (3.28M <= 8M): prewarm MUST retry 3.28M before falling back to 0.
  const size_t big = 10240ULL * 2560ULL;
  const size_t small_hc = 320ULL * 10240ULL;
  check(vx::gpu::compute_tpep_prewarm_tight_w_elems(big, small_hc) == small_hc);

  // If caller did not provide max_small_w_elems but max_w_elems > 8M, clamp fallback to 8M tight cap.
  check(vx::gpu::compute_tpep_prewarm_tight_w_elems(big, 0) == vx::gpu::kTpCublasMaxWElemsTight);

  // If max_w_elems already fits within <= 8M, no distinct smaller retry is needed (returns 0 -> straight to X-only).
  check(vx::gpu::compute_tpep_prewarm_tight_w_elems(small_hc, small_hc) == 0);

  // Oversized max_small_w_elems is safely clamped to 8M.
  check(vx::gpu::compute_tpep_prewarm_tight_w_elems(big, 12ULL << 20) == vx::gpu::kTpCublasMaxWElemsTight);
}

void test_moe_pad_align_parity() {
  // Single-GPU / non-EP always returns 8.
  check(vx::gpu::compute_tpep_moe_pad_align(false, 256, 256) == 8);
  check(vx::gpu::compute_tpep_moe_pad_align(false, 64, 256) == 8);
  // Degenerate / invalid args safely fall back to 8.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 0, 256) == 8);
  check(vx::gpu::compute_tpep_moe_pad_align(true, 64, 0) == 8);
  check(vx::gpu::compute_tpep_moe_pad_align(true, -1, 256) == 8);
  // EP-4 (Qwen4-35B 256E -> 64 local; Flash-Next 120B 512E -> 128 local): 64*32 == 8*256 -> 32.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 64, 256) == 32);
  check(vx::gpu::compute_tpep_moe_pad_align(true, 128, 512) == 32);
  // EP-8 (512E -> 64 local): 64*32 <= 8*512 -> 32.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 64, 512) == 32);
  // EP-2 (256E -> 128 local; 512E -> 256 local): 128*32 > 8*256, 128*16 == 8*256 -> 16.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 128, 256) == 16);
  check(vx::gpu::compute_tpep_moe_pad_align(true, 256, 512) == 16);
  // EP-1 (all experts local): 256*16 > 8*256 -> 8.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 256, 256) == 8);
  // Asymmetric 3-way split (256E -> 86 local): 86*16 = 1376 <= 2048, 86*32 = 2752 > 2048 -> 16.
  check(vx::gpu::compute_tpep_moe_pad_align(true, 86, 256) == 16);
}

void test_cublas_headroom_and_wcache_prealloc_budget() {
  constexpr size_t kMiB = 1ULL << 20;
  constexpr size_t kGiB = 1ULL << 30;

  // 1) 4x V100-32GB Qwen4-35B-A3B at 64K ctx (~20 GiB free before pf workspace):
  // n_ep_local=64, H=2048, ff=512 -> full_gu = 256 MiB, full_dn = 128 MiB -> headroom >= 500 MiB.
  const size_t h_q4_32g = vx::gpu::compute_tpep_cublas_headroom_bytes(
      20ULL * kGiB, false, false, true, 64, 2048, 512, 16ULL << 20);
  check(h_q4_32g >= 500ULL * kMiB);
  check(h_q4_32g <= 10ULL * kGiB);

  // 2) 4x V100-32GB Flash-Next 120B (512E -> 128 local, H=2560, ff=512) -> full_gu = 640 MiB, full_dn = 320 MiB.
  const size_t h_fn_32g = vx::gpu::compute_tpep_cublas_headroom_bytes(
      14ULL * kGiB, false, false, true, 128, 2560, 512, 24ULL << 20);
  check(h_fn_32g >= 1100ULL * kMiB);
  check(h_fn_32g <= 7ULL * kGiB);

  // 3) Tight 16 GB card (~1.2 GiB free): reserves multi-batch headroom, never exceeds free_b / 2.
  const size_t h_tight = vx::gpu::compute_tpep_cublas_headroom_bytes(
      1200ULL * kMiB, false, false, true, 128, 2560, 512, 16ULL << 20);
  check(h_tight >= 224ULL * kMiB);
  check(h_tight <= 600ULL * kMiB);

  // 4) Very tight VRAM (300 MiB free): capped at free_b / 2 = 150 MiB so workspace sizing stays feasible.
  const size_t h_very_tight = vx::gpu::compute_tpep_cublas_headroom_bytes(
      300ULL * kMiB, false, false, true, 64, 2048, 512, 16ULL << 20);
  check(h_very_tight == 150ULL * kMiB);

  // 5) Hybrid suffix group (layer_begin > 0) uses compact dense headroom (>= 144 MiB).
  const size_t h_hybrid = vx::gpu::compute_tpep_cublas_headroom_bytes(
      4ULL * kGiB, true, false, true, 64, 2048, 512, 8ULL << 20);
  check(h_hybrid >= 144ULL * kMiB);
  check(h_hybrid < h_q4_32g);

  // 6) w_cache prewarm sizing on 32 GB V100: leaves >= 1 GiB free margin, 16 MiB aligned, capped at 2 GiB.
  const size_t wc_roomy = vx::gpu::compute_tpep_wcache_prealloc_bytes(
      12ULL * kGiB, 32ULL * kGiB, 900ULL * kMiB, 0);
  check(wc_roomy >= 900ULL * kMiB);
  check((wc_roomy % (16ULL * kMiB)) == 0);
  check(wc_roomy <= 2ULL * kGiB);

  // Hard 2 GiB cap even when model estimate is 5 GiB.
  const size_t wc_capped = vx::gpu::compute_tpep_wcache_prealloc_bytes(
      20ULL * kGiB, 32ULL * kGiB, 5ULL * kGiB, 0);
  check(wc_capped == 2ULL * kGiB);

  // Leaves >= 1 GiB free headroom on >= 14 GiB cards (1.5 GiB free -> at most 512 MiB allocated).
  const size_t wc_margin = vx::gpu::compute_tpep_wcache_prealloc_bytes(
      1536ULL * kMiB, 32ULL * kGiB, 2ULL * kGiB, 0);
  check(wc_margin <= 512ULL * kMiB);
  check(1536ULL * kMiB - wc_margin >= 1024ULL * kMiB);

  // Zero allocation when free <= 1 GiB + 16 MiB on >= 14 GiB card.
  check(vx::gpu::compute_tpep_wcache_prealloc_bytes(1024ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 0) == 0);

  // Existing pre-allocated slabs prevent duplicate allocation on repeated prewarm().
  check(vx::gpu::compute_tpep_wcache_prealloc_bytes(12ULL * kGiB, 32ULL * kGiB, 900ULL * kMiB, wc_roomy) == 0);

  // Smaller < 14 GiB card uses 512 MiB default margin.
  const size_t wc_small_card = vx::gpu::compute_tpep_wcache_prealloc_bytes(
      800ULL * kMiB, 12ULL * kGiB, 512ULL * kMiB, 0);
  check(wc_small_card > 0);
  check(800ULL * kMiB - wc_small_card >= 512ULL * kMiB);

  // Explicit margin override clamps floor to 128 MiB.
  const size_t wc_override = vx::gpu::compute_tpep_wcache_prealloc_bytes(
      256ULL * kMiB, 32ULL * kGiB, 512ULL * kMiB, 0, /*margin_override_mb=*/16);
  check(wc_override == 128ULL * kMiB);
}

void test_v044_gguf_cublas_moe_and_wcache_cap() {
  using vx::GgmlType;
  auto u = [](GgmlType t) { return static_cast<uint32_t>(t); };

  // 1) w_cache M cap covers 120B hc_attn.up / hc_ffn.up (M=10240, K=320) while excluding lm_head (M=248320).
  check(vx::gpu::kTpCublasWCacheMaxM >= 10240);
  check(vx::gpu::kTpCublasWCacheMaxM == 16384);

  // 2) Dense cuBLAS format support includes Q5_1 & Q4_1 in addition to standard K-quants & Q8_0.
  check(vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::Q5_K)));
  check(vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::Q5_1)));
  check(vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::Q4_1)));
  check(vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::Q6_K)));
  check(vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::Q8_0)));
  check(!vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::F32)));
  check(!vx::gpu::pf_tpep_cublas_dense_fmt_ok(u(GgmlType::IQ3_S_L4)));

  // 3) Rotation mode classification: 0 = GGML, 1 = FITQ, 2 = VTQ.
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::Q5_K)) == 0);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::Q5_1)) == 0);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::Q6_K)) == 0);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::Q8_0)) == 0);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::FITQ_T2)) == 1);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::FITQ_T5)) == 1);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::VTQ_T2)) == 2);
  check(vx::gpu::pf_cublas_moe_rot_mode(u(GgmlType::VTQ_T5)) == 2);

  // 4) Qwen3.8-Flash-Next 120B (H=2560, ff=640) standard GGUF & VTQ/FITQ combinations.
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q5_K), u(GgmlType::Q5_1), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q6_K), u(GgmlType::Q8_0), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q4_K), u(GgmlType::Q4_0), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::IQ4_XS), u(GgmlType::IQ4_NL), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q8_0), u(GgmlType::Q8_0), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::F16), u(GgmlType::BF16), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::VTQ_T4), u(GgmlType::VTQ_T5), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::FITQ_T5), u(GgmlType::FITQ_T5), 2560, 640));
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::VTQ_T4), u(GgmlType::Q8_0), 2560, 640));

  // 5) Non-128-multiple ff (e.g. ff=320) works for 32-elem GGML formats (Q5_1/Q8_0) but rejects 256-elem K-quants & 128-elem VTQ.
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q5_K), u(GgmlType::Q5_1), 2560, 320));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q5_K), u(GgmlType::Q5_K), 2560, 640));  // 640 % 256 != 0
  check(vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q5_K), u(GgmlType::Q5_K), 2048, 512));  // 512 % 256 == 0
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::VTQ_T4), u(GgmlType::VTQ_T4), 2560, 320));

  // 6) Strictly reject F32, L4, NL3, NL4, lane_from_canon=true, and exp_tp=true.
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::F32), u(GgmlType::Q8_0), 2560, 640));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::IQ3_S_L4), u(GgmlType::Q5_1), 2560, 640));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::NL3_32), u(GgmlType::Q5_1), 2560, 640));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::NL4_16), u(GgmlType::Q5_1), 2560, 640));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::IQ3_S), u(GgmlType::Q5_1), 2560, 640, /*lane_from_canon=*/true));
  check(!vx::gpu::pf_cublas_moe_layer_supported(u(GgmlType::Q5_K), u(GgmlType::Q5_1), 2560, 640, false, /*exp_tp=*/true));

  // 7) Exact minimum row bytes and dequant alpha checks.
  check(vx::gpu::pf_cublas_moe_min_row_bytes(u(GgmlType::Q5_K), 2560) == 10 * 176);
  check(vx::gpu::pf_cublas_moe_min_row_bytes(u(GgmlType::Q5_1), 640) == 20 * 24);
  check(vx::gpu::pf_cublas_moe_min_row_bytes(u(GgmlType::Q6_K), 2560) == 10 * 210);
  check(vx::gpu::pf_cublas_moe_min_row_bytes(u(GgmlType::Q8_0), 640) == 20 * 34);
  check(vx::gpu::pf_cublas_moe_min_row_bytes(u(GgmlType::Q5_K), 640) == 0);  // invalid K % 256 != 0
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::VTQ_T5)) == 1.0f);
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::FITQ_T4)) == 1.0f);
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::F16)) == 1.0f);
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::Q5_K)) == 1.0f / 64.0f);
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::Q5_1)) == 1.0f / 64.0f);
  check(vx::gpu::pf_cublas_moe_deq_alpha(u(GgmlType::Q8_0)) == 1.0f / 64.0f);

  // 8) Alignment guards reject misaligned offsets/strides before launching dequantizers.
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q4_K), 0, 1440));
  check(!vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q4_K), 0, 1442));
  check(!vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q5_K), 2, 1760));
  check(!vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::IQ4_XS), 0, 1362));
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q6_K), 0, 2100));
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q6_K), 0, 2102));
  check(!vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q6_K), 0, 2101));
  check(!vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q8_0), 2, 680));
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q8_0), 0, 680));
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::Q5_1), 0, 480));
  check(vx::gpu::pf_cublas_moe_align_ok(u(GgmlType::MXFP4), 0, 17 * 20));
}

void test_sparse_vtq_defaults() {
  struct Dims { int n_expert, n_used, H, ff, vocab; };
  const Dims flash{512, 10, 2560, 640, 248320}, small{256, 8, 2048, 512, 248320};
  check(vx::gpu::pf_vtq_threshold(48, flash, -1) == 56);
  check(vx::gpu::pf_vtq_threshold(40, small, -1) == 0);
  check(vx::gpu::pf_vtq_threshold(40, small, 56) == 56);
  check(vx::gpu::pf_vtq_threshold(48, flash, 0) == 0);
  check(vx::gpu::pf_vtq_threshold(48, flash, 32) == 32);
  check(vx::gpu::pf_vtq_threshold(16, flash, -1) == 0);
  const Dims wrong{512, 10, 2048, 640, 248320};
  check(vx::gpu::pf_vtq_threshold(48, wrong, -1) == 0);
}

}  // namespace

int main() {
  try {
    test_sparse_vtq_defaults();
    check(vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512, 512, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 + 1, 512, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, false, true, true, 0));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, true, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, false, false, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, false, true, false, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(4096 * 10, 512, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(0, 512, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 0, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 512 - 1, 512, false, true, true, -1));
    check(vx::gpu::pf_skip_sparse_vtq(56 * 256 - 1, 256, false, true, true, 56));
    check(!vx::gpu::pf_skip_sparse_vtq(56 * 256, 256, false, true, true, 56));
    test_cublas_once_loader_concurrent_success();
    test_cublas_once_loader_concurrent_failure();
    test_stream_bind_state_reattaches_workspace();
    test_wcache_stream_clear_prevents_dangling_stream_uaf();
    test_tight_vram_prewarm_small_matrix_fallback();
    test_moe_pad_align_parity();
    test_cublas_headroom_and_wcache_prealloc_budget();
    test_v044_gguf_cublas_moe_and_wcache_cap();
    std::cout << "tpep_cublas_fixture: " << g_checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "tpep_cublas_fixture FAILED: " << e.what() << "\n";
    return 1;
  }
}
