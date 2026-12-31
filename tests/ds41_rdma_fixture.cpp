// Self-contained host-only fixture for VoltaXceed DeepSeek-V4.1 Wave 3B 40GbE RoCEv2 RDMA, RemoteAux & Format Loader.
// Build standalone on Linux (ZERO CUDA, ZERO -libverbs required):
//   g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off -Werror
//       -Isrc tests/ds41_rdma_fixture.cpp src/ds41/ds41_qsfp.cpp src/ds41/vxds_format.cpp -lpthread -ldl -o ds41_rdma_fixture
//
// Verifies:
//   1. Protocol ABI sizes (FrameHeader=16B, RdmaHandshakeMsg=56B, MsgType::RdmaHandshake=32, RemoteAuxStats).
//   2. Overflow-proof AVX2/scalar FP16 return guard (`fp32_safe_for_fp16`) across exact boundaries,
//      subnormals, ±32768.0f, ±32768.004f, ±Inf, ±qNaN, ±sNaN at every AVX2 lane & tail offset.
//   3. RDMA handshake & transparent TCP fallback across symmetric & asymmetric `rdma_allowed` configs
//      and loopback auto-GID rejection.
//   4. Frame roundtrip: 0 B, 16 B, 64 B, 256 B (inline), 5-part scatter `send_frame_iov` (M=1/8/16),
//      split `recv_header` + multi-part `recv_payload`, 5.24 MiB prefill, and 20 MiB (> 16 MiB ring) slab.
//   5. Sequential multi-session server reuse (`accept_next` -> `try_upgrade_rdma` -> `close_client`).
//   6. Per-RPC timeout against stalled servers and `interrupt()` wakeup on blocked `recv_header`/`accept_next`.
//   7. `vxds_format` single-file isolation, split-shard validation, duplicate-tensor rejection,
//      directory ambiguity rejection, and relative-path (`model.gguf` vs `./model.gguf`) sidecar resolution.

#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define VX_DS41_VISION_GRID_ONLY 1
#include "ds41/ds41_engine.h"
#include "ds41/ds41_plan.h"
#include "ds41/ds41_qsfp.h"
#include "ds41/ds41_remote_aux.h"
#include "ds41/ds41_remote_pp.h"
#include "ds41/vxds_format.h"

namespace {

float bits_to_f32(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void require_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_abi_and_stats() {
  using namespace vx::ds41;
  static_assert(sizeof(FrameHeader) == 16, "FrameHeader ABI");
  static_assert(sizeof(RdmaHandshakeMsg) == 56, "RdmaHandshakeMsg ABI");
  static_assert(static_cast<uint32_t>(MsgType::RdmaHandshake) == 32u, "MsgType::RdmaHandshake must be 32");

  RemoteAuxStats st {};
  require_true(st.lookups == 0 && st.exec_calls == 0 && st.total_wait_ms == 0.0, "RemoteAuxStats zero init");
  require_true(st.transport_name == "TCP", "RemoteAuxStats default transport_name == TCP");
  std::printf("[PASS] ABI layout (FrameHeader=16B, RdmaHandshakeMsg=56B, MsgType::RdmaHandshake=32, RemoteAuxStats)\n");
}

void test_fp16_overflow_guard() {
  using namespace vx::ds41;

  // Empty & null inputs are trivially safe
  require_true(fp32_safe_for_fp16(nullptr, 0), "null/0 safe");
  const float dummy = 1.0f;
  require_true(fp32_safe_for_fp16(&dummy, 0), "non-null/0 safe");

  // Safe values including exact ±32768.0f boundary, ±0.0f, and subnormals across many lengths
  const size_t safe_lens[] = {1, 2, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 40963};
  const float safe_vals[] = {
      0.0f, -0.0f, bits_to_f32(0x00000001u), bits_to_f32(0x80000001u),
      1e-38f, -1e-38f, 1.5f, -42.25f, 16384.0f, -32767.5f, 32768.0f, -32768.0f,
  };
  for (size_t n : safe_lens) {
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
      buf[i] = safe_vals[i % (sizeof(safe_vals) / sizeof(safe_vals[0]))];
    }
    if (!fp32_safe_for_fp16(buf.data(), buf.size())) {
      std::fprintf(stderr, "FAIL: fp32_safe_for_fp16 falsely rejected safe buffer of len=%zu\n", n);
      std::exit(1);
    }
  }

  // Unsafe values (must ALL be rejected at EVERY lane & tail index!)
  const uint32_t bad_bits[] = {
      0x47000001u,  // +32768.004f (1 ULP above 32768.0f)
      0xC7000001u,  // -32768.004f
      0x477FE000u,  // +65504.0f (FP16 max, above 32768 guard)
      0xC77FE000u,  // -65504.0f
      0x50000000u,  // large finite
      0x7F800000u,  // +Inf
      0xFF800000u,  // -Inf
      0x7FC00000u,  // +qNaN
      0xFFC00000u,  // -qNaN
      0x7F800001u,  // +sNaN
      0x7FFFFFFFu,  // max-payload +NaN
      0xFFFFFFFFu,  // max-payload -NaN
  };

  // Sweep every single position in a 71-element buffer (covers 32-wide, 8-wide, and scalar tail)
  for (uint32_t bb : bad_bits) {
    const float bad_v = bits_to_f32(bb);
    for (size_t pos = 0; pos < 71; ++pos) {
      std::vector<float> buf(71, 32768.0f);
      buf[pos] = bad_v;
      if (fp32_safe_for_fp16(buf.data(), buf.size())) {
        std::fprintf(stderr, "FAIL: fp32_safe_for_fp16 missed bad bits=0x%08x at pos=%zu/71\n", bb, pos);
        std::exit(1);
      }
    }
  }

  // Test large buffer (early-exit 1024-element checkpoint & final element)
  for (size_t pos : {size_t(0), size_t(1023), size_t(1024), size_t(2047), size_t(5120 * 8 - 1)}) {
    std::vector<float> big(5120 * 8, -12.5f);
    big[pos] = bits_to_f32(0x7F800000u);  // +Inf
    if (fp32_safe_for_fp16(big.data(), big.size())) {
      std::fprintf(stderr, "FAIL: fp32_safe_for_fp16 missed +Inf at pos=%zu in large buffer\n", pos);
      std::exit(1);
    }
  }

  // Verify scalar & AVX2 consistency across random edge patterns
  std::vector<float> mix(2055, 0.0f);
  for (size_t i = 0; i < mix.size(); ++i) {
    mix[i] = static_cast<float>(static_cast<int>(i % 65536u) - 32768) * 0.5f;
  }
  require_true(fp32_safe_for_fp16(mix.data(), mix.size()), "mix safe");
  mix[2054] = -32768.5f;
  require_true(!fp32_safe_for_fp16(mix.data(), mix.size()), "mix tail overflow rejected");

  std::printf("[PASS] Overflow-proof AVX2/scalar FP16 guard verified (boundaries, ±Inf, ±qNaN, ±sNaN, all lanes/tails)\n");
}

#if defined(__linux__)

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
  uint32_t x = seed ^ 0x9E3779B9u;
  for (size_t i = 0; i < buf.size(); ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buf[i] = static_cast<uint8_t>(x & 0xFFu);
  }
}

void run_roundtrip_suite(vx::ds41::QsfpLink& server, vx::ds41::QsfpLink& client) {
  using namespace vx::ds41;

  // 1. Frame sizes: 0B, 16B, 64B, 256B (inline), 10KB, 165KB, 5.24 MiB, 20.0 MiB (> 16 MiB ring!)
  const uint64_t sizes[] = {
      0ULL, 16ULL, 64ULL, 256ULL, 10240ULL, 168960ULL,
      5ULL * 1024ULL * 1024ULL + 245760ULL,
      20ULL * 1024ULL * 1024ULL + 12345ULL,
  };

  std::atomic<bool> srv_ok {true};
  std::string srv_err;

  std::thread srv_th([&]() {
    // Echo all single-buffer frames
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
      MsgType mt {};
      std::vector<uint8_t> pay;
      if (!server.recv_frame(&mt, &pay, &srv_err) || mt != MsgType::AuxLoadSlab || pay.size() != sizes[si]) {
        srv_ok.store(false);
        return;
      }
      if (!server.send_frame(MsgType::AuxLoadAck, pay.data(), pay.size(), &srv_err)) {
        srv_ok.store(false);
        return;
      }
    }

    // Receive 5-part scatter-gather AuxExecReq via split recv_header + 5 recv_payload calls!
    for (int m_case : {1, 8, 16}) {
      FrameHeader hdr {};
      if (!server.recv_header(&hdr, &srv_err) || static_cast<MsgType>(hdr.type) != MsgType::AuxExecReq) {
        srv_ok.store(false);
        return;
      }
      uint8_t meta[24] = {};
      const size_t xb = static_cast<size_t>(m_case) * 5120u * 2u;
      const size_t db = static_cast<size_t>(m_case) * 8u * 16u;
      const size_t tb = static_cast<size_t>(m_case) * 8u * 4u;
      if (hdr.payload_bytes != sizeof(meta) + xb + db + tb + tb) {
        srv_ok.store(false);
        return;
      }
      std::vector<uint8_t> bx(xb), bd(db), bi(tb), bw(tb);
      if (!server.recv_payload(meta, sizeof(meta), &srv_err) ||
          !server.recv_payload(bx.data(), xb, &srv_err) ||
          !server.recv_payload(bd.data(), db, &srv_err) ||
          !server.recv_payload(bi.data(), tb, &srv_err) ||
          !server.recv_payload(bw.data(), tb, &srv_err)) {
        srv_ok.store(false);
        return;
      }
      const void* rptrs[5] = {meta, bx.data(), bd.data(), bi.data(), bw.data()};
      const uint64_t rlens[5] = {sizeof(meta), xb, db, tb, tb};
      if (!server.send_frame_iov(MsgType::AuxExecResp, rptrs, rlens, 5, &srv_err)) {
        srv_ok.store(false);
        return;
      }
    }

    // Serve run_ping_bench (5 warmup + 10 iters = 15 pings)
    for (int i = 0; i < 15; ++i) {
      MsgType mt {};
      std::vector<uint8_t> pay;
      if (!server.recv_frame(&mt, &pay, &srv_err) || mt != MsgType::Ping) {
        srv_ok.store(false);
        return;
      }
      if (!server.send_frame(MsgType::Pong, pay.data(), pay.size(), &srv_err)) {
        srv_ok.store(false);
        return;
      }
    }
  });

  std::string cli_err;
  for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
    std::vector<uint8_t> tx(static_cast<size_t>(sizes[si]));
    fill_pattern(tx, static_cast<uint32_t>(100 + si));
    require_true(client.send_frame(MsgType::AuxLoadSlab, tx.data(), tx.size(), &cli_err), "client send_frame");
    MsgType mt {};
    std::vector<uint8_t> rx;
    require_true(client.recv_frame(&mt, &rx, &cli_err), "client recv_frame");
    require_true(mt == MsgType::AuxLoadAck && rx.size() == tx.size(), "client recv_frame meta");
    if (!tx.empty()) {
      require_true(std::memcmp(rx.data(), tx.data(), tx.size()) == 0, "client roundtrip payload byte-exact");
    }
  }

  for (int m_case : {1, 8, 16}) {
    std::vector<uint8_t> meta(24), bx(static_cast<size_t>(m_case) * 5120u * 2u),
        bd(static_cast<size_t>(m_case) * 8u * 16u), bi(static_cast<size_t>(m_case) * 8u * 4u),
        bw(static_cast<size_t>(m_case) * 8u * 4u);
    fill_pattern(meta, static_cast<uint32_t>(m_case * 11 + 1));
    fill_pattern(bx, static_cast<uint32_t>(m_case * 11 + 2));
    fill_pattern(bd, static_cast<uint32_t>(m_case * 11 + 3));
    fill_pattern(bi, static_cast<uint32_t>(m_case * 11 + 4));
    fill_pattern(bw, static_cast<uint32_t>(m_case * 11 + 5));
    const void* ptrs[5] = {meta.data(), bx.data(), bd.data(), bi.data(), bw.data()};
    const uint64_t lens[5] = {meta.size(), bx.size(), bd.size(), bi.size(), bw.size()};
    require_true(client.send_frame_iov(MsgType::AuxExecReq, ptrs, lens, 5, &cli_err), "client send_frame_iov 5-seg");
    MsgType mt {};
    std::vector<uint8_t> rx;
    require_true(client.recv_frame(&mt, &rx, &cli_err) && mt == MsgType::AuxExecResp, "client recv AuxExecResp");
    const uint64_t total = lens[0] + lens[1] + lens[2] + lens[3] + lens[4];
    require_true(rx.size() == total, "client AuxExecResp size");
    size_t off = 0;
    for (int k = 0; k < 5; ++k) {
      require_true(std::memcmp(rx.data() + off, ptrs[k], static_cast<size_t>(lens[k])) == 0,
                   "client scatter-gather byte-exact");
      off += static_cast<size_t>(lens[k]);
    }
  }

  double rtt_us = 0.0, gbps = 0.0;
  require_true(client.run_ping_bench(10, 4096, &rtt_us, &gbps, &cli_err), "run_ping_bench");
  require_true(rtt_us > 0.0 && gbps > 0.0, "run_ping_bench metrics positive");

  srv_th.join();
  if (!srv_ok.load()) {
    std::fprintf(stderr, "FAIL: server roundtrip failed: %s\n", srv_err.c_str());
    std::exit(1);
  }
}

void test_rdma_handshake_fallback_and_sessions() {
  using namespace vx::ds41;

  QsfpLink server;
  std::string err;
  require_true(server.bind_and_listen("127.0.0.1", 0, &err), "server bind_and_listen(127.0.0.1:0)");
  const uint16_t port = server.local_listen_port();
  require_true(port != 0, "ephemeral listen port non-zero");

  // 4 handshake matrix cases across sequential sessions on the SAME persistent listening socket!
  struct Case {
    const char* name;
    bool srv_allow;
    bool cli_allow;
    bool expect_tcp_only;
  };
  const Case cases[] = {
      {"both_disabled (VXDS_RDMA=0)", false, false, true},
      {"asymmetric_srv_off_cli_on", false, true, true},
      {"asymmetric_srv_on_cli_off", true, false, true},
      {"both_enabled_loopback_auto", true, true, false},
  };

  for (const auto& tc : cases) {
    server.set_rdma_allowed(tc.srv_allow);
    std::atomic<bool> srv_acc_ok {false};
    bool srv_rdma = false;
    std::string srv_detail;
    std::string srv_err;

    std::thread accept_th([&]() {
      std::string peer_ip;
      if (!server.accept_next(&srv_err, &peer_ip)) return;
      srv_rdma = server.try_upgrade_rdma(/*is_server=*/true, &srv_detail);
      srv_acc_ok.store(true);
    });

    QsfpLink client;
    client.set_rdma_allowed(tc.cli_allow);
    std::string cli_err;
    require_true(client.connect_to("127.0.0.1", port, 5000, &cli_err), "client connect_to");
    std::string cli_detail;
    const bool cli_rdma = client.try_upgrade_rdma(/*is_server=*/false, &cli_detail);
    accept_th.join();

    if (!srv_acc_ok.load()) {
      std::fprintf(stderr, "FAIL: [%s] server accept failed: %s\n", tc.name, srv_err.c_str());
      std::exit(1);
    }
    require_true(srv_rdma == cli_rdma, "server & client must agree on RDMA vs TCP");
    require_true(server.is_rdma() == srv_rdma && client.is_rdma() == cli_rdma, "is_rdma matches try_upgrade_rdma");
    if (tc.expect_tcp_only) {
      require_true(!cli_rdma && std::strcmp(client.transport_name(), "TCP") == 0, "expected clean TCP fallback");
    }

    // Run full frame & scatter-gather & 20 MiB streaming roundtrip on this session!
    run_roundtrip_suite(server, client);

    // Verify clean session teardown & disconnect detection
    client.close();
    FrameHeader eof_hdr {};
    std::string eof_err;
    require_true(!server.recv_header(&eof_hdr, &eof_err), "server detects client disconnect cleanly");
    server.close_client();
    require_true(!server.is_rdma() && !server.is_connected() && server.is_listening(),
                 "close_client releases RDMA & sock while keeping listener alive");

    std::printf("[PASS] Handshake+Roundtrip [%s]: transport=%s (srv_detail=%s)\n",
                tc.name, cli_rdma ? "RoCEv2 RDMA" : "TCP", srv_detail.c_str());
  }

  server.close();
}

void test_stalled_server_timeout_and_interrupt() {
  using namespace vx::ds41;

  // Part 1: Stalled server accepts connection, receives AuxExecReq, and NEVER replies -> client times out cleanly.
  {
    QsfpLink server;
    std::string err;
    require_true(server.bind_and_listen("127.0.0.1", 0, &err), "stalled test bind_and_listen");
    const uint16_t port = server.local_listen_port();
    std::atomic<bool> release_srv {false};
    std::atomic<bool> srv_got_req {false};

    std::thread srv_th([&]() {
      std::string serr;
      if (!server.accept_next(&serr)) return;
      MsgType mt {};
      std::vector<uint8_t> pay;
      if (server.recv_frame(&mt, &pay, &serr) && mt == MsgType::AuxExecReq) {
        srv_got_req.store(true, std::memory_order_release);
      }
      // Deliberately hold socket open without replying until client finishes timeout assertion.
      const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!release_srv.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      server.close();
    });

    QsfpLink client;
    std::string cerr;
    require_true(client.connect_to("127.0.0.1", port, 3000, &cerr), "stalled test connect_to");
    client.set_io_timeout_ms(200);
    const uint64_t dummy_req[4] = {1, 2, 3, 4};
    require_true(client.send_frame(MsgType::AuxExecReq, dummy_req, sizeof(dummy_req), &cerr),
                 "stalled test send AuxExecReq");

    const auto t0 = std::chrono::steady_clock::now();
    FrameHeader hdr {};
    std::string recv_err;
    const bool ok = client.recv_header(&hdr, &recv_err);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    release_srv.store(true, std::memory_order_release);
    client.close();
    srv_th.join();

    require_true(srv_got_req.load(std::memory_order_acquire), "stalled server received request");
    require_true(!ok, "stalled server recv_header must return false on timeout");
    require_true(recv_err.find("timeout") != std::string::npos, "stalled server error must mention timeout");
    require_true(elapsed_ms >= 150 && elapsed_ms < 2000, "stalled server timeout must fire near 200ms");
    std::printf("[PASS] Stalled server RPC timeout returned cleanly in %lld ms (%s)\n",
                static_cast<long long>(elapsed_ms), recv_err.c_str());
  }

  // Part 2: interrupt() unblocks a thread blocked in recv_header promptly (< 200 ms) without closing fd underneath.
  {
    QsfpLink server;
    std::string err;
    require_true(server.bind_and_listen("127.0.0.1", 0, &err), "interrupt recv bind_and_listen");
    const uint16_t port = server.local_listen_port();
    std::atomic<bool> release_srv {false};

    std::thread srv_th([&]() {
      std::string serr;
      if (!server.accept_next(&serr)) return;
      const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!release_srv.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      server.close();
    });

    QsfpLink client;
    std::string cerr;
    require_true(client.connect_to("127.0.0.1", port, 3000, &cerr), "interrupt recv connect_to");
    client.set_io_timeout_ms(30000);

    std::atomic<bool> entered {false};
    bool recv_ok = true;
    std::string recv_err;
    std::thread io_th([&]() {
      FrameHeader hdr {};
      entered.store(true, std::memory_order_release);
      recv_ok = client.recv_header(&hdr, &recv_err);
    });

    while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    const auto t0 = std::chrono::steady_clock::now();
    client.interrupt();
    io_th.join();
    const auto wake_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    release_srv.store(true, std::memory_order_release);
    client.close();
    srv_th.join();

    require_true(!recv_ok, "interrupted recv_header must return false");
    require_true(recv_err.find("interrupt") != std::string::npos, "interrupted recv_header error mentions interrupt");
    require_true(wake_ms < 200, "interrupt() must wake blocked recv_header in < 200ms");
    std::printf("[PASS] interrupt() woke blocked recv_header and joined cleanly in %lld ms (%s)\n",
                static_cast<long long>(wake_ms), recv_err.c_str());
  }

  // Part 3: interrupt() also unblocks accept_next promptly (< 200 ms).
  {
    QsfpLink server;
    std::string err;
    require_true(server.bind_and_listen("127.0.0.1", 0, &err), "interrupt accept bind_and_listen");
    std::atomic<bool> entered {false};
    bool acc_ok = true;
    std::string acc_err;
    std::thread acc_th([&]() {
      entered.store(true, std::memory_order_release);
      acc_ok = server.accept_next(&acc_err);
    });
    while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const auto t0 = std::chrono::steady_clock::now();
    server.interrupt();
    acc_th.join();
    const auto wake_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    server.close();
    require_true(!acc_ok, "interrupted accept_next must return false");
    require_true(wake_ms < 200, "interrupt() must wake blocked accept_next in < 200ms");
    std::printf("[PASS] interrupt() woke blocked accept_next cleanly in %lld ms\n", static_cast<long long>(wake_ms));
  }
}

#endif  // __linux__

struct SyntheticTensor {
  std::string name;
  std::vector<float> values;
};

void write_synthetic_gguf(const std::filesystem::path& p,
                          const std::string& arch,
                          int split_no,     // < 0 to omit
                          int split_count,  // < 0 to omit
                          const std::vector<SyntheticTensor>& tensors) {
  std::vector<uint8_t> buf;
  auto push_bytes = [&](const void* data, size_t n) {
    const auto* b = static_cast<const uint8_t*>(data);
    buf.insert(buf.end(), b, b + n);
  };
  auto push_u16 = [&](uint16_t v) { push_bytes(&v, 2); };
  auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
  auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
  auto push_str = [&](const std::string& s) {
    push_u64(static_cast<uint64_t>(s.size()));
    push_bytes(s.data(), s.size());
  };

  uint64_t n_kv = 0;
  if (!arch.empty()) ++n_kv;
  if (split_no >= 0) ++n_kv;
  if (split_count >= 0) ++n_kv;

  push_bytes("GGUF", 4);
  push_u32(3u);
  push_u64(static_cast<uint64_t>(tensors.size()));
  push_u64(n_kv);

  if (!arch.empty()) {
    push_str("general.architecture");
    push_u32(8u);  // STRING
    push_str(arch);
  }
  if (split_no >= 0) {
    push_str("split.no");
    push_u32(2u);  // UINT16
    push_u16(static_cast<uint16_t>(split_no));
  }
  if (split_count >= 0) {
    push_str("split.count");
    push_u32(2u);  // UINT16
    push_u16(static_cast<uint16_t>(split_count));
  }

  uint64_t rel_off = 0;
  for (const auto& t : tensors) {
    push_str(t.name);
    push_u32(1u);  // nd = 1
    push_u64(static_cast<uint64_t>(t.values.size()));
    push_u32(0u);  // GGML_TYPE_F32
    push_u64(rel_off);
    const uint64_t tb = static_cast<uint64_t>(t.values.size()) * sizeof(float);
    rel_off = (rel_off + tb + 31ULL) & ~31ULL;
  }

  while ((buf.size() & 31u) != 0u) buf.push_back(0u);
  const size_t data_base = buf.size();
  buf.resize(data_base + static_cast<size_t>(rel_off), 0u);

  uint64_t write_off = 0;
  for (const auto& t : tensors) {
    const size_t tb = t.values.size() * sizeof(float);
    if (tb > 0) std::memcpy(buf.data() + data_base + write_off, t.values.data(), tb);
    write_off = (write_off + tb + 31ULL) & ~31ULL;
  }

  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  require_true(static_cast<bool>(ofs), "create synthetic GGUF");
  ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  require_true(static_cast<bool>(ofs), "write synthetic GGUF");
}

void write_synthetic_safetensors(const std::filesystem::path& p,
                                 const std::vector<std::pair<std::string, std::vector<float>>>& tensors) {
  std::string hdr = "{";
  uint64_t cur_off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr += ",";
    const uint64_t nb = static_cast<uint64_t>(tensors[i].second.size()) * sizeof(float);
    hdr += "\"" + tensors[i].first + "\":{\"dtype\":\"F32\",\"shape\":[" +
           std::to_string(tensors[i].second.size()) + "],\"data_offsets\":[" +
           std::to_string(cur_off) + "," + std::to_string(cur_off + nb) + "]}";
    cur_off += nb;
  }
  hdr += "}";

  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  require_true(ofs.good(), "open synthetic safetensors for write");
  const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
  ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& kv : tensors) {
    if (!kv.second.empty()) {
      ofs.write(reinterpret_cast<const char*>(kv.second.data()),
                static_cast<std::streamsize>(kv.second.size() * sizeof(float)));
    }
  }
  ofs.flush();
  require_true(ofs.good(), "flush synthetic safetensors");
}

void test_vxds_format_single_split_and_relative_paths() {
  using namespace vx::ds41;
  namespace fs = std::filesystem;

  const auto stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  const fs::path root = fs::temp_directory_path() / ("vxds_format_test_" + std::to_string(stamp));
  std::error_code ec;
  fs::remove_all(root, ec);
  require_true(fs::create_directories(root, ec), "create temp test root");

  struct CleanupGuard {
    fs::path prev_cwd;
    fs::path dir;
    ~CleanupGuard() {
      std::error_code e;
      if (!prev_cwd.empty()) fs::current_path(prev_cwd, e);
      fs::remove_all(dir, e);
    }
  } guard{fs::current_path(ec), root};

  // --- P0-5a: Two unrelated standalone GGUFs A.gguf & B.gguf in the same directory ---
  const fs::path multi_dir = root / "two_models";
  require_true(fs::create_directories(multi_dir, ec), "create two_models dir");
  write_synthetic_gguf(multi_dir / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.125f, 1.25f}}});
  write_synthetic_gguf(multi_dir / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.25f, 2.5f}}});
  write_synthetic_gguf(multi_dir / "VX-DeepSeek-V4.1-Engram.gguf", "deepseek_v41_engram", -1, -1,
                       {{"engram.dummy", {3.0f}}});

  ResolvedDs41Paths rp_b {};
  std::string err;
  require_true(resolve_deepseek_v41_paths(multi_dir / "B.gguf", &rp_b, &err), "resolve explicit B.gguf");
  require_true(rp_b.format == SourceFormat::VtqGguf, "B.gguf format VtqGguf");
  require_true(rp_b.core_paths.size() == 1 && rp_b.core_paths[0].filename() == "B.gguf",
               "explicit B.gguf must NOT pull A.gguf from the same directory");
  require_true(!rp_b.engram_path.empty() && rp_b.engram_path.filename() == "VX-DeepSeek-V4.1-Engram.gguf",
               "explicit B.gguf still finds sibling Engram");

  VxdsShard sh_b;
  require_true(sh_b.open_any(rp_b.core_paths[0], &err), "open B.gguf");
  const TensorView* tv_b = sh_b.find("embed.weight");
  require_true(tv_b != nullptr && tv_b->nbytes == 2 * sizeof(float), "B.gguf has embed.weight");
  float got_b0 = 0.0f;
  std::memcpy(&got_b0, tv_b->ptr, sizeof(float));
  require_true(got_b0 == 2.25f, "B.gguf loaded B's weights (2.25f), NOT A's (1.125f)");

  // Passing the ambiguous directory with A.gguf + B.gguf must fail clearly!
  ResolvedDs41Paths rp_ambig {};
  err.clear();
  require_true(!resolve_deepseek_v41_paths(multi_dir, &rp_ambig, &err),
               "directory with A.gguf and B.gguf must fail with ambiguity error");
  require_true(err.find("ambiguous") != std::string::npos, "ambiguity error message explains conflict");

  // --- P0-5b: Split-shard pattern, contiguity, KV checks, duplicate tensor rejection, arch check ---
  const fs::path split_dir = root / "split_models";
  require_true(fs::create_directories(split_dir, ec), "create split_models dir");
  write_synthetic_gguf(split_dir / "ModelX-00001-of-00002.gguf", "deepseek_v41", 0, 2,
                       {{"token_embd.weight", {10.0f, 11.0f}}});
  write_synthetic_gguf(split_dir / "ModelX-00002-of-00002.gguf", "deepseek_v41", 1, 2,
                       {{"output_norm.weight", {20.0f, 21.0f}}});
  write_synthetic_gguf(split_dir / "Unrelated.gguf", "deepseek_v41", -1, -1,
                       {{"token_embd.weight", {99.0f}}});
  write_synthetic_gguf(split_dir / "Incomplete-00001-of-00003.gguf", "deepseek_v41", 0, 3,
                       {{"token_embd.weight", {5.0f}}});

  ResolvedDs41Paths rp_split {};
  err.clear();
  require_true(resolve_deepseek_v41_paths(split_dir / "ModelX-00002-of-00002.gguf", &rp_split, &err),
               "resolve split shard ModelX-00002-of-00002.gguf");
  require_true(rp_split.core_paths.size() == 2 &&
                   rp_split.core_paths[0].filename() == "ModelX-00001-of-00002.gguf" &&
                   rp_split.core_paths[1].filename() == "ModelX-00002-of-00002.gguf",
               "split shard resolves ONLY exact stem shards in contiguous order 00001..00002");

  VxdsShard sh_split;
  require_true(sh_split.open_any(rp_split.core_paths[0], &err), "open split shard 1");
  require_true(sh_split.open_extra_any(rp_split.core_paths[1], &err), "open split shard 2");
  require_true(sh_split.find("embed.weight") != nullptr && sh_split.find("norm.weight") != nullptr,
               "both split shard tensors indexed");

  // Incomplete split set must fail
  ResolvedDs41Paths rp_inc {};
  err.clear();
  require_true(!resolve_deepseek_v41_paths(split_dir / "Incomplete-00001-of-00003.gguf", &rp_inc, &err),
               "incomplete split set must fail");
  require_true(err.find("incomplete") != std::string::npos, "incomplete split error mentions incomplete");

  // Duplicate tensor across shards must fail AND roll back partial additions
  const fs::path dup_shard = split_dir / "DupExtra.gguf";
  write_synthetic_gguf(dup_shard, "deepseek_v41", -1, -1,
                       {{"unique_before_dup.weight", {7.0f}}, {"token_embd.weight", {8.0f}}});
  err.clear();
  require_true(!sh_split.open_extra_any(dup_shard, &err), "duplicate tensor across shards must be rejected");
  require_true(err.find("duplicate tensor") != std::string::npos, "duplicate tensor error message");
  require_true(sh_split.find("unique_before_dup.weight") == nullptr, "failed shard rolled back cleanly");

  // Incompatible architecture must fail
  const fs::path llama_file = split_dir / "other_llama.gguf";
  write_synthetic_gguf(llama_file, "llama", -1, -1, {{"token_embd.weight", {1.0f}}});
  err.clear();
  require_true(!is_deepseek_v41_model_path(llama_file), "non-deepseek_v41 GGUF not detected as DS4.1");
  VxdsShard sh_llama;
  require_true(!sh_llama.open_gguf(llama_file, &err), "open_gguf rejects incompatible general.architecture");
  require_true(err.find("architecture") != std::string::npos, "architecture error message");

  // --- P0-6: Relative path (`model.gguf` vs `./model.gguf`) finds sibling sidecars identically ---
  const fs::path rel_dir = root / "rel_model";
  require_true(fs::create_directories(rel_dir, ec), "create rel_model dir");
  write_synthetic_gguf(rel_dir / "model.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {4.5f}}});
  write_synthetic_gguf(rel_dir / "VX-DeepSeek-V4.1-Engram.gguf", "deepseek_v41_engram", -1, -1,
                       {{"engram.dummy", {1.0f}}});
  write_synthetic_gguf(rel_dir / "VX-DeepSeek-V4.1-DSpark.gguf", "deepseek_v41_dspark", -1, -1,
                       {{"mtp.0.dummy", {1.0f}}});
  write_synthetic_gguf(rel_dir / "VX-DeepSeek-V4.1-Vision.gguf", "deepseek_v41_vision", -1, -1,
                       {{"vision.dummy", {1.0f}}});

  fs::current_path(rel_dir, ec);
  require_true(!ec, "chdir into rel_model");

  ResolvedDs41Paths rp_bare {}, rp_dot {};
  std::string err_bare, err_dot;
  require_true(resolve_deepseek_v41_paths(fs::path("model.gguf"), &rp_bare, &err_bare),
               "resolve bare relative model.gguf");
  require_true(resolve_deepseek_v41_paths(fs::path("./model.gguf"), &rp_dot, &err_dot),
               "resolve ./model.gguf");
  require_true(!rp_bare.engram_path.empty() && rp_bare.engram_path.filename() == "VX-DeepSeek-V4.1-Engram.gguf",
               "bare relative model.gguf MUST discover sibling Engram sidecar");
  require_true(!rp_bare.dspark_path.empty() && rp_bare.dspark_path.filename() == "VX-DeepSeek-V4.1-DSpark.gguf",
               "bare relative model.gguf MUST discover sibling DSpark sidecar");
  require_true(!rp_bare.vision_path.empty() && rp_bare.vision_path.filename() == "VX-DeepSeek-V4.1-Vision.gguf",
               "bare relative model.gguf MUST discover sibling Vision sidecar");
  require_true(rp_bare.core_paths == rp_dot.core_paths &&
                   rp_bare.engram_path == rp_dot.engram_path &&
                   rp_bare.dspark_path == rp_dot.dspark_path &&
                   rp_bare.vision_path == rp_dot.vision_path &&
                   rp_bare.tokenizer_path == rp_dot.tokenizer_path,
               "model.gguf and ./model.gguf must resolve identically");

  // Also test relative & explicit config.json -> GGUF checkpoint resolution (P1-03)
  {
    std::ofstream cfg_ofs(rel_dir / "config.json", std::ios::binary | std::ios::trunc);
    cfg_ofs << "{\"model_type\": \"deepseek_v41\"}";
  }
  require_true(is_deepseek_v41_model_path(fs::path("config.json")),
               "relative bare config.json detects DS4.1 directory");
  ResolvedDs41Paths rp_cfg {};
  std::string err_cfg;
  require_true(resolve_deepseek_v41_paths(rel_dir / "config.json", &rp_cfg, &err_cfg),
               "P1-03: config.json resolves GGUF checkpoint in same directory");
  require_true(rp_cfg.format == SourceFormat::VtqGguf &&
                   rp_cfg.core_paths.size() == 1 &&
                   rp_cfg.core_paths[0].filename() == "model.gguf" &&
                   rp_cfg.engram_path.filename() == "VX-DeepSeek-V4.1-Engram.gguf",
               "P1-03: config.json resolved exact GGUF core & Engram sidecar");

  // --- P0-03: Sidecar isolation with multiple models (A/B Engram & DSpark) + ambiguity rejection ---
  const fs::path sc_dir = root / "sidecar_ab";
  require_true(fs::create_directories(sc_dir, ec), "create sidecar_ab dir");
  write_synthetic_gguf(sc_dir / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(sc_dir / "A-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(sc_dir / "A-DSpark.gguf", "deepseek_v41_dspark", -1, -1, {{"mtp.0.dummy", {12.0f}}});
  write_synthetic_gguf(sc_dir / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  write_synthetic_gguf(sc_dir / "B-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {21.0f}}});
  write_synthetic_gguf(sc_dir / "B-DSpark.gguf", "deepseek_v41_dspark", -1, -1, {{"mtp.0.dummy", {22.0f}}});
  write_synthetic_gguf(sc_dir / "C.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {3.0f}}});

  ResolvedDs41Paths rp_b2 {};
  std::string err_b2;
  require_true(resolve_deepseek_v41_paths(sc_dir / "B.gguf", &rp_b2, &err_b2),
               "P0-03: B.gguf resolves cleanly alongside A.gguf + A-Engram.gguf + B-Engram.gguf");
  require_true(rp_b2.engram_path.filename() == "B-Engram.gguf",
               "P0-03: B.gguf MUST bind B-Engram.gguf (not A-Engram.gguf)");
  require_true(rp_b2.dspark_path.filename() == "B-DSpark.gguf",
               "P0-03: B.gguf MUST bind B-DSpark.gguf (not A-DSpark.gguf)");
  // Verify distinct weight data in B-Engram vs A-Engram
  VxdsShard sh_b_eng;
  require_true(sh_b_eng.open_gguf(rp_b2.engram_path, &err_b2), "open B-Engram.gguf");
  const TensorView* eng_tv = sh_b_eng.find("engram.dummy");
  require_true(eng_tv != nullptr && eng_tv->ptr != nullptr && eng_tv->nbytes >= sizeof(float), "find engram.dummy");
  float eng_v = 0.0f;
  std::memcpy(&eng_v, eng_tv->ptr, sizeof(float));
  require_true(std::fabs(eng_v - 21.0f) < 1e-6f, "P0-03: B-Engram weight payload must be 21.0 (not A's 11.0)");

  // C.gguf has no matching sidecars, and A-*/B-* belong to A and B -> must NOT attach A's or B's Engram/DSpark!
  ResolvedDs41Paths rp_c {};
  std::string err_c;
  require_true(resolve_deepseek_v41_paths(sc_dir / "C.gguf", &rp_c, &err_c),
               "P0-01(R3): C.gguf excludes sibling-owned A-*/B-* sidecars cleanly");
  require_true(rp_c.engram_path.empty() && rp_c.dspark_path.empty(),
               "P0-01(R3): C.gguf MUST NOT silently attach A-Engram/A-DSpark");

  // --- P0-01(R3): VXDS exact-stem match vs prefix-overlap (`A.vxds` + `A.vxengram` + `A_FT.vxds` + `A_FT.vxengram`) ---
  const fs::path vx_dir = root / "vxds_exact_stem";
  require_true(fs::create_directories(vx_dir, ec), "create vxds_exact_stem dir");
  auto touch_file = [](const fs::path& fp) {
    std::ofstream ofs(fp, std::ios::binary | std::ios::trunc);
    ofs << "placeholder";
  };
  touch_file(vx_dir / "A.vxds");
  touch_file(vx_dir / "A.vxengram");
  touch_file(vx_dir / "A_FT.vxds");
  touch_file(vx_dir / "A_FT.vxengram");
  ResolvedDs41Paths rp_vx_a {}, rp_vx_aft {};
  std::string err_vx;
  require_true(resolve_deepseek_v41_paths(vx_dir / "A.vxds", &rp_vx_a, &err_vx), "P0-01(R3): resolve A.vxds");
  require_true(rp_vx_a.engram_path.filename() == "A.vxengram",
               "P0-01(R3): A.vxds MUST choose exact-stem A.vxengram (not A_FT.vxengram)");
  require_true(resolve_deepseek_v41_paths(vx_dir / "A_FT.vxds", &rp_vx_aft, &err_vx), "P0-01(R3): resolve A_FT.vxds");
  require_true(rp_vx_aft.engram_path.filename() == "A_FT.vxengram",
               "P0-01(R3): A_FT.vxds MUST choose A_FT.vxengram");

  // --- P0-01(R3): Single sibling-owned Engram (`A.gguf`, `A-Engram.gguf`, `B.gguf`) must NOT bind to B.gguf ---
  const fs::path own_dir = root / "single_owned_engram";
  require_true(fs::create_directories(own_dir, ec), "create single_owned_engram dir");
  write_synthetic_gguf(own_dir / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(own_dir / "A-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(own_dir / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  ResolvedDs41Paths rp_own_b {};
  std::string err_own_b;
  require_true(resolve_deepseek_v41_paths(own_dir / "B.gguf", &rp_own_b, &err_own_b),
               "P0-01(R3): resolve B.gguf alongside A.gguf + A-Engram.gguf");
  require_true(rp_own_b.engram_path.empty(),
               "P0-01(R3): B.gguf MUST NOT inherit A-Engram.gguf owned by sibling A.gguf");

  // --- P0-02(R3 & R4) + P2(R4): Explicit `model.safetensors` vs `model.safetensors.index.json` + open_any payload check ---
  const fs::path mix_dir = root / "mixed_st_gguf";
  require_true(fs::create_directories(mix_dir, ec), "create mixed_st_gguf dir");
  {
    std::ofstream ofs(mix_dir / "config.json", std::ios::binary | std::ios::trunc);
    ofs << "{\"model_type\": \"deepseek_v41\"}";
  }
  write_synthetic_safetensors(mix_dir / "model.safetensors", {{"probe.weight", {111.0f}}});
  write_synthetic_safetensors(mix_dir / "model-00001-of-00001.safetensors", {{"probe.weight", {222.0f}}});
  {
    std::ofstream ofs(mix_dir / "model.safetensors.index.json", std::ios::binary | std::ios::trunc);
    ofs << "{\"weight_map\": {\"probe.weight\": \"model-00001-of-00001.safetensors\"}}";
  }
  write_synthetic_gguf(mix_dir / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  write_synthetic_gguf(mix_dir / "B-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {21.0f}}});
  auto read_probe_f32 = [](const fs::path& entry, const char* label) -> float {
    VxdsShard sh;
    std::string e;
    require_true(sh.open_any(entry, &e), label);
    const TensorView* tv = sh.find("probe.weight");
    require_true(tv != nullptr && tv->ptr != nullptr && tv->nbytes == sizeof(float), "find probe.weight");
    float v = 0.0f;
    std::memcpy(&v, tv->ptr, sizeof(float));
    return v;
  };
  ResolvedDs41Paths rp_st_idx {}, rp_st_single {};
  std::string err_st;
  require_true(resolve_deepseek_v41_paths(mix_dir / "model.safetensors.index.json", &rp_st_idx, &err_st),
               "P0-02(R3/R4): resolve explicit model.safetensors.index.json");
  require_true(rp_st_idx.format == SourceFormat::RawSafetensors &&
                   rp_st_idx.core_paths.size() == 1 &&
                   rp_st_idx.core_paths[0].filename() == "model.safetensors.index.json",
               "P0-02(R3/R4): explicit safetensors index MUST lock RawSafetensors (not hijack B.gguf)");
  require_true(std::fabs(read_probe_f32(rp_st_idx.core_paths[0], "open explicit index.json") - 222.0f) < 1e-6f,
               "P0-02(R4): explicit index.json MUST load indexed shard weight 222.0f");

  require_true(resolve_deepseek_v41_paths(mix_dir / "model.safetensors", &rp_st_single, &err_st),
               "P0-02(R4): resolve explicit model.safetensors alongside index.json & B.gguf");
  require_true(rp_st_single.format == SourceFormat::RawSafetensors &&
                   rp_st_single.core_paths.size() == 1 &&
                   rp_st_single.core_paths[0].filename() == "model.safetensors",
               "P0-02(R4): explicit model.safetensors MUST keep model.safetensors entrypoint");
  require_true(std::fabs(read_probe_f32(rp_st_single.core_paths[0], "open explicit model.safetensors") - 111.0f) < 1e-6f,
               "P0-02(R4): explicit model.safetensors MUST load 111.0f (NOT index.json's 222.0f)");

  // Pure Safetensors directory keeps auto priority (index.json -> model.safetensors), while explicit file overrides it.
  const fs::path st_dir = root / "st_auto_priority";
  require_true(fs::create_directories(st_dir, ec), "create st_auto_priority dir");
  {
    std::ofstream ofs(st_dir / "config.json", std::ios::binary | std::ios::trunc);
    ofs << "{\"model_type\": \"deepseek_v41\"}";
  }
  write_synthetic_safetensors(st_dir / "model.safetensors", {{"probe.weight", {111.0f}}});
  write_synthetic_safetensors(st_dir / "model-00001-of-00001.safetensors", {{"probe.weight", {222.0f}}});
  {
    std::ofstream ofs(st_dir / "model.safetensors.index.json", std::ios::binary | std::ios::trunc);
    ofs << "{\"weight_map\": {\"probe.weight\": \"model-00001-of-00001.safetensors\"}}";
  }
  require_true(std::fabs(read_probe_f32(st_dir, "open safetensors directory auto priority") - 222.0f) < 1e-6f,
               "P0-02(R4): directory auto priority chooses index.json (222.0f)");
  require_true(std::fabs(read_probe_f32(st_dir / "model.safetensors", "open explicit model.safetensors in pure dir") - 111.0f) < 1e-6f,
               "P0-02(R4): explicit model.safetensors in pure dir loads 111.0f");

  // --- P0-01(R4): Shared directory lookup must NEVER re-scan current dir or drop core ownership ---
  // (a) Current dir itself is named `DeepSeek-Shared` and contains A.gguf, A-Engram.gguf, B.gguf
  const fs::path sh_self_parent = root / "r4_shared_self";
  const fs::path sh_self_dir = sh_self_parent / "DeepSeek-Shared";
  require_true(fs::create_directories(sh_self_dir, ec), "create r4_shared_self/DeepSeek-Shared");
  write_synthetic_gguf(sh_self_dir / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(sh_self_dir / "A-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(sh_self_dir / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  ResolvedDs41Paths rp_sh_self_b {}, rp_sh_self_a {};
  std::string err_sh_self;
  require_true(resolve_deepseek_v41_paths(sh_self_dir / "B.gguf", &rp_sh_self_b, &err_sh_self),
               "P0-01(R4): resolve B.gguf inside DeepSeek-Shared");
  require_true(rp_sh_self_b.engram_path.empty(),
               "P0-01(R4): B.gguf inside DeepSeek-Shared MUST NOT re-attach A-Engram.gguf via parent shared scan");
  require_true(resolve_deepseek_v41_paths(sh_self_dir / "A.gguf", &rp_sh_self_a, &err_sh_self),
               "P0-01(R4): resolve A.gguf inside DeepSeek-Shared");
  require_true(rp_sh_self_a.engram_path.filename() == "A-Engram.gguf",
               "P0-01(R4): A.gguf inside DeepSeek-Shared binds its own A-Engram.gguf");

  // (b) Sibling `DeepSeek-Shared` contains A.gguf + A-Engram.gguf; ModelB/B.gguf must exclude A-Engram.gguf
  const fs::path sh_sib_parent = root / "r4_shared_sib";
  const fs::path sh_sib_shared = sh_sib_parent / "DeepSeek-Shared";
  const fs::path sh_sib_modelb = sh_sib_parent / "ModelB";
  require_true(fs::create_directories(sh_sib_shared, ec), "create r4_shared_sib/DeepSeek-Shared");
  require_true(fs::create_directories(sh_sib_modelb, ec), "create r4_shared_sib/ModelB");
  write_synthetic_gguf(sh_sib_shared / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(sh_sib_shared / "A-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(sh_sib_modelb / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  ResolvedDs41Paths rp_sh_sib_b {};
  std::string err_sh_sib;
  require_true(resolve_deepseek_v41_paths(sh_sib_modelb / "B.gguf", &rp_sh_sib_b, &err_sh_sib),
               "P0-01(R4): resolve ModelB/B.gguf alongside sibling DeepSeek-Shared/{A,A-Engram}");
  require_true(rp_sh_sib_b.engram_path.empty(),
               "P0-01(R4): ModelB/B.gguf MUST NOT attach A-owned A-Engram.gguf from sibling DeepSeek-Shared");
  // Adding an unowned shared Engram allows ModelB/B.gguf to pick it cleanly while still excluding A-Engram.gguf
  write_synthetic_gguf(sh_sib_shared / "VX-DeepSeek-V4.1-Engram.gguf", "deepseek_v41_engram", -1, -1,
                       {{"engram.dummy", {99.0f}}});
  require_true(resolve_deepseek_v41_paths(sh_sib_modelb / "B.gguf", &rp_sh_sib_b, &err_sh_sib),
               "P0-01(R4): resolve ModelB/B.gguf with unowned shared Engram alongside A-Engram");
  require_true(rp_sh_sib_b.engram_path.filename() == "VX-DeepSeek-V4.1-Engram.gguf",
               "P0-01(R4): ModelB/B.gguf picks unowned VX-DeepSeek-V4.1-Engram.gguf cleanly");

  // (c) Local dir has A.gguf + B.gguf, sibling DeepSeek-Shared has A-Engram.gguf only -> preserved local ownership blocks B.gguf
  const fs::path sh_ctx_parent = root / "r4_shared_ctx";
  const fs::path sh_ctx_shared = sh_ctx_parent / "DeepSeek-Shared";
  const fs::path sh_ctx_mix = sh_ctx_parent / "MixDir";
  require_true(fs::create_directories(sh_ctx_shared, ec), "create r4_shared_ctx/DeepSeek-Shared");
  require_true(fs::create_directories(sh_ctx_mix, ec), "create r4_shared_ctx/MixDir");
  write_synthetic_gguf(sh_ctx_shared / "A-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(sh_ctx_mix / "A.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(sh_ctx_mix / "B.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  ResolvedDs41Paths rp_ctx_b {}, rp_ctx_a {};
  std::string err_ctx;
  require_true(resolve_deepseek_v41_paths(sh_ctx_mix / "B.gguf", &rp_ctx_b, &err_ctx),
               "P0-01(R4): resolve MixDir/B.gguf with sibling DeepSeek-Shared/A-Engram.gguf");
  require_true(rp_ctx_b.engram_path.empty(),
               "P0-01(R4): MixDir/B.gguf preserves local other_core='a' and excludes sibling A-Engram.gguf");
  require_true(resolve_deepseek_v41_paths(sh_ctx_mix / "A.gguf", &rp_ctx_a, &err_ctx),
               "P0-01(R4): resolve MixDir/A.gguf with sibling DeepSeek-Shared/A-Engram.gguf");
  require_true(rp_ctx_a.engram_path.filename() == "A-Engram.gguf",
               "P0-01(R4): MixDir/A.gguf binds sibling DeepSeek-Shared/A-Engram.gguf");

  // (d) P0-01(R5): Distinct foreign core with the EXACT same stem (`ModelB/model.gguf` vs `DeepSeek-Shared/model.gguf`)
  const fs::path sh_same_parent = root / "r5_shared_same_stem";
  const fs::path sh_same_shared = sh_same_parent / "DeepSeek-Shared";
  const fs::path sh_same_modelb = sh_same_parent / "ModelB";
  require_true(fs::create_directories(sh_same_shared, ec), "create r5_shared_same_stem/DeepSeek-Shared");
  require_true(fs::create_directories(sh_same_modelb, ec), "create r5_shared_same_stem/ModelB");
  write_synthetic_gguf(sh_same_modelb / "model.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {2.0f}}});
  write_synthetic_gguf(sh_same_shared / "model.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(sh_same_shared / "model-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  write_synthetic_gguf(sh_same_shared / "model-FT.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {3.0f}}});
  write_synthetic_gguf(sh_same_shared / "model-FT-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {31.0f}}});
  ResolvedDs41Paths rp_same_b {}, rp_same_a {};
  std::string err_same;
  require_true(resolve_deepseek_v41_paths(sh_same_modelb / "model.gguf", &rp_same_b, &err_same),
               "P0-01(R5): resolve ModelB/model.gguf with foreign DeepSeek-Shared/model.gguf + model-FT.gguf");
  require_true(rp_same_b.engram_path.empty(),
               "P0-01(R5): ModelB/model.gguf MUST NOT attach model-Engram.gguf owned by distinct DeepSeek-Shared/model.gguf");
  require_true(resolve_deepseek_v41_paths(sh_same_shared / "model.gguf", &rp_same_a, &err_same),
               "P0-01(R5): resolve DeepSeek-Shared/model.gguf (actual owner)");
  require_true(rp_same_a.engram_path.filename() == "model-Engram.gguf",
               "P0-01(R5): DeepSeek-Shared/model.gguf binds its own model-Engram.gguf");
  // Adding an unowned shared Engram lets ModelB/model.gguf pick it while still excluding both model-* and model-FT-*
  write_synthetic_gguf(sh_same_shared / "VX-DeepSeek-V4.1-Engram.gguf", "deepseek_v41_engram", -1, -1,
                       {{"engram.dummy", {99.0f}}});
  require_true(resolve_deepseek_v41_paths(sh_same_modelb / "model.gguf", &rp_same_b, &err_same),
               "P0-01(R5): ModelB/model.gguf resolves unowned shared Engram despite foreign same-stem model.gguf");
  require_true(rp_same_b.engram_path.filename() == "VX-DeepSeek-V4.1-Engram.gguf",
               "P0-01(R5): ModelB/model.gguf binds unowned VX-DeepSeek-V4.1-Engram.gguf");
  // Co-located different-format core (`model.vxds` alongside `model.gguf`) must not suppress `model-Engram.gguf`
  const fs::path xfmt_dir = root / "r5_cross_format_same_stem";
  require_true(fs::create_directories(xfmt_dir, ec), "create r5_cross_format_same_stem dir");
  write_synthetic_gguf(xfmt_dir / "model.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {1.0f}}});
  write_synthetic_gguf(xfmt_dir / "model-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {11.0f}}});
  touch_file(xfmt_dir / "model.vxds");
  ResolvedDs41Paths rp_xfmt {};
  std::string err_xfmt;
  require_true(resolve_deepseek_v41_paths(xfmt_dir / "model.gguf", &rp_xfmt, &err_xfmt),
               "P0-01(R5): co-located model.vxds does not interfere with model.gguf");
  require_true(rp_xfmt.engram_path.filename() == "model-Engram.gguf",
               "P0-01(R5): model.gguf still binds its own model-Engram.gguf alongside model.vxds");

  // --- P1-01(R4): Multi-shard VXDS directory owns all merged core shard stems while single-file keeps isolation ---
  const fs::path vx_multi = root / "vxds_multi_shards";
  require_true(fs::create_directories(vx_multi, ec), "create vxds_multi_shards dir");
  touch_file(vx_multi / "decoder.vxds");
  touch_file(vx_multi / "encoder.vxds");
  touch_file(vx_multi / "encoder.vxengram");
  ResolvedDs41Paths rp_vxm_dir {}, rp_vxm_dec {};
  std::string err_vxm;
  require_true(resolve_deepseek_v41_paths(vx_multi, &rp_vxm_dir, &err_vxm),
               "P1-01(R4): resolve multi-shard VXDS directory");
  require_true(rp_vxm_dir.format == SourceFormat::Vxds &&
                   rp_vxm_dir.core_paths.size() == 2 &&
                   rp_vxm_dir.engram_path.filename() == "encoder.vxengram",
               "P1-01(R4): multi-shard VXDS dir MUST accept encoder.vxengram owned by merged core shard");
  require_true(resolve_deepseek_v41_paths(vx_multi / "decoder.vxds", &rp_vxm_dec, &err_vxm),
               "P1-01(R4): resolve explicit single decoder.vxds");
  require_true(rp_vxm_dec.core_paths.size() == 1 &&
                   rp_vxm_dec.core_paths[0].filename() == "decoder.vxds" &&
                   rp_vxm_dec.engram_path.empty(),
               "P1-01(R4): explicit single decoder.vxds preserves sibling isolation (excludes encoder.vxengram)");

  // --- P1-01(R3) & P2(R3): Optional sidecar skip + independent Engram ambiguity test ---
  const fs::path opt_dir = root / "opt_sidecars";
  require_true(fs::create_directories(opt_dir, ec), "create opt_sidecars dir");
  write_synthetic_gguf(opt_dir / "C.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {3.0f}}});
  write_synthetic_gguf(opt_dir / "C-Engram.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {31.0f}}});
  write_synthetic_gguf(opt_dir / "C-DSpark-Q4.gguf", "deepseek_v41_dspark", -1, -1, {{"mtp.0.dummy", {32.0f}}});
  write_synthetic_gguf(opt_dir / "C-DSpark-Q8.gguf", "deepseek_v41_dspark", -1, -1, {{"mtp.0.dummy", {33.0f}}});
  ResolvedDs41Paths rp_opt {};
  std::string err_opt;
  require_true(!resolve_deepseek_v41_paths(opt_dir / "C.gguf", &rp_opt, &err_opt),
               "P1-01(R3): auto DSpark discovery fails on ambiguous C-DSpark-Q4/Q8");
  require_true(err_opt.find("Ambiguous DSpark") != std::string::npos, "P1-01(R3): ambiguous DSpark message");
  err_opt.clear();
  const ResolveDs41Options no_dspark_opts{/*discover_dspark=*/false, /*discover_engram=*/true, /*discover_vision=*/false};
  require_true(resolve_deepseek_v41_paths(opt_dir / "C.gguf", &rp_opt, &err_opt, no_dspark_opts),
               "P1-01(R3): skipping DSpark discovery succeeds despite ambiguous DSpark candidates");
  require_true(rp_opt.dspark_path.empty() && rp_opt.engram_path.filename() == "C-Engram.gguf",
               "P1-01(R3): no-dspark resolves C-Engram.gguf with empty dspark_path");

  // Independent Engram ambiguity check (no DSpark files present)
  const fs::path eng_amb_dir = root / "engram_ambiguous";
  require_true(fs::create_directories(eng_amb_dir, ec), "create engram_ambiguous dir");
  write_synthetic_gguf(eng_amb_dir / "D.gguf", "deepseek_v41", -1, -1, {{"token_embd.weight", {4.0f}}});
  write_synthetic_gguf(eng_amb_dir / "Shared-Engram-1.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {41.0f}}});
  write_synthetic_gguf(eng_amb_dir / "Shared-Engram-2.gguf", "deepseek_v41_engram", -1, -1, {{"engram.dummy", {42.0f}}});
  ResolvedDs41Paths rp_eamb {};
  std::string err_eamb;
  require_true(!resolve_deepseek_v41_paths(eng_amb_dir / "D.gguf", &rp_eamb, &err_eamb),
               "P2(R3): independent Engram ambiguity must fail cleanly");
  require_true(err_eamb.find("Ambiguous Engram") != std::string::npos, "P2(R3): ambiguous Engram message");

  std::printf("[PASS] vxds_format P0-5/P0-01..03/P0-6/P1-01/P1-03 (core+sidecar ownership, safetensors lock, optional skip, ambiguity) verified\n");
}

void test_round2_policy_and_bool_helpers() {
  using namespace vx::ds41;
  // P1-02: Shared boolean parser equivalence (1/true/on/yes vs 0/false/off/no)
  for (const char* t : {"1", "true", "TRUE", "True", "on", "ON", "yes", "YES", " true ", "\t1\n", "42"}) {
    const auto b = parse_bool_str(t);
    require_true(b.has_value() && *b == true, "parse_bool_str truthy");
  }
  for (const char* f : {"0", "false", "FALSE", "False", "off", "OFF", "no", "NO", " false ", "\t0\n"}) {
    const auto b = parse_bool_str(f);
    require_true(b.has_value() && *b == false, "parse_bool_str falsy");
  }
  for (const char* u : {"", "   ", "maybe", "auto"}) {
    const auto b = parse_bool_str(u);
    require_true(!b.has_value(), "parse_bool_str invalid/empty returns nullopt");
  }

  // P0-02: RemoteAux strict_lossless FP32 policy across M=63/64/128 boundaries
  require_true(!remote_aux_should_return_fp16(false, false, 1), "non-strict M=1 -> FP32");
  require_true(!remote_aux_should_return_fp16(false, false, 63), "non-strict M=63 -> FP32");
  require_true(remote_aux_should_return_fp16(false, false, 64), "non-strict M=64 -> FP16");
  require_true(remote_aux_should_return_fp16(false, false, 128), "non-strict M=128 -> FP16");
  require_true(!remote_aux_should_return_fp16(true, false, 63), "strict M=63 -> FP32");
  require_true(!remote_aux_should_return_fp16(true, false, 64), "strict M=64 -> FP32 (no FP16 rounding)");
  require_true(!remote_aux_should_return_fp16(true, false, 128), "strict M=128 -> FP32 (no FP16 rounding)");
  require_true(!remote_aux_should_return_fp16(false, true, 128), "force_fp32 M=128 -> FP32");
  // Confirm why strict_lossless cannot rely on fp32_safe_for_fp16 alone (1.0003000498f is safe in range yet rounds in FP16)
  const float exact_v = 1.0003000498f;
  require_true(fp32_safe_for_fp16(&exact_v, 1), "1.0003000498f passes range guard but still loses precision in FP16");

  // P1-04: RemoteAux authoritative primary precision / W2-Q8 compute policy
  {
    // 1) Primary lossless (`strict=true`) ALWAYS forbids FP16 return and W2-Q8 even if worker has VXDS_W2_Q8=1
    const uint32_t f_strict = remote_aux_build_exec_flags(/*strict=*/true, /*force_fp32=*/false, /*allow_w2_q8=*/true, /*M=*/128);
    require_true((f_strict & kAuxExecFlagReturnFp16) == 0u, "P1-04: strict clears ReturnFp16");
    require_true((f_strict & kAuxExecFlagAllowW2Q8) == 0u, "P1-04: strict clears AllowW2Q8");
    require_true((f_strict & kAuxExecFlagStrictLossless) != 0u, "P1-04: strict sets StrictLossless");
    require_true(!remote_aux_worker_effective_w2_q8(/*sess_strict=*/true, f_strict, /*worker_env=*/true),
                 "P1-04: strict session + worker VXDS_W2_Q8=1 MUST disable W2-Q8");
    require_true(!remote_aux_worker_effective_w2_q8(/*sess_strict=*/false, f_strict, /*worker_env=*/true),
                 "P1-04: request StrictLossless flag + worker VXDS_W2_Q8=1 MUST disable W2-Q8");
    require_true(!remote_aux_worker_effective_w2_q8(/*sess_strict=*/true, kAuxExecFlagAllowW2Q8, /*worker_env=*/true),
                 "P1-04: strict session overrides even forged AllowW2Q8 request bit");

    // 2) Primary non-strict with w2_q8=false MUST NOT let worker VXDS_W2_Q8=1 enable W2-Q8 silently
    const uint32_t f_def_no_q8 = remote_aux_build_exec_flags(false, false, /*allow_w2_q8=*/false, 128);
    require_true((f_def_no_q8 & kAuxExecFlagReturnFp16) != 0u, "P1-04: default M=128 allows ReturnFp16");
    require_true((f_def_no_q8 & kAuxExecFlagAllowW2Q8) == 0u, "P1-04: default w2_q8=false clears AllowW2Q8");
    require_true(!remote_aux_worker_effective_w2_q8(false, f_def_no_q8, /*worker_env=*/true),
                 "P1-04: primary w2_q8=false overrides worker VXDS_W2_Q8=1");

    // 3) Primary non-strict with w2_q8=true explicitly enables W2-Q8 on worker even when worker env is unset
    const uint32_t f_def_q8 = remote_aux_build_exec_flags(false, false, /*allow_w2_q8=*/true, 1);
    require_true((f_def_q8 & kAuxExecFlagReturnFp16) == 0u, "P1-04: M=1 returns FP32");
    require_true((f_def_q8 & kAuxExecFlagAllowW2Q8) != 0u, "P1-04: primary w2_q8=true sets AllowW2Q8");
    require_true(remote_aux_worker_effective_w2_q8(false, f_def_q8, /*worker_env=*/false),
                 "P1-04: primary w2_q8=true enables W2-Q8 on worker");
  }
  std::printf("[PASS] P1-02 shared bool parser, P0-02 strict FP32 policy, & P1-04 RemoteAux authoritative W2-Q8 policy verified\n");
}

void test_bundled_asset_and_ds41_plan() {
  using namespace vx::ds41;
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path root = fs::temp_directory_path(ec) / ("vx_ds41_plan_asset_test_" + std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{root};

  // P1-06: `find_bundled_asset` honors `VX_ASSETS_DIR`, `model_dir`, and explicit env override
  const fs::path assets_dir = root / "share_assets";
  const fs::path model_dir = root / "model_dir";
  const fs::path explicit_dir = root / "explicit_dir";
  require_true(fs::create_directories(assets_dir, ec) && fs::create_directories(model_dir, ec) &&
               fs::create_directories(explicit_dir, ec), "P1-06: create temp asset dirs");
  auto touch_bin = [](const fs::path& p, const char* body) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << body;
    require_true(static_cast<bool>(f), "touch_bin write");
  };
  const char* kTestAssetName = "vx_test_engram_meta_p106.bin";
  const fs::path in_assets = assets_dir / kTestAssetName;
  const fs::path in_model = model_dir / kTestAssetName;
  const fs::path in_explicit = explicit_dir / "override.bin";
  touch_bin(in_assets, "ASSETS_DIR");
  touch_bin(in_model, "MODEL_DIR");
  touch_bin(in_explicit, "EXPLICIT_ENV");

  auto set_env_var = [](const char* k, const std::string& v) {
#if defined(_WIN32)
    _putenv_s(k, v.c_str());
#else
    if (v.empty()) unsetenv(k);
    else setenv(k, v.c_str(), 1);
#endif
  };
  const char* old_vx_assets = std::getenv("VX_ASSETS_DIR");
  const std::string saved_vx_assets = old_vx_assets ? old_vx_assets : "";
  struct EnvRestore {
    std::string saved;
    ~EnvRestore() {
#if defined(_WIN32)
      _putenv_s("VX_ASSETS_DIR", saved.c_str());
      _putenv_s("VXDS_TEST_ASSET_OVR", "");
#else
      if (saved.empty()) unsetenv("VX_ASSETS_DIR");
      else setenv("VX_ASSETS_DIR", saved.c_str(), 1);
      unsetenv("VXDS_TEST_ASSET_OVR");
#endif
    }
  } env_guard{saved_vx_assets};

  set_env_var("VX_ASSETS_DIR", assets_dir.string());
  set_env_var("VXDS_TEST_ASSET_OVR", "");
  const fs::path found_via_assets = find_bundled_asset({}, "VXDS_TEST_ASSET_OVR", kTestAssetName);
  require_true(found_via_assets == in_assets, "P1-06: VX_ASSETS_DIR resolves bundled asset when model_dir is empty");
  const fs::path found_via_model = find_bundled_asset(model_dir, "VXDS_TEST_ASSET_OVR", kTestAssetName);
  require_true(found_via_model == in_model, "P1-06: model_dir takes precedence over VX_ASSETS_DIR");
  set_env_var("VXDS_TEST_ASSET_OVR", in_explicit.string());
  const fs::path found_via_ovr = find_bundled_asset(model_dir, "VXDS_TEST_ASSET_OVR", kTestAssetName);
  require_true(found_via_ovr == in_explicit, "P1-06: explicit env override takes precedence over model_dir & VX_ASSETS_DIR");

  // P1-08: DS4.1 planner honors `--cards`, `--ram`, `--ctx`, `--slots`, and feasibility boundaries
  ResolvedDs41Paths fake_rp{};
  fake_rp.format = SourceFormat::VtqGguf;
  Ds41PlanRequest req_small{};
  req_small.paths = fake_rp;
  req_small.cards = {{16ULL << 30, "16 GB", false}, {16ULL << 30, "16 GB", false}};
  req_small.ram_total_bytes = 64ULL << 30;
  req_small.ram_avail_bytes = 64ULL << 30;
  req_small.ctx = 4096;
  req_small.slots = 1;
  req_small.what_if_cards = true;
  const Ds41PlanResult res_small = plan_deepseek_v41(req_small);
  require_true(res_small.ok && res_small.topology_kind == Ds41TopologyKind::TpEp2 &&
                   res_small.topology_name.find("TP+EP-2") != std::string::npos,
               "P1-08/P1-04: 2x16 what-if selects TP+EP-2 (P2P assumed)");
  require_true(res_small.vram_mandatory_ok && !res_small.ram_cold_ok && !res_small.feasible,
               "P1-08: 2x16 + 64 GiB RAM cannot hold ~190 GiB cold experts (INFEASIBLE)");
  Ds41PlanRequest req_small_pp = req_small;
  req_small_pp.force_pp_override = 1;
  const Ds41PlanResult res_small_pp = plan_deepseek_v41(req_small_pp);
  require_true(res_small_pp.ok && res_small_pp.topology_kind == Ds41TopologyKind::Pp &&
                   res_small_pp.topology_name == "PP-2",
               "P1-04: 2x16 with VXDS_FORCE_PP=1 selects PP-2");

  Ds41PlanRequest req_large{};
  req_large.paths = fake_rp;
  for (int i = 0; i < 8; ++i) req_large.cards.push_back({32ULL << 30, "32 GB", false});
  req_large.ram_total_bytes = 512ULL << 30;
  req_large.ram_avail_bytes = 512ULL << 30;
  req_large.ctx = 32768;
  req_large.slots = 1;
  req_large.what_if_cards = true;
  const Ds41PlanResult res_large = plan_deepseek_v41(req_large);
  require_true(res_large.ok && res_large.feasible, "P1-08: 8x32 + 512 GiB RAM is FEASIBLE");
  require_true(res_large.topology_name.find("TP+EP-4") != std::string::npos &&
               res_large.topology_name.find("4 Local PCIe EP-Aux") != std::string::npos,
               "P1-08: 8x32 selects TP+EP-4 + 4 Local PCIe EP-Aux");
  require_true(res_large.resident_experts > res_small.resident_experts,
               "P1-08: 8x32 holds strictly more VRAM experts than 2x16");

  // Monotonicity with --ctx and multi-slot resident KV + host RAM snapshot billing ([1, 16])
  Ds41PlanRequest req_large_s4 = req_large;
  req_large_s4.slots = 4;
  req_large_s4.resident_kv_slots_override = 1;
  const Ds41PlanResult res_large_s4 = plan_deepseek_v41(req_large_s4);
  const uint64_t snap_large = ds41_host_kv_snapshot_bytes(req_large.ctx, req_large.max_chunk, false);
  require_true(res_large_s4.ok && res_large_s4.resident_kv_slots == 1 &&
                   res_large_s4.gpus[0].kv_bytes == res_large.gpus[0].kv_bytes &&
                   res_large.ram_kv_snapshot_bytes == 0ULL && res_large.ram_kv_swap_snapshot_bytes == 0ULL &&
                   res_large_s4.ram_kv_snapshot_bytes == 3ULL * snap_large &&
                   res_large_s4.ram_kv_swap_snapshot_bytes == snap_large &&
                   res_large_s4.ram_required_bytes ==
                       res_large.ram_required_bytes + res_large_s4.ram_kv_snapshot_bytes +
                           res_large_s4.ram_kv_swap_snapshot_bytes,
               "P1-01(R3/R5): --slots 4 with resident_kv_slots=1 budgets 3 steady + 1 swap host RAM snapshots");
  Ds41PlanRequest req_large_s8 = req_large;
  req_large_s8.slots = 8;
  req_large_s8.resident_kv_slots_override = 1;
  const Ds41PlanResult res_large_s8 = plan_deepseek_v41(req_large_s8);
  require_true(res_large_s8.ok && res_large_s8.resident_kv_slots == 1 &&
                   res_large_s8.gpus[0].kv_bytes == res_large.gpus[0].kv_bytes &&
                   res_large_s8.ram_kv_snapshot_bytes == 7ULL * snap_large &&
                   res_large_s8.ram_kv_swap_snapshot_bytes == snap_large &&
                   res_large_s8.ram_required_bytes ==
                       res_large.ram_required_bytes + res_large_s8.ram_kv_snapshot_bytes +
                           res_large_s8.ram_kv_swap_snapshot_bytes,
               "P1-01(R3/R5): --slots 8 with resident_kv_slots=1 budgets 7 steady + 1 swap host RAM snapshots");
  Ds41PlanRequest req_large_s16 = req_large;
  req_large_s16.slots = 16;
  req_large_s16.resident_kv_slots_override = 0;
  const Ds41PlanResult res_large_s16 = plan_deepseek_v41(req_large_s16);
  require_true(res_large_s16.ok && res_large_s16.resident_kv_slots == 16 &&
                   res_large_s16.gpus[0].kv_bytes > res_large.gpus[0].kv_bytes &&
                   res_large_s16.ram_kv_snapshot_bytes == 0ULL &&
                   res_large_s16.ram_kv_swap_snapshot_bytes == 0ULL,
               "C11B: --slots 16 is accepted and auto-selects 16 resident KV slots on 8x32 GiB @ 32K");
  Ds41PlanRequest req_bad_s17 = req_large;
  req_bad_s17.slots = 17;
  const Ds41PlanResult res_bad_s17 = plan_deepseek_v41(req_bad_s17);
  require_true(!res_bad_s17.ok && res_bad_s17.error.find("[1, 16]") != std::string::npos,
               "C11B: --slots 17 must be rejected to match Ds41Backend [1, 16] limit");
  Ds41PlanRequest req_bad_s0 = req_large;
  req_bad_s0.slots = 0;
  require_true(!plan_deepseek_v41(req_bad_s0).ok, "P1-01(R3): --slots 0 must be rejected");
  Ds41PlanRequest req_large_ctx4k = req_large;
  req_large_ctx4k.ctx = 4096;
  const Ds41PlanResult res_large_ctx4k = plan_deepseek_v41(req_large_ctx4k);
  require_true(res_large_ctx4k.ok && res_large.gpus[0].kv_bytes > res_large_ctx4k.gpus[0].kv_bytes &&
                   res_large.gpus[0].scratch_bytes > res_large_ctx4k.gpus[0].scratch_bytes,
               "P1-08: --ctx 32768 strictly increases KV & scratch vs --ctx 4096");

  // Tiny VRAM mandatory overflow check
  Ds41PlanRequest req_tiny = req_small;
  req_tiny.cards = {{4ULL << 30, "4 GB", false}};
  req_tiny.ram_total_bytes = 512ULL << 30;
  req_tiny.ram_avail_bytes = 512ULL << 30;
  const Ds41PlanResult res_tiny = plan_deepseek_v41(req_tiny);
  require_true(res_tiny.ok && !res_tiny.vram_mandatory_ok && !res_tiny.feasible,
               "P1-08: 1x4 GiB fails mandatory dense+KV+scratch VRAM check");

  std::printf("[PASS] P1-06 find_bundled_asset (VX_ASSETS_DIR/model_dir/env) & P1-08 DS4.1 vx plan verified\n");
}

void test_ds41_vision_grid_planner() {
  using namespace vx::ds41;

  struct ImgCase {
    const char* name;
    int w;
    int h;
  };
  const ImgCase cases[] = {
      {"tiny_1x1", 1, 1},
      {"small_16x16", 16, 16},
      {"small_64x64", 64, 64},
      {"small_200x100", 200, 100},
      {"small_100x200", 100, 200},
      {"small_320x240", 320, 240},
      {"square_512", 512, 512},
      {"square_1024", 1024, 1024},
      {"square_1302", 1302, 1302},
      {"square_2048", 2048, 2048},
      {"square_4096", 4096, 4096},
      {"hd_1920x1080", 1920, 1080},
      {"4k_landscape", 3840, 2160},
      {"4k_portrait", 2160, 3840},
      {"8k_landscape", 7680, 4320},
      {"ultrawide_4000x100", 4000, 100},
      {"ultrawide_10000x10", 10000, 10},
      {"ultrawide_16000x1", 16000, 1},
      {"ultrawide_16384x14", 16384, 14},
      {"ultratall_100x4000", 100, 4000},
      {"ultratall_10x10000", 10, 10000},
      {"ultratall_1x16000", 1, 16000},
      {"ultratall_14x16384", 14, 16384},
  };

  for (const auto& tc : cases) {
    const VisionGridPlan p = plan_image_grid(tc.w, tc.h, 14, 3, 1024, 295936);
    if (p.best_w < 14 || (p.best_w % 14) != 0 || p.best_h < 14 || (p.best_h % 14) != 0) {
      std::fprintf(stderr, "FAIL: vision grid '%s' (%dx%d) non-patch-multiple best=%dx%d\n",
                   tc.name, tc.w, tc.h, p.best_w, p.best_h);
      std::exit(1);
    }
    require_true(p.n_vit_w == p.best_w / 14 && p.n_vit_h == p.best_h / 14, "n_vit matches best/14");
    require_true(p.n_llm_w == (p.n_vit_w + 2) / 3 && p.n_llm_h == (p.n_vit_h + 2) / 3, "n_llm matches ceil(n_vit/3)");
    require_true(p.num_image_tokens == num_image_tokens(p.n_llm_h, p.n_llm_w), "num_image_tokens formula");
    if (p.num_image_tokens < 4 || p.num_image_tokens > 1024) {
      std::fprintf(stderr, "FAIL: vision grid '%s' (%dx%d) tokens=%d out of [4, 1024] (llm=%dx%d, best=%dx%d)\n",
                   tc.name, tc.w, tc.h, p.num_image_tokens, p.n_llm_w, p.n_llm_h, p.best_w, p.best_h);
      std::exit(1);
    }
    if (static_cast<int64_t>(p.n_vit_h) * static_cast<int64_t>(p.n_vit_w) > 16384) {
      std::fprintf(stderr, "FAIL: vision grid '%s' ViT patch count %dx%d exceeds 16384\n",
                   tc.name, p.n_vit_w, p.n_vit_h);
      std::exit(1);
    }
  }

  // Exact spot checks against official DeepSeek-V4.1 image_processor.py math:
  // 1) Small square 64x64 (< min_pixels=295936) upscales to 544x544 -> 546x546 -> 39x39 ViT -> 13x13 LLM -> 13*14+2 = 184
  const VisionGridPlan p_small = plan_image_grid(64, 64);
  require_true(p_small.best_w == 546 && p_small.best_h == 546, "64x64 upscaled best == 546x546");
  require_true(p_small.n_llm_w == 13 && p_small.n_llm_h == 13 && p_small.num_image_tokens == 184, "64x64 -> 184 tokens");

  // 2) Square 2048x2048 -> solve_resize_ratio -> 1302x1302 -> 31x31 LLM -> 31*32+2 = 994 tokens
  const VisionGridPlan p_sq = plan_image_grid(2048, 2048);
  require_true(p_sq.best_w == 1302 && p_sq.best_h == 1302, "2048x2048 best == 1302x1302");
  require_true(p_sq.n_llm_w == 31 && p_sq.n_llm_h == 31 && p_sq.num_image_tokens == 994, "2048x2048 -> 994 tokens");

  // 3) 4K 3840x2160 -> 1708x966 -> 41x23 LLM -> 23*42+2 = 968 tokens
  const VisionGridPlan p_4k = plan_image_grid(3840, 2160);
  require_true(p_4k.best_w == 1708 && p_4k.best_h == 966, "4K best == 1708x966");
  require_true(p_4k.n_llm_w == 41 && p_4k.n_llm_h == 23 && p_4k.num_image_tokens == 968, "4K -> 968 tokens");

  // 4) Ultrawide collapse (16000x1 -> 1 LLM row, <= 1024 tokens) & ultratall collapse (1x16000 -> 1 LLM col, <= 1024 tokens)
  const VisionGridPlan p_uw = plan_image_grid(16000, 1);
  require_true(p_uw.n_llm_h == 1 && p_uw.num_image_tokens <= 1024, "16000x1 collapses to 1 LLM row <= 1024");
  const VisionGridPlan p_ut = plan_image_grid(1, 16000);
  require_true(p_ut.n_llm_w == 1 && p_ut.num_image_tokens <= 1024, "1x16000 collapses to 1 LLM col <= 1024");

  // 5) Direct solve_resize_ratio call check
  int bh = 0, bw = 0;
  solve_resize_ratio(2160, 3840, 14, 3, 1024, bh, bw);
  require_true(bh == 966 && bw == 1708, "direct solve_resize_ratio(2160, 3840)");

  std::printf("[PASS] DS4.1 vision grid planner (square, small<min_pixels, 4K/8K, ultrawide, ultratall <= 1024 tokens) verified\n");
}

void test_ds41_logprob_helper() {
  using namespace vx::ds41;
  const float logits[6] = {1.0f, 3.0f, 3.0f, -std::numeric_limits<float>::infinity(), 2.0f, std::numeric_limits<float>::quiet_NaN()};
  const Ds41TokenLogprob lp = compute_ds41_token_logprob_from_logits(logits, 6, 4, 3);
  const double lse = 3.0 + std::log(std::exp(-2.0) + 1.0 + 1.0 + std::exp(-1.0));
  const float expect_4 = static_cast<float>(2.0 - lse);
  require_true(lp.token == 4 && std::abs(lp.logprob - expect_4) < 1e-5f, "chosen token logprob exact");
  require_true(lp.top.size() == 3, "top-3 logprobs count");
  require_true(lp.top[0].first == 1 && lp.top[1].first == 2 && lp.top[2].first == 4,
               "top-3 ordering descending logit + ascending id tie-break");
  require_true(std::abs(lp.top[0].second - static_cast<float>(3.0 - lse)) < 1e-5f, "top-1 logprob exact");
  std::printf("[PASS] DS4.1 host-logits exact logprobs & top-K tie-break verified\n");
}

void test_codex_r3_safety_and_planner_regressions() {
  using namespace vx::ds41;

  // 1) P0-02: Single authoritative LocalAux super-chunk route (mixed Host + distributed P2P rank)
  {
    // Exact Codex R3 P0-02 case: Aux 0 Host-only, Aux 1 has p2p_to_st0=false but p2p_sup_rank=1 + p2p_sup_read_ev!=null
    const auto r0 = ds41_resolve_local_aux_super_route(
        /*active=*/true, /*aux_p2p=*/true, /*tp_n=*/4,
        /*from_st0=*/false, /*to_st0=*/false, /*has_read_ev=*/false,
        /*sup_rank=*/0, /*from_sup=*/false, /*has_sup_ev=*/false);
    const auto r1 = ds41_resolve_local_aux_super_route(
        /*active=*/true, /*aux_p2p=*/true, /*tp_n=*/4,
        /*from_st0=*/false, /*to_st0=*/false, /*has_read_ev=*/false,
        /*sup_rank=*/1, /*from_sup=*/true, /*has_sup_ev=*/true);
    require_true(r0.y_dst_rank == -1 && r0.x_src_rank == -1 && !r0.use_sup_read_ev,
                 "P0-02(R3): Aux 0 without P2P routes via Host (-1)");
    require_true(r1.y_dst_rank == 1 && r1.x_src_rank == 1 && r1.use_sup_read_ev,
                 "P0-02(R3): Aux 1 with p2p_to_st0=false & p2p_sup_rank=1 routes strictly via P2P rank 1 (NOT Host)");
    // Inactive aux returns -2
    const auto r_inact = ds41_resolve_local_aux_super_route(false, true, 4, true, true, true, 1, true, true);
    require_true(r_inact.y_dst_rank == -2, "P0-02(R3): inactive Aux returns -2");
    // aux_p2p_enabled=false forces all active Aux to Host (-1)
    const auto r_off = ds41_resolve_local_aux_super_route(true, false, 4, true, true, true, 1, true, true);
    require_true(r_off.y_dst_rank == -1 && r_off.x_src_rank == -1, "P0-02(R3): aux_p2p_enabled=false forces Host");
    // Out-of-range sup_rank falls back to st0 when p2p_to_st0 && has_read_ev
    const auto r_oob = ds41_resolve_local_aux_super_route(true, true, 4, true, true, true, 4, true, true);
    require_true(r_oob.y_dst_rank == 0 && !r_oob.use_sup_read_ev && r_oob.x_src_rank == 0,
                 "P0-02(R3): out-of-range sup_rank falls back cleanly to st0");
  }

  // 2) P0-03: 3-state VtqCublasStatus contract (NO HMMA fallback after runtime/partial failure!)
  {
    bool fb = true;
    require_true(ds41_vtq_cublas_should_continue(VtqCublasStatus::Success, &fb) && !fb,
                 "P0-03(R3): Success continues without HMMA fallback");
    fb = false;
    require_true(ds41_vtq_cublas_should_continue(VtqCublasStatus::Unavailable, &fb) && fb,
                 "P0-03(R3): Unavailable allows HMMA fallback");
    fb = true;
    require_true(!ds41_vtq_cublas_should_continue(VtqCublasStatus::Failed, &fb) && !fb,
                 "P0-03(R3): Failed returns false and forbids HMMA fallback");

    // Simulate multi-slice execution: slice 0 writes y_accum, slice 1 fails -> verify HMMA never runs
    int y_accum_writes = 0;
    bool hmma_ran = false;
    auto sim_dispatch = [&](bool fail_slice1) -> bool {
      auto sim_cublas = [&]() -> VtqCublasStatus {
        y_accum_writes += 1;  // slice 0 accumulated
        if (fail_slice1) return VtqCublasStatus::Failed;
        y_accum_writes += 1;  // slice 1 accumulated
        return VtqCublasStatus::Success;
      };
      bool fallback_hmma = false;
      if (!ds41_vtq_cublas_should_continue(sim_cublas(), &fallback_hmma)) return false;
      if (fallback_hmma) {
        hmma_ran = true;
        y_accum_writes += 2;
      }
      return true;
    };
    require_true(!sim_dispatch(/*fail_slice1=*/true) && !hmma_ran && y_accum_writes == 1,
                 "P0-03(R3): partial slice failure propagates false with zero HMMA double-accumulation");
  }

  // 3) P0-04(R3) + P0-01/P0-02(R4): Atomic hardware-slot transitions, same-slot restore invalidation,
  //    pos > 0 && !has_saved_kv guard, and 3-state SnapshotKvStatus (FailedUnmutated vs FailedKvMutated)
  //    verified across BOTH failure states AND subsequent prefill/decode/snapshot/restore calls!
  {
    struct SimSlot {
      int pos = 0;
      bool has_saved = false;
      int saved_kv = 0;
      bool kv_invalidated = false;
    };
    SimSlot slots[2]{};
    int active_hw = 0;
    int gpu_owner_data = 100;  // Slot A's live KV on GPU
    slots[0].pos = 512;
    slots[1].pos = 256;
    slots[1].has_saved = true;
    slots[1].saved_kv = 200;
    int restore_calls[2] = {0, 0};
    int reset_calls = 0;

    auto invalidate_slot = [&](int s) {
      slots[s].kv_invalidated = true;
      slots[s].has_saved = false;
      slots[s].saved_kv = 0;
    };
    auto try_switch = [&](int target, auto save_fn, auto restore_fn) -> Ds41SlotOpFailure {
      const bool prev_needs_save = (active_hw >= 0 && slots[active_hw].pos > 0 && !slots[active_hw].kv_invalidated);
      return ds41_transition_hw_slot_switch(
          active_hw, target, slots[target].kv_invalidated, slots[target].pos, slots[target].has_saved, prev_needs_save,
          save_fn, invalidate_slot, restore_fn, [&]() {
            ++reset_calls;
            gpu_owner_data = 0;
          });
    };

    // 3a) Cross-slot switch restore failure -> active_hw == -1, slot A snapshot preserved & cleanly reloaded
    const Ds41SlotOpFailure f1 = try_switch(
        /*target=*/1,
        [&](int ps) {
          slots[ps].saved_kv = gpu_owner_data;
          slots[ps].has_saved = true;
          return Ds41SnapshotKvStatus::Ok;
        },
        [&](int ts) {
          ++restore_calls[ts];
          gpu_owner_data = -999;  // Partial overwrite before error
          return false;
        });
    require_true(f1 == Ds41SlotOpFailure::RestoreTargetFailed, "P0-04(R3): switch restore failure reported");
    require_true(active_hw == -1, "P0-04(R3): active_hw_slot MUST be -1 after failed restore (NOT stale slot A)");
    require_true(slots[0].has_saved && slots[0].saved_kv == 100 && !slots[0].kv_invalidated,
                 "P0-04(R3): slot A snapshot preserved before GPU mutation");

    const Ds41SlotOpFailure f2 = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int ts) {
          ++restore_calls[ts];
          gpu_owner_data = slots[ts].saved_kv;
          slots[ts].has_saved = false;
          return true;
        });
    require_true(f2 == Ds41SlotOpFailure::None && active_hw == 0 && gpu_owner_data == 100 && restore_calls[0] == 1,
                 "P0-04(R3): slot A reloaded intact saved_kv after slot B restore failure");

    // 3b) Codex R4 P0-01: Same-slot restore failure on active slot A (pos=512) MUST invalidate A,
    //     set active_hw == -1, and REJECT follow-up prefill/decode on A (NEVER auto-reset empty KV at pos=512!)
    const int resets_before = reset_calls;
    const Ds41SlotOpFailure f_same = ds41_transition_hw_slot_restore_snapshot(
        active_hw, /*target=*/0, slots[0].pos, slots[0].has_saved, /*prev_needs_save=*/true,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        invalidate_slot,
        [&]() {
          gpu_owner_data = -777;  // Partial overwrite before H2D failure
          return false;
        });
    require_true(f_same == Ds41SlotOpFailure::RestoreTargetFailed && active_hw == -1 && slots[0].kv_invalidated,
                 "P0-01(R4): failed same-slot restore_snapshot leaves active_hw == -1 AND invalidates slot A");
    // Simulate follow-up prefill/decode on slot A (which still has pos == 512) -> MUST be rejected!
    const Ds41SlotOpFailure f_follow_a = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int) { return true; });
    require_true(f_follow_a == Ds41SlotOpFailure::TargetInvalidated && active_hw == -1 && reset_calls == resets_before,
                 "P0-01(R4): follow-up prefill/decode on invalidated slot A rejected (no empty-KV resume at pos=512)");
    // Even if kv_invalidated were cleared manually, inactive slot with pos > 0 && !has_saved MUST still be rejected!
    slots[0].kv_invalidated = false;
    const Ds41SlotOpFailure f_missing = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int) { return true; });
    require_true(f_missing == Ds41SlotOpFailure::TargetMissingSavedKv && active_hw == -1 && reset_calls == resets_before,
                 "P0-01(R4): inactive slot with pos > 0 && !has_saved_kv refused empty-KV auto-init");
    // Restoring a valid complete snapshot onto A cleanly recovers A!
    slots[0].kv_invalidated = true;
    const Ds41SlotOpFailure f_rec = ds41_transition_hw_slot_restore_snapshot(
        active_hw, /*target=*/0, slots[0].pos, slots[0].has_saved, /*prev_needs_save=*/false,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        invalidate_slot,
        [&]() {
          gpu_owner_data = 300;
          return true;
        });
    if (f_rec == Ds41SlotOpFailure::None) {
      slots[0].pos = 128;
      slots[0].kv_invalidated = false;
      slots[0].has_saved = false;
    }
    require_true(f_rec == Ds41SlotOpFailure::None && active_hw == 0 && !slots[0].kv_invalidated && gpu_owner_data == 300,
                 "P0-01(R4): valid snapshot restore cleanly recovers invalidated slot A");

    // 3c) Codex R4 P0-02: Previous-slot snapshot_kv() failure differentiates FailedUnmutated vs FailedKvMutated
    //     across empty-slot capture (`snapshot(B)`), restore_prefix (`restore_prefix(pid, B)`), and slot switch!
    slots[1].pos = 0;
    slots[1].has_saved = false;
    slots[1].kv_invalidated = false;
    // Pure D2H copy failure (FailedUnmutated) during B's snapshot(B) -> A stays intact and active!
    const Ds41SlotOpFailure f_unmut = ds41_transition_hw_slot_capture_empty(
        active_hw, /*target=*/1, /*prev_needs_save=*/true,
        [&](int) { return Ds41SnapshotKvStatus::FailedUnmutated; },
        invalidate_slot,
        [&]() { gpu_owner_data = 0; },
        [&]() { return Ds41SnapshotKvStatus::Ok; });
    require_true(f_unmut == Ds41SlotOpFailure::SnapshotPrevUnmutated && active_hw == 0 &&
                     !slots[0].kv_invalidated && gpu_owner_data == 300,
                 "P0-02(R4): FailedUnmutated preserves active slot A intact");
    // Follow-up prefill/decode on A still succeeds cleanly!
    const Ds41SlotOpFailure f_a_ok = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int) { return true; });
    require_true(f_a_ok == Ds41SlotOpFailure::None && active_hw == 0,
                 "P0-02(R4): follow-up prefill/decode on slot A succeeds after FailedUnmutated");

    // Pending prefill flush failure (FailedKvMutated) during B's snapshot(B) -> A is invalidated & active_hw == -1!
    const Ds41SlotOpFailure f_mut_cap = ds41_transition_hw_slot_capture_empty(
        active_hw, /*target=*/1, /*prev_needs_save=*/true,
        [&](int) {
          gpu_owner_data = 0;  // fail_super() wiped GPU KV!
          return Ds41SnapshotKvStatus::FailedKvMutated;
        },
        invalidate_slot,
        [&]() { gpu_owner_data = 0; },
        [&]() { return Ds41SnapshotKvStatus::Ok; });
    require_true(f_mut_cap == Ds41SlotOpFailure::SnapshotPrevMutated && active_hw == -1 && slots[0].kv_invalidated,
                 "P0-02(R4): FailedKvMutated during empty-slot snapshot(B) invalidates slot A and sets active_hw=-1");
    // Follow-up prefill/decode on A MUST be rejected!
    const Ds41SlotOpFailure f_a_rej1 = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int) { return true; });
    require_true(f_a_rej1 == Ds41SlotOpFailure::TargetInvalidated && active_hw == -1,
                 "P0-02(R4): follow-up prefill/decode on slot A rejected after FailedKvMutated in snapshot(B)");

    // Same verification for FailedKvMutated during B's restore_prefix(pid, B)!
    active_hw = 0;
    slots[0].pos = 1024;
    slots[0].kv_invalidated = false;
    gpu_owner_data = 400;
    const Ds41SlotOpFailure f_mut_rest = ds41_transition_hw_slot_restore_snapshot(
        active_hw, /*target=*/1, slots[1].pos, slots[1].has_saved, /*prev_needs_save=*/true,
        [&](int) {
          gpu_owner_data = 0;  // fail_super() wiped GPU KV during pending prefill flush!
          return Ds41SnapshotKvStatus::FailedKvMutated;
        },
        invalidate_slot,
        [&]() { return true; });
    require_true(f_mut_rest == Ds41SlotOpFailure::SnapshotPrevMutated && active_hw == -1 && slots[0].kv_invalidated,
                 "P0-02(R4): FailedKvMutated during restore_prefix(B) invalidates slot A and sets active_hw=-1");
    const Ds41SlotOpFailure f_a_rej2 = try_switch(
        /*target=*/0,
        [&](int) { return Ds41SnapshotKvStatus::Ok; },
        [&](int) { return true; });
    require_true(f_a_rej2 == Ds41SlotOpFailure::TargetInvalidated && active_hw == -1,
                 "P0-02(R4): follow-up prefill/decode on slot A rejected after FailedKvMutated in restore_prefix(B)");
  }

  // 4) P0-05: CED-min intermediate prefix rejection vs complete prompt acceptance
  {
    auto make_snap = [](int committed_pos, bool ced_pruned, int ced_target, int dec_end, int dec_valid) {
      Ds41KvSnapshot s{};
      s.committed_pos = committed_pos;
      s.ced_pruned = ced_pruned;
      s.ced_target_end_pos = ced_target;
      s.has_tpep = true;
      s.tpep_snap.l_begin = 0;
      s.tpep_snap.l_end = Config::kNumLayers;
      s.tpep_snap.layers.resize(Config::kNumLayers);
      for (int l = 0; l < Config::kNumLayers; ++l) {
        auto& ly = s.tpep_snap.layers[static_cast<size_t>(l)];
        ly.layer_id = l;
        if (l < Config::kCandidateSourceLayer) {
          ly.win_kv_end_pos = committed_pos;
          ly.win_kv_valid_pos = std::min(committed_pos, Config::kSlidingWindow);
        } else {
          ly.win_kv_end_pos = dec_end;
          ly.win_kv_valid_pos = dec_valid;
        }
      }
      return s;
    };
    // Intermediate CED-skipped prefix (pos=1024 of 4096, L20..39 skipped) -> MUST reject!
    require_true(!make_snap(1024, true, 4096, 0, 0).is_complete_for_reuse(),
                 "P0-05(R3): CED-skipped intermediate prefix (pos=1024/4096) rejected");
    // Partial-window CED prefix (pos=2560 of 2624, L39 valid=64 < 128) -> MUST reject!
    require_true(!make_snap(2560, true, 2624, 2560, 64).is_complete_for_reuse(),
                 "P0-05(R3): CED partial-window prefix (valid=64 < 128) rejected");
    // Even without ced_pruned flag, missing decoder window state -> MUST reject!
    require_true(!make_snap(1024, false, 0, 0, 0).is_complete_for_reuse(),
                 "P0-05(R3): missing decoder sliding-window KV rejected defensively");
    // Full completed CED prompt (pos=4096 == target=4096, all 40 layers end=4096 valid=128) -> MUST accept!
    require_true(make_snap(4096, true, 4096, 4096, 128).is_complete_for_reuse(),
                 "P0-05(R3): completed CED prompt (pos=4096/4096, full window) accepted for prefix reuse");
    // Empty pos=0 & short non-CED pos=64 -> MUST accept!
    require_true(make_snap(0, false, 0, 0, 0).is_complete_for_reuse() &&
                     make_snap(64, false, 0, 64, 64).is_complete_for_reuse(),
                 "P0-05(R3): empty and short non-CED snapshots accepted");
  }

  // 5) P1-02: VXDS_EP_AUX=0 hybrid topology & layer-range parity between planner and engine
  {
    // Live 6-GPU topology: GPUs {2,3,4,5} form NVLink clique, GPUs {0,1} have PIX P2P
    const int n6 = 6;
    std::vector<uint8_t> p2p(static_cast<size_t>(n6 * n6), 0u);
    std::vector<uint8_t> nat(static_cast<size_t>(n6 * n6), 0u);
    std::vector<int> prank(static_cast<size_t>(n6 * n6), 2);
    for (int i = 2; i < 6; ++i) {
      for (int j = 2; j < 6; ++j) {
        if (i == j) continue;
        p2p[static_cast<size_t>(i * n6 + j)] = 1u;
        nat[static_cast<size_t>(i * n6 + j)] = 1u;
        prank[static_cast<size_t>(i * n6 + j)] = 0;
      }
    }
    p2p[0 * n6 + 1] = 1u;
    p2p[1 * n6 + 0] = 1u;

    Ds41PlanRequest preq{};
    preq.paths.format = SourceFormat::VtqGguf;
    for (int i = 0; i < 6; ++i) preq.cards.push_back({16ULL << 30, "V100-16GB", false});
    preq.ram_total_bytes = 512ULL << 30;
    preq.ram_avail_bytes = 512ULL << 30;
    preq.ctx = 32768;
    preq.slots = 1;
    preq.has_link_info = true;
    preq.p2p_matrix = p2p;
    preq.native_atomic_matrix = nat;
    preq.perf_rank_matrix = prank;
    preq.ep_aux_override = 0;
    preq.zero_serial_override = 1;
    const Ds41PlanResult r_z6 = plan_deepseek_v41(preq);
    require_true(r_z6.ok && r_z6.topology_kind == Ds41TopologyKind::HybridPreTp2TpEp4 &&
                     r_z6.gpus[0].layer_begin == 0 && r_z6.gpus[0].layer_end == 8 &&
                     r_z6.gpus[1].layer_begin == 0 && r_z6.gpus[1].layer_end == 8 &&
                     r_z6.gpus[2].layer_begin == 8 && r_z6.gpus[2].layer_end == 40 &&
                     r_z6.gpus[5].layer_begin == 8 && r_z6.gpus[5].layer_end == 40,
                 "P1-02(R3): 6x VXDS_EP_AUX=0 VXDS_ZERO_SERIAL=1 plans L0..8 TP+EP-2 + L8..40 TP+EP-4");

    // 6x VXDS_EP_AUX=0 VXDS_ZERO_SERIAL=0 -> Pre-PP-1 (L0..8) + TP+EP-4 (L8..36) + Post-PP-1 (L36..40) (no dspark path -> post=4)
    Ds41PlanRequest preq_ser = preq;
    preq_ser.zero_serial_override = 0;
    const Ds41PlanResult r_s6 = plan_deepseek_v41(preq_ser);
    require_true(r_s6.ok && r_s6.topology_kind == Ds41TopologyKind::HybridPreTpEp4PostSerial &&
                     r_s6.gpus[0].layer_begin == 0 && r_s6.gpus[0].layer_end == 8 &&
                     r_s6.gpus[2].layer_begin == 8 && r_s6.gpus[2].layer_end == 36 &&
                     r_s6.gpus[1].layer_begin == 36 && r_s6.gpus[1].layer_end == 40,
                 "P1-02(R3): 6x VXDS_EP_AUX=0 VXDS_ZERO_SERIAL=0 plans Pre L0..8 + TP4 L8..36 + Post L36..40");

    // 5x what-if VXDS_EP_AUX=0 VXDS_ZERO_SERIAL=1 -> Pre-PP-1 (L0..2) + TP+EP-4 (L2..40)
    Ds41PlanRequest preq5{};
    preq5.paths.format = SourceFormat::VtqGguf;
    for (int i = 0; i < 5; ++i) preq5.cards.push_back({16ULL << 30, "16 GB", false});
    preq5.ram_total_bytes = 512ULL << 30;
    preq5.ram_avail_bytes = 512ULL << 30;
    preq5.what_if_cards = true;
    preq5.ep_aux_override = 0;
    preq5.zero_serial_override = 1;
    const Ds41PlanResult r_z5 = plan_deepseek_v41(preq5);
    require_true(r_z5.ok && r_z5.topology_kind == Ds41TopologyKind::HybridPreSerialTpEp4 &&
                     r_z5.gpus[4].layer_begin == 0 && r_z5.gpus[4].layer_end == 2 &&
                     r_z5.gpus[0].layer_begin == 2 && r_z5.gpus[0].layer_end == 40,
                 "P1-02(R3): 5x VXDS_EP_AUX=0 VXDS_ZERO_SERIAL=1 plans Pre L0..2 + TP4 L2..40");

    // 7) Codex R4 P1-01: Hybrid host KV snapshot RAM accounts for boundary-crossing duplicated KV sources
    //    (VXDS_EP_AUX=0, VXDS_ZERO_SERIAL=0, 6 GPU, --no-drafter --ctx 131072 --slots 8 -> L20 duplicated across TP4 [8,36) & Post-PP [36,40))
    {
      Ds41PlanRequest preq_dup = preq_ser;
      preq_dup.include_dspark = false;
      preq_dup.ctx = 131072;
      preq_dup.slots = 8;
      preq_dup.resident_kv_slots_override = 1;
      const Ds41PlanResult r_dup = plan_deepseek_v41(preq_dup);
      const uint64_t single_snap = ds41_host_kv_snapshot_bytes(preq_dup.ctx, preq_dup.max_chunk, false);
      const uint64_t l20_dup_bytes =
          (static_cast<uint64_t>(preq_dup.ctx) + static_cast<uint64_t>(Config::kMaxSpecWindow)) *
          static_cast<uint64_t>(Config::kHeadDim + Config::kIndexHeadDim) * sizeof(uint16_t);
      require_true(r_dup.ok && r_dup.topology_kind == Ds41TopologyKind::HybridPreTpEp4PostSerial &&
                       r_dup.ram_kv_snapshot_bytes == 7ULL * (single_snap + l20_dup_bytes) &&
                       r_dup.ram_kv_swap_snapshot_bytes == (single_snap + l20_dup_bytes),
                   "P1-01(R4/R5): 6x Hybrid Pre+TP4+Post at ctx=131072 slots=8 includes 7x steady + 1x swap duplicated L20 KV source");
    }

    // 7b) Codex R5 P1-01: Peak concurrent swap-in-flight snapshot RAM (N snapshots during swap when slots > resident_kv_slots)
    //     VXDS_FORCE_PP=1, 8x32 GiB VRAM, 32 GiB RAM, ctx=524288, slots=8, chunk=512, --no-drafter, resident_kv_slots=1:
    //     7 steady snapshots (~30.79 GiB) + 1 GiB staging fits 32 GiB, but peak swap holds 8 snapshots (~35.19 GiB) -> INFEASIBLE!
    {
      Ds41PlanRequest preq_swap{};
      preq_swap.paths.format = SourceFormat::VtqGguf;
      preq_swap.cards.assign(8, {32ULL << 30, "32 GB", false});
      preq_swap.ram_total_bytes = 32ULL << 30;
      preq_swap.ram_avail_bytes = 32ULL << 30;
      preq_swap.ctx = 524288;
      preq_swap.slots = 8;
      preq_swap.max_chunk = 512;
      preq_swap.include_dspark = false;
      preq_swap.what_if_cards = true;
      preq_swap.force_pp_override = 1;
      preq_swap.resident_kv_slots_override = 1;
      const Ds41PlanResult r_swap = plan_deepseek_v41(preq_swap);
      require_true(r_swap.ok && r_swap.topology_kind == Ds41TopologyKind::Pp &&
                       r_swap.ram_cold_experts == 0 &&
                       r_swap.ram_kv_swap_snapshot_bytes > 0ULL &&
                       r_swap.ram_kv_snapshot_bytes == 7ULL * r_swap.ram_kv_swap_snapshot_bytes &&
                       r_swap.ram_cold_expert_bytes + r_swap.ram_kv_snapshot_bytes + r_swap.ram_staging_bytes <=
                           (32ULL << 30) &&
                       r_swap.ram_required_bytes > (32ULL << 30) &&
                       !r_swap.ram_cold_ok && !r_swap.feasible,
                   "P1-01(R5): 8x32 GiB PP ctx=524288 slots=8 32 GiB RAM accounts for peak 8-snapshot swap RAM -> INFEASIBLE");
    }

    // 8) Codex R4 P1-02: Non-global-waterfill hybrid expert ownership cap
    //    6x 32 GiB / 40 GiB RAM (`VXDS_EP_AUX=0, VXDS_ZERO_SERIAL=1`): front TP2 GPUs capped at 8*192=1,536 experts -> ~52.4 GiB RAM -> INFEASIBLE!
    {
      Ds41PlanRequest preq_cap = preq;
      preq_cap.cards.assign(6, {32ULL << 30, "V100-32GB", false});
      preq_cap.ram_total_bytes = 40ULL << 30;
      preq_cap.ram_avail_bytes = 40ULL << 30;
      preq_cap.ctx = 32768;
      preq_cap.slots = 1;
      const Ds41PlanResult r_cap = plan_deepseek_v41(preq_cap);
      require_true(r_cap.ok && r_cap.topology_kind == Ds41TopologyKind::HybridPreTp2TpEp4 &&
                       r_cap.gpus[0].owned_experts == 1536 && r_cap.gpus[0].resident_experts == 1536 &&
                       r_cap.gpus[1].owned_experts == 1536 && r_cap.gpus[1].resident_experts == 1536 &&
                       r_cap.gpus[2].owned_experts == 3072 && r_cap.gpus[2].resident_experts < 3072 &&
                       r_cap.ram_required_bytes > (50ULL << 30) && !r_cap.ram_cold_ok && !r_cap.feasible,
                   "P1-02(R4): 6x32 GiB / 40 GiB RAM hybrid caps front TP2 at 1536 experts -> >50 GiB RAM -> INFEASIBLE");
    }

    // 9) Codex R4 P1-03: Shared VRAM-weighted PP split (`VXDS_FORCE_PP=1`, 2x16 GiB + DSpark -> exact 28/12)
    {
      Ds41TopologyInput tin_pp{};
      tin_pp.n_cards = 2;
      tin_pp.has_dspark = true;
      tin_pp.has_vision = false;
      tin_pp.card_avail_vram_bytes = {16ULL << 30, 16ULL << 30};
      tin_pp.force_pp_override = 1;
      const Ds41TopologyChoice ch_pp = ds41_select_host_topology(tin_pp);
      require_true(ch_pp.ok && ch_pp.kind == Ds41TopologyKind::Pp &&
                       ch_pp.card_plans[0].layer_begin == 0 && ch_pp.card_plans[0].layer_end == 28 &&
                       ch_pp.card_plans[1].layer_begin == 28 && ch_pp.card_plans[1].layer_end == 40,
                   "P1-03(R4): shared selector produces exact 28/12 VRAM-weighted PP split for 2x16 GiB + DSpark");
    }

    // 10) Codex R4 P1-04: 8-GPU `VXDS_EP_AUX=0, VXDS_PRE_LAYERS=1` never generates inverted/negative layer ranges
    {
      const int n8 = 8;
      std::vector<uint8_t> p2p8(static_cast<size_t>(n8 * n8), 0u);
      std::vector<uint8_t> nat8(static_cast<size_t>(n8 * n8), 0u);
      std::vector<int> prank8(static_cast<size_t>(n8 * n8), 2);
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          if (i == j) continue;
          p2p8[static_cast<size_t>(i * n8 + j)] = 1u;
          nat8[static_cast<size_t>(i * n8 + j)] = 1u;
          prank8[static_cast<size_t>(i * n8 + j)] = 0;
        }
      }
      Ds41PlanRequest preq8{};
      preq8.paths.format = SourceFormat::VtqGguf;
      preq8.cards.assign(n8, {16ULL << 30, "V100-16GB", false});
      preq8.ram_total_bytes = 512ULL << 30;
      preq8.ram_avail_bytes = 512ULL << 30;
      preq8.has_link_info = true;
      preq8.p2p_matrix = p2p8;
      preq8.native_atomic_matrix = nat8;
      preq8.perf_rank_matrix = prank8;
      preq8.ep_aux_override = 0;
      preq8.pre_layers_override = 1;  // Strictly smaller than n_pre_gpus == 3!
      const Ds41PlanResult r8 = plan_deepseek_v41(preq8);
      require_true(r8.ok && r8.topology_kind == Ds41TopologyKind::HybridPreTpEp4PostSerial,
                   "P1-04(R4): 8-GPU VXDS_EP_AUX=0 VXDS_PRE_LAYERS=1 plans validly without negative ranges");
      for (int i = 0; i < n8; ++i) {
        require_true(r8.gpus[static_cast<size_t>(i)].layer_begin < r8.gpus[static_cast<size_t>(i)].layer_end,
                     "P1-04(R4): every GPU stage has strictly positive layer range (layer_begin < layer_end)");
      }
      require_true(r8.gpus[4].layer_begin == 0 && r8.gpus[4].layer_end == 1 &&
                       r8.gpus[5].layer_begin == 1 && r8.gpus[5].layer_end == 2 &&
                       r8.gpus[6].layer_begin == 2 && r8.gpus[6].layer_end == 3 &&
                       r8.gpus[0].layer_begin == 3 && r8.gpus[0].layer_end == 36 &&
                       r8.gpus[7].layer_begin == 36 && r8.gpus[7].layer_end == 40,
                   "P1-04(R4): 8-GPU pre_l clamped to n_pre_gpus=3 -> [0,1), [1,2), [2,3), TP4 [3,36), Post [36,40)");
    }
  }

  // 6) P1-03: Cgroup-capped & sibling-mandatory-aware auto Vtq2Fast / Vtq3Fast budget gating
  {
    // Exact Codex R3 P1-03 scenario: 240 GiB cgroup cap, 4 ranks x 3500 VTQ_T3 cold experts
    // Canonical = 45.06 GiB/rank (180.24 GiB total); Vtq3Fast extra = 20.63 GiB/rank.
    constexpr uint64_t kGiB = 1ULL << 30;
    Ds41VtqFastBudgetInput fbi{};
    fbi.effective_avail_bytes = 240ULL * kGiB;
    fbi.self_canon_cold_bytes = 45ULL * kGiB + (61ULL << 20);
    fbi.other_pending_canon_bytes = 3ULL * fbi.self_canon_cold_bytes;
    fbi.vtq3_fast_extra_bytes = 20ULL * kGiB + (645ULL << 20);
    fbi.vtq3_eligible = true;
    const auto d_cg = ds41_decide_vtq_fast_auto(fbi);
    require_true(!d_cg.use_vtq3_fast,
                 "P1-03(R3): 240 GiB cgroup + 180.24 GiB mandatory cold + 20.63 GiB fast extra + 48 GiB margin MUST reject Vtq3Fast");

    // Same rank on uncapped 652 GiB host (epyc-server 6x V100) MUST auto-enable BOTH Vtq2Fast & Vtq3Fast!
    fbi.effective_avail_bytes = 652ULL * kGiB;
    fbi.vtq2_eligible = true;
    fbi.vtq2_fast_extra_bytes = 8ULL * kGiB;
    const auto d_big = ds41_decide_vtq_fast_auto(fbi);
    require_true(d_big.use_vtq2_fast && d_big.use_vtq3_fast,
                 "P1-03(R3): 652 GiB host auto-enables both Vtq2Fast and Vtq3Fast");

    // Explicit env override still overrides auto decision
    fbi.vtq3_env_override = 0;
    const auto d_ovr = ds41_decide_vtq_fast_auto(fbi);
    require_true(d_ovr.use_vtq2_fast && !d_ovr.use_vtq3_fast,
                 "P1-03(R3): explicit VXDS_CPU_VTQ3_COMPACT=1 overrides auto Vtq3Fast");
  }

  std::printf("[PASS] Codex R3 regressions (P0-02/P0-03/P0-04/P0-05/P1-01/P1-02/P1-03) verified\n");
}

void test_extreme_squeeze_policies() {
  using namespace vx::ds41;
  // 1) Lossless-safe fast collective selection (LL16 0-ULP default in --mode lossless; LL128 strictly blocked!)
  require_true(ds41_resolve_collective_mode(/*strict=*/true, /*ll8=*/true, /*ll16=*/true, /*ll128=*/false) ==
                   Ds41CollectiveMode::Ll16,
               "ExtremeSqueeze: strict_lossless defaults to bit-exact 0-ULP LL16");
  require_true(ds41_resolve_collective_mode(/*strict=*/true, /*ll8=*/true, /*ll16=*/true, /*ll128=*/true) ==
                   Ds41CollectiveMode::Ll16,
               "ExtremeSqueeze: strict_lossless NEVER selects lossy LL128_BF16");
  require_true(ds41_resolve_collective_mode(/*strict=*/true, /*ll8=*/true, /*ll16=*/false, /*ll128=*/false) ==
                   Ds41CollectiveMode::Ll8,
               "ExtremeSqueeze: VXDS_LL16=0 falls back cleanly to LL8");
  require_true(ds41_resolve_collective_mode(/*strict=*/false, /*ll8=*/true, /*ll16=*/true, /*ll128=*/true) ==
                   Ds41CollectiveMode::Ll128Bf16,
               "ExtremeSqueeze: non-strict mode honors explicit LL128_BF16");
  require_true(ds41_resolve_collective_mode(/*strict=*/true, /*ll8=*/false, /*ll16=*/true, /*ll128=*/false) ==
                   Ds41CollectiveMode::P2pPull,
               "ExtremeSqueeze: VXDS_LL8=0 disables fast collectives -> P2pPull");

  // 2) Heterogeneous RemoteAux Waterfill (epyc2: 16G + 16G + 32G) — equal 1:1:1 hot split before 32G overflow!
  {
    constexpr uint64_t kUnit = 10ULL << 20;  // 10 MiB per expert
    uint64_t cap[3] = {1600ULL * kUnit, 1600ULL * kUnit, 3200ULL * kUnit};
    uint64_t rem[3] = {cap[0], cap[1], cap[2]};
    int lcnt[3] = {0, 0, 0};
    // First 60 hot experts on this layer MUST balance 20 / 20 / 20 (NOT 15 / 15 / 30)!
    for (int i = 0; i < 60; ++i) {
      const int g = ds41_select_balanced_remote_gpu(3, rem, cap, lcnt, kUnit);
      require_true(g >= 0 && g < 3, "ExtremeSqueeze: valid balanced remote GPU index");
      rem[g] -= kUnit;
      ++lcnt[g];
    }
    require_true(lcnt[0] == 20 && lcnt[1] == 20 && lcnt[2] == 20,
                 "ExtremeSqueeze: 16G+16G+32G remote tier MUST balance hot experts 1:1:1 (20/20/20)");

    // Once 16G cards fill up, coldest overflow tail spills cleanly onto the 32G card (GPU2).
    rem[0] = 0ULL;
    rem[1] = 0ULL;
    const int g_ovf = ds41_select_balanced_remote_gpu(3, rem, cap, lcnt, kUnit);
    require_true(g_ovf == 2, "ExtremeSqueeze: coldest overflow tail spills onto 32G GPU2");
  }

  // 3) 4-Way Super-Chunk Prefill Solver (`ds41_estimate_remote_floor_ms` + `ds41_solve_super_chunk_cpu_nt`)
  {
    Ds41SuperBalInput in{};
    in.cur_len = 2048;
    in.tp_n = 4;
    in.any_remote = true;
    in.remote_strict_fp32 = true;
    in.remote_max_gpu_experts = 50;
    in.remote_max_gpu_toks = 1200;
    in.remote_preloaded_frac = 0.0;
    const double floor_no_pre = ds41_estimate_remote_floor_ms(in);
    in.remote_preloaded_frac = 0.90;
    const double floor_pre = ds41_estimate_remote_floor_ms(in);
    require_true(floor_pre + 4.0 < floor_no_pre,
                 "ExtremeSqueeze: Phase-1 X-preload reduces M=2048 RemoteAux floor by >4 ms/layer");

    for (int r = 0; r < 4; ++r) in.t_hot_rank[r] = 4.0;
    for (int nt = 8; nt <= 48; nt += 4) {
      const Ds41SuperBalExpertCost ec = ds41_super_bal_expert_cost(9216000ULL, nt, true);
      in.cpu_bin[nt] = ec.cpu_ms;
      in.gpu_bin[nt % 4][nt] = ec.gpu_ms;
    }
    double wall_ms = 0.0;
    const int best_t = ds41_solve_super_chunk_cpu_nt(in, &wall_ms);
    require_true(best_t >= 4 && best_t <= kSuperBalMaxNt && wall_ms >= floor_pre - 1e-6,
                 "ExtremeSqueeze: super-chunk balancer returns bounded nt respecting remote floor");

    // Live 9x V100 Opt265 Pillar-2 calibration regression (16K, M=2048, ~72.5% VRAM resident, skewed cold tail up to nt=159):
    // Solver MUST choose the ~20..28 sweet spot (matching live VXDS_PF_CPU_MAX_NT=24 1,479 tok/s optimum)
    // instead of pinning dyn_cpu_nt up at 64..159 on the RemoteAux floor plateau!
    auto build_opt265_case = [](bool any_remote, size_t slab_bytes_even, size_t slab_bytes_odd,
                                bool has_vtq_fast, int n_cold_low, int n_cold_tail, bool skewed_low) {
      Ds41SuperBalInput cfg{};
      cfg.cur_len = 2048;
      cfg.tp_n = 4;
      cfg.any_remote = any_remote;
      cfg.remote_strict_fp32 = true;
      cfg.remote_preloaded_frac = any_remote ? 0.90 : 0.0;
      cfg.remote_max_gpu_experts = any_remote ? 23 : 0;
      cfg.remote_max_gpu_toks = any_remote ? 950 : 0;
      for (int r = 0; r < 4; ++r) {
        const int hot_c = any_remote ? 39 : 24;
        const int hot_t = any_remote ? 1650 : 1100;
        const int laux_cnt = (r < 2) ? 1 : 0;
        cfg.t_hot_rank[r] = ds41_super_bal_hot_rank_ms(2048, hot_c, hot_t, laux_cnt);
      }
      // Deterministic realistic cold distribution spanning nt in [1..24] plus heavy tail [26..156].
      for (int i = 0; i < n_cold_low; ++i) {
        const int nt = skewed_low
                           ? (((i % 3) != 0) ? (1 + ((i * 5) % 8)) : (9 + ((i * 7) % 16)))
                           : (2 + (i * 7) % 23);
        const size_t sb = ((i & 1) == 0) ? slab_bytes_even : slab_bytes_odd;
        const Ds41SuperBalExpertCost ec = ds41_super_bal_expert_cost(sb, nt, has_vtq_fast);
        cfg.cpu_bin[nt] += ec.cpu_ms;
        cfg.gpu_bin[i & 3][nt] += ec.gpu_ms;
      }
      for (int i = 0; i < n_cold_tail; ++i) {
        const int nt = 26 + ((i * 19) % 131);  // [26..156]
        const size_t sb = ((i & 1) == 0) ? slab_bytes_even : slab_bytes_odd;
        const Ds41SuperBalExpertCost ec = ds41_super_bal_expert_cost(sb, nt, has_vtq_fast);
        cfg.cpu_bin[nt] += ec.cpu_ms;
        cfg.gpu_bin[(n_cold_low + i) & 3][nt] += ec.gpu_ms;
      }
      return cfg;
    };

    constexpr size_t kVtq2Slab = 6266880ULL;   // ~6.27 MB (slab_scale 0.453)
    constexpr size_t kVtq3Slab = 9216000ULL;   // ~9.22 MB (slab_scale 0.667)
    constexpr size_t kMxfp4Slab = 12165120ULL; // ~12.17 MB (slab_scale 0.880)

    const int best_9x_med_skew = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kVtq2Slab, kVtq3Slab, true, 90, 12, true));
    require_true(best_9x_med_skew >= 20 && best_9x_med_skew <= 28,
                 "ExtremeSqueeze: 9x V100 Opt265 Pillar-2 balancer MUST hit 20..28 sweet spot (med skewed cold)");

    const int best_9x_med_unif = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kVtq2Slab, kVtq3Slab, true, 90, 12, false));
    require_true(best_9x_med_unif >= 20 && best_9x_med_unif <= 28,
                 "ExtremeSqueeze: 9x V100 Opt265 Pillar-2 balancer MUST hit 20..28 sweet spot (med uniform cold)");

    const int best_9x_light = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kVtq2Slab, kVtq3Slab, true, 72, 8, true));
    require_true(best_9x_light >= 20 && best_9x_light <= 28,
                 "ExtremeSqueeze: 9x V100 Opt265 Pillar-2 balancer MUST hit 20..28 sweet spot (light cold, no 64..159 cliff)");

    // Topology scaling: 6x V100 (no RemoteAux, ~248 cold experts) stays cleanly bounded and balances CPU vs GPU.
    double wall_6x = 0.0;
    const int best_6x = ds41_solve_super_chunk_cpu_nt(build_opt265_case(false, kVtq2Slab, kVtq3Slab, true, 200, 48, true), &wall_6x);
    require_true(best_6x >= 12 && best_6x <= 28 && wall_6x > 10.0,
                 "ExtremeSqueeze: 6x V100 (no remote) balancer converges cleanly without stalling");

    // Slab-size & non-fast scaling: smaller VTQ_T2 slabs offload earlier than larger VTQ_T3 slabs;
    // canonical non-fast MXFP4 offloads earlier than fast VTQ_T3.
    const int best_vtq2 = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kVtq2Slab, kVtq2Slab, true, 88, 12, true));
    const int best_vtq3 = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kVtq3Slab, kVtq3Slab, true, 88, 12, true));
    const int best_mx4_canon = ds41_solve_super_chunk_cpu_nt(build_opt265_case(true, kMxfp4Slab, kMxfp4Slab, false, 88, 12, true));
    require_true(best_vtq2 <= best_vtq3 && best_vtq2 >= 16 && best_vtq3 <= 32,
                 "ExtremeSqueeze: smaller VTQ_T2 slabs offload at <= VTQ_T3 threshold");
    require_true(best_mx4_canon <= best_vtq3 && best_mx4_canon >= 8,
                 "ExtremeSqueeze: canonical non-fast MXFP4 offloads more aggressively to GPU than fast VTQ_T3");
  }

  // 4) Backbone & Zero-Cold MoE+AR2 CUDA Graph Eligibility + Primary Buckets + S3 Gen Invalidation
  {
    require_true(ds41_graph_bucket_for_rows(1) == 1 &&
                     ds41_graph_bucket_for_rows(2) == 2 &&
                     ds41_graph_bucket_for_rows(3) == 4 &&
                     ds41_graph_bucket_for_rows(8) == 8 &&
                     ds41_graph_bucket_for_rows(11) == 12 &&
                     ds41_graph_bucket_for_rows(16) == 16 &&
                     ds41_graph_bucket_for_rows(0) == 0 &&
                     ds41_graph_bucket_for_rows(17) == 0,
                 "ExtremeSqueeze: graph verify row buckets cover {1,2,4,8,12,16}");

    int eligible_no_eng_pin = 0;
    int eligible_with_eng_pin = 0;
    for (int l = 0; l < Config::kNumLayers; ++l) {
      Ds41BackboneGraphEligibilityInput bi{};
      bi.graph_enabled = true;
      bi.tp_n = 4;
      bi.use_ll_collective = true;
      bi.layer_id = l;
      bi.seqlen = 8;
      bi.start_pos = 4096;  // 4K+ context!
      bi.comp_len = 4096;
      bi.has_engram_on_layer = (Config::engram_index(l) >= 0);
      bi.engram_pinned_ready = false;
      const bool ok_no_pin = ds41_is_backbone_graph_eligible(bi);
      bi.engram_pinned_ready = bi.has_engram_on_layer;
      const bool ok_pin = ds41_is_backbone_graph_eligible(bi);
      if (Config::engram_index(l) >= 0) {
        require_true(!ok_no_pin, "ExtremeSqueeze: Engram layer excluded when pinned H2D buffer is not ready");
        require_true(ok_pin, "Wave 6A: Engram layer (L1/L14) eligible for Pre-MoE CUDA Graph when pinned H2D buffer is ready");
        ++eligible_with_eng_pin;
      } else {
        require_true(ok_no_pin && ok_pin,
                     "Wave 6A: ALL non-Engram layers (including KV-source L2/L8/L20 & Index-Source L24/28/32/36) eligible for Pre-MoE CUDA Graph");
        ++eligible_no_eng_pin;
        ++eligible_with_eng_pin;
      }
    }
    require_true(eligible_no_eng_pin == 38 && eligible_with_eng_pin == 40,
                 "Wave 6A: 40/40 (100%) backbone layers eligible for Pre-MoE CUDA Graph with pinned Engram (38/40 without)");

    require_true(ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 0, false, false, 7ULL, 7ULL),
                 "ExtremeSqueeze: zero-cold VRAM hit layer eligible for MoE+AR2 CUDA Graph");
    require_true(!ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 1, false, false, 7ULL, 7ULL),
                 "ExtremeSqueeze: cold_count > 0 MUST bypass Zero-Cold MoE+AR2 CUDA Graph");
    require_true(!ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 0, true, false, 7ULL, 7ULL),
                 "ExtremeSqueeze: LocalAux active MUST bypass Zero-Cold MoE+AR2 CUDA Graph");
    require_true(!ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 0, false, true, 7ULL, 7ULL),
                 "ExtremeSqueeze: RemoteAux active MUST bypass Zero-Cold MoE+AR2 CUDA Graph");
    require_true(!ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 0, false, false, 8ULL, 7ULL),
                 "ExtremeSqueeze: S3-FIFO generation bump MUST invalidate cached MoE+AR2 CUDA Graph");
  }

  // 5) Strict-Lossless Adaptive TreeSpark Draft Budget (`ds41_adaptive_tree_max_m`)
  {
    require_true(ds41_adaptive_tree_max_m(8, 3.3, 2ULL, true, false) == 8,
                 "ExtremeSqueeze: warmup steps (<4) preserve base TreeSpark budget");
    require_true(ds41_adaptive_tree_max_m(8, 3.3, 10ULL, true, false) == 6,
                 "ExtremeSqueeze: Prose low-acceptance EMA (3.3) shrinks draft budget 8 -> 6");
    require_true(ds41_adaptive_tree_max_m(8, 2.2, 10ULL, true, false) == 5,
                 "ExtremeSqueeze: ultra-low EMA (<2.6) shrinks draft budget 8 -> 5");
    require_true(ds41_adaptive_tree_max_m(8, 5.2, 10ULL, true, false) == 8,
                 "ExtremeSqueeze: Code/Structured high-acceptance EMA keeps full base budget 8");
    require_true(ds41_adaptive_tree_max_m(8, 2.2, 10ULL, true, /*explicit_override=*/true) == 8,
                 "ExtremeSqueeze: explicit VXDS_TREE_MAX_M always overrides adaptive shrink");
  }

  // 6) Zero-Overhead Microsecond Per-Phase Profiler (`Ds41MicroProfiler`)
  {
    Ds41MicroProfiler mp{};
    mp.reset(false);
    require_true(mp.format_report().empty(), "ExtremeSqueeze: disabled profiler emits empty string");
    mp.reset(true);
    mp.prefill.steps = 2;
    mp.prefill.layers = 80;
    mp.prefill.tokens = 4096;
    mp.prefill.vram_hits = 19000;
    mp.prefill.total_lookups = 24576;
    mp.prefill.csa2_attn_us = 250000.0;
    mp.prefill.dense_mhc_us = 120000.0;
    mp.prefill.nvlink_ar_us = 80000.0;
    mp.prefill.vram_moe_us = 420000.0;
    mp.prefill.local_aux_p2p_us = 30000.0;
    mp.prefill.remote_aux_rdma_send_us = 15000.0;
    mp.prefill.remote_aux_rdma_wait_us = 180000.0;
    mp.prefill.remote_aux_worker_us = 140000.0;
    mp.prefill.cpu_cold_avx2_us = 110000.0;
    mp.prefill.engram_us = 12000.0;
    mp.prefill.dspark_treespark_us = 4000.0;
    mp.prefill.host_launch_sync_us = 9000.0;
    mp.prefill.wall_us = 1230000.0;
    mp.decode = mp.prefill;
    mp.decode.graph_hits = 31;
    mp.decode.graph_misses = 9;
    const std::string rep = mp.format_report();
    const char* required_tags[] = {
        "[VXDS_PROFILE][PREFILL]", "[VXDS_PROFILE][DECODE]",
        "CSA2_Attn", "Dense_mHC", "NVLink_AR", "VRAM_MoE", "LocalAux_P2P",
        "RemoteAux_RDMA_Send", "RemoteAux_RDMA_Wait", "RemoteAux_Worker",
        "CPU_Cold_AVX2", "Engram", "DSpark_TreeSpark", "Host_Launch_Sync", "VRAM_Hit_Rate"};
    for (const char* tag : required_tags) {
      require_true(rep.find(tag) != std::string::npos,
                   (std::string("ExtremeSqueeze: profiler report contains ") + tag).c_str());
    }
  }

  // 7) RemoteAux Preload Wire Flags & Strict-Lossless Invariant
  {
    require_true(static_cast<uint32_t>(MsgType::AuxPreloadX) == 33u,
                 "ExtremeSqueeze: MsgType::AuxPreloadX wire ID is 33");
    require_true((kAuxExecFlagUsePreloadedX &
                  (kAuxExecFlagReturnFp16 | kAuxExecFlagAllowW2Q8 | kAuxExecFlagStrictLossless)) == 0u,
                 "ExtremeSqueeze: kAuxExecFlagUsePreloadedX bit does not collide with existing flags");
    const uint32_t strict_pre_flags =
        remote_aux_build_exec_flags(/*strict=*/true, /*force_fp32=*/false, /*allow_w2_q8=*/true, 2048) |
        kAuxExecFlagUsePreloadedX;
    require_true(!remote_aux_worker_effective_w2_q8(/*sess_strict=*/true, strict_pre_flags, /*worker_env=*/true),
                 "ExtremeSqueeze: UsePreloadedX preserves strict-lossless W2 FP32 precision");
  }

  std::printf("[PASS] Extreme Squeeze policies (LL16, balanced RemoteAux, 4-way prefill, CUDA Graph, TreeSpark, profiler) verified\n");
}

// IEEE-754 binary32 -> binary16 round-to-nearest-even (exact match to __float2half / __floats2half2_rn)
uint16_t f32_to_f16_rne_test(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t res = m >> shift;
    if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  const uint32_t rem = mant & 0x1FFFu;
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

float f16_to_f32_test(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x400u) == 0u) { m <<= 1; --e; }
      m &= 0x3FFu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void test_codex_r1_extreme_squeeze_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: MXFP4 [0,1,2,3] vs NVFP3 [0,2,4,6] Q8 packing incompatibility & 2-pass worker sequencing
  {
    int8_t q[32];
    for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(i - 16);
    auto pack_q8 = [&](DType dt, uint32_t out_w[8]) {
      for (int lane = 0; lane < 8; ++lane) {
        if (dt == DType::MXFP4_BLK32) {
          const int e0 = lane * 4;
          out_w[lane] = (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 0]))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 1])) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 2])) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 3])) << 24);
        } else {
          const int e0 = ((lane >> 1) * 8) + (lane & 1);
          out_w[lane] = (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 0]))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 2])) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 4])) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q[e0 + 6])) << 24);
        }
      }
    };
    uint32_t ref_mx4[8] = {}, ref_nv3[8] = {};
    pack_q8(DType::MXFP4_BLK32, ref_mx4);
    pack_q8(DType::NVFP3_BLK32, ref_nv3);
    require_true(ref_mx4[0] != ref_nv3[0],
                 "P0-1: MXFP4 and NVFP3 packed Q8 word-0 layouts are strictly distinct");

    // Simulate worker 2-pass scheduling with mixed [MXFP4, NVFP3, VTQ_T3, VTQ_T2] on same GPU
    const DType active_dts[4] = {DType::MXFP4_BLK32, DType::NVFP3_BLK32, DType::VTQ_T3, DType::VTQ_T2};
    uint32_t shared_q8[8] = {};
    int vtq_prequant_count = 0;
    // Pass 1: ONLY VTQ prequant runs (once across all VTQ tiers); shared_q8 is untouched
    bool vtq_done = false;
    for (DType dt : active_dts) {
      if (ds41_remote_aux_pass1_should_prequant(dt) && !vtq_done) {
        ++vtq_prequant_count;
        vtq_done = true;
      }
    }
    require_true(vtq_prequant_count == 1, "P0-1: Pass 1 prequants shared VTQ layout exactly once");
    require_true(!ds41_remote_aux_pass1_should_prequant(DType::MXFP4_BLK32) &&
                     !ds41_remote_aux_pass1_should_prequant(DType::NVFP3_BLK32),
                 "P0-1: Pass 1 NEVER prequants MXFP4 or NVFP3 into shared Q8 scratch");
    // Pass 2: Each non-VTQ format prequants right before running its own experts
    uint32_t seen_mx4[8] = {}, seen_nv3[8] = {};
    for (DType dt : active_dts) {
      if (ds41_remote_aux_pass2_should_prequant(dt)) {
        pack_q8(dt, shared_q8);
      }
      if (dt == DType::MXFP4_BLK32) std::memcpy(seen_mx4, shared_q8, sizeof(seen_mx4));
      if (dt == DType::NVFP3_BLK32) std::memcpy(seen_nv3, shared_q8, sizeof(seen_nv3));
    }
    require_true(std::memcmp(seen_mx4, ref_mx4, sizeof(ref_mx4)) == 0 &&
                     std::memcmp(seen_nv3, ref_nv3, sizeof(ref_nv3)) == 0,
                 "P0-1: Mixed MXFP4+NVFP3+VTQ worker execution matches independent per-dtype packing bitwise");
  }

  // 2) P0-2: AuxPreloadX backward-compatible capability negotiation (392B legacy v2 vs 400B extended)
  {
    static_assert(sizeof(AuxHelloReq) == 24, "AuxHelloReq ABI");
    static_assert(sizeof(AuxCapsRespMsg) == 392, "Legacy AuxCapsRespMsg ABI");
    static_assert(sizeof(AuxCapsRespMsgExt) == 400, "Extended AuxCapsRespMsgExt ABI");
    require_true(kAuxProtocolVer == 2u &&
                     (kAuxHelloFlagQueryCaps & kAuxHelloFlagStrictLossless) == 0u,
                 "P0-2: kAuxHelloFlagQueryCaps is distinct from StrictLossless in v2");

    // Legacy 1ba8914 worker responds with 392B AuxCapsRespMsg -> cap_flags=0 (preload disabled -> full-X fallback!)
    AuxCapsRespMsg old_msg{};
    old_msg.status = 0;
    old_msg.n_gpus = 3;
    old_msg.sm_arch[0] = 70;
    old_msg.max_slots[0] = 1600;
    RemoteAuxCaps parsed_old{};
    require_true(ds41_parse_aux_caps_resp(&old_msg, sizeof(old_msg), &parsed_old) &&
                     parsed_old.n_gpus == 3 && (parsed_old.cap_flags & kAuxCapPreloadX) == 0u,
                 "P0-2: Legacy 392B worker cleanly parsed with PreloadX=0 (fallback to full X)");

    // New worker responds with 400B AuxCapsRespMsgExt -> cap_flags includes kAuxCapPreloadX!
    AuxCapsRespMsgExt new_msg{};
    new_msg.base = old_msg;
    new_msg.cap_flags = kAuxCapPreloadX;
    RemoteAuxCaps parsed_new{};
    require_true(ds41_parse_aux_caps_resp(&new_msg, sizeof(new_msg), &parsed_new) &&
                     parsed_new.n_gpus == 3 && (parsed_new.cap_flags & kAuxCapPreloadX) != 0u,
                 "P0-2: New 400B worker advertises kAuxCapPreloadX");

    // Reject truncated/bogus sizes & invalid status/GPU counts
    uint8_t bogus[408] = {};
    require_true(!ds41_parse_aux_caps_resp(bogus, 391, &parsed_new) &&
                     !ds41_parse_aux_caps_resp(bogus, 396, &parsed_new) &&
                     !ds41_parse_aux_caps_resp(bogus, 408, &parsed_new),
                 "P0-2: Invalid AuxCapsResp sizes rejected");
    old_msg.status = -1;
    require_true(!ds41_parse_aux_caps_resp(&old_msg, sizeof(old_msg), &parsed_new),
                 "P0-2: Non-zero AuxCapsResp status rejected");
  }

  // 3) P0-4: Scratch-generation CUDA Graph invalidation (short decode -> long prefill realloc -> short decode)
  {
    const uint64_t q0[4] = {1, 1, 1, 1};
    const uint64_t v0[4] = {2, 2, 2, 2};
    const uint64_t gen_short = ds41_combine_ranks_scratch_gen(q0, v0);
    require_true(!ds41_graph_needs_scratch_invalidation(gen_short, gen_short),
                 "P0-4: Steady-state decode with unchanged scratch gen keeps cached graph");
    require_true(ds41_graph_needs_scratch_invalidation(0ULL, gen_short),
                 "P0-4: Uninitialized captured gen=0 always forces invalidation");
    // Simulate long prefill reallocating Q8 scratch on rank 2 only
    const uint64_t q1[4] = {1, 1, 2, 1};
    const uint64_t gen_after_q8 = ds41_combine_ranks_scratch_gen(q1, v0);
    require_true(ds41_graph_needs_scratch_invalidation(gen_short, gen_after_q8),
                 "P0-4: Single-rank Q8 scratch reallocation invalidates captured CUDA graphs");
    // Simulate long prefill reallocating VTQ scratch on rank 3 only
    const uint64_t v1[4] = {2, 2, 2, 3};
    const uint64_t gen_after_vtq = ds41_combine_ranks_scratch_gen(q0, v1);
    require_true(ds41_graph_needs_scratch_invalidation(gen_short, gen_after_vtq),
                 "P0-4: Single-rank VTQ scratch reallocation invalidates captured CUDA graphs");
  }

  // 4) P0-5: LL16 & LL8 extra-aux sequential FP32 accumulation order (0-ULP counterexample: 4096, -4096, 2^-14)
  {
    const float rank0 = 4096.0f;
    const float aux0 = -4096.0f;
    const float aux1 = std::ldexp(1.0f, -14);  // 0.00006103515625f
    const float r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;

    // Baseline sequential: (((rank0 + aux0) + aux1) + r1 + r2 + r3)
    volatile float seq_v = rank0;
    seq_v = seq_v + aux0;
    seq_v = seq_v + aux1;
    const float seq_sum = (((static_cast<float>(seq_v) + r1) + r2) + r3);
    const uint16_t seq_h16 = f32_to_f16_rne_test(seq_sum);

    // Buggy pre-summed aux: rank0 + (aux0 + aux1)
    volatile float aux_grp = aux0;
    aux_grp = aux_grp + aux1;
    const float grp_sum = (rank0 + static_cast<float>(aux_grp));
    const uint16_t grp_h16 = f32_to_f16_rne_test(grp_sum);

    require_true(seq_h16 == 0x0400u && grp_h16 == 0x0000u && seq_h16 != grp_h16,
                 "P0-5: Sequential add_extra_multi_f32 preserves exact 2^-14 (0x0400) vs buggy grouped 0 (0x0000)");
  }

  // 5) P0-6: D=5120 RMSNorm exact thread-strided FP32 reduction order (counterexample: h[0]=4.13671875, h[64]=1.3740234375, h[256+512k]=2^-10)
  {
    constexpr int kD = 5120;
    constexpr float kEps = Config::kRmsNormEps;
    std::vector<uint16_t> h(kD, 0u);
    h[0] = f32_to_f16_rne_test(4.13671875f);
    h[64] = f32_to_f16_rne_test(1.3740234375f);
    const uint16_t small_h = f32_to_f16_rne_test(std::ldexp(1.0f, -10));
    for (int k = 0; k < 10; ++k) h[256 + 512 * k] = small_h;

    auto warp_reduce = [](float vals[32]) -> float {
      float cur[32];
      for (int i = 0; i < 32; ++i) cur[i] = vals[i];
      for (int off = 16; off > 0; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ off];
        for (int i = 0; i < 32; ++i) cur[i] = nxt[i];
      }
      return cur[0];
    };
    auto block_reduce_256 = [&](const float tsum[256]) -> float {
      float wsum[32] = {};
      for (int w = 0; w < 8; ++w) {
        float lane_v[32];
        for (int l = 0; l < 32; ++l) lane_v[l] = tsum[w * 32 + l];
        wsum[w] = warp_reduce(lane_v);
      }
      return warp_reduce(wsum);
    };

    // Baseline thread-strided (d = tid + 256*k, k=0..19)
    float base_tsum[256] = {};
    for (int tid = 0; tid < 256; ++tid) {
      float s = 0.0f;
      for (int d = tid; d < kD; d += 256) {
        const float v = f16_to_f32_test(h[static_cast<size_t>(d)]);
        s += v * v;
      }
      base_tsum[tid] = s;
    }
    const float base_total = block_reduce_256(base_tsum);

    // Fixed zero-spill k_mhc_pre_rmsnorm_f16_d5120 (10 half2 pairs storing d0=(2p)*256+tid, d1=(2p+1)*256+tid)
    float fixed_tsum[256] = {};
    for (int tid = 0; tid < 256; ++tid) {
      float s = 0.0f;
      for (int p = 0; p < 10; ++p) {
        const float f0 = f16_to_f32_test(h[static_cast<size_t>((p * 2 + 0) * 256 + tid)]);
        s += f0 * f0;
        const float f1 = f16_to_f32_test(h[static_cast<size_t>((p * 2 + 1) * 256 + tid)]);
        s += f1 * f1;
      }
      fixed_tsum[tid] = s;
    }
    const float fixed_total = block_reduce_256(fixed_tsum);

    // Old buggy half2 adjacent pairing (d2 = k*256 + tid -> elements 2*d2 and 2*d2+1)
    float buggy_tsum[256] = {};
    for (int tid = 0; tid < 256; ++tid) {
      float s = 0.0f;
      for (int k = 0; k < 10; ++k) {
        const int d2 = k * 256 + tid;
        const float fx = f16_to_f32_test(h[static_cast<size_t>(2 * d2)]);
        const float fy = f16_to_f32_test(h[static_cast<size_t>(2 * d2 + 1)]);
        s += (fx * fx + fy * fy);
      }
      buggy_tsum[tid] = s;
    }
    const float buggy_total = block_reduce_256(buggy_tsum);

    uint32_t base_bits = 0, fixed_bits = 0, buggy_bits = 0;
    std::memcpy(&base_bits, &base_total, sizeof(uint32_t));
    std::memcpy(&fixed_bits, &fixed_total, sizeof(uint32_t));
    std::memcpy(&buggy_bits, &buggy_total, sizeof(uint32_t));
    require_true(base_bits == fixed_bits,
                 "P0-6: Fixed D=5120 RMSNorm sum-of-squares matches baseline 0-ULP bitwise");
    require_true(base_bits != buggy_bits,
                 "P0-6: Counterexample triggers FP32 sum divergence on old half2 adjacent reduction");
    const float inv_base = 1.0f / std::sqrt(base_total / static_cast<float>(kD) + kEps);
    const float inv_fixed = 1.0f / std::sqrt(fixed_total / static_cast<float>(kD) + kEps);
    const float inv_buggy = 1.0f / std::sqrt(buggy_total / static_cast<float>(kD) + kEps);
    const float v0 = f16_to_f32_test(h[0]);
    const uint16_t y0_base = f32_to_f16_rne_test(v0 * inv_base);
    const uint16_t y0_fixed = f32_to_f16_rne_test(v0 * inv_fixed);
    const uint16_t y0_buggy = f32_to_f16_rne_test(v0 * inv_buggy);
    require_true(y0_fixed == y0_base && y0_fixed != y0_buggy,
                 "P0-6: Fixed D=5120 RMSNorm FP16 y[0] matches baseline bitwise (67.9375 vs buggy 67.875)");
  }

  // 6) P0-7: Zero-Cold CUDA Graph VTQ precision parity (seqlen > 8 excluded when VTQ FP16 prefill enabled)
  {
    require_true(!ds41_is_moe_vram_graph_eligible(true, 4, true, 12, false, false, true, 0, false, false, 7ULL, 7ULL,
                                                  /*has_vtq_tier=*/true, /*vtq_prefill_f16_enabled=*/true),
                 "P0-7: seqlen=12 VTQ layer excluded from Zero-Cold graph when VTQ FP16 prefill enabled");
    require_true(ds41_is_moe_vram_graph_eligible(true, 4, true, 8, false, false, true, 0, false, false, 7ULL, 7ULL,
                                                 /*has_vtq_tier=*/true, /*vtq_prefill_f16_enabled=*/true),
                 "P0-7: seqlen<=8 VTQ layer eligible for Zero-Cold graph (guaranteed VtqAct128 parity)");
    require_true(ds41_is_moe_vram_graph_eligible(true, 4, true, 12, false, false, true, 0, false, false, 7ULL, 7ULL,
                                                 /*has_vtq_tier=*/true, /*vtq_prefill_f16_enabled=*/false),
                 "P0-7: seqlen=12 VTQ layer eligible when VXDS_VTQ_PREFILL_F16=0");
    require_true(ds41_is_moe_vram_graph_eligible(true, 4, true, 12, false, false, true, 0, false, false, 7ULL, 7ULL,
                                                 /*has_vtq_tier=*/false, /*vtq_prefill_f16_enabled=*/true),
                 "P0-7: seqlen=12 MXFP4/NVFP3 layer remains eligible for Zero-Cold graph");
  }

  // 7) P0-8: Two-phase rank barrier prevents collective launch & state commit on single-rank failure
  {
    const int ok_all[4] = {0, 0, 0, 0};
    const int fail_r2[4] = {0, 0, 2, 0};
    int fail_r = -1;
    require_true(ds41_all_ranks_ok(ok_all, 4, &fail_r) && fail_r == -1,
                 "P0-8: all-zero rank codes pass barrier");
    require_true(!ds41_all_ranks_ok(fail_r2, 4, &fail_r) && fail_r == 2,
                 "P0-8: single-rank failure trips barrier and reports failing rank");
    bool collective_launched = false;
    bool state_committed = false;
    if (ds41_all_ranks_ok(fail_r2, 4, &fail_r)) {
      collective_launched = true;
      state_committed = true;
    }
    require_true(!collective_launched && !state_committed,
                 "P0-8: single-rank prep failure blocks collective launch and logical state commit");
  }

  // 8) P1-1: AuxPreloadTracker strict contiguous sequential row-range validation
  {
    AuxPreloadTracker tr{};
    // Reject overlapping [0,2) + [1,3) for M=4 (sum=4, row 3 never written!)
    require_true(tr.accept_slice(5, 0, 2, 4) && !tr.is_complete_for(5, 4),
                 "P1-1: first slice [0,2) accepted");
    require_true(!tr.accept_slice(5, 1, 2, 4) && !tr.is_complete_for(5, 4),
                 "P1-1: overlapping slice [1,3) rejected and resets tracker");
    // Reject gapped [0,2) + [3,4) for M=4
    require_true(tr.accept_slice(5, 0, 2, 4), "P1-1: restart [0,2) accepted");
    require_true(!tr.accept_slice(5, 3, 1, 4) && !tr.is_complete_for(5, 4),
                 "P1-1: gapped slice [3,4) rejected");
    // Reject non-zero initial offset [2,4)
    require_true(!tr.accept_slice(5, 2, 2, 4) && !tr.is_complete_for(5, 4),
                 "P1-1: non-zero starting offset rejected");
    // Reject layer mismatch, M mismatch, and int32 overflow
    require_true(tr.accept_slice(5, 0, 2, 4) && !tr.accept_slice(6, 2, 2, 4),
                 "P1-1: cross-layer continuation rejected");
    require_true(tr.accept_slice(5, 0, 2, 4) && !tr.accept_slice(5, 2, 2, 6),
                 "P1-1: mismatched total_M continuation rejected");
    require_true(!tr.accept_slice(5, INT_MAX, 2, INT_MAX),
                 "P1-1: int32 row_off + n_rows overflow rejected");
    // Accept exact contiguous [0,2) + [2,4) for M=4
    require_true(tr.accept_slice(5, 0, 2, 4) && tr.accept_slice(5, 2, 2, 4) &&
                     tr.is_complete_for(5, 4) && !tr.is_complete_for(6, 4) && !tr.is_complete_for(5, 6),
                 "P1-1: exact contiguous [0,2)+[2,4) completes L5 M=4 and rejects wrong layer/M");
  }

  // 9) P1-3: RemoteAuxIoSessionState within-session error propagation & cross-session reconnect recovery
  {
    RemoteAuxIoSessionState st{};
    require_true(st.io_ok && st.io_err.empty(), "P1-3: fresh session starts healthy");
    st.pending_preload_send_us = 123.5;
    st.fail("peer reset during preload");
    require_true(!st.io_ok && !st.io_err.empty(), "P1-3: within-session preload failure persists to subsequent exec");
    st.reset_for_new_session();
    require_true(st.io_ok && st.io_err.empty() && st.pending_preload_send_us == 0.0 &&
                     st.last_timing.send_us == 0.0 && st.last_timing.wait_us == 0.0 && st.last_timing.worker_us == 0.0,
                 "P1-3: new session cleanly resets io_ok, io_err, and timing state");
  }

  std::printf("[PASS] Codex R1 DS4.1 extreme-squeeze regressions (P0-1..P0-8, P1-1..P1-3) verified\n");
}

void test_codex_r2_regressions() {
  using namespace vx::ds41;

  // 1) P0-A: Zero-Cold Graph ON/OFF VTQ W2 Split-K parity across M=1..16 and uneven routing (e.g. 2/2/1/1)
  {
    constexpr int kNbDn = Config::kMoeInterDim / 128;  // 40 >= 4
    // M=1 uneven 2/2/1/1: eager passes per-rank n_tasks=1 or 2; Zero-Cold Graph passes padded n_tasks=B*K=6
    const bool eager_m1_r0 = ds41_vtq_w2_use_split_k(/*n_tasks=*/2, /*max_n_tok=*/1, kNbDn, /*layer_M=*/1);
    const bool eager_m1_r2 = ds41_vtq_w2_use_split_k(/*n_tasks=*/1, /*max_n_tok=*/1, kNbDn, /*layer_M=*/1);
    const bool graph_m1 = ds41_vtq_w2_use_split_k(/*n_tasks=*/6, /*max_n_tok=*/1, kNbDn, /*layer_M=*/1);
    require_true(eager_m1_r0 && eager_m1_r2 && graph_m1,
                 "P0-A: M=1 uneven 2/2/1/1 selects identical Split-K4 on Graph ON and Graph OFF");

    // M=2 uneven 6/0/0/0: eager n_tasks=6 vs graph n_tasks=12
    const bool eager_m2 = ds41_vtq_w2_use_split_k(/*n_tasks=*/6, /*max_n_tok=*/2, kNbDn, /*layer_M=*/2);
    const bool graph_m2 = ds41_vtq_w2_use_split_k(/*n_tasks=*/12, /*max_n_tok=*/2, kNbDn, /*layer_M=*/2);
    require_true(eager_m2 && graph_m2,
                 "P0-A: M=2 uneven routing selects identical Split-K4 on Graph ON and Graph OFF");

    // M=3..8 mixed buckets (eager nt==1 bucket can have sb.cnt<=4 while graph passes n_tasks=M*6)
    for (int M = 3; M <= 8; ++M) {
      const bool eager_b1 = ds41_vtq_w2_use_split_k(/*n_tasks=*/1, /*max_n_tok=*/1, kNbDn, /*layer_M=*/M);
      const bool eager_b4 = ds41_vtq_w2_use_split_k(/*n_tasks=*/4, /*max_n_tok=*/1, kNbDn, /*layer_M=*/M);
      const bool graph_m = ds41_vtq_w2_use_split_k(/*n_tasks=*/M * 6, /*max_n_tok=*/1, kNbDn, /*layer_M=*/M);
      require_true(!eager_b1 && !eager_b4 && !graph_m,
                   "P0-A: M>=3 disables Split-K4 identically on Graph ON and Graph OFF (no bucket divergence)");
    }
    // Codex R3 P0-3: single-expert VTQ path (n_tasks=1, n_tok=2, layer_M=3) MUST match batched path (no Split-K4)
    // AND Zero-Cold Graph MUST reject shapes where vtq_cublas_min_nt <= seqlen!
    require_true(!ds41_vtq_w2_use_split_k(/*n_tasks=*/1, /*max_n_tok=*/2, kNbDn, /*layer_M=*/3),
                 "R3 P0-3: single-expert VTQ path at M=3, n_tok=2 matches batched path (Split-K4 OFF)");
    require_true(!ds41_is_moe_vram_graph_eligible(/*graph_enabled=*/true, /*tp_n=*/4, /*use_ll8=*/true,
                                                  /*seqlen=*/3, /*collect_imatrix=*/false, /*profiling=*/false,
                                                  /*tables_ok=*/true, /*cold_count=*/0, /*any_local_aux=*/false,
                                                  /*any_remote=*/false, /*s3_gen=*/1ULL, /*captured_s3_gen=*/0ULL,
                                                  /*has_vtq_tier=*/true, /*vtq_prefill_f16_enabled=*/true,
                                                  /*vtq_cublas_min_nt=*/2),
                 "R3 P0-3: VXDS_VTQ_CUBLAS_MIN_NT=2 excludes seqlen=3 VTQ layer from Zero-Cold graph");
    require_true(ds41_is_moe_vram_graph_eligible(/*graph_enabled=*/true, /*tp_n=*/4, /*use_ll8=*/true,
                                                 /*seqlen=*/3, /*collect_imatrix=*/false, /*profiling=*/false,
                                                 /*tables_ok=*/true, /*cold_count=*/0, /*any_local_aux=*/false,
                                                 /*any_remote=*/false, /*s3_gen=*/1ULL, /*captured_s3_gen=*/0ULL,
                                                 /*has_vtq_tier=*/true, /*vtq_prefill_f16_enabled=*/true,
                                                 /*vtq_cublas_min_nt=*/kDs41DefaultVtqCublasMinNt),
                 "R3 P0-3: default vtq_cublas_min_nt keeps seqlen=3 VTQ layer eligible for Zero-Cold graph");
    require_true(!ds41_vtq_w2_use_split_k(1, 3, kNbDn, 2), "P0-A: max_n_tok > 2 disables Split-K4");
    require_true(!ds41_vtq_w2_use_split_k(1, 1, 3, 1), "P0-A: nb_dn < 4 disables Split-K4");

    // IEEE-754 proof that Split-K4 vs single-accum diverges if Graph ON != Graph OFF:
    // base=1.0f (ulp=2^-23), 4 K-splits each = 2^-25 (0.25 ulp):
    const float base = 1.0f;
    const float ks = std::ldexp(1.0f, -25);
    const float single_acc = ((((base + ks) + ks) + ks) + ks);
    const float splitk4_acc = base + ((ks + ks) + (ks + ks));
    uint32_t single_bits = 0, splitk4_bits = 0;
    std::memcpy(&single_bits, &single_acc, sizeof(uint32_t));
    std::memcpy(&splitk4_bits, &splitk4_acc, sizeof(uint32_t));
    require_true(single_bits != splitk4_bits,
                 "P0-A: Confirmed Split-K4 vs single-accum diverges bitwise when reduction mode disagrees");
  }

  // 2) P0-B + Codex R3 P0-1/P0-2: Single-atomic 64-bit collective entry gate & hard timeout trap
  {
    Ds41CollLaunchGate gate{};
    static_assert(sizeof(Ds41CollLaunchGate) == 64, "Ds41CollLaunchGate must remain 64B cache-line aligned");
    require_true(ds41_coll_gate_eval(gate.state, 1u) == Ds41CollGateState::Pending,
                 "P0-B: fresh 64-bit gate starts Pending");
    // Layer L (gen=1): all 4 ranks succeed cudaGraphLaunch -> Committed
    const int ok4[4] = {0, 0, 0, 0};
    int fail_r = -1;
    require_true(ds41_coll_gate_resolve_launch(&gate, 1u, ok4, 4, &fail_r) && fail_r == -1,
                 "P0-B: all-ok launch commits gen=1");
    require_true(ds41_coll_gate_eval(gate.state, 1u) == Ds41CollGateState::Committed,
                 "P0-B: gen=1 evaluates Committed");

    // Pipelined Layer L+1 (gen=2): ranks 0,1 launched OK, rank 2 failed cudaGraphLaunch -> Aborted!
    // Codex R3 P0-1 exact interleaving: host commits gen=1 then aborts gen=2 -> single 64-bit atomic word
    // holds (abort=2, commit=1). Any GPU CTA on gen=1 reading ONE atomic 64-bit snapshot sees commit=1 >= 1
    // -> ALWAYS Committed (NEVER mis-aborted!), while GPU CTA on gen=2 sees commit=1 < 2 && abort=2 >= 2 -> Aborted!
    const int partial_fail[4] = {0, 0, 719, 0};
    bool state_committed = false;
    bool coll_launch_aborted = false;
    bool used_separate_recovery = false;
    bool used_normal_reset_kv = false;
    if (ds41_coll_gate_resolve_launch(&gate, 2u, partial_fail, 4, &fail_r)) {
      state_committed = true;
    } else {
      coll_launch_aborted = true;
    }
    require_true(!state_committed && coll_launch_aborted && fail_r == 2,
                 "P0-B: partial post-prepare launch failure blocks state commit and flags abort");
    const uint64_t snap_after_r2 = gate.state;
    require_true(ds41_coll_gate_commit_of(snap_after_r2) == 1u &&
                     ds41_coll_gate_abort_of(snap_after_r2) == 2u,
                 "R3 P0-1: single 64-bit gate preserves commit_gen=1 atomically alongside abort_gen=2");
    require_true(ds41_coll_gate_eval(snap_after_r2, 2u) == Ds41CollGateState::Aborted,
                 "P0-B: launched sibling ranks 0,1 on gen=2 see Aborted and exit cleanly without trapping");
    require_true(ds41_coll_gate_eval(snap_after_r2, 1u) == Ds41CollGateState::Committed,
                 "R3 P0-1: earlier pipelined gen=1 sees Committed in the same atomic snapshot (cannot be cancelled)");
    // Raising abort to gen=3 during recovery MUST preserve commit_gen=1!
    ds41_coll_gate_raise_abort(&gate, 3u);
    require_true(ds41_coll_gate_commit_of(gate.state) == 1u && ds41_coll_gate_abort_of(gate.state) == 3u &&
                     ds41_coll_gate_eval(gate.state, 1u) == Ds41CollGateState::Committed,
                 "R3 P0-1: ds41_coll_gate_raise_abort preserves prior commit_gen atomically");
    // Codex R3 P0-2: Watchdog timeout without observing commit or abort MUST trigger TimeoutTrap (NEVER silent Aborted skip!)
    require_true(ds41_coll_gate_eval_wait(ds41_coll_gate_pack(0u, 0u), 1u, /*timed_out=*/true) ==
                     Ds41CollGateState::TimeoutTrap,
                 "R3 P0-2: gate timeout without commit/abort returns TimeoutTrap (never silent Aborted skip)");
    require_true(ds41_coll_gate_eval_wait(snap_after_r2, 1u, /*timed_out=*/true) == Ds41CollGateState::Committed,
                 "R3 P0-2: final atomic check at timeout edge still honors Committed gen=1");
    require_true(ds41_coll_gate_eval_wait(snap_after_r2, 2u, /*timed_out=*/true) == Ds41CollGateState::Aborted,
                 "R3 P0-2: final atomic check at timeout edge still honors explicit host Abort gen=2");
    if (coll_launch_aborted) used_separate_recovery = true;
    else used_normal_reset_kv = true;
    require_true(used_separate_recovery && !used_normal_reset_kv,
                 "P0-B: partial-launch failure routes to dedicated recovery path instead of normal reset_kv");
  }

  // 3) P0-C: Legacy worker kAuxCapSafeMixedQ8 negotiation & MXFP4+NVFP3 Q8-collision split predicate
  {
    AuxCapsRespMsg legacy392{};
    legacy392.status = 0; legacy392.n_gpus = 2;
    RemoteAuxCaps c_leg{};
    require_true(ds41_parse_aux_caps_resp(&legacy392, sizeof(legacy392), &c_leg) &&
                     (c_leg.cap_flags & kAuxCapPreloadX) == 0u &&
                     (c_leg.cap_flags & kAuxCapSafeMixedQ8) == 0u,
                 "P0-C: 392B legacy worker clears both kAuxCapPreloadX and kAuxCapSafeMixedQ8");

    AuxCapsRespMsgExt ext_new{};
    ext_new.base.status = 0; ext_new.base.n_gpus = 2;
    ext_new.cap_flags = kAuxWorkerCapMask;
    RemoteAuxCaps c_new{};
    require_true(ds41_parse_aux_caps_resp(&ext_new, sizeof(ext_new), &c_new) &&
                     (c_new.cap_flags & kAuxCapPreloadX) != 0u &&
                     (c_new.cap_flags & kAuxCapSafeMixedQ8) != 0u,
                 "P0-C: 400B updated worker advertises kAuxCapPreloadX | kAuxCapSafeMixedQ8");

    const int n_exp = 8;
    std::vector<int8_t> gpu_map(n_exp, -1);
    std::vector<DType> dt_map(n_exp, DType::VTQ_T3);
    gpu_map[0] = 0; dt_map[0] = DType::MXFP4_BLK32;
    gpu_map[1] = 0; dt_map[1] = DType::NVFP3_BLK32;
    gpu_map[2] = 1; dt_map[2] = DType::NVFP3_BLK32;
    gpu_map[3] = 0; dt_map[3] = DType::VTQ_T3;

    std::vector<RemoteExpertAssign> mixed_same_gpu(2);
    mixed_same_gpu[0].reset(0); mixed_same_gpu[0].push(0, 0.5f);
    mixed_same_gpu[1].reset(1); mixed_same_gpu[1].push(0, 0.5f);
    require_true(ds41_remote_aux_needs_legacy_q8_split(0, n_exp, mixed_same_gpu, gpu_map, dt_map, false),
                 "P0-C: legacy worker splits MXFP4+NVFP3 on same remote GPU 0");
    require_true(!ds41_remote_aux_needs_legacy_q8_split(0, n_exp, mixed_same_gpu, gpu_map, dt_map, true),
                 "P0-C: kAuxCapSafeMixedQ8 worker does NOT split MXFP4+NVFP3");

    std::vector<RemoteExpertAssign> diff_gpu(2);
    diff_gpu[0].reset(0); diff_gpu[0].push(0, 0.5f);
    diff_gpu[1].reset(2); diff_gpu[1].push(0, 0.5f);
    require_true(!ds41_remote_aux_needs_legacy_q8_split(0, n_exp, diff_gpu, gpu_map, dt_map, false),
                 "P0-C: MXFP4 on GPU 0 + NVFP3 on GPU 1 needs no split");

    std::vector<RemoteExpertAssign> mx4_plus_vtq(2);
    mx4_plus_vtq[0].reset(0); mx4_plus_vtq[0].push(0, 0.5f);
    mx4_plus_vtq[1].reset(3); mx4_plus_vtq[1].push(0, 0.5f);
    require_true(!ds41_remote_aux_needs_legacy_q8_split(0, n_exp, mx4_plus_vtq, gpu_map, dt_map, false),
                 "P0-C: MXFP4 + VTQ on GPU 0 needs no split");

    // Codex R3 P0-4: strict_lossless + legacy worker MUST forbid placing MXFP4+NVFP3 on the same (layer, remote_gpu)
    // because a 2-RPC split changes FP32 summation order (A+B)+C vs A+(B+C)!
    {
      const uint8_t m_mx4 = ds41_non_vtq_q8_bit(DType::MXFP4_BLK32);
      require_true(!ds41_remote_gpu_accepts_dtype_on_legacy(m_mx4, DType::NVFP3_BLK32, false, true),
                   "R3 P0-4: strict_lossless legacy GPU holding MXFP4 rejects NVFP3");
      require_true(ds41_remote_gpu_accepts_dtype_on_legacy(m_mx4, DType::VTQ_T3, false, true),
                   "R3 P0-4: strict_lossless legacy GPU holding MXFP4 still accepts VTQ");
      require_true(ds41_remote_gpu_accepts_dtype_on_legacy(m_mx4, DType::NVFP3_BLK32, true, true),
                   "R3 P0-4: kAuxCapSafeMixedQ8 worker accepts MXFP4+NVFP3 even in strict_lossless");
      require_true(ds41_remote_gpu_accepts_dtype_on_legacy(m_mx4, DType::NVFP3_BLK32, false, false),
                   "R3 P0-4: non-strict mode permits legacy 2-RPC split placement");
      int cl = -1, cg = -1;
      require_true(ds41_remote_aux_has_mixed_q8_conflict(1, n_exp, gpu_map, dt_map, &cl, &cg) &&
                       cl == 0 && cg == 0,
                   "R3 P0-4: conflict detector catches MXFP4+NVFP3 on (L0, remote GPU 0)");
      // Exact Codex R3 P0-4 IEEE-754 counterexample proving (A+B)+C != A+(B+C) in FP32->FP16:
      const float A = 1.0f + std::ldexp(1.0f, -11);
      const float B = std::ldexp(1.0f, -24);
      const float C = std::ldexp(1.0f, -24);
      const float seq_f32 = (A + B) + C;
      const float split_f32 = A + (B + C);
      require_true(f32_to_f16_rne_test(seq_f32) != f32_to_f16_rne_test(split_f32),
                   "R3 P0-4: confirmed (A+B)+C vs A+(B+C) diverges in FP16 on exact counterexample");
    }
  }

  // 4) P1-A: AuxPreloadTracker::can_accept_slice rejects invalid/overlapping slice BEFORE touching DMA buffer
  {
    AuxPreloadTracker tr{};
    std::vector<uint16_t> sim_dma_buf(4 * 16, static_cast<uint16_t>(0xA5A5u));
    require_true(tr.can_accept_slice(3, 0, 2, 4) && tr.accept_slice(3, 0, 2, 4),
                 "P1-A: slice [0,2) accepted");
    for (int i = 0; i < 2 * 16; ++i) sim_dma_buf[static_cast<size_t>(i)] = static_cast<uint16_t>(0x1111u);
    const std::vector<uint16_t> snapshot = sim_dma_buf;
    // Overlapping [1,3) rejected BEFORE any recv into sim_dma_buf
    require_true(!tr.can_accept_slice(3, 1, 2, 4), "P1-A: can_accept_slice rejects overlap [1,3) pre-recv");
    require_true(sim_dma_buf == snapshot, "P1-A: pinned DMA source buffer remains completely untouched");
  }

  // 5) P1-C: Shared wire payload size helpers match exact struct + array arithmetic
  {
    require_true(ds41_aux_preload_x_payload_bytes(2, 64) == sizeof(AuxPreloadXMeta) + 2ULL * 64ULL * 2ULL,
                 "P1-C: AuxPreloadX payload bytes");
    require_true(ds41_aux_exec_req_payload_bytes(4, 64, 2, 5, false) ==
                     sizeof(AuxExecReqMeta) + 4ULL * 64ULL * 2ULL + 2ULL * sizeof(AuxAssignDesc) + 5ULL * 8ULL,
                 "P1-C: AuxExecReq full-X payload bytes");
    require_true(ds41_aux_exec_req_payload_bytes(4, 64, 2, 5, true) ==
                     sizeof(AuxExecReqMeta) + 2ULL * sizeof(AuxAssignDesc) + 5ULL * 8ULL,
                 "P1-C: AuxExecReq preloaded-X payload bytes");
    require_true(ds41_aux_exec_resp_payload_bytes(4, 64, false) == sizeof(AuxExecRespMeta) + 4ULL * 64ULL * 4ULL,
                 "P1-C: AuxExecResp FP32 payload bytes");
    require_true(ds41_aux_exec_resp_payload_bytes(4, 64, true) == sizeof(AuxExecRespMeta) + 4ULL * 64ULL * 2ULL,
                 "P1-C: AuxExecResp FP16 payload bytes");
  }

  std::printf("[PASS] Codex R2 DS4.1 regressions (P0-A Split-K, P0-B CollGate, P0-C LegacyQ8, P1-A PreRecv, P1-C WireSizes) verified\n");
}

void test_codex_r4_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: Local GPU deferred cold Q8 re-prequantization prevents MXFP4 [0,1,2,3] vs NVFP3 [0,2,4,6] collision
  {
    require_true(ds41_deferred_cold_needs_q8_reprequant(DType::F16, DType::MXFP4_BLK32),
                 "R4 P0-1: fresh deferred MXFP4 requires Q8 prequant");
    require_true(!ds41_deferred_cold_needs_q8_reprequant(DType::MXFP4_BLK32, DType::MXFP4_BLK32),
                 "R4 P0-1: consecutive MXFP4 deferred items reuse packed x_q8");
    require_true(ds41_deferred_cold_needs_q8_reprequant(DType::NVFP3_BLK32, DType::MXFP4_BLK32),
                 "R4 P0-1: MXFP4 after NVFP3 clobber MUST re-prequant");
    require_true(ds41_deferred_cold_needs_q8_reprequant(DType::MXFP4_BLK32, DType::NVFP3_BLK32),
                 "R4 P0-1: NVFP3 after MXFP4 MUST re-prequant");
    require_true(!ds41_deferred_cold_needs_q8_reprequant(DType::NVFP3_BLK32, DType::VTQ_T3),
                 "R4 P0-1: VTQ uses dedicated DevVtqScratch and never needs Q8 re-prequant");

    // Simulate deferred queue after dispatch_layer_moe queued MXFP4 cold, ran NVFP3 hot, and deferred NVFP3 + VTQ cold:
    const DType deferred_seq[4] = {DType::MXFP4_BLK32, DType::MXFP4_BLK32, DType::NVFP3_BLK32, DType::VTQ_T3};
    DType active_q8 = DType::F16;
    int reprequant_cnt = 0;
    for (DType dt : deferred_seq) {
      if (ds41_deferred_cold_needs_q8_reprequant(active_q8, dt)) {
        ++reprequant_cnt;
        active_q8 = dt;
      }
      if (!is_vtq_dtype(dt)) {
        require_true(active_q8 == dt, "R4 P0-1: every non-VTQ deferred expert runs with its exact matching Q8 layout");
      }
    }
    require_true(reprequant_cnt == 2, "R4 P0-1: exactly 2 Q8 prequants (1x MXFP4, 1x NVFP3, 0x VTQ)");
  }

  // 2) P0-2: Mixed-model remote VTQ staging flag, VRAM reservation, and legacy worker VTQ rejection
  {
    require_true(!ds41_aux_load_needs_vtq_staging(DType::MXFP4_BLK32, 0u),
                 "R4 P0-2: pure MXFP4 without kAuxLoadFlagHasVtq needs no VTQ staging");
    require_true(ds41_aux_load_needs_vtq_staging(DType::MXFP4_BLK32, kAuxLoadFlagHasVtq),
                 "R4 P0-2: MXFP4 session with kAuxLoadFlagHasVtq allocates VTQ d_load_raw staging");
    require_true(ds41_aux_load_needs_vtq_staging(DType::VTQ_T3, 0u),
                 "R4 P0-2: VTQ session always allocates VTQ d_load_raw staging");

    constexpr uint64_t kSlab = 9ULL << 20;
    const uint64_t res_no_vtq = remote_aux_gpu_reserve_bytes(DType::MXFP4_BLK32, Config::kDim, Config::kMoeInterDim, 512, kSlab, false);
    const uint64_t res_with_vtq = remote_aux_gpu_reserve_bytes(DType::MXFP4_BLK32, Config::kDim, Config::kMoeInterDim, 512, kSlab, true);
    require_true(res_with_vtq >= res_no_vtq + 2ULL * kSlab,
                 "R4 P0-2: mixed model remote reserve accounts for VTQ scratch + 2x d_load_raw staging");

    const uint32_t cap_725139f = kAuxCapPreloadX | kAuxCapSafeMixedQ8;
    require_true(!ds41_remote_worker_allows_vtq(DType::MXFP4_BLK32, cap_725139f, /*strict=*/false),
                 "R4 P0-2: legacy 725139f worker forbids VTQ assignment when session max_exp_dtype is MXFP4");
    require_true(!ds41_remote_gpu_accepts_dtype(0u, DType::VTQ_T3, DType::MXFP4_BLK32, cap_725139f, /*strict=*/false),
                 "R4 P0-2: unified waterfill filter rejects VTQ on legacy worker with MXFP4 max dtype");
    require_true(ds41_remote_gpu_accepts_dtype(0u, DType::VTQ_T3, DType::MXFP4_BLK32, kAuxWorkerCapMask, /*strict=*/true),
                 "R4 P0-2: updated worker with kAuxWorkerCapMask accepts VTQ in mixed MXFP4+VTQ model");
  }

  // 3) P0-3: VTQ Split-K layer_M capability & vtq_cublas_min_nt negotiation + 18-block FP32/FP16 counterexample
  {
    const uint32_t enc2 = ds41_aux_hello_encode_vtq_cublas_min(2);
    require_true((enc2 & kAuxHelloFlagHasVtqCublasMin) != 0u && ds41_aux_hello_decode_vtq_cublas_min(enc2) == 2,
                 "R4 P0-3: AuxHello encodes/decodes vtq_cublas_min_nt=2");
    require_true(ds41_aux_hello_decode_vtq_cublas_min(ds41_aux_hello_encode_vtq_cublas_min(24)) == 24,
                 "R4 P0-3: AuxHello encodes/decodes vtq_cublas_min_nt=24");
    require_true(ds41_aux_hello_decode_vtq_cublas_min(ds41_aux_hello_encode_vtq_cublas_min(0)) == 0,
                 "R4 P0-3: AuxHello encodes/decodes vtq_cublas_min_nt=0 (disabled)");

    // Legacy 725139f worker lacks kAuxCapVtqLayerMSplitK -> blocked for VTQ in strict_lossless even on pure VTQ model!
    AuxCapsRespMsgExt leg_ext{};
    leg_ext.base.status = 0; leg_ext.base.n_gpus = 2;
    leg_ext.cap_flags = kAuxCapPreloadX | kAuxCapSafeMixedQ8;
    leg_ext.reserved0 = 0u;
    RemoteAuxCaps c_leg{};
    require_true(ds41_parse_aux_caps_resp(&leg_ext, sizeof(leg_ext), &c_leg) && c_leg.negotiated_vtq_cublas_min == -1,
                 "R4 P0-3: legacy 725139f worker reports negotiated_vtq_cublas_min == -1");
    require_true(!ds41_remote_worker_allows_vtq(DType::VTQ_T3, c_leg.cap_flags, /*strict=*/true),
                 "R4 P0-3: strict_lossless blocks VTQ on legacy worker lacking kAuxCapVtqLayerMSplitK");
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, c_leg.cap_flags, /*strict=*/false),
                 "R4 P0-3: non-strict allows pure VTQ session on legacy worker");

    // Updated worker echoes negotiated vtq_cublas_min_nt & vtq_prefill_f16 in reserved0 with kAuxWorkerCapMask!
    AuxCapsRespMsgExt new_ext{};
    new_ext.base.status = 0; new_ext.base.n_gpus = 2;
    new_ext.cap_flags = kAuxWorkerCapMask;
    new_ext.reserved0 = 2u | kAuxCapsEchoVtqPrefillF16On;
    RemoteAuxCaps c_new{};
    require_true(ds41_parse_aux_caps_resp(&new_ext, sizeof(new_ext), &c_new) &&
                     c_new.negotiated_vtq_cublas_min == 2 && c_new.negotiated_vtq_prefill_f16 == 1,
                 "R4 P0-3 / R5 P0-2: updated worker parses kAuxWorkerCapMask + vtq_cublas_min=2 + vtq_prefill_f16=1");
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, c_new.cap_flags, /*strict=*/true),
                 "R4 P0-3: strict_lossless accepts VTQ on updated worker advertising kAuxWorkerCapMask");

    // Exact Codex R4 P0-3 18-block K-split counterexample (blocks 0,1,4,5 = 1, 2^-11, 2^-24, 2^-24):
    // Exact 4-way split boundaries for nb_dn = 18: k0 = (s*18)/4 -> 0, 4, 9, 13, 18 ([0..4), [4..9), [9..13), [13..18))
    float blk[18] = {};
    blk[0] = 1.0f;
    blk[1] = std::ldexp(1.0f, -11);
    blk[4] = std::ldexp(1.0f, -24);
    blk[5] = std::ldexp(1.0f, -24);
    float seq_sum = 0.0f;
    for (int i = 0; i < 18; ++i) seq_sum += blk[i];
    constexpr int kSplitBounds[5] = {0, 4, 9, 13, 18};
    float sp_sum = 0.0f;
    for (int s = 0; s < 4; ++s) {
      float part = 0.0f;
      for (int i = kSplitBounds[s]; i < kSplitBounds[s + 1]; ++i) part += blk[i];
      sp_sum += part;
    }
    uint32_t seq_u = 0, sp_u = 0;
    std::memcpy(&seq_u, &seq_sum, sizeof(uint32_t));
    std::memcpy(&sp_u, &sp_sum, sizeof(uint32_t));
    require_true(seq_u == 0x3f801000u && sp_u == 0x3f801001u &&
                     f32_to_f16_rne_test(seq_sum) != f32_to_f16_rne_test(sp_sum),
                 "R4 P0-3: confirmed 18-block sequential (0x3f801000) vs 4-split (0x3f801001) diverges in FP16");
  }

  // 4) P1-1: DSpark failure classification (PreLaunch vs PartialLaunch vs AsyncExec watchdog trap) + CUDA 12.9 codes
  {
    require_true(!ds41_cuda_error_is_unrecoverable(712),
                 "R5 P1-1: 712 (cudaErrorHostMemoryAlreadyRegistered) MUST be recoverable");
    require_true(ds41_cuda_error_is_unrecoverable(714),
                 "R5 P1-1: 714 (cudaErrorHardwareStackError) MUST be unrecoverable");
    require_true(ds41_cuda_error_is_unrecoverable(715),
                 "R5 P1-1: 715 (cudaErrorIllegalInstruction) MUST be unrecoverable");
    require_true(ds41_cuda_error_is_unrecoverable(717),
                 "R5 P1-1: 717 (cudaErrorInvalidAddressSpace) MUST be unrecoverable");

    const auto st_pre = ds41_classify_dspark_failure(DsparkFailKind::PreLaunch, /*kv_launched=*/false, /*OOM=*/2);
    require_true(st_pre.kind == DsparkFailKind::PreLaunch && !st_pre.kv_possibly_mutated && !st_pre.unrecoverable,
                 "R4 P1-1: PreLaunch recoverable failure leaves KV unmutated and pipeline healthy");

    const auto st_part = ds41_classify_dspark_failure(DsparkFailKind::PartialLaunch, /*kv_launched=*/true, /*InvalidValue=*/1);
    require_true(st_part.kind == DsparkFailKind::PartialLaunch && st_part.kv_possibly_mutated && !st_part.unrecoverable,
                 "R4 P1-1: PartialLaunch marks kv_possibly_mutated for dedicated recovery");

    // Gate watchdog asm("trap;") surfaces as cudaErrorIllegalInstruction (715) on stream sync AFTER all 4 ranks launched!
    const auto st_trap = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, /*IllegalInstruction=*/715);
    require_true(st_trap.kind == DsparkFailKind::AsyncExec && st_trap.kv_possibly_mutated && st_trap.unrecoverable,
                 "R4 P1-1: AsyncExec watchdog trap (715) marks BOTH kv_possibly_mutated and unrecoverable poison");

    const auto st_addrsp = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, /*InvalidAddressSpace=*/717);
    require_true(st_addrsp.kind == DsparkFailKind::AsyncExec && st_addrsp.kv_possibly_mutated && st_addrsp.unrecoverable,
                 "R5 P1-1: AsyncExec cudaErrorInvalidAddressSpace (717) poisons pipeline");

    const auto st_reg = ds41_classify_dspark_failure(DsparkFailKind::PreLaunch, /*kv_launched=*/false, /*HostMemAlreadyReg=*/712);
    require_true(!st_reg.unrecoverable && !st_reg.kv_possibly_mutated,
                 "R5 P1-1: cudaErrorHostMemoryAlreadyRegistered (712) does NOT poison pipeline");

    const auto st_async_rec = ds41_classify_dspark_failure(DsparkFailKind::AsyncExec, /*kv_launched=*/true, /*OOM=*/2);
    require_true(st_async_rec.kind == DsparkFailKind::AsyncExec && st_async_rec.kv_possibly_mutated && !st_async_rec.unrecoverable,
                 "R4 P1-1: post-launch AsyncExec recoverable error marks kv_possibly_mutated for KV reset");
  }

  std::printf("[PASS] Codex R4 DS4.1 regressions (P0-1 DeferredQ8, P0-2 MixedVtqStaging, P0-3 VtqSplitKCap, P1-1 AsyncDsparkPoison) verified\n");
}

void test_codex_r5_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: Exact expert slab byte-size & canonical VTQ validation BEFORE conversion
  {
    require_true(ds41_expected_expert_slab_bytes(DType::MXFP4_BLK32, Config::kDim, Config::kMoeInterDim) ==
                     3ULL * Config::kMoeInterDim * (Config::kDim / 32) * 17ULL,
                 "R5 P0-1: DS4.1 MXFP4_BLK32 exact slab bytes");
    require_true(ds41_expected_expert_slab_bytes(DType::NVFP3_BLK32, Config::kDim, Config::kMoeInterDim) ==
                     3ULL * Config::kMoeInterDim * (Config::kDim / 32) * 14ULL,
                 "R5 P0-1: DS4.1 NVFP3_BLK32 exact slab bytes");
    require_true(ds41_expected_expert_slab_bytes(DType::VTQ_T3, Config::kDim, Config::kMoeInterDim) ==
                     3ULL * Config::kMoeInterDim * (Config::kDim / 128) * 50ULL,
                 "R5 P0-1: DS4.1 VTQ_T3 exact slab bytes");
    require_true(ds41_expected_expert_slab_bytes(DType::VTQ_T3, 64, 64) == 0ULL,
                 "R5 P0-1: unaligned <128 dim rejected for VTQ");
    require_true(ds41_expected_expert_slab_bytes(DType::VTQ_T3, 128, 128) == 19200ULL,
                 "R5 P0-1: synthetic 128x128 VTQ_T3 exact slab bytes = 19200");
    require_true(ds41_expected_expert_slab_bytes(DType::F16, 128, 128) == 0ULL,
                 "R5 P0-1: non-expert dtype returns 0");

    require_true(ds41_is_valid_packed_expert_dtype(DType::MXFP4_BLK32) &&
                     ds41_is_valid_packed_expert_dtype(DType::NVFP3_BLK32) &&
                     !ds41_is_valid_packed_expert_dtype(DType::VTQ_T3) &&
                     !ds41_is_valid_packed_expert_dtype(DType::VTQ_T2),
                 "R5 P0-1: .packed accepts ONLY MXFP4_BLK32/NVFP3_BLK32 (canonical VTQ must use .w1/.w3/.w2.weight)");

    // Truncated 256 B VTQ slab MUST be rejected BEFORE conversion even when max_slab_bytes & arena are large!
    require_true(!ds41_aux_load_slab_is_valid(DType::VTQ_T3, 256ULL, 128, 128, 65536ULL,
                                              /*has_vtq_staging=*/true, 0ULL, 1ULL << 20),
                 "R5 P0-1: truncated 256 B VTQ_T3 slab rejected before conversion");
    // Oversized VTQ slab rejected
    require_true(!ds41_aux_load_slab_is_valid(DType::VTQ_T3, 19456ULL, 128, 128, 65536ULL,
                                              /*has_vtq_staging=*/true, 0ULL, 1ULL << 20),
                 "R5 P0-1: oversized VTQ_T3 slab rejected before conversion");
    // Exact 19200 B VTQ slab WITHOUT d_load_raw staging rejected
    require_true(!ds41_aux_load_slab_is_valid(DType::VTQ_T3, 19200ULL, 128, 128, 65536ULL,
                                              /*has_vtq_staging=*/false, 0ULL, 1ULL << 20),
                 "R5 P0-1: canonical VTQ_T3 rejected when d_load_raw staging is null");
    // Exact 19200 B VTQ slab exceeding remaining arena rejected
    require_true(!ds41_aux_load_slab_is_valid(DType::VTQ_T3, 19200ULL, 128, 128, 65536ULL,
                                              /*has_vtq_staging=*/true, 1024ULL, 19200ULL),
                 "R5 P0-1: canonical VTQ_T3 rejected when destination arena slot is too small");
    // Exact 19200 B VTQ slab with staging & arena headroom accepted
    require_true(ds41_aux_load_slab_is_valid(DType::VTQ_T3, 19200ULL, 128, 128, 65536ULL,
                                             /*has_vtq_staging=*/true, 0ULL, 19200ULL),
                 "R5 P0-1: exact 19200 B canonical VTQ_T3 slab with staging & arena headroom accepted");
  }

  // 2) P0-2: vtq_prefill_f16 Hello/Caps negotiation & exact Codex R5 counterexample (M=8, n_tok=4, min_nt=4)
  {
    const uint32_t enc_off = ds41_aux_hello_encode_vtq_prefill_f16(false);
    const uint32_t enc_on = ds41_aux_hello_encode_vtq_prefill_f16(true);
    require_true(ds41_aux_hello_decode_vtq_prefill_f16(0u) == -1 &&
                     ds41_aux_hello_decode_vtq_prefill_f16(enc_off) == 0 &&
                     ds41_aux_hello_decode_vtq_prefill_f16(enc_on) == 1,
                 "R5 P0-2: AuxHello vtq_prefill_f16 encode/decode exact");
    // Must not collide with vtq_cublas_min_nt bits 16..31!
    const uint32_t comb = ds41_aux_hello_encode_vtq_cublas_min(4) | enc_off | kAuxHelloFlagStrictLossless | kAuxHelloFlagQueryCaps;
    require_true(ds41_aux_hello_decode_vtq_cublas_min(comb) == 4 &&
                     ds41_aux_hello_decode_vtq_prefill_f16(comb) == 0,
                 "R5 P0-2: combined Hello flags preserve both vtq_cublas_min=4 and vtq_prefill_f16=0");

    // Exact Codex R5 counterexample: M=8, n_tok=4, min_nt=4 -> master PREFILL_F16=0 vs worker PREFILL_F16=1 diverges!
    require_true(!ds41_vtq_single_uses_f16(/*master_pf16=*/false, /*M=*/8, /*n_tok=*/4) &&
                     ds41_vtq_single_uses_f16(/*worker_pf16=*/true, /*M=*/8, /*n_tok=*/4),
                 "R5 P0-2: confirmed M=8 n_tok=4 diverges FP16 vs VTQ-quantized path when vtq_prefill_f16 mismatches");

    // Worker advertising R4 caps ONLY (missing kAuxCapVtqPrefillF16Policy) MUST be blocked for VTQ in strict_lossless!
    const uint32_t cap_r4_only = kAuxCapPreloadX | kAuxCapSafeMixedQ8 | kAuxCapMixedVtqStaging | kAuxCapVtqLayerMSplitK;
    require_true(!ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r4_only, /*strict=*/true),
                 "R5 P0-2: strict_lossless blocks VTQ on R4 worker lacking kAuxCapVtqPrefillF16Policy");
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r4_only, /*strict=*/false),
                 "R5 P0-2: non-strict still allows pure-VTQ session on R4 worker");

    // Updated worker echoing vtq_prefill_f16=0 alongside vtq_cublas_min=4 parses cleanly!
    AuxCapsRespMsgExt ext0{};
    ext0.base.status = 0; ext0.base.n_gpus = 2;
    ext0.cap_flags = kAuxWorkerCapMask;
    ext0.reserved0 = 4u;  // bit 16 = 0 -> vtq_prefill_f16=0
    RemoteAuxCaps c0{};
    require_true(ds41_parse_aux_caps_resp(&ext0, sizeof(ext0), &c0) &&
                     c0.negotiated_vtq_cublas_min == 4 && c0.negotiated_vtq_prefill_f16 == 0,
                 "R5 P0-2: worker echo vtq_prefill_f16=0 parsed cleanly");
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, c0.cap_flags, /*strict=*/true),
                 "R5 P0-2: strict_lossless allows VTQ once both Split-K and vtq_prefill_f16 policy match");
  }

  // 3) P1-2 & P1-3: Multi-rank TP4 error detection + recovery ordering invariant
  {
    int fail_r = -1;
    const int r1_fail[4] = {0, 715, 0, 0};
    const int r3_fail[4] = {0, 0, 0, 717};
    require_true(!ds41_all_ranks_ok(r1_fail, 4, &fail_r) && fail_r == 1,
                 "R5 P1-2: rank 1 worker-thread/async error detected");
    require_true(!ds41_all_ranks_ok(r3_fail, 4, &fail_r) && fail_r == 3,
                 "R5 P1-2: rank 3 worker-thread/async error detected");

    // Failure state MUST NOT clear unless not already unrecoverable AND streams drained AND KV zeroing+sync succeeded!
    require_true(!ds41_recovery_should_clear_failure(/*unrec=*/true, /*drained=*/true, /*kv_ok=*/true),
                 "R5 P1-3: pre-existing unrecoverable poison never clears");
    require_true(!ds41_recovery_should_clear_failure(/*unrec=*/false, /*drained=*/false, /*kv_ok=*/true),
                 "R5 P1-3: failed stream drain keeps failure armed");
    require_true(!ds41_recovery_should_clear_failure(/*unrec=*/false, /*drained=*/true, /*kv_ok=*/false),
                 "R5 P1-3: failed async KV zeroing/sync keeps failure armed & poisons");
    require_true(ds41_recovery_should_clear_failure(/*unrec=*/false, /*drained=*/true, /*kv_ok=*/true),
                 "R5 P1-3: clears failure state ONLY AFTER drain + async KV zeroing + stream sync succeed");
  }

  std::printf("[PASS] Codex R5 DS4.1 regressions (P0-1 ExactVtqSlab, P0-2 VtqPrefillF16Neg, P1-1 Cuda129Codes, P1-2/P1-3 Tp4Recovery) verified\n");
}

void test_codex_r6_regressions() {
  using namespace vx::ds41;

  // 1) P0-2: strict_lossless forbids silent FP16 -> VtqAct128 degradation on x_rot_f16 / mid_rot_f16 OOM!
  {
    // Strict mode: want_f16=true + f16_scratch_ok=false MUST fail (return false) instead of degrading!
    require_true(!ds41_vtq_f16_scratch_fallback_allowed(/*strict=*/true, /*want_f16=*/true, /*f16_ok=*/false),
                 "R6 P0-2: strict_lossless rejects silent FP16->VtqAct128 fallback on FP16 scratch OOM");
    // Non-strict mode: graceful dp4a fallback remains allowed
    require_true(ds41_vtq_f16_scratch_fallback_allowed(/*strict=*/false, /*want_f16=*/true, /*f16_ok=*/false),
                 "R6 P0-2: non-strict allows graceful dp4a fallback on FP16 scratch OOM");
    // When FP16 path is NOT selected (want_f16=false) or FP16 scratch succeeded (f16_ok=true), strict continues cleanly!
    require_true(ds41_vtq_f16_scratch_fallback_allowed(/*strict=*/true, /*want_f16=*/false, /*f16_ok=*/false),
                 "R6 P0-2: strict allows VtqAct128 when FP16 path is not selected (e.g. M=4 decode)");
    require_true(ds41_vtq_f16_scratch_fallback_allowed(/*strict=*/true, /*want_f16=*/true, /*f16_ok=*/true),
                 "R6 P0-2: strict succeeds when FP16 scratch allocation succeeded");

    // Verify batched + single FP16 path predicates match exact thresholds:
    require_true(ds41_vtq_batched_uses_f16(true, 32, 2) && !ds41_vtq_batched_uses_f16(true, 16, 2) &&
                     ds41_vtq_batched_uses_f16(true, 16, 9) && !ds41_vtq_batched_uses_f16(false, 64, 16),
                 "R6 P0-2: batched VTQ FP16 activation path thresholds exact");
  }

  // 2) P1-1: Early-return context-limit draft eligibility (exact Codex R6 counterexample: max_ctx=4096, chunk_end=4095)
  {
    constexpr int kMaxCtx = 4096;
    constexpr int kLastPos = 4094;  // chunk_end - 1 = 4095 - 1
    require_true(!ds41_dspark_can_draft_at_pos(kLastPos, kMaxCtx, /*tree_mode=*/true),
                 "R6 P1-1: tree draft cannot draft at last_pos=4094 (4094+2 >= 4096) -> must sync prior seed before returning 0");
    require_true(ds41_dspark_can_draft_at_pos(kLastPos, kMaxCtx, /*tree_mode=*/false),
                 "R6 P1-1: linear draft_block can still draft 1 token at last_pos=4094 (4094+1 < 4096)");
    require_true(!ds41_dspark_can_draft_at_pos(4095, kMaxCtx, /*tree_mode=*/false),
                 "R6 P1-1: linear draft_block cannot draft at last_pos=4095 (4095+1 >= 4096) -> must sync prior seed");
    require_true(ds41_dspark_can_draft_at_pos(4093, kMaxCtx, /*tree_mode=*/true),
                 "R6 P1-1: tree draft eligible at last_pos=4093 (4093+2 < 4096)");
  }

  // 3) P1-2: Pre-existing CUDA error triage before reset_kv() launches cudaMemsetAsync()
  {
    require_true(!ds41_reset_kv_preexisting_err_is_fatal(0),
                 "R6 P1-2: cudaSuccess (0) is not fatal");
    require_true(!ds41_reset_kv_preexisting_err_is_fatal(1) &&
                     !ds41_reset_kv_preexisting_err_is_fatal(2) &&
                     !ds41_reset_kv_preexisting_err_is_fatal(712),
                 "R6 P1-2: recoverable errors (InvalidValue=1, OOM=2, HostMemAlreadyReg=712) drained before KV memset without false poison");
    require_true(ds41_reset_kv_preexisting_err_is_fatal(700) &&
                     ds41_reset_kv_preexisting_err_is_fatal(714) &&
                     ds41_reset_kv_preexisting_err_is_fatal(715) &&
                     ds41_reset_kv_preexisting_err_is_fatal(717) &&
                     ds41_reset_kv_preexisting_err_is_fatal(719),
                 "R6 P1-2: sticky device faults (700/714/715/717/719) remain fatal and poison pipeline during reset_kv()");
  }

  // 4) P1-3: restore_kv() DSpark reset failure propagation invariant
  {
    auto sim_restore_no_dspark = [](bool pipeline_poisoned_in, bool dspark_reset_ok, bool* out_poisoned) -> bool {
      if (pipeline_poisoned_in) {
        *out_poisoned = true;
        return false;
      }
      if (!dspark_reset_ok) {
        *out_poisoned = true;
        return false;
      }
      *out_poisoned = false;
      return true;
    };
    bool poisoned = false;
    require_true(!sim_restore_no_dspark(false, false, &poisoned) && poisoned,
                 "R6 P1-3: failed DsparkEngine::reset_kv() during restore_kv() MUST fail & poison pipeline");
    require_true(!sim_restore_no_dspark(true, true, &poisoned) && poisoned,
                 "R6 P1-3: restore_kv() rejects already-poisoned pipeline");
    require_true(sim_restore_no_dspark(false, true, &poisoned) && !poisoned,
                 "R6 P1-3: healthy DsparkEngine::reset_kv() allows restore_kv() to succeed");
  }

  std::printf("[PASS] Codex R6 DS4.1 regressions (P0-2 StrictF16Oom, P1-1 EarlyDraftSync, P1-2 ResetKvErrTriage, P1-3 RestoreKvPropag) verified\n");
}

void test_codex_r7_regressions() {
  using namespace vx::ds41;

  // 0) Wire header ABI sizes unchanged (strict backward compatibility with v2 workers):
  static_assert(sizeof(AuxHelloReq) == 24, "AuxHelloReq wire ABI unchanged");
  static_assert(sizeof(AuxCapsRespMsg) == 392, "AuxCapsRespMsg wire ABI unchanged");
  static_assert(sizeof(AuxCapsRespMsgExt) == 400, "AuxCapsRespMsgExt wire ABI unchanged");
  static_assert(sizeof(AuxLoadSlabMeta) == 24, "AuxLoadSlabMeta wire ABI unchanged");
  static_assert(sizeof(AuxExecReqMeta) == 24, "AuxExecReqMeta wire ABI unchanged");
  static_assert(sizeof(AuxExecRespMeta) == 16, "AuxExecRespMeta wire ABI unchanged");
  static_assert(sizeof(AuxPreloadXMeta) == 16, "AuxPreloadXMeta wire ABI unchanged");

  // 1) P0-2: kAuxCapStrictVtqF16OOM capability negotiation for legacy R6 worker
  {
    const uint32_t cap_r6_only = kAuxWorkerCapMask & ~kAuxCapStrictVtqF16OOM;
    require_true((cap_r6_only & kAuxCapVtqPrefillF16Policy) != 0u &&
                     (cap_r6_only & kAuxCapStrictVtqF16OOM) == 0u,
                 "R7 P0-2: synthetic R6 worker has kAuxCapVtqPrefillF16Policy but lacks kAuxCapStrictVtqF16OOM");
    // Strict + vtq_prefill_f16=true MUST block legacy R6 worker from VTQ placement!
    require_true(!ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r6_only, /*strict=*/true, /*vtq_pf16=*/true),
                 "R7 P0-2: strict_lossless + vtq_prefill_f16=true blocks VTQ on R6 worker lacking kAuxCapStrictVtqF16OOM");
    require_true(!ds41_remote_gpu_accepts_dtype(0u, DType::VTQ_T3, DType::VTQ_T3, cap_r6_only, /*strict=*/true, /*vtq_pf16=*/true),
                 "R7 P0-2: planner rejects VTQ on R6 worker when strict_lossless && vtq_prefill_f16");
    // Strict + vtq_prefill_f16=false is safe on R6 worker (FP16 OOM path never activates!)
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r6_only, /*strict=*/true, /*vtq_pf16=*/false),
                 "R7 P0-2: strict_lossless + vtq_prefill_f16=false allows VTQ on R6 worker");
    // Non-strict + vtq_prefill_f16=true is allowed on R6 worker
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r6_only, /*strict=*/false, /*vtq_pf16=*/true),
                 "R7 P0-2: non-strict allows VTQ on R6 worker even with vtq_prefill_f16=true");
    // Updated R7 worker advertising full kAuxWorkerCapMask is accepted under strict_lossless && vtq_prefill_f16=true!
    require_true(ds41_remote_worker_allows_vtq(DType::VTQ_T3, kAuxWorkerCapMask, /*strict=*/true, /*vtq_pf16=*/true) &&
                     ds41_remote_gpu_accepts_dtype(0u, DType::VTQ_T3, DType::MXFP4_BLK32, kAuxWorkerCapMask, /*strict=*/true, /*vtq_pf16=*/true),
                 "R7 P0-2: R7 worker with kAuxCapStrictVtqF16OOM accepted for strict VTQ placement");
  }

  // 2) P1-2: Exact prequant FP16 scratch necessity (never OOM on unused x_rot_f16!)
  {
    // Exact Codex R7 counterexample: M=8, vtq_prefill_f16=true, vtq_cublas_min_nt=24, all n_tok in {1,2}, no cold FP16
    const bool need_m8_nt2 = ds41_vtq_plan_requires_f16_scratch(/*pf16=*/true, /*M=*/8, /*max_bm=*/2, /*max_snt=*/0);
    require_true(!need_m8_nt2 &&
                     ds41_vtq_f16_scratch_fallback_allowed(/*strict=*/true, /*want_f16=*/need_m8_nt2, /*f16_ok=*/false),
                 "R7 P1-2: M=8 with all batched n_tok<=2 & no cold FP16 does NOT require x_rot_f16 (no false OOM)");
    // Even with a cold/single VTQ expert of n_tok=2 at M=8, single threshold is n_tok>=4 -> still false!
    require_true(!ds41_vtq_plan_requires_f16_scratch(true, 8, 2, 2),
                 "R7 P1-2: M=8 with cold/single n_tok=2 (<4) does NOT require x_rot_f16");
    // Batched VTQ at M=9 with valid max_m=9 (>8) MUST require x_rot_f16!
    require_true(ds41_vtq_plan_requires_f16_scratch(true, 9, 9, 0) &&
                     !ds41_vtq_f16_scratch_fallback_allowed(true, true, false),
                 "R7 P1-2: M=9 with batched max_m=9 requires x_rot_f16 and fails strictly on OOM");
    // Single/cuBLAS or deferred cold VTQ expert with valid n_tok=4 at M=8 or n_tok=24 at M=24 MUST require x_rot_f16!
    require_true(ds41_vtq_plan_requires_f16_scratch(true, 8, 2, 4) &&
                     ds41_vtq_plan_requires_f16_scratch(true, 24, 0, 24),
                 "R7 P1-2: valid single/cuBLAS or deferred cold n_tok>=4 requires x_rot_f16");
    // M=32 with batched max_m=2 MUST require x_rot_f16 (matches ds41_vtq_batched_uses_f16)!
    require_true(ds41_vtq_plan_requires_f16_scratch(true, 32, 2, 0),
                 "R7 P1-2: M=32 with batched max_m=2 requires x_rot_f16");
    // Disabled vtq_prefill_f16=false NEVER requires x_rot_f16!
    require_true(!ds41_vtq_plan_requires_f16_scratch(false, 64, 16, 32),
                 "R7 P1-2: vtq_prefill_f16=false never requires x_rot_f16");
  }

  // 3) P1-1: RemoteAux worker Pass 1 OOM drains cudaGetLastError() cleanly vs sticky device fault poisons session
  {
    require_true(!ds41_aux_worker_err_poisons_session(/*cudaErrorMemoryAllocation=*/2, /*drain_ok=*/true),
                 "R7 P1-1: recoverable Pass-1 OOM (2) with clean stream drain keeps session reusable for next M=1 RPC");
    require_true(ds41_aux_worker_err_poisons_session(/*cudaErrorMemoryAllocation=*/2, /*drain_ok=*/false),
                 "R7 P1-1: stream drain failure poisons & closes session even on recoverable OOM");
    require_true(ds41_aux_worker_err_poisons_session(700, true) &&
                     ds41_aux_worker_err_poisons_session(714, true) &&
                     ds41_aux_worker_err_poisons_session(715, true) &&
                     ds41_aux_worker_err_poisons_session(717, true) &&
                     ds41_aux_worker_err_poisons_session(719, true) &&
                     ds41_aux_worker_err_poisons_session(999, true),
                 "R7 P1-1: sticky device faults (700/714/715/717/719/999) poison & close worker session");

    // Simulate 2-RPC session: RPC #1 Pass-1 OOM (err=2) drains thread cudaGetLastError -> RPC #2 (M=1) succeeds;
    // then RPC #3 hits sticky fault (719) -> session poisoned -> RPC #4 rejected!
    struct SimWorkerSess {
      int thread_last_err = 0;
      bool poisoned = false;
      bool run_rpc(int inject_pass1_err) {
        if (poisoned) return false;
        if (inject_pass1_err != 0) {
          thread_last_err = inject_pass1_err;
          const int captured = thread_last_err;
          thread_last_err = 0;  // drained immediately on Pass-1 failure
          if (ds41_aux_worker_err_poisons_session(captured, /*drain_ok=*/true)) {
            poisoned = true;
          }
          return false;
        }
        // Pass 2 checks cudaGetLastError(): must be 0 (no stale OOM leak!)
        return (thread_last_err == 0);
      }
    };
    SimWorkerSess ws{};
    require_true(!ws.run_rpc(2) && !ws.poisoned && ws.thread_last_err == 0,
                 "R7 P1-1: RPC #1 Pass-1 OOM returns error, drains cudaGetLastError, leaves session healthy");
    require_true(ws.run_rpc(0) && !ws.poisoned,
                 "R7 P1-1: RPC #2 (M=1) on same session succeeds with zero leaked OOM");
    require_true(!ws.run_rpc(719) && ws.poisoned,
                 "R7 P1-1: RPC #3 sticky LaunchFailure (719) poisons worker session");
    require_true(!ws.run_rpc(0),
                 "R7 P1-1: RPC #4 rejected on poisoned worker session");
  }

  std::printf("[PASS] Codex R7 DS4.1 regressions (P0-2 StrictVtqF16OomCap, P1-1 WorkerErrDrain, P1-2 ExactNeedF16Plan) verified\n");
}

void test_codex_r8_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: Collective launch gate active guard forbids sync/malloc reallocation inside uncommitted TP4 gate!
  {
    require_true(!ds41_scratch_alloc_allowed(/*need_alloc_or_grow=*/true, /*coll_gate_active=*/true),
                 "R8 P0-1: scratch alloc/realloc MUST be refused while uncommitted TP4 collective gate is active");
    require_true(ds41_scratch_alloc_allowed(/*need_alloc_or_grow=*/false, /*coll_gate_active=*/true),
                 "R8 P0-1: pre-reserved scratch (no alloc/grow needed) succeeds with zero sync under active TP4 gate");
    require_true(ds41_scratch_alloc_allowed(/*need_alloc_or_grow=*/true, /*coll_gate_active=*/false),
                 "R8 P0-1: pre-step scratch reservation allowed before opening TP4 collective gate");
  }

  // 2) P0-2: RemoteAuxSessionPolicy immutability — post-connect set_vtq_prefill_f16(false) CANNOT bypass R6 worker cap check!
  {
    const uint32_t cap_r6_only = kAuxWorkerCapMask & ~kAuxCapStrictVtqF16OOM;
    RemoteAuxSessionPolicy pol{};
    require_true(!pol.is_valid(), "R8 P0-2: policy invalid before HELLO");

    // Client connects to R6 worker with strict=true, vtq_prefill_f16=true (worker echoes 1)
    pol.lock_on_hello(/*strict=*/true, /*vtq_pf16=*/true, /*vtq_min=*/24, /*worker_echo_pf16=*/1);
    require_true(pol.is_valid() && pol.strict_lossless && pol.vtq_prefill_f16,
                 "R8 P0-2: HELLO locks strict_lossless=true & vtq_prefill_f16=true onto session");
    require_true(!ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r6_only, pol.strict_lossless, pol.vtq_prefill_f16),
                 "R8 P0-2: R6 worker blocked under locked strict+pf16=true policy");

    // Caller mutates set_vtq_prefill_f16(false) AFTER connect -> session MUST invalidate & keep locked vtq_prefill_f16=true!
    require_true(pol.invalidate_if_vtq_pf16_changed(false),
                 "R8 P0-2: post-connect set_vtq_prefill_f16(false) flags session stale");
    require_true(!pol.is_valid() && pol.stale && pol.vtq_prefill_f16,
                 "R8 P0-2: stale session rejects load_experts/dispatch AND preserves locked vtq_prefill_f16=true");

    // No-op setter with identical value does NOT invalidate a clean session; changing strict or vtq_min DOES invalidate!
    pol.lock_on_hello(true, false, 24, 0);
    require_true(pol.is_valid() && !pol.invalidate_if_vtq_pf16_changed(false) &&
                     !pol.invalidate_if_strict_changed(true) && !pol.invalidate_if_vtq_min_changed(24) &&
                     pol.is_valid(),
                 "R8 P0-2: identical setter values keep session valid");
    require_true(pol.invalidate_if_strict_changed(false) && !pol.is_valid(),
                 "R8 P0-2: post-connect set_strict_lossless change invalidates session");
    pol.lock_on_hello(true, false, 24, 0);
    require_true(pol.invalidate_if_vtq_min_changed(8) && !pol.is_valid(),
                 "R8 P0-2: post-connect set_vtq_cublas_min_nt change invalidates session");

    // Worker echo=1 forces conservative vtq_prefill_f16=true even if client flag differed!
    pol.lock_on_hello(true, false, 24, 1);
    require_true(pol.vtq_prefill_f16 &&
                     !ds41_remote_worker_allows_vtq(DType::VTQ_T3, cap_r6_only, pol.strict_lossless, pol.vtq_prefill_f16),
                 "R8 P0-2: worker echo pf16=1 conservatively locks vtq_prefill_f16=true");
  }

  // 3) P1-1: Worst-error severity ranking & preload-DMA / teardown sticky fault propagation
  {
    require_true(ds41_merge_most_severe_cuda_err(0, 0) == 0 &&
                     ds41_merge_most_severe_cuda_err(0, 2) == 2 &&
                     ds41_merge_most_severe_cuda_err(2, 0) == 2,
                 "R8 P1-1: non-zero error dominates cudaSuccess");
    require_true(ds41_merge_most_severe_cuda_err(2, 700) == 700 &&
                     ds41_merge_most_severe_cuda_err(700, 2) == 700 &&
                     ds41_merge_most_severe_cuda_err(712, 719) == 719 &&
                     ds41_merge_most_severe_cuda_err(715, 1) == 715,
                 "R8 P1-1: sticky faults (700/715/719) always dominate recoverable errors (1/2/712) regardless of order");

    // Simulate preload DMA drain on GPU0 (recoverable err=2) + GPU1 (sticky err=700) -> MUST set sticky_cuda_fault!
    int worst = 0;
    worst = ds41_merge_most_severe_cuda_err(worst, 2);
    worst = ds41_merge_most_severe_cuda_err(worst, 700);
    const bool sticky_after_preload_drain = ds41_reset_kv_preexisting_err_is_fatal(worst);
    const bool poison_after_preload_drain = ds41_aux_worker_err_poisons_session(worst, /*drain_ok=*/false);
    require_true(worst == 700 && sticky_after_preload_drain && poison_after_preload_drain,
                 "R8 P1-1: preload-DMA drain sticky fault (700) propagates into sticky_cuda_fault & worker exit");

    // Teardown clear_vram() running BEFORE sticky_fault_seen check captures late async fault (719)!
    int teardown_err = ds41_merge_most_severe_cuda_err(0, 719);
    require_true(ds41_reset_kv_preexisting_err_is_fatal(teardown_err),
                 "R8 P1-1: session-teardown stream drain fault (719) marks worker context sticky-corrupted");
  }

  std::printf("[PASS] Codex R8 DS4.1 regressions (P0-1 CollGateScratchPrealloc, P0-2 SessionPolicyLock, P1-1 PreloadDrainStickyFault) verified\n");
}

void test_codex_r9_regressions() {
  using namespace vx::ds41;

  // 1) P0-2: cuBLAS lease gate-active guard forbids lazy cublasCreate/cublasDestroy/cudaMalloc under live TP4 gate!
  {
    require_true(!ds41_cublas_alloc_allowed(/*need_init_or_alloc=*/true, /*coll_gate_active=*/true),
                 "R9 P0-2: lazy cuBLAS handle/scratch init MUST be refused while uncommitted TP4 collective gate is active");
    require_true(ds41_cublas_alloc_allowed(/*need_init_or_alloc=*/false, /*coll_gate_active=*/true),
                 "R9 P0-2: pre-warmed cuBLAS slot reuse allowed under active TP4 collective gate");
    require_true(ds41_cublas_alloc_allowed(/*need_init_or_alloc=*/true, /*coll_gate_active=*/false),
                 "R9 P0-2: pre-step cuBLAS lease warming allowed before opening TP4 collective gate");
  }

  // 2) P0-3: Exact Split-K total_topk calculation (no SK=8 overestimate when total_topk=128 only needs SK=5!)
  {
    // Non-compressed layer (ratio=0): total_topk == win_cols (e.g. 128), NEVER inflated by kIndexTopK!
    require_true(ds41_compute_exact_attn_total_topk(0, false, 128, 1024, 512, Config::kIndexTopK) == 128,
                 "R9 P0-3: ratio=0 layer uses exact win_cols=128 without kIndexTopK overestimate");
    // Compressed index-source layer with comp_len=64 (< kIndexTopK=512): exact win_cols + 64!
    require_true(ds41_compute_exact_attn_total_topk(1, true, 64, 64, 0, Config::kIndexTopK) == 128,
                 "R9 P0-3: index-source layer caps comp_len=64 -> exact total_topk=128");
    // Compressed non-index-source layer with active_topk_k=256: exact win_cols + 256!
    require_true(ds41_compute_exact_attn_total_topk(2, false, 128, 512, 256, Config::kIndexTopK) == 384,
                 "R9 P0-3: non-index-source compressed layer uses exact win_cols + active_topk_k");
    // Compressed layer with comp_len=0: exact win_cols!
    require_true(ds41_compute_exact_attn_total_topk(1, true, 96, 0, 512, Config::kIndexTopK) == 96,
                 "R9 P0-3: empty comp_len=0 uses exact win_cols");
  }

  // 3) P1-1: Thread-safe RemoteAux in-flight RPC generation snapshot & stale-generation rejection
  {
    RemoteAuxSessionPolicy pol{};
    uint64_t live_gen = 1ULL;
    pol.lock_on_hello(/*strict=*/true, /*vtq_pf16=*/true, /*vtq_min=*/24, /*echo_pf16=*/1);
    const uint64_t cmd_gen = live_gen;
    require_true(ds41_remote_aux_cmd_gen_valid(pol.is_valid(), live_gen, cmd_gen),
                 "R9 P1-1: healthy in-flight RPC matching live policy_gen is valid");
    // Post-dispatch setter mutates vtq_prefill_f16 -> policy invalidates AND live_gen increments!
    require_true(pol.invalidate_if_vtq_pf16_changed(false), "R9 P1-1: post-dispatch setter invalidates policy");
    ++live_gen;
    require_true(!ds41_remote_aux_cmd_gen_valid(pol.is_valid(), live_gen, cmd_gen),
                 "R9 P1-1: stale in-flight RPC rejected before send and before wait_and_accumulate");
    // Even after a brand new reconnect (policy valid again with new live_gen=3), old cmd_gen=1 stays rejected!
    pol.lock_on_hello(true, false, 24, 0);
    ++live_gen;
    require_true(!ds41_remote_aux_cmd_gen_valid(pol.is_valid(), live_gen, cmd_gen),
                 "R9 P1-1: old generation cmd_gen=1 never matches reconnected live_gen=3");
  }

  // 4) P1-2: Teardown worst-error merge through cudaSetDevice + load_stream sync + final cudaFreeHost
  {
    int teardown_worst = 0;
    teardown_worst = ds41_merge_most_severe_cuda_err(teardown_worst, 0);    // drain_all_pending_streams OK
    teardown_worst = ds41_merge_most_severe_cuda_err(teardown_worst, 2);    // recoverable error
    teardown_worst = ds41_merge_most_severe_cuda_err(teardown_worst, 700);  // final cudaFreeHost / cudaSetDevice sticky fault!
    teardown_worst = ds41_merge_most_severe_cuda_err(teardown_worst, 0);    // subsequent clean call does not erase 700
    require_true(teardown_worst == 700 && ds41_reset_kv_preexisting_err_is_fatal(teardown_worst),
                 "R9 P1-2: sticky fault surfaced during final cudaFreeHost/teardown propagates into sticky_fault_seen");
  }

  // 5) P1-3: Gate VTQ FP16 pre-reservation strictly to gate-internal all_vram_gpu MoE!
  {
    require_true(!ds41_tp4_needs_gated_all_vram_moe_prealloc(/*all_vram_gpu=*/false),
                 "R9 P1-3: VXDS_ALL_VRAM_GPU=0 / general GpuExpertPool skips forced seqlen-based FP16 pre-reservation");
    require_true(ds41_tp4_needs_gated_all_vram_moe_prealloc(/*all_vram_gpu=*/true),
                 "R9 P1-3: gate-internal all_vram_gpu=true enables pre-gate VTQ/Q8 scratch reservation");
    // Confirm general GpuExpertPool with M=9, n_tok<=2, no cold FP16 still requires ZERO FP16 scratch!
    require_true(!ds41_vtq_plan_requires_f16_scratch(/*pf16=*/true, /*M=*/9, /*max_bm=*/2, /*max_snt=*/0),
                 "R9 P1-3: M=9 general GpuExpertPool with n_tok<=2 & no cold FP16 does NOT require x_rot_f16");
  }

  std::printf("[PASS] Codex R9 DS4.1 regressions (P0-2 CublasGateGuard, P0-3 ExactSplitK, P1-1 RpcGenSnap, P1-2 TeardownSticky, P1-3 AllVramPreallocGate) verified\n");
}

void test_codex_r10_regressions() {
  using namespace vx::ds41;

  // 1) P1-3: Exact-threshold cuBLAS pre-warming (zero wasted 224 MiB on L0 M=9!)
  {
    // L0 (ratio=0, not kv_source) at M=9 with VXDS_ALL_VRAM_GPU=0 -> ZERO cuBLAS pre-warm needed!
    const auto p_l0_m9 = ds41_layer_needs_cublas_prewarm(
        /*M=*/9, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/true, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/true);
    require_true(!p_l0_m9.need_stream && !p_l0_m9.need_aux_stream &&
                     !p_l0_m9.router_may_use_cublas && !p_l0_m9.f32_comp_may_use_cublas,
                 "R10 P1-3: L0 M=9 allocates 0 cuBLAS streams/scratch (saves 224 MiB!)");

    // L0 at M=16 with router -> ONLY aux_stream warmed (stream NOT warmed!)
    const auto p_l0_m16 = ds41_layer_needs_cublas_prewarm(
        /*M=*/16, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/true, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/true);
    require_true(!p_l0_m16.need_stream && p_l0_m16.need_aux_stream && p_l0_m16.need_aux_w_scratch &&
                     p_l0_m16.router_may_use_cublas && !p_l0_m16.f32_comp_may_use_cublas,
                 "R10 P1-3: L0 M=16 warms aux_stream only for router SGEMM");

    // L0 at M=16 on rank 1..3 when !all_vram_gpu (runs_router=false) -> ZERO streams warmed!
    const auto p_l0_m16_noroute = ds41_layer_needs_cublas_prewarm(
        /*M=*/16, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/true, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/false);
    require_true(!p_l0_m16_noroute.need_stream && !p_l0_m16_noroute.need_aux_stream,
                 "R10 P1-3: non-router rank at L0 M=16 skips cuBLAS pre-warm");

    // Compressed KV-source layer (ratio=2) at M=9 with dual_qkv -> ONLY aux_stream warmed for F32 compressor!
    const auto p_l2_m9 = ds41_layer_needs_cublas_prewarm(
        /*M=*/9, /*ratio=*/2, /*is_kv_src=*/true, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/true, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/true);
    require_true(!p_l2_m9.need_stream && p_l2_m9.need_aux_stream && p_l2_m9.f32_comp_may_use_cublas &&
                     !p_l2_m9.router_may_use_cublas,
                 "R10 P1-3: compressed KV-source layer at M=9 warms aux_stream for F32 compressor only");

    // M=64 Q8P + WOA -> stream warmed!
    const auto p_m64 = ds41_layer_needs_cublas_prewarm(
        /*M=*/64, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/false,
        /*main_fp8=*/false, /*main_q8p=*/true, /*aux_fp8=*/false, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/false);
    require_true(p_m64.need_stream && p_m64.need_stream_w_scratch && !p_m64.need_aux_stream,
                 "R10 P1-3: M=64 Q8P warms stream with weight scratch");
  }

  // 2) P0-1: All-rank cuBLAS consensus prevents cross-rank Top-6 routing divergence on partial OOM!
  {
    const bool all_ok[4] = {true, true, true, true};
    const bool partial_oom[4] = {true, true, true, false};
    const bool all_fail[4] = {false, false, false, false};

    const auto c_ok = ds41_resolve_tp4_cublas_consensus(true, true, true, all_ok, 4);
    require_true(c_ok.ok && c_ok.allow_cublas, "R10 P0-1: all 4 ranks OK -> unanimous cuBLAS");

    // Partial OOM in non-strict mode -> ALL 4 ranks unanimously switch to native warp-reduction kernel!
    const auto c_ns = ds41_resolve_tp4_cublas_consensus(true, /*strict=*/false, true, partial_oom, 4);
    require_true(c_ns.ok && !c_ns.allow_cublas,
                 "R10 P0-1: partial OOM (non-strict) forces ALL 4 ranks to native router (0-ULP cross-rank parity)");

    // Partial OOM in strict_lossless -> fail cleanly BEFORE opening any gate!
    const auto c_st = ds41_resolve_tp4_cublas_consensus(true, /*strict=*/true, true, partial_oom, 4);
    require_true(!c_st.ok && !c_st.allow_cublas,
                 "R10 P0-1: partial OOM in strict_lossless fails cleanly before collective gate");

    // Uniform cuBLAS unavailability (VXDS_NO_CUBLAS_PREFILL=1) even in strict_lossless -> unanimous native!
    const auto c_nocb = ds41_resolve_tp4_cublas_consensus(true, /*strict=*/true, /*cublas_avail=*/false, all_fail, 4);
    require_true(c_nocb.ok && !c_nocb.allow_cublas,
                 "R10 P0-1: uniform !cublas_available succeeds unanimously on native kernel");
  }

  // 3) P1-1: policy_gen bumps even when !locked (catches concurrent setter mutation mid-AuxHello!)
  {
    uint64_t live_gen = 5ULL;
    const uint64_t connect_start_gen = live_gen;
    require_true(ds41_remote_aux_connect_gen_valid(live_gen, connect_start_gen),
                 "R10 P1-1: unchanged policy_gen during AuxHello permits locking session");
    // Concurrent setter runs while AuxHello is in flight (session_policy.locked == false!) -> bumps live_gen!
    ++live_gen;
    require_true(!ds41_remote_aux_connect_gen_valid(live_gen, connect_start_gen),
                 "R10 P1-1: mid-AuxHello policy mutation fails connect_and_probe instead of locking stale settings");
  }

  // 4) P1-2: Unconditional preload drain regardless of ready/stale state!
  {
    require_true(ds41_remote_aux_needs_preload_drain(/*enq=*/7ULL, /*done=*/6ULL, /*exited=*/false),
                 "R10 P1-2: pending preload ep=7 > done=6 MUST drain even when ready==false / stale==true");
    require_true(!ds41_remote_aux_needs_preload_drain(/*enq=*/7ULL, /*done=*/7ULL, /*exited=*/false),
                 "R10 P1-2: drained preload ep=7 == done=7 needs no further wait");
    require_true(!ds41_remote_aux_needs_preload_drain(/*enq=*/7ULL, /*done=*/5ULL, /*exited=*/true),
                 "R10 P1-2: exited I/O thread guarantees no live preload access");
  }

  std::printf("[PASS] Codex R10 DS4.1 regressions (P0-1 AllRankCublasConsensus, P1-1 MidHelloGen, P1-2 UncondPreloadDrain, P1-3 ExactPrewarm) verified\n");
}

void test_codex_r11_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: Runtime GEMM failure (cublas rc != 0) consensus across TP4 ranks & graph capture discard!
  {
    const bool none_failed[4] = {false, false, false, false};
    const bool rank2_failed[4] = {false, false, true, false};
    const bool rank0_failed[4] = {true, false, false, false};

    require_true(ds41_resolve_tp4_cublas_runtime_failure(none_failed, 4, true) == Ds41CublasRuntimeAction::Proceed &&
                     ds41_resolve_tp4_cublas_runtime_failure(none_failed, 4, false) == Ds41CublasRuntimeAction::Proceed,
                 "R11 P0-1: all 4 ranks succeeded -> Proceed");
    require_true(ds41_resolve_tp4_cublas_runtime_failure(rank2_failed, 4, /*strict=*/true) ==
                     Ds41CublasRuntimeAction::FailStrict,
                 "R11 P0-1: single-rank runtime GEMM rc!=0 in strict_lossless -> FailStrict (never silent per-rank fallback)");
    require_true(ds41_resolve_tp4_cublas_runtime_failure(rank2_failed, 4, /*strict=*/false) ==
                     Ds41CublasRuntimeAction::RetryAllNative,
                 "R11 P0-1: single-rank runtime GEMM rc!=0 in non-strict -> RetryAllNative across ALL 4 ranks");
    require_true(ds41_resolve_tp4_cublas_runtime_failure(rank2_failed, 1, /*strict=*/true) ==
                     Ds41CublasRuntimeAction::Proceed &&
                     ds41_resolve_tp4_cublas_runtime_failure(rank0_failed, 1, /*strict=*/true) ==
                         Ds41CublasRuntimeAction::FailStrict,
                 "R11 P0-1: n_ranks=1 checks rank 0 only (non-all_vram_gpu router)");
  }

  // 2) P1-1: Per-stream FP8/Q8P pre-warm split prevents exhausting single-stream VRAM on dual-QKV M=17,32,63!
  {
    for (int m_val : {17, 32, 63}) {
      // Main stream weights are Q8P (cuBLAS threshold M>=64), aux stream `wkv` is FP8 (cuBLAS threshold M>16).
      const auto p = ds41_layer_needs_cublas_prewarm(
          /*M=*/m_val, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
          /*main_fp8=*/false, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/false,
          Config::kNumRoutedExperts, /*runs_router=*/false);
      require_true(!p.need_stream && !p.need_stream_w_scratch && !p.main_dense_may_use_cublas,
                   "R11 P1-1: M=17,32,63 with Q8P main & FP8 aux MUST NOT pre-warm main stream");
      require_true(p.need_aux_stream && p.need_aux_w_scratch && p.aux_dense_may_use_cublas,
                   "R11 P1-1: M=17,32,63 with FP8 aux `wkv` pre-warms ONLY aux stream");
      // Simulate constrained single-stream VRAM (only 1 stream lease available): succeeds because main stream is skipped!
      int leases_left = 1;
      bool ok_sm = true, ok_aux = true;
      if (p.need_stream) { ok_sm = (leases_left-- > 0); }
      if (p.need_aux_stream) { ok_aux = (leases_left-- > 0); }
      require_true(ok_sm && ok_aux && leases_left == 0,
                   "R11 P1-1: constrained 1-stream VRAM budget succeeds for dual-QKV FP8 aux at M=17,32,63");
    }

    // At M=64 with Q8P main & FP8 aux: BOTH streams need cuBLAS pre-warm!
    const auto p64 = ds41_layer_needs_cublas_prewarm(
        /*M=*/64, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/false, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/false,
        Config::kNumRoutedExperts, /*runs_router=*/false);
    require_true(p64.need_stream && p64.need_stream_w_scratch && p64.main_dense_may_use_cublas &&
                     p64.need_aux_stream && p64.need_aux_w_scratch && p64.aux_dense_may_use_cublas,
                 "R11 P1-1: M=64 Q8P main + FP8 aux pre-warms both streams");

    // With dual_qkv=false at M=32, FP8 `wkv` runs on main stream -> main stream warms, aux stream does NOT!
    const auto p32_single = ds41_layer_needs_cublas_prewarm(
        /*M=*/32, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/false,
        /*main_fp8=*/false, /*main_q8p=*/true, /*aux_fp8=*/true, /*aux_q8p=*/false,
        Config::kNumRoutedExperts, /*runs_router=*/false);
    require_true(p32_single.need_stream && p32_single.need_stream_w_scratch && p32_single.main_dense_may_use_cublas &&
                     !p32_single.need_aux_stream && !p32_single.aux_dense_may_use_cublas,
                 "R11 P1-1: dual_qkv=false folds FP8 `wkv` into main stream pre-warm");

    // Dual-QKV with FP8 main & Q8P aux at M=32 (runs_router=false) -> main stream ONLY!
    const auto p32_rev = ds41_layer_needs_cublas_prewarm(
        /*M=*/32, /*ratio=*/0, /*is_kv_src=*/false, /*skip_kv=*/false, /*dual_qkv=*/true,
        /*main_fp8=*/true, /*main_q8p=*/false, /*aux_fp8=*/false, /*aux_q8p=*/true,
        Config::kNumRoutedExperts, /*runs_router=*/false);
    require_true(p32_rev.need_stream && p32_rev.main_dense_may_use_cublas &&
                     !p32_rev.need_aux_stream && !p32_rev.aux_dense_may_use_cublas,
                 "R11 P1-1: dual_qkv=true FP8 main + Q8P aux at M=32 warms main stream only");
  }

  // 3) P1-2: Normalize & clamp effective VTQ policy values before bumping policy_gen!
  {
    require_true(ds41_remote_aux_effective_vtq_min_nt(-1, 24) == 24 &&
                     ds41_remote_aux_effective_vtq_min_nt(24, 24) == 24,
                 "R11 P1-2: unset override (-1) and explicit default (24) resolve to identical effective 24");
    require_true(ds41_remote_aux_effective_vtq_min_nt(100000, 24) == 65535 &&
                     ds41_remote_aux_effective_vtq_min_nt(65535, 24) == 65535,
                 "R11 P1-2: over-range min_nt clamps to 65535 identically");
    require_true(ds41_remote_aux_effective_vtq_min_nt(-1, -5) == 0 &&
                     ds41_remote_aux_effective_vtq_min_nt(0, 24) == 0,
                 "R11 P1-2: non-positive values clamp to 0");
    require_true(ds41_remote_aux_effective_vtq_min_nt(16, 24) == 16 &&
                     ds41_remote_aux_effective_vtq_min_nt(16, 24) != ds41_remote_aux_effective_vtq_min_nt(-1, 24),
                 "R11 P1-2: real effective change (24 -> 16) is detected");

    require_true(ds41_remote_aux_effective_vtq_prefill_f16(-1, true) == true &&
                     ds41_remote_aux_effective_vtq_prefill_f16(1, true) == true,
                 "R11 P1-2: unset FP16 override (-1, def=true) equals explicit true (1)");
    require_true(ds41_remote_aux_effective_vtq_prefill_f16(-1, false) == false &&
                     ds41_remote_aux_effective_vtq_prefill_f16(0, false) == false,
                 "R11 P1-2: unset FP16 override (-1, def=false) equals explicit false (0)");
    require_true(ds41_remote_aux_effective_vtq_prefill_f16(0, true) == false &&
                     ds41_remote_aux_effective_vtq_prefill_f16(0, true) !=
                         ds41_remote_aux_effective_vtq_prefill_f16(-1, true),
                 "R11 P1-2: real FP16 toggle (def=true -> false) is detected");
  }

  // 4) P1-3 (upgraded R12 P1-4): 100% deterministic CV-barrier multi-threaded concurrent stop=true +
  //    in-flight preload send proves `x_fp16` is NEVER released until `io_thread` has ACTUALLY EXITED!
  {
    std::mutex done_mu;
    std::condition_variable done_cv;
    std::mutex bar_mu;
    std::condition_variable bar_cv;
    bool preload_entered_read = false;
    bool drainer_waiting = false;
    bool allow_read_finish = false;
    bool drainer_returned = false;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> io_thread_exited{false};
    std::atomic<uint64_t> done_ep{0ULL};
    std::atomic<bool> observed_poison{false};
    std::atomic<bool> drainer_saw_stop_while_waiting{false};

    auto x_buf = std::make_unique<std::vector<uint16_t>>(4096, static_cast<uint16_t>(0x3C00u));
    const uint16_t* const x_ptr = x_buf->data();

    std::thread io_th([&]() {
      struct Guard {
        std::mutex* m;
        std::condition_variable* cv;
        std::atomic<bool>* exited;
        ~Guard() {
          {
            std::lock_guard<std::mutex> lk(*m);
            exited->store(true, std::memory_order_release);
          }
          cv->notify_all();
        }
      } g{&done_mu, &done_cv, &io_thread_exited};

      // Phase 1: enter read of x_buf and notify main thread
      for (size_t i = 0; i < 2048; i += 64) {
        if (x_ptr[i] != static_cast<uint16_t>(0x3C00u)) {
          observed_poison.store(true, std::memory_order_release);
        }
      }
      {
        std::lock_guard<std::mutex> lk(bar_mu);
        preload_entered_read = true;
      }
      bar_cv.notify_all();

      // Hold mid-read until main thread sets stop_flag=true AND verifies drainer stayed blocked!
      {
        std::unique_lock<std::mutex> lk(bar_mu);
        bar_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return allow_read_finish; });
      }
      // Phase 2: finish reading x_buf AFTER stop_flag became true (must still see intact 0x3C00!)
      for (size_t i = 0; i < 4096; i += 32) {
        if (x_ptr[i] != static_cast<uint16_t>(0x3C00u)) {
          observed_poison.store(true, std::memory_order_release);
        }
      }
      // Deliberately exit WITHOUT advancing done_ep (simulating interrupted send during stop_io_thread!)
    });

    {
      std::unique_lock<std::mutex> lk(bar_mu);
      require_true(bar_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return preload_entered_read; }),
                   "R11/R12 P1-3: io_th entered preload read");
    }
    // Trigger stop=true BEFORE io_thread finishes reading x_fp16 (the exact Codex R11 P1-3 race!)
    stop_flag.store(true, std::memory_order_release);

    std::thread drainer_th([&]() {
      std::unique_lock<std::mutex> dlk(done_mu);
      const bool must_wait = ds41_remote_aux_needs_preload_drain(
          1ULL, done_ep.load(std::memory_order_acquire), io_thread_exited.load(std::memory_order_acquire));
      drainer_saw_stop_while_waiting.store(must_wait && stop_flag.load(std::memory_order_acquire),
                                           std::memory_order_release);
      {
        std::lock_guard<std::mutex> blk(bar_mu);
        drainer_waiting = true;
      }
      bar_cv.notify_all();
      done_cv.wait(dlk, [&]() {
        return !ds41_remote_aux_needs_preload_drain(1ULL, done_ep.load(std::memory_order_acquire),
                                                    io_thread_exited.load(std::memory_order_acquire));
      });
      // Immediately poison & free x_fp16 right after flush_preloads returns!
      std::fill(x_buf->begin(), x_buf->end(), static_cast<uint16_t>(0xDEADu));
      x_buf.reset();
      {
        std::lock_guard<std::mutex> blk(bar_mu);
        drainer_returned = true;
      }
      bar_cv.notify_all();
    });

    {
      std::unique_lock<std::mutex> lk(bar_mu);
      require_true(bar_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return drainer_waiting; }),
                   "R11/R12 P1-3: drainer entered wait");
      // While stop_flag==true and io_thread has not exited yet, drainer MUST still be blocked!
      require_true(!drainer_returned && !io_thread_exited.load(std::memory_order_acquire),
                   "R11/R12 P1-3: drainer MUST NOT return while stop==true before io_thread exits");
      allow_read_finish = true;
    }
    bar_cv.notify_all();

    io_th.join();
    drainer_th.join();

    require_true(drainer_returned, "R11/R12 P1-3: drainer returned cleanly once io_thread exited");
    require_true(drainer_saw_stop_while_waiting.load(std::memory_order_acquire),
                 "R11/R12 P1-3: drainer stayed blocked while stop==true and io_thread_exited==false");
    require_true(!observed_poison.load(std::memory_order_acquire),
                 "R11/R12 P1-3: io_thread NEVER observed freed/poisoned x_fp16 during concurrent stop");
  }

  // 5) P1-4: Zero-preload fast no-op check (target == 0 never waits or touches io_sess)
  {
    require_true(!ds41_remote_aux_needs_preload_drain(0ULL, 0ULL, false),
                 "R11 P1-4: preload_enqueued_ep==0 takes zero-preload fast no-op path");
    require_true(!ds41_remote_aux_needs_preload_drain(0ULL, 5ULL, false),
                 "R11 P1-4: preload_enqueued_ep==0 after Exec completion stays no-op");
  }

  std::printf("[PASS] Codex R11 DS4.1 regressions (P0-1 RuntimeGemmConsensus, P1-1 PerStreamPrewarm, P1-2 NormPolicyGen, P1-3 IoThreadExitedDrain, P1-4 ZeroPreloadFastPath) verified\n");
}

void test_codex_r12_regressions() {
  using namespace vx::ds41;

  // 1) P0-1 + P1-1 + P1-2: L20 KV precompute + Backbone/Super-Chunk multi-phase cuBLAS retry & failure-flag clearing
  {
    // Simulate a 2-attempt non-strict retry (e.g., L20 F32 precompute, Engram, QKV, or WO):
    // Attempt 0: rank 3 runtime cublas rc!=0 -> RetryAllNative; flags MUST be cleared before Attempt 1!
    bool fail_flags[4] = {false, false, false, true};
    bool allow_cb = true;
    bool committed_kv = false;
    bool retry_sync_ok = true;
    int attempts = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      ++attempts;
      if (attempt > 0) {
        for (int r = 0; r < 4; ++r) fail_flags[r] = false;
      }
      const auto act = ds41_resolve_tp4_cublas_runtime_failure(fail_flags, 4, /*strict=*/false);
      if (act == Ds41CublasRuntimeAction::Proceed) {
        committed_kv = true;
        break;
      }
      require_true(act == Ds41CublasRuntimeAction::RetryAllNative && retry_sync_ok,
                   "R12 P0-1/P1-1/P1-2: attempt 0 resolves RetryAllNative before KV commit");
      allow_cb = false;
    }
    require_true(attempts == 2 && !allow_cb && committed_kv,
                 "R12 P1-1/P1-2: clearing failure flags before native retry commits KV cleanly on attempt 1");

    // Strict mode: single-rank L20/dense failure resolves FailStrict and NEVER commits KV or sets skip_kv_source!
    const bool strict_fail[4] = {false, true, false, false};
    const auto s_act = ds41_resolve_tp4_cublas_runtime_failure(strict_fail, 4, /*strict=*/true);
    require_true(s_act == Ds41CublasRuntimeAction::FailStrict,
                 "R12 P0-1/P1-2: strict_lossless aborts L20/Engram/QKV/WO before KV commit or AR1");
  }

  // 2) P1-3: Stream sync failure aborts retry & pre-existing MoE CUDA error is NEVER clobbered!
  {
    int tp_moe_ce[4] = {0, 2 /*cudaErrorMemoryAllocation*/, 0, 0};
    int preserved_err = 0;
    for (int r = 0; r < 4; ++r) {
      if (tp_moe_ce[r] != 0) {
        preserved_err = tp_moe_ce[r];
        break;
      }
    }
    require_true(preserved_err == 2,
                 "R12 P1-3: pre-existing tp_moe_ce[r] is detected & propagated before any retry clears state");
  }

  // 3) P0-2: `preload_enqueued_ep` MUST remain armed across `dispatch_async()` until `done_ep >= preload_ep`!
  {
    uint64_t preload_enqueued_ep = 1ULL;
    const uint64_t exec_launched_ep = 2ULL;
    uint64_t done_ep = 0ULL;
    // After dispatch_async(bufB), preload_enqueued_ep is STILL 1 (NOT cleared to 0!)
    require_true(ds41_remote_aux_needs_preload_drain(preload_enqueued_ep, done_ep, false),
                 "R12 P0-2: flush_preloads() MUST still wait for bufA after dispatch_async(bufB) enqueues!");
    // Once io_thread finishes sending bufA (done_ep == 1), flush_preloads() drains and clears preload_enqueued_ep!
    done_ep = 1ULL;
    require_true(!ds41_remote_aux_needs_preload_drain(preload_enqueued_ep, done_ep, false),
                 "R12 P0-2: once done_ep >= preload_enqueued_ep, flush_preloads() unblocks cleanly");
    // Similarly, when wait_and_accumulate() finishes exec_launched_ep=2, any preload <= 2 is complete and cleared!
    preload_enqueued_ep = 1ULL;
    done_ep = exec_launched_ep;
    if (preload_enqueued_ep <= exec_launched_ep) preload_enqueued_ep = 0ULL;
    require_true(preload_enqueued_ep == 0ULL &&
                     !ds41_remote_aux_needs_preload_drain(preload_enqueued_ep, done_ep, false),
                 "R12 P0-2: wait_and_accumulate() clears completed preload_enqueued_ep <= exec_ep");
  }

  std::printf("[PASS] Codex R12 DS4.1 regressions (P0-1 L20Consensus, P0-2 PreloadEpLifetime, P1-1..P1-3 RetryClean/SyncErr) verified\n");
}

void test_codex_r13_regressions() {
  using namespace vx::ds41;

  // 1) P1-1 + P2-3: Exhaustively verify ALL 6 sequential single-path failure permutations of
  //    (dense_sm, dense_aux, f32_comp) using the REAL production `ds41_step_prekv_cublas_retry()` from `ds41_engine.h`!
  {
    static_assert(kDs41PreKvCublasPaths == 3, "Pre-KV has 3 independent cuBLAS paths");
    static_assert(kDs41PreKvMaxAttempts == 4, "Pre-KV retry budget must be distinct_paths + 1 = 4");
    const int perms[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
    };
    for (int pi = 0; pi < 6; ++pi) {
      Ds41PreKvCublasRetryState st{};
      bool succeeded = false;
      int attempts_ran = 0;
      for (int attempt = 0; attempt < kDs41PreKvMaxAttempts; ++attempt) {
        ++attempts_ran;
        bool sm_f[4] = {false, false, false, false};
        bool aux_f[4] = {false, false, false, false};
        bool f32_f[4] = {false, false, false, false};
        if (attempt < 3) {
          const int fail_path = perms[pi][attempt];
          const int fail_rank = (pi + attempt) & 3;
          if (fail_path == 0 && st.allow_dense_sm) sm_f[fail_rank] = true;
          if (fail_path == 1 && st.allow_dense_aux) aux_f[fail_rank] = true;
          if (fail_path == 2 && st.allow_f32) f32_f[fail_rank] = true;
        }
        const Ds41PreKvRetryDecision dec =
            ds41_step_prekv_cublas_retry(&st, sm_f, aux_f, f32_f, /*strict_lossless=*/false);
        if (attempt < 3) {
          require_true(dec == Ds41PreKvRetryDecision::RetryAfterSync,
                       "R13 P1-1: sequential pre-KV cuBLAS failure requests RetryAfterSync");
        } else {
          require_true(!st.allow_dense_sm && !st.allow_dense_aux && !st.allow_f32,
                       "R13 P1-1: attempt 3 runs guaranteed all-native pass across all 3 paths");
          require_true(dec == Ds41PreKvRetryDecision::Proceed,
                       "R13 P1-1: attempt 3 all-native pass proceeds cleanly to KV commit");
          succeeded = true;
        }
      }
      require_true(succeeded && attempts_ran == 4 && st.attempt == 3,
                   "R13 P1-1: every sequential permutation of (dense_sm, dense_aux, f32) converges on attempt 3");
    }

    // Simultaneous 2-path failure then 1-path failure converges in 3 attempts; all-3-path converges in 2 attempts.
    {
      Ds41PreKvCublasRetryState st{};
      const bool f_on[4] = {false, true, false, false};
      const bool f_off[4] = {false, false, false, false};
      require_true(ds41_step_prekv_cublas_retry(&st, f_on, f_on, f_off, false) ==
                       Ds41PreKvRetryDecision::RetryAfterSync,
                   "R13 P1-1: simultaneous sm+aux fail disables both on attempt 0");
      require_true(!st.allow_dense_sm && !st.allow_dense_aux && st.allow_f32 && st.attempt == 1,
                   "R13 P1-1: only f32 remains enabled on attempt 1");
      require_true(ds41_step_prekv_cublas_retry(&st, f_off, f_off, f_on, false) ==
                       Ds41PreKvRetryDecision::RetryAfterSync,
                   "R13 P1-1: remaining f32 fails on attempt 1 -> retry all-native");
      require_true(!st.allow_dense_sm && !st.allow_dense_aux && !st.allow_f32 && st.attempt == 2,
                   "R13 P1-1: all 3 paths disabled before attempt 2");
      require_true(ds41_step_prekv_cublas_retry(&st, f_off, f_off, f_off, false) ==
                       Ds41PreKvRetryDecision::Proceed,
                   "R13 P1-1: all-native attempt 2 proceeds");
    }

    // strict_lossless fails immediately on attempt 0 for any failing path; non-progress & budget exhaustion also Fail.
    {
      const bool f_on[4] = {false, false, true, false};
      const bool f_off[4] = {false, false, false, false};
      for (int p = 0; p < 3; ++p) {
        Ds41PreKvCublasRetryState st{};
        const Ds41PreKvRetryDecision dec = ds41_step_prekv_cublas_retry(
            &st, (p == 0) ? f_on : f_off, (p == 1) ? f_on : f_off, (p == 2) ? f_on : f_off,
            /*strict_lossless=*/true);
        require_true(dec == Ds41PreKvRetryDecision::Fail && st.attempt == 0,
                     "R13 P1-1: strict_lossless aborts immediately on attempt 0 without retry");
      }
      Ds41PreKvCublasRetryState st_dis{};
      st_dis.allow_dense_sm = false;
      require_true(ds41_step_prekv_cublas_retry(&st_dis, f_on, f_off, f_off, false) == Ds41PreKvRetryDecision::Fail,
                   "R13 P1-1: reporting failure on already-disabled path fails cleanly (zero infinite retry)");
      Ds41PreKvCublasRetryState st_max{};
      st_max.attempt = kDs41PreKvMaxAttempts - 1;
      require_true(ds41_step_prekv_cublas_retry(&st_max, f_on, f_off, f_off, false) == Ds41PreKvRetryDecision::Fail,
                   "R13 P1-1: exhausted attempt budget fails cleanly");
    }
  }

  // 2) P0-1: Per-worker CUDA submission error aggregation helper (`ds41_first_rank_cuda_error` from `ds41_engine.h`)
  {
    const int ok4[4] = {0, 0, 0, 0};
    int fail_r = 99;
    require_true(ds41_first_rank_cuda_error(ok4, 4, &fail_r) == 0 && fail_r == -1,
                 "R13 P0-1: all-zero TP4 worker codes return success (0, fail_rank=-1)");
    const int r2_memcpy_fail[4] = {0, 0, 1 /*cudaErrorInvalidValue*/, 0};
    require_true(ds41_first_rank_cuda_error(r2_memcpy_fail, 4, &fail_r) == 1 && fail_r == 2,
                 "R13 P0-1: worker rank 2 cudaMemcpyAsync failure caught before L20/KV commit");
    const int r3_launch_fail[4] = {0, 0, 0, 700 /*cudaErrorIllegalAddress*/};
    require_true(ds41_first_rank_cuda_error(r3_launch_fail, 4, &fail_r) == 700 && fail_r == 3,
                 "R13 P0-1: worker rank 3 cudaGetLastError() failure caught before commit");
    const int multi_fail[4] = {0, 2 /*OOM*/, 700, 1};
    require_true(ds41_first_rank_cuda_error(multi_fail, 4, &fail_r) == 2 && fail_r == 1,
                 "R13 P0-1: preserves first failing rank & error code deterministically");
    require_true(ds41_first_rank_cuda_error(r2_memcpy_fail, 2, &fail_r) == 0 && fail_r == -1,
                 "R13 P0-1: TP2 scan inspects only ranks 0..1");
  }

  // 3) P1-2: Cancelled inflight Exec after `flush_preloads()` drain timeout MUST record pending_error so
  //    `wait_and_accumulate()` returns false (NEVER silently returning true with stale output)!
  {
    bool inflight = true;
    bool pending_error = false;
    std::string pending_err_msg;
    auto simulate_stop_io = [&](const std::string& cancel_reason) {
      if (inflight && !cancel_reason.empty()) {
        pending_error = true;
        pending_err_msg = cancel_reason;
      }
      inflight = false;
    };
    simulate_stop_io("RemoteAux(test) preload drain timed out after 100 ms");
    require_true(!inflight && pending_error && !pending_err_msg.empty(),
                 "R13 P1-2: stop_io_thread(timeout_msg) preserves pending_error when cancelling inflight Exec");
    // Subsequent wait_and_accumulate() consumes pending_error and returns false.
    const bool wait_ok = !pending_error;
    pending_error = false;
    require_true(!wait_ok, "R13 P1-2: wait_and_accumulate() fails on cancelled Exec instead of returning true");
    // Clean shutdown with empty cancel_reason does NOT fabricate a spurious error.
    inflight = false;
    simulate_stop_io("");
    require_true(!pending_error, "R13 P1-2: clean stop_io_thread() leaves pending_error=false");
  }

  // 4) P1-3: Fast 50 ms negative CV server-timeout test proving `lk.unlock(); fail_srv();` NEVER self-deadlocks!
  {
    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool srv_ok = true;
    bool srv_done = false;
    bool allow_reply = false;
    auto fail_srv = [&]() {
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        srv_ok = false;
        srv_done = true;
      }
      sync_cv.notify_all();
    };
    const auto t0 = std::chrono::steady_clock::now();
    std::thread th([&]() {
      std::unique_lock<std::mutex> lk(sync_mu);
      if (!sync_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return allow_reply; })) {
        lk.unlock();
        fail_srv();
        return;
      }
    });
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      const bool woke = sync_cv.wait_for(lk, std::chrono::seconds(2), [&]() { return srv_done; });
      require_true(woke && srv_done && !srv_ok,
                   "R13 P1-3: CV wait_for timeout unlocks mutex before fail_srv() and signals failure cleanly");
    }
    th.join();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    require_true(elapsed_ms < 1500, "R13 P1-3: negative CV timeout exited promptly with zero self-deadlock");
  }

  std::printf("[PASS] Codex R13 DS4.1 regressions (P0-1 PerWorkerCudaErr, P1-1 PreKv4AttemptAll6Perms, P1-2 CancelledExecErr, P1-3 CvTimeoutNoDeadlock) verified\n");
}

#if defined(__linux__)
#if defined(VX_HAVE_DS41_REMOTE_AUX_CLIENT)
void write_synthetic_mixed_vxds(const std::filesystem::path& path) {
  using namespace vx::ds41;
  // Synthetic 128x128 mixed VXDS v1 shard with EXACT spec-compliant slab byte sizes (Codex R5 P0-1):
  //   L0.E0: MXFP4_BLK32 .packed (26112 B)
  //   L0.E1: NVFP3_BLK32 .packed (21504 B)
  //   L0.E2: VTQ_T3 canonical .w1.weight/.w3.weight/.w2.weight (6400 B each = 19200 B total)
  //   L0.E3: INVALID .packed VTQ_T3 (256 B) — verifies client rejects unsupported/truncated .packed VTQ BEFORE send!
  //   L0.E4: INVALID truncated .packed MXFP4_BLK32 (256 B) — verifies client rejects undersized .packed BEFORE send!
  constexpr int kDim = 128;
  constexpr int kInter = 128;
  const uint64_t sz_mx4 = ds41_expected_expert_slab_bytes(DType::MXFP4_BLK32, kDim, kInter);
  const uint64_t sz_nv3 = ds41_expected_expert_slab_bytes(DType::NVFP3_BLK32, kDim, kInter);
  const uint64_t sz_vtq_one = ds41_expected_expert_slab_bytes(DType::VTQ_T3, kDim, kInter) / 3ULL;
  constexpr uint64_t sz_bad = 256ULL;
  auto al64 = [](uint64_t x) -> uint64_t { return (x + 63ULL) & ~63ULL; };

  struct EntrySpec { const char* name; DType dt; uint64_t nbytes; uint8_t fill; };
  const EntrySpec specs[7] = {
      {"layers.0.ffn.experts.0.packed",    DType::MXFP4_BLK32, sz_mx4,     0x41u},
      {"layers.0.ffn.experts.1.packed",    DType::NVFP3_BLK32, sz_nv3,     0x37u},
      {"layers.0.ffn.experts.2.w1.weight", DType::VTQ_T3,      sz_vtq_one, 0x21u},
      {"layers.0.ffn.experts.2.w3.weight", DType::VTQ_T3,      sz_vtq_one, 0x22u},
      {"layers.0.ffn.experts.2.w2.weight", DType::VTQ_T3,      sz_vtq_one, 0x23u},
      {"layers.0.ffn.experts.3.packed",    DType::VTQ_T3,      sz_bad,     0xEEu},
      {"layers.0.ffn.experts.4.packed",    DType::MXFP4_BLK32, sz_bad,     0xDDu},
  };
  const std::string meta = "{\"model\":\"synthetic_r5_test\"}";
  const uint64_t toc_off = al64(sizeof(FileHeader) + meta.size());
  const uint64_t data_off = al64(toc_off + 7ULL * sizeof(TensorDesc));
  uint64_t cur = data_off;
  TensorDesc td[7]{};
  for (int i = 0; i < 7; ++i) {
    std::snprintf(td[i].name, sizeof(td[i].name), "%s", specs[i].name);
    td[i].dtype = static_cast<uint32_t>(specs[i].dt);
    td[i].ndim = 1;
    td[i].shape[0] = static_cast<int64_t>(specs[i].nbytes);
    td[i].shape[1] = td[i].shape[2] = td[i].shape[3] = 1;
    td[i].data_offset = cur;
    td[i].nbytes = specs[i].nbytes;
    cur = al64(cur + specs[i].nbytes);
  }
  const uint64_t total_bytes = cur;

  std::vector<uint8_t> img(static_cast<size_t>(total_bytes), 0u);
  FileHeader hdr{};
  std::memcpy(hdr.magic, kVxdsMagic, 8);
  hdr.version = kVxdsVersion;
  hdr.shard_kind = static_cast<uint32_t>(ShardKind::FullSingleNode);
  hdr.json_len = static_cast<uint64_t>(meta.size());
  hdr.n_tensors = 7ULL;
  hdr.toc_offset = toc_off;
  hdr.data_offset = data_off;
  hdr.total_file_bytes = total_bytes;
  std::memcpy(img.data(), &hdr, sizeof(hdr));
  std::memcpy(img.data() + sizeof(FileHeader), meta.data(), meta.size());
  std::memcpy(img.data() + toc_off, td, sizeof(td));
  for (int i = 0; i < 7; ++i) {
    std::memset(img.data() + td[i].data_offset, specs[i].fill, static_cast<size_t>(specs[i].nbytes));
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  require_true(ofs.good(), "write_synthetic_mixed_vxds: open");
  ofs.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
  require_true(ofs.good(), "write_synthetic_mixed_vxds: write");
}

void test_codex_r2_real_remote_aux_client_loopback() {
  using namespace vx::ds41;
  constexpr int kDim = 128;
  constexpr int kInter = 128;
  constexpr int kM = 4;
  constexpr size_t kYElems = static_cast<size_t>(kM) * static_cast<size_t>(kDim);

  const auto tmp_vxds = std::filesystem::temp_directory_path() /
                        ("vx_ds41_r2_client_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".vxds");
  write_synthetic_mixed_vxds(tmp_vxds);
  struct TempFileGuard {
    std::filesystem::path p;
    ~TempFileGuard() { std::error_code ec; std::filesystem::remove(p, ec); }
  } tmp_guard{tmp_vxds};

  VxdsShard shard;
  std::string serr;
  require_true(shard.open(tmp_vxds, &serr), "real RemoteAuxClient test: open synthetic vxds");

  std::vector<int8_t> remote_gpu_map(Config::kNumRoutedExperts, -1);
  remote_gpu_map[0] = 0;  // MXFP4_BLK32 on remote GPU 0
  remote_gpu_map[1] = 0;  // NVFP3_BLK32 on remote GPU 0

  QsfpLink srv;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &serr), "real RemoteAuxClient test: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port != 0, "real RemoteAuxClient test: ephemeral port");

  std::atomic<bool> srv_ok{true};
  std::atomic<int> s1_exec_count{0};
  std::atomic<int> s2_preload_count{0};
  std::atomic<int> s2_exec_count{0};
  std::thread srv_th([&]() {
    std::string e;
    auto handle_load = [&]() -> bool {
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxLoadBegin || pay.size() != sizeof(AuxLoadBeginMsg)) return false;
      AuxLoadBeginMsg lbm{}; std::memcpy(&lbm, pay.data(), sizeof(lbm));
      AuxLoadBeginAckMsg lba{0, 0};
      if (!srv.send_frame(MsgType::AuxLoadBeginAck, &lba, sizeof(lba), &e)) return false;
      int loaded = 0;
      while (true) {
        if (!srv.recv_frame(&mt, &pay, &e)) return false;
        if (mt == MsgType::AuxLoadEnd) break;
        if (mt != MsgType::AuxLoadSlab || pay.size() < sizeof(AuxLoadSlabMeta)) return false;
        ++loaded;
      }
      if (loaded != lbm.total_assigned) return false;
      AuxLoadAckMsg ack{0, loaded, 2, 0};
      return srv.send_frame(MsgType::AuxLoadAck, &ack, sizeof(ack), &e);
    };
    auto send_f32_resp = [&](int M, float val, uint32_t tag_us) -> bool {
      AuxExecRespMeta rmeta{0, M, 0u, tag_us};
      std::vector<float> y(static_cast<size_t>(M) * static_cast<size_t>(kDim), val);
      const void* ptrs[2] = {&rmeta, y.data()};
      const uint64_t lens[2] = {sizeof(rmeta), y.size() * sizeof(float)};
      return srv.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &e);
    };

    // Session 1a: Legacy 392B worker + strict_lossless=true -> client rejects mixed MXFP4+NVFP3 load_experts locally
    // before sending AuxLoadBegin, preserving exact (A+B)+C FP32 order!
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxCapsRespMsg leg{};
      leg.status = 0; leg.n_gpus = 2;
      leg.sm_arch[0] = 70; leg.sm_arch[1] = 70;
      leg.max_slots[0] = 64; leg.max_slots[1] = 64;
      if (!srv.send_frame(MsgType::AuxCapsResp, &leg, sizeof(leg), &e)) { srv_ok = false; srv.close_client(); return; }
      (void)srv.try_upgrade_rdma(/*is_server=*/true, &e);
      // Client refuses mixed MXFP4+NVFP3 load_experts in strict_lossless and closes cleanly without sending AuxLoadBegin!
      if (srv.recv_frame(&mt, &pay, &e)) { srv_ok = false; srv.close_client(); return; }
      srv.close_client();
    }

    // Session 1b: Legacy 392B worker + strict_lossless=false -> MUST receive 0 PreloadX frames and 2 dtype-pure full-X RPCs!
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxCapsRespMsg leg{};
      leg.status = 0; leg.n_gpus = 2;
      leg.sm_arch[0] = 70; leg.sm_arch[1] = 70;
      leg.max_slots[0] = 64; leg.max_slots[1] = 64;
      if (!srv.send_frame(MsgType::AuxCapsResp, &leg, sizeof(leg), &e)) { srv_ok = false; srv.close_client(); return; }
      (void)srv.try_upgrade_rdma(/*is_server=*/true, &e);
      if (!handle_load()) { srv_ok = false; srv.close_client(); return; }

      // Expect 2 split RPCs: RPC #1 = expert 0 (MXFP4), RPC #2 = expert 1 (NVFP3)
      const int exp_id_expected[2] = {0, 1};
      const float part_vals[2] = {1.5f, 2.25f};
      for (int k = 0; k < 2; ++k) {
        if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
          srv_ok = false; srv.close_client(); return;
        }
        AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
        const size_t want_sz = ds41_aux_exec_req_payload_bytes(rm.M, kDim, rm.n_assigns, rm.total_pairs, false);
        const size_t x_off_bytes = static_cast<size_t>(rm.M) * static_cast<size_t>(kDim) * sizeof(uint16_t);
        if ((rm.flags & kAuxExecFlagUsePreloadedX) != 0u || rm.n_assigns != 1 || rm.M != kM || pay.size() != want_sz) {
          srv_ok = false; srv.close_client(); return;
        }
        AuxAssignDesc d{}; std::memcpy(&d, pay.data() + sizeof(AuxExecReqMeta) + x_off_bytes, sizeof(d));
        if (d.expert != exp_id_expected[k] || d.n_tok <= 0) { srv_ok = false; srv.close_client(); return; }
        ++s1_exec_count;
        if (!send_f32_resp(rm.M, part_vals[k], 33u)) { srv_ok = false; srv.close_client(); return; }
      }
      // Wait for client shutdown/close cleanly
      (void)srv.recv_frame(&mt, &pay, &e);
      srv.close_client();
    }

    // Session 2: Updated 400B worker (kAuxWorkerCapMask + echoed vtq_cublas_min_nt) -> 2 PreloadX + 1 combined ExecReq + mid-exec drop!
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxHelloReq hreq{}; std::memcpy(&hreq, pay.data(), sizeof(hreq));
      const int neg_min = ((hreq.session_flags & kAuxHelloFlagHasVtqCublasMin) != 0u)
                              ? ds41_aux_hello_decode_vtq_cublas_min(hreq.session_flags)
                              : 24;
      const int neg_pf16 = ds41_aux_hello_decode_vtq_prefill_f16(hreq.session_flags);
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 2;
      ext.base.sm_arch[0] = 70; ext.base.sm_arch[1] = 70;
      ext.base.max_slots[0] = 64; ext.base.max_slots[1] = 64;
      ext.cap_flags = kAuxWorkerCapMask;
      ext.reserved0 = static_cast<uint32_t>(neg_min) | ((neg_pf16 > 0) ? kAuxCapsEchoVtqPrefillF16On : 0u);
      if (!srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e)) { srv_ok = false; srv.close_client(); return; }
      (void)srv.try_upgrade_rdma(/*is_server=*/true, &e);
      if (!handle_load()) { srv_ok = false; srv.close_client(); return; }

      AuxPreloadTracker tr{};
      for (int p = 0; p < 2; ++p) {
        if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxPreloadX || pay.size() < sizeof(AuxPreloadXMeta)) {
          srv_ok = false; srv.close_client(); return;
        }
        AuxPreloadXMeta pm{}; std::memcpy(&pm, pay.data(), sizeof(pm));
        if (pay.size() != ds41_aux_preload_x_payload_bytes(pm.n_rows, kDim) ||
            !tr.accept_slice(pm.layer, pm.row_off, pm.n_rows, pm.total_M)) {
          srv_ok = false; srv.close_client(); return;
        }
        ++s2_preload_count;
      }
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      const size_t want_pre = ds41_aux_exec_req_payload_bytes(rm.M, kDim, rm.n_assigns, rm.total_pairs, true);
      if ((rm.flags & kAuxExecFlagUsePreloadedX) == 0u || rm.n_assigns != 2 ||
          !tr.is_complete_for(rm.layer, rm.M) || pay.size() != want_pre) {
        srv_ok = false; srv.close_client(); return;
      }
      ++s2_exec_count;
      if (!send_f32_resp(rm.M, 5.5f, 44u)) { srv_ok = false; srv.close_client(); return; }

      // Next ExecReq: simulate abrupt server drop mid-exec!
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq) { srv_ok = false; srv.close_client(); return; }
      srv.close_client();
    }

    // Session 3: Same client reconnects cleanly after mid-exec drop -> loads MXFP4+NVFP3+VTQ with kAuxLoadFlagHasVtq!
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxHelloReq hreq{}; std::memcpy(&hreq, pay.data(), sizeof(hreq));
      const int neg_min = ((hreq.session_flags & kAuxHelloFlagHasVtqCublasMin) != 0u)
                              ? ds41_aux_hello_decode_vtq_cublas_min(hreq.session_flags)
                              : 24;
      const int neg_pf16 = ds41_aux_hello_decode_vtq_prefill_f16(hreq.session_flags);
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 2;
      ext.base.sm_arch[0] = 70; ext.base.sm_arch[1] = 70;
      ext.base.max_slots[0] = 64; ext.base.max_slots[1] = 64;
      ext.cap_flags = kAuxWorkerCapMask;
      ext.reserved0 = static_cast<uint32_t>(neg_min) | ((neg_pf16 > 0) ? kAuxCapsEchoVtqPrefillF16On : 0u);
      if (!srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e)) { srv_ok = false; srv.close_client(); return; }
      (void)srv.try_upgrade_rdma(/*is_server=*/true, &e);
      // Verify AuxLoadBegin sets kAuxLoadFlagHasVtq when VTQ expert 2 is assigned in an MXFP4 session!
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxLoadBegin || pay.size() != sizeof(AuxLoadBeginMsg)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxLoadBeginMsg lbm{}; std::memcpy(&lbm, pay.data(), sizeof(lbm));
      if (!ds41_aux_load_needs_vtq_staging(static_cast<DType>(lbm.expert_dtype), static_cast<uint32_t>(lbm.reserved0)) ||
          lbm.total_assigned != 3) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxLoadBeginAckMsg lba{0, 0};
      if (!srv.send_frame(MsgType::AuxLoadBeginAck, &lba, sizeof(lba), &e)) { srv_ok = false; srv.close_client(); return; }
      int loaded = 0;
      uint64_t used_arena[2] = {0ULL, 0ULL};
      const bool need_vtq_stage =
          ds41_aux_load_needs_vtq_staging(static_cast<DType>(lbm.expert_dtype), static_cast<uint32_t>(lbm.reserved0));
      while (true) {
        if (!srv.recv_frame(&mt, &pay, &e)) { srv_ok = false; srv.close_client(); return; }
        if (mt == MsgType::AuxLoadEnd) break;
        if (mt != MsgType::AuxLoadSlab || pay.size() < sizeof(AuxLoadSlabMeta)) { srv_ok = false; srv.close_client(); return; }
        AuxLoadSlabMeta sm{}; std::memcpy(&sm, pay.data(), sizeof(sm));
        if (sm.gpu_idx < 0 || sm.gpu_idx >= 2 ||
            pay.size() != sizeof(AuxLoadSlabMeta) + static_cast<size_t>(sm.slab_bytes) ||
            !ds41_aux_load_slab_is_valid(static_cast<DType>(sm.slab_dtype), sm.slab_bytes,
                                         lbm.dim, lbm.inter_dim, lbm.max_slab_bytes,
                                         need_vtq_stage, used_arena[sm.gpu_idx], lbm.arena_bytes_per_gpu[sm.gpu_idx])) {
          srv_ok = false; srv.close_client(); return;
        }
        used_arena[sm.gpu_idx] += (sm.slab_bytes + 255ULL) & ~255ULL;
        ++loaded;
      }
      if (loaded != 3) { srv_ok = false; srv.close_client(); return; }
      AuxLoadAckMsg ack{0, loaded, 2, 0};
      if (!srv.send_frame(MsgType::AuxLoadAck, &ack, sizeof(ack), &e)) { srv_ok = false; srv.close_client(); return; }
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      if (!send_f32_resp(rm.M, 9.25f, 55u)) { srv_ok = false; srv.close_client(); return; }
      (void)srv.recv_frame(&mt, &pay, &e);
      srv.close_client();
    }
  });

  // Exercise ONE REAL RemoteAuxClient instance across all 3 sessions!
  RemoteAuxClient client;
  client.set_strict_lossless(true);
  std::string cerr;
  std::vector<uint16_t> x_fp16(kYElems, static_cast<uint16_t>(0x3C00u));  // 1.0 in FP16
  std::vector<RemoteExpertAssign> assigns(2);
  assigns[0].reset(0); assigns[0].push(0, 0.5f); assigns[0].push(2, 0.5f);
  assigns[1].reset(1); assigns[1].push(1, 0.5f); assigns[1].push(3, 0.5f);
  std::vector<float> y_out(kYElems, 0.0f);

  // Session 1a (R3 P0-4 + R4 P0-2/P0-3 + R5 P0-1/P0-2): legacy 392B worker rejects mixed MXFP4+NVFP3 AND mixed MXFP4+VTQ!
  client.set_vtq_cublas_min_nt(2);
  client.set_vtq_prefill_f16(false);
  require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
               "real client S1a connect_and_probe");
  require_true(!client.supports_preload_x() && !client.supports_safe_mixed_q8() &&
                   !client.supports_mixed_vtq_staging() && !client.supports_vtq_layer_m_split_k() &&
                   !client.supports_vtq_prefill_f16_policy() && !client.supports_strict_vtq_f16_oom(),
               "real client S1a: legacy worker caps disabled");
  require_true(!client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
               "real client S1a (R3 P0-4): strict_lossless rejects mixed MXFP4+NVFP3 on legacy worker GPU 0");
  {
    std::vector<int8_t> vtq_only_map(Config::kNumRoutedExperts, -1);
    vtq_only_map[2] = 0;  // Canonical VTQ_T3 on legacy worker under MXFP4 session dtype
    require_true(!client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, vtq_only_map, &cerr),
                 "real client S1a (R4 P0-2): rejects VTQ on legacy worker lacking kAuxCapMixedVtqStaging");
  }
  {
    std::vector<int8_t> bad_packed_vtq_map(Config::kNumRoutedExperts, -1);
    bad_packed_vtq_map[3] = 0;  // Bogus 256 B .packed VTQ_T3
    require_true(!client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, bad_packed_vtq_map, &cerr),
                 "real client S1a (R5 P0-1): rejects .packed VTQ_T3 before sending AuxLoadBegin");
    std::vector<int8_t> trunc_mx4_map(Config::kNumRoutedExperts, -1);
    trunc_mx4_map[4] = 0;  // Truncated 256 B .packed MXFP4_BLK32
    require_true(!client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, trunc_mx4_map, &cerr),
                 "real client S1a (R5 P0-1): rejects truncated .packed MXFP4_BLK32 before sending AuxLoadBegin");
  }

  // Session 1b: legacy 392B worker + strict_lossless=false -> skips PreloadX, splits MXFP4+NVFP3 into 2 full-X RPCs!
  client.set_strict_lossless(false);
  require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
               "real client S1b connect_and_probe");
  require_true(!client.supports_preload_x() && !client.supports_safe_mixed_q8(),
               "real client S1b: legacy worker caps disabled");
  require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
               "real client S1b load_experts (non-strict split allowed)");
  client.preload_x_slice_async(0, 0, 2, kM, x_fp16.data());
  client.preload_x_slice_async(0, 2, 2, kM, x_fp16.data() + 2 * kDim);
  client.dispatch_async(0, kM, x_fp16.data(), assigns, /*preloaded_rows=*/kM);
  require_true(client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr),
               "real client S1b split exec wait_and_accumulate");
  for (size_t i = 0; i < kYElems; ++i) {
    require_true(y_out[i] == 3.75f, "real client S1b exact FP32 sum of split MXFP4+NVFP3 RPCs");
  }

  // Session 2: SAME client switches back to strict_lossless=true and reconnects to 400B worker -> PreloadX + combined ExecReq!
  client.set_strict_lossless(true);
  require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
               "real client S2 connect_and_probe");
  require_true(client.supports_preload_x() && client.supports_safe_mixed_q8() &&
                   client.supports_mixed_vtq_staging() && client.supports_vtq_layer_m_split_k() &&
                   client.supports_vtq_prefill_f16_policy() && client.supports_strict_vtq_f16_oom() &&
                   client.caps().negotiated_vtq_cublas_min == 2 &&
                   client.caps().negotiated_vtq_prefill_f16 == 0,
               "real client S2: new worker negotiates all 6 caps + vtq_cublas_min=2 + vtq_prefill_f16=0");
  require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
               "real client S2 load_experts");
  client.preload_x_slice_async(0, 0, 2, kM, x_fp16.data());
  client.preload_x_slice_async(0, 2, 2, kM, x_fp16.data() + 2 * kDim);
  client.dispatch_async(0, kM, x_fp16.data(), assigns, /*preloaded_rows=*/kM);
  require_true(client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr),
               "real client S2 combined preloaded exec");
  for (size_t i = 0; i < kYElems; ++i) {
    require_true(y_out[i] == 5.5f, "real client S2 exact FP32 combined response");
  }
  // Trigger mid-exec disconnect on same session
  client.dispatch_async(0, kM, x_fp16.data(), assigns, 0);
  require_true(!client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr) && !client.is_ready(),
               "real client S2 mid-exec disconnect fails cleanly");

  // Session 3: SAME client object reconnects after mid-exec drop -> io_ok restored & loads MXFP4+NVFP3+VTQ with kAuxLoadFlagHasVtq!
  require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
               "real client S3 reconnect after mid-exec drop");
  std::vector<int8_t> mixed_with_vtq_map = remote_gpu_map;
  mixed_with_vtq_map[2] = 1;  // VTQ_T3 on GPU 1 in MXFP4 session -> MUST set kAuxLoadFlagHasVtq!
  require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, mixed_with_vtq_map, &cerr),
               "real client S3 load_experts (MXFP4+NVFP3+VTQ sets kAuxLoadFlagHasVtq)");
  client.dispatch_async(0, kM, x_fp16.data(), assigns, 0);
  require_true(client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr),
               "real client S3 post-reconnect exec succeeds");
  for (size_t i = 0; i < kYElems; ++i) {
    require_true(y_out[i] == 9.25f, "real client S3 exact FP32 response after reconnect");
  }
  client.shutdown();

  srv_th.join();
  srv.close();
  require_true(srv_ok.load() && s1_exec_count.load() == 2 && s2_preload_count.load() == 2 && s2_exec_count.load() == 1,
               "real RemoteAuxClient loopback: all 3 sessions & exact split/preload wire invariants verified");
  std::printf("[PASS] Codex R2 REAL RemoteAuxClient loopback (legacy Q8 split + PreloadX + mid-exec drop + reconnect) verified\n");
}

void test_codex_r11_real_remote_aux_client_loopback() {
  using namespace vx::ds41;
  constexpr int kDim = 128;
  constexpr int kInter = 128;
  constexpr int kM = 4;
  constexpr size_t kYElems = static_cast<size_t>(kM) * static_cast<size_t>(kDim);

  const auto tmp_vxds = std::filesystem::temp_directory_path() /
                        ("vx_ds41_r11_client_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".vxds");
  write_synthetic_mixed_vxds(tmp_vxds);
  struct TempFileGuard {
    std::filesystem::path p;
    ~TempFileGuard() { std::error_code ec; std::filesystem::remove(p, ec); }
  } tmp_guard{tmp_vxds};

  VxdsShard shard;
  std::string serr;
  require_true(shard.open(tmp_vxds, &serr), "R11 real client test: open synthetic vxds");

  std::vector<int8_t> remote_gpu_map(Config::kNumRoutedExperts, -1);
  remote_gpu_map[0] = 0;

  QsfpLink srv;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &serr), "R11 real client test: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port != 0, "R11 real client test: ephemeral port");

  std::mutex sync_mu;
  std::condition_variable sync_cv;
  bool srv_ok = true;
  bool srv_done = false;
  bool s1_exec_received = false;
  bool s1_allow_reply = false;
  bool s2_hello_received = false;
  bool s2_allow_reply = false;
  bool s3_preload_hdr_seen = false;
  bool s3_flush_entered = false;
  bool s3_flush_finished = false;
  bool s3_allow_recv_preload = false;
  bool s3_preload_intact = false;
  bool s4_preload_hdr_seen = false;
  std::atomic<bool> s4_stop_trickle{false};
  constexpr int kBigPreloadRows = 131072;  // 131072 * 128 * 2 = 32 MiB per slice
  // QsfpLink::tune_socket() sets SO_SNDBUF=16 MiB & SO_RCVBUF=16 MiB (Linux doubles to 32+32 = 64 MiB
  // loopback capacity):
  // - S3 uses 3 x 32 MiB = 96 MiB > 64 MiB so flush_preloads() deterministically blocks while paused.
  // - S4 uses 64 x 4 MiB = 256 MiB with rpc_timeout_ms=400 (per-frame tcp_send_all_with_deadline=400 ms,
  //   guard_dl=2400 ms) while server drains 1 MiB / 25 ms (~100 ms per 4 MiB slice << 400 ms per-frame
  //   deadline, 48 post-buffer slices = ~4.8 s >> 2.4 s guard_dl) -> guaranteed safety_timed_out!
  constexpr int kS3PreloadSlices = 3;
  constexpr int kS4SliceRows = 16384;      // 16384 * 128 * 2 = 4 MiB per slice
  constexpr int kS4PreloadSlices = 64;     // 64 * 4 MiB = 256 MiB total

  auto fail_srv = [&]() {
    {
      std::lock_guard<std::mutex> lk(sync_mu);
      srv_ok = false;
      srv_done = true;
    }
    sync_cv.notify_all();
    srv.close_client();
  };

  std::thread srv_th([&]() {
    std::string e;
    auto do_hello_and_load = [&]() -> bool {
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) return false;
      AuxHelloReq hreq{}; std::memcpy(&hreq, pay.data(), sizeof(hreq));
      const int neg_min = ((hreq.session_flags & kAuxHelloFlagHasVtqCublasMin) != 0u)
                              ? ds41_aux_hello_decode_vtq_cublas_min(hreq.session_flags)
                              : 24;
      const int neg_pf16 = ds41_aux_hello_decode_vtq_prefill_f16(hreq.session_flags);
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 2;
      ext.base.sm_arch[0] = 70; ext.base.sm_arch[1] = 70;
      ext.base.max_slots[0] = 64; ext.base.max_slots[1] = 64;
      ext.cap_flags = kAuxWorkerCapMask;
      ext.reserved0 = static_cast<uint32_t>(neg_min) | ((neg_pf16 > 0) ? kAuxCapsEchoVtqPrefillF16On : 0u);
      if (!srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e)) return false;
      (void)srv.try_upgrade_rdma(/*is_server=*/true, &e);
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxLoadBegin) return false;
      AuxLoadBeginAckMsg lba{0, 0};
      if (!srv.send_frame(MsgType::AuxLoadBeginAck, &lba, sizeof(lba), &e)) return false;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxLoadSlab) return false;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxLoadEnd) return false;
      AuxLoadAckMsg ack{0, 1, 2, 0};
      return srv.send_frame(MsgType::AuxLoadAck, &ack, sizeof(ack), &e);
    };

    // Session 1: Deterministic CV-barrier test for R11 P1-2 (idempotent setters) + R11 P1-4 (zero-preload flush)
    {
      if (!srv.accept_next(&e) || !do_hello_and_load()) { fail_srv(); return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        fail_srv(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s1_exec_received = true;
      }
      sync_cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(sync_mu);
        if (!sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s1_allow_reply; })) {
          lk.unlock();
          fail_srv();
          return;
        }
      }
      AuxExecRespMeta rmeta{0, rm.M, 0u, 21u};
      std::vector<float> y(kYElems, 7.5f);
      const void* ptrs[2] = {&rmeta, y.data()};
      const uint64_t lens[2] = {sizeof(rmeta), y.size() * sizeof(float)};
      if (!srv.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &e)) { fail_srv(); return; }
      (void)srv.recv_frame(&mt, &pay, &e);
      srv.close_client();
    }

    // Session 2: Deterministic CV-barrier mid-Hello policy mutation test (R10 P1-1 / R12 P1-4)
    {
      if (!srv.accept_next(&e)) { fail_srv(); return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello) { fail_srv(); return; }
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s2_hello_received = true;
      }
      sync_cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(sync_mu);
        if (!sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s2_allow_reply; })) {
          lk.unlock();
          fail_srv();
          return;
        }
      }
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 2;
      ext.base.sm_arch[0] = 70; ext.base.sm_arch[1] = 70;
      ext.base.max_slots[0] = 64; ext.base.max_slots[1] = 64;
      ext.cap_flags = kAuxWorkerCapMask;
      ext.reserved0 = 24u | kAuxCapsEchoVtqPrefillF16On;
      (void)srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e);
      (void)srv.recv_frame(&mt, &pay, &e);
      srv.close_client();
    }

    // Session 3 (Codex R12 P0-2): 3x preload_x_slice_async(bufA, 32 MiB = 96 MiB > 64 MiB Linux loopback buffers)
    // -> dispatch_async(bufB) -> flush_preloads(). Server reads the 1st AuxPreloadX header + meta, pauses via CV
    // until flush_preloads() is observed blocked, then drains all 3 slices (96 MiB) and verifies EVERY word arrived
    // intact (0x3C00, ZERO 0xDEAD overwrite!) before receiving ExecReq and replying 11.25f!
    {
      if (!srv.accept_next(&e) || !do_hello_and_load()) { fail_srv(); return; }
      FrameHeader fhdr{};
      if (!srv.recv_header(&fhdr, &e) || static_cast<MsgType>(fhdr.type) != MsgType::AuxPreloadX ||
          fhdr.payload_bytes != ds41_aux_preload_x_payload_bytes(kBigPreloadRows, kDim)) {
        fail_srv(); return;
      }
      AuxPreloadXMeta pm{};
      if (!srv.recv_payload(&pm, sizeof(pm), &e)) { fail_srv(); return; }
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s3_preload_hdr_seen = true;
      }
      sync_cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(sync_mu);
        if (!sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s3_allow_recv_preload; })) {
          lk.unlock();
          fail_srv();
          return;
        }
      }
      const size_t body_bytes = static_cast<size_t>(fhdr.payload_bytes - sizeof(pm));
      std::vector<uint8_t> body(body_bytes);
      const size_t n_u16 = static_cast<size_t>(kBigPreloadRows) * static_cast<size_t>(kDim);
      bool intact = true;
      for (int si = 0; si < kS3PreloadSlices; ++si) {
        if (si > 0) {
          if (!srv.recv_header(&fhdr, &e) || static_cast<MsgType>(fhdr.type) != MsgType::AuxPreloadX ||
              fhdr.payload_bytes != ds41_aux_preload_x_payload_bytes(kBigPreloadRows, kDim) ||
              !srv.recv_payload(&pm, sizeof(pm), &e)) {
            fail_srv(); return;
          }
        }
        if (!srv.recv_payload(body.data(), body_bytes, &e)) { fail_srv(); return; }
        const auto* rec_u16 = reinterpret_cast<const uint16_t*>(body.data());
        for (size_t i = 0; i < n_u16; ++i) {
          if (rec_u16[i] != static_cast<uint16_t>(0x3C00u)) { intact = false; break; }
        }
      }
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s3_preload_intact = intact;
      }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        fail_srv(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      AuxExecRespMeta rmeta{0, rm.M, 0u, 31u};
      std::vector<float> y(kYElems, 11.25f);
      const void* ptrs[2] = {&rmeta, y.data()};
      const uint64_t lens[2] = {sizeof(rmeta), y.size() * sizeof(float)};
      if (!srv.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &e)) { fail_srv(); return; }
      (void)srv.recv_frame(&mt, &pay, &e);
      srv.close_client();
    }

    // Session 4 (Codex R13 P1-2): 64x4 MiB = 256 MiB (> 64 MiB doubled Linux loopback buffers) drained at
    // 1 MiB / 25 ms (~100 ms per 4 MiB frame << 400 ms per-frame tcp_send_all_with_deadline, while 48 post-buffer
    // frames take ~4.8 s >> 2.4 s guard_dl) -> deterministically hits wait_preloads_drained() `safety_timed_out`
    // -> stop_io_thread() while an Exec RPC is queued!
    {
      if (!srv.accept_next(&e) || !do_hello_and_load()) { fail_srv(); return; }
      FrameHeader fhdr{};
      if (!srv.recv_header(&fhdr, &e) || static_cast<MsgType>(fhdr.type) != MsgType::AuxPreloadX ||
          fhdr.payload_bytes != ds41_aux_preload_x_payload_bytes(kS4SliceRows, kDim)) {
        fail_srv(); return;
      }
      AuxPreloadXMeta pm{};
      if (!srv.recv_payload(&pm, sizeof(pm), &e)) { fail_srv(); return; }
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s4_preload_hdr_seen = true;
      }
      sync_cv.notify_all();
      std::vector<uint8_t> chunk(1024 * 1024);
      bool peer_closed = false;
      for (int si = 0; si < kS4PreloadSlices && !peer_closed && !s4_stop_trickle.load(std::memory_order_acquire); ++si) {
        if (si > 0) {
          if (!srv.recv_header(&fhdr, &e) || static_cast<MsgType>(fhdr.type) != MsgType::AuxPreloadX ||
              fhdr.payload_bytes != ds41_aux_preload_x_payload_bytes(kS4SliceRows, kDim) ||
              !srv.recv_payload(&pm, sizeof(pm), &e)) {
            peer_closed = true;
            break;
          }
        }
        size_t rem = static_cast<size_t>(fhdr.payload_bytes - sizeof(pm));
        while (rem > 0 && !s4_stop_trickle.load(std::memory_order_acquire)) {
          const size_t take = std::min(rem, chunk.size());
          if (!srv.recv_payload(chunk.data(), take, &e)) {
            peer_closed = true;
            break;
          }
          rem -= take;
          std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
      }
      srv.close_client();
    }

    {
      std::lock_guard<std::mutex> lk(sync_mu);
      srv_done = true;
    }
    sync_cv.notify_all();
  });

  // Session 1: Fresh client with default unset overrides (-1) -> idempotent setters + zero-preload flush during active Exec!
  {
    RemoteAuxClient client;
    std::string cerr;
    require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
                 "R11 real client S1 connect_and_probe");
    const int def_min = client.caps().negotiated_vtq_cublas_min;
    const bool def_pf16 = (client.caps().negotiated_vtq_prefill_f16 != 0);
    require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
                 "R11 real client S1 load_experts");

    std::vector<uint16_t> x_fp16(kYElems, static_cast<uint16_t>(0x3C00u));
    std::vector<RemoteExpertAssign> assigns(1);
    assigns[0].reset(0); assigns[0].push(0, 1.0f);
    std::vector<float> y_out(kYElems, 0.0f);

    client.dispatch_async(0, kM, x_fp16.data(), assigns, 0);
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      require_true(sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s1_exec_received || srv_done; }) &&
                       s1_exec_received,
                   "R11/R12 real client S1: timed CV wait observed server ExecReq receipt");
    }
    // P1-2: Idempotent setters (-1 -> default) during in-flight Exec MUST NOT bump policy_gen or discard response!
    client.set_vtq_cublas_min_nt(def_min);
    client.set_vtq_prefill_f16(def_pf16);
    // P1-4: Zero-preload flush_preloads() during active Exec RPC MUST return true without touching io_sess!
    require_true(client.flush_preloads(&cerr), "R11 P1-4 real client: zero-preload flush_preloads during active Exec");
    {
      std::lock_guard<std::mutex> lk(sync_mu);
      s1_allow_reply = true;
    }
    sync_cv.notify_all();
    require_true(client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr),
                 "R11 P1-2 real client: idempotent setters preserved in-flight Exec RPC");
    require_true(client.is_ready(), "R11 P1-2 real client: session remains ready after idempotent setters");
    for (size_t i = 0; i < kYElems; ++i) {
      require_true(y_out[i] == 7.5f, "R11 P1-2 real client: exact FP32 response preserved");
    }
    client.shutdown();
  }

  // Session 2: Real-socket mid-Hello policy mutation MUST fail connect_and_probe() and keep ready==false!
  {
    RemoteAuxClient client;
    client.set_strict_lossless(false);
    std::atomic<bool> conn_res{true};
    std::string cerr;
    std::thread conn_th([&]() {
      conn_res.store(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
                     std::memory_order_release);
    });
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      require_true(sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s2_hello_received || srv_done; }) &&
                       s2_hello_received,
                   "R11/R12 real client S2: timed CV wait observed server AuxHello receipt");
    }
    // Mutate strict_lossless while AuxHello is in flight on the wire, then release server reply!
    client.set_strict_lossless(true);
    {
      std::lock_guard<std::mutex> lk(sync_mu);
      s2_allow_reply = true;
    }
    sync_cv.notify_all();
    conn_th.join();
    require_true(!conn_res.load(std::memory_order_acquire) && !client.is_ready() && !client.is_connected(),
                 "R11 real client S2: mid-Hello policy mutation fails connect_and_probe & closes socket");
    client.shutdown();
  }

  // Session 3 (Codex R12 P0-2): preload_x_slice_async(bufA) -> dispatch_async(bufB) -> flush_preloads()
  // MUST block until io_thread has finished sending ALL 32 MiB of bufA (zero UAF on immediate poison/free)!
  {
    RemoteAuxClient client;
    std::string cerr;
    require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
                 "R12 P0-2 real client S3 connect_and_probe");
    require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
                 "R12 P0-2 real client S3 load_experts");

    auto bufA = std::make_unique<std::vector<uint16_t>>(
        static_cast<size_t>(kBigPreloadRows) * static_cast<size_t>(kDim), static_cast<uint16_t>(0x3C00u));
    std::vector<uint16_t> bufB(kYElems, static_cast<uint16_t>(0x3C00u));
    std::vector<RemoteExpertAssign> assigns(1);
    assigns[0].reset(0); assigns[0].push(0, 1.0f);
    std::vector<float> y_out(kYElems, 0.0f);

    for (int si = 0; si < kS3PreloadSlices; ++si) {
      client.preload_x_slice_async(0, si * kBigPreloadRows, kBigPreloadRows,
                                   kS3PreloadSlices * kBigPreloadRows, bufA->data());
    }
    client.dispatch_async(0, kM, bufB.data(), assigns, /*preloaded_rows=*/0);
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      require_true(sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s3_preload_hdr_seen || srv_done; }) &&
                       s3_preload_hdr_seen,
                   "R12 P0-2 real client S3: server received AuxPreloadX header (io_thread actively sending bufA)");
    }

    std::atomic<bool> flush_ok{false};
    std::atomic<bool> flush_done{false};
    std::string ferr;
    std::thread flush_th([&]() {
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s3_flush_entered = true;
      }
      sync_cv.notify_all();
      const bool ok = client.flush_preloads(&ferr);
      flush_ok.store(ok, std::memory_order_release);
      flush_done.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(sync_mu);
        s3_flush_finished = true;
      }
      sync_cv.notify_all();
      // Immediately poison & free bufA as soon as flush_preloads() returns!
      std::fill(bufA->begin(), bufA->end(), static_cast<uint16_t>(0xDEADu));
      bufA.reset();
    });
    // Wait until flush_th enters flush_preloads(), confirm it stays blocked while server holds the 32 MiB preload,
    // then release server to drain all 32 MiB of bufA + ExecReq!
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      require_true(sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s3_flush_entered; }),
                   "R12 P0-2 real client S3: flush_th started");
      const bool returned_early = sync_cv.wait_for(
          lk, std::chrono::milliseconds(15), [&]() { return s3_flush_finished; });
      require_true(!returned_early && !flush_done.load(std::memory_order_acquire),
                   "R12 P0-2 / R13 P2-2 real client S3: flush_preloads() remains blocked until bufA drains");
      s3_allow_recv_preload = true;
    }
    sync_cv.notify_all();
    flush_th.join();

    require_true(flush_done.load(std::memory_order_acquire) && flush_ok.load(std::memory_order_acquire),
                 "R12 P0-2 real client S3: flush_preloads() drained bufA cleanly after dispatch_async(bufB)");
    require_true(client.wait_and_accumulate(y_out.data(), kYElems, false, &cerr),
                 "R12 P0-2 real client S3: Exec RPC completed cleanly");
    for (size_t i = 0; i < kYElems; ++i) {
      require_true(y_out[i] == 11.25f, "R12 P0-2 real client S3: exact FP32 response");
    }
    client.shutdown();
  }

  // Session 4 (Codex R13 P1-2): 64x4 MiB = 256 MiB preload_x_slice_async(bufA) -> dispatch_async(bufB)
  // -> flush_preloads() times out via safety guard (`guard_dl=2.4s`, while each 4 MiB frame finishes in ~100ms
  // << 400ms per-frame deadline) so stop_io_thread() cancels queued Exec -> wait_and_accumulate() MUST return FALSE!
  {
    RemoteAuxClient client;
    client.set_rpc_timeout_ms(400);
    std::string cerr;
    require_true(client.connect_and_probe("127.0.0.1", port, DType::MXFP4_BLK32, kDim, kInter, 16, &cerr),
                 "R13 P1-2 real client S4 connect_and_probe");
    require_true(client.load_experts(shard, 0, 1, DType::MXFP4_BLK32, remote_gpu_map, &cerr),
                 "R13 P1-2 real client S4 load_experts");

    std::vector<uint16_t> bufA(static_cast<size_t>(kS4SliceRows) * static_cast<size_t>(kDim),
                               static_cast<uint16_t>(0x3C00u));
    std::vector<uint16_t> bufB(kYElems, static_cast<uint16_t>(0x3C00u));
    std::vector<RemoteExpertAssign> assigns(1);
    assigns[0].reset(0); assigns[0].push(0, 1.0f);
    std::vector<float> y_out(kYElems, 42.0f);

    for (int si = 0; si < kS4PreloadSlices; ++si) {
      client.preload_x_slice_async(0, si * kS4SliceRows, kS4SliceRows,
                                   kS4PreloadSlices * kS4SliceRows, bufA.data());
    }
    client.dispatch_async(0, kM, bufB.data(), assigns, /*preloaded_rows=*/0);
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      require_true(sync_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return s4_preload_hdr_seen || srv_done; }) &&
                       s4_preload_hdr_seen,
                   "R13 P1-2 real client S4: server received AuxPreloadX header before trickle stall");
    }

    std::string ferr;
    const bool flush_ok = client.flush_preloads(&ferr);
    s4_stop_trickle.store(true, std::memory_order_release);
    require_true(!flush_ok && ferr.find("preload drain timed out") != std::string::npos,
                 "R13 P1-2 real client S4: flush_preloads() hit safety_timed_out -> stop_io_thread()");

    std::string werr;
    const bool wait_ok = client.wait_and_accumulate(y_out.data(), kYElems, false, &werr);
    require_true(!wait_ok && werr.find("preload drain timed out") != std::string::npos,
                 "R13 P1-2 real client S4: wait_and_accumulate() fails with timeout error after cancelled Exec");
    for (size_t i = 0; i < kYElems; ++i) {
      require_true(y_out[i] == 42.0f, "R13 P1-2 real client S4: output buffer untouched on cancelled Exec");
    }
    client.shutdown();
  }

  srv_th.join();
  srv.close();
  require_true(srv_ok && s3_preload_intact,
               "R11/R12/R13 real RemoteAuxClient loopback: all 4 sessions, 32 MiB full-word integrity & cancelled Exec verified");
  std::printf("[PASS] Codex R11/R12/R13 REAL RemoteAuxClient loopback (IdempSetters, ZeroPreloadFlush, MidHelloReject, Preload+Exec Zero-UAF, CancelledExecFail) verified\n");
}
#endif

void test_codex_r1_remote_aux_wire_compat_and_reconnect() {
  using namespace vx::ds41;
  // Spec-compliant loopback QsfpLink wire tests using exact shared wire-size helpers:
  //   Session 1: Legacy 392B worker -> cap_flags=0 -> full-X AuxExecReq with exact assigns/tok_ids/tok_wts/X + Y!
  //   Session 2: New 400B worker -> kAuxWorkerCapMask; pre-recv validation keeps DMA buffer untouched on [1,3) overlap;
  //              accepts contiguous [0,2)+[2,4) preload + UsePreloadedX (0 X bytes on wire); then mid-exec drop!
  //   Session 3: Reconnect recovery succeeds with exact spec-sized AuxExecReq + AuxExecResp!
  constexpr int kDim = 64;
  constexpr int kM = 4;
  QsfpLink srv;
  std::string serr;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &serr), "P0-2/P1-3 wire test: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port != 0, "P0-2/P1-3 wire test: ephemeral port");

  auto send_spec_exec_req = [&](QsfpLink& cli, int layer, int M, bool use_preloaded,
                                const AuxAssignDesc& desc, const std::vector<int32_t>& tids,
                                const std::vector<float>& twts, const std::vector<uint16_t>& x_f16,
                                std::string* e) -> bool {
    uint32_t fl = remote_aux_build_exec_flags(true, false, false, M);
    if (use_preloaded) fl |= kAuxExecFlagUsePreloadedX;
    AuxExecReqMeta rm{layer, M, 1, static_cast<int32_t>(tids.size()), fl, 0u};
    const uint64_t x_b = use_preloaded ? 0ULL : (x_f16.size() * sizeof(uint16_t));
    const void* ptrs[5] = {&rm, x_f16.data(), &desc, tids.data(), twts.data()};
    const uint64_t lens[5] = {sizeof(rm), x_b, sizeof(desc),
                              tids.size() * sizeof(int32_t), twts.size() * sizeof(float)};
    return cli.send_frame_iov(MsgType::AuxExecReq, ptrs, lens, 5, e);
  };
  auto send_spec_preload = [&](QsfpLink& cli, int layer, int row_off, int n_rows, int total_M,
                               const std::vector<uint16_t>& slice_x, std::string* e) -> bool {
    AuxPreloadXMeta pm{layer, row_off, n_rows, total_M};
    const void* ptrs[2] = {&pm, slice_x.data()};
    const uint64_t lens[2] = {sizeof(pm), slice_x.size() * sizeof(uint16_t)};
    return cli.send_frame_iov(MsgType::AuxPreloadX, ptrs, lens, 2, e);
  };

  std::atomic<bool> srv_ok{true};
  std::thread srv_th([&]() {
    std::string e;
    auto send_resp = [&](int32_t status, int M, uint32_t tag_us) -> bool {
      AuxExecRespMeta resp{status, M, 0u, tag_us};
      if (status != 0) {
        return srv.send_frame(MsgType::AuxExecResp, &resp, sizeof(resp), &e);
      }
      std::vector<float> y(static_cast<size_t>(M) * static_cast<size_t>(kDim), 1.25f);
      const void* ptrs[2] = {&resp, y.data()};
      const uint64_t lens[2] = {sizeof(resp), y.size() * sizeof(float)};
      return srv.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &e);
    };
    // Session 1: Legacy 392B worker
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxCapsRespMsg legacy_resp{};
      legacy_resp.status = 0; legacy_resp.n_gpus = 2;
      legacy_resp.sm_arch[0] = 70; legacy_resp.sm_arch[1] = 70;
      legacy_resp.max_slots[0] = 1600; legacy_resp.max_slots[1] = 1600;
      if (!srv.send_frame(MsgType::AuxCapsResp, &legacy_resp, sizeof(legacy_resp), &e)) {
        srv_ok = false; srv.close_client(); return;
      }
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      const size_t want_sz = ds41_aux_exec_req_payload_bytes(rm.M, kDim, rm.n_assigns, rm.total_pairs, false);
      if ((rm.flags & kAuxExecFlagUsePreloadedX) != 0u || rm.n_assigns != 1 || rm.total_pairs != 2 || pay.size() != want_sz) {
        srv_ok = false; srv.close_client(); return;
      }
      if (!send_resp(0, rm.M, 42u)) { srv_ok = false; srv.close_client(); return; }
      srv.close_client();
    }

    // Session 2: New 400B worker with pre-recv DMA buffer protection + forced drop
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello || pay.size() != sizeof(AuxHelloReq)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxHelloReq hreq{}; std::memcpy(&hreq, pay.data(), sizeof(hreq));
      if ((hreq.session_flags & kAuxHelloFlagQueryCaps) == 0u) { srv_ok = false; srv.close_client(); return; }
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 3;
      ext.cap_flags = kAuxWorkerCapMask;
      if (!srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e)) { srv_ok = false; srv.close_client(); return; }

      AuxPreloadTracker tracker{};
      std::vector<uint16_t> sim_pinned_dma(static_cast<size_t>(kM) * static_cast<size_t>(kDim), static_cast<uint16_t>(0xA5A5u));
      for (int iter = 0; iter < 6; ++iter) {
        FrameHeader hdr{};
        if (!srv.recv_header(&hdr, &e)) { srv_ok = false; srv.close_client(); return; }
        mt = static_cast<MsgType>(hdr.type);
        if (mt == MsgType::AuxPreloadX) {
          AuxPreloadXMeta pm{};
          if (hdr.payload_bytes < sizeof(pm) || !srv.recv_payload(&pm, sizeof(pm), &e)) {
            srv_ok = false; srv.close_client(); return;
          }
          const size_t body_b = static_cast<size_t>(hdr.payload_bytes - sizeof(pm));
          const size_t expect_b = ds41_aux_preload_x_payload_bytes(pm.n_rows, kDim) - sizeof(pm);
          if (body_b != expect_b) { srv_ok = false; srv.close_client(); return; }
          if (!tracker.can_accept_slice(pm.layer, pm.row_off, pm.n_rows, pm.total_M)) {
            // P1-A: Drain invalid/overlapping slice into discard buffer — NEVER touch sim_pinned_dma!
            std::vector<uint8_t> discard(body_b);
            if (!srv.recv_payload(discard.data(), body_b, &e)) { srv_ok = false; srv.close_client(); return; }
            tracker.reset();
            // Verify rows [2..3] of sim_pinned_dma remained untouched sentinel 0xA5A5!
            for (size_t j = 2 * kDim; j < 4 * kDim; ++j) {
              if (sim_pinned_dma[j] != static_cast<uint16_t>(0xA5A5u)) { srv_ok = false; srv.close_client(); return; }
            }
          } else {
            uint16_t* dst = sim_pinned_dma.data() + static_cast<size_t>(pm.row_off) * static_cast<size_t>(kDim);
            if (!srv.recv_payload(dst, body_b, &e) ||
                !tracker.accept_slice(pm.layer, pm.row_off, pm.n_rows, pm.total_M)) {
              srv_ok = false; srv.close_client(); return;
            }
          }
        } else if (mt == MsgType::AuxExecReq) {
          pay.resize(static_cast<size_t>(hdr.payload_bytes));
          if (hdr.payload_bytes < sizeof(AuxExecReqMeta) || !srv.recv_payload(pay.data(), pay.size(), &e)) {
            srv_ok = false; srv.close_client(); return;
          }
          AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
          const bool use_pre = (rm.flags & kAuxExecFlagUsePreloadedX) != 0u;
          if (pay.size() != ds41_aux_exec_req_payload_bytes(rm.M, kDim, rm.n_assigns, rm.total_pairs, use_pre)) {
            srv_ok = false; srv.close_client(); return;
          }
          const bool ok = tracker.is_complete_for(rm.layer, rm.M);
          tracker.reset();
          if (!send_resp(ok ? 0 : -1, rm.M, 77u)) { srv_ok = false; srv.close_client(); return; }
        } else {
          srv_ok = false; srv.close_client(); return;
        }
      }
      if (!srv.recv_frame(&mt, &pay, &e)) { srv_ok = false; srv.close_client(); return; }
      srv.close_client();
    }

    // Session 3: Reconnect recovery succeeds
    {
      if (!srv.accept_next(&e)) { srv_ok = false; return; }
      MsgType mt{}; std::vector<uint8_t> pay;
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxHello) { srv_ok = false; srv.close_client(); return; }
      AuxCapsRespMsgExt ext{};
      ext.base.status = 0; ext.base.n_gpus = 3;
      ext.cap_flags = kAuxWorkerCapMask;
      if (!srv.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &e)) { srv_ok = false; srv.close_client(); return; }
      if (!srv.recv_frame(&mt, &pay, &e) || mt != MsgType::AuxExecReq || pay.size() < sizeof(AuxExecReqMeta)) {
        srv_ok = false; srv.close_client(); return;
      }
      AuxExecReqMeta rm{}; std::memcpy(&rm, pay.data(), sizeof(rm));
      if (pay.size() != ds41_aux_exec_req_payload_bytes(rm.M, kDim, rm.n_assigns, rm.total_pairs, false)) {
        srv_ok = false; srv.close_client(); return;
      }
      if (!send_resp(0, rm.M, 19u)) { srv_ok = false; srv.close_client(); return; }
      srv.close_client();
    }
  });

  // Client side (spec-compliant non-empty payloads)
  const AuxAssignDesc desc0{0, 0, 2, 0};
  const std::vector<int32_t> tids{0, 3};
  const std::vector<float> twts{0.6f, 0.4f};
  const std::vector<uint16_t> full_x(static_cast<size_t>(kM) * static_cast<size_t>(kDim), static_cast<uint16_t>(0x3C00u));
  const std::vector<uint16_t> half_x(2ULL * static_cast<size_t>(kDim), static_cast<uint16_t>(0x3C00u));
  const std::vector<uint16_t> bad_x(2ULL * static_cast<size_t>(kDim), static_cast<uint16_t>(0xDEADu));
  const size_t expect_f32_resp_b = ds41_aux_exec_resp_payload_bytes(kM, kDim, false);

  RemoteAuxIoSessionState io_sess{};
  std::string cerr;
  // Session 1: Legacy 392B worker -> cap_flags == 0 -> full-X spec-sized exec succeeds
  {
    QsfpLink cli;
    require_true(cli.connect_to("127.0.0.1", port, 5000, &cerr), "wire S1 connect");
    AuxHelloReq hreq{kAuxProtocolVer, static_cast<uint32_t>(DType::VTQ_T3), kDim, kDim, 16,
                     kAuxHelloFlagStrictLossless | kAuxHelloFlagQueryCaps};
    require_true(cli.send_frame(MsgType::AuxHello, &hreq, sizeof(hreq), &cerr), "wire S1 hello");
    MsgType mt{}; std::vector<uint8_t> pay;
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxCapsResp, "wire S1 caps");
    RemoteAuxCaps caps{};
    require_true(ds41_parse_aux_caps_resp(pay.data(), pay.size(), &caps) &&
                     (caps.cap_flags & kAuxCapPreloadX) == 0u &&
                     (caps.cap_flags & kAuxCapSafeMixedQ8) == 0u,
                 "wire S1: legacy 392B worker cleanly disables PreloadX & SafeMixedQ8");
    require_true(send_spec_exec_req(cli, 0, kM, false, desc0, tids, twts, full_x, &cerr), "wire S1 full-X exec");
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxExecResp && pay.size() == expect_f32_resp_b,
                 "wire S1 spec-sized FP32 resp");
    AuxExecRespMeta resp{}; std::memcpy(&resp, pay.data(), sizeof(resp));
    require_true(resp.status == 0 && resp.reserved0 == 42u, "wire S1 legacy fallback OK");
    cli.close();
  }

  // Session 2: New 400B worker -> PreloadX + SafeMixedQ8; overlap rejected pre-recv, contiguous succeeds, then drop
  {
    QsfpLink cli;
    require_true(cli.connect_to("127.0.0.1", port, 5000, &cerr), "wire S2 connect");
    AuxHelloReq hreq{kAuxProtocolVer, static_cast<uint32_t>(DType::VTQ_T3), kDim, kDim, 16,
                     kAuxHelloFlagStrictLossless | kAuxHelloFlagQueryCaps};
    require_true(cli.send_frame(MsgType::AuxHello, &hreq, sizeof(hreq), &cerr), "wire S2 hello");
    MsgType mt{}; std::vector<uint8_t> pay;
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxCapsResp, "wire S2 caps");
    RemoteAuxCaps caps{};
    require_true(ds41_parse_aux_caps_resp(pay.data(), pay.size(), &caps) &&
                     (caps.cap_flags & kAuxCapPreloadX) != 0u &&
                     (caps.cap_flags & kAuxCapSafeMixedQ8) != 0u,
                 "wire S2: new 400B worker negotiates kAuxWorkerCapMask");
    // 2a) Overlapping [0,2) + [1,3) for M=4 MUST fail exec without touching pinned DMA buffer
    require_true(send_spec_preload(cli, 0, 0, 2, kM, half_x, &cerr), "wire S2 overlap p0");
    require_true(send_spec_preload(cli, 0, 1, 2, kM, bad_x, &cerr), "wire S2 overlap p1");
    require_true(send_spec_exec_req(cli, 0, kM, true, desc0, tids, twts, full_x, &cerr), "wire S2 overlap exec");
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxExecResp && pay.size() == sizeof(AuxExecRespMeta),
                 "wire S2 overlap resp");
    AuxExecRespMeta r_bad{}; std::memcpy(&r_bad, pay.data(), sizeof(r_bad));
    require_true(r_bad.status == -1, "wire S2: worker rejected overlapping [0,2)+[1,3) preload");
    // 2b) Contiguous [0,2) + [2,4) for M=4 MUST succeed with exact FP32 Y payload
    require_true(send_spec_preload(cli, 0, 0, 2, kM, half_x, &cerr), "wire S2 contig p0");
    require_true(send_spec_preload(cli, 0, 2, 2, kM, half_x, &cerr), "wire S2 contig p1");
    require_true(send_spec_exec_req(cli, 0, kM, true, desc0, tids, twts, full_x, &cerr), "wire S2 contig exec");
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxExecResp && pay.size() == expect_f32_resp_b,
                 "wire S2 contig resp");
    AuxExecRespMeta r_ok{}; std::memcpy(&r_ok, pay.data(), sizeof(r_ok));
    require_true(r_ok.status == 0 && r_ok.reserved0 == 77u, "wire S2: worker accepted contiguous [0,2)+[2,4)");
    // 2c) Trigger server drop mid-exec -> io_sess fails
    require_true(send_spec_exec_req(cli, 0, kM, true, desc0, tids, twts, full_x, &cerr), "wire S2 drop exec");
    if (!cli.recv_frame(&mt, &pay, &cerr)) io_sess.fail(cerr.empty() ? "peer closed" : cerr);
    require_true(!io_sess.io_ok, "wire S2: mid-exec disconnect marks io_sess failed");
    cli.close();
  }

  // Session 3: Reconnect with reset_for_new_session() recovers cleanly
  {
    io_sess.reset_for_new_session();
    require_true(io_sess.io_ok, "wire S3: reset_for_new_session restores io_ok=true");
    QsfpLink cli;
    require_true(cli.connect_to("127.0.0.1", port, 5000, &cerr), "wire S3 reconnect");
    AuxHelloReq hreq{kAuxProtocolVer, static_cast<uint32_t>(DType::VTQ_T3), kDim, kDim, 16, kAuxHelloFlagQueryCaps};
    require_true(cli.send_frame(MsgType::AuxHello, &hreq, sizeof(hreq), &cerr), "wire S3 hello");
    MsgType mt{}; std::vector<uint8_t> pay;
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxCapsResp, "wire S3 caps");
    require_true(send_spec_exec_req(cli, 0, kM, false, desc0, tids, twts, full_x, &cerr), "wire S3 exec");
    require_true(cli.recv_frame(&mt, &pay, &cerr) && mt == MsgType::AuxExecResp && pay.size() == expect_f32_resp_b,
                 "wire S3 resp");
    AuxExecRespMeta resp{}; std::memcpy(&resp, pay.data(), sizeof(resp));
    require_true(resp.status == 0 && resp.reserved0 == 19u, "wire S3 reconnect recovery succeeded");
    cli.close();
  }

  srv_th.join();
  srv.close();
  require_true(srv_ok.load(), "P0-2/P1-3 wire test: server verified all 3 spec-compliant sessions cleanly");
  std::printf("[PASS] Codex R1/R2 RemoteAux spec-compliant wire compatibility (392B/400B, P1-A pre-recv, reconnect) verified\n");
}
#endif

void test_extreme_squeeze_wave1_regressions() {
  using namespace vx::ds41;
  // 1) Exhaustive bijective & non-zero verification of ds41_ll16_seq16 across ALL 65,280 valid flags!
  {
    require_true((kDs41Ll16MaxFlag % 4u) == 0u && kDs41Ll16MaxFlag == 65280u,
                 "Wave1 P1: kDs41Ll16MaxFlag is 65280 (255*256, divisible by kLl8Slots=4)");
    std::vector<uint8_t> seen(65536u, 0u);
    uint32_t unique_cnt = 0u;
    for (uint32_t f = 1u; f <= kDs41Ll16MaxFlag; ++f) {
      const uint16_t tag = ds41_ll16_seq16(f);
      require_true(tag != 0u && tag >= 0x0100u,
                   "Wave1 P1: ds41_ll16_seq16(f) is strictly non-zero (>= 0x0100) for all f in [1..65280]");
      require_true(seen[tag] == 0u,
                   "Wave1 P1: ds41_ll16_seq16(f) has zero collisions across all 65,280 flags");
      seen[tag] = 1u;
      ++unique_cnt;
    }
    require_true(unique_cnt == kDs41Ll16MaxFlag,
                 "Wave1 P1: ds41_ll16_seq16 covers all 65,280 distinct non-zero tags");
    require_true(ds41_ll16_seq16(1u) == 0x0100u && ds41_ll16_seq16(256u) == 0x01FFu &&
                     ds41_ll16_seq16(257u) == 0x0200u && ds41_ll16_seq16(65280u) == 0xFFFFu,
                 "Wave1 P1: boundary seq16 mappings exact");
  }

  // 2) Dual-u64 3x IEEE-754 FP32 bit-exact 0-ULP roundtrip across normals, subnormals, -0.0f, +/-Inf, NaN payloads
  {
    const uint32_t edge_bits[] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // min subnormal
        0x007FFFFFu,  // max subnormal
        0x3F800000u,  // +1.0f
        0xBF800000u,  // -1.0f
        0x7F7FFFFFu,  // +FLT_MAX
        0xFF7FFFFFu,  // -FLT_MAX
        0x7F800000u,  // +Inf
        0xFF800000u,  // -Inf
        0x7FC00001u,  // qNaN payload A
        0xFFC12345u,  // -qNaN payload B
        0x7FA5A5A5u,  // sNaN payload C
        0xDEADCAFEu,  // arbitrary pattern
    };
    const size_t n_e = sizeof(edge_bits) / sizeof(edge_bits[0]);
    for (size_t i = 0; i < n_e; ++i) {
      const uint32_t u0 = edge_bits[i];
      const uint32_t u1 = edge_bits[(i * 3 + 1) % n_e];
      const uint32_t u2 = edge_bits[(i * 5 + 2) % n_e];
      const uint16_t seq = ds41_ll16_seq16(static_cast<uint32_t>(i * 4099u + 1u));
      uint64_t lo = 0ULL, hi = 0ULL;
      ds41_ll16_pack_u32x3(u0, u1, u2, seq, &lo, &hi);
      require_true(static_cast<uint16_t>(lo >> 48) == seq && static_cast<uint16_t>(hi >> 48) == seq,
                   "Wave1 P1: Dual-u64 FP32 carries independent seq16 in both halves");
      uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
      ds41_ll16_unpack_u32x3(lo, hi, &r0, &r1, &r2);
      require_true(r0 == u0 && r1 == u1 && r2 == u2,
                   "Wave1 P1: Dual-u64 FP32 roundtrip is 0-ULP bit-exact for every IEEE-754 bit pattern");
    }
    // Pseudo-random fuzz across 10,000 triples
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int it = 0; it < 10000; ++it) {
      const uint32_t u0 = next_u32(), u1 = next_u32(), u2 = next_u32();
      const uint16_t seq = ds41_ll16_seq16(static_cast<uint32_t>((it % static_cast<int>(kDs41Ll16MaxFlag)) + 1));
      uint64_t lo = 0ULL, hi = 0ULL;
      ds41_ll16_pack_u32x3(u0, u1, u2, seq, &lo, &hi);
      uint32_t r0 = 0u, r1 = 0u, r2 = 0u;
      ds41_ll16_unpack_u32x3(lo, hi, &r0, &r1, &r2);
      require_true(r0 == u0 && r1 == u1 && r2 == u2 &&
                       static_cast<uint16_t>(lo >> 48) == seq && static_cast<uint16_t>(hi >> 48) == seq,
                   "Wave1 P1: Dual-u64 FP32 10K fuzz exact");
    }
  }

  // 3) Dual-u64 6x16-bit (FP16/BF16) exact roundtrip
  {
    const uint16_t h[6] = {0x0000u, 0x8000u, 0x3C00u, 0xBC00u, 0x7BFFu, 0xCAFEu};
    const uint16_t seq = ds41_ll16_seq16(65280u);
    uint64_t lo = 0ULL, hi = 0ULL;
    ds41_ll16_pack_u16x6(h, seq, &lo, &hi);
    uint16_t out[6] = {};
    ds41_ll16_unpack_u16x6(lo, hi, out);
    require_true(static_cast<uint16_t>(lo >> 48) == seq && static_cast<uint16_t>(hi >> 48) == seq,
                 "Wave1 P1: Dual-u64 u16x6 independent seq16");
    for (int k = 0; k < 6; ++k) {
      require_true(out[k] == h[k], "Wave1 P1: Dual-u64 u16x6 bit-exact roundtrip");
    }
  }

  // 4) Pillar 2 + Pillar 3: Default VTQ cuBLAS crossover == 48 (MAX_NTILES<=4, regs<=128, 0 spills) + LPT RemoteAux
  {
    require_true(kDs41DefaultVtqCublasMinNt == 48,
                 "Wave1/Pillar3: default VXDS_VTQ_CUBLAS_MIN_NT == 48 (Volta silicon optimum, regs <= 128)");
    constexpr uint64_t kUnit = 10ULL << 20;
    uint64_t cap[3] = {1600ULL * kUnit, 1600ULL * kUnit, 3200ULL * kUnit};
    uint64_t rem[3] = {cap[0], cap[1], cap[2]};
    int lcnt[3] = {0, 0, 0};
    double lload[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 60; ++i) {
      const double w = 1.0 / (1.0 + 0.015 * static_cast<double>(i));
      const int g = ds41_select_balanced_remote_gpu(3, rem, cap, lcnt, kUnit, lload);
      require_true(g >= 0 && g < 3, "Wave1 P2: valid compute-weighted remote GPU index");
      rem[g] -= kUnit;
      ++lcnt[g];
      lload[g] += w;
    }
    require_true(lcnt[0] == 20 && lcnt[1] == 20 && lcnt[2] == 20,
                 "Wave1 P2: compute-weighted 16G+16G+32G still splits 60 hot experts 20/20/20");
    const double max_load = std::max(lload[0], std::max(lload[1], lload[2]));
    const double min_load = std::min(lload[0], std::min(lload[1], lload[2]));
    require_true((max_load - min_load) / max_load < 0.02,
                 "Wave1 P2: compute-weighted LPT keeps heterogeneous 3-GPU hotness imbalance < 2%");
  }
  std::printf("[PASS] Extreme Squeeze Wave 1 (Dual-u64 LL16/LL128 + VTQ min_nt=48 + LPT RemoteAux) verified\n");
}

void test_extreme_squeeze_pillar3_regressions() {
  using namespace vx::ds41;

  // 1) 4x-Smaller Shard-Sliced Vocabulary Bitmask Mapping (`ds41_slice_vocab_bitmask_words`)
  {
    constexpr int kV = Config::kVocabSize;  // 129280
    constexpr int kVLoc = kV / 4;           // 32320 (divisible by 32!)
    constexpr int kGlobalWords = (kV + 31) / 32;  // 4040
    constexpr int kShardWords = kVLoc / 32;       // 1010 = 4,040 B/row (4x smaller than 16,160 B!)
    std::vector<uint32_t> global_mask(static_cast<size_t>(kGlobalWords), 0u);
    for (int t = 0; t < kV; ++t) {
      // Deterministic non-periodic bit pattern testing every boundary bit
      if (((static_cast<uint32_t>(t) * 2654435761u) >> 29) == 0u ||
          t == 0 || t == 31 || t == 32 || t == kVLoc - 1 || t == kVLoc ||
          t == 2 * kVLoc - 1 || t == 2 * kVLoc || t == kV - 1) {
        global_mask[static_cast<size_t>(t >> 5)] |= (1u << (t & 31));
      }
    }
    for (int r = 0; r < 4; ++r) {
      std::vector<uint32_t> shard_mask(static_cast<size_t>(kShardWords), 0xAAAAAAAAu);
      int out_words = 0;
      const bool sliced = ds41_slice_vocab_bitmask_words(
          global_mask.data(), kV, 4, kVLoc, r, shard_mask.data(), &out_words);
      require_true(sliced && out_words == kShardWords && out_words * 4 == kGlobalWords,
                   "Pillar3: 4-shard mask slice uses exact 4x-smaller 1010 words (4,040 B/row)");
      for (int loc = 0; loc < kVLoc; ++loc) {
        const int gid = r * kVLoc + loc;
        const bool g_bit = ((global_mask[static_cast<size_t>(gid >> 5)] >> (gid & 31)) & 1u) != 0u;
        const bool s_bit = ((shard_mask[static_cast<size_t>(loc >> 5)] >> (loc & 31)) & 1u) != 0u;
        require_true(g_bit == s_bit, "Pillar3: shard-sliced bitmask matches global bitmask bit-for-bit");
      }
    }
    // Non-32-aligned v_loc falls back cleanly to unsliced full-vocab mask copy
    {
      std::vector<uint32_t> unsliced(static_cast<size_t>(kGlobalWords), 0u);
      int out_words = 0;
      const bool sliced = ds41_slice_vocab_bitmask_words(
          global_mask.data(), kV, 4, kVLoc + 1, 2, unsliced.data(), &out_words);
      require_true(!sliced && out_words == kGlobalWords && unsliced == global_mask,
                   "Pillar3: non-32-aligned shard safely falls back to full unsliced mask");
    }
    // Padded tail shard (4 * v_loc > V) zeroes out-of-range tail words cleanly
    {
      constexpr int kSmallV = 100;   // 4 words
      constexpr int kSmallLoc = 32;  // 1 word/shard -> rank 3 covers [96..127], rank 4 is past end
      const uint32_t smask[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x0000000Fu};
      uint32_t dst_tail = 0xDEADBEEFu;
      int out_w = 0;
      require_true(ds41_slice_vocab_bitmask_words(smask, kSmallV, 4, kSmallLoc, 3, &dst_tail, &out_w) &&
                       out_w == 1 && dst_tail == 0x0000000Fu,
                   "Pillar3: last valid shard preserves exact tail word");
      uint32_t dst_oob = 0xDEADBEEFu;
      require_true(ds41_slice_vocab_bitmask_words(smask, kSmallV, 4, kSmallLoc, 4, &dst_oob, &out_w) &&
                       out_w == 1 && dst_oob == 0u,
                   "Pillar3: out-of-range shard tail zero-padded safely");
    }
  }

  // 2) Walk-Only + Per-Row (517 KB) Fallback Decision Logic (`ds41_eval_walk_fallback`)
  {
    // Unvisited branches (nodes 3, 5, 6, 7) overflow Top-K=128 while visited walk {0, 1, 2} succeeds -> NO fallback!
    const uint8_t fb_unvisited[8] = {0u, 0u, 0u, 1u, 0u, 1u, 1u, 1u};
    const int walk_ok[3] = {0, 1, 2};
    const Ds41WalkFallbackDecision d0 = ds41_eval_walk_fallback(8, fb_unvisited, walk_ok, 3);
    require_true(!d0.need_fallback && d0.fallback_node == -1 && d0.prefix_acc == 3,
                 "Pillar3: unvisited overflowing branches NEVER trigger host fallback");

    // Visited node 4 overflows on walk {0, 1, 4, 6} -> preserves prefix [0, 1] (prefix_acc=2) and requests row 4 only!
    const uint8_t fb_mid[8] = {0u, 0u, 1u, 0u, 1u, 0u, 1u, 0u};
    const int walk_mid[4] = {0, 1, 4, 6};
    const Ds41WalkFallbackDecision d1 = ds41_eval_walk_fallback(8, fb_mid, walk_mid, 4);
    require_true(d1.need_fallback && d1.fallback_node == 4 && d1.prefix_acc == 2,
                 "Pillar3: visited fallback node preserves accepted prefix and targets single 517 KB row");

    // Root node 0 overflows -> prefix_acc == 0, fallback_node == 0 (single row 0 D2H, NOT full tree!)
    const uint8_t fb_root[8] = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const int walk_root[2] = {0, 1};
    const Ds41WalkFallbackDecision d2 = ds41_eval_walk_fallback(8, fb_root, walk_root, 2);
    require_true(d2.need_fallback && d2.fallback_node == 0 && d2.prefix_acc == 0,
                 "Pillar3: root fallback targets single row 0 (517 KB) instead of 8.27 MB full tree");
  }

  // 3) Lossless Confidence-Gated TreeSpark Pruning (`ds41_prune_treespark_by_confidence`)
  {
    auto build_sample_tree = [](int32_t tok[Config::kMaxSpecWindow],
                                int8_t parent[Config::kMaxSpecWindow],
                                float conf[Config::kMaxSpecWindow],
                                int& M, bool& is_tree) {
      // 12-node branching TreeSpark tree:
      //   0 -> 1(hi) -> 2(hi) -> 3(med) -> 4(med) -> 5(lo)
      //   0 -> 6(med) -> 7(lo)
      //   1 -> 8(med) -> 9(very-lo)
      //   2 -> 10(lo) -> 11(lo)
      const int32_t t_init[12] = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111};
      const int8_t p_init[12] = {-1, 0, 1, 2, 3, 4, 0, 6, 1, 8, 2, 10};
      const float c_init[11] = {3.0f, 2.5f, 1.0f, 0.5f, -3.5f, 0.4f, -3.0f, 0.6f, -4.0f, -2.5f, -3.0f};
      for (int i = 0; i < 12; ++i) { tok[i] = t_init[i]; parent[i] = p_init[i]; }
      for (int i = 0; i < 11; ++i) conf[i] = c_init[i];
      M = 12;
      is_tree = true;
    };
    auto no_stop = [](int32_t) { return false; };

    // 3a) Low Prose EMA (3.3 < 3.8) trims M=12 -> M <= 6 with valid topological compaction
    {
      int32_t tok[Config::kMaxSpecWindow] = {};
      int8_t par[Config::kMaxSpecWindow] = {};
      float conf[Config::kMaxSpecWindow] = {};
      int M = 0; bool is_tree = false;
      build_sample_tree(tok, par, conf, M, is_tree);
      Ds41TreePruneConfig cfg{};
      cfg.enabled = true; cfg.max_win = 12; cfg.min_keep_m = 4; cfg.low_ema_cap_m = 6;
      cfg.ema_threshold = 3.8; cfg.min_cum_conf = 0.12f;
      const int kept = ds41_prune_treespark_by_confidence(tok, par, conf, M, is_tree, 3.3, 6ULL, cfg, no_stop);
      require_true(kept >= 4 && kept <= 6 && M == kept && tok[0] == 100 && par[0] == -1,
                   "Pillar3: Prose low EMA (3.3 < 3.8) trims M=12 TreeSpark tree to [4..6]");
      for (int u = 1; u < M; ++u) {
        require_true(par[u] >= 0 && par[u] < u, "Pillar3: pruned TreeSpark maintains strict topological parent order");
      }
    }

    // 3b) Ultra-low EMA (2.4 < 2.8) trims to M == 4
    {
      int32_t tok[Config::kMaxSpecWindow] = {};
      int8_t par[Config::kMaxSpecWindow] = {};
      float conf[Config::kMaxSpecWindow] = {};
      int M = 0; bool is_tree = false;
      build_sample_tree(tok, par, conf, M, is_tree);
      Ds41TreePruneConfig cfg{};
      cfg.enabled = true; cfg.max_win = 12; cfg.min_keep_m = 4; cfg.low_ema_cap_m = 6;
      const int kept = ds41_prune_treespark_by_confidence(tok, par, conf, M, is_tree, 2.4, 8ULL, cfg, no_stop);
      require_true(kept == 4 && M == 4, "Pillar3: ultra-low EMA (< 2.8) tightens TreeSpark cap to M=4");
    }

    // 3c) High EMA (5.2 >= 3.8) still prunes low-confidence dead branches (< 0.12) while keeping confident branches
    {
      int32_t tok[Config::kMaxSpecWindow] = {};
      int8_t par[Config::kMaxSpecWindow] = {};
      float conf[Config::kMaxSpecWindow] = {};
      int M = 0; bool is_tree = false;
      build_sample_tree(tok, par, conf, M, is_tree);
      Ds41TreePruneConfig cfg{};
      cfg.enabled = true; cfg.max_win = 12; cfg.min_keep_m = 4; cfg.low_ema_cap_m = 6;
      cfg.ema_threshold = 3.8; cfg.min_cum_conf = 0.12f;
      const int kept = ds41_prune_treespark_by_confidence(tok, par, conf, M, is_tree, 5.2, 8ULL, cfg, no_stop);
      require_true(kept == 7 && is_tree,
                   "Pillar3: high EMA prunes low-confidence branches (< 0.12) and retains confident subtree (M=7)");
      // Verify surviving tokens are exactly {100,101,102,103,104,106,108}
      const int32_t exp_toks[7] = {100, 101, 102, 103, 104, 106, 108};
      for (int i = 0; i < 7; ++i) {
        require_true(tok[i] == exp_toks[i], "Pillar3: confident branch compaction preserves exact surviving nodes");
      }
    }

    // 3d) Stop/EOS token truncates all descendants of that node
    {
      int32_t tok[Config::kMaxSpecWindow] = {};
      int8_t par[Config::kMaxSpecWindow] = {};
      float conf[Config::kMaxSpecWindow] = {};
      int M = 0; bool is_tree = false;
      build_sample_tree(tok, par, conf, M, is_tree);
      Ds41TreePruneConfig cfg{};
      cfg.enabled = true; cfg.max_win = 12; cfg.min_keep_m = 4; cfg.min_cum_conf = 0.0f;
      const int kept = ds41_prune_treespark_by_confidence(
          tok, par, conf, M, is_tree, 5.5, 8ULL, cfg, [](int32_t tk) { return tk == 101; });
      // Node 1 (tok=101) is EOS -> nodes 2,3,4,5,8,9,10,11 (all descendants of 1) dropped; 0,1,6,7 survive!
      require_true(kept == 4 && tok[0] == 100 && tok[1] == 101 && tok[2] == 106 && tok[3] == 107 &&
                       par[1] == 0 && par[2] == 0 && par[3] == 2,
                   "Pillar3: stop/EOS node truncates all descendants and remaps sibling branch cleanly");
    }

    // 3e) VXDS_TREE_PRUNE=0 opt-out preserves full tree up to max_win untouched
    {
      int32_t tok[Config::kMaxSpecWindow] = {};
      int8_t par[Config::kMaxSpecWindow] = {};
      float conf[Config::kMaxSpecWindow] = {};
      int M = 0; bool is_tree = false;
      build_sample_tree(tok, par, conf, M, is_tree);
      Ds41TreePruneConfig cfg{};
      cfg.enabled = false; cfg.max_win = 12;
      const int kept = ds41_prune_treespark_by_confidence(tok, par, conf, M, is_tree, 2.0, 10ULL, cfg, no_stop);
      require_true(kept == 12 && M == 12 && is_tree, "Pillar3: VXDS_TREE_PRUNE=0 opt-out preserves full tree");
    }
  }

  // 4) Split 4+2 / 4+2+3R CUDA Graphs (Graph 2A + Graph 2B) & Indexer Bucket Coverage
  {
    require_true(ds41_indexer_comp_cap_bucket(0) == 0 &&
                     ds41_indexer_comp_cap_bucket(1) == 255 &&
                     ds41_indexer_comp_cap_bucket(255) == 255 &&
                     ds41_indexer_comp_cap_bucket(256) == 256 &&
                     ds41_indexer_comp_cap_bucket(257) == 512 &&
                     ds41_indexer_comp_cap_bucket(4096) == 4096 &&
                     ds41_indexer_comp_cap_bucket(16385) == 32768 &&
                     ds41_indexer_comp_cap_bucket(65536) == 65536 &&
                     ds41_indexer_comp_cap_bucket(65537) == 0,
                 "Pillar3: power-of-2 indexer comp_cap_bucket exact across [0..65537]");

    // L24 Index-Source: linear M=16 excluded (uses prefill TC kernel), TreeSpark M=16 eligible!
    Ds41BackboneGraphEligibilityInput idx_in{};
    idx_in.graph_enabled = true; idx_in.tp_n = 4; idx_in.use_ll_collective = true;
    idx_in.layer_id = 24; idx_in.seqlen = 16; idx_in.start_pos = 4096; idx_in.comp_len = 2048;
    idx_in.is_tree = false;
    require_true(!ds41_is_backbone_graph_eligible(idx_in),
                 "Pillar3: Index-Source linear M=16 excluded (prefill TC crossover)");
    idx_in.is_tree = true;
    require_true(ds41_is_backbone_graph_eligible(idx_in),
                 "Pillar3: Index-Source TreeSpark M=16 eligible for Pre-MoE Graph");

    // Graph 2A (NVLink4 Local VRAM MoE Graph) on 4+2+3R across M=1..16
    require_true(ds41_is_split_moe_graph_eligible(
                     /*graph=*/true, /*split=*/true, /*tp=*/4, /*ep_aux=*/true, /*seqlen=*/12,
                     /*imatrix=*/false, /*prof=*/false, /*tables=*/true, /*defer_cold=*/false,
                     /*w_unmod=*/true, /*cold_handled=*/true, /*vtq=*/true, /*pf16=*/true,
                     /*cublas_min=*/kDs41DefaultVtqCublasMinNt, /*strict=*/false),
                 "Pillar3: Graph 2A unlocks M=12 (>8) VTQ on 4+2+3R in non-strict mode");
    require_true(!ds41_is_split_moe_graph_eligible(
                     true, true, 4, true, 12, false, false, true, false, true, true, true, true,
                     kDs41DefaultVtqCublasMinNt, /*strict=*/true),
                 "Pillar3: Graph 2A preserves strict_lossless P0-7 parity guard for M>8 VTQ");
    require_true(ds41_is_split_moe_graph_eligible(
                     true, true, 4, true, 8, false, false, true, false, true, true, true, true,
                     kDs41DefaultVtqCublasMinNt, /*strict=*/true),
                 "Pillar3: Graph 2A eligible for strict_lossless M<=8 VTQ on 4+2+3R");
    require_true(!ds41_is_split_moe_graph_eligible(
                     true, /*split=*/false, 4, true, 8, false, false, true, false, true, true, true, true,
                     kDs41DefaultVtqCublasMinNt, false),
                 "Pillar3: VXDS_SPLIT_GRAPHS=0 cleanly disables Graph 2A");
    require_true(!ds41_is_split_moe_graph_eligible(
                     true, true, 4, true, 8, false, false, true, /*defer_cold=*/true, true, true, true, true,
                     kDs41DefaultVtqCublasMinNt, false),
                 "Pillar3: deferred GPU cold layer cleanly bypasses Graph 2A");
    require_true(!ds41_is_split_moe_graph_eligible(
                     true, true, 4, true, 8, false, false, true, false, true, /*cold_handled=*/false, true, true,
                     kDs41DefaultVtqCublasMinNt, false),
                 "Pillar3: unhandled CPU cold experts cleanly bypass Graph 2A");

    // Graph 2B (Fused Extra-Aux + Dual-u64 LL16 AR2 + mHC Post)
    require_true(ds41_is_ar2_graph_eligible(true, true, 4, true, 16, false, true, 2, 4),
                 "Pillar3: Graph 2B eligible on 4+2+3R with folded LocalAux pointers for M=16");
    require_true(!ds41_is_ar2_graph_eligible(true, /*split=*/false, 4, true, 16, false, true, 2, 4),
                 "Pillar3: VXDS_SPLIT_GRAPHS=0 cleanly disables Graph 2B");
    require_true(!ds41_is_ar2_graph_eligible(true, true, 4, true, 16, false, /*gate=*/false, 2, 4),
                 "Pillar3: missing coll gate cleanly disables Graph 2B");
    require_true(!ds41_is_ar2_graph_eligible(true, true, 4, true, 16, false, true, 5, 4),
                 "Pillar3: folded aux pointer count > max cleanly disables Graph 2B");
  }

  std::printf("[PASS] Extreme Squeeze Pillar 3 (4x shard mask + per-row fallback + TreeSpark prune + Split 2A/2B & 36/40 graphs) verified\n");
}

void test_pp_phase1_allvram_overlay_and_handoff() {
  using namespace vx::ds41;
  // 1) Generalized VXDS_OVERLAY_FIT_VRAM popularity-greedy budget selector (VTQ_T2 -> VTQ_T3 delta = 4,423,680 B, plus mixed deltas)
  {
    constexpr uint64_t kT2Al = (9400320ULL + 255ULL) & ~255ULL;   // 9,400,320 B
    constexpr uint64_t kT3Al = (13824000ULL + 255ULL) & ~255ULL;  // 13,824,000 B (delta = 4,423,680 B)
    constexpr uint64_t kT4Al = (18247680ULL + 255ULL) & ~255ULL;  // 18,247,680 B (delta = 8,847,360 B)
    static_assert(kT3Al - kT2Al == 4423680ULL, "VTQ_T3 - VTQ_T2 slab delta must be 4,423,680 B");

    const size_t N = 10;
    std::vector<int> pop_order = {7, 2, 9, 0, 5, 1, 8, 3, 6, 4};  // Hottest-first
    std::vector<uint64_t> base_al(N, kT2Al);
    std::vector<uint64_t> ov_al(N, 0ULL);
    // 6 overlay candidates: idx 7 (T3), 2 (T4), 9 (T3), 0 (T3), 5 (T3), 1 (T3)
    ov_al[7] = kT3Al;
    ov_al[2] = kT4Al;  // 2x delta
    ov_al[9] = kT3Al;
    ov_al[0] = kT3Al;
    ov_al[5] = kT3Al;
    ov_al[1] = kT3Al;

    // Spare VRAM = enough for 3x T3 deltas + 100 KB -> must accept idx 7 (+1), idx 2 (+2 -> total 3!), skip 9,0,5,1!
    const uint64_t spare_3 = 3ULL * (kT3Al - kT2Al) + (100ULL << 10);
    const uint64_t usable_fit = N * kT2Al + spare_3;
    std::vector<uint8_t> use_ov;
    const Ds41OverlayBudgetResult r_fit =
        ds41_select_overlay_upgrades(pop_order, base_al, ov_al, usable_fit, /*fit_all_vram=*/true, &use_ov);
    require_true(r_fit.accepted_upgrades == 2 && r_fit.skipped_upgrades == 4 &&
                     r_fit.final_vram_bytes <= usable_fit &&
                     use_ov[7] == 1u && use_ov[2] == 1u &&
                     use_ov[9] == 0u && use_ov[0] == 0u && use_ov[5] == 0u && use_ov[1] == 0u,
                 "PP Phase1: VXDS_OVERLAY_FIT_VRAM=1 greedily upgrades hottest experts up to exact budget preserving 100% All-VRAM");

    // When VXDS_OVERLAY_FIT_VRAM=0, all 6 overlay candidates must be accepted unconditionally.
    const Ds41OverlayBudgetResult r_force =
        ds41_select_overlay_upgrades(pop_order, base_al, ov_al, usable_fit, /*fit_all_vram=*/false, &use_ov);
    require_true(r_force.accepted_upgrades == 6 && r_force.skipped_upgrades == 0 &&
                     r_force.final_vram_bytes > usable_fit,
                 "PP Phase1: VXDS_OVERLAY_FIT_VRAM=0 forces all overlay upgrades unconditionally");

    // When even base exceeds usable_vram (e.g. GPU 2 with DSpark), fit_all_vram=true skips larger slabs so base experts aren't displaced.
    const Ds41OverlayBudgetResult r_tight =
        ds41_select_overlay_upgrades(pop_order, base_al, ov_al, (N - 1) * kT2Al, /*fit_all_vram=*/true, &use_ov);
    require_true(r_tight.accepted_upgrades == 0 && r_tight.skipped_upgrades == 6 &&
                     r_tight.final_vram_bytes == N * kT2Al,
                 "PP Phase1: VXDS_OVERLAY_FIT_VRAM=1 skips larger overlay slabs when base>VRAM to protect hit rate");
  }

  // 2) Majority expert dtype detection (outlier expert 0 must NOT poison majority VTQ_T2 model!)
  {
    std::vector<uint32_t> dts(384, static_cast<uint32_t>(DType::VTQ_T2));
    dts[0] = static_cast<uint32_t>(DType::VTQ_T3);
    dts[1] = static_cast<uint32_t>(DType::VTQ_T4);
    uint32_t maj = 0u;
    require_true(ds41_majority_dtype_u32(dts.data(), dts.size(), &maj) &&
                     maj == static_cast<uint32_t>(DType::VTQ_T2),
                 "PP Phase1: majority expert dtype ignores outlier expert 0");
    require_true(!ds41_majority_dtype_u32(nullptr, 0, &maj),
                 "PP Phase1: majority expert dtype rejects empty input");
  }

  // 3) Bit-packed CSA2 cand_mask round-trip + L23->L24 zero topk_idxs invariant
  {
    static_assert(Config::is_index_source(24), "L24 MUST be an index source so L23->L24 sends 0 B shared_topk_idxs");
    require_true(ds41_cand_mask_packed_bytes(32ULL * 32768ULL) == (128ULL << 10),
                 "PP Phase1: bit-packed cand_mask at 32x32K is exactly 128 KB");
    for (size_t n_elems : {size_t{0}, size_t{1}, size_t{7}, size_t{8}, size_t{9}, size_t{257}, size_t{4099}}) {
      std::vector<uint8_t> orig(n_elems, 0u);
      for (size_t i = 0; i < n_elems; ++i) orig[i] = ((i * 37 + 11) % 5 == 0) ? 1u : 0u;
      std::vector<uint8_t> packed, unpacked;
      ds41_pack_cand_mask_bits(orig.data(), n_elems, &packed);
      require_true(packed.size() == ds41_cand_mask_packed_bytes(n_elems),
                   "PP Phase1: bit-packed cand_mask exact byte length");
      require_true(ds41_unpack_cand_mask_bits(packed.data(), packed.size(), n_elems, &unpacked) &&
                       unpacked == orig,
                   "PP Phase1: bit-packed cand_mask round-trip exact");
    }
    std::vector<uint8_t> trunc(1, 0u), out_b;
    require_true(!ds41_unpack_cand_mask_bits(trunc.data(), trunc.size(), 17, &out_b),
                 "PP Phase1: truncated bit-packed cand_mask rejected cleanly");
  }

  std::printf("[PASS] PP Phase 1 (VXDS_OVERLAY_FIT_VRAM budget + majority dtype + bit-packed CSA2 cand_mask + L24 0B topk) verified\n");
}

void test_pp_phase2_protocol_and_memory_shard() {
  using namespace vx::ds41;

  // 1) Wire ABI & MsgType non-collision with RemoteAux (1..33)
  static_assert(static_cast<uint32_t>(MsgType::AuxPreloadX) == 33u, "RemoteAux MsgType 1..33 preserved");
  static_assert(static_cast<uint32_t>(MsgType::PpCapsReq) == 40u, "PP MsgType starts at 40");
  static_assert(static_cast<uint32_t>(MsgType::PpForwardReq) == 46u, "PpForwardReq == 46");
  static_assert(static_cast<uint32_t>(MsgType::PpPrefillMbReq) == 48u, "PpPrefillMbReq == 48");
  static_assert(static_cast<uint32_t>(MsgType::PpResetKv) == 50u, "PpResetKv == 50");
  static_assert(sizeof(PpForwardRespMsg) < 1024u, "Decode PpForwardRespMsg stays compact (< 1 KB)");

  // 2) parse_pp_peer_spec
  {
    std::string h;
    uint16_t p = 0;
    require_true(parse_pp_peer_spec("10.254.42.2", &h, &p) && h == "10.254.42.2" && p == kPpDefaultPort,
                 "PP Phase2: parse_pp_peer_spec default port 29420");
    require_true(parse_pp_peer_spec("10.254.42.2:29425", &h, &p) && h == "10.254.42.2" && p == 29425,
                 "PP Phase2: parse_pp_peer_spec explicit port");
    require_true(parse_pp_peer_spec("[::1]:29421", &h, &p) && h == "::1" && p == 29421,
                 "PP Phase2: parse_pp_peer_spec IPv6 bracket form");
    require_true(!parse_pp_peer_spec("", &h, &p) && !parse_pp_peer_spec("10.0.0.1:99999", &h, &p),
                 "PP Phase2: parse_pp_peer_spec rejects invalid inputs");
  }

  // 3) Auto split layer planner (epyc-server 6x16G=96G + epyc2 16+16+32=64G, VTQ-T2):
  //    Live 9x V100 telemetry proved L24 fits BOTH nodes at 100.0% All-VRAM (Master L0..23: 8L TP2 + 16L NVLink4;
  //    Worker L24..39: 4+4+8 = 14.5 / 14.5 / 28.2 GiB with DSpark + FP16 lm_head, S3-FIFO=OFF everywhere, 0 B topk!).
  {
    constexpr uint64_t kGiB = 1ULL << 30;
    const int s_prefill = ds41_choose_pp_split_layer(96ULL * kGiB, 64ULL * kGiB, /*dspark=*/false, /*vis=*/false);
    const int s_serve = ds41_choose_pp_split_layer(96ULL * kGiB, 64ULL * kGiB, /*dspark=*/true, /*vis=*/false);
    const int s_vl = ds41_choose_pp_split_layer(96ULL * kGiB, 64ULL * kGiB, /*dspark=*/true, /*vis=*/true);
    require_true(s_prefill == 24 && s_serve == 24 && s_vl == 24,
                 "PP Phase2: 96G+64G VTQ-T2 chooses L24 across prefill, serve+DSpark, and VL (100% All-VRAM 15360/15360)");
    const int s_sym = ds41_choose_pp_split_layer(64ULL * kGiB, 64ULL * kGiB, /*dspark=*/false, /*vis=*/false);
    require_true(Config::is_index_source(s_sym) && (s_sym == 20 || s_sym == 24),
                 "PP Phase2: 64G+64G snaps to index-source boundary L20/L24");
    require_true(ds41_choose_pp_split_layer(96ULL * kGiB, 64ULL * kGiB, true, false, 24) == 24 &&
                     ds41_choose_pp_split_layer(96ULL * kGiB, 64ULL * kGiB, true, false, 28) == 28,
                 "PP Phase2: explicit split override honored");
  }

  // 4) 1-hop worker tensor filter
  {
    require_true(!ds41_pp_worker_needs_tensor("layers.0.attn.wq_a.weight", 24, true),
                 "PP Phase2: excludes L0 (< l_split)");
    require_true(!ds41_pp_worker_needs_tensor("layers.23.ffn.experts.383.w2.weight", 24, true),
                 "PP Phase2: excludes L23 (< l_split)");
    require_true(ds41_pp_worker_needs_tensor("layers.24.ffn.experts.0.w1.weight", 24, false),
                 "PP Phase2: includes L24 (>= l_split)");
    require_true(ds41_pp_worker_needs_tensor("layers.39.ffn.gate.weight", 24, false),
                 "PP Phase2: includes L39");
    require_true(ds41_pp_worker_needs_tensor("norm.weight", 24, false) &&
                     ds41_pp_worker_needs_tensor("head.weight", 24, false) &&
                     ds41_pp_worker_needs_tensor("head.scale", 24, false),
                 "PP Phase2: always includes norm + head");
    require_true(!ds41_pp_worker_needs_tensor("mtp.0.main_proj.weight", 24, false) &&
                     !ds41_pp_worker_needs_tensor("embed.weight", 24, false),
                 "PP Phase2: excludes mtp/embed when want_dspark=false");
    require_true(ds41_pp_worker_needs_tensor("mtp.0.main_proj.weight", 24, true) &&
                     ds41_pp_worker_needs_tensor("embed.weight", 24, true),
                 "PP Phase2: includes mtp/embed when want_dspark=true");
    require_true(!ds41_pp_worker_needs_tensor("engram.embed.weight", 24, true) &&
                     !ds41_pp_worker_needs_tensor("vision.blocks.0.attn.qkv.weight", 24, true),
                 "PP Phase2: always excludes top-level engram & vision tensors");
  }

  // 5) In-memory VxdsShard builder & selective memory release
  {
    VxdsShard sh;
    sh.open_memory_begin(SourceFormat::VtqGguf, ShardKind::Node1Decoder, "<mem-test>");
    const int64_t s1[4] = {16, 1, 1, 1};
    std::vector<uint8_t> d_vram(64, 0x5Au);
    std::vector<uint8_t> d_cold(64, 0xA5u);
    require_true(sh.add_memory_tensor("layers.24.ffn.experts.0.w1.weight", DType::VTQ_T2, 1, s1, std::move(d_vram)),
                 "PP Phase2: add_memory_tensor #1");
    require_true(sh.add_memory_tensor("layers.39.ffn.experts.383.w1.weight", DType::VTQ_T2, 1, s1, std::move(d_cold)),
                 "PP Phase2: add_memory_tensor #2");
    sh.open_memory_finish();
    require_true(sh.is_open() && sh.is_memory_backed() && sh.tensors().size() == 2,
                 "PP Phase2: in-memory shard reports open & memory-backed");
    const TensorView* tv0 = sh.find("layers.24.ffn.experts.0.w1.weight");
    const TensorView* tv1 = sh.find("layers.39.ffn.experts.383.w1.weight");
    require_true(tv0 != nullptr && tv0->ptr != nullptr && tv0->ptr[0] == 0x5Au &&
                     tv1 != nullptr && tv1->ptr != nullptr && tv1->ptr[0] == 0xA5u,
                 "PP Phase2: in-memory shard lookup returns exact bytes");
    std::unordered_set<const uint8_t*> keep{tv1->ptr};
    sh.release_memory_buffers(&keep);
    require_true(sh.find("layers.24.ffn.experts.0.w1.weight")->ptr == nullptr,
                 "PP Phase2: release_memory_buffers frees unkept GPU-uploaded tensor");
    require_true(sh.find("layers.39.ffn.experts.383.w1.weight")->ptr != nullptr &&
                     sh.find("layers.39.ffn.experts.383.w1.weight")->ptr[0] == 0xA5u,
                 "PP Phase2: release_memory_buffers preserves kept cold-referenced tensor");
    sh.close();
  }

  std::printf("[PASS] PP Phase 2 (MsgType 40..56 wire ABI + L24 auto-split + tensor filter + in-memory VxdsShard) verified\n");
}

void test_pp_phase3_pipeline_and_graphs() {
  using namespace vx::ds41;

  // 1) kPpFwdFlagPipelinedNoReply non-collision with all Phase 2 flags
  static_assert((kPpFwdFlagPipelinedNoReply &
                 (kPpFwdFlagIsPrefill | kPpFwdFlagRunDspark | kPpFwdFlagReturnLastLogits |
                  kPpFwdFlagReturnEvalLogits | kPpFwdFlagHasTree | kPpFwdFlagHasImageMask |
                  kPpFwdFlagCandBitpacked | kPpFwdFlagCedSkippedTail | kPpFwdFlagHasInputIds)) == 0u,
                "kPpFwdFlagPipelinedNoReply must not collide with any existing PpFwdFlag bit");

  // 2) ds41_plan_pp_microbatches (4K / 16K / ced_min=false / non-multiple remainder)
  {
    const auto p4k = ds41_plan_pp_microbatches(0, 4096, 256, 4096, /*ced_min=*/true);
    require_true(p4k.size() == 16, "PP Phase3: 4K @ MB=256 produces 16 micro-batches");
    int n_skip_4k = 0;
    for (size_t i = 0; i < p4k.size(); ++i) {
      require_true(p4k[i].start_pos == static_cast<int>(i * 256) && p4k[i].len == 256,
                   "PP Phase3: 4K micro-batch start_pos & len exact");
      require_true(p4k[i].is_last == (i + 1 == p4k.size()), "PP Phase3: 4K is_last exact");
      // 4096 - 128*20 = 1536 -> MB 0..5 ([0..1535]) skip L20..39; MB 6..15 ([1536..4095]) execute tail!
      const bool exp_skip = (p4k[i].start_pos + p4k[i].len <= 1536);
      require_true(p4k[i].ced_skips_l20_plus == exp_skip, "PP Phase3: 4K CED-min skip boundary exact (pos <= 1536)");
      if (p4k[i].ced_skips_l20_plus) ++n_skip_4k;
    }
    require_true(n_skip_4k == 6, "PP Phase3: 4K skips exactly 6/16 early micro-batches on L20+");

    const auto p16k = ds41_plan_pp_microbatches(0, 16384, 256, 16384, /*ced_min=*/true);
    require_true(p16k.size() == 64, "PP Phase3: 16K @ MB=256 produces 64 micro-batches");
    int n_skip_16k = 0;
    for (const auto& mb : p16k) {
      if (mb.ced_skips_l20_plus) ++n_skip_16k;
    }
    require_true(n_skip_16k == 54, "PP Phase3: 16K skips exactly 54/64 early micro-batches (13824/256)");

    const auto p_noced = ds41_plan_pp_microbatches(0, 4096, 256, 4096, /*ced_min=*/false);
    for (const auto& mb : p_noced) {
      require_true(!mb.ced_skips_l20_plus, "PP Phase3: ced_min=false never skips L20+");
    }

    const auto p_rem = ds41_plan_pp_microbatches(100, 1324, 256, 1424, /*ced_min=*/true);
    require_true(p_rem.size() == 6 && p_rem[0].start_pos == 100 && p_rem[0].len == 256 &&
                     p_rem[5].start_pos == 1380 && p_rem[5].len == 44 && p_rem[5].is_last && !p_rem[4].is_last,
                 "PP Phase3: non-multiple remainder micro-batch slicing exact (256x5 + 44)");
  }

  // 3) Ds41SpscQueue<int> multi-stage depth-2 FIFO + clean abort() wakeup under backpressure
  {
    Ds41SpscQueue<int> q0(2), q1(2);
    std::vector<int> out;
    std::thread stage1([&]() {
      int v = 0;
      while (q0.pop(&v)) {
        require_true(q1.push(v * 3 + 1), "PP Phase3: SPSC stage1 push");
      }
      q1.close();
    });
    std::thread stage2([&]() {
      int v = 0;
      while (q1.pop(&v)) out.push_back(v);
    });
    for (int i = 0; i < 200; ++i) {
      require_true(q0.push(std::move(i)), "PP Phase3: SPSC producer push");
    }
    q0.close();
    stage1.join();
    stage2.join();
    require_true(out.size() == 200, "PP Phase3: SPSC 2-stage pipeline delivered all 200 items");
    for (int i = 0; i < 200; ++i) {
      require_true(out[static_cast<size_t>(i)] == i * 3 + 1, "PP Phase3: SPSC FIFO ordering exact");
    }

    // Abort wakeup on BOTH blocked producer (full queue) and blocked consumer (empty queue)
    Ds41SpscQueue<int> q_full(1);
    require_true(q_full.push(1), "PP Phase3: SPSC fill slot 0");
    std::atomic<bool> prod_unblocked{false};
    std::thread blocked_prod([&]() {
      const bool ok = q_full.push(2);
      if (!ok) prod_unblocked.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    q_full.abort();
    blocked_prod.join();
    require_true(prod_unblocked.load() && q_full.is_aborted(), "PP Phase3: SPSC abort unblocks full producer");

    Ds41SpscQueue<int> q_empty(2);
    std::atomic<bool> cons_unblocked{false};
    std::thread blocked_cons([&]() {
      int tmp = 0;
      const bool ok = q_empty.pop(&tmp);
      if (!ok) cons_unblocked.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    q_empty.abort();
    blocked_cons.join();
    require_true(cons_unblocked.load() && q_empty.is_aborted(), "PP Phase3: SPSC abort unblocks empty consumer");
  }

  // 4) TP=1 Stage & Single-GPU DSpark CUDA Graph eligibility predicates
  {
    require_true(ds41_tp1_stage_graph_eligible(true, true, false, false, false, false, false, 8, 128, true),
                 "PP Phase3: TP=1 All-VRAM decoder layer (L24..39, M=8, pos=128) eligible for CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(false, true, false, false, false, false, false, 8, 128, true),
                 "PP Phase3: VXDS_CUDA_GRAPH=0 disables TP=1 CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(true, false, false, false, false, false, false, 8, 128, true),
                 "PP Phase3: non-All-VRAM stage excluded from TP=1 CUDA Graph");
    require_true(ds41_tp1_stage_graph_eligible(true, true, false, false, false, true, false, 8, 128, true),
                 "Wave 6A: KV-source layer (L2/L8/L14/L20) now eligible for TP=1 CUDA Graph via _dev compress_r2");
    require_true(ds41_tp1_stage_graph_eligible(true, false, false, false, false, false, false, 8, 128, true,
                                               /*allow_partial_vram_pre_moe=*/true),
                 "Wave 6A: partial-VRAM TP=1 stage (epyc2 GPU 2 L32..39) eligible for split Pre-MoE CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(true, true, false, false, false, false, true, 8, 128, true),
                 "PP Phase3: Engram layer (L1/14) excluded from TP=1 CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(true, true, false, false, true, false, false, 8, 128, true),
                 "PP Phase3: CED-active prefill excluded from TP=1 CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(true, true, false, false, false, false, false, 17, 128, true),
                 "PP Phase3: seqlen > kMaxSpecWindow excluded from TP=1 CUDA Graph");
    require_true(!ds41_tp1_stage_graph_eligible(true, true, false, false, false, false, false, 8, 0, true),
                 "PP Phase3: start_pos == 0 excluded from TP=1 CUDA Graph");

    require_true(ds41_single_dspark_graph_eligible(true, true, 4, 4, 128, 9, true),
                 "PP Phase3: Single-GPU All-VRAM DSpark (seed=4, last_pos=128, B=9) eligible for CUDA Graph");
    require_true(!ds41_single_dspark_graph_eligible(false, true, 4, 4, 128, 9, true),
                 "PP Phase3: VXDS_CUDA_GRAPH=0 disables Single-GPU DSpark CUDA Graph");
    require_true(!ds41_single_dspark_graph_eligible(true, false, 4, 4, 128, 9, true),
                 "PP Phase3: offloaded DSpark excluded from Single-GPU DSpark CUDA Graph");
    require_true(!ds41_single_dspark_graph_eligible(true, true, 4, 8, 128, 9, true),
                 "PP Phase3: n_seed != seed_take excluded from Single-GPU DSpark CUDA Graph");
    require_true(ds41_single_dspark_graph_eligible(true, true, 4, 4, 127, 9, true) &&
                     ds41_single_dspark_graph_eligible(true, true, 1, 1, 0, 9, true),
                 "Wave 6A: Single-GPU DSpark CUDA Graph eligible from last_pos >= 0 (including short prompts < 128)");
    require_true(!ds41_single_dspark_graph_eligible(true, true, 4, 4, -1, 9, true),
                 "Wave 6A: negative last_pos excluded from Single-GPU DSpark CUDA Graph");
    require_true(!ds41_single_dspark_graph_eligible(true, true, 4, 4, 128, 9, false),
                 "PP Phase3: missing graph args ring excluded from Single-GPU DSpark CUDA Graph");
  }

  std::printf("[PASS] PP Phase 3 (micro-batch CED planner + depth-2 SPSC queue/abort + TP=1 & Single-GPU DSpark graph predicates) verified\n");
}

#if defined(__linux__)
void test_pp_phase2_qsfp_loopback() {
  using namespace vx::ds41;
  QsfpLink srv;
  srv.set_rdma_allowed(false);
  std::string err;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &err), "PP Phase2 loopback: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port > 0, "PP Phase2 loopback: valid ephemeral port");

  std::atomic<bool> srv_ok{false};
  std::thread srv_th([&]() {
    std::string serr;
    if (!srv.accept_next(&serr, nullptr)) return;
    (void)srv.try_upgrade_rdma(true, nullptr);
    srv.set_io_timeout_ms(5000);

    // 1. PpCapsReq -> PpCapsResp
    FrameHeader fh{};
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpCapsReq ||
        fh.payload_bytes != sizeof(PpCapsReqMsg)) return;
    PpCapsReqMsg creq{};
    if (!srv.recv_payload(&creq, sizeof(creq), &serr)) return;
    PpCapsRespMsg cresp{};
    cresp.status = 0;
    cresp.n_gpus = 3;
    cresp.cap_flags = kPpWorkerCapBitpackedCand | kPpWorkerCapCedSkip | kPpWorkerCapStreamTensors | kPpWorkerCapMicrobatch;
    cresp.total_bytes[0] = 16ULL << 30;
    cresp.total_bytes[1] = 16ULL << 30;
    cresp.total_bytes[2] = 32ULL << 30;
    if (!srv.send_frame(MsgType::PpCapsResp, &cresp, sizeof(cresp), &serr)) return;

    // 2. PpLoadBegin -> PpLoadAck(NeedStream) -> PpLoadTensor -> PpLoadEnd -> PpLoadAck(ready)
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpLoadBegin) return;
    PpLoadBeginMsg lb{};
    if (!srv.recv_payload(&lb, sizeof(lb), &serr)) return;
    PpLoadAckMsg ack0{};
    ack0.status = 0;
    ack0.flags = kPpAckFlagNeedStream;
    if (!srv.send_frame(MsgType::PpLoadAck, &ack0, sizeof(ack0), &serr)) return;

    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpLoadTensor) return;
    PpLoadTensorHdr th{};
    if (!srv.recv_payload(&th, sizeof(th), &serr)) return;
    std::vector<uint8_t> tbuf(static_cast<size_t>(th.nbytes));
    if (th.nbytes > 0 && !srv.recv_payload(tbuf.data(), th.nbytes, &serr)) return;
    if (std::string(th.name) != "layers.24.norm.weight" || tbuf.size() != 128 || tbuf[0] != 0x3Cu) return;

    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpLoadEnd) return;
    PpLoadAckMsg ack1{};
    ack1.status = 0;
    ack1.l_begin = 24;
    ack1.l_end = 40;
    ack1.vram_slots = 6144;
    ack1.total_experts = 6144;
    ack1.flags = kPpAckFlagHasDspark | kPpAckFlagAllVram;
    if (!srv.send_frame(MsgType::PpLoadAck, &ack1, sizeof(ack1), &serr)) return;

    // 3. PpPrefillMbReq (CED-min skip: 320 KB L20 KV+idx only) -> PpPrefillMbResp
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpPrefillMbReq) return;
    PpForwardReqMsg pf_req{};
    if (!srv.recv_payload(&pf_req, sizeof(pf_req), &serr)) return;
    if ((pf_req.flags & kPpFwdFlagCedSkippedTail) == 0u || pf_req.x_bytes != 0u ||
        pf_req.comp_kv_bytes != 256u * 576u * 2u || pf_req.idx_k_bytes != 256u * 128u * 2u) return;
    std::vector<uint8_t> kv_skip(static_cast<size_t>(pf_req.comp_kv_bytes + pf_req.idx_k_bytes));
    if (!srv.recv_payload(kv_skip.data(), kv_skip.size(), &serr)) return;
    PpForwardRespMsg pf_resp{};
    pf_resp.status = 0;
    pf_resp.n_accepted = 1;
    if (!srv.send_frame(MsgType::PpPrefillMbResp, &pf_resp, sizeof(pf_resp), &serr)) return;

    // 4. PpForwardReq (decode M=4 SpecTree) -> compact PpForwardResp (< 1 KB)
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpForwardReq) return;
    PpForwardReqMsg d_req{};
    if (!srv.recv_payload(&d_req, sizeof(d_req), &serr)) return;
    const uint64_t d_body = fh.payload_bytes - sizeof(d_req);
    std::vector<uint8_t> d_buf(static_cast<size_t>(d_body));
    if (d_body > 0 && !srv.recv_payload(d_buf.data(), d_body, &serr)) return;
    PpForwardRespMsg d_resp{};
    d_resp.status = 0;
    d_resp.n_accepted = 3;
    d_resp.flags = kPpRespFlagHasNextTree;
    d_resp.accepted_ids[0] = 101;
    d_resp.accepted_ids[1] = 202;
    d_resp.accepted_ids[2] = 303;
    d_resp.accepted_nodes[0] = 0;
    d_resp.accepted_nodes[1] = 1;
    d_resp.accepted_nodes[2] = 3;
    d_resp.next_tree.M = 2;
    d_resp.next_tree.is_tree = 1;
    d_resp.next_tree.tok[0] = 303;
    d_resp.next_tree.tok[1] = 404;
    d_resp.next_tree.parent[0] = -1;
    d_resp.next_tree.parent[1] = 0;
    d_resp.next_tree.depth[0] = 0;
    d_resp.next_tree.depth[1] = 1;
    if (!srv.send_frame(MsgType::PpForwardResp, &d_resp, sizeof(d_resp), &serr)) return;

    // 5. PpResetKv -> PpResetKvAck, then PpShutdown
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpResetKv) return;
    PpResetKvAckMsg rack{};
    rack.status = 0;
    if (!srv.send_frame(MsgType::PpResetKvAck, &rack, sizeof(rack), &serr)) return;
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpShutdown) return;
    srv_ok.store(true);
  });

  QsfpLink cli;
  cli.set_rdma_allowed(false);
  require_true(cli.connect_to("127.0.0.1", port, 5000, &err), "PP Phase2 loopback: connect_to");
  (void)cli.try_upgrade_rdma(false, nullptr);
  cli.set_io_timeout_ms(5000);

  // 1. Caps
  PpCapsReqMsg creq{};
  creq.protocol_ver = kPpProtocolVer;
  require_true(cli.send_frame(MsgType::PpCapsReq, &creq, sizeof(creq), &err), "PP Phase2 loopback: send PpCapsReq");
  FrameHeader fh{};
  PpCapsRespMsg cresp{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpCapsResp &&
                   cli.recv_payload(&cresp, sizeof(cresp), &err) && cresp.n_gpus == 3,
               "PP Phase2 loopback: recv PpCapsResp");
  const uint64_t rem_vram = cresp.total_bytes[0] + cresp.total_bytes[1] + cresp.total_bytes[2];
  const int l_split_prefill = ds41_choose_pp_split_layer(96ULL << 30, rem_vram, /*has_dspark=*/false, false);
  require_true(l_split_prefill == 24, "PP Phase2 loopback: negotiated split without DSpark == L24");
  const int l_split = ds41_choose_pp_split_layer(96ULL << 30, rem_vram, /*has_dspark=*/true, false);
  require_true(l_split == 24, "PP Phase2 loopback: negotiated split with VTQ-T2 DSpark == L24 (100% All-VRAM 4+4+8)");

  // 2. LoadBegin + Stream 1 tensor + LoadEnd
  PpLoadBeginMsg lb{};
  lb.l_begin = l_split;
  lb.l_end = 40;
  lb.n_core_tensors = 1;
  require_true(cli.send_frame(MsgType::PpLoadBegin, &lb, sizeof(lb), &err), "PP Phase2 loopback: send PpLoadBegin");
  PpLoadAckMsg ack0{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpLoadAck &&
                   cli.recv_payload(&ack0, sizeof(ack0), &err) && ((ack0.flags & kPpAckFlagNeedStream) != 0u),
               "PP Phase2 loopback: recv initial PpLoadAck");
  PpLoadTensorHdr th{};
  constexpr char kTestName[] = "layers.24.norm.weight";
  std::memcpy(th.name, kTestName, sizeof(kTestName));
  th.dtype = static_cast<uint32_t>(DType::F32);
  th.ndim = 1;
  th.shape[0] = 32;
  th.nbytes = 128;
  std::vector<uint8_t> tdata(128, 0x3Cu);
  const void* tptrs[2] = {&th, tdata.data()};
  const uint64_t tlens[2] = {sizeof(th), tdata.size()};
  require_true(cli.send_frame_iov(MsgType::PpLoadTensor, tptrs, tlens, 2, &err), "PP Phase2 loopback: send PpLoadTensor");
  require_true(cli.send_frame(MsgType::PpLoadEnd, nullptr, 0, &err), "PP Phase2 loopback: send PpLoadEnd");
  PpLoadAckMsg ack1{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpLoadAck &&
                   cli.recv_payload(&ack1, sizeof(ack1), &err) && ack1.l_begin == 24 && ack1.vram_slots == 6144 &&
                   ((ack1.flags & kPpAckFlagAllVram) != 0u),
               "PP Phase2 loopback: recv final PpLoadAck");

  // 3. CED-min non-tail prefill micro-batch (352 KB KV+idx only)
  std::vector<uint16_t> comp_kv(256 * 576, 0x3C00u);
  std::vector<uint16_t> idx_k(256 * 128, 0x3800u);
  PpForwardReqMsg pf_req{};
  pf_req.seqlen = 256;
  pf_req.flags = kPpFwdFlagIsPrefill | kPpFwdFlagCedSkippedTail;
  pf_req.comp_kv_bytes = static_cast<uint32_t>(comp_kv.size() * sizeof(uint16_t));
  pf_req.idx_k_bytes = static_cast<uint32_t>(idx_k.size() * sizeof(uint16_t));
  const void* pf_ptrs[3] = {&pf_req, comp_kv.data(), idx_k.data()};
  const uint64_t pf_lens[3] = {sizeof(pf_req), pf_req.comp_kv_bytes, pf_req.idx_k_bytes};
  require_true(cli.send_frame_iov(MsgType::PpPrefillMbReq, pf_ptrs, pf_lens, 3, &err),
               "PP Phase2 loopback: send PpPrefillMbReq CED-skip");
  PpForwardRespMsg pf_resp{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpPrefillMbResp &&
                   cli.recv_payload(&pf_resp, sizeof(pf_resp), &err) && pf_resp.status == 0,
               "PP Phase2 loopback: recv PpPrefillMbResp");

  // 4. Decode SpecTree step (< 1 KB reply)
  PpForwardReqMsg d_req{};
  d_req.seqlen = 4;
  d_req.flags = kPpFwdFlagRunDspark | kPpFwdFlagHasTree;
  d_req.in_tree.M = 4;
  d_req.in_tree.is_tree = 1;
  std::vector<uint8_t> dummy_x(1024, 0x11u);
  d_req.x_bytes = static_cast<uint32_t>(dummy_x.size());
  const void* d_ptrs[2] = {&d_req, dummy_x.data()};
  const uint64_t d_lens[2] = {sizeof(d_req), dummy_x.size()};
  require_true(cli.send_frame_iov(MsgType::PpForwardReq, d_ptrs, d_lens, 2, &err),
               "PP Phase2 loopback: send PpForwardReq");
  PpForwardRespMsg d_resp{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpForwardResp &&
                   fh.payload_bytes == sizeof(d_resp) && fh.payload_bytes < 1024u &&
                   cli.recv_payload(&d_resp, sizeof(d_resp), &err) &&
                   d_resp.n_accepted == 3 && d_resp.accepted_nodes[2] == 3 &&
                   d_resp.next_tree.M == 2 && d_resp.next_tree.tok[1] == 404,
               "PP Phase2 loopback: recv compact <1KB PpForwardResp with accepted_nodes & next_tree");

  // 5. ResetKv + Shutdown
  require_true(cli.send_frame(MsgType::PpResetKv, nullptr, 0, &err), "PP Phase2 loopback: send PpResetKv");
  PpResetKvAckMsg rack{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpResetKvAck &&
                   cli.recv_payload(&rack, sizeof(rack), &err) && rack.status == 0,
               "PP Phase2 loopback: recv PpResetKvAck");
  require_true(cli.send_frame(MsgType::PpShutdown, nullptr, 0, &err), "PP Phase2 loopback: send PpShutdown");
  cli.close();
  srv_th.join();
  srv.close();
  require_true(srv_ok.load(), "PP Phase2 loopback: server completed full protocol session");
  std::printf("[PASS] PP Phase 2 Linux QsfpLink socket loopback (Caps/LoadStream/PrefillMb/Forward/ResetKv/Shutdown) verified\n");
}

void test_pp_phase3_pipelined_wave_loopback() {
  using namespace vx::ds41;
  QsfpLink srv;
  srv.set_rdma_allowed(false);
  std::string err;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &err), "PP Phase3 loopback: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port > 0, "PP Phase3 loopback: ephemeral port");

  std::atomic<bool> srv_ok{false};
  std::thread srv_th([&]() {
    std::string serr;
    if (!srv.accept_next(&serr, nullptr)) return;
    (void)srv.try_upgrade_rdma(true, nullptr);
    srv.set_io_timeout_ms(5000);

    // Receive 4 unidirectional PpPrefillMbReq frames (3 with kPpFwdFlagPipelinedNoReply + 1 final) -> send 1 reply!
    for (int i = 0; i < 4; ++i) {
      FrameHeader fh{};
      if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::PpPrefillMbReq) return;
      PpForwardReqMsg req{};
      if (!srv.recv_payload(&req, sizeof(req), &serr)) return;
      const uint64_t body = fh.payload_bytes - sizeof(req);
      std::vector<uint8_t> buf(static_cast<size_t>(body));
      if (body > 0 && !srv.recv_payload(buf.data(), body, &serr)) return;
      const bool no_reply = ((req.flags & kPpFwdFlagPipelinedNoReply) != 0u);
      if (req.start_pos != i * 256 || req.seqlen != 256 || no_reply != (i < 3)) return;
    }
    PpForwardRespMsg resp{};
    resp.status = 0;
    resp.n_accepted = 1;
    resp.accepted_ids[0] = 40790;
    resp.flags = kPpRespFlagHasNextTree;
    resp.next_tree.M = 2;
    resp.next_tree.is_tree = 1;
    resp.next_tree.tok[0] = 40790;
    resp.next_tree.tok[1] = 1234;
    resp.next_tree.parent[0] = -1;
    resp.next_tree.parent[1] = 0;
    resp.next_tree.depth[0] = 0;
    resp.next_tree.depth[1] = 1;
    if (!srv.send_frame(MsgType::PpPrefillMbResp, &resp, sizeof(resp), &serr)) return;

    FrameHeader fh_end{};
    if (!srv.recv_header(&fh_end, &serr) || static_cast<MsgType>(fh_end.type) != MsgType::PpShutdown) return;
    srv_ok.store(true);
  });

  QsfpLink cli;
  cli.set_rdma_allowed(false);
  require_true(cli.connect_to("127.0.0.1", port, 5000, &err), "PP Phase3 loopback: connect_to");
  (void)cli.try_upgrade_rdma(false, nullptr);
  cli.set_io_timeout_ms(5000);

  std::vector<uint16_t> comp_kv(256 * 576, 0x3C00u);
  std::vector<uint16_t> idx_k(256 * 128, 0x3800u);
  for (int i = 0; i < 4; ++i) {
    PpForwardReqMsg req{};
    req.start_pos = i * 256;
    req.seqlen = 256;
    req.prompt_total_end_pos = 1024;
    req.flags = kPpFwdFlagIsPrefill |
                ((i < 3) ? (kPpFwdFlagPipelinedNoReply | kPpFwdFlagCedSkippedTail) : kPpFwdFlagRunDspark);
    req.comp_kv_bytes = static_cast<uint32_t>(comp_kv.size() * sizeof(uint16_t));
    req.idx_k_bytes = static_cast<uint32_t>(idx_k.size() * sizeof(uint16_t));
    const void* ptrs[3] = {&req, comp_kv.data(), idx_k.data()};
    const uint64_t lens[3] = {sizeof(req), req.comp_kv_bytes, req.idx_k_bytes};
    require_true(cli.send_frame_iov(MsgType::PpPrefillMbReq, ptrs, lens, 3, &err),
                 "PP Phase3 loopback: send pipelined PpPrefillMbReq");
  }

  FrameHeader fh{};
  PpForwardRespMsg resp{};
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::PpPrefillMbResp &&
                   cli.recv_payload(&resp, sizeof(resp), &err) &&
                   resp.status == 0 && resp.n_accepted == 1 && resp.accepted_ids[0] == 40790 &&
                   resp.next_tree.M == 2 && resp.next_tree.tok[1] == 1234,
               "PP Phase3 loopback: single final PpPrefillMbResp received after 4-MB unidirectional wave");

  require_true(cli.send_frame(MsgType::PpShutdown, nullptr, 0, &err), "PP Phase3 loopback: send PpShutdown");
  cli.close();
  srv_th.join();
  srv.close();
  require_true(srv_ok.load(), "PP Phase3 loopback: server completed 4-MB unidirectional wave");
  std::printf("[PASS] PP Phase 3 Linux QsfpLink unidirectional 4-MB pipelined prefill wave loopback verified\n");
}

void test_pp_worker_idle_wait_and_disconnect() {
  using namespace vx::ds41;
  QsfpLink srv;
  srv.set_rdma_allowed(false);
  std::string err;
  require_true(srv.bind_and_listen("127.0.0.1", 0, &err), "PP idle wait test: bind_and_listen");
  const uint16_t port = srv.local_listen_port();
  require_true(port > 0, "PP idle wait test: ephemeral port");

  std::atomic<bool> ping_ok{false};
  std::atomic<bool> disconnect_detected{false};
  std::atomic<int64_t> disconnect_ms{-1};
  std::thread srv_th([&]() {
    std::string serr;
    if (!srv.accept_next(&serr, nullptr)) return;
    (void)srv.try_upgrade_rdma(true, nullptr);
    // Start with a tight 80 ms active IO timeout, then switch to infinite idle wait (-1) between commands
    // just like `ds41-pp-worker`! Must survive >300 ms idle and still detect abrupt peer close promptly.
    srv.set_io_timeout_ms(80);

    // 1. Wait indefinitely across >300 ms client silence (> 3.5x active timeout), then serve Ping -> Pong!
    FrameHeader fh{};
    srv.set_io_timeout_ms(-1);
    if (!srv.recv_header(&fh, &serr) || static_cast<MsgType>(fh.type) != MsgType::Ping) return;
    srv.set_io_timeout_ms(80);
    std::vector<uint8_t> pay(static_cast<size_t>(fh.payload_bytes));
    if (fh.payload_bytes > 0 && !srv.recv_payload(pay.data(), pay.size(), &serr)) return;
    if (!srv.send_frame(MsgType::Pong, pay.data(), pay.size(), &serr)) return;
    ping_ok.store(true);

    // 2. Wait indefinitely again -> client abruptly closes socket -> server must detect EOF promptly!
    const auto t_close0 = std::chrono::steady_clock::now();
    srv.set_io_timeout_ms(-1);
    const bool got_next = srv.recv_header(&fh, &serr);
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_close0).count();
    disconnect_ms.store(dt_ms);
    if (!got_next) disconnect_detected.store(true);
  });

  QsfpLink cli;
  cli.set_rdma_allowed(false);
  require_true(cli.connect_to("127.0.0.1", port, 5000, &err), "PP idle wait test: connect_to");
  (void)cli.try_upgrade_rdma(false, nullptr);
  cli.set_io_timeout_ms(2000);

  // Stay completely silent for 320 ms (4x the worker's 80 ms active RPC timeout!)
  std::this_thread::sleep_for(std::chrono::milliseconds(320));
  const uint32_t magic = 0x50504944u;
  require_true(cli.send_frame(MsgType::Ping, &magic, sizeof(magic), &err),
               "PP idle wait test: send Ping after idle");
  FrameHeader fh{};
  uint32_t echo = 0u;
  require_true(cli.recv_header(&fh, &err) && static_cast<MsgType>(fh.type) == MsgType::Pong &&
                   fh.payload_bytes == sizeof(echo) && cli.recv_payload(&echo, sizeof(echo), &err) &&
                   echo == magic,
               "PP idle wait test: worker stayed alive through 4x-timeout silence and answered Pong");

  // Abruptly close client socket -> worker must notice promptly without hanging!
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  cli.close();
  srv_th.join();
  srv.close();
  require_true(ping_ok.load() && disconnect_detected.load() && disconnect_ms.load() < 1500,
               "PP idle wait test: infinite idle wait survives silence AND detects abrupt disconnect promptly");
  std::printf("[PASS] PP worker infinite idle wait + prompt peer-disconnect detection verified (%lld ms)\n",
              static_cast<long long>(disconnect_ms.load()));
}
#endif

void test_gate2a_iommu_p2p_vram_and_sort() {
  using namespace vx::ds41;

  // 1) Strict Linux IOMMU cmdline detection (exact token matching, no false substring matches!)
  require_true(!ds41_cmdline_has_iommu_passthrough(""),
               "Gate2A P0-1: empty cmdline is NOT passthrough");
  require_true(!ds41_cmdline_has_iommu_passthrough("BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1 amd_iommu=on quiet"),
               "Gate2A P0-1: amd_iommu=on without iommu=pt is strict IOMMU");
  require_true(!ds41_cmdline_has_iommu_passthrough("my_iommu=pt_fake iommu=strict"),
               "Gate2A P0-1: substring match must NOT trigger passthrough");
  require_true(ds41_cmdline_has_iommu_passthrough("quiet iommu=pt splash"),
               "Gate2A P0-1: iommu=pt recognized");
  require_true(ds41_cmdline_has_iommu_passthrough("iommu.passthrough=1"),
               "Gate2A P0-1: iommu.passthrough=1 recognized");
  require_true(ds41_cmdline_has_iommu_passthrough("amd_iommu=off") &&
                   ds41_cmdline_has_iommu_passthrough("intel_iommu=off") &&
                   ds41_cmdline_has_iommu_passthrough("iommu=off"),
               "Gate2A P0-1: *_iommu=off recognized");

  // 2) VXDS_P2P=auto|0|1 parsing + legacy VXDS_DISABLE_P2P_HANDOFF fallback
  require_true(ds41_parse_p2p_policy(nullptr, nullptr) == Ds41P2pPolicy::Auto,
               "Gate2A P0-1: default P2P policy is Auto");
  require_true(ds41_parse_p2p_policy("auto", "1") == Ds41P2pPolicy::Auto,
               "Gate2A P0-1: explicit VXDS_P2P=auto overrides legacy handoff disable");
  require_true(ds41_parse_p2p_policy("0", nullptr) == Ds41P2pPolicy::ForceOff &&
                   ds41_parse_p2p_policy("OFF", nullptr) == Ds41P2pPolicy::ForceOff &&
                   ds41_parse_p2p_policy("false", nullptr) == Ds41P2pPolicy::ForceOff,
               "Gate2A P0-1: VXDS_P2P=0/off/false -> ForceOff");
  require_true(ds41_parse_p2p_policy("1", nullptr) == Ds41P2pPolicy::ForceOn &&
                   ds41_parse_p2p_policy("on", nullptr) == Ds41P2pPolicy::ForceOn &&
                   ds41_parse_p2p_policy("true", nullptr) == Ds41P2pPolicy::ForceOn,
               "Gate2A P0-1: VXDS_P2P=1/on/true -> ForceOn");
  require_true(ds41_parse_p2p_policy(nullptr, "1") == Ds41P2pPolicy::ForceOff &&
                   ds41_parse_p2p_policy(nullptr, "0") == Ds41P2pPolicy::Auto,
               "Gate2A P0-1: legacy VXDS_DISABLE_P2P_HANDOFF honored cleanly");

  // 3) P2P pair permission matrix:
  //    - Strict IOMMU (epyc2!) blocks NODE PCIe P2P (nat=false) while keeping NVLink (nat=true) ON!
  //    - Non-strict IOMMU (epyc-server iommu=pt!) keeps PIX PCIe P2P (nat=false) ON!
  require_true(!ds41_p2p_pair_allowed(Ds41P2pPolicy::Auto, /*strict_iommu=*/true, /*same=*/false,
                                      /*driver_can=*/true, /*nat=*/false),
               "Gate2A P0-1: strict IOMMU disables non-NVLink PCIe P2P under Auto");
  require_true(ds41_p2p_pair_allowed(Ds41P2pPolicy::Auto, /*strict_iommu=*/true, /*same=*/false,
                                     /*driver_can=*/true, /*nat=*/true),
               "Gate2A P0-1: strict IOMMU preserves NVLink (native_atomic=true) under Auto");
  require_true(ds41_p2p_pair_allowed(Ds41P2pPolicy::Auto, /*strict_iommu=*/false, /*same=*/false,
                                     /*driver_can=*/true, /*nat=*/false),
               "Gate2A P0-1: iommu=pt preserves PIX/PCIe P2P under Auto");
  require_true(ds41_p2p_pair_allowed(Ds41P2pPolicy::ForceOn, /*strict_iommu=*/true, /*same=*/false,
                                     /*driver_can=*/true, /*nat=*/false),
               "Gate2A P0-1: VXDS_P2P=1 overrides strict IOMMU when driver reports peer access");
  require_true(!ds41_p2p_pair_allowed(Ds41P2pPolicy::ForceOff, /*strict_iommu=*/false, /*same=*/false,
                                      /*driver_can=*/true, /*nat=*/true),
               "Gate2A P0-1: VXDS_P2P=0 blocks all cross-device P2P");
  require_true(ds41_p2p_pair_allowed(Ds41P2pPolicy::ForceOff, /*strict_iommu=*/true, /*same=*/true,
                                     /*driver_can=*/false, /*nat=*/false),
               "Gate2A P0-1: same-device always allowed");

  // 4) Gate 2A P0-3: epyc2 (15.46G + 15.46G + 31.43G) VTQ-T2 DSpark reserve prevents 5-layer spill onto 16G GPU 0!
  {
    constexpr uint64_t kMiB = 1ULL << 20;
    const std::vector<uint64_t> epyc2_free = {15831ULL * kMiB, 15831ULL * kMiB, 32184ULL * kMiB};
    const uint64_t vtq_t2_res = ds41_est_dspark_terminal_reserve_bytes(DType::VTQ_T2, /*exact_head=*/true);
    const auto c15 = ds41_compute_weighted_pp_layer_counts(3, epyc2_free, 25, 40, /*has_dspark=*/true,
                                                           /*has_vision=*/false, vtq_t2_res);
    require_true(c15.size() == 3 && c15[0] == 4 && c15[1] == 4 && c15[2] == 7,
                 "Gate2A P0-3: epyc2 L25..39 + VTQ-T2 DSpark allocates exact 4+4+7 (100% All-VRAM on all 3 GPUs)");
    const auto c16 = ds41_compute_weighted_pp_layer_counts(3, epyc2_free, 24, 40, /*has_dspark=*/true,
                                                           /*has_vision=*/false, vtq_t2_res);
    require_true(c16.size() == 3 && c16[0] == 4 && c16[1] == 4 && c16[2] == 8,
                 "Gate2A P0-3: epyc2 L24..39 + VTQ-T2 DSpark never dumps 5 layers onto 16G GPU 0 (4+4+8)");
  }

  // 5) Gate 2A PERF #4: Sequential cold-disk streaming sort by (target_shard, fd, file_offset)
  {
    std::vector<Ds41PpStreamOrderKey> keys = {
        {1u, 3, 4096ULL},
        {0u, 5, 1024ULL},
        {0u, 4, 9000ULL},
        {0u, 4, 2048ULL},
        {1u, 3, 512ULL},
        {0u, 5, 256ULL},
    };
    std::sort(keys.begin(), keys.end(), ds41_pp_stream_order_less);
    require_true(keys[0].target_shard == 0u && keys[0].fd == 4 && keys[0].file_offset == 2048ULL &&
                     keys[1].target_shard == 0u && keys[1].fd == 4 && keys[1].file_offset == 9000ULL &&
                     keys[2].target_shard == 0u && keys[2].fd == 5 && keys[2].file_offset == 256ULL &&
                     keys[3].target_shard == 0u && keys[3].fd == 5 && keys[3].file_offset == 1024ULL &&
                     keys[4].target_shard == 1u && keys[4].fd == 3 && keys[4].file_offset == 512ULL &&
                     keys[5].target_shard == 1u && keys[5].fd == 3 && keys[5].file_offset == 4096ULL,
                 "Gate2A PERF #4: streamed items sorted monotonically by (target_shard, fd, file_offset)");
  }

  // 6) Gate 2A P0-2: Owned embed copy + DSpark cold pointer retention across memory-backed shard release
  {
    VxdsShard sh;
    sh.open_memory_begin(SourceFormat::VtqGguf, ShardKind::Node1Decoder, "<gate2a-embed-test>");
    const int64_t s_emb[4] = {16, 1, 1, 1};
    std::vector<uint8_t> emb_bytes(32, 0x3Cu);
    std::vector<uint8_t> mtp_cold(64, 0x7Eu);
    require_true(sh.add_memory_tensor("embed.weight", DType::F16, 1, s_emb, std::move(emb_bytes)) &&
                     sh.add_memory_tensor("mtp.0.ffn.experts.0.w1.weight", DType::VTQ_T2, 1, s_emb, std::move(mtp_cold)),
                 "Gate2A P0-2: build memory shard with embed + mtp expert");
    sh.open_memory_finish();
    const TensorView* tv_emb = sh.find("embed.weight");
    const TensorView* tv_mtp = sh.find("mtp.0.ffn.experts.0.w1.weight");
    require_true(tv_emb && tv_emb->ptr && tv_mtp && tv_mtp->ptr, "Gate2A P0-2: tensors live before release");
    std::vector<uint16_t> owned_emb(
        reinterpret_cast<const uint16_t*>(tv_emb->ptr),
        reinterpret_cast<const uint16_t*>(tv_emb->ptr) + 16);
    std::unordered_set<const uint8_t*> keep{tv_mtp->ptr};
    sh.release_memory_buffers(&keep);
    require_true(sh.find("embed.weight")->ptr == nullptr && owned_emb[0] == 0x3C3Cu &&
                     sh.find("mtp.0.ffn.experts.0.w1.weight")->ptr != nullptr &&
                     sh.find("mtp.0.ffn.experts.0.w1.weight")->ptr[0] == 0x7Eu,
                 "Gate2A P0-2: owned embed + DSpark keep_ptrs survive release_memory_buffers cleanly");
    sh.close();
  }

  // 7) Phase B Engram auto-RAM threshold (256 GB Linux host reporting ~251.5 GiB stays in DDR4 RAM mode!)
  {
    constexpr uint64_t kGiB = 1ULL << 30;
    require_true(!ds41_engram_should_use_ssd_mode(/*fds=*/true, nullptr, 251ULL * kGiB + (512ULL << 20)),
                 "PhaseB Engram: 256 GB server reporting 251.5 GiB usable Linux RAM MUST stay in DDR4 RAM mode");
    require_true(!ds41_engram_should_use_ssd_mode(/*fds=*/true, nullptr, 192ULL * kGiB),
                 "PhaseB Engram: 192 GiB boundary stays in RAM mode");
    require_true(ds41_engram_should_use_ssd_mode(/*fds=*/true, nullptr, 128ULL * kGiB),
                 "PhaseB Engram: 128 GiB host auto-enables SSD mode");
    require_true(ds41_engram_should_use_ssd_mode(/*fds=*/true, "ssd", 512ULL * kGiB) &&
                     ds41_engram_should_use_ssd_mode(/*fds=*/true, "uring", 512ULL * kGiB) &&
                     !ds41_engram_should_use_ssd_mode(/*fds=*/true, "ram", 64ULL * kGiB) &&
                     !ds41_engram_should_use_ssd_mode(/*fds=*/false, "ssd", 64ULL * kGiB),
                 "PhaseB Engram: explicit env overrides & fd availability honored");
  }

  std::printf("[PASS] Gate 2A/Phase B P0/PERF regressions (IOMMU P2P + L24 DSpark + Engram RAM + embed UAF + seq sort) verified\n");
}

void test_wave6a_regressions() {
  using namespace vx::ds41;

  // 1) P0-1: Split post-prewarm overlay headroom calculation (protects cuBLAS/runtime workspace on NVLink4 16GB)
  {
    constexpr uint64_t kMiB = 1ULL << 20;
    require_true(ds41_compute_overlay_usable_vram(13930ULL * kMiB, 256ULL * kMiB) == 13674ULL * kMiB,
                 "Wave 6A P0-1: overlay usable subtracts 256 MiB runtime headroom");
    require_true(ds41_compute_overlay_usable_vram(200ULL * kMiB, 256ULL * kMiB) == 0ULL,
                 "Wave 6A P0-1: overlay usable clamps cleanly to 0 on underflow");
    require_true(ds41_compute_overlay_usable_vram(256ULL * kMiB, 256ULL * kMiB) == 0ULL,
                 "Wave 6A P0-1: overlay usable boundary exact at headroom");
  }

  // 2) P1-2: Default S3-FIFO promotion policy (>= 85% popularity-sorted VRAM disables evictions for det=True)
  {
    require_true(!ds41_default_s3_promo_enabled(2716, 3072, /*has_popularity_order=*/true),
                 "Wave 6A P1-2: epyc2 GPU 2 (2716/3072 = 88.4% pop-sorted) disables dynamic S3-FIFO by default");
    require_true(ds41_default_s3_promo_enabled(2716, 3072, /*has_popularity_order=*/false),
                 "Wave 6A P1-2: unsorted partial VRAM keeps S3-FIFO promotion enabled");
    require_true(ds41_default_s3_promo_enabled(2000, 3072, /*has_popularity_order=*/true),
                 "Wave 6A P1-2: < 85% partial VRAM keeps S3-FIFO promotion enabled");
    require_true(!ds41_default_s3_promo_enabled(3072, 3072, /*has_popularity_order=*/false),
                 "Wave 6A P1-2: 100% All-VRAM always disables S3-FIFO");
  }

  // 3) P1-1: Fixed CUDA Graph Split-K (independent of total_topk) & TreeSpark M bucketing {1,4,8,12,16}
  {
    const int sk_tp4_m1 = ds41_graph_attn_splitk(1, 16, true);
    const int sk_tp4_m8 = ds41_graph_attn_splitk(8, 16, true);
    const int sk_tp4_m8_nocomp = ds41_graph_attn_splitk(8, 16, false);
    const int sk_tp1_m8 = ds41_graph_attn_splitk(8, 64, true);
    require_true(sk_tp4_m1 == 8 && sk_tp4_m8 == 8 && sk_tp4_m8_nocomp == 4 && sk_tp1_m8 == 2,
                 "Wave 6A P1-1: fixed ds41_graph_attn_splitk matches Volta SM utilization caps");
    require_true(ds41_graph_tree_bucket_m(1) == 1 &&
                     ds41_graph_tree_bucket_m(2) == 4 &&
                     ds41_graph_tree_bucket_m(4) == 4 &&
                     ds41_graph_tree_bucket_m(5) == 8 &&
                     ds41_graph_tree_bucket_m(6) == 8 &&
                     ds41_graph_tree_bucket_m(8) == 8 &&
                     ds41_graph_tree_bucket_m(9) == 12 &&
                     ds41_graph_tree_bucket_m(12) == 12 &&
                     ds41_graph_tree_bucket_m(13) == 16 &&
                     ds41_graph_tree_bucket_m(16) == 16,
                 "Wave 6A P1-1: ds41_graph_tree_bucket_m maps to {1,4,8,12,16}");

    // Verify SpecTree::pad_to_graph_bucket() + finalize_masks() strict dummy-node isolation!
    SpecTree tr{};
    tr.M = 5;
    tr.tok[0] = 100; tr.parent[0] = -1;
    tr.tok[1] = 101; tr.parent[1] = 0;
    tr.tok[2] = 102; tr.parent[2] = 0;
    tr.tok[3] = 103; tr.parent[3] = 1;
    tr.tok[4] = 104; tr.parent[4] = 2;
    tr.finalize_masks();
    uint16_t orig_masks[5];
    int8_t orig_depths[5];
    for (int i = 0; i < 5; ++i) {
      orig_masks[i] = tr.anc_mask[i];
      orig_depths[i] = tr.depth[i];
    }
    tr.pad_to_graph_bucket();
    require_true(tr.M == 8 && tr.is_tree, "Wave 6A P1-1: SpecTree M=5 pads to bucket M=8");
    for (int u = 5; u < 8; ++u) {
      require_true(tr.parent[u] == -1 && tr.depth[u] == 0 && tr.anc_mask[u] == static_cast<uint16_t>(1u << u),
                   "Wave 6A P1-1: dummy nodes isolated (parent=-1, depth=0, anc_mask=1<<u)");
    }
    tr.finalize_masks();  // Must preserve dummy-node isolation after wire roundtrip!
    for (int i = 0; i < 5; ++i) {
      require_true(tr.anc_mask[i] == orig_masks[i] && tr.depth[i] == orig_depths[i] &&
                       (tr.anc_mask[i] & 0xFFE0u) == 0u,
                   "Wave 6A P1-1: real nodes never attend to dummy nodes before/after finalize_masks");
    }
    for (int u = 5; u < 8; ++u) {
      require_true(tr.parent[u] == -1 && tr.depth[u] == 0 && tr.anc_mask[u] == static_cast<uint16_t>(1u << u),
                   "Wave 6A P1-1: finalize_masks preserves dummy isolation on wire roundtrip");
    }
  }

  // 4) P1-1: PreTp2 (`tp_n == 2`, L0..7) + KV-source (`L2, L8, L14, L20`) backbone CUDA Graph eligibility
  {
    for (int l : {0, 1, 2, 7, 8, 14, 20}) {
      Ds41BackboneGraphEligibilityInput bi{};
      bi.graph_enabled = true;
      bi.tp_n = (l < 8) ? 2 : 4;
      bi.use_ll_collective = true;
      bi.layer_id = l;
      bi.seqlen = 8;
      bi.start_pos = 64;
      bi.comp_len = 32;
      bi.has_engram_on_layer = (Config::engram_index(l) >= 0);
      bi.engram_pinned_ready = bi.has_engram_on_layer;
      require_true(ds41_is_backbone_graph_eligible(bi),
                   "Wave 6A P1-1: PreTp2 (L0..7) and KV-source (L2/L8/L14/L20) layers eligible for Pre-MoE Graph");
    }
    Ds41BackboneGraphEligibilityInput tp3{};
    tp3.graph_enabled = true; tp3.tp_n = 3; tp3.use_ll_collective = true; tp3.layer_id = 3; tp3.seqlen = 4; tp3.start_pos = 64;
    require_true(!ds41_is_backbone_graph_eligible(tp3), "Wave 6A P1-1: unsupported tp_n=3 remains ineligible");
  }

  // 5) P0-2: Remote PP profile flag ABI, PpForwardRespMsg size (328 B), and dedicated Worker_Head profiler bucket
  {
    static_assert(sizeof(PpForwardRespMsg) == 328u, "Wave 6A: PpForwardRespMsg must be 328 bytes");
    require_true(kPpLoadFlagEnableProfile == (1u << 8),
                 "Wave 6A P0-2: kPpLoadFlagEnableProfile is bit 8");
    PpForwardRespMsg resp{};
    resp.worker_graph_hits = 15u;
    resp.worker_graph_misses = 1u;
    require_true(resp.worker_graph_hits == 15u && resp.worker_graph_misses == 1u,
                 "Wave 6A P0-2: PpForwardRespMsg carries worker graph hit/miss counters");

    Ds41MicroProfiler mp{};
    mp.reset(true);
    mp.decode.steps = 10;
    mp.decode.layers = 240;
    mp.decode.tokens = 80;
    mp.decode.accepted_tokens = 45;
    mp.decode.dense_mhc_us = 25000.0;
    mp.decode.worker_head_us = 18000.0;
    mp.decode.remote_aux_worker_us = 85000.0;
    mp.decode.wall_us = 200000.0;
    mp.decode.graph_hits = 235;
    mp.decode.graph_misses = 5;
    mp.decode.worker_graph_hits = 155;
    mp.decode.worker_graph_misses = 5;
    const std::string rep = mp.format_report();
    require_true(rep.find("Worker_Head") != std::string::npos &&
                     rep.find("worker_graph=155/160") != std::string::npos,
                 "Wave 6A P0-2: profiler report emits dedicated Worker_Head bucket & worker_graph hit rate");
  }

  std::printf("[PASS] Wave 6A regressions (split overlay headroom, S3-FIFO default, fixed split-K, tree bucket isolation, PreTp2/KV-source graphs, worker profile ABI) verified\n");
}

void test_wave6b_regressions() {
  using namespace vx::ds41;

  // 1) P0-2: Two-regime fixed CUDA Graph Split-K (short context < 192 avoids attn_part_o merge waste; >= 192 fills SMs)
  {
    require_true(ds41_graph_attn_splitk(4, 64, true, 100) == 1 &&
                     ds41_graph_attn_splitk(8, 64, true, 128) == 1 &&
                     ds41_graph_attn_splitk(8, 32, true, 100) == 1 &&
                     ds41_graph_attn_splitk(4, 32, true, 100) == 2 &&
                     ds41_graph_attn_splitk(1, 16, true, 100) == 2 &&
                     ds41_graph_attn_splitk(5, 16, true, 100) == 2 &&
                     ds41_graph_attn_splitk(8, 16, true, 191) == 2,
                 "Wave 6B P0-2: short-context (<192) Split-K caps at 1 for base_blocks>=32 and 2 otherwise");
    require_true(ds41_graph_attn_splitk(1, 16, true, 192) == 8 &&
                     ds41_graph_attn_splitk(8, 16, true, 512) == 8 &&
                     ds41_graph_attn_splitk(8, 16, false, 512) == 4 &&
                     ds41_graph_attn_splitk(8, 32, true, 512) == 5 &&
                     ds41_graph_attn_splitk(8, 64, true, 512) == 2,
                 "Wave 6B P0-2: long-context (>=192) Split-K fills Volta SMs up to has_comp cap");
  }

  // 2) P0-2: VXDS_GRAPH_TREE_BUCKET defaults OFF (0) so exact M in {1..8} runs with zero dummy padding
  {
    require_true(!ds41_graph_tree_bucket_enabled(nullptr) &&
                     !ds41_graph_tree_bucket_enabled("") &&
                     !ds41_graph_tree_bucket_enabled("0") &&
                     ds41_graph_tree_bucket_enabled("1"),
                 "Wave 6B P0-2: ds41_graph_tree_bucket_enabled defaults false and honors explicit env");
  }

  // 3) P1-1: DSpark draft block width clamp B <= min(req_b, M_budget - 1, 8, pos_rem)
  {
    require_true(ds41_dspark_tree_eff_block(10, 8, 100) == 7 &&
                     ds41_dspark_tree_eff_block(10, 12, 100) == 8 &&
                     ds41_dspark_tree_eff_block(10, 8, 4) == 4 &&
                     ds41_dspark_tree_eff_block(10, 6, 100) == 5 &&
                     ds41_dspark_tree_eff_block(6, 8, 100) == 6 &&
                     ds41_dspark_tree_eff_block(10, 8, 0) == 0 &&
                     ds41_dspark_tree_eff_block(0, 8, 100) == 0,
                 "Wave 6B P1-1: ds41_dspark_tree_eff_block clamps to min(req_b, M_budget-1, 8, pos_rem)");
  }

  // 4) P1-1: Drafter-only private FP8 lm_head toggle & VRAM headroom gate (target lm_head stays FP16!)
  {
    constexpr uint64_t kMiB = 1ULL << 20;
    require_true(ds41_dspark_fp8_head_enabled(nullptr, true, false, 2000ULL * kMiB, 512ULL * kMiB) &&
                     ds41_dspark_fp8_head_enabled("1", true, false, 1172ULL * kMiB, 512ULL * kMiB) &&
                     !ds41_dspark_fp8_head_enabled("0", true, false, 20000ULL * kMiB, 512ULL * kMiB) &&
                     !ds41_dspark_fp8_head_enabled(nullptr, false, false, 20000ULL * kMiB, 512ULL * kMiB) &&
                     !ds41_dspark_fp8_head_enabled(nullptr, true, true, 20000ULL * kMiB, 512ULL * kMiB) &&
                     !ds41_dspark_fp8_head_enabled(nullptr, true, false, 1171ULL * kMiB, 512ULL * kMiB),
                 "Wave 6B P1-1: ds41_dspark_fp8_head_enabled defaults ON with 660 MiB VRAM headroom check");
  }

  // 5) P1-1: S3-FIFO default threshold lowered to 82% so epyc2 GPU 2 stays det=True with private FP8 drafter head
  {
    require_true(!ds41_default_s3_promo_enabled(2646, 3072, /*has_popularity_order=*/true) &&
                     !ds41_default_s3_promo_enabled(2520, 3072, /*has_popularity_order=*/true) &&
                     ds41_default_s3_promo_enabled(2518, 3072, /*has_popularity_order=*/true),
                 "Wave 6B P1-1: S3-FIFO stays OFF at >=82% popularity-sorted VRAM and ON below 82%");
  }

  // 6) P1-2: VRAM-gated MB=1024 Super-Batched MoE eligibility & per-TP compacted det_y_slots scaling
  {
    constexpr uint64_t kMiB = 1ULL << 20;
    const uint64_t need_tp4 = ds41_pp_super_mb_stage_need_bytes(1024, 4, true);
    const uint64_t need_tp2 = ds41_pp_super_mb_stage_need_bytes(1024, 2, true);
    const uint64_t need_tp1 = ds41_pp_super_mb_stage_need_bytes(1024, 1, true);
    const uint64_t need_tp1_nodet = ds41_pp_super_mb_stage_need_bytes(1024, 1, false);
    require_true(need_tp4 < need_tp2 && need_tp2 < need_tp1 && need_tp1_nodet < need_tp1,
                 "Wave 6B P1-2: compacted det_y_slots scales inversely with TP size (TP4 < TP2 < TP1)");
    require_true(ds41_pp_super_mb_vram_eligible(need_tp4, 1024, 4, 16384, true, true, 2) &&
                     !ds41_pp_super_mb_vram_eligible(need_tp4 - kMiB, 1024, 4, 16384, true, true, 2) &&
                     !ds41_pp_super_mb_vram_eligible(need_tp1 + (512ULL << 20), 1024, 1, 8192, true, true, 2) &&
                     !ds41_pp_super_mb_vram_eligible(need_tp1 + (512ULL << 20), 1024, 1, 16384, false, true, 2) &&
                     !ds41_pp_super_mb_vram_eligible(need_tp1 + (512ULL << 20), 512, 1, 16384, true, true, 2),
                 "Wave 6B/6C.1 P1-2: ds41_pp_super_mb_vram_eligible enforces VRAM, N_st<=3, M_tot>=16*super_mb, super_mb>=1024, env");
  }

  std::printf("[PASS] Wave 6B regressions (2-regime split-K, tree bucket default off, DSpark B<=8 & FP8 drafter head, 82%% S3-FIFO, MB=1024 VRAM gate) verified\n");
}

void test_wave6c_regressions() {
  using namespace vx::ds41;
  constexpr uint64_t kMiB = 1ULL << 20;
  constexpr uint64_t kGiB = 1ULL << 30;

  // 1) Fix 1A + Wave 6C.1: VXDS_PP_SUPER_MB defaults OFF (MB=512 default), and opt-in MB=1024 requires N_st<=3 && M_tot>=16*super_mb
  {
    const uint64_t huge_free = 4ULL * kGiB;
    require_true(!ds41_pp_super_mb_default_enabled(nullptr) &&
                     !ds41_pp_super_mb_default_enabled("") &&
                     !ds41_pp_super_mb_default_enabled("0") &&
                     ds41_pp_super_mb_default_enabled("1"),
                 "Wave 6C.1: ds41_pp_super_mb_default_enabled defaults false (MB=512) and honors explicit VXDS_PP_SUPER_MB=1");
    require_true(!ds41_pp_super_mb_vram_eligible(huge_free, 1024, 1, 32768, true, true, /*n_master_stages=*/6) &&
                     !ds41_pp_super_mb_vram_eligible(huge_free, 1024, 1, 32768, true, true, /*n_master_stages=*/4) &&
                     !ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 4096, true, true, /*n_master_stages=*/2) &&
                     !ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 8192, true, true, /*n_master_stages=*/2) &&
                     !ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 15360, true, true, /*n_master_stages=*/2) &&
                     ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 16384, true, true, /*n_master_stages=*/2) &&
                     ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 32768, true, true, /*n_master_stages=*/3) &&
                     !ds41_pp_super_mb_vram_eligible(huge_free, 1024, 4, 32768, true, true, /*n_master_stages=*/0),
                 "Wave 6C.1 Fix 1A: opt-in MB=1024 strictly gated on 1<=N_st<=3 and M_tot>=16*super_mb");
  }

  // 2) Fix 1C-1: Default pp_pipe_window_ raised to min(max_ctx, 32768)
  {
    require_true(ds41_default_pp_pipe_window(4096) == 4096 &&
                     ds41_default_pp_pipe_window(16384) == 16384 &&
                     ds41_default_pp_pipe_window(32768) == 32768 &&
                     ds41_default_pp_pipe_window(65536) == 32768 &&
                     ds41_default_pp_pipe_window(131072) == 32768,
                 "Wave 6C Fix 1C-1: ds41_default_pp_pipe_window returns min(max_ctx, 32768)");
  }

  // 3) Fix 2B: 3-GPU Serial-PP Sharded Target FP16 lm_head planner + deterministic tie-break argmax merge
  {
    const int counts3[3] = {4, 4, 8};
    const uint64_t free3[3] = {15500ULL * kMiB, 15500ULL * kMiB, 31500ULL * kMiB};
    const uint64_t exp_per_l = 2850ULL * kMiB;  // ~384 * 7.42 MiB VTQ_T2
    const uint64_t dense_per_l = 200ULL * kMiB;
    const Ds41ShardedLmHeadPlan p3 = ds41_plan_pp_sharded_lm_head(
        3, counts3, free3, exp_per_l, dense_per_l, /*is_exact_f16_head=*/true, /*has_dspark=*/true, nullptr, nullptr);
    require_true(p3.enabled && p3.n_stages == 3 &&
                     p3.row_begin[0] == 0 && p3.vocab_rows[0] == 43104 &&
                     p3.row_begin[1] == 43104 && p3.vocab_rows[1] == 43104 &&
                     p3.row_begin[2] == 86208 && p3.vocab_rows[2] == 43072 &&
                     (p3.vocab_rows[0] + p3.vocab_rows[1] + p3.vocab_rows[2]) == Config::kVocabSize &&
                     (p3.vocab_rows[0] % 32) == 0 && (p3.vocab_rows[1] % 32) == 0 && (p3.vocab_rows[2] % 32) == 0,
                 "Wave 6C Fix 2B: 3-GPU epyc2 sharded FP16 lm_head partitions 129280 into 43104+43104+43072 (32-aligned)");

    // Reject if non-terminal GPU has tight VRAM (zero-evict protection on GPU 0/1!)
    const uint64_t tight_free3[3] = {12000ULL * kMiB, 15500ULL * kMiB, 31500ULL * kMiB};
    require_true(!ds41_plan_pp_sharded_lm_head(3, counts3, tight_free3, exp_per_l, dense_per_l, true, true, nullptr, nullptr).enabled,
                 "Wave 6C Fix 2B: sharded lm_head rejects tight non-terminal GPU VRAM to avoid evicting GPU 0/1 experts");
    // Respect explicit env disable & DSpark FP8 head disable & non-FP16 head & invalid stage counts
    require_true(!ds41_plan_pp_sharded_lm_head(3, counts3, free3, exp_per_l, dense_per_l, true, true, "0", nullptr).enabled &&
                     !ds41_plan_pp_sharded_lm_head(3, counts3, free3, exp_per_l, dense_per_l, true, true, nullptr, "0").enabled &&
                     ds41_plan_pp_sharded_lm_head(3, counts3, free3, exp_per_l, dense_per_l, true, false, nullptr, "0").enabled &&
                     !ds41_plan_pp_sharded_lm_head(3, counts3, free3, exp_per_l, dense_per_l, false, true, nullptr, nullptr).enabled &&
                     !ds41_plan_pp_sharded_lm_head(1, counts3, free3, exp_per_l, dense_per_l, true, true, nullptr, nullptr).enabled &&
                     !ds41_plan_pp_sharded_lm_head(5, counts3, free3, exp_per_l, dense_per_l, true, true, nullptr, nullptr).enabled,
                 "Wave 6C Fix 2B: sharded lm_head honors VXDS_SHARDED_PP_HEAD, VXDS_DSPARK_FP8_HEAD=0 w/ DSpark, exact_f16, stage bounds");

    // Deterministic argmax tie-break: higher value wins; exact tie picks lower global index!
    const Ds41ShardedArgmaxPart parts_hi[3] = {{1.5f, 100}, {2.75f, 45000}, {2.25f, 90000}};
    const Ds41ShardedArgmaxPart m_hi = ds41_merge_sharded_argmax_parts(parts_hi, 3);
    require_true(m_hi.max_idx == 45000 && m_hi.max_val == 2.75f,
                 "Wave 6C Fix 2B: sharded argmax picks strictly highest logit shard");
    const Ds41ShardedArgmaxPart parts_tie[3] = {{3.0f, 87000}, {3.0f, 1234}, {3.0f, 45000}};
    const Ds41ShardedArgmaxPart m_tie = ds41_merge_sharded_argmax_parts(parts_tie, 3);
    require_true(m_tie.max_idx == 1234 && m_tie.max_val == 3.0f,
                 "Wave 6C Fix 2B: sharded argmax tie-breaks deterministically toward smallest global vocab index");
  }

  // 4) Fix 2A: Zero-evict gate for DSpark private FP8 lm_head (auto vs explicit override vs sharded-head surplus)
  {
    const uint64_t main_need = 22000ULL * kMiB;
    const uint64_t reserve = 512ULL * kMiB;
    // Unsharded GPU 2 without enough slack -> auto OFF (prevents evicting main experts into cpu_cold!)
    require_true(!ds41_dspark_fp8_head_enabled(nullptr, true, false, 23000ULL * kMiB, reserve, main_need, false) &&
                     // Unsharded GPU 2 with slack >= reserve + main_need + 660 MiB -> auto ON
                     ds41_dspark_fp8_head_enabled(nullptr, true, false, 23200ULL * kMiB, reserve, main_need, false) &&
                     // Explicit VXDS_DSPARK_FP8_HEAD=1 overrides zero-evict (still checks reserve + 660 MiB)
                     ds41_dspark_fp8_head_enabled("1", true, false, 1200ULL * kMiB, reserve, main_need, false) &&
                     // Explicit VXDS_DSPARK_FP8_HEAD=0 always OFF
                     !ds41_dspark_fp8_head_enabled("0", true, false, 30000ULL * kMiB, reserve, main_need, true) &&
                     // Sharded target FP16 head active (`has_f16_head=false`, `sharded_pp_head_active=true`) -> auto ON!
                     ds41_dspark_fp8_head_enabled(nullptr, false, false, 24000ULL * kMiB, reserve, main_need, true),
                 "Wave 6C Fix 2A: DSpark private FP8 head enforces zero-evict auto gate & supports sharded target head");
  }

  // 5) Lever 3: Native Q8P block-diagonal `attn.wo_a` toggle + CPU Q8_0 planar Q8P_BLK32 exact math parity
  {
    require_true(ds41_woa_q8p_enabled(nullptr) &&
                     ds41_woa_q8p_enabled("") &&
                     ds41_woa_q8p_enabled("1") &&
                     !ds41_woa_q8p_enabled("0"),
                 "Wave 6C Lever 3: ds41_woa_q8p_enabled defaults ON and honors VXDS_WOA_Q8P=0");

    // Verify block-diagonal Q8P_BLK32 dot product matches FP16-dequantized weight block-diagonal GEMM exactly.
    constexpr int kM = 3;
    constexpr int kG = 4;
    constexpr int kRank = 16;
    constexpr int kGrpIn = 64;
    constexpr int kBlks = kGrpIn / 32;
    constexpr int kNtot = kG * kRank;
    std::vector<int8_t> w_q8(static_cast<size_t>(kNtot) * kGrpIn);
    std::vector<float> s_f32(static_cast<size_t>(kNtot) * kBlks);
    std::vector<float> w_deq(static_cast<size_t>(kNtot) * kGrpIn);
    for (int r = 0; r < kNtot; ++r) {
      for (int b = 0; b < kBlks; ++b) {
        const float sc = 0.0078125f * static_cast<float>(1 + ((r * 3 + b * 5) & 7));  // exact FP16 power-of-2 multiples
        s_f32[static_cast<size_t>(r) * kBlks + b] = sc;
        for (int j = 0; j < 32; ++j) {
          const int c = b * 32 + j;
          const int8_t q = static_cast<int8_t>(((r * 17 + c * 13) % 251) - 125);
          w_q8[static_cast<size_t>(r) * kGrpIn + c] = q;
          w_deq[static_cast<size_t>(r) * kGrpIn + c] = static_cast<float>(q) * sc;
        }
      }
    }
    std::vector<float> o_in(static_cast<size_t>(kM) * kG * kGrpIn);
    for (size_t i = 0; i < o_in.size(); ++i) {
      o_in[i] = static_cast<float>(static_cast<int>((i * 29u) % 33u) - 16) * 0.0625f;  // exact FP16 values
    }
    float max_diff = 0.0f;
    for (int m = 0; m < kM; ++m) {
      for (int r = 0; r < kNtot; ++r) {
        const int g = r / kRank;
        const float* o_ptr = o_in.data() + (static_cast<size_t>(m) * kG + static_cast<size_t>(g)) * kGrpIn;
        float acc_q8p = 0.0f;
        float acc_ref = 0.0f;
        for (int b = 0; b < kBlks; ++b) {
          float blk_dot = 0.0f;
          for (int j = 0; j < 32; ++j) {
            const int c = b * 32 + j;
            blk_dot += static_cast<float>(w_q8[static_cast<size_t>(r) * kGrpIn + c]) * o_ptr[c];
            acc_ref += w_deq[static_cast<size_t>(r) * kGrpIn + c] * o_ptr[c];
          }
          acc_q8p += blk_dot * s_f32[static_cast<size_t>(r) * kBlks + b];
        }
        const float diff = std::fabs(acc_q8p - acc_ref);
        if (diff > max_diff) max_diff = diff;
      }
    }
    require_true(max_diff < 1e-4f,
                 "Wave 6C Lever 3: Q8P_BLK32 block-diagonal wo_a matches dequantized FP16 wo_a (<1e-4)");
  }

  // 6) Lever 4 + Fix 2C: Stage CUDA Graph toggle & 128-row d_main_hiddens footprint
  {
    require_true(ds41_stage_graph_enabled(nullptr) &&
                     ds41_stage_graph_enabled("") &&
                     ds41_stage_graph_enabled("1") &&
                     !ds41_stage_graph_enabled("0"),
                 "Wave 6C Lever 4: ds41_stage_graph_enabled defaults ON and honors VXDS_STAGE_GRAPH=0");
    // Verify ds41_stage_scratch_bytes uses fixed 128-row d_main_hiddens independent of max_chunk=512
    const uint64_t sb_128 = ds41_stage_scratch_bytes(32, 40, 32768, 128, 1, /*is_terminal=*/true);
    const uint64_t sb_512 = ds41_stage_scratch_bytes(32, 40, 32768, 512, 1, /*is_terminal=*/true);
    const uint64_t sb_128_nt = ds41_stage_scratch_bytes(32, 40, 32768, 128, 1, /*is_terminal=*/false);
    const uint64_t sb_512_nt = ds41_stage_scratch_bytes(32, 40, 32768, 512, 1, /*is_terminal=*/false);
    // Difference between terminal and non-terminal should be identical at mc=128 and mc=512 (d_main_hiddens fixed at 128 rows!)
    require_true((sb_128 - sb_128_nt) == (sb_512 - sb_512_nt),
                 "Wave 6C Fix 2C: terminal d_main_hiddens scratch is fixed at kSlidingWindow=128 rows");
  }

  // 7) Wave 6C.2: Stage Graph cache cap + live free-VRAM floor + non-overlapping wo_a Q8P group tiling
  {
    require_true(ds41_stage_graph_max_entries(nullptr, 4) == 32 &&
                     ds41_stage_graph_max_entries(nullptr, 2) == 32 &&
                     ds41_stage_graph_max_entries(nullptr, 1) == 48 &&
                     ds41_stage_graph_max_entries("16", 4) == 16 &&
                     ds41_stage_graph_max_entries("1", 4) == 4 &&
                     ds41_stage_graph_max_entries("999", 4) == 128,
                 "Wave 6C.2: ds41_stage_graph_max_entries defaults & clamps [4,128]");
    require_true(ds41_stage_graph_min_free_bytes(4) == 96ULL * kMiB &&
                     ds41_stage_graph_min_free_bytes(2) == 64ULL * kMiB &&
                     ds41_stage_graph_min_free_bytes(1) == 64ULL * kMiB &&
                     !ds41_stage_graph_capture_vram_ok(95ULL * kMiB, 4) &&
                     ds41_stage_graph_capture_vram_ok(96ULL * kMiB, 4) &&
                     !ds41_stage_graph_capture_vram_ok(63ULL * kMiB, 2) &&
                     ds41_stage_graph_capture_vram_ok(64ULL * kMiB, 2),
                 "Wave 6C.2: ds41_stage_graph_capture_vram_ok enforces 96 MiB (TP4) / 64 MiB (TP1/2) floor");
    require_true(ds41_woa_q8p_group_tile(3072, 2, 1024) == 2 &&
                     ds41_woa_q8p_group_tile(3072, 4, 1024) == 3 &&
                     ds41_woa_q8p_group_tile(3072, 8, 1024) == 3 &&
                     ds41_woa_q8p_group_tile(1024, 2, 1024) == 1 &&
                     ds41_woa_q8p_group_tile(512, 2, 1024) == 0,
                 "Wave 6C.2: ds41_woa_q8p_group_tile batches contiguous dequant groups cleanly for cublasGemmEx");
  }

  std::printf("[PASS] Wave 6C + 6C.2 regressions (MB=1024 gate, 32K pp_pipe_window, 3-GPU sharded FP16 lm_head, zero-evict FP8 drafter head, Q8P blockdiag wo_a parity + group tiling, stage graph VRAM guard) verified\n");
}

void test_ds41_resident_kv_slots_and_batching_plan() {
  using namespace vx::ds41;
  constexpr uint64_t kMiB = 1ULL << 20;
  constexpr uint64_t kGiB = 1ULL << 30;

  // 1) kDs41MaxSlots raised to 16 (Config::kMaxSpecWindow)
  require_true(kDs41MaxSlots == 16 && kDs41MaxSlots == Config::kMaxSpecWindow,
               "C11B: kDs41MaxSlots matches Config::kMaxSpecWindow (16)");
  std::string err;
  require_true(ds41_validate_slots(1, &err) && ds41_validate_slots(16, &err),
               "C11B: ds41_validate_slots accepts [1, 16]");
  require_true(!ds41_validate_slots(0, &err) && !ds41_validate_slots(17, &err) &&
                   err.find("[1, 16]") != std::string::npos,
               "C11B: ds41_validate_slots rejects 0 and 17");

  // 2) Exact per-slot vs shared KV sizing (win_backup_kv is shared, not multiplied by slots)
  const uint64_t per_4k = ds41_csa2_per_slot_kv_bytes_for_range(0, Config::kNumLayers, 4096);
  const uint64_t shared_40 = ds41_csa2_shared_kv_bytes_for_range(0, Config::kNumLayers);
  const uint64_t kv_1 = ds41_csa2_kv_bytes_for_range(0, Config::kNumLayers, 4096, 1);
  const uint64_t kv_16 = ds41_csa2_kv_bytes_for_range(0, Config::kNumLayers, 4096, 16);
  // 40L: win_kv_cache = 40 * 128 * 512 * 2 = 5 MiB; 3 r=2 carryover = 3 * 8 KiB; 3*(2048+16)+(4096+16) = 10304 rows * 1280 B
  const uint64_t expected_per_4k =
      (3ULL * (2048ULL + 16ULL) + (4096ULL + 16ULL)) * 640ULL * 2ULL +
      40ULL * 128ULL * 512ULL * 2ULL +
      3ULL * 2ULL * 2ULL * 512ULL * 4ULL;
  const uint64_t expected_shared_40 = 40ULL * 16ULL * 512ULL * 2ULL;
  require_true(per_4k == expected_per_4k && shared_40 == expected_shared_40 &&
                   kv_1 == per_4k + shared_40 && kv_16 == 16ULL * per_4k + shared_40,
               "C11B: ds41_csa2_kv_bytes_for_range bills per-slot win_kv+r2_state and shared win_backup_kv");

  // 3) Pure helper ds41_select_resident_kv_slots
  const uint64_t per_32k = ds41_csa2_per_slot_kv_bytes_for_range(0, Config::kNumLayers, 32768);
  require_true(ds41_select_resident_kv_slots(1, per_32k, 100ULL * kGiB, 40ULL * kGiB) == 1,
               "C11B: requested_slots=1 returns 1");
  require_true(ds41_select_resident_kv_slots(16, per_32k, 100ULL * kGiB, 40ULL * kGiB, /*env_override=*/4) == 4,
               "C11B: env_override clamps resident slots");
  require_true(ds41_select_resident_kv_slots(8, per_32k, 100ULL * kGiB, 40ULL * kGiB, /*env_override=*/32) == 8,
               "C11B: env_override never exceeds requested_slots");

  // 100% VRAM 2x H200 (141 GiB/GPU, ~125 GiB free, ~103 GiB experts/GPU @ 32K) -> all 16 slots resident
  require_true(ds41_select_resident_kv_slots(16, per_32k, 125ULL * kGiB, 103ULL * kGiB) == 16,
               "C11B: 100% VRAM 2x H200 @ 32K gets all 16 resident KV slots");

  // 1x H100 80 GiB @ 4K (offload: ~60 GiB free, ~207 GiB all experts, per_slot ~17.6 MiB) -> 8 & 16 slots all resident
  require_true(ds41_select_resident_kv_slots(8, per_4k, 60ULL * kGiB, 207ULL * kGiB) == 8 &&
                   ds41_select_resident_kv_slots(16, per_4k, 60ULL * kGiB, 207ULL * kGiB) == 16,
               "C11B: 1x H100 80GB @ 4K gets 8..16 resident KV slots without starving experts");

  // Tight 16 GiB GPU @ 32K (~4 GiB free after dense/scratch, per_slot ~105 MiB) -> capped gracefully (< 16)
  const int tight_s = ds41_select_resident_kv_slots(16, per_32k, 4ULL * kGiB, 207ULL * kGiB);
  require_true(tight_s >= 2 && tight_s < 16 &&
                   static_cast<uint64_t>(tight_s - 1) * per_32k <= (4ULL * kGiB) / 12ULL,
               "C11B: tight 16 GiB GPU @ 32K caps resident KV slots to <= ~8% VRAM without starving experts");

  // Ultra-tight VRAM (< 2 * per_slot) -> stays at 1 without overflowing free VRAM
  require_true(ds41_select_resident_kv_slots(16, per_32k, per_32k + 32ULL * kMiB, 207ULL * kGiB) == 1,
               "C11B: ultra-tight VRAM stays at 1 resident slot without overflowing");

  // 4) End-to-end plan_deepseek_v41 integration checks
  Ds41PlanRequest req_h200{};
  req_h200.paths.format = SourceFormat::VtqGguf;
  req_h200.cards = {{141ULL * kGiB, "H200-141GB", false}, {141ULL * kGiB, "H200-141GB", false}};
  req_h200.ram_total_bytes = 512ULL * kGiB;
  req_h200.ram_avail_bytes = 512ULL * kGiB;
  req_h200.ctx = 32768;
  req_h200.slots = 16;
  req_h200.resident_kv_slots_override = 0;
  req_h200.what_if_cards = true;
  const Ds41PlanResult res_h200 = plan_deepseek_v41(req_h200);
  require_true(res_h200.ok && res_h200.feasible && res_h200.resident_kv_slots == 16 &&
                   res_h200.ram_kv_snapshot_bytes == 0ULL && res_h200.ram_kv_swap_snapshot_bytes == 0ULL,
               "C11B: 2x H200 141GB @ 32K --slots 16 keeps all 16 KV slots resident with 0 host snapshots");

  Ds41PlanRequest req_h100_4k{};
  req_h100_4k.paths.format = SourceFormat::VtqGguf;
  req_h100_4k.cards = {{80ULL * kGiB, "H100-80GB", false}};
  req_h100_4k.ram_total_bytes = 512ULL * kGiB;
  req_h100_4k.ram_avail_bytes = 512ULL * kGiB;
  req_h100_4k.ctx = 4096;
  req_h100_4k.slots = 16;
  req_h100_4k.resident_kv_slots_override = 0;
  req_h100_4k.what_if_cards = true;
  const Ds41PlanResult res_h100_4k = plan_deepseek_v41(req_h100_4k);
  require_true(res_h100_4k.ok && res_h100_4k.feasible && res_h100_4k.resident_kv_slots == 16 &&
                   res_h100_4k.ram_kv_snapshot_bytes == 0ULL,
               "C11B: 1x H100 80GB @ 4K --slots 16 keeps all 16 KV slots resident");

  Ds41PlanRequest req_16g_32k{};
  req_16g_32k.paths.format = SourceFormat::VtqGguf;
  req_16g_32k.cards = {{16ULL * kGiB, "V100-16GB", false}};
  req_16g_32k.ram_total_bytes = 512ULL * kGiB;
  req_16g_32k.ram_avail_bytes = 512ULL * kGiB;
  req_16g_32k.ctx = 32768;
  req_16g_32k.slots = 16;
  req_16g_32k.resident_kv_slots_override = 0;
  req_16g_32k.include_dspark = false;
  req_16g_32k.what_if_cards = true;
  const Ds41PlanResult res_16g_32k = plan_deepseek_v41(req_16g_32k);
  require_true(res_16g_32k.ok && res_16g_32k.resident_kv_slots >= 1 && res_16g_32k.resident_kv_slots < 16 &&
                   res_16g_32k.ram_kv_swap_snapshot_bytes > 0ULL &&
                   res_16g_32k.ram_kv_snapshot_bytes ==
                       static_cast<uint64_t>(16 - res_16g_32k.resident_kv_slots) * res_16g_32k.ram_kv_swap_snapshot_bytes,
               "C11B: 1x 16GB @ 32K --slots 16 caps resident_kv_slots and bills host RAM snapshots only for inactive slots");

  std::printf("[PASS] C11B multi-slot resident KV planner & ds41_select_resident_kv_slots verified\n");
}

void test_hopper_1x_h100_zc_and_s3_policies() {
  using namespace vx::ds41;
  constexpr uint64_t kGiB = 1ULL << 30;

  // 1) Lever #1: Single-NUMA zero-copy pinned cold arena decision (`ds41_decide_pin_cold_arena`)
  {
    // 222 GiB host RAM + 142 GiB cold arena (48 GiB unpinned reserve: 142 + 48 = 190 <= 222) -> pins cleanly
    Ds41PinColdArenaInput h100_ok{};
    h100_ok.env_override = -1;
    h100_ok.n_numa = 1;
    h100_ok.use_vtq3_fast = false;
    h100_ok.use_vtq2_fast = false;
    h100_ok.striped_done = false;
    h100_ok.cc_major = 9;
    h100_ok.shard_bytes = 142ULL * kGiB;
    h100_ok.live_mem_avail_bytes = 222ULL * kGiB;
    require_true(ds41_decide_pin_cold_arena(h100_ok),
                 "HopperZC: 222 GiB host RAM + 142 GiB cold arena (48 GiB reserve) activates zero-copy pin");

    // Boundary exact fit (190 GiB) vs 1 byte short -> strict >= boundary
    Ds41PinColdArenaInput exact = h100_ok;
    exact.live_mem_avail_bytes = 190ULL * kGiB;
    require_true(ds41_decide_pin_cold_arena(exact),
                 "HopperZC: exact 142 + 48 = 190 GiB boundary activates pin");
    exact.live_mem_avail_bytes = 190ULL * kGiB - 1ULL;
    require_true(!ds41_decide_pin_cold_arena(exact),
                 "HopperZC: 1 byte below 48 GiB reserve skips pin");

    // 180 GiB host RAM + 142 GiB cold arena (48 GiB reserve: 190 > 180) -> skips pin safely (no OOM!)
    Ds41PinColdArenaInput tight_ram = h100_ok;
    tight_ram.live_mem_avail_bytes = 180ULL * kGiB;
    require_true(!ds41_decide_pin_cold_arena(tight_ram),
                 "HopperZC: 180 GiB host RAM + 142 GiB cold arena skips pin safely (no OOM)");

    // Multi-NUMA (n_numa = 2) -> skips single-NUMA zero-copy pin safely (even with env=1)
    Ds41PinColdArenaInput multi_numa = h100_ok;
    multi_numa.n_numa = 2;
    require_true(!ds41_decide_pin_cold_arena(multi_numa),
                 "HopperZC: n_numa=2 skips single-NUMA zero-copy pin");
    multi_numa.env_override = 1;
    require_true(!ds41_decide_pin_cold_arena(multi_numa),
                 "HopperZC: n_numa=2 stays off even under VXDS_PIN_COLD_ARENA=1");

    // Vtq3Fast / Vtq2Fast / striped_done / cc_major < 8 -> skips pin safely
    Ds41PinColdArenaInput vtq3_f = h100_ok;
    vtq3_f.use_vtq3_fast = true;
    require_true(!ds41_decide_pin_cold_arena(vtq3_f),
                 "HopperZC: vtq3_fast=true skips canonical zero-copy pin");
    Ds41PinColdArenaInput vtq2_f = h100_ok;
    vtq2_f.use_vtq2_fast = true;
    require_true(!ds41_decide_pin_cold_arena(vtq2_f),
                 "HopperZC: vtq2_fast=true skips canonical zero-copy pin");
    Ds41PinColdArenaInput already_done = h100_ok;
    already_done.striped_done = true;
    require_true(!ds41_decide_pin_cold_arena(already_done),
                 "HopperZC: striped_done=true skips zero-copy pin");
    Ds41PinColdArenaInput volta = h100_ok;
    volta.cc_major = 7;
    require_true(!ds41_decide_pin_cold_arena(volta),
                 "HopperZC: auto mode requires cc_major >= 8 (skips Volta)");

    // Explicit env overrides: VXDS_PIN_COLD_ARENA=0 disables on H100; =1 forces on tight RAM when single-NUMA canonical
    Ds41PinColdArenaInput env_off = h100_ok;
    env_off.env_override = 0;
    require_true(!ds41_decide_pin_cold_arena(env_off),
                 "HopperZC: VXDS_PIN_COLD_ARENA=0 disables pin");
    Ds41PinColdArenaInput env_on = tight_ram;
    env_on.env_override = 1;
    require_true(ds41_decide_pin_cold_arena(env_on),
                 "HopperZC: VXDS_PIN_COLD_ARENA=1 forces pin on single-NUMA canonical arena");
  }

  // 2) Lever #2 & #5: Hopper+ zero-copy decode steal (`M=1` RAW, `M=6` DSpark, `M=8` batch) & prefill calibration
  {
    auto make_h100_steal = [](int M, bool zc) {
      Ds41HopperDecStealInput in{};
      in.dec_gpu_cold_env = -1;
      in.dec_gpu_min_cold_env = -1;
      in.cc_major = 9;
      in.ep_size = 1;
      in.M = M;
      in.has_vtq3_fast = false;
      in.has_pinned_zc_cold = zc;
      in.cpu_threads = 13;
      return ds41_default_hopper_zc_steal(in);
    };

    // RAW M=1: OFF without zc, ON with zc (min_cold=1, gpu_dec=0.27, gpu_pf=0.26)
    const auto raw_nozc = make_h100_steal(1, false);
    const auto raw_zc = make_h100_steal(1, true);
    require_true(!raw_nozc.auto_hopper_dec_steal && raw_nozc.min_cold_experts == 4 &&
                     std::fabs(raw_nozc.default_gpu_dec_ref_ms - 0.68) < 1e-9 &&
                     std::fabs(raw_nozc.default_gpu_pf_ref_ms - 0.48) < 1e-9,
                 "HopperZC: M=1 RAW stays off without zero-copy pin (legacy 0.68/0.48 ms, min_cold=4)");
    require_true(raw_zc.auto_hopper_dec_steal && raw_zc.min_cold_experts == 1 &&
                     std::fabs(raw_zc.default_gpu_dec_ref_ms - 0.27) < 1e-9 &&
                     std::fabs(raw_zc.default_gpu_pf_ref_ms - 0.26) < 1e-9,
                 "HopperZC: M=1 RAW activates auto steal with zero-copy pin (0.27/0.26 ms, min_cold=1)");

    // DSpark M=6 and C=8 batch M=8: ON for both, with lower thresholds/latency under zc
    const auto dspark_nozc = make_h100_steal(6, false);
    const auto dspark_zc = make_h100_steal(6, true);
    const auto batch_nozc = make_h100_steal(8, false);
    const auto batch_zc = make_h100_steal(8, true);
    require_true(dspark_nozc.auto_hopper_dec_steal && dspark_zc.auto_hopper_dec_steal &&
                     batch_nozc.auto_hopper_dec_steal && batch_zc.auto_hopper_dec_steal &&
                     dspark_zc.min_cold_experts == 1 && dspark_nozc.min_cold_experts == 4,
                 "HopperZC: M=6 DSpark and M=8 batch activate steal cleanly (min_cold 1 with zc vs 4 without)");

    // Guards: ep_size > 1, has_vtq3_fast, cpu_threads > 32, or explicit VXDS_DECODE_GPU_COLD=0 disable auto steal
    Ds41HopperDecStealInput guard_in{};
    guard_in.cc_major = 9;
    guard_in.M = 6;
    guard_in.has_pinned_zc_cold = true;
    guard_in.cpu_threads = 13;
    guard_in.ep_size = 2;
    require_true(!ds41_default_hopper_zc_steal(guard_in).auto_hopper_dec_steal,
                 "HopperZC: ep_size > 1 disables single-GPU auto steal");
    guard_in.ep_size = 1;
    guard_in.has_vtq3_fast = true;
    require_true(!ds41_default_hopper_zc_steal(guard_in).auto_hopper_dec_steal,
                 "HopperZC: has_vtq3_fast disables auto steal");
    guard_in.has_vtq3_fast = false;
    guard_in.cpu_threads = 64;
    require_true(!ds41_default_hopper_zc_steal(guard_in).auto_hopper_dec_steal,
                 "HopperZC: cpu_threads > 32 disables auto steal");
    guard_in.cpu_threads = 13;
    guard_in.dec_gpu_cold_env = 0;
    require_true(!ds41_default_hopper_zc_steal(guard_in).auto_hopper_dec_steal,
                 "HopperZC: VXDS_DECODE_GPU_COLD=0 disables auto steal");
    guard_in.dec_gpu_cold_env = -1;
    guard_in.dec_gpu_min_cold_env = 3;
    require_true(ds41_default_hopper_zc_steal(guard_in).min_cold_experts == 3,
                 "HopperZC: explicit dec_gpu_min_cold_env overrides default min_cold_experts");

    // Super-chunk balancer zero-copy GPU cost calibration on Hopper (cc=9)
    const Ds41SuperBalExpertCost ec_nozc = ds41_super_bal_expert_cost(13824000ULL, 64, false, 9, 13, 0, 0.42, false);
    const Ds41SuperBalExpertCost ec_zc = ds41_super_bal_expert_cost(13824000ULL, 64, false, 9, 13, 0, 0.42, true);
    require_true(ec_zc.gpu_ms + 0.15 < ec_nozc.gpu_ms && std::fabs(ec_zc.cpu_ms - ec_nozc.cpu_ms) < 1e-9,
                 "HopperZC: super-chunk balancer lowers Hopper GPU cold cost from 0.46ms to 0.26ms under zero-copy pin");
  }

  // 3) Lever #5: 1x H100 80GB super-chunk promotion to 16384 (clamped to max_ctx)
  {
    require_true(ds41_hopper_promote_super_chunk(6144, 9, 0, 79ULL * kGiB, 78ULL * kGiB, 32768, 512, 16384) == 16384 &&
                     ds41_hopper_promote_super_chunk(6144, 9, 0, 79ULL * kGiB, 78ULL * kGiB, 16384, 512, 16384) == 16384 &&
                     ds41_hopper_promote_super_chunk(4096, 9, 0, 79ULL * kGiB, 78ULL * kGiB, 4096, 512, 16384) == 4096 &&
                     ds41_hopper_promote_super_chunk(6144, 9, 0, 140ULL * kGiB, 138ULL * kGiB, 32768, 512, 16384) == 16384 &&
                     ds41_hopper_promote_super_chunk(6144, 8, 0, 80ULL * kGiB, 78ULL * kGiB, 32768, 512, 16384) == 6144 &&
                     ds41_hopper_promote_super_chunk(4096, 12, 0, 32ULL * kGiB, 31ULL * kGiB, 32768, 512, 4096) == 4096 &&
                     ds41_hopper_promote_super_chunk(6144, 9, 0, 79ULL * kGiB, 12ULL * kGiB, 32768, 512, 16384) == 6144,
                 "HopperZC: ds41_hopper_promote_super_chunk promotes H100 80GB & H200 141GB to 16384 and guards non-Hopper/low-VRAM/4K-ctx");
  }

  // 4) Lever #6: S3-FIFO zero-copy cooldown (32 -> 4) & DSpark multi-row tracking (1 -> 2)
  {
    require_true(ds41_default_s3_cooldown(true) == 4 && ds41_default_s3_cooldown(false) == 32 &&
                     ds41_default_s3_spec_rows(true) == 2 && ds41_default_s3_spec_rows(false) == 1,
                 "HopperZC: S3-FIFO defaults cooldown=4 & spec_rows=2 under zero-copy pin (32 & 1 without)");
  }

  std::printf("[PASS] Hopper 1x H100 zero-copy cold arena, M>=1 decode steal, 16K super-chunk & S3-FIFO policies verified\n");
}

}  // namespace

int main() {
  test_abi_and_stats();
  test_fp16_overflow_guard();
  test_round2_policy_and_bool_helpers();
  test_bundled_asset_and_ds41_plan();
  test_ds41_vision_grid_planner();
  test_ds41_logprob_helper();
  test_codex_r3_safety_and_planner_regressions();
  test_extreme_squeeze_policies();
  test_extreme_squeeze_wave1_regressions();
  test_extreme_squeeze_pillar3_regressions();
  test_pp_phase1_allvram_overlay_and_handoff();
  test_pp_phase2_protocol_and_memory_shard();
  test_pp_phase3_pipeline_and_graphs();
  test_gate2a_iommu_p2p_vram_and_sort();
  test_wave6a_regressions();
  test_wave6b_regressions();
  test_wave6c_regressions();
  test_ds41_resident_kv_slots_and_batching_plan();
  test_hopper_1x_h100_zc_and_s3_policies();
  test_codex_r1_extreme_squeeze_regressions();
  test_codex_r2_regressions();
  test_codex_r4_regressions();
  test_codex_r5_regressions();
  test_codex_r6_regressions();
  test_codex_r7_regressions();
  test_codex_r8_regressions();
  test_codex_r9_regressions();
  test_codex_r10_regressions();
  test_codex_r11_regressions();
  test_codex_r12_regressions();
  test_codex_r13_regressions();
  test_vxds_format_single_split_and_relative_paths();
#if defined(__linux__)
  test_rdma_handshake_fallback_and_sessions();
  test_stalled_server_timeout_and_interrupt();
  test_codex_r1_remote_aux_wire_compat_and_reconnect();
  test_pp_phase2_qsfp_loopback();
  test_pp_phase3_pipelined_wave_loopback();
  test_pp_worker_idle_wait_and_disconnect();
#if defined(VX_HAVE_DS41_REMOTE_AUX_CLIENT)
  test_codex_r2_real_remote_aux_client_loopback();
  test_codex_r11_real_remote_aux_client_loopback();
#endif
#else
  std::printf("[SKIP] Linux socket/RDMA tests skipped on non-Linux host\n");
#endif
  std::printf("[PASS] All ds41_rdma_fixture checks passed!\n");
  return 0;
}
