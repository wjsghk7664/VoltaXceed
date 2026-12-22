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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#define VX_DS41_VISION_GRID_ONLY 1
#include "ds41/ds41_engine.h"
#include "ds41/ds41_plan.h"
#include "ds41/ds41_qsfp.h"
#include "ds41/ds41_remote_aux.h"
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

  // Monotonicity with --ctx and Codex R3/R5 P1-01 --slots (1 active GPU KV + (slots-1) steady host RAM snapshots + 1 swap-in-flight snapshot when slots>1, [1, 8])
  Ds41PlanRequest req_large_s4 = req_large;
  req_large_s4.slots = 4;
  const Ds41PlanResult res_large_s4 = plan_deepseek_v41(req_large_s4);
  const uint64_t snap_large = ds41_host_kv_snapshot_bytes(req_large.ctx, req_large.max_chunk, false);
  require_true(res_large_s4.ok && res_large_s4.gpus[0].kv_bytes == res_large.gpus[0].kv_bytes &&
                   res_large.ram_kv_snapshot_bytes == 0ULL && res_large.ram_kv_swap_snapshot_bytes == 0ULL &&
                   res_large_s4.ram_kv_snapshot_bytes == 3ULL * snap_large &&
                   res_large_s4.ram_kv_swap_snapshot_bytes == snap_large &&
                   res_large_s4.ram_required_bytes ==
                       res_large.ram_required_bytes + res_large_s4.ram_kv_snapshot_bytes +
                           res_large_s4.ram_kv_swap_snapshot_bytes,
               "P1-01(R3/R5): --slots 4 keeps 1 active GPU KV and budgets 3 steady + 1 swap host RAM snapshots");
  Ds41PlanRequest req_large_s8 = req_large;
  req_large_s8.slots = 8;
  const Ds41PlanResult res_large_s8 = plan_deepseek_v41(req_large_s8);
  require_true(res_large_s8.ok && res_large_s8.gpus[0].kv_bytes == res_large.gpus[0].kv_bytes &&
                   res_large_s8.ram_kv_snapshot_bytes == 7ULL * snap_large &&
                   res_large_s8.ram_kv_swap_snapshot_bytes == snap_large &&
                   res_large_s8.ram_required_bytes ==
                       res_large.ram_required_bytes + res_large_s8.ram_kv_snapshot_bytes +
                           res_large_s8.ram_kv_swap_snapshot_bytes,
               "P1-01(R3/R5): --slots 8 keeps 1 active GPU KV and budgets 7 steady + 1 swap host RAM snapshots");
  Ds41PlanRequest req_bad_s9 = req_large;
  req_bad_s9.slots = 9;
  const Ds41PlanResult res_bad_s9 = plan_deepseek_v41(req_bad_s9);
  require_true(!res_bad_s9.ok && res_bad_s9.error.find("[1, 8]") != std::string::npos,
               "P1-01(R3): --slots 9 must be rejected to match Ds41Backend [1, 8] limit");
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

    // 7b) Codex R5 P1-01: Peak concurrent swap-in-flight snapshot RAM (N snapshots during swap when slots > 1)
    //     VXDS_FORCE_PP=1, 8x32 GiB VRAM, 32 GiB RAM, ctx=524288, slots=8, chunk=512, --no-drafter:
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
      in.cpu_bin[nt] = 0.14 + 0.028 * static_cast<double>(nt);
      in.gpu_bin[nt % 4][nt] = 1.65 + 0.0025 * static_cast<double>(nt);
    }
    double wall_ms = 0.0;
    const int best_t = ds41_solve_super_chunk_cpu_nt(in, &wall_ms);
    require_true(best_t >= 4 && best_t <= kSuperBalMaxNt && wall_ms >= floor_pre - 1e-6,
                 "ExtremeSqueeze: super-chunk balancer returns bounded nt respecting remote floor");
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

    int eligible_layers = 0;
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
      const bool ok = ds41_is_backbone_graph_eligible(bi);
      if (Config::is_kv_source(l) || Config::is_index_source(l) || Config::engram_index(l) >= 0) {
        require_true(!ok, "ExtremeSqueeze: kv/index-source and Engram layers excluded from static Pre-MoE graph");
      } else {
        require_true(ok, "ExtremeSqueeze: non-index-source/non-Engram layers eligible even at 4K+ context");
        ++eligible_layers;
      }
    }
    require_true(eligible_layers == 31, "ExtremeSqueeze: exactly 31/40 backbone layers eligible for Pre-MoE CUDA Graph");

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
  test_vxds_format_single_split_and_relative_paths();
#if defined(__linux__)
  test_rdma_handshake_fallback_and_sessions();
  test_stalled_server_timeout_and_interrupt();
#else
  std::printf("[SKIP] Linux socket/RDMA tests skipped on non-Linux host\n");
#endif
  std::printf("[PASS] All ds41_rdma_fixture checks passed!\n");
  return 0;
}
