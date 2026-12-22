#pragma once
// Dedicated 40GbE QSFP low-latency transport:
// - Wave 2: zero-copy sendmsg + TCP_NODELAY + TCP_QUICKACK + SO_BUSY_POLL=50.
// - Wave 3B: zero-dependency dlopen("libibverbs.so.1") RoCEv2 RC Queue-Pair RDMA with automatic
//   IPv4-mapped GID selection, 16 MiB TX/RX ring, inline small sends, and transparent TCP fallback.
// Supports both 2-node pipeline frames and Distributed Remote EP-Aux (e.g. 10.254.42.1 <-> 10.254.42.2).
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ds41/ds41_config.h"

namespace vx::ds41 {

enum class MsgType : uint32_t {
  Hello = 1,
  HelloAck = 2,
  ResetKv = 3,
  ResetKvAck = 4,
  ForwardReq = 5,
  ForwardResp = 6,
  Ping = 7,
  Pong = 8,
  Shutdown = 9,
  // Wave 2 Distributed 40GbE Remote EP-Aux messages
  AuxHello = 20,
  AuxCapsResp = 21,
  AuxLoadBegin = 22,
  AuxLoadBeginAck = 23,
  AuxLoadSlab = 24,
  AuxLoadEnd = 25,
  AuxLoadAck = 26,
  AuxExecReq = 27,
  AuxExecResp = 28,
  AuxPing = 29,
  AuxPong = 30,
  AuxShutdown = 31,
  // Wave 3B 40GbE RoCEv2 RDMA control handshake
  RdmaHandshake = 32,
  // Extreme Squeeze: pipelined activation slice preload during Phase-1 prefill (overlaps RDMA TX + worker H2D with Attention!)
  AuxPreloadX = 33,
  // 2-Node Pipeline Parallel (`--pp-peer` <-> `vx ds41-pp-worker`) over QsfpLink RoCEv2 (preserves MsgType 1..33 intact)
  PpCapsReq = 40,
  PpCapsResp = 41,
  PpLoadBegin = 42,
  PpLoadAck = 43,
  PpLoadTensor = 44,
  PpLoadEnd = 45,
  PpForwardReq = 46,
  PpForwardResp = 47,
  PpPrefillMbReq = 48,
  PpPrefillMbResp = 49,
  PpResetKv = 50,
  PpResetKvAck = 51,
  PpCommitReq = 52,
  PpCommitResp = 53,
  PpDraftInitReq = 54,
  PpDraftInitResp = 55,
  PpShutdown = 56,
};

struct alignas(8) FrameHeader {
  uint32_t magic;       // 0x51534650 ("QSFP")
  uint32_t type;        // MsgType
  uint64_t payload_bytes;
};
static_assert(sizeof(FrameHeader) == 16, "FrameHeader must be 16 bytes");

struct alignas(8) RdmaHandshakeMsg {
  uint32_t magic;       // 0x52444D41 ("RDMA")
  uint32_t status;      // 0 = local RDMA ready, != 0 = TCP fallback / failure code
  uint32_t qpn;
  uint32_t psn;
  uint16_t lid;
  uint8_t mtu;          // ibv_mtu enum value (1..5)
  uint8_t flags;        // bit 0: is_ethernet (RoCE), bit 1: is_roce_v2
  uint32_t rkey_rx;
  uint64_t raddr_rx;
  uint64_t buf_bytes;   // registered RX ring bytes (16 MiB)
  uint8_t gid[16];
};
static_assert(sizeof(RdmaHandshakeMsg) == 56, "RdmaHandshakeMsg must be 56 bytes");

struct alignas(8) ForwardReqMeta {
  int32_t start_pos;
  int32_t seqlen;
  int32_t flags;
  int32_t sampling_mode;
  float temperature;
  float top_p;
  uint64_t rng_seed;
  int32_t comp_len;
  int32_t topk_k;
  uint32_t csa2_flags;
  uint32_t reserved;
};
static_assert(sizeof(ForwardReqMeta) == 48, "ForwardReqMeta must be 48 bytes");

struct alignas(8) ForwardRespMeta {
  int32_t status;
  int32_t n_accepted;
  int32_t n_draft;
  uint32_t logits_count;
  int32_t accepted_ids[Config::kMaxSpecWindow];
  int32_t draft_ids[Config::kMaxSpecWindow];
  float draft_conf[Config::kMaxSpecWindow];
  double node1_compute_ms;
  float node1_layers_ms;
  float node1_head_ms;
  float node1_dspark_ms;
  uint32_t reserved0;
};
static_assert(sizeof(ForwardRespMeta) == 232, "ForwardRespMeta must be 232 bytes");

class QsfpLink {
 public:
  QsfpLink();
  ~QsfpLink();
  QsfpLink(const QsfpLink&) = delete;
  QsfpLink& operator=(const QsfpLink&) = delete;

  // Bind and listen once (for persistent multi-session worker daemons).
  // Passing port=0 binds an OS-assigned ephemeral port (query via local_listen_port()).
  bool bind_and_listen(const std::string& bind_ip, uint16_t port, std::string* err = nullptr);
  // Accept next master connection on an already-bound listener socket.
  bool accept_next(std::string* err = nullptr, std::string* peer_ip_out = nullptr);
  // Close only the active client socket and per-session RDMA state (keeping listen_fd_ alive).
  void close_client();

  // Convenience single-shot bind + listen + accept.
  bool listen_and_accept(const std::string& bind_ip, uint16_t port, std::string* err = nullptr);
  // Master side: connect to worker with retry up to timeout_ms.
  bool connect_to(const std::string& remote_ip, uint16_t port, int timeout_ms = 10000, std::string* err = nullptr);

  // Dynamically load libibverbs.so.1 (zero link-time dependency) and negotiate a RoCEv2 RC Queue-Pair
  // over the connected TCP control socket. Controlled by VXDS_RDMA (default 1; 0 forces TCP), optional
  // VXDS_RDMA_DEV and VXDS_RDMA_GID_IDX. On any failure or disablement on either side, cleanly logs a
  // 1-line fallback notice, tears down local RDMA state, and returns false while keeping TCP intact.
  bool try_upgrade_rdma(bool is_server, std::string* err = nullptr);

  void set_rdma_allowed(bool allowed) { rdma_allowed_ = allowed; }
  bool is_rdma() const;
  const char* transport_name() const;
  std::string transport_detail() const;

  // Configurable per-operation I/O timeout in milliseconds (default 30000 ms, overridable via
  // VXDS_REMOTE_AUX_TIMEOUT_MS; < 0 disables timeout while remaining interruptible via interrupt()).
  void set_io_timeout_ms(int timeout_ms) { io_timeout_ms_.store(timeout_ms, std::memory_order_relaxed); }
  int io_timeout_ms() const { return io_timeout_ms_.load(std::memory_order_relaxed); }

  // Thread-safe wakeup for cancellation / shutdown: marks link aborted and calls ::shutdown(sock, SHUT_RDWR)
  // without closing the fd out from under an active I/O thread.
  void interrupt();
  void abort() { interrupt(); }
  void clear_interrupt() { aborted_.store(false, std::memory_order_release); }
  bool is_aborted() const { return aborted_.load(std::memory_order_acquire); }

  void close();
  bool is_connected() const { return sock_.load(std::memory_order_acquire) >= 0; }
  bool is_listening() const { return listen_fd_.load(std::memory_order_acquire) >= 0; }
  uint16_t local_listen_port() const;

  bool send_frame(MsgType type, const void* payload, uint64_t nbytes, std::string* err = nullptr);
  // Zero-copy scatter send for FrameHeader + multiple buffers via RDMA ring or single sendmsg().
  bool send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err = nullptr);
  bool recv_frame(MsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err = nullptr);

  // Two-step zero-copy receive (lets callers stream payloads straight into pinned cudaMallocHost staging!).
  bool recv_header(FrameHeader* out_hdr, std::string* err = nullptr);
  bool recv_payload(void* dst, uint64_t nbytes, std::string* err = nullptr);

  // Measure round-trip latency and 40GbE throughput for a given payload size.
  bool run_ping_bench(int iters, uint64_t payload_bytes, double* avg_rtt_us, double* gbps, std::string* err = nullptr);

  struct RdmaState;  // Opaque per-session RoCEv2 RDMA state (defined in ds41_qsfp.cpp)

 private:
  static void tune_socket(int fd);
  bool send_all(const void* data, uint64_t nbytes, std::string* err);
  bool recv_all(void* data, uint64_t nbytes, std::string* err);
  bool tcp_send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err);
  bool tcp_send_frame(MsgType type, const void* payload, uint64_t nbytes, std::string* err);
  bool tcp_recv_header(FrameHeader* out_hdr, std::string* err);
  bool tcp_recv_payload(void* dst, uint64_t nbytes, std::string* err);
  bool tcp_recv_frame(MsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err);

  void teardown_rdma();
  bool rdma_send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err);
  bool rdma_recv_bytes(void* dst, uint64_t nbytes, int timeout_ms, std::string* err);

  std::atomic<int> listen_fd_{-1};
  std::atomic<int> sock_{-1};
  std::atomic<int> io_timeout_ms_{30000};
  std::atomic<bool> aborted_{false};
  bool rdma_allowed_ = true;

  std::unique_ptr<RdmaState> rdma_;
};

}  // namespace vx::ds41
