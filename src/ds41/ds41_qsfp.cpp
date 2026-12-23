#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "ds41/ds41_qsfp.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#if defined(__linux__)
#include <arpa/inet.h>
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#define VXDS_HAVE_IBV_HEADER 1
#else
#define VXDS_HAVE_IBV_HEADER 0
#endif
#else
#define VXDS_HAVE_IBV_HEADER 0
#endif

#if !VXDS_HAVE_IBV_HEADER
// Verified x86_64 Linux libibverbs.so.1 (IBVERBS_1.1 / rdma-core) binary ABI definitions.
// Used only when <infiniband/verbs.h> is not installed on the build host.
extern "C" {

struct ibv_device;
struct ibv_context;
struct ibv_pd;
struct ibv_mr;
struct ibv_mw;
struct ibv_mw_bind;
struct ibv_comp_channel;
struct ibv_cq;
struct ibv_srq;
struct ibv_qp;
struct ibv_ah;
struct ibv_async_event;
struct _compat_ibv_port_attr;

union ibv_gid {
  uint8_t raw[16];
  struct {
    uint64_t subnet_prefix;
    uint64_t interface_id;
  } global;
};

enum ibv_atomic_cap {
  IBV_ATOMIC_NONE = 0,
  IBV_ATOMIC_HCA = 1,
  IBV_ATOMIC_GLOB = 2
};

struct ibv_device_attr {
  char fw_ver[64];
  uint64_t node_guid;
  uint64_t sys_image_guid;
  uint64_t max_mr_size;
  uint64_t page_size_cap;
  uint32_t vendor_id;
  uint32_t vendor_part_id;
  uint32_t hw_ver;
  int max_qp;
  int max_qp_wr;
  unsigned int device_cap_flags;
  int max_sge;
  int max_sge_rd;
  int max_cq;
  int max_cqe;
  int max_mr;
  int max_pd;
  int max_qp_rd_atom;
  int max_ee_rd_atom;
  int max_res_rd_atom;
  int max_qp_init_rd_atom;
  int max_ee_init_rd_atom;
  enum ibv_atomic_cap atomic_cap;
  int max_ee;
  int max_rdd;
  int max_mw;
  int max_raw_ipv6_qp;
  int max_raw_ethy_qp;
  int max_mcast_grp;
  int max_mcast_qp_attach;
  int max_total_mcast_qp_attach;
  int max_ah;
  int max_fmr;
  int max_map_per_fmr;
  int max_srq;
  int max_srq_wr;
  int max_srq_sge;
  uint16_t max_pkeys;
  uint8_t local_ca_ack_delay;
  uint8_t phys_port_cnt;
};

enum ibv_mtu {
  IBV_MTU_256 = 1,
  IBV_MTU_512 = 2,
  IBV_MTU_1024 = 3,
  IBV_MTU_2048 = 4,
  IBV_MTU_4096 = 5
};

enum ibv_port_state {
  IBV_PORT_NOP = 0,
  IBV_PORT_DOWN = 1,
  IBV_PORT_INIT = 2,
  IBV_PORT_ARMED = 3,
  IBV_PORT_ACTIVE = 4,
  IBV_PORT_ACTIVE_DEFER = 5
};

enum {
  IBV_LINK_LAYER_UNSPECIFIED = 0,
  IBV_LINK_LAYER_INFINIBAND = 1,
  IBV_LINK_LAYER_ETHERNET = 2
};

struct ibv_port_attr {
  enum ibv_port_state state;
  enum ibv_mtu max_mtu;
  enum ibv_mtu active_mtu;
  int gid_tbl_len;
  uint32_t port_cap_flags;
  uint32_t max_msg_sz;
  uint32_t bad_pkey_cntr;
  uint32_t qkey_viol_cntr;
  uint16_t pkey_tbl_len;
  uint16_t lid;
  uint16_t sm_lid;
  uint8_t lmc;
  uint8_t max_vl_num;
  uint8_t sm_sl;
  uint8_t subnet_timeout;
  uint8_t init_type_reply;
  uint8_t active_width;
  uint8_t active_speed;
  uint8_t phys_state;
  uint8_t link_layer;
  uint8_t flags;
  uint16_t port_cap_flags2;
  uint32_t active_speed_ex;
};

enum ibv_wc_status {
  IBV_WC_SUCCESS = 0
};

enum ibv_wc_opcode {
  IBV_WC_SEND = 0,
  IBV_WC_RDMA_WRITE = 1,
  IBV_WC_RDMA_READ = 2,
  IBV_WC_COMP_SWAP = 3,
  IBV_WC_FETCH_ADD = 4,
  IBV_WC_BIND_MW = 5,
  IBV_WC_LOCAL_INV = 6,
  IBV_WC_TSO = 7,
  IBV_WC_RECV = 1 << 7,
  IBV_WC_RECV_RDMA_WITH_IMM = (1 << 7) + 1
};

enum ibv_wc_flags {
  IBV_WC_GRH = 1 << 0,
  IBV_WC_WITH_IMM = 1 << 1
};

struct ibv_wc {
  uint64_t wr_id;
  enum ibv_wc_status status;
  enum ibv_wc_opcode opcode;
  uint32_t vendor_err;
  uint32_t byte_len;
  union {
    uint32_t imm_data;
    uint32_t invalidated_rkey;
  };
  uint32_t qp_num;
  uint32_t src_qp;
  unsigned int wc_flags;
  uint16_t pkey_index;
  uint16_t slid;
  uint8_t sl;
  uint8_t dlid_path_bits;
};

enum ibv_access_flags {
  IBV_ACCESS_LOCAL_WRITE = 1 << 0,
  IBV_ACCESS_REMOTE_WRITE = 1 << 1,
  IBV_ACCESS_REMOTE_READ = 1 << 2
};

enum ibv_mw_type {
  IBV_MW_TYPE_1 = 1,
  IBV_MW_TYPE_2 = 2
};

struct ibv_pd {
  struct ibv_context* context;
  uint32_t handle;
};

struct ibv_mr {
  struct ibv_context* context;
  struct ibv_pd* pd;
  void* addr;
  size_t length;
  uint32_t handle;
  uint32_t lkey;
  uint32_t rkey;
};

struct ibv_global_route {
  union ibv_gid dgid;
  uint32_t flow_label;
  uint8_t sgid_index;
  uint8_t hop_limit;
  uint8_t traffic_class;
};

struct ibv_ah_attr {
  struct ibv_global_route grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t src_path_bits;
  uint8_t static_rate;
  uint8_t is_global;
  uint8_t port_num;
};

enum ibv_qp_type {
  IBV_QPT_RC = 2,
  IBV_QPT_UC = 3,
  IBV_QPT_UD = 4
};

struct ibv_qp_cap {
  uint32_t max_send_wr;
  uint32_t max_recv_wr;
  uint32_t max_send_sge;
  uint32_t max_recv_sge;
  uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
  void* qp_context;
  struct ibv_cq* send_cq;
  struct ibv_cq* recv_cq;
  struct ibv_srq* srq;
  struct ibv_qp_cap cap;
  enum ibv_qp_type qp_type;
  int sq_sig_all;
};

enum ibv_qp_attr_mask {
  IBV_QP_STATE = 1 << 0,
  IBV_QP_CUR_STATE = 1 << 1,
  IBV_QP_EN_SQD_ASYNC_NOTIFY = 1 << 2,
  IBV_QP_ACCESS_FLAGS = 1 << 3,
  IBV_QP_PKEY_INDEX = 1 << 4,
  IBV_QP_PORT = 1 << 5,
  IBV_QP_QKEY = 1 << 6,
  IBV_QP_AV = 1 << 7,
  IBV_QP_PATH_MTU = 1 << 8,
  IBV_QP_TIMEOUT = 1 << 9,
  IBV_QP_RETRY_CNT = 1 << 10,
  IBV_QP_RNR_RETRY = 1 << 11,
  IBV_QP_RQ_PSN = 1 << 12,
  IBV_QP_MAX_QP_RD_ATOMIC = 1 << 13,
  IBV_QP_ALT_PATH = 1 << 14,
  IBV_QP_MIN_RNR_TIMER = 1 << 15,
  IBV_QP_SQ_PSN = 1 << 16,
  IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 17,
  IBV_QP_PATH_MIG_STATE = 1 << 18,
  IBV_QP_CAP = 1 << 19,
  IBV_QP_DEST_QPN = 1 << 20
};

enum ibv_qp_state {
  IBV_QPS_RESET = 0,
  IBV_QPS_INIT = 1,
  IBV_QPS_RTR = 2,
  IBV_QPS_RTS = 3,
  IBV_QPS_SQD = 4,
  IBV_QPS_SQE = 5,
  IBV_QPS_ERR = 6
};

enum ibv_mig_state {
  IBV_MIG_MIGRATED = 0,
  IBV_MIG_REARM = 1,
  IBV_MIG_ARMED = 2
};

struct ibv_qp_attr {
  enum ibv_qp_state qp_state;
  enum ibv_qp_state cur_qp_state;
  enum ibv_mtu path_mtu;
  enum ibv_mig_state path_mig_state;
  uint32_t qkey;
  uint32_t rq_psn;
  uint32_t sq_psn;
  uint32_t dest_qp_num;
  unsigned int qp_access_flags;
  struct ibv_qp_cap cap;
  struct ibv_ah_attr ah_attr;
  struct ibv_ah_attr alt_ah_attr;
  uint16_t pkey_index;
  uint16_t alt_pkey_index;
  uint8_t en_sqd_async_notify;
  uint8_t sq_draining;
  uint8_t max_rd_atomic;
  uint8_t max_dest_rd_atomic;
  uint8_t min_rnr_timer;
  uint8_t port_num;
  uint8_t timeout;
  uint8_t retry_cnt;
  uint8_t rnr_retry;
  uint8_t alt_port_num;
  uint8_t alt_timeout;
  uint32_t rate_limit;
};

enum ibv_wr_opcode {
  IBV_WR_RDMA_WRITE = 0,
  IBV_WR_RDMA_WRITE_WITH_IMM = 1,
  IBV_WR_SEND = 2,
  IBV_WR_SEND_WITH_IMM = 3,
  IBV_WR_RDMA_READ = 4
};

enum ibv_send_flags {
  IBV_SEND_FENCE = 1 << 0,
  IBV_SEND_SIGNALED = 1 << 1,
  IBV_SEND_SOLICITED = 1 << 2,
  IBV_SEND_INLINE = 1 << 3
};

struct ibv_sge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};

struct ibv_send_wr {
  uint64_t wr_id;
  struct ibv_send_wr* next;
  struct ibv_sge* sg_list;
  int num_sge;
  enum ibv_wr_opcode opcode;
  unsigned int send_flags;
  union {
    uint32_t imm_data;
    uint32_t invalidate_rkey;
  };
  union {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
    struct {
      uint64_t remote_addr;
      uint64_t compare_add;
      uint64_t swap;
      uint32_t rkey;
    } atomic;
    struct {
      struct ibv_ah* ah;
      uint32_t remote_qpn;
      uint32_t remote_qkey;
    } ud;
  } wr;
  union {
    struct {
      uint32_t remote_srqn;
    } xrc;
  } qp_type;
  union {
    struct {
      struct ibv_mw* mw;
      uint32_t rkey;
      struct {
        struct ibv_mr* mr;
        uint64_t addr;
        uint64_t length;
        unsigned int mw_access_flags;
      } bind_info;
    } bind_mw;
    struct {
      void* hdr;
      uint16_t hdr_sz;
      uint16_t mss;
    } tso;
  };
};

struct ibv_recv_wr {
  uint64_t wr_id;
  struct ibv_recv_wr* next;
  struct ibv_sge* sg_list;
  int num_sge;
};

struct ibv_cq {
  struct ibv_context* context;
  struct ibv_comp_channel* channel;
  void* cq_context;
  uint32_t handle;
  int cqe;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  uint32_t comp_events_completed;
  uint32_t async_events_completed;
};

struct ibv_qp {
  struct ibv_context* context;
  void* qp_context;
  struct ibv_pd* pd;
  struct ibv_cq* send_cq;
  struct ibv_cq* recv_cq;
  struct ibv_srq* srq;
  uint32_t handle;
  uint32_t qp_num;
  enum ibv_qp_state state;
  enum ibv_qp_type qp_type;
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  uint32_t events_completed;
};

struct ibv_context_ops {
  int (*_compat_query_device)(struct ibv_context* context, struct ibv_device_attr* device_attr);
  int (*_compat_query_port)(struct ibv_context* context, uint8_t port_num, struct _compat_ibv_port_attr* port_attr);
  void* (*_compat_alloc_pd)(void);
  void* (*_compat_dealloc_pd)(void);
  void* (*_compat_reg_mr)(void);
  void* (*_compat_rereg_mr)(void);
  void* (*_compat_dereg_mr)(void);
  struct ibv_mw* (*alloc_mw)(struct ibv_pd* pd, enum ibv_mw_type type);
  int (*bind_mw)(struct ibv_qp* qp, struct ibv_mw* mw, struct ibv_mw_bind* mw_bind);
  int (*dealloc_mw)(struct ibv_mw* mw);
  void* (*_compat_create_cq)(void);
  int (*poll_cq)(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc);
  int (*req_notify_cq)(struct ibv_cq* cq, int solicited_only);
  void* (*_compat_cq_event)(void);
  void* (*_compat_resize_cq)(void);
  void* (*_compat_destroy_cq)(void);
  void* (*_compat_create_srq)(void);
  void* (*_compat_modify_srq)(void);
  void* (*_compat_query_srq)(void);
  void* (*_compat_destroy_srq)(void);
  int (*post_srq_recv)(struct ibv_srq* srq, struct ibv_recv_wr* recv_wr, struct ibv_recv_wr** bad_recv_wr);
  void* (*_compat_create_qp)(void);
  void* (*_compat_query_qp)(void);
  void* (*_compat_modify_qp)(void);
  void* (*_compat_destroy_qp)(void);
  int (*post_send)(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad_wr);
  int (*post_recv)(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad_recv_wr);
  void* (*_compat_create_ah)(void);
  void* (*_compat_destroy_ah)(void);
  void* (*_compat_attach_mcast)(void);
  void* (*_compat_detach_mcast)(void);
  void* (*_compat_async_event)(void);
};

struct ibv_context {
  struct ibv_device* device;
  struct ibv_context_ops ops;
  int cmd_fd;
  int async_fd;
  int num_comp_vectors;
  pthread_mutex_t mutex;
  void* abi_compat;
};

}  // extern "C"

inline int ibv_poll_cq(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc) {
  return cq->context->ops.poll_cq(cq, num_entries, wc);
}

inline int ibv_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad_wr) {
  return qp->context->ops.post_send(qp, wr, bad_wr);
}

inline int ibv_post_recv(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad_recv_wr) {
  return qp->context->ops.post_recv(qp, wr, bad_recv_wr);
}
#endif  // !VXDS_HAVE_IBV_HEADER

#if defined(__x86_64__)
// Compile-time ABI verification against x86_64 Linux libibverbs.so.1 (checked BOTH with & without <infiniband/verbs.h>!)
static_assert(sizeof(ibv_gid) == 16, "ibv_gid size mismatch");
static_assert(sizeof(ibv_sge) == 16, "ibv_sge size mismatch");
static_assert(sizeof(ibv_wc) == 48, "ibv_wc size mismatch");
static_assert(offsetof(ibv_wc, status) == 8, "ibv_wc::status offset mismatch");
static_assert(offsetof(ibv_wc, byte_len) == 20, "ibv_wc::byte_len offset mismatch");
static_assert(offsetof(ibv_wc, wc_flags) == 36, "ibv_wc::wc_flags offset mismatch");
static_assert(offsetof(ibv_device_attr, phys_port_cnt) == 227, "ibv_device_attr::phys_port_cnt offset mismatch");
static_assert(sizeof(ibv_device_attr) == 232, "ibv_device_attr size mismatch");
static_assert(offsetof(ibv_port_attr, lid) == 34, "ibv_port_attr::lid offset mismatch");
static_assert(offsetof(ibv_port_attr, link_layer) == 46, "ibv_port_attr::link_layer offset mismatch");
static_assert(sizeof(ibv_port_attr) >= 48, "ibv_port_attr size mismatch");
static_assert(offsetof(ibv_mr, lkey) == 36, "ibv_mr::lkey offset mismatch");
static_assert(offsetof(ibv_mr, rkey) == 40, "ibv_mr::rkey offset mismatch");
static_assert(offsetof(ibv_qp, qp_num) == 52, "ibv_qp::qp_num offset mismatch");
static_assert(offsetof(ibv_context, ops) == 8, "ibv_context::ops offset mismatch");
static_assert(offsetof(ibv_context_ops, poll_cq) == 88, "ibv_context_ops::poll_cq offset mismatch");
static_assert(offsetof(ibv_context_ops, post_send) == 200, "ibv_context_ops::post_send offset mismatch");
static_assert(offsetof(ibv_context_ops, post_recv) == 208, "ibv_context_ops::post_recv offset mismatch");
static_assert(offsetof(ibv_qp_attr, ah_attr) == 56, "ibv_qp_attr::ah_attr offset mismatch");
static_assert(offsetof(ibv_qp_attr, port_num) == 129, "ibv_qp_attr::port_num offset mismatch");
#endif  // __x86_64__
#endif  // __linux__

namespace vx::ds41 {

namespace {

inline constexpr uint32_t kFrameMagic = 0x51534650u;

int default_qsfp_io_timeout_ms() {
  if (const char* env = std::getenv("VXDS_REMOTE_AUX_TIMEOUT_MS"); env && *env) {
    char* endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp != env && *endp == '\0' && v > 0 && v <= 3600000L) {
      return static_cast<int>(v);
    }
  }
  return 30000;
}

#if defined(__linux__)

inline constexpr int kTcpPollSliceMs = 50;

bool tcp_wait_ready(int fd, const std::atomic<bool>& aborted, short events,
                    bool has_deadline, std::chrono::steady_clock::time_point deadline,
                    const char* op_name, std::string* err) {
  while (true) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op_name) + " interrupted";
      return false;
    }
    int slice_ms = kTcpPollSliceMs;
    if (has_deadline) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (err) *err = std::string(op_name) + " timeout";
        return false;
      }
      const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      if (rem_ms <= 0) {
        slice_ms = 1;
      } else if (rem_ms < slice_ms) {
        slice_ms = static_cast<int>(rem_ms);
      }
    }
    struct pollfd pfd {};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::poll(&pfd, 1, slice_ms);
    if (rc < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string(op_name) + " poll() failed: " + std::string(std::strerror(errno));
      return false;
    }
    if (rc == 0) {
      continue;
    }
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op_name) + " interrupted";
      return false;
    }
    if ((pfd.revents & POLLNVAL) != 0) {
      if (err) *err = std::string(op_name) + " socket closed";
      return false;
    }
    if ((pfd.revents & events) != 0) {
      return true;
    }
    if ((pfd.revents & (POLLERR | POLLHUP)) != 0) {
      if ((events & POLLIN) != 0) return true;
      if (err) *err = std::string(op_name) + " peer disconnected";
      return false;
    }
  }
}

bool tcp_send_all_with_deadline(int fd, const std::atomic<bool>& aborted,
                                const void* data, uint64_t nbytes,
                                bool has_deadline, std::chrono::steady_clock::time_point deadline,
                                std::string* err) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t off = 0;
  while (off < nbytes) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = "QSFP TCP send interrupted";
      return false;
    }
    const ssize_t n = ::send(fd, p + off, static_cast<size_t>(nbytes - off), MSG_NOSIGNAL | MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted.load(std::memory_order_acquire) ? "QSFP TCP send interrupted" : "send() peer closed";
      return false;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (!tcp_wait_ready(fd, aborted, POLLOUT, has_deadline, deadline, "QSFP TCP send", err)) {
        return false;
      }
      continue;
    }
    if (err) {
      *err = aborted.load(std::memory_order_acquire)
                 ? "QSFP TCP send interrupted"
                 : ("send() failed: " + std::string(std::strerror(errno)));
    }
    return false;
  }
  return true;
}

inline constexpr uint32_t kRdmaHandshakeMagic = 0x52444D41u;

inline constexpr uint32_t kRdmaSlots = 8u;                      // 8 pipelined ring slots
inline constexpr uint32_t kRdmaSlotBytes = 2u * 1024u * 1024u;  // 2 MiB per slot -> 16 MiB TX + 16 MiB RX
inline constexpr uint64_t kRdmaRingBytes = static_cast<uint64_t>(kRdmaSlots) * static_cast<uint64_t>(kRdmaSlotBytes);
inline constexpr uint64_t kRdmaTailBytes = 4096u;               // mlx4-safe dummy SGE tail for RQ & credit SEND
inline constexpr int kRdmaRecvDepth = 64;
inline constexpr int kRdmaSendDepth = 64;
inline constexpr int kRdmaCqDepth = 256;
inline constexpr int kRdmaMaxSqInflight = 48;
inline constexpr uint32_t kRdmaCreditFlushThresh = 2u;
inline constexpr uint32_t kImmCreditFlag = 0x80000000u;
inline constexpr uint64_t kWrIdCredit = 0xFF00ULL;
inline constexpr uint64_t kWrIdRecvBase = 0xAA00ULL;
inline constexpr uint32_t kProbeMagic = 0x56585244u;  // "VXRD"
inline constexpr int kDefaultBusyPollSpinUs = 5000;   // 5 ms tight busy-poll before yielding

// Wave 6C: Env-tunable active-decode RDMA busy-poll & tiered adaptive sleep (zero CPU burn during idle-wait!).
inline int rdma_busy_poll_spin_us() {
  static const int spin_us = []() {
    if (const char* e = std::getenv("VXDS_RDMA_BUSY_SPIN_US"); e && *e) {
      const int v = std::atoi(e);
      return (v < 0) ? 0 : ((v > 50000) ? 50000 : v);
    }
    return kDefaultBusyPollSpinUs;
  }();
  return spin_us;
}

inline unsigned int rdma_adaptive_sleep_us(int64_t elapsed_us) {
  static const int override_us = []() {
    if (const char* e = std::getenv("VXDS_RDMA_IDLE_SLEEP_US"); e && *e) {
      const int v = std::atoi(e);
      return (v <= 0) ? 1 : ((v > 1000) ? 1000 : v);
    }
    return -1;
  }();
  if (override_us > 0) return static_cast<unsigned int>(override_us);
  // Active decode wait (< 200 ms): 15 us low-jitter poll -> 50 us warm (< 2 s) -> 200 us deep idle (0% CPU burn!).
  if (elapsed_us < 200000) return 15u;
  if (elapsed_us < 2000000) return 50u;
  return 200u;
}

inline void rdma_cpu_pause() {
#if defined(__x86_64__) && !defined(_MSC_VER)
  asm volatile("pause" ::: "memory");
#endif
}

inline uint32_t ibv_mtu_to_bytes(uint8_t mtu) {
  switch (mtu) {
    case IBV_MTU_256: return 256u;
    case IBV_MTU_512: return 512u;
    case IBV_MTU_1024: return 1024u;
    case IBV_MTU_2048: return 2048u;
    case IBV_MTU_4096: return 4096u;
    default: return 1024u;
  }
}

template <typename Fn>
bool load_ibv_sym(void* handle, const char* name, Fn* out) {
  static_assert(sizeof(Fn) == sizeof(void*), "Function pointer size must match void*");
  void* p = nullptr;
#if defined(__GLIBC__)
  p = ::dlvsym(handle, name, "IBVERBS_1.1");
  if (!p) p = ::dlvsym(handle, name, "IBVERBS_1.0");
#endif
  if (!p) p = ::dlsym(handle, name);
  if (!p) return false;
  std::memcpy(out, &p, sizeof(p));
  return true;
}

struct IbvApi {
  void* lib = nullptr;
  bool loaded = false;
  std::string load_err;

  struct ibv_device** (*p_get_device_list)(int* num_devices) = nullptr;
  void (*p_free_device_list)(struct ibv_device** list) = nullptr;
  const char* (*p_get_device_name)(struct ibv_device* device) = nullptr;
  struct ibv_context* (*p_open_device)(struct ibv_device* device) = nullptr;
  int (*p_close_device)(struct ibv_context* context) = nullptr;
  int (*p_query_device)(struct ibv_context* context, struct ibv_device_attr* device_attr) = nullptr;
  int (*p_query_port)(struct ibv_context* context, uint8_t port_num, void* port_attr) = nullptr;
  int (*p_query_gid)(struct ibv_context* context, uint8_t port_num, int index, union ibv_gid* gid) = nullptr;
  struct ibv_pd* (*p_alloc_pd)(struct ibv_context* context) = nullptr;
  int (*p_dealloc_pd)(struct ibv_pd* pd) = nullptr;
  struct ibv_mr* (*p_reg_mr)(struct ibv_pd* pd, void* addr, size_t length, int access) = nullptr;
  int (*p_dereg_mr)(struct ibv_mr* mr) = nullptr;
  struct ibv_cq* (*p_create_cq)(struct ibv_context* context, int cqe, void* cq_context,
                                struct ibv_comp_channel* channel, int comp_vector) = nullptr;
  int (*p_destroy_cq)(struct ibv_cq* cq) = nullptr;
  struct ibv_qp* (*p_create_qp)(struct ibv_pd* pd, struct ibv_qp_init_attr* qp_init_attr) = nullptr;
  int (*p_modify_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask) = nullptr;
  int (*p_destroy_qp)(struct ibv_qp* qp) = nullptr;
  const char* (*p_wc_status_str)(enum ibv_wc_status status) = nullptr;

  IbvApi() {
    lib = ::dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      const char* e = ::dlerror();
      load_err = e ? e : "dlopen(libibverbs.so.1) failed";
      return;
    }
    const bool ok =
        load_ibv_sym(lib, "ibv_get_device_list", &p_get_device_list) &&
        load_ibv_sym(lib, "ibv_free_device_list", &p_free_device_list) &&
        load_ibv_sym(lib, "ibv_get_device_name", &p_get_device_name) &&
        load_ibv_sym(lib, "ibv_open_device", &p_open_device) &&
        load_ibv_sym(lib, "ibv_close_device", &p_close_device) &&
        load_ibv_sym(lib, "ibv_query_device", &p_query_device) &&
        load_ibv_sym(lib, "ibv_query_port", &p_query_port) &&
        load_ibv_sym(lib, "ibv_query_gid", &p_query_gid) &&
        load_ibv_sym(lib, "ibv_alloc_pd", &p_alloc_pd) &&
        load_ibv_sym(lib, "ibv_dealloc_pd", &p_dealloc_pd) &&
        load_ibv_sym(lib, "ibv_reg_mr", &p_reg_mr) &&
        load_ibv_sym(lib, "ibv_dereg_mr", &p_dereg_mr) &&
        load_ibv_sym(lib, "ibv_create_cq", &p_create_cq) &&
        load_ibv_sym(lib, "ibv_destroy_cq", &p_destroy_cq) &&
        load_ibv_sym(lib, "ibv_create_qp", &p_create_qp) &&
        load_ibv_sym(lib, "ibv_modify_qp", &p_modify_qp) &&
        load_ibv_sym(lib, "ibv_destroy_qp", &p_destroy_qp);
    (void)load_ibv_sym(lib, "ibv_wc_status_str", &p_wc_status_str);
    if (!ok) {
      load_err = "missing required IBVERBS_1.1 symbol in libibverbs.so.1";
      return;
    }
    loaded = true;
  }

  static const IbvApi& instance() {
    static const IbvApi kApi;
    return kApi;
  }
};

std::string read_sysfs_trimmed(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return {};
  std::string line;
  std::getline(ifs, line);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
    line.pop_back();
  }
  return line;
}

bool find_local_sock_ipv4_and_ifname(int sock_fd, uint32_t* out_ip_be, std::string* out_ip_str, std::string* out_ifname) {
  sockaddr_in sa {};
  socklen_t len = sizeof(sa);
  if (::getsockname(sock_fd, reinterpret_cast<sockaddr*>(&sa), &len) != 0 || sa.sin_family != AF_INET) {
    return false;
  }
  *out_ip_be = sa.sin_addr.s_addr;
  char ip_buf[INET_ADDRSTRLEN] = {};
  if (::inet_ntop(AF_INET, &sa.sin_addr, ip_buf, sizeof(ip_buf)) != nullptr) {
    *out_ip_str = ip_buf;
  }
  out_ifname->clear();
  struct ifaddrs* ifas = nullptr;
  if (::getifaddrs(&ifas) == 0 && ifas != nullptr) {
    for (struct ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
      if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET || !it->ifa_name) continue;
      const auto* sin = reinterpret_cast<const sockaddr_in*>(it->ifa_addr);
      if (sin->sin_addr.s_addr == sa.sin_addr.s_addr) {
        *out_ifname = it->ifa_name;
        break;
      }
    }
    ::freeifaddrs(ifas);
  }
  return true;
}

bool tcp_peer_closed(int fd) {
  if (fd < 0) return true;
  struct pollfd pfd {};
  pfd.fd = fd;
  pfd.events = POLLIN
#ifdef POLLRDHUP
               | POLLRDHUP
#endif
      ;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc < 0) return (errno != EINTR);
  if (rc == 0) return false;
  if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
#ifdef POLLRDHUP
  if ((pfd.revents & POLLRDHUP) != 0) return true;
#endif
  if ((pfd.revents & POLLIN) != 0) {
    char b = 0;
    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}

struct SelectedRdmaDev {
  struct ibv_context* ctx = nullptr;
  std::string dev_name;
  std::string gid_type;
  uint8_t port_num = 1;
  int gid_idx = 0;
  union ibv_gid gid {};
  struct ibv_port_attr port_attr {};
  bool is_ethernet = true;
  bool is_roce_v2 = false;
};

bool select_rdma_device_for_socket(const IbvApi& api, int sock_fd, SelectedRdmaDev* out, std::string* reason) {
  uint32_t local_ip_be = 0;
  std::string local_ip_str;
  std::string local_ifname;
  if (!find_local_sock_ipv4_and_ifname(sock_fd, &local_ip_be, &local_ip_str, &local_ifname)) {
    if (reason) *reason = "getsockname() failed on control socket";
    return false;
  }

  const char* env_dev = std::getenv("VXDS_RDMA_DEV");
  const bool has_forced_dev = (env_dev != nullptr && env_dev[0] != '\0');
  const char* env_gid = std::getenv("VXDS_RDMA_GID_IDX");
  int forced_gid_idx = -1;
  if (env_gid != nullptr && env_gid[0] != '\0') {
    char* endp = nullptr;
    const long v = std::strtol(env_gid, &endp, 10);
    if (endp != env_gid && *endp == '\0' && v >= 0 && v < 256) {
      forced_gid_idx = static_cast<int>(v);
    }
  }

  int num_devs = 0;
  struct ibv_device** dev_list = api.p_get_device_list(&num_devs);
  if (!dev_list || num_devs <= 0) {
    if (dev_list) api.p_free_device_list(dev_list);
    if (reason) *reason = "no RDMA devices available";
    return false;
  }

  struct Candidate {
    int score = 0;
    int dev_idx = -1;
    std::string dev_name;
    std::string gid_type;
    uint8_t port_num = 1;
    int gid_idx = 0;
    union ibv_gid gid {};
    struct ibv_port_attr port_attr {};
    bool is_ethernet = true;
    bool is_roce_v2 = false;
  };
  Candidate best {};

  for (int di = 0; di < num_devs; ++di) {
    const char* dname_c = api.p_get_device_name(dev_list[di]);
    if (!dname_c) continue;
    const std::string dname(dname_c);
    if (has_forced_dev && dname != env_dev) continue;

    struct ibv_context* ctx = api.p_open_device(dev_list[di]);
    if (!ctx) continue;

    struct ibv_device_attr dattr {};
    const int drc = api.p_query_device(ctx, &dattr);
    const int n_ports = (drc == 0 && dattr.phys_port_cnt > 0) ? static_cast<int>(dattr.phys_port_cnt) : 2;

    for (int p = 1; p <= n_ports; ++p) {
      struct ibv_port_attr pattr {};
      std::memset(&pattr, 0, sizeof(pattr));
      if (api.p_query_port(ctx, static_cast<uint8_t>(p), reinterpret_cast<void*>(&pattr)) != 0) continue;
      if (pattr.state != IBV_PORT_ACTIVE) continue;

      const int gid_len = std::min(pattr.gid_tbl_len, 256);
      if (gid_len <= 0) continue;
      const int idx_begin = (forced_gid_idx >= 0) ? forced_gid_idx : 0;
      const int idx_end = (forced_gid_idx >= 0) ? std::min(forced_gid_idx + 1, gid_len) : gid_len;

      for (int idx = idx_begin; idx < idx_end; ++idx) {
        union ibv_gid gid {};
        if (api.p_query_gid(ctx, static_cast<uint8_t>(p), idx, &gid) != 0) continue;
        bool all_zero = true;
        for (int b = 0; b < 16; ++b) {
          if (gid.raw[b] != 0u) {
            all_zero = false;
            break;
          }
        }
        if (all_zero) continue;

        bool is_v4_mapped = true;
        for (int b = 0; b < 10; ++b) {
          if (gid.raw[b] != 0u) {
            is_v4_mapped = false;
            break;
          }
        }
        if (gid.raw[10] != 0xFFu || gid.raw[11] != 0xFFu) is_v4_mapped = false;
        const bool tail_ip_match = (std::memcmp(gid.raw + 12, &local_ip_be, 4) == 0);
        const bool ipv4_match = is_v4_mapped && tail_ip_match;

        const std::string base = "/sys/class/infiniband/" + dname + "/ports/" + std::to_string(p) + "/gid_attrs/";
        const std::string ndev_str = read_sysfs_trimmed(base + "ndevs/" + std::to_string(idx));
        const std::string type_str = read_sysfs_trimmed(base + "types/" + std::to_string(idx));
        const bool ndev_match = (!local_ifname.empty() && !ndev_str.empty() && ndev_str == local_ifname);
        const bool is_v2 = (type_str.find("RoCE v2") != std::string::npos || type_str.find("v2") != std::string::npos);
        const bool is_eth = (pattr.link_layer == IBV_LINK_LAYER_ETHERNET || pattr.lid == 0);

        int score = 0;
        if (ipv4_match) score += 1000;
        else if (tail_ip_match) score += 250;
        if (ndev_match) score += 500;
        if (score > 0 && is_v2) score += 200;

        if (score == 0 && (has_forced_dev || forced_gid_idx >= 0)) {
          score = is_v2 ? 150 : 100;
          if (!is_eth && pattr.lid != 0) score += 50;
        }
        if (score == 0 && !is_eth && pattr.lid != 0 &&
            local_ifname.size() >= 2 && local_ifname[0] == 'i' && local_ifname[1] == 'b') {
          score = 300;
        }

        if (score > best.score) {
          best.score = score;
          best.dev_idx = di;
          best.dev_name = dname;
          best.gid_type = type_str.empty() ? (is_eth ? "RoCE" : "IB") : type_str;
          best.port_num = static_cast<uint8_t>(p);
          best.gid_idx = idx;
          best.gid = gid;
          best.port_attr = pattr;
          best.is_ethernet = is_eth;
          best.is_roce_v2 = is_v2;
        }
      }
    }

    api.p_close_device(ctx);
  }

  if (best.score <= 0 || best.dev_idx < 0) {
    api.p_free_device_list(dev_list);
    if (reason) {
      *reason = "no active RoCEv2/IB GID matching " + local_ip_str +
                (local_ifname.empty() ? "" : (" (" + local_ifname + ")"));
    }
    return false;
  }

  out->ctx = api.p_open_device(dev_list[best.dev_idx]);
  api.p_free_device_list(dev_list);
  if (!out->ctx) {
    if (reason) *reason = "ibv_open_device(" + best.dev_name + ") failed";
    return false;
  }
  out->dev_name = best.dev_name;
  out->gid_type = best.gid_type;
  out->port_num = best.port_num;
  out->gid_idx = best.gid_idx;
  out->gid = best.gid;
  out->port_attr = best.port_attr;
  out->is_ethernet = best.is_ethernet;
  out->is_roce_v2 = best.is_roce_v2;
  return true;
}

#endif  // __linux__

}  // namespace

struct QsfpLink::RdmaState {
  bool active = false;
  std::string detail;
#if defined(__linux__)
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* send_cq = nullptr;
  struct ibv_cq* recv_cq = nullptr;
  struct ibv_qp* qp = nullptr;
  struct ibv_mr* tx_mr = nullptr;
  struct ibv_mr* rx_mr = nullptr;
  uint8_t* tx_buf = nullptr;
  uint8_t* rx_buf = nullptr;

  uint32_t max_inline_bytes = 0;
  uint32_t peer_rkey_rx = 0;
  uint64_t peer_raddr_rx = 0;
  uint8_t active_mtu = IBV_MTU_1024;
  uint8_t local_port = 1;
  int local_gid_idx = 0;
  uint32_t local_psn = 0;
  bool is_ethernet = true;
  bool is_roce_v2 = false;
  std::string dev_name;

  // Pipelined 8-slot x 2 MiB TX/RX ring + credit flow control
  uint32_t tx_seq = 0;
  bool tx_slot_busy[kRdmaSlots] = {};
  uint32_t remote_credits = kRdmaSlots;
  uint32_t pending_credits_to_send = 0;
  int sq_inflight = 0;

  struct RxReady {
    uint32_t slot = 0;
    uint32_t len = 0;
  };
  RxReady rx_q[kRdmaSlots] = {};
  uint32_t rx_q_head = 0;
  uint32_t rx_q_tail = 0;
  uint32_t rx_q_count = 0;
  uint32_t rx_expected_slot = 0;

  bool rx_has_cur = false;
  uint32_t rx_cur_slot = 0;
  uint32_t rx_cur_off = 0;
  uint32_t rx_cur_len = 0;
#endif
};

#if defined(__linux__)
namespace {

bool rdma_post_one_recv(QsfpLink::RdmaState& r, uint64_t wr_id, std::string* err) {
  struct ibv_sge sge {};
  sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.rx_buf + kRdmaRingBytes));
  sge.length = 64u;  // valid 64B dummy SGE (ConnectX-3 mlx4 rejects num_sge == 0)
  sge.lkey = r.rx_mr->lkey;

  struct ibv_recv_wr wr {};
  wr.wr_id = wr_id;
  wr.next = nullptr;
  wr.sg_list = &sge;
  wr.num_sge = 1;

  struct ibv_recv_wr* bad_wr = nullptr;
  const int rc = ibv_post_recv(r.qp, &wr, &bad_wr);
  if (rc != 0) {
    if (err) *err = "ibv_post_recv() failed (rc=" + std::to_string(rc) + ")";
    return false;
  }
  return true;
}

int rdma_poll_send_cq_once(const IbvApi& api, QsfpLink::RdmaState& r, std::string* err) {
  if (r.sq_inflight <= 0) return 0;
  struct ibv_wc wcs[16];
  const int n = ibv_poll_cq(r.send_cq, 16, wcs);
  if (n < 0) {
    if (err) *err = "ibv_poll_cq(send_cq) failed";
    return -1;
  }
  for (int i = 0; i < n; ++i) {
    if (wcs[i].status != IBV_WC_SUCCESS) {
      if (err) {
        const char* st = api.p_wc_status_str ? api.p_wc_status_str(wcs[i].status) : "WC_ERR";
        *err = std::string("RDMA send WC error: ") + st + " (status=" +
               std::to_string(static_cast<int>(wcs[i].status)) +
               ", vendor_err=" + std::to_string(wcs[i].vendor_err) + ")";
      }
      return -1;
    }
    if (r.sq_inflight > 0) --r.sq_inflight;
    if (wcs[i].wr_id < kRdmaSlots) {
      r.tx_slot_busy[wcs[i].wr_id] = false;
    }
  }
  return n;
}

int rdma_poll_recv_cq_once(const IbvApi& api, QsfpLink::RdmaState& r, std::string* err) {
  struct ibv_wc wcs[16];
  const int n = ibv_poll_cq(r.recv_cq, 16, wcs);
  if (n < 0) {
    if (err) *err = "ibv_poll_cq(recv_cq) failed";
    return -1;
  }
  for (int i = 0; i < n; ++i) {
    if (wcs[i].status != IBV_WC_SUCCESS) {
      if (err) {
        const char* st = api.p_wc_status_str ? api.p_wc_status_str(wcs[i].status) : "WC_ERR";
        *err = std::string("RDMA recv WC error: ") + st + " (status=" +
               std::to_string(static_cast<int>(wcs[i].status)) + ")";
      }
      return -1;
    }
    if (!rdma_post_one_recv(r, wcs[i].wr_id, err)) return -1;
    if ((wcs[i].wc_flags & static_cast<unsigned int>(IBV_WC_WITH_IMM)) == 0u) {
      if (err) *err = "RDMA recv CQE missing immediate data";
      return -1;
    }
    const uint32_t imm = ntohl(wcs[i].imm_data);
    if ((imm & kImmCreditFlag) != 0u) {
      r.remote_credits += (imm & 0xFFu);
    } else {
      const uint32_t piggy = (imm >> 24) & 0x0Fu;
      r.remote_credits += piggy;
      const uint32_t slot = (imm >> 28) & 0x07u;
      const uint32_t len = (imm & 0x003FFFFFu) + 1u;
      if (slot != r.rx_expected_slot || len > kRdmaSlotBytes || r.rx_q_count >= kRdmaSlots) {
        if (err) {
          *err = "RDMA RX ring protocol violation (slot=" + std::to_string(slot) +
                 ", expected=" + std::to_string(r.rx_expected_slot) +
                 ", len=" + std::to_string(len) + ")";
        }
        return -1;
      }
      r.rx_q[r.rx_q_tail] = {slot, len};
      r.rx_q_tail = (r.rx_q_tail + 1u) & (kRdmaSlots - 1u);
      ++r.rx_q_count;
      r.rx_expected_slot = (r.rx_expected_slot + 1u) & (kRdmaSlots - 1u);
    }
  }
  return n;
}

bool rdma_wait_sq_room(const IbvApi& api, QsfpLink::RdmaState& r, int sock_fd,
                       const std::atomic<bool>& aborted,
                       int max_allowed_inflight, int timeout_ms, std::string* err) {
  if (aborted.load(std::memory_order_relaxed)) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = "RDMA send interrupted";
      return false;
    }
  }
  if (r.sq_inflight <= max_allowed_inflight) return true;
  const auto t0 = std::chrono::steady_clock::now();
  int iter = 0;
  bool idle_yield = false;
  while (r.sq_inflight > max_allowed_inflight) {
    if (aborted.load(std::memory_order_relaxed)) {
      if (aborted.load(std::memory_order_acquire)) {
        if (err) *err = "RDMA send interrupted";
        return false;
      }
    }
    if (rdma_poll_send_cq_once(api, r, err) < 0) return false;
    if (r.sq_inflight <= max_allowed_inflight) return true;
    if (!idle_yield) rdma_cpu_pause();
    if (idle_yield || (++iter & 255) == 0) {
      const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
      if (timeout_ms >= 0 && elapsed_us >= static_cast<int64_t>(timeout_ms) * 1000) {
        if (err) *err = "RDMA send completion timeout";
        return false;
      }
      if (elapsed_us >= rdma_busy_poll_spin_us()) {
        idle_yield = true;
        if (tcp_peer_closed(sock_fd)) {
          if (err) *err = aborted.load(std::memory_order_acquire) ? "RDMA send interrupted" : "RDMA peer disconnected";
          return false;
        }
        ::usleep(rdma_adaptive_sleep_us(elapsed_us));
      }
    }
  }
  return true;
}

bool rdma_flush_credits(const IbvApi& api, QsfpLink::RdmaState& r, int sock_fd,
                        const std::atomic<bool>& aborted, int timeout_ms, std::string* err) {
  while (r.pending_credits_to_send > 0u) {
    if (!rdma_wait_sq_room(api, r, sock_fd, aborted, kRdmaMaxSqInflight - 1, timeout_ms, err)) return false;
    const uint32_t n_cred = std::min<uint32_t>(r.pending_credits_to_send, 255u);
    r.pending_credits_to_send -= n_cred;

    struct ibv_sge sge {};
    sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.tx_buf + kRdmaRingBytes));
    sge.length = 4u;
    sge.lkey = r.tx_mr->lkey;

    struct ibv_send_wr wr {};
    wr.wr_id = kWrIdCredit;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND_WITH_IMM;
    wr.send_flags = static_cast<unsigned int>(IBV_SEND_SIGNALED);
    if (r.max_inline_bytes >= 4u) {
      wr.send_flags |= static_cast<unsigned int>(IBV_SEND_INLINE);
    }
    wr.imm_data = htonl(kImmCreditFlag | n_cred);

    struct ibv_send_wr* bad_wr = nullptr;
    const int rc = ibv_post_send(r.qp, &wr, &bad_wr);
    if (rc != 0) {
      if (err) *err = "ibv_post_send(credit) failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    ++r.sq_inflight;
    if (rdma_poll_send_cq_once(api, r, err) < 0) return false;
  }
  return true;
}

bool rdma_wait_tx_slot(const IbvApi& api, QsfpLink::RdmaState& r, int sock_fd,
                       const std::atomic<bool>& aborted,
                       uint32_t slot, int timeout_ms, std::string* err) {
  if (aborted.load(std::memory_order_relaxed)) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = "RDMA send interrupted";
      return false;
    }
  }
  if (!r.tx_slot_busy[slot] && r.remote_credits > 0u && r.sq_inflight < kRdmaMaxSqInflight) {
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  int iter = 0;
  bool idle_yield = false;
  while (r.tx_slot_busy[slot] || r.remote_credits == 0u || r.sq_inflight >= kRdmaMaxSqInflight) {
    if (aborted.load(std::memory_order_relaxed)) {
      if (aborted.load(std::memory_order_acquire)) {
        if (err) *err = "RDMA send interrupted";
        return false;
      }
    }
    if (rdma_poll_send_cq_once(api, r, err) < 0) return false;
    if (r.remote_credits == 0u) {
      if (rdma_poll_recv_cq_once(api, r, err) < 0) return false;
    }
    if (!r.tx_slot_busy[slot] && r.remote_credits > 0u && r.sq_inflight < kRdmaMaxSqInflight) {
      return true;
    }
    if (!idle_yield) rdma_cpu_pause();
    if (idle_yield || (++iter & 255) == 0) {
      const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
      if (timeout_ms >= 0 && elapsed_us >= static_cast<int64_t>(timeout_ms) * 1000) {
        if (err) *err = "RDMA TX credit/slot wait timeout";
        return false;
      }
      if (elapsed_us >= rdma_busy_poll_spin_us()) {
        idle_yield = true;
        if (tcp_peer_closed(sock_fd)) {
          if (err) *err = aborted.load(std::memory_order_acquire) ? "RDMA send interrupted" : "RDMA peer disconnected";
          return false;
        }
        ::usleep(rdma_adaptive_sleep_us(elapsed_us));
      }
    }
  }
  return true;
}

bool rdma_post_data_slot(const IbvApi& api, QsfpLink::RdmaState& r, uint32_t slot, uint32_t filled, std::string* err) {
  const uint32_t piggy = std::min<uint32_t>(r.pending_credits_to_send, 15u);
  r.pending_credits_to_send -= piggy;
  const uint32_t imm = (slot << 28) | (piggy << 24) | (filled - 1u);

  struct ibv_sge sge {};
  sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.tx_buf + static_cast<size_t>(slot) * kRdmaSlotBytes));
  sge.length = filled;
  sge.lkey = r.tx_mr->lkey;

  struct ibv_send_wr wr {};
  wr.wr_id = static_cast<uint64_t>(slot);
  wr.next = nullptr;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = static_cast<unsigned int>(IBV_SEND_SIGNALED);
  if (filled <= r.max_inline_bytes && r.max_inline_bytes > 0u) {
    wr.send_flags |= static_cast<unsigned int>(IBV_SEND_INLINE);
  }
  wr.imm_data = htonl(imm);
  wr.wr.rdma.remote_addr = r.peer_raddr_rx + static_cast<uint64_t>(slot) * kRdmaSlotBytes;
  wr.wr.rdma.rkey = r.peer_rkey_rx;

  struct ibv_send_wr* bad_wr = nullptr;
  const int rc = ibv_post_send(r.qp, &wr, &bad_wr);
  if (rc != 0) {
    if (err) *err = "ibv_post_send(RDMA_WRITE_WITH_IMM) failed (rc=" + std::to_string(rc) + ")";
    return false;
  }
  r.tx_slot_busy[slot] = true;
  ++r.sq_inflight;
  --r.remote_credits;
  r.tx_seq = (r.tx_seq + 1u) & (kRdmaSlots - 1u);
  if (rdma_poll_send_cq_once(api, r, err) < 0) return false;
  if (r.remote_credits <= 2u) {
    if (rdma_poll_recv_cq_once(api, r, err) < 0) return false;
  }
  return true;
}

}  // namespace
#endif  // __linux__

QsfpLink::QsfpLink() : io_timeout_ms_(default_qsfp_io_timeout_ms()) {}
QsfpLink::~QsfpLink() { close(); }

bool QsfpLink::is_rdma() const { return rdma_ != nullptr && rdma_->active; }

const char* QsfpLink::transport_name() const { return is_rdma() ? "RoCEv2 RDMA" : "TCP"; }

std::string QsfpLink::transport_detail() const {
  if (is_rdma() && !rdma_->detail.empty()) return rdma_->detail;
  return "TCP";
}

void QsfpLink::interrupt() {
  aborted_.store(true, std::memory_order_release);
#if defined(__linux__)
  const int fd = sock_.load(std::memory_order_acquire);
  if (fd >= 0) {
    (void)::shutdown(fd, SHUT_RDWR);
  }
#endif
}

uint16_t QsfpLink::local_listen_port() const {
#if defined(__linux__)
  const int lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd < 0) return 0;
  sockaddr_in addr {};
  socklen_t len = sizeof(addr);
  if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return 0;
  return ntohs(addr.sin_port);
#else
  return 0;
#endif
}

void QsfpLink::teardown_rdma() {
#if defined(__linux__)
  if (!rdma_) return;
  const auto& api = IbvApi::instance();
  if (api.loaded) {
    if (rdma_->qp) { api.p_destroy_qp(rdma_->qp); rdma_->qp = nullptr; }
    if (rdma_->send_cq) { api.p_destroy_cq(rdma_->send_cq); rdma_->send_cq = nullptr; }
    if (rdma_->recv_cq) { api.p_destroy_cq(rdma_->recv_cq); rdma_->recv_cq = nullptr; }
    if (rdma_->tx_mr) { api.p_dereg_mr(rdma_->tx_mr); rdma_->tx_mr = nullptr; }
    if (rdma_->rx_mr) { api.p_dereg_mr(rdma_->rx_mr); rdma_->rx_mr = nullptr; }
    if (rdma_->pd) { api.p_dealloc_pd(rdma_->pd); rdma_->pd = nullptr; }
    if (rdma_->ctx) { api.p_close_device(rdma_->ctx); rdma_->ctx = nullptr; }
  }
  if (rdma_->tx_buf) { std::free(rdma_->tx_buf); rdma_->tx_buf = nullptr; }
  if (rdma_->rx_buf) { std::free(rdma_->rx_buf); rdma_->rx_buf = nullptr; }
#endif
  rdma_.reset();
}

void QsfpLink::close_client() {
#if defined(__linux__)
  const int fd = sock_.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0) {
    // Signal peer immediately before tearing down RDMA QP so any idle recv_header() wakes cleanly.
    (void)::shutdown(fd, SHUT_RDWR);
  }
  teardown_rdma();
  if (fd >= 0) {
    ::close(fd);
  }
#else
  teardown_rdma();
#endif
}

void QsfpLink::close() {
  close_client();
#if defined(__linux__)
  const int lfd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
  if (lfd >= 0) {
    ::close(lfd);
  }
#endif
}

void QsfpLink::tune_socket(int fd) {
#if defined(__linux__)
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
  int busy_us = 50;
  ::setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us));
#endif
  int buf_sz = 16 * 1024 * 1024;
  ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
  ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
#else
  (void)fd;
#endif
}

bool QsfpLink::bind_and_listen(const std::string& bind_ip, uint16_t port, std::string* err) {
#if !defined(__linux__)
  (void)bind_ip;
  (void)port;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  close();
  clear_interrupt();
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
    return false;
  }
  listen_fd_.store(lfd, std::memory_order_release);
  int reuse = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_ip.empty() || bind_ip == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
    if (err) *err = "invalid bind IP: " + bind_ip;
    close();
    return false;
  }
  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (err) *err = "bind(" + bind_ip + ":" + std::to_string(port) + ") failed: " + std::string(std::strerror(errno));
    close();
    return false;
  }
  if (::listen(lfd, 8) != 0) {
    if (err) *err = "listen() failed: " + std::string(std::strerror(errno));
    close();
    return false;
  }
  return true;
#endif
}

bool QsfpLink::accept_next(std::string* err, std::string* peer_ip_out) {
#if !defined(__linux__)
  (void)peer_ip_out;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  close_client();
  const int lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd < 0) {
    if (err) *err = "accept_next() called before bind_and_listen()";
    return false;
  }
  sockaddr_in peer {};
  socklen_t peer_len = sizeof(peer);
  int accepted = -1;
  while (true) {
    if (!tcp_wait_ready(lfd, aborted_, POLLIN, false, {}, "QSFP accept", err)) {
      return false;
    }
    accepted = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (accepted < 0) {
      if (errno == EINTR) continue;
      if (err) *err = "accept() failed: " + std::string(std::strerror(errno));
      return false;
    }
    break;
  }
  sock_.store(accepted, std::memory_order_release);
  tune_socket(accepted);
  if (peer_ip_out) {
    char ip_buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, ip_buf, sizeof(ip_buf)) != nullptr) {
      *peer_ip_out = ip_buf;
    } else {
      peer_ip_out->clear();
    }
  }
  return true;
#endif
}

bool QsfpLink::listen_and_accept(const std::string& bind_ip, uint16_t port, std::string* err) {
  if (!bind_and_listen(bind_ip, port, err)) return false;
  if (!accept_next(err)) {
    close();
    return false;
  }
  return true;
}

bool QsfpLink::connect_to(const std::string& remote_ip, uint16_t port, int timeout_ms, std::string* err) {
#if !defined(__linux__)
  (void)remote_ip;
  (void)port;
  (void)timeout_ms;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  close();
  clear_interrupt();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
  while (true) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "connect(" + remote_ip + ":" + std::to_string(port) + ") interrupted";
      return false;
    }
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      if (err) *err = "socket() failed";
      return false;
    }
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, remote_ip.c_str(), &addr.sin_addr) != 1) {
      ::close(fd);
      if (err) *err = "invalid remote IP: " + remote_ip;
      return false;
    }
    const int orig_flags = ::fcntl(fd, F_GETFL, 0);
    if (orig_flags >= 0) {
      (void)::fcntl(fd, F_SETFL, orig_flags | O_NONBLOCK);
    }
    int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    int e = (rc == 0) ? 0 : errno;
    if (rc < 0 && e == EINPROGRESS) {
      std::string werr;
      if (!tcp_wait_ready(fd, aborted_, POLLOUT, true, deadline, "QSFP connect", &werr)) {
        const bool was_aborted = aborted_.load(std::memory_order_acquire);
        int so_err = 0;
        socklen_t so_len = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0 && so_err != 0) {
          e = so_err;
        }
        ::close(fd);
        if (was_aborted || std::chrono::steady_clock::now() >= deadline) {
          if (err) *err = "connect(" + remote_ip + ":" + std::to_string(port) + ") failed: " + werr;
          return false;
        }
        ::usleep(50000);  // 50 ms retry slice
        continue;
      }
      int so_err = 0;
      socklen_t so_len = sizeof(so_err);
      if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0 && so_err == 0) {
        rc = 0;
        e = 0;
      } else {
        rc = -1;
        e = (so_err != 0) ? so_err : ECONNREFUSED;
      }
    }
    if (rc == 0) {
      if (orig_flags >= 0) {
        (void)::fcntl(fd, F_SETFL, orig_flags);
      }
      sock_.store(fd, std::memory_order_release);
      tune_socket(fd);
      return true;
    }
    ::close(fd);
    if (std::chrono::steady_clock::now() >= deadline) {
      if (err) *err = "connect(" + remote_ip + ":" + std::to_string(port) + ") failed: " + std::string(std::strerror(e));
      return false;
    }
    ::usleep(50000);  // 50 ms retry slice
  }
#endif
}

bool QsfpLink::try_upgrade_rdma(bool is_server, std::string* err) {
#if !defined(__linux__)
  (void)is_server;
  if (err) *err = "RDMA requires Linux";
  return false;
#else
  const int fd = sock_.load(std::memory_order_acquire);
  if (fd < 0) {
    if (err) *err = "try_upgrade_rdma() called on disconnected link";
    return false;
  }
  if (is_rdma()) return true;

  const int saved_tmo = io_timeout_ms();
  const int hs_tmo = (saved_tmo > 0) ? std::min(saved_tmo, 10000) : 10000;
  set_io_timeout_ms(hs_tmo);
  struct TmoGuard {
    QsfpLink* self;
    int tmo;
    ~TmoGuard() { self->set_io_timeout_ms(tmo); }
  } tmo_guard{this, saved_tmo};

  auto exchange_hs = [&](const RdmaHandshakeMsg& local_msg, RdmaHandshakeMsg* peer_msg, std::string* xerr) -> bool {
    MsgType mt {};
    std::vector<uint8_t> pay;
    if (is_server) {
      if (!tcp_recv_frame(&mt, &pay, xerr) || mt != MsgType::RdmaHandshake || pay.size() != sizeof(RdmaHandshakeMsg)) {
        if (xerr && xerr->empty()) *xerr = "invalid peer RdmaHandshake frame";
        return false;
      }
      if (!tcp_send_frame(MsgType::RdmaHandshake, &local_msg, sizeof(local_msg), xerr)) return false;
    } else {
      if (!tcp_send_frame(MsgType::RdmaHandshake, &local_msg, sizeof(local_msg), xerr)) return false;
      if (!tcp_recv_frame(&mt, &pay, xerr) || mt != MsgType::RdmaHandshake || pay.size() != sizeof(RdmaHandshakeMsg)) {
        if (xerr && xerr->empty()) *xerr = "invalid peer RdmaHandshake frame";
        return false;
      }
    }
    std::memcpy(peer_msg, pay.data(), sizeof(RdmaHandshakeMsg));
    return true;
  };

  auto fallback = [&](const std::string& reason) -> bool {
    teardown_rdma();
    if (err) *err = reason;
    std::fprintf(stderr, "[ds41-qsfp] RDMA unavailable (%s); using TCP transport\n", reason.c_str());
    std::fflush(stderr);
    return false;
  };

  bool env_enabled = rdma_allowed_;
  if (const char* env_rdma = std::getenv("VXDS_RDMA"); env_rdma != nullptr && env_rdma[0] != '\0') {
    if (std::atoi(env_rdma) == 0) env_enabled = false;
  }

  RdmaHandshakeMsg local_hs {};
  local_hs.magic = kRdmaHandshakeMagic;
  local_hs.status = 1u;  // default: not ready
  std::string local_reason;

  const auto& api = IbvApi::instance();
  if (!env_enabled) {
    local_reason = "disabled (VXDS_RDMA=0)";
  } else if (!api.loaded) {
    local_reason = api.load_err.empty() ? "libibverbs.so.1 unavailable" : api.load_err;
  } else {
    SelectedRdmaDev sel {};
    if (!select_rdma_device_for_socket(api, fd, &sel, &local_reason)) {
      // local_reason populated
    } else {
      auto st = std::make_unique<RdmaState>();
      st->ctx = sel.ctx;
      st->dev_name = sel.dev_name;
      st->local_port = sel.port_num;
      st->local_gid_idx = sel.gid_idx;
      st->active_mtu = (sel.port_attr.active_mtu >= IBV_MTU_256 && sel.port_attr.active_mtu <= IBV_MTU_4096)
                           ? static_cast<uint8_t>(sel.port_attr.active_mtu)
                           : static_cast<uint8_t>(IBV_MTU_1024);
      st->is_ethernet = sel.is_ethernet;
      st->is_roce_v2 = sel.is_roce_v2;
      rdma_ = std::move(st);

      auto setup_local = [&]() -> bool {
        auto& r = *rdma_;
        r.pd = api.p_alloc_pd(r.ctx);
        if (!r.pd) { local_reason = "ibv_alloc_pd failed"; return false; }

        const size_t alloc_bytes = static_cast<size_t>(kRdmaRingBytes + kRdmaTailBytes);
        void* p_tx = nullptr;
        void* p_rx = nullptr;
        if (::posix_memalign(&p_tx, 4096, alloc_bytes) != 0 || ::posix_memalign(&p_rx, 4096, alloc_bytes) != 0) {
          if (p_tx) std::free(p_tx);
          if (p_rx) std::free(p_rx);
          local_reason = "posix_memalign(16 MiB) failed";
          return false;
        }
        r.tx_buf = static_cast<uint8_t*>(p_tx);
        r.rx_buf = static_cast<uint8_t*>(p_rx);
        std::memset(r.tx_buf, 0, alloc_bytes);
        std::memset(r.rx_buf, 0, alloc_bytes);

        const int mr_access = static_cast<int>(IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        r.tx_mr = api.p_reg_mr(r.pd, r.tx_buf, alloc_bytes, mr_access);
        r.rx_mr = api.p_reg_mr(r.pd, r.rx_buf, alloc_bytes, mr_access);
        if (!r.tx_mr || !r.rx_mr) {
          local_reason = "ibv_reg_mr(16 MiB) failed: " + std::string(std::strerror(errno)) + " (check ulimit -l)";
          return false;
        }

        r.send_cq = api.p_create_cq(r.ctx, kRdmaCqDepth, nullptr, nullptr, 0);
        r.recv_cq = api.p_create_cq(r.ctx, kRdmaCqDepth, nullptr, nullptr, 0);
        if (!r.send_cq || !r.recv_cq) {
          local_reason = "ibv_create_cq failed";
          return false;
        }

        const uint32_t try_inline[3] = {256u, 64u, 0u};
        for (uint32_t inl : try_inline) {
          struct ibv_qp_init_attr qinit {};
          qinit.send_cq = r.send_cq;
          qinit.recv_cq = r.recv_cq;
          qinit.qp_type = IBV_QPT_RC;
          qinit.sq_sig_all = 0;
          qinit.cap.max_send_wr = static_cast<uint32_t>(kRdmaSendDepth);
          qinit.cap.max_recv_wr = static_cast<uint32_t>(kRdmaRecvDepth);
          qinit.cap.max_send_sge = 1u;
          qinit.cap.max_recv_sge = 1u;
          qinit.cap.max_inline_data = inl;
          r.qp = api.p_create_qp(r.pd, &qinit);
          if (r.qp) {
            r.max_inline_bytes = std::min<uint32_t>(qinit.cap.max_inline_data, 256u);
            break;
          }
        }
        if (!r.qp) {
          local_reason = "ibv_create_qp(RC) failed";
          return false;
        }

        struct ibv_qp_attr attr {};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0u;
        attr.port_num = r.local_port;
        attr.qp_access_flags = static_cast<unsigned int>(IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        const int init_mask = static_cast<int>(IBV_QP_STATE) | static_cast<int>(IBV_QP_PKEY_INDEX) |
                              static_cast<int>(IBV_QP_PORT) | static_cast<int>(IBV_QP_ACCESS_FLAGS);
        if (api.p_modify_qp(r.qp, &attr, init_mask) != 0) {
          local_reason = "ibv_modify_qp(INIT) failed: " + std::string(std::strerror(errno));
          return false;
        }

        // Pre-post full Receive Queue BEFORE transitioning to RTR (eliminates RNR NAKs!)
        for (int i = 0; i < kRdmaRecvDepth; ++i) {
          if (!rdma_post_one_recv(r, kWrIdRecvBase + static_cast<uint64_t>(i), &local_reason)) {
            return false;
          }
        }

        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        r.local_psn = static_cast<uint32_t>((now_ns ^ (static_cast<uint64_t>(::getpid()) << 12) ^ r.qp->qp_num) & 0x00FFFFFFu);
        return true;
      };

      if (setup_local()) {
        local_hs.status = 0u;
        local_hs.qpn = rdma_->qp->qp_num;
        local_hs.psn = rdma_->local_psn;
        local_hs.lid = sel.port_attr.lid;
        local_hs.mtu = rdma_->active_mtu;
        local_hs.flags = static_cast<uint8_t>((rdma_->is_ethernet ? 1u : 0u) | (rdma_->is_roce_v2 ? 2u : 0u));
        local_hs.rkey_rx = rdma_->rx_mr->rkey;
        local_hs.raddr_rx = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(rdma_->rx_buf));
        local_hs.buf_bytes = kRdmaRingBytes;
        std::memcpy(local_hs.gid, sel.gid.raw, 16);
      } else {
        teardown_rdma();
      }
    }
  }

  // Phase 1: Exchange QP/GID/MR metadata over TCP control socket
  RdmaHandshakeMsg peer_hs {};
  std::string xerr;
  if (!exchange_hs(local_hs, &peer_hs, &xerr)) {
    return fallback("handshake phase1 TCP error: " + xerr);
  }
  if (local_hs.status != 0u) {
    return fallback(local_reason.empty() ? "local RDMA init failed" : local_reason);
  }
  if (peer_hs.magic != kRdmaHandshakeMagic || peer_hs.status != 0u || peer_hs.buf_bytes != kRdmaRingBytes) {
    return fallback("peer declined RDMA or buffer mismatch");
  }

  // Phase 2: Transition QP INIT -> RTR -> RTS and synchronize over TCP
  auto& r = *rdma_;
  r.peer_rkey_rx = peer_hs.rkey_rx;
  r.peer_raddr_rx = peer_hs.raddr_rx;
  const uint8_t neg_mtu = std::clamp<uint8_t>(std::min(local_hs.mtu, peer_hs.mtu),
                                              static_cast<uint8_t>(IBV_MTU_256),
                                              static_cast<uint8_t>(IBV_MTU_4096));
  r.active_mtu = neg_mtu;

  bool rts_ok = true;
  {
    struct ibv_qp_attr attr {};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = static_cast<enum ibv_mtu>(neg_mtu);
    attr.dest_qp_num = peer_hs.qpn;
    attr.rq_psn = peer_hs.psn;
    attr.max_dest_rd_atomic = 1u;
    attr.min_rnr_timer = 12u;
    attr.ah_attr.dlid = peer_hs.lid;
    attr.ah_attr.sl = 0u;
    attr.ah_attr.src_path_bits = 0u;
    attr.ah_attr.port_num = r.local_port;
    const bool use_grh = r.is_ethernet || ((peer_hs.flags & 1u) != 0u) || peer_hs.lid == 0u;
    if (use_grh) {
      attr.ah_attr.is_global = 1u;
      std::memcpy(attr.ah_attr.grh.dgid.raw, peer_hs.gid, 16);
      attr.ah_attr.grh.flow_label = 0u;
      attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(r.local_gid_idx);
      attr.ah_attr.grh.hop_limit = 64u;
      attr.ah_attr.grh.traffic_class = 0u;
    }
    const int rtr_mask = static_cast<int>(IBV_QP_STATE) | static_cast<int>(IBV_QP_AV) |
                         static_cast<int>(IBV_QP_PATH_MTU) | static_cast<int>(IBV_QP_DEST_QPN) |
                         static_cast<int>(IBV_QP_RQ_PSN) | static_cast<int>(IBV_QP_MAX_DEST_RD_ATOMIC) |
                         static_cast<int>(IBV_QP_MIN_RNR_TIMER);
    if (api.p_modify_qp(r.qp, &attr, rtr_mask) != 0) {
      local_reason = "ibv_modify_qp(RTR) failed: " + std::string(std::strerror(errno));
      rts_ok = false;
    }
  }
  if (rts_ok) {
    struct ibv_qp_attr attr {};
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14u;
    attr.retry_cnt = 7u;
    attr.rnr_retry = 7u;
    attr.sq_psn = r.local_psn;
    attr.max_rd_atomic = 1u;
    const int rts_mask = static_cast<int>(IBV_QP_STATE) | static_cast<int>(IBV_QP_TIMEOUT) |
                         static_cast<int>(IBV_QP_RETRY_CNT) | static_cast<int>(IBV_QP_RNR_RETRY) |
                         static_cast<int>(IBV_QP_SQ_PSN) | static_cast<int>(IBV_QP_MAX_QP_RD_ATOMIC);
    if (api.p_modify_qp(r.qp, &attr, rts_mask) != 0) {
      local_reason = "ibv_modify_qp(RTS) failed: " + std::string(std::strerror(errno));
      rts_ok = false;
    }
  }

  RdmaHandshakeMsg local_p2 {};
  local_p2.magic = kRdmaHandshakeMagic;
  local_p2.status = rts_ok ? 0u : 2u;
  RdmaHandshakeMsg peer_p2 {};
  if (!exchange_hs(local_p2, &peer_p2, &xerr)) {
    return fallback("handshake phase2 TCP error: " + xerr);
  }
  if (!rts_ok) {
    return fallback(local_reason);
  }
  if (peer_p2.magic != kRdmaHandshakeMagic || peer_p2.status != 0u) {
    return fallback("peer QP transition to RTS failed");
  }

  // Phase 3: Fast 16-byte RDMA wire connectivity probe (300 ms bounded) + TCP commit
  // Verifies end-to-end RoCEv2 packets actually traverse the fabric before committing!
  const auto probe_t0 = std::chrono::steady_clock::now();
  bool probe_ok = true;
  std::string probe_err;
  const uint32_t probe_tx[4] = {kProbeMagic, 1u, 2u, 3u};
  uint32_t probe_rx[4] = {};

  if (!is_server) {
    const uint32_t slot = r.tx_seq;
    if (!rdma_wait_tx_slot(api, r, fd, aborted_, slot, 300, &probe_err)) {
      probe_ok = false;
    } else {
      std::memcpy(r.tx_buf + static_cast<size_t>(slot) * kRdmaSlotBytes, probe_tx, sizeof(probe_tx));
      if (!rdma_post_data_slot(api, r, slot, static_cast<uint32_t>(sizeof(probe_tx)), &probe_err)) {
        probe_ok = false;
      } else if (!rdma_recv_bytes(probe_rx, sizeof(probe_rx), 300, &probe_err)) {
        probe_ok = false;
      } else if (std::memcmp(probe_rx, probe_tx, sizeof(probe_tx)) != 0) {
        probe_ok = false;
        probe_err = "RDMA probe payload mismatch";
      } else if (!rdma_wait_sq_room(api, r, fd, aborted_, 0, 300, &probe_err)) {
        probe_ok = false;
      }
    }
  } else {
    if (!rdma_recv_bytes(probe_rx, sizeof(probe_rx), 300, &probe_err)) {
      probe_ok = false;
    } else if (std::memcmp(probe_rx, probe_tx, sizeof(probe_tx)) != 0) {
      probe_ok = false;
      probe_err = "RDMA probe payload mismatch";
    } else {
      const uint32_t slot = r.tx_seq;
      if (!rdma_wait_tx_slot(api, r, fd, aborted_, slot, 300, &probe_err)) {
        probe_ok = false;
      } else {
        std::memcpy(r.tx_buf + static_cast<size_t>(slot) * kRdmaSlotBytes, probe_rx, sizeof(probe_rx));
        if (!rdma_post_data_slot(api, r, slot, static_cast<uint32_t>(sizeof(probe_rx)), &probe_err)) {
          probe_ok = false;
        } else if (!rdma_wait_sq_room(api, r, fd, aborted_, 0, 300, &probe_err)) {
          probe_ok = false;
        }
      }
    }
  }
  const double probe_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - probe_t0).count();

  RdmaHandshakeMsg local_p3 {};
  local_p3.magic = kRdmaHandshakeMagic;
  local_p3.status = probe_ok ? 0u : 3u;
  RdmaHandshakeMsg peer_p3 {};
  if (!exchange_hs(local_p3, &peer_p3, &xerr)) {
    return fallback("handshake phase3 TCP error: " + xerr);
  }
  if (!probe_ok) {
    return fallback("RoCEv2 probe failed: " + probe_err);
  }
  if (peer_p3.magic != kRdmaHandshakeMagic || peer_p3.status != 0u) {
    return fallback("peer RoCEv2 probe failed");
  }

  r.active = true;
  r.detail = "RoCEv2 RDMA (" + r.dev_name + ":" + std::to_string(static_cast<unsigned>(r.local_port)) +
             " gid=" + std::to_string(r.local_gid_idx) +
             " mtu=" + std::to_string(ibv_mtu_to_bytes(r.active_mtu)) +
             " inline=" + std::to_string(r.max_inline_bytes) + "B)";
  if (err) *err = r.detail;
  std::fprintf(stderr, "[ds41-qsfp] %s active (probe=%.1f us)\n", r.detail.c_str(), probe_us);
  std::fflush(stderr);
  return true;
#endif
}

bool QsfpLink::send_all(const void* data, uint64_t nbytes, std::string* err) {
#if !defined(__linux__)
  (void)data;
  (void)nbytes;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  const int fd = sock_.load(std::memory_order_acquire);
  if (fd < 0) {
    if (err) *err = "send() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};
  return tcp_send_all_with_deadline(fd, aborted_, data, nbytes, has_dl, deadline, err);
#endif
}

bool QsfpLink::recv_all(void* data, uint64_t nbytes, std::string* err) {
#if !defined(__linux__)
  (void)data;
  (void)nbytes;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  const int fd = sock_.load(std::memory_order_acquire);
  if (fd < 0) {
    if (err) *err = "recv() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};
  auto* p = static_cast<uint8_t*>(data);
  uint64_t off = 0;
  while (off < nbytes) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "QSFP TCP recv interrupted";
      return false;
    }
    const ssize_t n = ::recv(fd, p + off, static_cast<size_t>(nbytes - off), MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted_.load(std::memory_order_acquire) ? "QSFP TCP recv interrupted" : "recv() EOF";
      return false;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (!tcp_wait_ready(fd, aborted_, POLLIN, has_dl, deadline, "QSFP TCP recv", err)) {
        return false;
      }
      continue;
    }
    if (err) {
      *err = aborted_.load(std::memory_order_acquire)
                 ? "QSFP TCP recv interrupted"
                 : ("recv() failed: " + std::string(std::strerror(errno)));
    }
    return false;
  }
#ifdef TCP_QUICKACK
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  return true;
#endif
}

bool QsfpLink::tcp_send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err) {
#if !defined(__linux__)
  (void)type;
  (void)ptrs;
  (void)lens;
  (void)count;
  if (err) *err = "QsfpLink requires Linux";
  return false;
#else
  const int fd = sock_.load(std::memory_order_acquire);
  if (fd < 0) {
    if (err) *err = "sendmsg() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};

  uint64_t total = 0;
  for (int i = 0; i < count; ++i) total += lens[i];
  FrameHeader hdr {kFrameMagic, static_cast<uint32_t>(type), total};
  if (count <= 15) {
    struct iovec iov[16];
    iov[0].iov_base = &hdr;
    iov[0].iov_len = sizeof(hdr);
    for (int i = 0; i < count; ++i) {
      iov[i + 1].iov_base = const_cast<void*>(ptrs[i]);
      iov[i + 1].iov_len = static_cast<size_t>(lens[i]);
    }
    int cur = 0;
    const int nvec = count + 1;
    while (cur < nvec) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "QSFP TCP sendmsg interrupted";
        return false;
      }
      struct msghdr msg {};
      msg.msg_iov = &iov[cur];
      msg.msg_iovlen = static_cast<size_t>(nvec - cur);
      const ssize_t n = ::sendmsg(fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          if (!tcp_wait_ready(fd, aborted_, POLLOUT, has_dl, deadline, "QSFP TCP sendmsg", err)) {
            return false;
          }
          continue;
        }
        if (err) {
          *err = aborted_.load(std::memory_order_acquire)
                     ? "QSFP TCP sendmsg interrupted"
                     : ("sendmsg() failed: " + std::string(std::strerror(errno)));
        }
        return false;
      }
      if (n == 0) {
        if (err) *err = aborted_.load(std::memory_order_acquire) ? "QSFP TCP sendmsg interrupted" : "sendmsg() peer closed";
        return false;
      }
      size_t rem = static_cast<size_t>(n);
      while (cur < nvec && rem >= iov[cur].iov_len) {
        rem -= iov[cur].iov_len;
        ++cur;
      }
      if (cur < nvec && rem > 0) {
        iov[cur].iov_base = static_cast<uint8_t*>(iov[cur].iov_base) + rem;
        iov[cur].iov_len -= rem;
      }
    }
    return true;
  }
  if (!tcp_send_all_with_deadline(fd, aborted_, &hdr, sizeof(hdr), has_dl, deadline, err)) return false;
  for (int i = 0; i < count; ++i) {
    if (lens[i] > 0 && !tcp_send_all_with_deadline(fd, aborted_, ptrs[i], lens[i], has_dl, deadline, err)) return false;
  }
  return true;
#endif
}

bool QsfpLink::tcp_send_frame(MsgType type, const void* payload, uint64_t nbytes, std::string* err) {
  const void* ptrs[1] = {payload};
  const uint64_t lens[1] = {nbytes};
  return tcp_send_frame_iov(type, ptrs, lens, nbytes > 0 ? 1 : 0, err);
}

bool QsfpLink::tcp_recv_header(FrameHeader* out_hdr, std::string* err) {
  FrameHeader hdr {};
  if (!recv_all(&hdr, sizeof(hdr), err)) return false;
  if (hdr.magic != kFrameMagic) {
    if (err) *err = "QSFP frame magic mismatch";
    return false;
  }
  *out_hdr = hdr;
  return true;
}

bool QsfpLink::tcp_recv_payload(void* dst, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  return recv_all(dst, nbytes, err);
}

bool QsfpLink::tcp_recv_frame(MsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err) {
  FrameHeader hdr {};
  if (!tcp_recv_header(&hdr, err)) return false;
  *out_type = static_cast<MsgType>(hdr.type);
  out_payload->resize(static_cast<size_t>(hdr.payload_bytes));
  if (hdr.payload_bytes > 0) {
    if (!tcp_recv_payload(out_payload->data(), hdr.payload_bytes, err)) return false;
  }
  return true;
}

bool QsfpLink::rdma_send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err) {
#if !defined(__linux__)
  (void)type;
  (void)ptrs;
  (void)lens;
  (void)count;
  if (err) *err = "RDMA requires Linux";
  return false;
#else
  auto& r = *rdma_;
  const auto& api = IbvApi::instance();

  uint64_t total_payload = 0;
  for (int i = 0; i < count; ++i) total_payload += lens[i];
  FrameHeader hdr {kFrameMagic, static_cast<uint32_t>(type), total_payload};

  // Virtual scatter cursor: segment 0 = FrameHeader, segments 1..count = ptrs[0..count-1]
  int seg = 0;
  uint64_t seg_off = 0;
  const int n_segs = count + 1;

  auto cur_seg_ptr = [&](int s) -> const uint8_t* {
    return (s == 0) ? reinterpret_cast<const uint8_t*>(&hdr) : static_cast<const uint8_t*>(ptrs[s - 1]);
  };
  auto cur_seg_len = [&](int s) -> uint64_t {
    return (s == 0) ? sizeof(hdr) : lens[s - 1];
  };

  const int fd = sock_.load(std::memory_order_acquire);
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const auto t0_total = std::chrono::steady_clock::now();
  auto rem_timeout_ms = [&]() -> int {
    if (tmo < 0) return -1;
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0_total)
                                .count();
    return static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(tmo) - elapsed_ms));
  };

  while (seg < n_segs) {
    if (aborted_.load(std::memory_order_relaxed)) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "RDMA send interrupted";
        return false;
      }
    }
    while (seg < n_segs && seg_off >= cur_seg_len(seg)) {
      ++seg;
      seg_off = 0;
    }
    if (seg >= n_segs) break;

    const uint32_t slot = r.tx_seq;
    if (!rdma_wait_tx_slot(api, r, fd, aborted_, slot, rem_timeout_ms(), err)) return false;

    uint8_t* dst = r.tx_buf + static_cast<size_t>(slot) * kRdmaSlotBytes;
    uint32_t filled = 0u;
    while (seg < n_segs && filled < kRdmaSlotBytes) {
      const uint64_t slen = cur_seg_len(seg);
      if (seg_off >= slen) {
        ++seg;
        seg_off = 0;
        continue;
      }
      const uint64_t avail = slen - seg_off;
      const uint32_t room = kRdmaSlotBytes - filled;
      const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(avail, room));
      std::memcpy(dst + filled, cur_seg_ptr(seg) + seg_off, take);
      filled += take;
      seg_off += take;
    }
    if (filled > 0u) {
      if (!rdma_post_data_slot(api, r, slot, filled, err)) return false;
    }
  }
  return true;
#endif
}

bool QsfpLink::rdma_recv_bytes(void* dst, uint64_t nbytes, int timeout_ms, std::string* err) {
#if !defined(__linux__)
  (void)dst;
  (void)nbytes;
  (void)timeout_ms;
  if (err) *err = "RDMA requires Linux";
  return false;
#else
  if (nbytes == 0) return true;
  auto& r = *rdma_;
  const auto& api = IbvApi::instance();
  const int fd = sock_.load(std::memory_order_acquire);
  auto* out = static_cast<uint8_t*>(dst);
  uint64_t rem = nbytes;
  const auto t0_total = std::chrono::steady_clock::now();
  const int64_t total_limit_us = (timeout_ms >= 0) ? (static_cast<int64_t>(timeout_ms) * 1000LL) : -1LL;
  auto rem_timeout_ms = [&]() -> int {
    if (timeout_ms < 0) return -1;
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0_total)
                                .count();
    return static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(timeout_ms) - elapsed_ms));
  };

  while (rem > 0) {
    if (aborted_.load(std::memory_order_relaxed)) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "RDMA recv interrupted";
        return false;
      }
    }
    if (!r.rx_has_cur) {
      if (r.rx_q_count == 0u) {
        const auto t0 = std::chrono::steady_clock::now();
        int iter = 0;
        bool idle_yield = false;
        while (r.rx_q_count == 0u) {
          if (aborted_.load(std::memory_order_relaxed)) {
            if (aborted_.load(std::memory_order_acquire)) {
              if (err) *err = "RDMA recv interrupted";
              return false;
            }
          }
          if (rdma_poll_recv_cq_once(api, r, err) < 0) return false;
          if (r.sq_inflight > 0) {
            if (rdma_poll_send_cq_once(api, r, err) < 0) return false;
          }
          if (r.rx_q_count > 0u) break;
          if (!idle_yield) rdma_cpu_pause();
          if (idle_yield || (++iter & 255) == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (total_limit_us >= 0) {
              const auto total_elapsed_us =
                  std::chrono::duration_cast<std::chrono::microseconds>(now - t0_total).count();
              if (total_elapsed_us >= total_limit_us) {
                if (err) *err = "RDMA recv timeout";
                return false;
              }
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count();
            if (elapsed_us >= rdma_busy_poll_spin_us()) {
              idle_yield = true;
              if (tcp_peer_closed(fd)) {
                if (err) *err = aborted_.load(std::memory_order_acquire) ? "RDMA recv interrupted" : "RDMA peer disconnected";
                return false;
              }
              ::usleep(rdma_adaptive_sleep_us(elapsed_us));
            }
          }
        }
      }
      const auto item = r.rx_q[r.rx_q_head];
      r.rx_q_head = (r.rx_q_head + 1u) & (kRdmaSlots - 1u);
      --r.rx_q_count;
      r.rx_cur_slot = item.slot;
      r.rx_cur_off = 0u;
      r.rx_cur_len = item.len;
      r.rx_has_cur = true;
    }

    const uint32_t avail = r.rx_cur_len - r.rx_cur_off;
    const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(rem, avail));
    const uint8_t* src = r.rx_buf + static_cast<size_t>(r.rx_cur_slot) * kRdmaSlotBytes + r.rx_cur_off;
    std::memcpy(out, src, take);
    out += take;
    rem -= take;
    r.rx_cur_off += take;

    if (r.rx_cur_off == r.rx_cur_len) {
      r.rx_has_cur = false;
      ++r.pending_credits_to_send;
      if (r.pending_credits_to_send >= kRdmaCreditFlushThresh) {
        if (!rdma_flush_credits(api, r, fd, aborted_, rem_timeout_ms(), err)) return false;
      }
    }
  }
  return true;
#endif
}

bool QsfpLink::send_frame(MsgType type, const void* payload, uint64_t nbytes, std::string* err) {
  const void* ptrs[1] = {payload};
  const uint64_t lens[1] = {nbytes};
  return send_frame_iov(type, ptrs, lens, nbytes > 0 ? 1 : 0, err);
}

bool QsfpLink::send_frame_iov(MsgType type, const void* const* ptrs, const uint64_t* lens, int count, std::string* err) {
  if (is_rdma()) return rdma_send_frame_iov(type, ptrs, lens, count, err);
  return tcp_send_frame_iov(type, ptrs, lens, count, err);
}

bool QsfpLink::recv_header(FrameHeader* out_hdr, std::string* err) {
  if (is_rdma()) {
    FrameHeader hdr {};
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    if (!rdma_recv_bytes(&hdr, sizeof(hdr), tmo, err)) return false;
    if (hdr.magic != kFrameMagic) {
      if (err) *err = "QSFP RDMA frame magic mismatch";
      return false;
    }
    *out_hdr = hdr;
    return true;
  }
  return tcp_recv_header(out_hdr, err);
}

bool QsfpLink::recv_payload(void* dst, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  if (is_rdma()) {
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    return rdma_recv_bytes(dst, nbytes, tmo, err);
  }
  return tcp_recv_payload(dst, nbytes, err);
}

bool QsfpLink::recv_frame(MsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err) {
  FrameHeader hdr {};
  if (!recv_header(&hdr, err)) return false;
  *out_type = static_cast<MsgType>(hdr.type);
  out_payload->resize(static_cast<size_t>(hdr.payload_bytes));
  if (hdr.payload_bytes > 0) {
    if (!recv_payload(out_payload->data(), hdr.payload_bytes, err)) return false;
  }
  return true;
}

bool QsfpLink::run_ping_bench(int iters, uint64_t payload_bytes, double* avg_rtt_us, double* gbps, std::string* err) {
  std::vector<uint8_t> tx(static_cast<size_t>(payload_bytes), 0xA5);
  std::vector<uint8_t> rx;
  for (int i = 0; i < 5; ++i) {
    MsgType mt {};
    if (!send_frame(MsgType::Ping, tx.data(), payload_bytes, err)) return false;
    if (!recv_frame(&mt, &rx, err) || mt != MsgType::Pong) return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    MsgType mt {};
    if (!send_frame(MsgType::Ping, tx.data(), payload_bytes, err)) return false;
    if (!recv_frame(&mt, &rx, err) || mt != MsgType::Pong) return false;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  *avg_rtt_us = total_us / std::max(iters, 1);
  const double total_bits = static_cast<double>(iters) * static_cast<double>(payload_bytes) * 8.0 * 2.0;
  *gbps = total_bits / (total_us * 1e3);
  return true;
}

}  // namespace vx::ds41
