// Host-side Mistral 5 40GbE RemoteAux transport, framing, 3-tier ragged placement planner,
// asymmetric multi-GPU worker partitioner, and persistent async M5RemoteAuxClient.
// Zero CUDA dependencies: compiles cleanly in vxhost on both Linux (GCC/Clang) and Windows (MSVC /W4 /WX).
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "mistral5/mistral5_remote_aux.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_set>
#include <utility>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <arpa/inet.h>
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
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
#define VXM5_HAVE_IBV_HEADER 1
#else
#define VXM5_HAVE_IBV_HEADER 0
#endif
#else
#define VXM5_HAVE_IBV_HEADER 0
#endif

#if !VXM5_HAVE_IBV_HEADER
// Verified x86_64 Linux libibverbs.so.1 (IBVERBS_1.1 / rdma-core) binary ABI definitions.
// Used only when <infiniband/verbs.h> is not installed on the build host (zero link dependency).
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
#endif  // !VXM5_HAVE_IBV_HEADER

#if defined(__x86_64__)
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

namespace vx::mistral5 {

namespace {

constexpr uint32_t kFp16SafeMaxBits = 0x47000000u;  // +32768.0f in IEEE-754 binary32

inline void cpu_pause_hint() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  asm volatile("pause" ::: "memory");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#endif
}

inline uint16_t f32_to_f16_scalar_one(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32_scalar_one(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

bool fp32_safe_scalar(const float* src, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, src + i, sizeof(u));
    if ((u & 0x7FFFFFFFu) > kFp16SafeMaxBits) return false;
  }
  return true;
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2")))
bool fp32_safe_avx2(const float* src, size_t n) {
  const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i limit = _mm256_set1_epi32(static_cast<int>(kFp16SafeMaxBits));
  __m256i max_v = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0)), abs_mask);
    const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8)), abs_mask);
    const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16)), abs_mask);
    const __m256i v3 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 24)), abs_mask);
    max_v = _mm256_max_epi32(max_v, _mm256_max_epi32(_mm256_max_epi32(v0, v1), _mm256_max_epi32(v2, v3)));
    if (((i + 32) & 1023u) == 0u) {
      if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
    }
  }
  for (; i + 8 <= n; i += 8) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), abs_mask);
    max_v = _mm256_max_epi32(max_v, v0);
  }
  if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
  return fp32_safe_scalar(src + i, n - i);
}

__attribute__((target("avx2,f16c")))
void f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
  for (; i < n; ++i) dst[i] = f32_to_f16_scalar_one(src[i]);
}

__attribute__((target("avx2,f16c")))
void f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256 v = _mm256_cvtph_ps(h);
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < n; ++i) dst[i] = f16_to_f32_scalar_one(src[i]);
}

__attribute__((target("avx2")))
void vec_add_f32_avx2(float* dst, const float* src, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_loadu_ps(dst + i);
    const __m256 b = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
  }
  for (; i < n; ++i) dst[i] += src[i];
}
#endif

#if defined(_WIN32)
struct WsaInitGuard {
  WsaInitGuard() {
    WSADATA wsa{};
    (void)::WSAStartup(MAKEWORD(2, 2), &wsa);
  }
  ~WsaInitGuard() { (void)::WSACleanup(); }
};
void ensure_wsa_initialized() {
  static WsaInitGuard g;
  (void)g;
}
std::string last_sock_err() {
  return "WSA error " + std::to_string(::WSAGetLastError());
}
bool set_nonblocking(SOCKET fd, bool nb) {
  u_long mode = nb ? 1UL : 0UL;
  return ::ioctlsocket(fd, FIONBIO, &mode) == 0;
}
bool sock_wait_ready(SOCKET fd, const std::atomic<bool>& aborted, short events,
                     bool has_dl, std::chrono::steady_clock::time_point deadline,
                     const char* op, std::string* err) {
  while (true) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op) + " interrupted";
      return false;
    }
    int poll_ms = 200;
    if (has_dl) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (err) *err = std::string(op) + " timeout";
        return false;
      }
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      poll_ms = static_cast<int>(std::min<int64_t>(200, std::max<int64_t>(1, rem)));
    }
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::WSAPoll(&pfd, 1, poll_ms);
    if (rc > 0) return true;
    if (rc < 0) {
      if (err) *err = std::string(op) + " poll failed: " + last_sock_err();
      return false;
    }
  }
}
#elif defined(__linux__)
bool set_nonblocking(int fd, bool nb) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)) == 0;
}
bool sock_wait_ready(int fd, const std::atomic<bool>& aborted, short events,
                     bool has_dl, std::chrono::steady_clock::time_point deadline,
                     const char* op, std::string* err) {
  while (true) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op) + " interrupted";
      return false;
    }
    int poll_ms = 200;
    if (has_dl) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (err) *err = std::string(op) + " timeout";
        return false;
      }
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      poll_ms = static_cast<int>(std::min<int64_t>(200, std::max<int64_t>(1, rem)));
    }
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::poll(&pfd, 1, poll_ms);
    if (rc > 0) return true;
    if (rc < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string(op) + " poll failed: " + std::string(std::strerror(errno));
      return false;
    }
  }
}
#endif

}  // namespace

bool parse_m5_remote_aux_spec(const std::string& spec, std::string* out_host, uint16_t* out_port,
                              uint16_t default_port) {
  if (spec.empty()) return false;
  std::string s = spec;
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
  if (s.empty()) return false;
  const size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    if (out_host) *out_host = s;
    if (out_port) *out_port = default_port;
    return true;
  }
  const std::string host = s.substr(0, colon);
  const std::string port_s = s.substr(colon + 1);
  if (host.empty() || port_s.empty()) return false;
  char* endp = nullptr;
  const long p = std::strtol(port_s.c_str(), &endp, 10);
  if (endp == port_s.c_str() || *endp != '\0' || p <= 0 || p > 65535L) return false;
  if (out_host) *out_host = host;
  if (out_port) *out_port = static_cast<uint16_t>(p);
  return true;
}

std::string resolve_m5_remote_aux_spec(const std::string& cli_remote_aux,
                                       const std::string& cli_aux_peer,
                                       const std::optional<std::string>& env_val) {
  std::string out;
  if (!cli_remote_aux.empty()) {
    out = cli_remote_aux;
  } else if (!cli_aux_peer.empty()) {
    out = cli_aux_peer;
  } else if (env_val.has_value() && !env_val->empty()) {
    out = *env_val;
  }
  while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
  while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
  if (out == "none" || out == "off" || out == "0") out.clear();
  return out;
}

std::string format_m5_checkpoint_fingerprint(M5CheckpointFingerprint fp) {
  char buf[40] = {};
  std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                static_cast<unsigned long long>(fp.hi),
                static_cast<unsigned long long>(fp.lo));
  return std::string(buf);
}

M5CheckpointFingerprint compute_m5_checkpoint_fingerprint(const gguf::ModelFiles& mf,
                                                          const model::HParams& hp,
                                                          int full_content_override) {
  const bool full_content = [&]() -> bool {
    if (full_content_override >= 0) return full_content_override != 0;
    const char* e = std::getenv("VX_M5_FP_FULL");
    return e && *e && std::atoi(e) != 0;
  }();

  auto av64 = [](uint64_t x) -> uint64_t {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
  };
  auto mix_bytes_lane = [&](uint64_t& a, uint64_t& b, const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i + 16u <= n) {
      uint64_t w0 = 0, w1 = 0;
      std::memcpy(&w0, p + i, 8);
      std::memcpy(&w1, p + i + 8, 8);
      a = (a ^ w0) * 0x9E3779B97F4A7C15ULL;
      a ^= a >> 29;
      b = (b ^ w1) * 0xBF58476D1CE4E5B9ULL;
      b ^= b >> 31;
      i += 16u;
    }
    while (i + 8u <= n) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      a = (a ^ w) * 0x9E3779B97F4A7C15ULL;
      a ^= a >> 29;
      i += 8u;
    }
    if (i < n) {
      uint64_t tail = 0;
      std::memcpy(&tail, p + i, n - i);
      b = (b ^ tail ^ (static_cast<uint64_t>(n - i) << 56)) * 0x94D049BB133111EBULL;
      b ^= b >> 27;
    }
  };
  auto feed_u64 = [&](uint64_t& a, uint64_t& b, uint64_t v) {
    a = (a ^ (v + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    a ^= a >> 29;
    b = (b ^ av64(v ^ 0xD6E8FEB86659FD93ULL)) * 0x94D049BB133111EBULL;
    b ^= b >> 31;
  };
  auto feed_str = [&](uint64_t& a, uint64_t& b, const std::string& s) {
    feed_u64(a, b, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
      mix_bytes_lane(a, b, reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
  };

  // Step 1: Hash tensor bytes in parallel in monotonic (shard, abs_offset) order.
  // Default fast mode hashes 100% of tensors <= 256 KiB and 8 deterministic 16 KiB windows (head, tail,
  // and 6 evenly spaced interior windows = 128 KiB/tensor) for larger tensors, achieving < 1 s even over sshfs
  // while remaining 100% shard-layout independent. VX_M5_FP_FULL=1 enables parallel full-byte scanning.
  std::vector<const gguf::TensorInfo*> by_io = mf.tensors();
  std::sort(by_io.begin(), by_io.end(), [](const gguf::TensorInfo* lhs, const gguf::TensorInfo* rhs) {
    if (lhs->shard != rhs->shard) return lhs->shard < rhs->shard;
    if (lhs->abs_offset != rhs->abs_offset) return lhs->abs_offset < rhs->abs_offset;
    return lhs->name < rhs->name;
  });

  struct TensorDigest {
    const gguf::TensorInfo* info = nullptr;
    uint64_t d_lo = 0;
    uint64_t d_hi = 0;
  };
  const size_t n_tensors = by_io.size();
  std::vector<TensorDigest> digests(n_tensors);

  auto hash_span_4way = [&](uint64_t& t0, uint64_t& t1, uint64_t& t2, uint64_t& t3,
                            const uint8_t* ptr, size_t nsz) {
    size_t i = 0;
    while (i + 32u <= nsz) {
      uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      std::memcpy(&w0, ptr + i, 8);
      std::memcpy(&w1, ptr + i + 8, 8);
      std::memcpy(&w2, ptr + i + 16, 8);
      std::memcpy(&w3, ptr + i + 24, 8);
      t0 = (t0 ^ w0) * 0x9E3779B97F4A7C15ULL;
      t1 = (t1 ^ w1) * 0xBF58476D1CE4E5B9ULL;
      t2 = (t2 ^ w2) * 0x94D049BB133111EBULL;
      t3 = (t3 ^ w3) * 0xD6E8FEB86659FD93ULL;
      i += 32u;
    }
    if (i < nsz) {
      mix_bytes_lane(t0, t1, ptr + i, nsz - i);
    }
  };

  auto hash_tensor_one = [&](size_t idx) {
    const gguf::TensorInfo* t = by_io[idx];
    uint64_t t0 = 0x4D35544449473031ULL ^ t->nbytes;
    uint64_t t1 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(t->type);
    uint64_t t2 = 0xBF58476D1CE4E5B9ULL ^ t->n_elems;
    uint64_t t3 = 0x94D049BB133111EBULL ^ (full_content ? 1ULL : 2ULL);
    const uint8_t* data = mf.tensor_data(*t);
    const uint64_t n = t->nbytes;
    if (data && n > 0) {
      constexpr uint64_t kFastFullLimit = 256ULL * 1024ULL;
      constexpr uint64_t kFastWinBytes = 16ULL * 1024ULL;
      constexpr uint64_t kFastNumWins = 8ULL;
      if (full_content || n <= kFastFullLimit) {
        hash_span_4way(t0, t1, t2, t3, data, static_cast<size_t>(n));
      } else {
        const uint64_t max_off = n - kFastWinBytes;
        for (uint64_t w = 0; w < kFastNumWins; ++w) {
          const uint64_t off = (w * max_off) / (kFastNumWins - 1ULL);
          t0 = (t0 ^ off) * 0x9E3779B97F4A7C15ULL;
          hash_span_4way(t0, t1, t2, t3, data + static_cast<size_t>(off), static_cast<size_t>(kFastWinBytes));
        }
      }
    }
    const uint64_t d_lo = av64(t0 ^ av64(t1 + 0x9E3779B97F4A7C15ULL) ^ av64(t2 + 0xBF58476D1CE4E5B9ULL));
    const uint64_t d_hi = av64(t3 ^ av64(t2 + 0xD6E8FEB86659FD93ULL) ^ av64(t0 + 0x94D049BB133111EBULL));
    digests[idx] = {t, d_lo, d_hi};
  };

  const unsigned hw = std::thread::hardware_concurrency();
  const size_t n_threads = std::min<size_t>(n_tensors, std::max<size_t>(1u, std::min<size_t>(hw ? hw : 4u, 16u)));
  if (n_threads <= 1u || n_tensors < 4u) {
    for (size_t idx = 0; idx < n_tensors; ++idx) hash_tensor_one(idx);
  } else {
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1u);
    auto run_worker = [&]() {
      for (;;) {
        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= n_tensors) break;
        hash_tensor_one(idx);
      }
    };
    for (size_t t = 1u; t < n_threads; ++t) {
      try {
        workers.emplace_back(run_worker);
      } catch (const std::system_error&) {
        break;
      }
    }
    run_worker();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }

  // Step 2: Fold hyperparameters + tensor metadata + content digests in canonical sorted tensor-name order
  // so single-file and multi-shard splits of identical weights match while any weight/shape/clamp_c diff rejects.
  std::sort(digests.begin(), digests.end(), [](const TensorDigest& a, const TensorDigest& b) {
    return a.info->name < b.info->name;
  });

  uint64_t s0 = full_content ? 0x4D35434B46503031ULL : 0x4D35434B46503032ULL;
  uint64_t s1 = 0xD6E8FEB86659FD93ULL;
  feed_str(s0, s1, hp.arch);
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_layer));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_embd));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_expert));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.moe_latent_dim));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.expert_ff));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.exp_ff_lengths.size()));
  for (int eff : hp.exp_ff_lengths) {
    feed_u64(s0, s1, static_cast<uint64_t>(static_cast<int64_t>(eff)));
  }
  const float clamp_f = static_cast<float>(hp.relu_sqr_clamp);
  uint32_t clamp_bits = 0;
  std::memcpy(&clamp_bits, &clamp_f, sizeof(clamp_bits));
  feed_u64(s0, s1, static_cast<uint64_t>(clamp_bits));
  if (const auto* kv_wdn = mf.kv("mistral5.vtq_w_dn_layout");
      kv_wdn && kv_wdn->type == gguf::ValueType::STRING &&
      kv_wdn->s == "neuron_major") {
    feed_str(s0, s1, "vtq_w_dn=neuron_major");
  }

  feed_u64(s0, s1, static_cast<uint64_t>(digests.size()));
  for (const auto& d : digests) {
    feed_str(s0, s1, d.info->name);
    feed_u64(s0, s1, static_cast<uint64_t>(d.info->type));
    feed_u64(s0, s1, d.info->n_elems);
    feed_u64(s0, s1, d.info->nbytes);
    feed_u64(s0, s1, static_cast<uint64_t>(d.info->shape.size()));
    for (uint64_t dim : d.info->shape) feed_u64(s0, s1, dim);
    feed_u64(s0, s1, d.d_lo);
    feed_u64(s0, s1, d.d_hi);
  }

  M5CheckpointFingerprint out{};
  out.lo = av64(s0 ^ av64(s1 + 0x9E3779B97F4A7C15ULL));
  out.hi = av64(s1 ^ av64(s0 + 0xBF58476D1CE4E5B9ULL));
  if (!out.valid()) out.lo = 1ULL;
  return out;
}

bool m5_ra_fp32_safe_for_fp16(const float* src, size_t n) {
  if (!src || n == 0) return true;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasAvx2 = (__builtin_cpu_supports("avx2") != 0);
  if (kHasAvx2) return fp32_safe_avx2(src, n);
#endif
  return fp32_safe_scalar(src, n);
}

void m5_ra_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
  if (!src || !dst || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasF16c = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("f16c") != 0);
  if (kHasF16c) {
    f32_to_f16_avx2(src, dst, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_scalar_one(src[i]);
}

void m5_ra_f16_to_f32(const uint16_t* src, float* dst, size_t n) {
  if (!src || !dst || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasF16c = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("f16c") != 0);
  if (kHasF16c) {
    f16_to_f32_avx2(src, dst, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_scalar_one(src[i]);
}

void m5_ra_vec_add_f32(float* dst, const float* src, size_t n) {
  if (!dst || !src || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasAvx2 = (__builtin_cpu_supports("avx2") != 0);
  if (kHasAvx2) {
    vec_add_f32_avx2(dst, src, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

bool m5_ra_force_fp32_env() {
  if (const char* e = std::getenv("VX_M5_REMOTE_AUX_FP32"); e && *e) {
    return std::atoi(e) != 0;
  }
  return false;
}

int m5_ra_timeout_ms_env() {
  if (const char* e = std::getenv("VX_M5_REMOTE_AUX_TIMEOUT_MS"); e && *e) {
    char* endp = nullptr;
    const long v = std::strtol(e, &endp, 10);
    if (endp != e && *endp == '\0' && v > 0 && v <= 3600000L) {
      return static_cast<int>(v);
    }
  }
  return 60000;
}

bool m5_ra_rdma_enabled_env() {
  const char* e = std::getenv("VX_M5_RDMA");
  if (!e || !*e) return true;
  std::string s(e);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "0" || s == "off" || s == "false" || s == "no" || s == "tcp") return false;
  return true;
}

bool m5_profile_enabled_env() {
  const char* e = std::getenv("VX_M5_PROFILE");
  if (!e || !*e) return false;
  std::string s(e);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return (s == "1" || s == "on" || s == "true" || s == "yes");
}

// ---- Asymmetric Multi-GPU Worker Partition Planner ----

M5WorkerPartitionResult plan_m5_worker_gpu_partition(const std::vector<M5PlacementExpert>& items,
                                                     const std::vector<uint64_t>& worker_gpu_budgets) {
  M5WorkerPartitionResult res;
  const size_t n = items.size();
  const size_t ng = worker_gpu_budgets.size();
  res.gpu_of_item.assign(n, -1);
  res.bytes_per_gpu.assign(ng, 0ULL);
  res.count_per_gpu.assign(ng, 0u);
  if (n == 0 || ng == 0) {
    for (const auto& it : items) {
      if (it.exp_ff > 0 && it.aligned_pair_bytes() > 0) ++res.unfit_count;
    }
    return res;
  }

  std::vector<size_t> order;
  order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (items[i].exp_ff > 0 && items[i].aligned_pair_bytes() > 0) {
      order.push_back(i);
    }
  }
  // Wave 3 (HBM-Bandwidth-Balanced Water-Filling):
  // All worker GPUs on a node (e.g. epyc2 16G+16G+32G V100) have identical HBM2 bandwidth (900 GB/s).
  // Proportional VRAM sharding (25%:25%:50%) overloads the 32G GPU by 2x while 16G GPUs sit idle!
  // Compute water-fill targets target[g] = min(budget[g], L) summing to min(total_need, sum(budget)),
  // giving equal 33%:33%:33% HBM load whenever capacity allows, and gracefully absorbing overflow on larger GPUs!
  uint64_t total_need = 0ULL;
  for (size_t idx : order) total_need += items[idx].aligned_pair_bytes();

  std::vector<uint64_t> target(ng, 0ULL);
  {
    std::vector<size_t> g_ord(ng);
    for (size_t g = 0; g < ng; ++g) g_ord[g] = g;
    std::sort(g_ord.begin(), g_ord.end(), [&](size_t a, size_t b) {
      if (worker_gpu_budgets[a] != worker_gpu_budgets[b]) return worker_gpu_budgets[a] < worker_gpu_budgets[b];
      return a < b;
    });
    uint64_t rem_need = total_need;
    for (size_t i = 0; i < ng; ++i) {
      const size_t g = g_ord[i];
      const uint64_t left = static_cast<uint64_t>(ng - i);
      const uint64_t eq = (rem_need + left - 1ULL) / left;
      const uint64_t t = std::min(worker_gpu_budgets[g], eq);
      target[g] = t;
      rem_need = (rem_need > t) ? (rem_need - t) : 0ULL;
    }
  }

  // Order by (layer asc, bytes desc, global_exp asc) so within EVERY layer experts distribute
  // in exact water-fill ratio `target[0]:target[1]:...` (33:33:33 when balanced, 30:30:40 on overflow).
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const auto& ia = items[a];
    const auto& ib = items[b];
    if (ia.layer != ib.layer) return ia.layer < ib.layer;
    const uint64_t ba = ia.aligned_pair_bytes();
    const uint64_t bb = ib.aligned_pair_bytes();
    if (ba != bb) return ba > bb;
    return ia.global_exp < ib.global_exp;
  });

  std::vector<uint64_t> rem = worker_gpu_budgets;
  for (size_t idx : order) {
    const uint64_t need = items[idx].aligned_pair_bytes();
    int best_g = -1;
    double best_fill = 1e30;
    uint64_t best_rem = 0;
    for (size_t g = 0; g < ng; ++g) {
      if (worker_gpu_budgets[g] == 0 || rem[g] < need) continue;
      const double fill = (target[g] > 0)
                              ? (static_cast<double>(res.bytes_per_gpu[g]) / static_cast<double>(target[g]))
                              : 1e20;
      if (best_g < 0 || fill < best_fill - 1e-12 ||
          (std::fabs(fill - best_fill) <= 1e-12 && rem[g] > best_rem)) {
        best_g = static_cast<int>(g);
        best_fill = fill;
        best_rem = rem[g];
      }
    }
    if (best_g < 0) {
      ++res.unfit_count;
      continue;
    }
    const size_t bg = static_cast<size_t>(best_g);
    res.gpu_of_item[idx] = best_g;
    rem[bg] -= need;
    res.bytes_per_gpu[bg] += need;
    res.count_per_gpu[bg] += 1u;
    res.total_assigned_bytes += need;
    res.total_assigned_count += 1u;
  }
  return res;
}

// Small fixed-array insertion sort: faster than std::sort for N <= 16 and avoids GCC 13 -O3
// std::__final_insertion_sort (_S_threshold=16) -Werror=array-bounds false positives on fixed buffers.
template <typename T, typename Cmp>
static inline void m5_insertion_sort_small(T* data, size_t n, Cmp cmp) {
  for (size_t i = 1; i < n; ++i) {
    T key = data[i];
    size_t j = i;
    while (j > 0 && cmp(key, data[j - 1])) {
      data[j] = data[j - 1];
      --j;
    }
    data[j] = key;
  }
}

// ---- Global Popularity-per-Byte 3-Tier Placement Planner ----

M5ThreeTierPlan plan_m5_3tier_experts(const std::vector<M5PlacementExpert>& experts,
                                      const std::vector<uint64_t>& local_rank_budgets_all_vram,
                                      const std::vector<uint64_t>& local_rank_budgets_with_offload,
                                      double local_dyn_cache_frac,
                                      const std::vector<uint64_t>& worker_gpu_budgets,
                                      const std::vector<uint8_t>* rank_cannot_stage,
                                      bool ffd_cannot_stage,
                                      bool preserve_cannot_stage_static) {
  const size_t n = experts.size();
  const size_t W = local_rank_budgets_all_vram.size();
  const double dyn_frac = std::clamp(local_dyn_cache_frac, 0.0, 0.5);

  auto build_plan = [&](const std::vector<uint64_t>& rank_static_budgets, bool allow_overflow) -> M5ThreeTierPlan {
    M5ThreeTierPlan plan;
    plan.tier.assign(n, M5ExpertTier::Dead);
    plan.remote_gpu.assign(n, -1);

    // Group live experts by owning local rank, sort descending by prior_pop / pair_bytes.
    std::vector<std::vector<size_t>> by_rank(W);
    for (size_t i = 0; i < n; ++i) {
      const auto& e = experts[i];
      if (e.exp_ff <= 0 || e.pair_bytes() == 0) {
        ++plan.dead_count;
        continue;
      }
      if (e.rank >= 0 && static_cast<size_t>(e.rank) < W) {
        by_rank[static_cast<size_t>(e.rank)].push_back(i);
      }
    }

    auto score_cmp = [&](size_t a, size_t b) {
      const auto& ea = experts[a];
      const auto& eb = experts[b];
      const double sa = static_cast<double>(ea.prior_pop) / static_cast<double>(ea.pair_bytes());
      const double sb = static_cast<double>(eb.prior_pop) / static_cast<double>(eb.pair_bytes());
      if (sa != sb) return sa > sb;
      if (ea.pair_bytes() != eb.pair_bytes()) return ea.pair_bytes() < eb.pair_bytes();
      if (ea.layer != eb.layer) return ea.layer < eb.layer;
      return ea.global_exp < eb.global_exp;
    };

    std::vector<size_t> spill_idxs;
    for (size_t r = 0; r < W; ++r) {
      auto& lst = by_rank[r];
      std::sort(lst.begin(), lst.end(), score_cmp);
      uint64_t used = 0;
      const uint64_t bud = rank_static_budgets[r];
      for (size_t idx : lst) {
        const uint64_t pb = experts[idx].pair_bytes();
        if (used + pb <= bud) {
          plan.tier[idx] = M5ExpertTier::LocalVram;
          used += pb;
          plan.local_vram_bytes += pb;
          ++plan.local_vram_count;
        } else {
          spill_idxs.push_back(idx);
        }
      }
    }

    if (spill_idxs.empty()) {
      plan.all_vram_2server = true;
      return plan;
    }

    // Sort all cross-rank spilled experts globally by descending prior_pop / pair_bytes and pack
    // top-scoring experts into RemoteAux GPUs up to each remote GPU's exact aligned budget!
    // When `rank_cannot_stage` is supplied, ranks that cannot afford S3 staging drain to RemoteAux
    // strictly before stage-capable ranks so they avoid LocalRam S3 staging overcommit.
    // When `ffd_cannot_stage` is also set, sort cannot-stage spills by aligned_pair_bytes DESC
    // (First-Fit Decreasing) to prevent mixed-size remote GPU fragmentation.
    auto is_cannot_stage_rank = [&](int r) -> bool {
      return rank_cannot_stage && r >= 0 && static_cast<size_t>(r) < rank_cannot_stage->size() &&
             ((*rank_cannot_stage)[static_cast<size_t>(r)] != 0u);
    };
    auto spill_cmp = [&](size_t a, size_t b) {
      if (rank_cannot_stage && !rank_cannot_stage->empty()) {
        const bool ca = is_cannot_stage_rank(experts[a].rank);
        const bool cb = is_cannot_stage_rank(experts[b].rank);
        if (ca != cb) return ca;
        if (ca && ffd_cannot_stage) {
          const uint64_t na = experts[a].aligned_pair_bytes();
          const uint64_t nb = experts[b].aligned_pair_bytes();
          if (na != nb) return na > nb;
        }
      }
      return score_cmp(a, b);
    };
    std::sort(spill_idxs.begin(), spill_idxs.end(), spill_cmp);
    const size_t ng = worker_gpu_budgets.size();

    // Pack spill_idxs into worker GPUs using one of 3 strategies:
    //   mode 0: proportional remaining fraction (spreads compute across GPUs)
    //   mode 1: First-Fit Decreasing along `gpu_order`
    //   mode 2: Best-Fit Decreasing (tightest fit) along `gpu_order`
    auto pack_remote = [&](int mode, const std::vector<size_t>& gpu_order,
                           std::vector<size_t>& out_picked, std::vector<int32_t>& out_gpu,
                           std::vector<size_t>& out_ram, uint32_t& out_cannot_stage_dropped) {
      out_picked.clear();
      out_gpu.clear();
      out_ram.clear();
      out_cannot_stage_dropped = 0u;
      std::vector<uint64_t> rem_remote = worker_gpu_budgets;
      out_picked.reserve(spill_idxs.size());
      out_gpu.reserve(spill_idxs.size());
      for (size_t idx : spill_idxs) {
        const uint64_t need = experts[idx].aligned_pair_bytes();
        int best_g = -1;
        if (mode == 1) {
          for (size_t g : gpu_order) {
            if (worker_gpu_budgets[g] == 0 || rem_remote[g] < need) continue;
            best_g = static_cast<int>(g);
            break;
          }
        } else if (mode == 2) {
          uint64_t min_rem = std::numeric_limits<uint64_t>::max();
          for (size_t g : gpu_order) {
            if (worker_gpu_budgets[g] == 0 || rem_remote[g] < need) continue;
            if (best_g < 0 || rem_remote[g] < min_rem) {
              best_g = static_cast<int>(g);
              min_rem = rem_remote[g];
            }
          }
        } else {
          double best_frac = -1.0;
          uint64_t best_rem = 0;
          for (size_t g = 0; g < ng; ++g) {
            if (worker_gpu_budgets[g] == 0 || rem_remote[g] < need) continue;
            const double frac = static_cast<double>(rem_remote[g]) / static_cast<double>(worker_gpu_budgets[g]);
            if (best_g < 0 || frac > best_frac + 1e-12 ||
                (std::fabs(frac - best_frac) <= 1e-12 && rem_remote[g] > best_rem)) {
              best_g = static_cast<int>(g);
              best_frac = frac;
              best_rem = rem_remote[g];
            }
          }
        }
        if (best_g >= 0) {
          rem_remote[static_cast<size_t>(best_g)] -= need;
          out_picked.push_back(idx);
          out_gpu.push_back(best_g);
        } else {
          out_ram.push_back(idx);
          if (is_cannot_stage_rank(experts[idx].rank)) ++out_cannot_stage_dropped;
        }
      }
    };

    std::vector<size_t> id_order(ng);
    for (size_t g = 0; g < ng; ++g) id_order[g] = g;
    std::vector<size_t> picked_for_remote, ram_fallback;
    std::vector<int32_t> picked_initial_gpu;
    uint32_t cs_dropped = 0u;
    pack_remote(/*mode=*/0, id_order, picked_for_remote, picked_initial_gpu, ram_fallback, cs_dropped);

    size_t n_cs = 0;
    uint64_t sum_cs_bytes = 0ULL;
    uint64_t sum_all_spill_bytes = 0ULL;
    for (size_t k = 0; k < spill_idxs.size(); ++k) {
      const uint64_t b = experts[spill_idxs[k]].aligned_pair_bytes();
      sum_all_spill_bytes += b;
      if (k == n_cs && is_cannot_stage_rank(experts[spill_idxs[k]].rank)) {
        sum_cs_bytes += b;
        ++n_cs;
      }
    }
    uint64_t sum_rem_bytes = 0ULL;
    for (uint64_t b : worker_gpu_budgets) sum_rem_bytes += b;

    if (ffd_cannot_stage && ng > 0 && (cs_dropped > 0u || !ram_fallback.empty())) {
      auto sum_pair_bytes = [&](const std::vector<size_t>& v) -> uint64_t {
        uint64_t s = 0ULL;
        for (size_t idx : v) s += experts[idx].pair_bytes();
        return s;
      };
      uint64_t ram_fallback_bytes = sum_pair_bytes(ram_fallback);
      auto consider_pack = [&](std::vector<size_t>& p, std::vector<int32_t>& g,
                               std::vector<size_t>& r, uint32_t d) {
        const uint64_t rb = (d == cs_dropped && r.size() == ram_fallback.size()) ? sum_pair_bytes(r) : 0ULL;
        if (d < cs_dropped ||
            (d == cs_dropped && (r.size() < ram_fallback.size() ||
                                 (r.size() == ram_fallback.size() && rb < ram_fallback_bytes)))) {
          const uint64_t new_rb = (d == cs_dropped && r.size() == ram_fallback.size()) ? rb : sum_pair_bytes(r);
          picked_for_remote = std::move(p);
          picked_initial_gpu = std::move(g);
          ram_fallback = std::move(r);
          ram_fallback_bytes = new_rb;
          cs_dropped = d;
        }
      };

      // Precompute general (!cannot_stage) tail sequences & contiguous runs once so pack_tail_general()
      // and Bitset/Sparse DP terminal evaluation share the EXACT same O(n_runs * ng) unified packing engine,
      // plus an exact mathematical global lower bound (lb_ram_cnt, lb_ram_bytes) to short-circuit provably
      // optimal solutions (critical for real-scale 40L x E=512 models!).
      std::vector<size_t> tail_score_idxs(spill_idxs.begin() + static_cast<std::ptrdiff_t>(n_cs),
                                          spill_idxs.end());
      std::vector<size_t> tail_asc_idxs = tail_score_idxs;
      std::sort(tail_asc_idxs.begin(), tail_asc_idxs.end(), [&](size_t a, size_t b) {
        const uint64_t na = experts[a].aligned_pair_bytes();
        const uint64_t nb = experts[b].aligned_pair_bytes();
        return na != nb ? na < nb : score_cmp(a, b);
      });
      std::vector<size_t> tail_desc_idxs = tail_score_idxs;
      std::sort(tail_desc_idxs.begin(), tail_desc_idxs.end(), [&](size_t a, size_t b) {
        const uint64_t na = experts[a].aligned_pair_bytes();
        const uint64_t nb = experts[b].aligned_pair_bytes();
        return na != nb ? na > nb : score_cmp(a, b);
      });
      struct TailRun {
        uint64_t need = 0ULL;
        uint64_t pb = 0ULL;
        size_t count = 0u;
      };
      struct TailSeqData {
        const std::vector<size_t>* idxs = nullptr;
        std::vector<uint64_t> need;
        std::vector<uint64_t> pb;
        std::vector<TailRun> runs;
      };
      auto make_tail_seq = [&](const std::vector<size_t>& v) -> TailSeqData {
        TailSeqData td{};
        td.idxs = &v;
        td.need.reserve(v.size());
        td.pb.reserve(v.size());
        for (size_t idx : v) {
          const uint64_t nd = experts[idx].aligned_pair_bytes();
          const uint64_t pbv = experts[idx].pair_bytes();
          td.need.push_back(nd);
          td.pb.push_back(pbv);
          if (!td.runs.empty() && td.runs.back().need == nd && td.runs.back().pb == pbv) {
            ++td.runs.back().count;
          } else {
            td.runs.push_back({nd, pbv, 1u});
          }
        }
        return td;
      };
      const TailSeqData tail_seqs[3] = {
          make_tail_seq(tail_score_idxs),
          make_tail_seq(tail_asc_idxs),
          make_tail_seq(tail_desc_idxs),
      };
      const size_t n_tail_general = tail_score_idxs.size();
      const uint64_t tail_min_general_b =
          tail_seqs[1].need.empty() ? 0ULL : tail_seqs[1].need.front();
      const bool tail_is_2class =
          (tail_seqs[1].runs.size() == 2u) &&
          (tail_seqs[1].runs[0].need > 0ULL) &&
          (tail_seqs[1].runs[1].need > tail_seqs[1].runs[0].need) &&
          (tail_seqs[1].runs[1].pb > tail_seqs[1].runs[0].pb);

      // Exact mathematically sound global lower bound on general-tail (ram_cnt, ram_bytes) when all
      // mandatory experts fit. Every spill expert's aligned_pair_bytes() is a multiple of spill_gcd,
      // so each worker GPU g can hold at most floor(worker_gpu_budgets[g] / spill_gcd) * spill_gcd
      // usable bytes (eliminating fractional-remainder unattainable LBs!).
      uint64_t spill_gcd = 0ULL;
      for (size_t idx : spill_idxs) {
        const uint64_t b = experts[idx].aligned_pair_bytes();
        if (b > 0ULL) spill_gcd = (spill_gcd == 0ULL) ? b : std::gcd(spill_gcd, b);
      }
      uint64_t sum_rem_eff = 0ULL;
      uint64_t max_worker_bud_eff = 0ULL;
      for (uint64_t b : worker_gpu_budgets) {
        const uint64_t eb = (spill_gcd > 0ULL) ? ((b / spill_gcd) * spill_gcd) : b;
        sum_rem_eff += eb;
        if (eb > max_worker_bud_eff) max_worker_bud_eff = eb;
      }
      const bool has_valid_lb = (sum_cs_bytes <= sum_rem_eff);
      size_t lb_ram_cnt = 0u;
      uint64_t lb_ram_bytes = 0ULL;
      if (has_valid_lb && n_tail_general > 0u) {
        const uint64_t total_gen_cap = sum_rem_eff - sum_cs_bytes;
        size_t unfit_cnt = 0u;
        uint64_t unfit_pb = 0ULL;
        uint64_t placeable_pb_sum = 0ULL;
        uint64_t packed_need_acc = 0ULL;
        size_t k_max = 0u;
        std::vector<uint64_t> placeable_pbs;
        placeable_pbs.reserve(n_tail_general);
        for (size_t k = 0; k < n_tail_general; ++k) {
          const uint64_t nd = tail_seqs[1].need[k];
          const uint64_t pbv = tail_seqs[1].pb[k];
          if (nd > max_worker_bud_eff) {
            ++unfit_cnt;
            unfit_pb += pbv;
          } else {
            placeable_pbs.push_back(pbv);
            placeable_pb_sum += pbv;
            if (packed_need_acc + nd <= total_gen_cap) {
              packed_need_acc += nd;
              ++k_max;
            }
          }
        }
        const size_t lb_placeable_ram = placeable_pbs.size() - k_max;
        lb_ram_cnt = unfit_cnt + lb_placeable_ram;
        uint64_t min_pb_sum = 0ULL;
        if (lb_placeable_ram > 0u) {
          std::sort(placeable_pbs.begin(), placeable_pbs.end());
          for (size_t k = 0; k < lb_placeable_ram; ++k) min_pb_sum += placeable_pbs[k];
        }
        const uint64_t overflow_pb =
            (placeable_pb_sum > total_gen_cap) ? (placeable_pb_sum - total_gen_cap) : 0ULL;
        lb_ram_bytes = unfit_pb + std::max(overflow_pb, min_pb_sum);
      }
      auto is_globally_optimal = [&]() -> bool {
        if (!has_valid_lb || cs_dropped != 0u) return false;
        if (ram_fallback.empty()) return true;
        return (ram_fallback.size() < lb_ram_cnt) ||
               (ram_fallback.size() == lb_ram_cnt && ram_fallback_bytes <= lb_ram_bytes);
      };
      auto hits_tail_lb = [&](uint32_t rc, uint64_t rb) -> bool {
        if (rc == 0u) return true;
        return has_valid_lb &&
               (static_cast<size_t>(rc) < lb_ram_cnt ||
                (static_cast<size_t>(rc) == lb_ram_cnt && rb <= lb_ram_bytes));
      };

      // Stage A: Try FFD & BFD across worker GPU orderings (all G! permutations for G<=4; asc/desc/orig for G>4).
      // Stop immediately once provable global optimality (cs_dropped == 0 && (ram_cnt, ram_bytes) <= LB) is reached!
      if (!is_globally_optimal()) {
        std::vector<std::vector<size_t>> orders;
        if (ng <= 4) {
          std::vector<size_t> perm = id_order;
          do {
            orders.push_back(perm);
          } while (std::next_permutation(perm.begin(), perm.end()));
        } else {
          orders.push_back(id_order);
          std::vector<size_t> desc = id_order;
          std::sort(desc.begin(), desc.end(), [&](size_t a, size_t b) {
            return worker_gpu_budgets[a] != worker_gpu_budgets[b] ? worker_gpu_budgets[a] > worker_gpu_budgets[b] : a < b;
          });
          orders.push_back(desc);
          std::vector<size_t> asc = id_order;
          std::sort(asc.begin(), asc.end(), [&](size_t a, size_t b) {
            return worker_gpu_budgets[a] != worker_gpu_budgets[b] ? worker_gpu_budgets[a] < worker_gpu_budgets[b] : a < b;
          });
          orders.push_back(asc);
        }
        for (const auto& ord : orders) {
          for (int mode : {1, 2}) {
            std::vector<size_t> p, r;
            std::vector<int32_t> g;
            uint32_t d = 0u;
            pack_remote(mode, ord, p, g, r, d);
            consider_pack(p, g, r, d);
            if (is_globally_optimal()) break;
          }
          if (is_globally_optimal()) break;
        }
      }

      struct TailEvalResult {
        uint32_t ram_cnt = std::numeric_limits<uint32_t>::max();
        uint64_t ram_bytes = std::numeric_limits<uint64_t>::max();
        uint64_t max_rem = 0ULL;
        uint64_t slots = 0ULL;
        bool better_than(const TailEvalResult& o) const {
          if (ram_cnt != o.ram_cnt) return ram_cnt < o.ram_cnt;
          if (ram_bytes != o.ram_bytes) return ram_bytes < o.ram_bytes;
          if (max_rem != o.max_rem) return max_rem > o.max_rem;
          return slots > o.slots;
        }
      };

      // Unified stack-only general-tail packer: used by BOTH DP terminal scoring (emit_pack == false,
      // O(n_runs * ng) bit-exact run-aggregated scoring, zero heap allocations!) AND pack_tail_general()
      // (emit_pack == true). Evaluates proportional (mode 0), FFD (mode 1 on ord_desc/ord_asc),
      // BFD (mode 2), WFD (mode 3), and exact 2-size-class zero-waste modular upgrade (mode 4) across
      // popularity (seq 0), size-asc (seq 1), and size-desc (seq 2).
      auto pack_tail_unified = [&](const uint64_t* rem_in, size_t n_bins,
                                   bool emit_pack,
                                   std::vector<size_t>* picked_io,
                                   std::vector<int32_t>* gpu_io,
                                   std::vector<size_t>* ram_out) -> TailEvalResult {
        TailEvalResult best_ev{};
        for (size_t j = 0; j < n_bins; ++j) {
          if (rem_in[j] > best_ev.max_rem) best_ev.max_rem = rem_in[j];
          if (tail_min_general_b > 0ULL) best_ev.slots += rem_in[j] / tail_min_general_b;
        }
        if (emit_pack && ram_out) ram_out->clear();
        if (n_tail_general == 0u) {
          best_ev.ram_cnt = 0u;
          best_ev.ram_bytes = 0ULL;
          return best_ev;
        }

        std::array<size_t, 8> ord_id{}, ord_desc{}, ord_asc{};
        for (size_t j = 0; j < n_bins; ++j) {
          ord_id[j] = j;
          ord_desc[j] = j;
          ord_asc[j] = j;
        }
        m5_insertion_sort_small(ord_desc.data(), n_bins, [&](size_t a, size_t b) {
          return rem_in[a] != rem_in[b] ? rem_in[a] > rem_in[b] : a < b;
        });
        m5_insertion_sort_small(ord_asc.data(), n_bins, [&](size_t a, size_t b) {
          return rem_in[a] != rem_in[b] ? rem_in[a] < rem_in[b] : a < b;
        });

        int win_seq = 0;
        int win_mode = 0;
        int win_ord = 0;  // 0=id, 1=desc, 2=asc
        bool has_best = false;

        // Exact 2-size-class zero-waste modular mix (mode 4): computes per-bin counts (k0[j], k1[j])
        // by placing small s0 items (WFD / FFD-desc / FFD-asc), filling large s1 items, upgrading
        // placed s0 -> unplaced s1 wherever leftover >= (s1 - s0) (zero count loss, strictly lower RAM
        // bytes!), and re-filling any newly freed s0 into any bin with leftover >= s0.
        auto compute_2class_counts = [&](int ord_kind,
                                         std::array<size_t, 8>& k0_out,
                                         std::array<size_t, 8>& k1_out,
                                         uint32_t& rc_out,
                                         uint64_t& rb_out) {
          const uint64_t s0 = tail_seqs[1].runs[0].need;
          const uint64_t pb0 = tail_seqs[1].runs[0].pb;
          const size_t c0 = tail_seqs[1].runs[0].count;
          const uint64_t s1 = tail_seqs[1].runs[1].need;
          const uint64_t pb1 = tail_seqs[1].runs[1].pb;
          const size_t c1 = tail_seqs[1].runs[1].count;
          const uint64_t delta = s1 - s0;
          const auto& tord = (ord_kind == 1) ? ord_desc : ((ord_kind == 2) ? ord_asc : ord_id);
          std::array<uint64_t, 8> rem_t{};
          k0_out.fill(0u);
          k1_out.fill(0u);
          for (size_t j = 0; j < n_bins; ++j) rem_t[j] = rem_in[j];
          size_t rem_c0 = c0;
          size_t rem_c1 = c1;

          // Step 1: Place small s0 items across bins (ord_kind==0 -> WFD; 1/2 -> FFD in ord_desc/ord_asc).
          if (ord_kind == 0) {
            m5_batch_wfd_run(rem_t.data(), worker_gpu_budgets.data(), ord_desc.data(), n_bins, s0, rem_c0);
            for (size_t j = 0; j < n_bins; ++j) {
              k0_out[j] = static_cast<size_t>((rem_in[j] - rem_t[j]) / s0);
            }
          } else {
            for (size_t oi = 0; oi < n_bins && rem_c0 > 0u; ++oi) {
              const size_t j = tord[oi];
              if (worker_gpu_budgets[j] == 0ULL || rem_t[j] < s0) continue;
              const uint64_t cap = rem_t[j] / s0;
              const size_t take = (cap >= rem_c0) ? rem_c0 : static_cast<size_t>(cap);
              rem_t[j] -= static_cast<uint64_t>(take) * s0;
              k0_out[j] = take;
              rem_c0 -= take;
            }
          }
          // Step 2: Fill remaining space with large s1 items.
          for (size_t oi = 0; oi < n_bins && rem_c1 > 0u; ++oi) {
            const size_t j = tord[oi];
            if (worker_gpu_budgets[j] == 0ULL || rem_t[j] < s1) continue;
            const uint64_t cap = rem_t[j] / s1;
            const size_t take = (cap >= rem_c1) ? rem_c1 : static_cast<size_t>(cap);
            rem_t[j] -= static_cast<uint64_t>(take) * s1;
            k1_out[j] = take;
            rem_c1 -= take;
          }
          // Step 3: Upgrade placed s0 -> unplaced s1 in each bin with leftover >= (s1 - s0).
          // Preserves total placed count while strictly reducing RAM bytes by u * (pb1 - pb0)!
          for (size_t oi = 0; oi < n_bins && rem_c1 > 0u; ++oi) {
            const size_t j = tord[oi];
            if (worker_gpu_budgets[j] == 0ULL || k0_out[j] == 0u || rem_t[j] < delta) continue;
            const uint64_t max_up_rem = rem_t[j] / delta;
            size_t up = std::min(k0_out[j], rem_c1);
            if (max_up_rem < up) up = static_cast<size_t>(max_up_rem);
            if (up > 0u) {
              k0_out[j] -= up;
              k1_out[j] += up;
              rem_t[j] -= static_cast<uint64_t>(up) * delta;
              rem_c0 += up;
              rem_c1 -= up;
            }
          }
          // Step 4: If Step 3 freed any s0 items, pack them into any bin with leftover >= s0!
          if (rem_c0 > 0u) {
            for (size_t oi = 0; oi < n_bins && rem_c0 > 0u; ++oi) {
              const size_t j = tord[oi];
              if (worker_gpu_budgets[j] == 0ULL || rem_t[j] < s0) continue;
              const uint64_t cap = rem_t[j] / s0;
              const size_t take = (cap >= rem_c0) ? rem_c0 : static_cast<size_t>(cap);
              rem_t[j] -= static_cast<uint64_t>(take) * s0;
              k0_out[j] += take;
              rem_c0 -= take;
            }
          }
          rc_out = static_cast<uint32_t>(rem_c0 + rem_c1);
          rb_out = static_cast<uint64_t>(rem_c0) * pb0 + static_cast<uint64_t>(rem_c1) * pb1;
        };

        auto run_one = [&](int seq_id, int tmode, int ord_kind) {
          if (tmode == 4) {
            std::array<size_t, 8> k0_tmp{}, k1_tmp{};
            uint32_t rc = 0u;
            uint64_t rb = 0ULL;
            compute_2class_counts(ord_kind, k0_tmp, k1_tmp, rc, rb);
            if (!has_best || rc < best_ev.ram_cnt ||
                (rc == best_ev.ram_cnt && rb < best_ev.ram_bytes)) {
              best_ev.ram_cnt = rc;
              best_ev.ram_bytes = rb;
              win_seq = 1;
              win_mode = 4;
              win_ord = ord_kind;
              has_best = true;
            }
            return;
          }
          const TailSeqData& sq = tail_seqs[seq_id];
          const auto& tord = (ord_kind == 1) ? ord_desc : ((ord_kind == 2) ? ord_asc : ord_id);
          std::array<uint64_t, 8> rem_t{};
          for (size_t j = 0; j < n_bins; ++j) rem_t[j] = rem_in[j];
          uint32_t rc = 0u;
          uint64_t rb = 0ULL;
          for (const TailRun& run : sq.runs) {
            const uint64_t need = run.need;
            const uint64_t pbv = run.pb;
            size_t left = run.count;
            if (need == 0ULL) {
              bool any_active_bin = false;
              for (size_t j = 0; j < n_bins; ++j) {
                if (worker_gpu_budgets[j] > 0ULL) {
                  any_active_bin = true;
                  break;
                }
              }
              if (any_active_bin) left = 0u;
            } else if (tmode == 1) {
              for (size_t oi = 0; oi < n_bins && left > 0u; ++oi) {
                const size_t j = tord[oi];
                if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                const uint64_t cap = rem_t[j] / need;
                const size_t take = (cap >= left) ? left : static_cast<size_t>(cap);
                rem_t[j] -= static_cast<uint64_t>(take) * need;
                left -= take;
              }
            } else if (tmode == 2) {
              while (left > 0u) {
                int best_g = -1;
                uint64_t min_r = std::numeric_limits<uint64_t>::max();
                for (size_t oi = 0; oi < n_bins; ++oi) {
                  const size_t j = tord[oi];
                  if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                  if (best_g < 0 || rem_t[j] < min_r) {
                    best_g = static_cast<int>(j);
                    min_r = rem_t[j];
                  }
                }
                if (best_g < 0) break;
                const uint64_t cap = rem_t[static_cast<size_t>(best_g)] / need;
                const size_t take = (cap >= left) ? left : static_cast<size_t>(cap);
                rem_t[static_cast<size_t>(best_g)] -= static_cast<uint64_t>(take) * need;
                left -= take;
              }
            } else if (tmode == 3) {
              m5_batch_wfd_run(rem_t.data(), worker_gpu_budgets.data(), tord.data(), n_bins, need, left);
            } else {
              // Mode 0: Proportional remaining fraction rem_t[j] / worker_gpu_budgets[j] (true O(ng * 64)).
              m5_batch_prop_run(rem_t.data(), worker_gpu_budgets.data(), n_bins, need, left);
            }
            if (left > 0u) {
              rc += static_cast<uint32_t>(left);
              rb += static_cast<uint64_t>(left) * pbv;
              if (has_best && (rc > best_ev.ram_cnt ||
                               (rc == best_ev.ram_cnt && rb >= best_ev.ram_bytes))) {
                return;
              }
            }
          }
          if (!has_best || rc < best_ev.ram_cnt ||
              (rc == best_ev.ram_cnt && rb < best_ev.ram_bytes)) {
            best_ev.ram_cnt = rc;
            best_ev.ram_bytes = rb;
            win_seq = seq_id;
            win_mode = tmode;
            win_ord = ord_kind;
            has_best = true;
          }
        };

        // Popularity order (tail_score): proportional, FFD-desc, FFD-asc, BFD, WFD.
        run_one(0, 0, 0);
        if (!hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) run_one(0, 1, 1);
        if (!hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) run_one(0, 1, 2);
        if (!hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) run_one(0, 2, 2);
        if (!hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) run_one(0, 3, 1);
        if (!hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes) && n_tail_general > 1u) {
          // Size-ascending & size-descending orders: BFD, FFD-desc, FFD-asc, WFD, proportional.
          for (int sid : {1, 2}) {
            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
            run_one(sid, 2, 2);
            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
            run_one(sid, 1, 1);
            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
            run_one(sid, 1, 2);
            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
            run_one(sid, 3, 1);
            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
            run_one(sid, 0, 0);
          }
          // 2-size-class zero-waste modular mix (WFD, FFD-desc, FFD-asc): eliminates stranded < s1 remainders!
          if (tail_is_2class && !hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) {
            for (int okind : {0, 1, 2}) {
              if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
              run_one(1, 4, okind);
            }
          }
        }

        if (emit_pack && picked_io && gpu_io && ram_out) {
          if (win_mode == 4) {
            std::array<size_t, 8> k0_win{}, k1_win{};
            uint32_t rc_chk = 0u;
            uint64_t rb_chk = 0ULL;
            compute_2class_counts(win_ord, k0_win, k1_win, rc_chk, rb_chk);
            (void)rc_chk;
            (void)rb_chk;
            const auto& idxs1 = *tail_seqs[1].idxs;
            const size_t c0 = tail_seqs[1].runs[0].count;
            const size_t c1 = tail_seqs[1].runs[1].count;
            size_t p0 = 0u;
            for (size_t j = 0; j < n_bins; ++j) {
              for (size_t t = 0; t < k0_win[j] && p0 < c0; ++t) {
                picked_io->push_back(idxs1[p0++]);
                gpu_io->push_back(static_cast<int32_t>(j));
              }
            }
            while (p0 < c0) ram_out->push_back(idxs1[p0++]);
            size_t p1 = 0u;
            for (size_t j = 0; j < n_bins; ++j) {
              for (size_t t = 0; t < k1_win[j] && p1 < c1; ++t) {
                picked_io->push_back(idxs1[c0 + p1++]);
                gpu_io->push_back(static_cast<int32_t>(j));
              }
            }
            while (p1 < c1) ram_out->push_back(idxs1[c0 + p1++]);
            return best_ev;
          }
          const TailSeqData& sq = tail_seqs[win_seq];
          const auto& tord = (win_ord == 1) ? ord_desc : ((win_ord == 2) ? ord_asc : ord_id);
          std::array<uint64_t, 8> rem_t{};
          for (size_t j = 0; j < n_bins; ++j) rem_t[j] = rem_in[j];
          for (size_t k = 0; k < n_tail_general; ++k) {
            const size_t idx = (*sq.idxs)[k];
            const uint64_t need = sq.need[k];
            int best_g = -1;
            if (win_mode == 1) {
              for (size_t oi = 0; oi < n_bins; ++oi) {
                const size_t j = tord[oi];
                if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                best_g = static_cast<int>(j);
                break;
              }
            } else if (win_mode == 2) {
              uint64_t min_r = std::numeric_limits<uint64_t>::max();
              for (size_t oi = 0; oi < n_bins; ++oi) {
                const size_t j = tord[oi];
                if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                if (best_g < 0 || rem_t[j] < min_r) {
                  best_g = static_cast<int>(j);
                  min_r = rem_t[j];
                }
              }
            } else if (win_mode == 3) {
              uint64_t max_r = 0ULL;
              for (size_t oi = 0; oi < n_bins; ++oi) {
                const size_t j = tord[oi];
                if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                if (best_g < 0 || rem_t[j] > max_r) {
                  best_g = static_cast<int>(j);
                  max_r = rem_t[j];
                }
              }
            } else {
              double best_frac = -1.0;
              uint64_t best_rem = 0ULL;
              for (size_t j = 0; j < n_bins; ++j) {
                if (worker_gpu_budgets[j] == 0 || rem_t[j] < need) continue;
                const double frac =
                    static_cast<double>(rem_t[j]) / static_cast<double>(worker_gpu_budgets[j]);
                if (best_g < 0 || frac > best_frac + 1e-12 ||
                    (std::fabs(frac - best_frac) <= 1e-12 && rem_t[j] > best_rem)) {
                  best_g = static_cast<int>(j);
                  best_frac = frac;
                  best_rem = rem_t[j];
                }
              }
            }
            if (best_g >= 0) {
              rem_t[static_cast<size_t>(best_g)] -= need;
              picked_io->push_back(idx);
              gpu_io->push_back(best_g);
            } else {
              ram_out->push_back(idx);
            }
          }
        }
        return best_ev;
      };

      auto pack_tail_general = [&](const std::vector<uint64_t>& rem_in,
                                   std::vector<size_t>& picked_io,
                                   std::vector<int32_t>& gpu_io,
                                   std::vector<size_t>& ram_out) {
        pack_tail_unified(rem_in.data(), rem_in.size(), /*emit_pack=*/true,
                          &picked_io, &gpu_io, &ram_out);
      };

      // Immediately refine the general-spill tail on the Stage A / initial mandatory placement using
      // pack_tail_general() (including 2-class modular upgrade mode 4!) before entering Stage B.
      if (cs_dropped == 0u && !is_globally_optimal() && ng <= 8 && n_tail_general > 0u &&
          picked_for_remote.size() >= n_cs) {
        std::vector<uint64_t> rem_cs = worker_gpu_budgets;
        std::vector<size_t> cs_p(picked_for_remote.begin(),
                                 picked_for_remote.begin() + static_cast<std::ptrdiff_t>(n_cs));
        std::vector<int32_t> cs_g(picked_initial_gpu.begin(),
                                  picked_initial_gpu.begin() + static_cast<std::ptrdiff_t>(n_cs));
        bool cs_valid = true;
        for (size_t k = 0; k < n_cs; ++k) {
          const int32_t g = cs_g[k];
          const uint64_t need = experts[cs_p[k]].aligned_pair_bytes();
          if (g < 0 || static_cast<size_t>(g) >= ng || rem_cs[static_cast<size_t>(g)] < need) {
            cs_valid = false;
            break;
          }
          rem_cs[static_cast<size_t>(g)] -= need;
        }
        if (cs_valid) {
          std::vector<size_t> tail_ram;
          pack_tail_general(rem_cs, cs_p, cs_g, tail_ram);
          consider_pack(cs_p, cs_g, tail_ram, 0u);
        }
      }

      // Stage B: Exact GPU-order-invariant multi-bin solver combining:
      //  1) FastDfsOnly: 4 fast canonical size-class DFS passes (<= 65,536 nodes each, < 5 ms);
      //  2) TightDfsOnly: 2 tight-residue-first DFS passes (<= 262,144 nodes each, reusing dead_states);
      //  3) DpOnly: exact GCD-normalized 1D (ng==2) / 2D (ng==3) reachable-state bitset/sparse DP.
      enum class StageBMode { FastDfsOnly, TightDfsOnly, DpOnly, Full };
      struct DeadStateKey {
        size_t c = 0;
        std::array<uint64_t, 8> rem{};
        bool operator<(const DeadStateKey& o) const {
          if (c != o.c) return c < o.c;
          return rem < o.rem;
        }
      };
      struct StageBState {
        std::set<DeadStateKey> dead_states;
        bool any_solved = false;
        bool proven_infeasible = false;
        bool any_exhausted = false;
      };
      struct StageBDpCost {
        bool dense_fits = false;
        uint64_t layer_bytes = 0ULL;
        uint64_t est_work_bytes = std::numeric_limits<uint64_t>::max();
      };
      auto estimate_stage_b_dp_cost = [&](const std::vector<size_t>& item_idxs,
                                          uint64_t sum_item_bytes) -> StageBDpCost {
        StageBDpCost cost{};
        if (item_idxs.empty() || (ng != 2u && ng != 3u)) return cost;
        uint64_t g_norm = 0ULL;
        for (size_t idx : item_idxs) {
          const uint64_t b = experts[idx].aligned_pair_bytes();
          if (b == 0ULL) return cost;
          g_norm = (g_norm == 0ULL) ? b : std::gcd(g_norm, b);
        }
        if (g_norm == 0ULL) return cost;
        std::array<uint64_t, 3> C_arr = {0ULL, 0ULL, 0ULL};
        uint64_t sum_C = 0ULL;
        for (size_t j = 0; j < ng; ++j) {
          C_arr[j] = worker_gpu_budgets[j] / g_norm;
          sum_C += C_arr[j];
        }
        const uint64_t total_w = sum_item_bytes / g_norm;
        if (sum_C < total_w) {
          cost.dense_fits = true;
          cost.layer_bytes = 0ULL;
          cost.est_work_bytes = 0ULL;
          return cost;
        }
        static constexpr uint64_t kMaxBitsetTotalBytes = 96ULL << 20;
        static constexpr uint64_t kMaxSingleLayerBytes = kMaxBitsetTotalBytes / 2ULL;
        bool fits = false;
        uint64_t best_words = 0ULL;
        if (ng == 2u) {
          const uint64_t c0 = std::min(C_arr[0], C_arr[1]);
          const uint64_t w0 = (c0 / 64ULL) + 1ULL;
          fits = (w0 <= kMaxSingleLayerBytes / sizeof(uint64_t));
          best_words = fits ? w0 : 0ULL;
        } else {
          static constexpr size_t kPerms3[6][3] = {
              {0, 1, 2}, {1, 0, 2}, {0, 2, 1}, {2, 0, 1}, {1, 2, 0}, {2, 1, 0},
          };
          for (size_t pi = 0; pi < 6u; ++pi) {
            const uint64_t c0 = C_arr[kPerms3[pi][0]];
            const uint64_t c1 = C_arr[kPerms3[pi][1]];
            const uint64_t w1 = (c1 / 64ULL) + 1ULL;
            const bool ok = (c0 < (kMaxSingleLayerBytes / sizeof(uint64_t))) &&
                            (w1 <= (kMaxSingleLayerBytes / sizeof(uint64_t)) / (c0 + 1ULL));
            if (!ok) continue;
            const uint64_t lw = (c0 + 1ULL) * w1;
            if (!fits || lw < best_words) {
              fits = true;
              best_words = lw;
            }
          }
        }
        if (!fits) return cost;
        const uint64_t lbytes = best_words * sizeof(uint64_t);
        const uint64_t N_u64 = static_cast<uint64_t>(item_idxs.size());
        auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
          if (a == 0ULL || b == 0ULL) return 0ULL;
          if (a > std::numeric_limits<uint64_t>::max() / b) return std::numeric_limits<uint64_t>::max();
          return a * b;
        };
        auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
          return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
        };
        uint64_t total_ops = N_u64;
        if (lbytes > 0ULL && lbytes > kMaxBitsetTotalBytes / (N_u64 + 1ULL)) {
          const uint64_t ckpt_slots = kMaxBitsetTotalBytes / lbytes;
          const uint64_t max_ckpts = (ckpt_slots >= 2ULL) ? (ckpt_slots - 2ULL) : 0ULL;
          const uint64_t num_intervals = max_ckpts + 1ULL;
          const uint64_t stride = std::max<uint64_t>(1ULL, (N_u64 + num_intervals - 1ULL) / num_intervals);
          const uint64_t bt_ops =
              (max_ckpts == 0ULL) ? sat_mul(N_u64, N_u64 + 1ULL) / 2ULL : sat_mul(N_u64, stride);
          total_ops = sat_add(N_u64, bt_ops);
        }
        cost.dense_fits = true;
        cost.layer_bytes = lbytes;
        cost.est_work_bytes = sat_mul(lbytes, total_ops);
        return cost;
      };

      bool b2_proven_infeasible = false;
      auto run_stage_b_solver = [&](const std::vector<size_t>& item_idxs,
                                    uint64_t sum_item_bytes,
                                    bool eval_general_tail,
                                    const auto& on_solution,
                                    StageBMode stage_mode,
                                    StageBState& st) -> bool {
        enum class DfsResult { Solved, Infeasible, Exhausted };
        if (item_idxs.empty() || sum_item_bytes > sum_rem_bytes || ng == 0 || ng > 8) {
          if (!item_idxs.empty() && sum_item_bytes > sum_rem_bytes) {
            st.proven_infeasible = true;
          }
          return false;
        }
        struct SizeClass {
          uint64_t sz = 0ULL;
          std::vector<size_t> idxs;
        };
        std::vector<SizeClass> classes;
        for (size_t idx : item_idxs) {
          const uint64_t sz = experts[idx].aligned_pair_bytes();
          if (!classes.empty() && classes.back().sz == sz) {
            classes.back().idxs.push_back(idx);
          } else {
            SizeClass sc{};
            sc.sz = sz;
            sc.idxs.push_back(idx);
            classes.push_back(std::move(sc));
          }
        }
        const size_t n_cls = classes.size();
        const uint64_t min_sz = classes.empty() ? 0ULL : classes.back().sz;
        if (n_cls == 0 || min_sz == 0ULL) return false;

        // Precompute exact suffix GCD, suffix total bytes, and suffix item counts across [c .. n_cls-1].
        std::vector<uint64_t> suffix_gcd(n_cls, 1ULL);
        std::vector<uint64_t> suffix_bytes_full(n_cls + 1, 0ULL);
        std::vector<size_t> suffix_cnt(n_cls + 1, 0u);
        suffix_gcd[n_cls - 1] = classes[n_cls - 1].sz;
        suffix_bytes_full[n_cls - 1] =
            static_cast<uint64_t>(classes[n_cls - 1].idxs.size()) * classes[n_cls - 1].sz;
        suffix_cnt[n_cls - 1] = classes[n_cls - 1].idxs.size();
        for (size_t c = n_cls - 1; c-- > 0;) {
          suffix_gcd[c] = std::gcd(classes[c].sz, suffix_gcd[c + 1]);
          suffix_bytes_full[c] = suffix_bytes_full[c + 1] +
                                 static_cast<uint64_t>(classes[c].idxs.size()) * classes[c].sz;
          suffix_cnt[c] = suffix_cnt[c + 1] + classes[c].idxs.size();
        }

        // Canonical dead-state memoization at class boundaries (g == 0), collapsing symmetric bin capacities.
        // Shared across passes (and persisted in StageBState across FastDfsOnly -> TightDfsOnly -> DpOnly):
        // only populated when a subtree finished exhaustively without hitting node_budget.
        std::set<DeadStateKey>& dead_states = st.dead_states;
        static constexpr size_t kMaxDeadStates = 32768u;

        std::vector<size_t> dfs_gpu_map(ng);
        std::vector<uint64_t> rem_dfs(ng, 0ULL);
        std::vector<size_t> total_slots(n_cls, 0u);
        std::vector<std::vector<size_t>> alloc_cnt(n_cls, std::vector<size_t>(ng, 0));

        auto run_dfs_pass = [&](bool gpu_desc, bool take_asc, bool tight_fit, int node_budget) -> DfsResult {
          for (size_t j = 0; j < ng; ++j) dfs_gpu_map[j] = j;
          std::sort(dfs_gpu_map.begin(), dfs_gpu_map.end(), [&](size_t a, size_t b) {
            if (worker_gpu_budgets[a] != worker_gpu_budgets[b]) {
              return gpu_desc ? (worker_gpu_budgets[a] > worker_gpu_budgets[b])
                              : (worker_gpu_budgets[a] < worker_gpu_budgets[b]);
            }
            return a < b;
          });
          for (size_t j = 0; j < ng; ++j) rem_dfs[j] = worker_gpu_budgets[dfs_gpu_map[j]];
          for (size_t c = 0; c < n_cls; ++c) alloc_cnt[c].assign(ng, 0);
          int nodes_left = node_budget;
          bool hit_limit = false;

          auto dfs = [&](auto&& self, size_t c, size_t g, size_t need_cnt, uint64_t rem_need_b) -> bool {
            if (nodes_left <= 0) {
              hit_limit = true;
              return false;
            }
            --nodes_left;
            if (c + 1 == n_cls) {
              // Last (smallest) size class: closed-form O(ng) exact feasibility & assignment!
              const uint64_t sz = classes[c].sz;
              size_t last_slots = 0;
              for (size_t j = 0; j < ng; ++j) {
                const uint64_t s64 = rem_dfs[j] / sz;
                last_slots += (s64 > need_cnt) ? need_cnt : static_cast<size_t>(s64);
              }
              if (last_slots < need_cnt) return false;
              size_t left = need_cnt;
              for (size_t j = 0; j < ng; ++j) {
                const uint64_t s64 = rem_dfs[j] / sz;
                const size_t take = (s64 >= left) ? left : static_cast<size_t>(s64);
                alloc_cnt[c][j] = take;
                rem_dfs[j] -= static_cast<uint64_t>(take) * sz;
                left -= take;
              }
              return true;
            }
            if (need_cnt == 0) {
              return self(self, c + 1, 0, classes[c + 1].idxs.size(), rem_need_b);
            }

            // Sound O(ng * n_cls) pruning combining:
            //  1) Per-bin tight usable-capacity UB (first fitting class p, suffix_gcd[p], avail_p, and
            //     two-pointer max top-m prefix bytes + suffix_bytes_full[t+1] across all t in [p..n_cls-1]).
            //  2) Global prefix item-count lower bound (total_slots[t] >= need_prefix_items(c..t)).
            std::fill(total_slots.begin() + static_cast<std::ptrdiff_t>(c), total_slots.end(), 0u);
            const size_t max_rem_items = need_cnt + suffix_cnt[c + 1];
            uint64_t usable_tot = 0ULL;
            for (size_t j = 0; j < ng; ++j) {
              const uint64_t R = rem_dfs[j];
              if (R < min_sz) continue;
              size_t p = c;
              while (p < n_cls && classes[p].sz > R) ++p;
              if (p >= n_cls) continue;
              const uint64_t d = suffix_gcd[p];
              const uint64_t avail_p = (p == c) ? rem_need_b : suffix_bytes_full[p];
              uint64_t ub = std::min((R / d) * d, avail_p);
              size_t taken_cnt = 0u;
              uint64_t top_sum = 0ULL;
              size_t cur_k = p;
              size_t cur_left = (cur_k == c) ? need_cnt : classes[cur_k].idxs.size();
              for (size_t t = p; t < n_cls; ++t) {
                const uint64_t want_u64 = R / classes[t].sz;
                const size_t want = (want_u64 > max_rem_items) ? max_rem_items
                                                               : static_cast<size_t>(want_u64);
                total_slots[t] += want;
                while (taken_cnt < want && cur_k <= t) {
                  const size_t add = std::min(want - taken_cnt, cur_left);
                  top_sum += static_cast<uint64_t>(add) * classes[cur_k].sz;
                  taken_cnt += add;
                  cur_left -= add;
                  if (cur_left == 0u) {
                    ++cur_k;
                    if (cur_k < n_cls) {
                      cur_left = classes[cur_k].idxs.size();
                    }
                  }
                }
                const uint64_t cand_ub = top_sum + suffix_bytes_full[t + 1];
                if (cand_ub < ub) ub = cand_ub;
              }
              usable_tot += ub;
            }
            if (usable_tot < rem_need_b) return false;
            for (size_t t = c; t < n_cls; ++t) {
              const size_t need_prefix = need_cnt + (suffix_cnt[c + 1] - suffix_cnt[t + 1]);
              if (total_slots[t] < need_prefix) return false;
            }

            DeadStateKey dkey{};
            const bool at_class_entry = (g == 0);
            if (at_class_entry) {
              dkey.c = c;
              for (size_t j = 0; j < ng; ++j) dkey.rem[j] = rem_dfs[j];
              m5_insertion_sort_small(dkey.rem.data(), ng, [](uint64_t a, uint64_t b) { return a < b; });
              if (dead_states.find(dkey) != dead_states.end()) return false;
            }

            const uint64_t sz = classes[c].sz;
            size_t cap_rest = 0;
            for (size_t j = g + 1; j < ng; ++j) {
              const uint64_t s64 = rem_dfs[j] / sz;
              cap_rest += (s64 > need_cnt) ? need_cnt : static_cast<size_t>(s64);
            }
            const size_t min_take = (need_cnt > cap_rest) ? (need_cnt - cap_rest) : 0;
            const uint64_t g_slots_u64 = rem_dfs[g] / sz;
            size_t max_take = (g_slots_u64 >= need_cnt) ? need_cnt : static_cast<size_t>(g_slots_u64);
            // Adjacent-equal-bin symmetry breaking: if bins g-1 and g entered class c with identical
            // remaining capacity, WLOG enforce alloc_cnt[c][g] <= alloc_cnt[c][g - 1].
            if (g > 0 &&
                rem_dfs[g - 1] + static_cast<uint64_t>(alloc_cnt[c][g - 1]) * sz == rem_dfs[g]) {
              max_take = std::min(max_take, alloc_cnt[c][g - 1]);
            }
            if (min_take > max_take) {
              if (at_class_entry && dead_states.size() < kMaxDeadStates) dead_states.insert(dkey);
              return false;
            }

            const bool limit_before = hit_limit;
            const size_t span = max_take - min_take + 1;
            std::vector<size_t> tight_takes;
            if (tight_fit && span > 1) {
              tight_takes.resize(span);
              for (size_t step = 0; step < span; ++step) tight_takes[step] = min_take + step;
              const uint64_t next_gcd = suffix_gcd[c + 1];
              auto residue_key = [&](size_t tk) -> std::pair<uint64_t, uint64_t> {
                const uint64_t left = rem_dfs[g] - static_cast<uint64_t>(tk) * sz;
                if (left == 0ULL) return {0ULL, 0ULL};
                const uint64_t waste = (left < min_sz) ? left : (left % next_gcd);
                return {waste, left};
              };
              std::sort(tight_takes.begin(), tight_takes.end(), [&](size_t a, size_t b) {
                const auto ka = residue_key(a);
                const auto kb = residue_key(b);
                if (ka != kb) return ka < kb;
                return a > b;
              });
            }
            for (size_t step = 0; step < span; ++step) {
              const size_t take = (tight_fit && span > 1)
                                      ? tight_takes[step]
                                      : (take_asc ? (min_take + step) : (max_take - step));
              const uint64_t bytes = static_cast<uint64_t>(take) * sz;
              alloc_cnt[c][g] = take;
              rem_dfs[g] -= bytes;
              const bool ok = (g + 1 == ng)
                                  ? self(self, c + 1, 0, classes[c + 1].idxs.size(), rem_need_b - bytes)
                                  : self(self, c, g + 1, need_cnt - take, rem_need_b - bytes);
              if (ok) return true;
              rem_dfs[g] += bytes;
              alloc_cnt[c][g] = 0;
              if (nodes_left <= 0) {
                hit_limit = true;
                break;
              }
            }
            // Only memoize provably dead states (never memoize when subtree failed due to node-limit cutoff).
            if (at_class_entry && !hit_limit && !limit_before && dead_states.size() < kMaxDeadStates) {
              dead_states.insert(dkey);
            }
            return false;
          };

          if (dfs(dfs, 0, 0, classes[0].idxs.size(), sum_item_bytes)) return DfsResult::Solved;
          return hit_limit ? DfsResult::Exhausted : DfsResult::Infeasible;
        };

        // 3-tier DFS/DP configuration: Tier 1 runs 4 canonical FastDfsOnly passes (65,536 nodes each),
        // Tier 2 runs 2 tight-residue-first TightDfsOnly passes (262,144 nodes each, reusing dead_states),
        // and Tier 3 falls back to cost-ordered DpOnly (exact 64-bit bitset / bounded sparse DP on ng==2..3).
        struct DfsPassCfg {
          bool gpu_desc;
          bool take_asc;
          bool tight_fit;
          int node_budget;
        };
        const DfsPassCfg passes_fast[4] = {
            {true,  false, false, 65536},
            {false, true,  false, 65536},
            {false, false, false, 65536},
            {true,  true,  false, 65536},
        };
        const DfsPassCfg passes_tight[2] = {
            {true,  false, true,  262144},
            {false, false, true,  262144},
        };
        bool& any_solved = st.any_solved;
        bool& proven_infeasible = st.proven_infeasible;
        bool& any_exhausted = st.any_exhausted;
        auto run_pass_batch = [&](const DfsPassCfg* batch, size_t count) -> bool {
          for (size_t bi = 0; bi < count; ++bi) {
            const auto& pcfg = batch[bi];
            const DfsResult res =
                run_dfs_pass(pcfg.gpu_desc, pcfg.take_asc, pcfg.tight_fit, pcfg.node_budget);
            if (res == DfsResult::Solved) {
              any_solved = true;
              std::vector<size_t> assigned_idxs;
              std::vector<int32_t> assigned_gpus;
              assigned_idxs.reserve(item_idxs.size());
              assigned_gpus.reserve(item_idxs.size());
              std::vector<uint64_t> rem_orig = worker_gpu_budgets;
              for (size_t c = 0; c < n_cls; ++c) {
                size_t pos = 0;
                for (size_t j = 0; j < ng; ++j) {
                  const int32_t orig_g = static_cast<int32_t>(dfs_gpu_map[j]);
                  for (size_t t = 0; t < alloc_cnt[c][j]; ++t) {
                    const size_t eidx = classes[c].idxs[pos++];
                    assigned_idxs.push_back(eidx);
                    assigned_gpus.push_back(orig_g);
                    rem_orig[static_cast<size_t>(orig_g)] -= experts[eidx].aligned_pair_bytes();
                  }
                }
              }
              if (on_solution(assigned_idxs, assigned_gpus, rem_orig)) return true;
            } else if (res == DfsResult::Infeasible) {
              proven_infeasible = true;
              break;
            } else {
              any_exhausted = true;
            }
          }
          return false;
        };

        if (stage_mode == StageBMode::FastDfsOnly || stage_mode == StageBMode::Full) {
          if (run_pass_batch(passes_fast, 4u)) return true;
          if (stage_mode == StageBMode::FastDfsOnly) return false;
        }
        if (stage_mode == StageBMode::TightDfsOnly) {
          if (!proven_infeasible && (any_exhausted || any_solved)) {
            if (run_pass_batch(passes_tight, 2u)) return true;
          }
          return false;
        }

        // Exact GCD-normalized 64-bit word-shifted bitset DP (ng == 2 or ng == 3, ZERO state truncation!).
        // Uses direct full storage up to 96 MiB, and checkpointed/0-ckpt rolling storage whenever a single
        // layer fits in <= 48 MiB (kMaxBitsetTotalBytes / 2), with virtual 0-byte layer 0 and strictly <= 96 MiB
        // peak memory during BOTH forward pass and backtracking!
        // Terminal states are scored via the EXACT same unified pack_tail_unified() helper on ordered
        // orig-GPU remainders, never skipping unseen profiles when seen_rem hits its dedup cache cap.
        if (!proven_infeasible && (ng == 2 || ng == 3) && (any_exhausted || any_solved)) {
          const uint64_t g_norm = suffix_gcd[0];
          if (g_norm > 0ULL) {
            std::vector<size_t> dp_gpu_map(ng);
            for (size_t j = 0; j < ng; ++j) dp_gpu_map[j] = j;
            std::sort(dp_gpu_map.begin(), dp_gpu_map.end(), [&](size_t a, size_t b) {
              if (worker_gpu_budgets[a] != worker_gpu_budgets[b]) {
                return worker_gpu_budgets[a] < worker_gpu_budgets[b];
              }
              return a < b;
            });
            std::vector<uint64_t> C(ng, 0ULL);
            uint64_t sum_C = 0ULL;
            for (size_t j = 0; j < ng; ++j) {
              C[j] = worker_gpu_budgets[dp_gpu_map[j]] / g_norm;
              sum_C += C[j];
            }
            const size_t N = item_idxs.size();
            std::vector<uint64_t> items_w(N, 0ULL);
            std::vector<uint64_t> prefix_at(N + 1u, 0ULL);
            uint64_t total_w = 0ULL;
            for (size_t i = 0; i < N; ++i) {
              items_w[i] = experts[item_idxs[i]].aligned_pair_bytes() / g_norm;
              total_w += items_w[i];
              prefix_at[i + 1u] = total_w;
            }
            if (sum_C >= total_w && N > 0) {
              auto bitset_or_shl = [](uint64_t* dst, const uint64_t* src, size_t n_words, uint64_t shift) {
                const size_t ws = static_cast<size_t>(shift >> 6);
                if (ws >= n_words) return;
                const unsigned bs = static_cast<unsigned>(shift & 63u);
                if (bs == 0u) {
                  for (size_t k = 0; k + ws < n_words; ++k) dst[k + ws] |= src[k];
                } else {
                  const unsigned rbs = 64u - bs;
                  for (size_t k = 0; k + ws < n_words; ++k) {
                    const uint64_t v = src[k];
                    if (v == 0ULL) continue;
                    dst[k + ws] |= (v << bs);
                    if (k + ws + 1u < n_words) dst[k + ws + 1u] |= (v >> rbs);
                  }
                }
              };
              auto bitset_mask_range = [](uint64_t* row, size_t n_words, uint64_t lo, uint64_t hi) -> bool {
                if (lo > hi) {
                  std::memset(row, 0, n_words * sizeof(uint64_t));
                  return false;
                }
                const size_t lo_w = static_cast<size_t>(lo >> 6);
                const unsigned lo_b = static_cast<unsigned>(lo & 63u);
                const size_t hi_w = static_cast<size_t>(hi >> 6);
                const unsigned hi_b = static_cast<unsigned>(hi & 63u);
                const size_t clear_lo_end = std::min(lo_w, n_words);
                for (size_t k = 0; k < clear_lo_end; ++k) row[k] = 0ULL;
                if (lo_w < n_words && lo_b > 0u) {
                  row[lo_w] &= (~0ULL << lo_b);
                }
                if (hi_w < n_words && hi_b < 63u) {
                  row[hi_w] &= ((1ULL << (hi_b + 1u)) - 1ULL);
                }
                for (size_t k = hi_w + 1u; k < n_words; ++k) row[k] = 0ULL;
                if (lo_w >= n_words) return false;
                const size_t end_w = std::min(hi_w + 1u, n_words);
                uint64_t acc = 0ULL;
                for (size_t k = lo_w; k < end_w; ++k) acc |= row[k];
                return acc != 0ULL;
              };

              struct RemKey3Hash {
                size_t operator()(const std::array<uint64_t, 3>& k) const noexcept {
                  auto mix = [](uint64_t x) -> uint64_t {
                    x += 0x9e3779b97f4a7c15ULL;
                    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                    return x ^ (x >> 31);
                  };
                  return static_cast<size_t>(mix(k[0]) ^ (mix(k[1]) * 0x9e3779b97f4a7c15ULL) ^
                                             (mix(k[2]) * 0xbf58476d1ce4e5b9ULL));
                }
              };

              const bool has_tail = eval_general_tail && (n_tail_general > 0u);
              // Only classify Stage B1 dense bitset/terminal-scan capping as optional when 0-RAM All-VRAM
              // is already mathematically impossible (Stage B2 proved infeasible, sum_all_spill_bytes > sum_rem_eff,
              // or lb_ram_cnt > 0). Whenever 0-RAM All-VRAM remains feasible, run Stage B1 uncapped!
              const bool is_optional_tail_refine =
                  eval_general_tail &&
                  (cs_dropped == 0u) &&
                  (b2_proven_infeasible || sum_all_spill_bytes > sum_rem_eff || lb_ram_cnt > 0u);
              const bool need_sparse_dp =
                  !any_solved || (has_tail && !ram_fallback.empty() && !is_optional_tail_refine);
              auto improves_best_tail = [&](const TailEvalResult& ev) -> bool {
                if (!has_tail || cs_dropped > 0u) return true;
                return (static_cast<size_t>(ev.ram_cnt) < ram_fallback.size()) ||
                       (static_cast<size_t>(ev.ram_cnt) == ram_fallback.size() &&
                        ev.ram_bytes < ram_fallback_bytes);
              };
              static constexpr uint64_t kMaxBitsetTotalBytes = 96ULL << 20;
              static constexpr uint64_t kMaxSingleLayerBytes = kMaxBitsetTotalBytes / 2ULL;  // 48 MiB -> 2 rolling buffers <= 96 MiB!
              static constexpr uint64_t kMaxOptionalRefineWorkBytes = 2ULL << 30;  // 2 GiB forward work cap ONLY for optional cs_dropped==0 tail refinement
              static constexpr uint64_t kMaxOptionalTermStates = 2000000ULL;       // 2M all-or-nothing terminal popcount cap ONLY for optional refinement
              static constexpr size_t kMaxDistinctRem = 65536u;
              static constexpr size_t kMaxSparseLayerStates = 500000u;
              static constexpr size_t kMaxSparseTotalNodes = 24000000u;

              if (ng == 2) {
                const uint64_t C0 = C[0], C1 = C[1];
                const uint64_t W0_u64 = (C0 / 64ULL) + 1ULL;
                const bool single_fits_2d = (W0_u64 <= kMaxSingleLayerBytes / sizeof(uint64_t));
                const uint64_t layer_bytes_2d = single_fits_2d ? (W0_u64 * sizeof(uint64_t)) : 0ULL;
                const bool refine_work_ok_2d =
                    !is_optional_tail_refine || (layer_bytes_2d == 0ULL) ||
                    (static_cast<uint64_t>(N) <= kMaxOptionalRefineWorkBytes / layer_bytes_2d);
                const bool use_direct_2d =
                    single_fits_2d && refine_work_ok_2d && (layer_bytes_2d <= kMaxBitsetTotalBytes / (N + 1ULL));
                const bool use_ckpt_2d = !use_direct_2d && single_fits_2d && refine_work_ok_2d;
                if (use_direct_2d || use_ckpt_2d) {
                  const size_t W0 = static_cast<size_t>(W0_u64);
                  auto advance_2d = [&](size_t item_i, const uint64_t* src_row, uint64_t* dst_row,
                                        uint64_t cap_u0) -> bool {
                    const uint64_t w = items_w[item_i];
                    const uint64_t pa = prefix_at[item_i + 1u];
                    const uint64_t lo = (pa > C1) ? (pa - C1) : 0ULL;
                    const uint64_t hi = std::min(cap_u0, std::min(C0, pa));
                    const size_t w_eff = std::min(W0, static_cast<size_t>(cap_u0 / 64ULL) + 1u);
                    for (size_t k = 0; k < w_eff; ++k) dst_row[k] = src_row[k];
                    bitset_or_shl(dst_row, src_row, w_eff, w);
                    return bitset_mask_range(dst_row, w_eff, lo, hi);
                  };
                  std::vector<uint64_t> bits;
                  std::vector<uint64_t> cur_buf, nxt_buf, ckpt_bits;
                  size_t stride = 1u;
                  bool any_ok = true;
                  const uint64_t* last_row = nullptr;
                  if (use_direct_2d) {
                    bits.assign((N + 1u) * W0, 0ULL);
                    bits[0] = 1ULL;
                    for (size_t i = 0; i < N; ++i) {
                      any_ok = advance_2d(i, bits.data() + i * W0, bits.data() + (i + 1u) * W0, C0);
                      if (!any_ok) break;
                    }
                    last_row = bits.data() + N * W0;
                  } else {
                    const size_t ckpt_slots = static_cast<size_t>(kMaxBitsetTotalBytes / layer_bytes_2d);
                    const size_t max_ckpts = (ckpt_slots >= 2u) ? (ckpt_slots - 2u) : 0u;
                    const size_t num_intervals = max_ckpts + 1u;
                    stride = std::max<size_t>(1u, (N + num_intervals - 1u) / num_intervals);
                    const size_t num_stored = (N - 1u) / stride;
                    cur_buf.assign(W0, 0ULL);
                    nxt_buf.assign(W0, 0ULL);
                    ckpt_bits.assign(num_stored * W0, 0ULL);
                    cur_buf[0] = 1ULL;
                    for (size_t i = 0; i < N; ++i) {
                      if (i > 0u && i % stride == 0u) {
                        const size_t slot = (i / stride) - 1u;
                        std::memcpy(ckpt_bits.data() + slot * W0, cur_buf.data(), layer_bytes_2d);
                      }
                      any_ok = advance_2d(i, cur_buf.data(), nxt_buf.data(), C0);
                      cur_buf.swap(nxt_buf);
                      if (!any_ok) break;
                    }
                    last_row = cur_buf.data();
                  }
                  if (any_ok) {
                    bool scan_term_2d = true;
                    if (is_optional_tail_refine && has_tail) {
                      uint64_t term_pop = 0ULL;
                      for (size_t wk = 0; wk < W0; ++wk) {
                        term_pop += static_cast<uint64_t>(std::popcount(last_row[wk]));
                        if (term_pop > kMaxOptionalTermStates) {
                          scan_term_2d = false;
                          break;
                        }
                      }
                    }
                    uint64_t best_u0 = 0ULL;
                    TailEvalResult best_ev{};
                    bool found_term = false;
                    std::unordered_set<std::array<uint64_t, 3>, RemKey3Hash> seen_rem;
                    const uint64_t bud0 = worker_gpu_budgets[dp_gpu_map[0]];
                    const uint64_t bud1 = worker_gpu_budgets[dp_gpu_map[1]];
                    for (size_t wk = 0; scan_term_2d && wk < W0; ++wk) {
                      uint64_t word = last_row[wk];
                      while (word != 0ULL) {
                        const unsigned bit = static_cast<unsigned>(std::countr_zero(word));
                        word &= (word - 1ULL);
                        const uint64_t u0 = (static_cast<uint64_t>(wk) << 6) + bit;
                        if (!has_tail) {
                          best_u0 = u0;
                          found_term = true;
                          break;
                        }
                        const uint64_t rb0 = bud0 - u0 * g_norm;
                        const uint64_t rb1 = bud1 - (total_w - u0) * g_norm;
                        if (tail_min_general_b > 0ULL && (found_term || cs_dropped == 0u)) {
                          const uint64_t max_fit = (rb0 / tail_min_general_b) + (rb1 / tail_min_general_b);
                          const size_t rc_ref = found_term
                                                    ? std::min<size_t>(best_ev.ram_cnt,
                                                                       cs_dropped == 0u ? ram_fallback.size() : n_tail_general)
                                                    : ram_fallback.size();
                          const uint64_t need_fit = static_cast<uint64_t>(n_tail_general - rc_ref);
                          if (max_fit < need_fit) continue;
                        }
                        std::array<uint64_t, 3> ord_rem = {0ULL, 0ULL, 0ULL};
                        ord_rem[dp_gpu_map[0]] = rb0;
                        ord_rem[dp_gpu_map[1]] = rb1;
                        if (seen_rem.find(ord_rem) != seen_rem.end()) continue;
                        if (seen_rem.size() < kMaxDistinctRem) seen_rem.insert(ord_rem);
                        const TailEvalResult ev = pack_tail_unified(
                            ord_rem.data(), 2u, /*emit_pack=*/false, nullptr, nullptr, nullptr);
                        if (!found_term || ev.better_than(best_ev)) {
                          best_ev = ev;
                          best_u0 = u0;
                          found_term = true;
                          if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
                        }
                      }
                      if (found_term && (!has_tail || hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes))) break;
                    }
                    if (found_term && improves_best_tail(best_ev)) {
                      std::vector<int32_t> assigned_gpus(N, -1);
                      uint64_t u0 = best_u0;
                      for (size_t i = N; i-- > 0;) {
                        const uint64_t w = items_w[i];
                        const uint64_t p_prev = prefix_at[i];
                        const uint64_t* prev_row = nullptr;
                        if (use_direct_2d) {
                          prev_row = bits.data() + i * W0;
                        } else if (i == 0u) {
                          prev_row = nullptr;
                        } else if (i % stride == 0u) {
                          prev_row = ckpt_bits.data() + ((i / stride) - 1u) * W0;
                        } else {
                          const size_t ck_idx = i / stride;
                          const size_t ck_start = ck_idx * stride;
                          const size_t w_eff = std::min(W0, static_cast<size_t>(u0 / 64ULL) + 1u);
                          if (ck_idx == 0u) {
                            std::memset(cur_buf.data(), 0, w_eff * sizeof(uint64_t));
                            cur_buf[0] = 1ULL;
                          } else {
                            std::memcpy(cur_buf.data(), ckpt_bits.data() + (ck_idx - 1u) * W0,
                                        w_eff * sizeof(uint64_t));
                          }
                          for (size_t s = ck_start; s < i; ++s) {
                            advance_2d(s, cur_buf.data(), nxt_buf.data(), u0);
                            cur_buf.swap(nxt_buf);
                          }
                          prev_row = cur_buf.data();
                        }
                        const bool from_g1 =
                            (i == 0u)
                                ? (u0 == 0ULL)
                                : (u0 <= p_prev && (p_prev - u0) <= C1 &&
                                   ((prev_row[static_cast<size_t>(u0 >> 6)] >> (u0 & 63u)) & 1ULL) != 0ULL);
                        if (from_g1) {
                          assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[1]);
                        } else {
                          assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[0]);
                          u0 -= w;
                        }
                      }
                      std::vector<uint64_t> rem_orig = worker_gpu_budgets;
                      for (size_t i = 0; i < N; ++i) {
                        rem_orig[static_cast<size_t>(assigned_gpus[i])] -=
                            experts[item_idxs[i]].aligned_pair_bytes();
                      }
                      any_solved = true;
                      if (on_solution(item_idxs, assigned_gpus, rem_orig)) return true;
                    } else if (found_term) {
                      any_solved = true;
                    }
                  } else {
                    proven_infeasible = true;
                  }
                } else if (need_sparse_dp && refine_work_ok_2d) {
                  // Sparse fallback for huge C0 where single-layer bitset exceeds 48 MiB.
                  std::vector<uint64_t> suf_item_gcd(N + 1, 1ULL);
                  suf_item_gcd[N - 1] = items_w[N - 1];
                  for (size_t i = N - 1; i-- > 0;) suf_item_gcd[i] = std::gcd(items_w[i], suf_item_gcd[i + 1]);
                  const uint64_t min_item_w = items_w[N - 1];
                  std::unordered_set<uint64_t> seen_sparse;
                  std::vector<uint64_t> cur = {0ULL}, next;
                  std::vector<std::vector<uint32_t>> bt(N);
                  size_t total_bt_nodes = 0u;
                  bool dp_capped = false;
                  uint64_t prefix = 0ULL;
                  for (size_t i = 0; i < N; ++i) {
                    const uint64_t w = items_w[i];
                    const uint64_t prefix_after = prefix + w;
                    const uint64_t rem_w = total_w - prefix_after;
                    const uint64_t d_rem = suf_item_gcd[i + 1];
                    seen_sparse.clear();
                    next.clear();
                    bt[i].clear();
                    auto push1d = [&](uint32_t p_idx, uint64_t nu0, uint32_t g_bit) -> bool {
                      if (nu0 > C0 || (prefix_after - nu0) > C1) return true;
                      if (rem_w > 0ULL) {
                        const uint64_t r0 = C0 - nu0;
                        const uint64_t r1 = C1 - (prefix_after - nu0);
                        const uint64_t ut = (r0 >= min_item_w ? (r0 / d_rem) * d_rem : 0ULL) +
                                            (r1 >= min_item_w ? (r1 / d_rem) * d_rem : 0ULL);
                        if (ut < rem_w) return true;
                      }
                      if (next.size() >= kMaxSparseLayerStates || total_bt_nodes >= kMaxSparseTotalNodes) {
                        dp_capped = true;
                        return false;
                      }
                      if (!seen_sparse.insert(nu0).second) return true;
                      next.push_back(nu0);
                      bt[i].push_back((p_idx << 1u) | g_bit);
                      ++total_bt_nodes;
                      return true;
                    };
                    for (size_t p_idx = 0; p_idx < cur.size(); ++p_idx) {
                      const uint32_t pid = static_cast<uint32_t>(p_idx);
                      if (!push1d(pid, cur[p_idx] + w, 0u)) break;
                      if (!push1d(pid, cur[p_idx], 1u)) break;
                    }
                    prefix = prefix_after;
                    cur.swap(next);
                    if (cur.empty()) break;
                  }
                  if (!cur.empty()) {
                    size_t best_idx = 0u;
                    TailEvalResult best_ev{};
                    bool found_term = false;
                    const uint64_t bud0 = worker_gpu_budgets[dp_gpu_map[0]];
                    const uint64_t bud1 = worker_gpu_budgets[dp_gpu_map[1]];
                    for (size_t t = 0; t < cur.size(); ++t) {
                      if (!has_tail) {
                        best_idx = t;
                        found_term = true;
                        break;
                      }
                      std::array<uint64_t, 3> ord_rem = {0ULL, 0ULL, 0ULL};
                      ord_rem[dp_gpu_map[0]] = bud0 - cur[t] * g_norm;
                      ord_rem[dp_gpu_map[1]] = bud1 - (total_w - cur[t]) * g_norm;
                      const TailEvalResult ev = pack_tail_unified(
                          ord_rem.data(), 2u, /*emit_pack=*/false, nullptr, nullptr, nullptr);
                      if (!found_term || ev.better_than(best_ev)) {
                        best_ev = ev;
                        best_idx = t;
                        found_term = true;
                        if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
                      }
                    }
                    if (found_term && improves_best_tail(best_ev)) {
                      std::vector<int32_t> assigned_gpus(N, -1);
                      size_t walk = best_idx;
                      for (size_t i = N; i-- > 0;) {
                        const uint32_t e = bt[i][walk];
                        assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[static_cast<size_t>(e & 1u)]);
                        walk = static_cast<size_t>(e >> 1u);
                      }
                      std::vector<uint64_t> rem_orig = worker_gpu_budgets;
                      for (size_t i = 0; i < N; ++i) {
                        rem_orig[static_cast<size_t>(assigned_gpus[i])] -=
                            experts[item_idxs[i]].aligned_pair_bytes();
                      }
                      any_solved = true;
                      if (on_solution(item_idxs, assigned_gpus, rem_orig)) return true;
                    } else if (found_term) {
                      any_solved = true;
                    }
                  } else if (!dp_capped) {
                    proven_infeasible = true;
                  }
                }
              } else {
                // ng == 3: exact 2D 64-bit word-shifted bitset DP over (u0, u1), u2 = prefix - u0 - u1 <= C2.
                // Choose optimal (row, bitset_col, implicit_rem) axis permutation across all 6 GPU orders to
                // minimize padded layer_bytes = (C0 + 1) * ((C1 / 64) + 1) * 8 <= 48 MiB (2 rolling buffers <= 96 MiB!).
                static constexpr size_t kPerms3[6][3] = {
                    {0, 1, 2}, {1, 0, 2}, {0, 2, 1}, {2, 0, 1}, {1, 2, 0}, {2, 1, 0},
                };
                bool single_layer_fits = false;
                uint64_t best_layer_words_u64 = 0ULL;
                uint64_t best_c0 = 0ULL;
                uint64_t best_c1 = 0ULL;
                std::array<size_t, 3> best_perm = {dp_gpu_map[0], dp_gpu_map[1], dp_gpu_map[2]};
                std::array<uint64_t, 3> best_C = {C[0], C[1], C[2]};
                for (size_t pi = 0; pi < 6u; ++pi) {
                  const size_t i0 = kPerms3[pi][0];
                  const size_t i1 = kPerms3[pi][1];
                  const size_t i2 = kPerms3[pi][2];
                  const uint64_t c0 = C[i0];
                  const uint64_t c1 = C[i1];
                  const uint64_t w1 = (c1 / 64ULL) + 1ULL;
                  const bool fits =
                      (c0 < (kMaxSingleLayerBytes / sizeof(uint64_t))) &&
                      (w1 <= (kMaxSingleLayerBytes / sizeof(uint64_t)) / (c0 + 1ULL));
                  if (!fits) continue;
                  const uint64_t lwords = (c0 + 1ULL) * w1;
                  if (!single_layer_fits || lwords < best_layer_words_u64 ||
                      (lwords == best_layer_words_u64 && (c0 < best_c0 || (c0 == best_c0 && c1 < best_c1)))) {
                    single_layer_fits = true;
                    best_layer_words_u64 = lwords;
                    best_c0 = c0;
                    best_c1 = c1;
                    best_perm = {dp_gpu_map[i0], dp_gpu_map[i1], dp_gpu_map[i2]};
                    best_C = {C[i0], C[i1], C[i2]};
                  }
                }
                if (single_layer_fits) {
                  dp_gpu_map[0] = best_perm[0];
                  dp_gpu_map[1] = best_perm[1];
                  dp_gpu_map[2] = best_perm[2];
                  C[0] = best_C[0];
                  C[1] = best_C[1];
                  C[2] = best_C[2];
                }
                const uint64_t C0 = C[0], C1 = C[1], C2 = C[2];
                const uint64_t W1_u64 = (C1 / 64ULL) + 1ULL;
                const uint64_t layer_words_u64 = single_layer_fits ? best_layer_words_u64 : 0ULL;
                const uint64_t layer_bytes = layer_words_u64 * sizeof(uint64_t);
                const bool refine_work_ok_3d =
                    !is_optional_tail_refine || (layer_bytes == 0ULL) ||
                    (static_cast<uint64_t>(N) <= kMaxOptionalRefineWorkBytes / layer_bytes);
                const bool use_direct_3d =
                    single_layer_fits && refine_work_ok_3d && (layer_bytes <= kMaxBitsetTotalBytes / (N + 1ULL));
                const bool use_ckpt_3d = !use_direct_3d && single_layer_fits && refine_work_ok_3d;
                if (use_direct_3d || use_ckpt_3d) {
                  const size_t W1 = static_cast<size_t>(W1_u64);
                  const size_t layer_words = static_cast<size_t>(layer_words_u64);
                  auto advance_3d = [&](size_t item_i, const uint64_t* src_layer, const uint8_t* src_act,
                                        uint64_t* dst_layer, uint8_t* dst_act, bool zero_dst,
                                        uint64_t cap_u0, uint64_t cap_u1) -> bool {
                    const uint64_t w = items_w[item_i];
                    const uint64_t pb = prefix_at[item_i];
                    const uint64_t pa = prefix_at[item_i + 1u];
                    const uint64_t u0_max_prev = std::min(cap_u0, std::min(C0, pb));
                    const uint64_t u0_max_next = std::min(cap_u0, std::min(C0, pa));
                    const size_t w1_eff = std::min(W1, static_cast<size_t>(cap_u1 / 64ULL) + 1u);
                    if (zero_dst) {
                      if (w1_eff == W1) {
                        std::memset(dst_layer, 0,
                                    static_cast<size_t>(u0_max_next + 1ULL) * W1 * sizeof(uint64_t));
                      } else {
                        for (uint64_t u0 = 0; u0 <= u0_max_next; ++u0) {
                          std::memset(dst_layer + static_cast<size_t>(u0) * W1, 0,
                                      w1_eff * sizeof(uint64_t));
                        }
                      }
                    }
                    std::memset(dst_act, 0, static_cast<size_t>(u0_max_next + 1ULL));
                    for (uint64_t u0 = 0; u0 <= u0_max_prev; ++u0) {
                      if (!src_act[static_cast<size_t>(u0)]) continue;
                      const uint64_t* src = src_layer + static_cast<size_t>(u0) * W1;
                      uint64_t* dst_same = dst_layer + static_cast<size_t>(u0) * W1;
                      for (size_t k = 0; k < w1_eff; ++k) dst_same[k] |= src[k];
                      bitset_or_shl(dst_same, src, w1_eff, w);
                      dst_act[static_cast<size_t>(u0)] = 1u;
                      if (u0 + w <= u0_max_next) {
                        uint64_t* dst_u0w = dst_layer + static_cast<size_t>(u0 + w) * W1;
                        for (size_t k = 0; k < w1_eff; ++k) dst_u0w[k] |= src[k];
                        dst_act[static_cast<size_t>(u0 + w)] = 1u;
                      }
                    }
                    bool any_next = false;
                    for (uint64_t u0 = 0; u0 <= u0_max_next; ++u0) {
                      if (!dst_act[static_cast<size_t>(u0)]) continue;
                      uint64_t* row = dst_layer + static_cast<size_t>(u0) * W1;
                      const uint64_t hi_u1 = std::min(cap_u1, std::min(C1, pa - u0));
                      const uint64_t lo_u1 = (pa > C2 + u0) ? (pa - C2 - u0) : 0ULL;
                      const bool non_empty = bitset_mask_range(row, w1_eff, lo_u1, hi_u1);
                      dst_act[static_cast<size_t>(u0)] = non_empty ? 1u : 0u;
                      if (non_empty) any_next = true;
                    }
                    return any_next;
                  };

                  std::vector<uint64_t> bits;
                  std::vector<uint64_t> cur_buf, nxt_buf, ckpt_bits;
                  std::vector<std::vector<uint8_t>> ckpt_act;
                  std::vector<uint8_t> row_active(static_cast<size_t>(C0 + 1ULL), 0u);
                  std::vector<uint8_t> next_active(static_cast<size_t>(C0 + 1ULL), 0u);
                  size_t stride = 1u;
                  bool any_ok = true;
                  const uint64_t* last_layer = nullptr;
                  if (use_direct_3d) {
                    bits.assign((N + 1u) * layer_words, 0ULL);
                    bits[0] = 1ULL;
                    row_active[0] = 1u;
                    for (size_t i = 0; i < N; ++i) {
                      any_ok = advance_3d(i, bits.data() + i * layer_words, row_active.data(),
                                          bits.data() + (i + 1u) * layer_words, next_active.data(),
                                          /*zero_dst=*/false, C0, C1);
                      row_active.swap(next_active);
                      if (!any_ok) break;
                    }
                    last_layer = bits.data() + N * layer_words;
                  } else {
                    const size_t ckpt_slots = static_cast<size_t>(kMaxBitsetTotalBytes / layer_bytes);
                    const size_t max_ckpts = (ckpt_slots >= 2u) ? (ckpt_slots - 2u) : 0u;
                    const size_t num_intervals = max_ckpts + 1u;
                    stride = std::max<size_t>(1u, (N + num_intervals - 1u) / num_intervals);
                    const size_t num_stored = (N - 1u) / stride;
                    cur_buf.assign(layer_words, 0ULL);
                    nxt_buf.assign(layer_words, 0ULL);
                    ckpt_bits.assign(num_stored * layer_words, 0ULL);
                    ckpt_act.resize(num_stored);
                    cur_buf[0] = 1ULL;
                    row_active[0] = 1u;
                    for (size_t i = 0; i < N; ++i) {
                      if (i > 0u && i % stride == 0u) {
                        const size_t slot = (i / stride) - 1u;
                        std::memcpy(ckpt_bits.data() + slot * layer_words, cur_buf.data(), layer_bytes);
                        ckpt_act[slot] = row_active;
                      }
                      any_ok = advance_3d(i, cur_buf.data(), row_active.data(),
                                          nxt_buf.data(), next_active.data(),
                                          /*zero_dst=*/true, C0, C1);
                      cur_buf.swap(nxt_buf);
                      row_active.swap(next_active);
                      if (!any_ok) break;
                    }
                    last_layer = cur_buf.data();
                  }

                  if (any_ok) {
                    const uint64_t u0_max_end = std::min(C0, total_w);
                    bool scan_term_3d = true;
                    if (is_optional_tail_refine && has_tail) {
                      uint64_t term_pop = 0ULL;
                      for (uint64_t u0 = 0; u0 <= u0_max_end && term_pop <= kMaxOptionalTermStates; ++u0) {
                        if (!row_active[static_cast<size_t>(u0)]) continue;
                        const uint64_t* row = last_layer + static_cast<size_t>(u0) * W1;
                        for (size_t wk = 0; wk < W1; ++wk) {
                          term_pop += static_cast<uint64_t>(std::popcount(row[wk]));
                          if (term_pop > kMaxOptionalTermStates) break;
                        }
                      }
                      if (term_pop > kMaxOptionalTermStates) scan_term_3d = false;
                    }
                    uint64_t best_u0 = 0ULL, best_u1 = 0ULL;
                    TailEvalResult best_ev{};
                    bool found_term = false;
                    std::unordered_set<std::array<uint64_t, 3>, RemKey3Hash> seen_rem;
                    const uint64_t bud0 = worker_gpu_budgets[dp_gpu_map[0]];
                    const uint64_t bud1 = worker_gpu_budgets[dp_gpu_map[1]];
                    const uint64_t bud2 = worker_gpu_budgets[dp_gpu_map[2]];
                    for (uint64_t u0 = 0; scan_term_3d && u0 <= u0_max_end; ++u0) {
                      if (!row_active[static_cast<size_t>(u0)]) continue;
                      const uint64_t* row = last_layer + static_cast<size_t>(u0) * W1;
                      const uint64_t rb0 = bud0 - u0 * g_norm;
                      const uint64_t s0 = (tail_min_general_b > 0ULL) ? (rb0 / tail_min_general_b) : 0ULL;
                      for (size_t wk = 0; wk < W1; ++wk) {
                        uint64_t word = row[wk];
                        while (word != 0ULL) {
                          const unsigned bit = static_cast<unsigned>(std::countr_zero(word));
                          word &= (word - 1ULL);
                          const uint64_t u1 = (static_cast<uint64_t>(wk) << 6) + bit;
                          if (!has_tail) {
                            best_u0 = u0;
                            best_u1 = u1;
                            found_term = true;
                            break;
                          }
                          const uint64_t rb1 = bud1 - u1 * g_norm;
                          const uint64_t rb2 = bud2 - (total_w - u0 - u1) * g_norm;
                          if (tail_min_general_b > 0ULL && (found_term || cs_dropped == 0u)) {
                            const uint64_t max_fit =
                                s0 + (rb1 / tail_min_general_b) + (rb2 / tail_min_general_b);
                            const size_t rc_ref = found_term
                                                      ? std::min<size_t>(best_ev.ram_cnt,
                                                                         cs_dropped == 0u ? ram_fallback.size() : n_tail_general)
                                                      : ram_fallback.size();
                            const uint64_t need_fit = static_cast<uint64_t>(n_tail_general - rc_ref);
                            if (max_fit < need_fit) continue;
                          }
                          std::array<uint64_t, 3> ord_rem = {0ULL, 0ULL, 0ULL};
                          ord_rem[dp_gpu_map[0]] = rb0;
                          ord_rem[dp_gpu_map[1]] = rb1;
                          ord_rem[dp_gpu_map[2]] = rb2;
                          if (seen_rem.find(ord_rem) != seen_rem.end()) continue;
                          if (seen_rem.size() < kMaxDistinctRem) seen_rem.insert(ord_rem);
                          const TailEvalResult ev = pack_tail_unified(
                              ord_rem.data(), 3u, /*emit_pack=*/false, nullptr, nullptr, nullptr);
                          if (!found_term || ev.better_than(best_ev)) {
                            best_ev = ev;
                            best_u0 = u0;
                            best_u1 = u1;
                            found_term = true;
                            if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
                          }
                        }
                        if (found_term && (!has_tail || hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes))) break;
                      }
                      if (found_term && (!has_tail || hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes))) break;
                    }
                    if (found_term && improves_best_tail(best_ev)) {
                      std::vector<int32_t> assigned_gpus(N, -1);
                      uint64_t u0 = best_u0, u1 = best_u1;
                      for (size_t i = N; i-- > 0;) {
                        const uint64_t w = items_w[i];
                        const uint64_t p_prev = prefix_at[i];
                        const uint64_t* prev_layer = nullptr;
                        if (use_direct_3d) {
                          prev_layer = bits.data() + i * layer_words;
                        } else if (i == 0u) {
                          prev_layer = nullptr;
                        } else if (i % stride == 0u) {
                          prev_layer = ckpt_bits.data() + ((i / stride) - 1u) * layer_words;
                        } else {
                          const size_t ck_idx = i / stride;
                          const size_t ck_start = ck_idx * stride;
                          const size_t w1_eff = std::min(W1, static_cast<size_t>(u1 / 64ULL) + 1u);
                          if (ck_idx == 0u) {
                            std::memset(cur_buf.data(), 0, w1_eff * sizeof(uint64_t));
                            cur_buf[0] = 1ULL;
                            std::memset(row_active.data(), 0, static_cast<size_t>(u0 + 1ULL));
                            row_active[0] = 1u;
                          } else {
                            const size_t slot = ck_idx - 1u;
                            const uint64_t* ck_src = ckpt_bits.data() + slot * layer_words;
                            if (w1_eff == W1) {
                              std::memcpy(cur_buf.data(), ck_src,
                                          static_cast<size_t>(u0 + 1ULL) * W1 * sizeof(uint64_t));
                            } else {
                              for (uint64_t r0 = 0; r0 <= u0; ++r0) {
                                std::memcpy(cur_buf.data() + static_cast<size_t>(r0) * W1,
                                            ck_src + static_cast<size_t>(r0) * W1,
                                            w1_eff * sizeof(uint64_t));
                              }
                            }
                            std::memcpy(row_active.data(), ckpt_act[slot].data(),
                                        static_cast<size_t>(u0 + 1ULL));
                          }
                          for (size_t s = ck_start; s < i; ++s) {
                            advance_3d(s, cur_buf.data(), row_active.data(),
                                       nxt_buf.data(), next_active.data(),
                                       /*zero_dst=*/true, u0, u1);
                            cur_buf.swap(nxt_buf);
                            row_active.swap(next_active);
                          }
                          prev_layer = cur_buf.data();
                        }
                        auto has_prev = [&](uint64_t pu0, uint64_t pu1) -> bool {
                          if (i == 0u) return (pu0 == 0ULL && pu1 == 0ULL);
                          if (pu0 > C0 || pu1 > C1 || pu0 + pu1 > p_prev || (p_prev - pu0 - pu1) > C2) {
                            return false;
                          }
                          const uint64_t word =
                              prev_layer[static_cast<size_t>(pu0) * W1 + static_cast<size_t>(pu1 >> 6)];
                          return ((word >> (pu1 & 63u)) & 1ULL) != 0ULL;
                        };
                        if (has_prev(u0, u1)) {
                          assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[2]);
                        } else if (u1 >= w && has_prev(u0, u1 - w)) {
                          assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[1]);
                          u1 -= w;
                        } else {
                          assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[0]);
                          u0 -= w;
                        }
                      }
                      std::vector<uint64_t> rem_orig = worker_gpu_budgets;
                      for (size_t i = 0; i < N; ++i) {
                        rem_orig[static_cast<size_t>(assigned_gpus[i])] -=
                            experts[item_idxs[i]].aligned_pair_bytes();
                      }
                      any_solved = true;
                      if (on_solution(item_idxs, assigned_gpus, rem_orig)) return true;
                    } else if (found_term) {
                      any_solved = true;
                    }
                  } else {
                    proven_infeasible = true;
                  }
                } else if (need_sparse_dp && refine_work_ok_3d && C0 < (1ULL << 32) && C1 < (1ULL << 32)) {
                  // Sparse fallback for huge C0*C1 where single-layer bitset exceeds 48 MiB.
                  std::vector<uint64_t> suf_item_gcd(N + 1, 1ULL);
                  suf_item_gcd[N - 1] = items_w[N - 1];
                  for (size_t i = N - 1; i-- > 0;) suf_item_gcd[i] = std::gcd(items_w[i], suf_item_gcd[i + 1]);
                  const uint64_t min_item_w = items_w[N - 1];
                  std::unordered_set<uint64_t> seen_sparse;
                  struct State2D {
                    uint64_t u0;
                    uint64_t u1;
                  };
                  std::vector<State2D> cur = {{0ULL, 0ULL}}, next;
                  std::vector<std::vector<uint32_t>> bt(N);
                  size_t total_bt_nodes = 0u;
                  bool dp_capped = false;
                  uint64_t prefix = 0ULL;
                  for (size_t i = 0; i < N; ++i) {
                    const uint64_t w = items_w[i];
                    const uint64_t prefix_after = prefix + w;
                    const uint64_t rem_w = total_w - prefix_after;
                    const uint64_t d_rem = suf_item_gcd[i + 1];
                    seen_sparse.clear();
                    next.clear();
                    bt[i].clear();
                    auto push2d = [&](uint32_t p_idx, uint64_t nu0, uint64_t nu1, uint32_t g_bit) -> bool {
                      if (nu0 > C0 || nu1 > C1 || (prefix_after - nu0 - nu1) > C2) return true;
                      if (rem_w > 0ULL) {
                        const uint64_t r0 = C0 - nu0;
                        const uint64_t r1 = C1 - nu1;
                        const uint64_t r2 = C2 - (prefix_after - nu0 - nu1);
                        const uint64_t ut = (r0 >= min_item_w ? (r0 / d_rem) * d_rem : 0ULL) +
                                            (r1 >= min_item_w ? (r1 / d_rem) * d_rem : 0ULL) +
                                            (r2 >= min_item_w ? (r2 / d_rem) * d_rem : 0ULL);
                        if (ut < rem_w) return true;
                      }
                      if (next.size() >= kMaxSparseLayerStates || total_bt_nodes >= kMaxSparseTotalNodes) {
                        dp_capped = true;
                        return false;
                      }
                      const uint64_t key = (nu0 << 32) | nu1;
                      if (!seen_sparse.insert(key).second) return true;
                      next.push_back({nu0, nu1});
                      bt[i].push_back((p_idx << 2u) | g_bit);
                      ++total_bt_nodes;
                      return true;
                    };
                    for (size_t p_idx = 0; p_idx < cur.size(); ++p_idx) {
                      const uint32_t pid = static_cast<uint32_t>(p_idx);
                      const uint64_t u0 = cur[p_idx].u0;
                      const uint64_t u1 = cur[p_idx].u1;
                      if (!push2d(pid, u0 + w, u1, 0u)) break;
                      if (!push2d(pid, u0, u1 + w, 1u)) break;
                      if (!push2d(pid, u0, u1, 2u)) break;
                    }
                    prefix = prefix_after;
                    cur.swap(next);
                    if (cur.empty()) break;
                  }
                  if (!cur.empty()) {
                    size_t best_idx = 0u;
                    TailEvalResult best_ev{};
                    bool found_term = false;
                    const uint64_t bud0 = worker_gpu_budgets[dp_gpu_map[0]];
                    const uint64_t bud1 = worker_gpu_budgets[dp_gpu_map[1]];
                    const uint64_t bud2 = worker_gpu_budgets[dp_gpu_map[2]];
                    for (size_t t = 0; t < cur.size(); ++t) {
                      if (!has_tail) {
                        best_idx = t;
                        found_term = true;
                        break;
                      }
                      std::array<uint64_t, 3> ord_rem = {0ULL, 0ULL, 0ULL};
                      ord_rem[dp_gpu_map[0]] = bud0 - cur[t].u0 * g_norm;
                      ord_rem[dp_gpu_map[1]] = bud1 - cur[t].u1 * g_norm;
                      ord_rem[dp_gpu_map[2]] = bud2 - (total_w - cur[t].u0 - cur[t].u1) * g_norm;
                      const TailEvalResult ev = pack_tail_unified(
                          ord_rem.data(), 3u, /*emit_pack=*/false, nullptr, nullptr, nullptr);
                      if (!found_term || ev.better_than(best_ev)) {
                        best_ev = ev;
                        best_idx = t;
                        found_term = true;
                        if (hits_tail_lb(best_ev.ram_cnt, best_ev.ram_bytes)) break;
                      }
                    }
                    if (found_term && improves_best_tail(best_ev)) {
                      std::vector<int32_t> assigned_gpus(N, -1);
                      size_t walk = best_idx;
                      for (size_t i = N; i-- > 0;) {
                        const uint32_t e = bt[i][walk];
                        assigned_gpus[i] = static_cast<int32_t>(dp_gpu_map[static_cast<size_t>(e & 3u)]);
                        walk = static_cast<size_t>(e >> 2u);
                      }
                      std::vector<uint64_t> rem_orig = worker_gpu_budgets;
                      for (size_t i = 0; i < N; ++i) {
                        rem_orig[static_cast<size_t>(assigned_gpus[i])] -=
                            experts[item_idxs[i]].aligned_pair_bytes();
                      }
                      any_solved = true;
                      if (on_solution(item_idxs, assigned_gpus, rem_orig)) return true;
                    } else if (found_term) {
                      any_solved = true;
                    }
                  } else if (!dp_capped) {
                    proven_infeasible = true;
                  }
                }
              }
            } else if (N > 0) {
              proven_infeasible = true;
            }
          }
        }

        // Run the 2 heavier tight-residue-first DFS passes in Full mode whenever global optimality
        // has not yet been reached (in 3-tier orchestration, TightDfsOnly runs BEFORE DpOnly!).
        if (stage_mode == StageBMode::Full && !proven_infeasible && (any_exhausted || any_solved)) {
          if (run_pass_batch(passes_tight, 2u)) return true;
        }
        return any_solved;
      };

      // Stage B 3-Tier Orchestration (FastDfsOnly -> TightDfsOnly -> Cost-Ordered DpOnly):
      //  Tier 1 (FastDfsOnly, < 5 ms): B2 first (when 0-RAM All-VRAM feasible), then B1.
      //  Tier 2 (TightDfsOnly, < 20 ms, reusing dead_states): B2 first, then B1 — solves tight-residue
      //          All-VRAM cases in milliseconds before ANY dense/sparse DP ever runs!
      //  Tier 3 (DpOnly, cost-ordered): run whichever of B1/B2 has smaller dense DP est_work_bytes first
      //          (or bounded B2 sparse DP before a > 2 GiB B1 dense DP), skipping the second DP on hit!
      if (!is_globally_optimal() && !ram_fallback.empty() && ng <= 8) {
        const bool can_try_b2 = (sum_all_spill_bytes <= sum_rem_eff) && (lb_ram_cnt == 0u) &&
                                (n_cs < spill_idxs.size());
        const bool can_try_b1 = (n_cs > 0u) && (sum_cs_bytes <= sum_rem_eff);
        std::vector<size_t> all_idxs;
        std::vector<size_t> req_idxs;
        if (can_try_b2) {
          all_idxs = spill_idxs;
          std::sort(all_idxs.begin(), all_idxs.end(), [&](size_t a, size_t b) {
            const uint64_t na = experts[a].aligned_pair_bytes();
            const uint64_t nb = experts[b].aligned_pair_bytes();
            if (na != nb) return na > nb;
            return spill_cmp(a, b);
          });
        }
        if (can_try_b1) {
          req_idxs.assign(spill_idxs.begin(), spill_idxs.begin() + static_cast<std::ptrdiff_t>(n_cs));
        }
        auto on_b2_sol = [&](const std::vector<size_t>& assigned_idxs,
                             const std::vector<int32_t>& assigned_gpus,
                             const std::vector<uint64_t>&) -> bool {
          std::vector<size_t> dfs_picked = assigned_idxs;
          std::vector<int32_t> dfs_gpu = assigned_gpus;
          std::vector<size_t> dfs_ram;
          consider_pack(dfs_picked, dfs_gpu, dfs_ram, 0u);
          return true;
        };
        auto on_b1_sol = [&](const std::vector<size_t>& assigned_idxs,
                             const std::vector<int32_t>& assigned_gpus,
                             const std::vector<uint64_t>& rem_orig) -> bool {
          std::vector<size_t> dfs_picked = assigned_idxs;
          std::vector<int32_t> dfs_gpu = assigned_gpus;
          std::vector<size_t> dfs_ram;
          pack_tail_general(rem_orig, dfs_picked, dfs_gpu, dfs_ram);
          consider_pack(dfs_picked, dfs_gpu, dfs_ram, 0u);
          return is_globally_optimal();
        };

        StageBState st_b2{};
        StageBState st_b1{};
        // Tier 1: FastDfsOnly (B2 -> B1)
        if (can_try_b2) {
          run_stage_b_solver(all_idxs, sum_all_spill_bytes, /*eval_general_tail=*/false,
                             on_b2_sol, StageBMode::FastDfsOnly, st_b2);
          b2_proven_infeasible = st_b2.proven_infeasible;
        }
        if (!is_globally_optimal() && can_try_b1) {
          run_stage_b_solver(req_idxs, sum_cs_bytes, /*eval_general_tail=*/true,
                             on_b1_sol, StageBMode::FastDfsOnly, st_b1);
        }
        // Tier 2: TightDfsOnly (B2 -> B1, reusing dead_states from Tier 1)
        if (!is_globally_optimal() && can_try_b2 && !st_b2.proven_infeasible &&
            (st_b2.any_exhausted || st_b2.any_solved)) {
          run_stage_b_solver(all_idxs, sum_all_spill_bytes, /*eval_general_tail=*/false,
                             on_b2_sol, StageBMode::TightDfsOnly, st_b2);
          b2_proven_infeasible = st_b2.proven_infeasible;
        }
        if (!is_globally_optimal() && can_try_b1 && !st_b1.proven_infeasible &&
            (st_b1.any_exhausted || st_b1.any_solved)) {
          run_stage_b_solver(req_idxs, sum_cs_bytes, /*eval_general_tail=*/true,
                             on_b1_sol, StageBMode::TightDfsOnly, st_b1);
        }
        // Tier 3: Cost-Ordered DpOnly
        if (!is_globally_optimal()) {
          const bool b2_rem = can_try_b2 && !st_b2.proven_infeasible &&
                              (st_b2.any_exhausted || st_b2.any_solved);
          const bool b1_rem = can_try_b1 && !st_b1.proven_infeasible &&
                              (st_b1.any_exhausted || st_b1.any_solved);
          if (b2_rem && b1_rem) {
            const StageBDpCost cost_b1 = estimate_stage_b_dp_cost(req_idxs, sum_cs_bytes);
            const StageBDpCost cost_b2 = estimate_stage_b_dp_cost(all_idxs, sum_all_spill_bytes);
            static constexpr uint64_t kHugeB1DpWorkBytes = 2ULL << 30;
            const bool run_b2_first =
                (cost_b2.dense_fits && (!cost_b1.dense_fits || cost_b2.est_work_bytes < cost_b1.est_work_bytes)) ||
                (!cost_b2.dense_fits && (!cost_b1.dense_fits || cost_b1.est_work_bytes > kHugeB1DpWorkBytes));
            if (run_b2_first) {
              run_stage_b_solver(all_idxs, sum_all_spill_bytes, /*eval_general_tail=*/false,
                                 on_b2_sol, StageBMode::DpOnly, st_b2);
              b2_proven_infeasible = st_b2.proven_infeasible;
              if (!is_globally_optimal()) {
                run_stage_b_solver(req_idxs, sum_cs_bytes, /*eval_general_tail=*/true,
                                   on_b1_sol, StageBMode::DpOnly, st_b1);
              }
            } else {
              run_stage_b_solver(req_idxs, sum_cs_bytes, /*eval_general_tail=*/true,
                                 on_b1_sol, StageBMode::DpOnly, st_b1);
              if (!is_globally_optimal()) {
                run_stage_b_solver(all_idxs, sum_all_spill_bytes, /*eval_general_tail=*/false,
                                   on_b2_sol, StageBMode::DpOnly, st_b2);
                b2_proven_infeasible = st_b2.proven_infeasible;
              }
            }
          } else if (b2_rem) {
            run_stage_b_solver(all_idxs, sum_all_spill_bytes, /*eval_general_tail=*/false,
                               on_b2_sol, StageBMode::DpOnly, st_b2);
            b2_proven_infeasible = st_b2.proven_infeasible;
          } else if (b1_rem) {
            run_stage_b_solver(req_idxs, sum_cs_bytes, /*eval_general_tail=*/true,
                               on_b1_sol, StageBMode::DpOnly, st_b1);
          }
        }
      }
    }
    for (size_t idx : ram_fallback) {
      plan.tier[idx] = M5ExpertTier::LocalRam;
      plan.local_ram_bytes += experts[idx].pair_bytes();
      ++plan.local_ram_count;
    }

    if (!picked_for_remote.empty()) {
      // Re-partition the exact set of RemoteAux-selected experts with per-layer proportional
      // balancing across all worker GPUs so every layer executes across all worker GPUs in parallel!
      // If tight bin-packing fragmentation drops an expert during re-partition, keep the proven
      // 100%-fitting initial assignment so 2-server all-VRAM is never lost to fragmentation.
      std::vector<M5PlacementExpert> rem_items;
      rem_items.reserve(picked_for_remote.size());
      for (size_t idx : picked_for_remote) rem_items.push_back(experts[idx]);
      const M5WorkerPartitionResult wp = plan_m5_worker_gpu_partition(rem_items, worker_gpu_budgets);
      const std::vector<int32_t>& chosen_gpu = (wp.unfit_count == 0) ? wp.gpu_of_item : picked_initial_gpu;
      for (size_t k = 0; k < picked_for_remote.size(); ++k) {
        const size_t idx = picked_for_remote[k];
        if (chosen_gpu[k] >= 0) {
          plan.tier[idx] = M5ExpertTier::RemoteAux;
          plan.remote_gpu[idx] = chosen_gpu[k];
          plan.remote_vram_bytes += experts[idx].pair_bytes();
          ++plan.remote_vram_count;
        } else {
          plan.tier[idx] = M5ExpertTier::LocalRam;
          plan.local_ram_bytes += experts[idx].pair_bytes();
          ++plan.local_ram_count;
        }
      }
    }

    plan.all_vram_2server = (plan.local_ram_count == 0);
    (void)allow_overflow;
    return plan;
  };

  // Pass 1: Optimistic 100% 2-Server All-VRAM check (zero staging, zero dynamic cache carve-out).
  M5ThreeTierPlan opt = build_plan(local_rank_budgets_all_vram, false);
  if (opt.all_vram_2server) {
    opt.returned_pass1 = true;
    return opt;
  }

  // Pass 2: Overflow exists -> reserve staging + optional dynamic cache carve-out on local ranks,
  // pack static Local VRAM -> RemoteAux -> Local RAM overflow.
  // When `preserve_cannot_stage_static` is true, ranks marked in `rank_cannot_stage` retain their full
  // static `local_rank_budgets_all_vram[r]` (0 staging, 0 dyn carve-out) and drain remaining experts to RemoteAux;
  // when false, they use `local_rank_budgets_with_offload[r]` (allowing full-remote packing when smaller
  // local items are needed to complete exact remote bin packing).
  std::vector<uint64_t> offload_static_budgets(W, 0ULL);
  for (size_t r = 0; r < W; ++r) {
    const bool keep_static_r =
        preserve_cannot_stage_static && rank_cannot_stage &&
        r < rank_cannot_stage->size() && ((*rank_cannot_stage)[r] != 0u);
    if (keep_static_r) {
      offload_static_budgets[r] = local_rank_budgets_all_vram[r];
    } else {
      const uint64_t b = (r < local_rank_budgets_with_offload.size())
                             ? local_rank_budgets_with_offload[r]
                             : local_rank_budgets_all_vram[r];
      offload_static_budgets[r] = static_cast<uint64_t>(static_cast<double>(b) * (1.0 - dyn_frac));
    }
  }
  return build_plan(offload_static_budgets, true);
}

M5ThreeTierFeasibility m5_check_3tier_plan_feasible(
    int W,
    const std::vector<M5PlacementExpert>& experts,
    const M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& raw_rank_budgets,
    const std::vector<uint64_t>& rank_mtp_bytes,
    const std::vector<uint8_t>& rank_mtp_offload,
    const std::vector<uint64_t>& rank_stage_bytes) {
  M5ThreeTierFeasibility f{};
  if (W <= 0) {
    f.stage_feasible = false;
    f.loadable = false;
    f.feasible = false;
    return f;
  }
  std::vector<uint64_t> rank_static_used(static_cast<size_t>(W), 0ULL);
  std::vector<uint8_t> rank_has_local_ram(static_cast<size_t>(W), 0u);
  const size_t n = std::min(experts.size(), plan.tier.size());
  for (size_t i = 0; i < n; ++i) {
    const int rr = experts[i].rank;
    if (rr < 0 || rr >= W) continue;
    const size_t ru = static_cast<size_t>(rr);
    if (plan.tier[i] == M5ExpertTier::LocalVram) {
      rank_static_used[ru] += experts[i].pair_bytes();
    } else if (plan.tier[i] == M5ExpertTier::LocalRam) {
      rank_has_local_ram[ru] = 1u;
    }
  }
  for (int r = 0; r < W; ++r) {
    const size_t ru = static_cast<size_t>(r);
    const bool mtp_off = (ru < rank_mtp_offload.size()) && (rank_mtp_offload[ru] != 0u);
    const bool needs_stage = mtp_off || (rank_has_local_ram[ru] != 0u);
    const uint64_t mtp_res_b = (!mtp_off && ru < rank_mtp_bytes.size()) ? rank_mtp_bytes[ru] : 0ULL;
    const uint64_t stage_need = (needs_stage && ru < rank_stage_bytes.size()) ? rank_stage_bytes[ru] : 0ULL;
    const uint64_t raw_b = (ru < raw_rank_budgets.size()) ? raw_rank_budgets[ru] : 0ULL;
    const uint64_t total_need = mtp_res_b + rank_static_used[ru] + stage_need;
    if (total_need > raw_b) {
      f.stage_feasible = false;
      f.overcommit_rank = r;
      f.overcommit_need = total_need;
      f.overcommit_budget = raw_b;
      break;
    }
  }
  f.loadable = (plan.local_ram_count == 0u) || (plan.remote_vram_count > 0u);
  f.feasible = f.stage_feasible && f.loadable;
  return f;
}

M5ThreeTierShardChoice select_best_m5_3tier_shard_plan(
    int E, int n_nv, int n_aux, int explicit_aux_exps,
    const std::vector<M5ThreeTierLayerSpec>& layers,
    const std::vector<uint64_t>& local_budgets_all_vram,
    const std::vector<uint64_t>& local_budgets_with_offload,
    double local_dyn_cache_frac,
    const std::vector<uint64_t>& worker_gpu_budgets,
    const M5ThreeTierShardOptions& opts) {
  M5ThreeTierShardChoice best;
  const int W = n_nv + n_aux;
  if (n_nv < 2 || n_aux < 1 || E < W || static_cast<int>(local_budgets_all_vram.size()) != W) {
    return best;
  }

  std::vector<uint64_t> layer_pair_bytes;
  layer_pair_bytes.reserve(layers.size());
  uint64_t trunk_pair_bytes = 0ULL;
  uint64_t aligned_trunk_bytes = 0ULL;
  uint64_t layers_max_up = 0ULL;
  uint64_t layers_max_dn = 0ULL;
  bool any_non_uniform_prior = false;
  for (const auto& ls : layers) {
    const uint64_t pb = ls.up_bytes + ls.dn_bytes;
    layer_pair_bytes.push_back(pb);
    trunk_pair_bytes += pb;
    aligned_trunk_bytes += m5_ra_align256(ls.up_bytes) + m5_ra_align256(ls.dn_bytes);
    layers_max_up = std::max(layers_max_up, ls.up_bytes);
    layers_max_dn = std::max(layers_max_dn, ls.dn_bytes);
    if (!any_non_uniform_prior) {
      for (float p : ls.prior_pop) {
        if (p != 1.0f) {
          any_non_uniform_prior = true;
          break;
        }
      }
    }
  }
  const int n_moe_layers = std::max(1, static_cast<int>(layers.size()));
  const double dyn_frac = std::clamp(local_dyn_cache_frac, 0.0, 0.5);
  const bool has_mtp_mode = (static_cast<int>(opts.rank_mtp_bytes.size()) == W);
  const bool has_lead_res = (static_cast<int>(opts.rank_lead_ra_reserve.size()) == W);

  // Derive post-MTP effective budgets for candidate generation (and pre-lead-reserve budgets when supplied).
  std::vector<uint64_t> gen_bud_av(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> gen_bud_off(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> gen_bud_mtp_pres(static_cast<size_t>(W), 0ULL);
  std::vector<uint64_t> gen_bud_pre_lead(static_cast<size_t>(W), 0ULL);
  bool any_tight_mtp = false;
  bool any_nonzero_lead_res = false;
  for (int r = 0; r < W; ++r) {
    const size_t ru = static_cast<size_t>(r);
    const uint64_t max_u = (ru < opts.rank_max_up_bytes.size()) ? opts.rank_max_up_bytes[ru] : layers_max_up;
    const uint64_t max_d = (ru < opts.rank_max_dn_bytes.size()) ? opts.rank_max_dn_bytes[ru] : layers_max_dn;
    const uint64_t mtp_b = has_mtp_mode ? opts.rank_mtp_bytes[ru] : 0ULL;
    const uint64_t lead_r = has_lead_res ? opts.rank_lead_ra_reserve[ru] : 0ULL;
    if (lead_r > 0ULL) any_nonzero_lead_res = true;

    if (has_mtp_mode) {
      const uint64_t raw = local_budgets_all_vram[ru];
      if (raw >= mtp_b) {
        const uint64_t post = raw - mtp_b;
        const uint64_t stg = m5_compute_s3_stage_bytes(post, max_u, max_d);
        gen_bud_av[ru] = post;
        gen_bud_off[ru] = static_cast<uint64_t>(static_cast<double>((post > stg) ? (post - stg) : 0ULL) * (1.0 - dyn_frac));
        if (mtp_b > 0ULL && post < (1ULL << 30) && trunk_pair_bytes > 0ULL) {
          gen_bud_mtp_pres[ru] = (post / trunk_pair_bytes) * trunk_pair_bytes;
          any_tight_mtp = true;
        } else {
          gen_bud_mtp_pres[ru] = post;
        }
      } else {
        const uint64_t stg = m5_compute_s3_stage_bytes(raw, max_u, max_d);
        const uint64_t avail = (raw > stg) ? (raw - stg) : 0ULL;
        gen_bud_av[ru] = avail;
        gen_bud_off[ru] = static_cast<uint64_t>(static_cast<double>(avail) * (1.0 - dyn_frac));
        gen_bud_mtp_pres[ru] = avail;
      }
      const uint64_t pre_raw = raw + lead_r;
      gen_bud_pre_lead[ru] = (pre_raw > mtp_b) ? (pre_raw - mtp_b) : 0ULL;
    } else {
      gen_bud_av[ru] = local_budgets_all_vram[ru];
      const uint64_t b_off = (ru < local_budgets_with_offload.size())
                                 ? local_budgets_with_offload[ru]
                                 : local_budgets_all_vram[ru];
      gen_bud_off[ru] = static_cast<uint64_t>(static_cast<double>(b_off) * (1.0 - dyn_frac));
      gen_bud_mtp_pres[ru] = gen_bud_av[ru];
      gen_bud_pre_lead[ru] = local_budgets_all_vram[ru] + lead_r;
    }
  }

  auto split_nv_aux = [&](const std::vector<uint64_t>& all_b,
                          std::vector<uint64_t>& nv_b, std::vector<uint64_t>& aux_b) {
    nv_b.assign(all_b.begin(), all_b.begin() + n_nv);
    aux_b.assign(all_b.begin() + n_nv, all_b.end());
  };

  std::vector<M5EpAuxShardPlan> cands;
  auto add_cand = [&](const M5EpAuxShardPlan& raw_sp) {
    if (static_cast<int>(raw_sp.nv_el.size()) != n_nv || static_cast<int>(raw_sp.aux_el.size()) != n_aux) return;
    int sum = 0;
    for (int v : raw_sp.nv_el) {
      if (v < 1) return;
      sum += v;
    }
    for (int v : raw_sp.aux_el) {
      if (v < 1) return;
      sum += v;
    }
    if (sum != E) return;
    for (const auto& existing : cands) {
      if (existing.nv_el == raw_sp.nv_el && existing.aux_el == raw_sp.aux_el) return;
    }
    // Normalize e0/aux_tot/max fields cleanly from (nv_el, aux_el) so every candidate has contiguous [0..E).
    M5EpAuxShardPlan sp = raw_sp;
    sp.nv_e0.assign(static_cast<size_t>(n_nv), 0);
    sp.aux_e0.assign(static_cast<size_t>(n_aux), 0);
    sp.nv_max_exps = 0;
    sp.aux_max_exps = 0;
    int cur = 0;
    for (int r = 0; r < n_nv; ++r) {
      sp.nv_e0[static_cast<size_t>(r)] = cur;
      cur += sp.nv_el[static_cast<size_t>(r)];
      sp.nv_max_exps = std::max(sp.nv_max_exps, sp.nv_el[static_cast<size_t>(r)]);
    }
    int aux_sum = 0;
    for (int a = 0; a < n_aux; ++a) {
      sp.aux_e0[static_cast<size_t>(a)] = cur;
      cur += sp.aux_el[static_cast<size_t>(a)];
      aux_sum += sp.aux_el[static_cast<size_t>(a)];
      sp.aux_max_exps = std::max(sp.aux_max_exps, sp.aux_el[static_cast<size_t>(a)]);
    }
    sp.total_aux_exps = aux_sum;
    sp.fits = (cur == E);
    cands.push_back(std::move(sp));
  };

  auto add_legacy_cands = [&](const std::vector<uint64_t>& nv_b, const std::vector<uint64_t>& aux_b) {
    if (trunk_pair_bytes == 0ULL) return;
    int min_nv_cap = E;
    for (int r = 0; r < n_nv; ++r) {
      const uint64_t cap = std::min<uint64_t>(static_cast<uint64_t>(E), nv_b[static_cast<size_t>(r)] / trunk_pair_bytes);
      min_nv_cap = std::min(min_nv_cap, static_cast<int>(cap));
    }
    std::vector<int> aux_caps(static_cast<size_t>(n_aux), 0);
    for (int a = 0; a < n_aux; ++a) {
      const uint64_t cap = std::min<uint64_t>(static_cast<uint64_t>(E), aux_b[static_cast<size_t>(a)] / trunk_pair_bytes);
      aux_caps[static_cast<size_t>(a)] = static_cast<int>(cap);
    }
    const int req_aux = (explicit_aux_exps >= 0) ? explicit_aux_exps : default_m5_ep_aux_exps(E, n_nv, n_aux);
    add_cand(plan_m5_ep_aux_shards(E, n_nv, min_nv_cap, aux_caps, req_aux, explicit_aux_exps >= 0));
    if (explicit_aux_exps < 0) {
      double sum_nv = 0.0, sum_aux = 0.0;
      for (uint64_t b : nv_b) sum_nv += static_cast<double>(b);
      for (uint64_t b : aux_b) sum_aux += static_cast<double>(b);
      if (sum_nv + sum_aux > 0.0) {
        const int prop_aux = std::clamp(
            static_cast<int>(std::llround((static_cast<double>(E) * sum_aux) / (sum_nv + sum_aux))),
            n_aux, E - n_nv);
        add_cand(plan_m5_ep_aux_shards(E, n_nv, min_nv_cap, aux_caps, prop_aux, /*explicit_aux_exps=*/true));
      }
    }
  };

  std::vector<uint64_t> nv_av, aux_av, nv_off, aux_off;
  split_nv_aux(gen_bud_av, nv_av, aux_av);
  split_nv_aux(gen_bud_off, nv_off, aux_off);

  // 1. Exact per-layer marginal-byte-gain sharding on All-VRAM budgets.
  add_cand(plan_m5_ep_aux_shards_proportional(E, nv_av, aux_av, explicit_aux_exps, layer_pair_bytes));

  // 2. Tight-MTP-preserving exact per-layer sharding (protects <1 GiB post-MTP ranks from MTP offload).
  if (any_tight_mtp) {
    std::vector<uint64_t> nv_mp, aux_mp;
    split_nv_aux(gen_bud_mtp_pres, nv_mp, aux_mp);
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_mp, aux_mp, explicit_aux_exps, layer_pair_bytes));
    if (aligned_trunk_bytes > 0ULL) {
      add_cand(plan_m5_ep_aux_shards_proportional(E, nv_mp, aux_mp, explicit_aux_exps, aligned_trunk_bytes, n_moe_layers));
    }
  }

  // 3. Average-layer-cost marginal-gain sharding (exact a42b211 algorithm) on All-VRAM & offload budgets.
  if (aligned_trunk_bytes > 0ULL) {
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_av, aux_av, explicit_aux_exps, aligned_trunk_bytes, n_moe_layers));
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_off, aux_off, explicit_aux_exps, aligned_trunk_bytes, n_moe_layers));
  }
  if (trunk_pair_bytes > 0ULL && trunk_pair_bytes != aligned_trunk_bytes) {
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_av, aux_av, explicit_aux_exps, trunk_pair_bytes, n_moe_layers));
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_off, aux_off, explicit_aux_exps, trunk_pair_bytes, n_moe_layers));
  }

  // 4. Exact per-layer marginal-byte-gain sharding on Pass-2 static offload budgets.
  add_cand(plan_m5_ep_aux_shards_proportional(E, nv_off, aux_off, explicit_aux_exps, layer_pair_bytes));

  // 5. Pure Hamilton byte-proportional sharding.
  add_cand(plan_m5_ep_aux_shards_proportional(E, nv_av, aux_av, explicit_aux_exps, std::vector<uint64_t>{}));

  // 6. Legacy equal-NVLink + waterfill-Aux baselines (7ea30c8 / a80c5d0).
  add_legacy_cands(nv_av, aux_av);

  // 7. Pre-lead-reserve historical candidates (a42b211 pre-lead budgets) when lead_ra_res > 0.
  if (any_nonzero_lead_res) {
    std::vector<uint64_t> nv_pre, aux_pre;
    split_nv_aux(gen_bud_pre_lead, nv_pre, aux_pre);
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_pre, aux_pre, explicit_aux_exps, layer_pair_bytes));
    if (aligned_trunk_bytes > 0ULL) {
      add_cand(plan_m5_ep_aux_shards_proportional(E, nv_pre, aux_pre, explicit_aux_exps, aligned_trunk_bytes, n_moe_layers));
    }
    add_cand(plan_m5_ep_aux_shards_proportional(E, nv_pre, aux_pre, explicit_aux_exps, std::vector<uint64_t>{}));
    add_legacy_cands(nv_pre, aux_pre);
  }

  // 8. Caller-provided initial shard plan (guaranteed never dropped).
  add_cand(opts.initial_shards);

  auto build_experts = [&](const M5EpAuxShardPlan& sp, bool aux_use_router_prior) -> std::vector<M5PlacementExpert> {
    std::vector<M5PlacementExpert> exps;
    exps.reserve(static_cast<size_t>(E) * layers.size());
    for (int r = 0; r < W; ++r) {
      const bool is_aux = (r >= n_nv);
      const int e0 = is_aux ? sp.aux_e0[static_cast<size_t>(r - n_nv)] : sp.nv_e0[static_cast<size_t>(r)];
      const int E_l = is_aux ? sp.aux_el[static_cast<size_t>(r - n_nv)] : sp.nv_el[static_cast<size_t>(r)];
      for (const auto& ls : layers) {
        const bool use_prior = (!is_aux || aux_use_router_prior);
        for (int le = 0; le < E_l; ++le) {
          M5PlacementExpert pe{};
          pe.rank = r;
          pe.layer = ls.layer;
          pe.local_exp = le;
          pe.global_exp = e0 + le;
          pe.exp_ff = ls.exp_ff;
          pe.vtype_up = ls.vtype_up;
          pe.vtype_dn = ls.vtype_dn;
          pe.up_bytes = ls.up_bytes;
          pe.dn_bytes = ls.dn_bytes;
          pe.prior_pop = (use_prior && static_cast<size_t>(pe.global_exp) < ls.prior_pop.size())
                             ? ls.prior_pop[static_cast<size_t>(pe.global_exp)]
                             : 1.0f;
          exps.push_back(pe);
        }
      }
    }
    return exps;
  };

  struct EvalMetrics {
    bool feasible = true;            // true iff stage_feasible && loadable (guaranteed runnable without OOM or ep_aux reject)
    bool stage_feasible = true;      // true iff every rank fits resident_mtp + static_local_vram + (needs_stage ? stage_b : 0) <= raw_bud
    bool loadable = true;            // true iff local_ram_count == 0 || remote_vram_count > 0 (keeps ep_aux + RemoteAux loadable!)
    bool all_vram_with_mtp = false;
    uint64_t total_ram_bytes = 0;
    bool all_vram_2server = false;
    bool mtp_all_resident = true;
    uint32_t local_ram_count = 0;
    uint64_t local_ram_bytes = 0;
    uint64_t mtp_ram_bytes = 0;
    uint32_t local_vram_count = 0;
    uint64_t local_vram_bytes = 0;
    bool heur_mtp_ok = true;         // final tie-breaker: prefer candidates that also satisfy m5_mtp_fits_resident()
  };
  auto is_better = [](const EvalMetrics& a, const EvalMetrics& b) -> bool {
    if (a.feasible != b.feasible) return a.feasible;
    if (a.stage_feasible != b.stage_feasible) return a.stage_feasible;
    if (a.loadable != b.loadable) return a.loadable;
    if (a.all_vram_with_mtp != b.all_vram_with_mtp) return a.all_vram_with_mtp;
    if (a.total_ram_bytes != b.total_ram_bytes) return a.total_ram_bytes < b.total_ram_bytes;
    if (a.all_vram_2server != b.all_vram_2server) return a.all_vram_2server;
    if (a.mtp_all_resident != b.mtp_all_resident) return a.mtp_all_resident;
    if (a.local_ram_count != b.local_ram_count) return a.local_ram_count < b.local_ram_count;
    if (a.local_ram_bytes != b.local_ram_bytes) return a.local_ram_bytes < b.local_ram_bytes;
    if (a.mtp_ram_bytes != b.mtp_ram_bytes) return a.mtp_ram_bytes < b.mtp_ram_bytes;
    if (a.local_vram_count != b.local_vram_count) return a.local_vram_count > b.local_vram_count;
    if (a.local_vram_bytes != b.local_vram_bytes) return a.local_vram_bytes > b.local_vram_bytes;
    if (a.heur_mtp_ok != b.heur_mtp_ok) return a.heur_mtp_ok;
    return false;
  };

  struct MtpConfig {
    std::vector<uint8_t> mtp_off;
    std::vector<uint64_t> bud_av;
    std::vector<uint64_t> bud_off;
    std::vector<uint64_t> stage_bytes;
    uint64_t mtp_ram_b = 0ULL;
    bool mtp_all_res = true;
    bool heur_mtp_ok = true;
  };

  bool have_best = false;
  EvalMetrics best_m{};
  const int n_prior_modes = any_non_uniform_prior ? 2 : 1;

  for (const auto& cand : cands) {
    std::vector<MtpConfig> mtp_configs;
    if (has_mtp_mode) {
      auto make_mtp_cfg = [&](bool physical_only) -> MtpConfig {
        MtpConfig cfg{};
        cfg.mtp_off.assign(static_cast<size_t>(W), 0u);
        cfg.bud_av.assign(static_cast<size_t>(W), 0ULL);
        cfg.bud_off.assign(static_cast<size_t>(W), 0ULL);
        cfg.stage_bytes.assign(static_cast<size_t>(W), 0ULL);
        for (int r = 0; r < W; ++r) {
          const size_t ru = static_cast<size_t>(r);
          const int E_l = (r < n_nv) ? cand.nv_el[ru] : cand.aux_el[static_cast<size_t>(r - n_nv)];
          const uint64_t rank_trunk_b = static_cast<uint64_t>(E_l) * trunk_pair_bytes;
          const uint64_t mtp_b = opts.rank_mtp_bytes[ru];
          const uint64_t raw_b = local_budgets_all_vram[ru];
          if (mtp_b > 0ULL) {
            const bool fits = physical_only ? (raw_b >= mtp_b) : m5_mtp_fits_resident(raw_b, mtp_b, rank_trunk_b);
            if (!fits) {
              cfg.mtp_off[ru] = 1u;
              cfg.mtp_ram_b += mtp_b;
              cfg.mtp_all_res = false;
            }
          }
          const uint64_t bud = m5_post_mtp_budget(raw_b, mtp_b, cfg.mtp_off[ru] != 0u);
          const uint64_t max_u = (ru < opts.rank_max_up_bytes.size()) ? opts.rank_max_up_bytes[ru] : layers_max_up;
          const uint64_t max_d = (ru < opts.rank_max_dn_bytes.size()) ? opts.rank_max_dn_bytes[ru] : layers_max_dn;
          const uint64_t stage_b = m5_compute_s3_stage_bytes(bud, max_u, max_d);
          cfg.stage_bytes[ru] = stage_b;
          cfg.bud_off[ru] = (bud > stage_b) ? (bud - stage_b) : 0ULL;
          cfg.bud_av[ru] = cfg.mtp_off[ru] ? cfg.bud_off[ru] : bud;
        }
        return cfg;
      };
      // Mode A: Keep MTP resident wherever physically possible (raw_bud >= mtp_b) so RemoteAux can
      // absorb overflow trunk experts instead of prematurely forcing MTP to RAM under the 1 GiB heuristic.
      MtpConfig cfg_phys = make_mtp_cfg(/*physical_only=*/true);
      MtpConfig cfg_heur = make_mtp_cfg(/*physical_only=*/false);
      cfg_phys.heur_mtp_ok = (cfg_phys.mtp_off == cfg_heur.mtp_off);
      cfg_heur.heur_mtp_ok = true;
      mtp_configs.push_back(std::move(cfg_phys));
      if (cfg_heur.mtp_off != mtp_configs[0].mtp_off) {
        mtp_configs.push_back(std::move(cfg_heur));
      }
    } else {
      MtpConfig cfg{};
      cfg.mtp_off.assign(static_cast<size_t>(W), 0u);
      cfg.bud_av = local_budgets_all_vram;
      cfg.bud_off = (static_cast<int>(local_budgets_with_offload.size()) == W)
                        ? local_budgets_with_offload
                        : local_budgets_all_vram;
      cfg.stage_bytes.assign(static_cast<size_t>(W), 0ULL);
      for (int r = 0; r < W; ++r) {
        const size_t ru = static_cast<size_t>(r);
        if (cfg.bud_av[ru] > cfg.bud_off[ru]) {
          cfg.stage_bytes[ru] = cfg.bud_av[ru] - cfg.bud_off[ru];
        }
      }
      mtp_configs.push_back(std::move(cfg));
    }

    for (int pm = 0; pm < n_prior_modes; ++pm) {
      const bool aux_use_router_prior = (pm == 1);
      std::vector<M5PlacementExpert> exps = build_experts(cand, aux_use_router_prior);
      for (const auto& mcfg : mtp_configs) {
        std::vector<uint8_t> rank_cannot_stage(static_cast<size_t>(W), 0u);
        bool any_cannot_stage = false;
        const std::vector<uint64_t> empty_mtp;
        const std::vector<uint64_t>& mtp_vec = has_mtp_mode ? opts.rank_mtp_bytes : empty_mtp;
        for (int r = 0; r < W; ++r) {
          const size_t ru = static_cast<size_t>(r);
          const uint64_t mtp_res_b = (has_mtp_mode && mcfg.mtp_off[ru] == 0u) ? opts.rank_mtp_bytes[ru] : 0ULL;
          if (local_budgets_all_vram[ru] < mtp_res_b + mcfg.stage_bytes[ru]) {
            rank_cannot_stage[ru] = 1u;
            any_cannot_stage = true;
          }
        }

        // Evaluate standard popularity mode (sm=0), and when any rank cannot afford S3 staging,
        // evaluate all 4 independent combinations of (preserve_cannot_stage_static, ffd_cannot_stage):
        //   sm=1: full-remote priority (preserve=false, ffd=false) — exact ba1d157 candidate
        //   sm=2: full-remote priority + multi-bin FFD/DFS (preserve=false, ffd=true)
        //   sm=3: preserve static VRAM + popularity priority (preserve=true, ffd=false)
        //   sm=4: preserve static VRAM + multi-bin FFD/DFS (preserve=true, ffd=true)
        const int n_spill_modes = any_cannot_stage ? 5 : 1;
        bool sm1_pass1 = false;
        bool sm2_pass1 = false;
        for (int sm = 0; sm < n_spill_modes; ++sm) {
          // Pass 1 of plan_m5_3tier_experts ignores preserve_cannot_stage_static; if sm=1 or sm=2 actually
          // returned in Pass 1 (returned_pass1 == true), sm=3 or sm=4 is bit-for-bit identical!
          if ((sm == 3 && sm1_pass1) || (sm == 4 && sm2_pass1)) continue;
          const std::vector<uint8_t>* cannot_stage_ptr = (sm >= 1) ? &rank_cannot_stage : nullptr;
          const bool preserve_static = (sm == 0 || sm == 3 || sm == 4);
          const bool ffd_cs = (sm == 2 || sm == 4);
          M5ThreeTierPlan pl = plan_m5_3tier_experts(
              exps, mcfg.bud_av, mcfg.bud_off, dyn_frac, worker_gpu_budgets,
              cannot_stage_ptr, ffd_cs, preserve_static);
          if (sm == 1 && pl.returned_pass1) sm1_pass1 = true;
          if (sm == 2 && pl.returned_pass1) sm2_pass1 = true;
          const M5ThreeTierFeasibility feas = m5_check_3tier_plan_feasible(
              W, exps, pl, local_budgets_all_vram, mtp_vec, mcfg.mtp_off, mcfg.stage_bytes);

          EvalMetrics em{};
          em.stage_feasible = feas.stage_feasible;
          em.loadable = feas.loadable;
          em.feasible = feas.feasible;
          em.all_vram_with_mtp = pl.all_vram_2server && mcfg.mtp_all_res;
          em.total_ram_bytes = pl.local_ram_bytes + mcfg.mtp_ram_b;
          em.all_vram_2server = pl.all_vram_2server;
          em.mtp_all_resident = mcfg.mtp_all_res;
          em.local_ram_count = pl.local_ram_count;
          em.local_ram_bytes = pl.local_ram_bytes;
          em.mtp_ram_bytes = mcfg.mtp_ram_b;
          em.local_vram_count = pl.local_vram_count;
          em.local_vram_bytes = pl.local_vram_bytes;
          em.heur_mtp_ok = mcfg.heur_mtp_ok;
          if (!have_best || is_better(em, best_m)) {
            best.shards = cand;
            best.experts = exps;
            best.placement = std::move(pl);
            best.rank_mtp_offload = mcfg.mtp_off;
            best.local_bud_all_vram = mcfg.bud_av;
            best.local_bud_with_offload = mcfg.bud_off;
            best.rank_stage_bytes = mcfg.stage_bytes;
            best.mtp_ram_bytes = mcfg.mtp_ram_b;
            best.mtp_all_resident = mcfg.mtp_all_res;
            best.all_vram_with_mtp = em.all_vram_with_mtp;
            best.stage_feasible = feas.stage_feasible;
            best.loadable = feas.loadable;
            best.feasible = feas.feasible;
            best.overcommit_rank = feas.overcommit_rank;
            best.overcommit_need = feas.overcommit_need;
            best.overcommit_budget = feas.overcommit_budget;
            best_m = em;
            have_best = true;
          }
        }
      }
    }
  }
  return best;
}

M5LocalOffloadPlan plan_m5_local_offload_by_byte_density(
    const std::vector<M5LocalOffloadItem>& items,
    int n_layers,
    uint64_t total_budget,
    double dyn_cache_frac) {
  M5LocalOffloadPlan plan{};
  const size_t n = items.size();
  plan.static_pick.assign(n, 0u);
  const size_t nL = static_cast<size_t>(std::max(0, n_layers));
  plan.layer_dyn_budget.assign(nL, 0ULL);
  if (n == 0u || nL == 0u) return plan;

  auto eff_pop = [](float p) -> double {
    return (std::isfinite(p) && p > 0.0f) ? static_cast<double>(p) : 0.0;
  };

  std::vector<size_t> live_idxs;
  live_idxs.reserve(n);
  uint64_t total_live_bytes = 0ULL;
  double total_live_pop = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const auto& it = items[i];
    if (it.pair_bytes == 0ULL || it.layer_idx < 0 || static_cast<size_t>(it.layer_idx) >= nL) continue;
    live_idxs.push_back(i);
    total_live_bytes += it.pair_bytes;
    total_live_pop += eff_pop(it.prior_pop);
  }
  plan.live_count = static_cast<uint32_t>(live_idxs.size());
  if (live_idxs.empty() || total_budget == 0ULL) return plan;

  // All-VRAM fast path: every live expert fits statically without host spill or dynamic cache carve-out.
  if (total_live_bytes <= total_budget) {
    for (size_t idx : live_idxs) plan.static_pick[idx] = 1u;
    plan.static_used_bytes = total_live_bytes;
    plan.static_count = plan.live_count;
    plan.dyn_total_budget = 0ULL;
    plan.expected_static_hit_rate = 1.0;
    return plan;
  }

  const double dfrac = std::clamp(dyn_cache_frac, 0.0, 0.9);
  uint64_t dyn_budget = static_cast<uint64_t>(static_cast<double>(total_budget) * dfrac);
  const uint64_t static_budget = total_budget - dyn_budget;

  // Global Byte-Density (Hit / Byte = prior_pop / pair_bytes) descending sort.
  std::sort(live_idxs.begin(), live_idxs.end(), [&](size_t a, size_t b) {
    const auto& ia = items[a];
    const auto& ib = items[b];
    const double sa = eff_pop(ia.prior_pop) / static_cast<double>(ia.pair_bytes);
    const double sb = eff_pop(ib.prior_pop) / static_cast<double>(ib.pair_bytes);
    if (sa != sb) return sa > sb;
    if (ia.pair_bytes != ib.pair_bytes) return ia.pair_bytes < ib.pair_bytes;
    if (ia.layer_idx != ib.layer_idx) return ia.layer_idx < ib.layer_idx;
    return ia.local_exp < ib.local_exp;
  });

  double picked_pop = 0.0;
  for (size_t idx : live_idxs) {
    const uint64_t pb = items[idx].pair_bytes;
    if (plan.static_used_bytes + pb <= static_budget) {
      plan.static_pick[idx] = 1u;
      plan.static_used_bytes += pb;
      plan.static_count += 1u;
      picked_pop += eff_pop(items[idx].prior_pop);
    }
  }
  plan.expected_static_hit_rate =
      (total_live_pop > 0.0)
          ? (picked_pop / total_live_pop)
          : (static_cast<double>(plan.static_count) / static_cast<double>(plan.live_count));

  if (dfrac > 0.0 && static_budget > plan.static_used_bytes) {
    dyn_budget += (static_budget - plan.static_used_bytes);
  }
  plan.dyn_total_budget = dyn_budget;
  if (dyn_budget == 0ULL) return plan;

  // Weight dynamic S3 cache budget across offloaded layers by offloaded byte-density (sum of pop/bytes),
  // waterfilling so no layer receives more dynamic budget than its own offloaded bytes.
  std::vector<uint64_t> off_bytes(nL, 0ULL);
  std::vector<double> off_density(nL, 0.0);
  std::vector<double> off_inv_bytes(nL, 0.0);
  uint64_t total_off_bytes = 0ULL;
  double total_off_density = 0.0;
  for (size_t idx : live_idxs) {
    if (plan.static_pick[idx]) continue;
    const auto& it = items[idx];
    const size_t lu = static_cast<size_t>(it.layer_idx);
    off_bytes[lu] += it.pair_bytes;
    total_off_bytes += it.pair_bytes;
    const double d = eff_pop(it.prior_pop) / static_cast<double>(it.pair_bytes);
    off_density[lu] += d;
    total_off_density += d;
    off_inv_bytes[lu] += 1.0 / static_cast<double>(it.pair_bytes);
  }
  if (total_off_bytes == 0ULL) return plan;

  const std::vector<double>& off_weight = (total_off_density > 0.0) ? off_density : off_inv_bytes;
  std::vector<uint8_t> active(nL, 0u);
  for (size_t l = 0; l < nL; ++l) {
    if (off_bytes[l] > 0ULL) active[l] = 1u;
  }
  uint64_t rem_dyn = std::min(dyn_budget, total_off_bytes);
  while (rem_dyn > 0ULL) {
    double sum_w = 0.0;
    size_t n_act = 0u;
    for (size_t l = 0; l < nL; ++l) {
      if (!active[l]) continue;
      sum_w += off_weight[l];
      ++n_act;
    }
    if (n_act == 0u || sum_w <= 0.0) break;

    bool any_capped = false;
    const uint64_t iter_rem = rem_dyn;
    for (size_t l = 0; l < nL; ++l) {
      if (!active[l]) continue;
      const uint64_t cap_rem = off_bytes[l] - plan.layer_dyn_budget[l];
      const double ideal = static_cast<double>(iter_rem) * (off_weight[l] / sum_w);
      if (ideal >= static_cast<double>(cap_rem)) {
        const uint64_t give = std::min(cap_rem, rem_dyn);
        plan.layer_dyn_budget[l] += give;
        rem_dyn -= give;
        active[l] = 0u;
        any_capped = true;
      }
    }
    if (!any_capped) {
      uint64_t rem_to_give = rem_dyn;
      double rem_w = sum_w;
      for (size_t l = 0; l < nL; ++l) {
        if (!active[l]) continue;
        const uint64_t cap_rem = off_bytes[l] - plan.layer_dyn_budget[l];
        uint64_t share =
            (rem_w > 0.0)
                ? static_cast<uint64_t>(static_cast<double>(rem_to_give) * (off_weight[l] / rem_w))
                : 0ULL;
        share = std::min(share, std::min(cap_rem, rem_to_give));
        plan.layer_dyn_budget[l] += share;
        rem_to_give -= share;
        rem_w = std::max(0.0, rem_w - off_weight[l]);
      }
      rem_dyn = 0ULL;
    }
  }
  return plan;
}

namespace {

inline constexpr double kM5RemGpuCritWeight = 0.85;

inline double m5_max_worker_share(const std::vector<uint64_t>& worker_gpu_budgets) {
  uint64_t sum_wb = 0ULL;
  uint64_t max_wb = 0ULL;
  for (uint64_t wb : worker_gpu_budgets) {
    sum_wb += wb;
    if (wb > max_wb) max_wb = wb;
  }
  if (sum_wb > 0ULL) return static_cast<double>(max_wb) / static_cast<double>(sum_wb);
  return worker_gpu_budgets.empty() ? 1.0 : (1.0 / static_cast<double>(worker_gpu_budgets.size()));
}

}  // namespace

double evaluate_m5_3tier_crit_path_cost(
    const std::vector<M5PlacementExpert>& experts,
    const M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& worker_gpu_budgets,
    int n_nv,
    int n_aux,
    double nv_load_weight,
    const std::vector<int32_t>* reassigned_rank) {
  const size_t n = experts.size();
  const int W = n_nv + std::max(0, n_aux);
  if (n == 0u || plan.tier.size() != n || W <= 0 || n_nv <= 0) return 0.0;

  int max_layer = -1;
  for (size_t i = 0; i < n; ++i) {
    if (experts[i].layer > max_layer) max_layer = experts[i].layer;
  }
  if (max_layer < 0) return 0.0;

  const size_t nL = static_cast<size_t>(max_layer + 1);
  std::vector<std::vector<uint64_t>> rl_bytes(static_cast<size_t>(W), std::vector<uint64_t>(nL, 0ULL));
  std::vector<uint64_t> rem_layer_bytes(nL, 0ULL);
  const bool use_re = (reassigned_rank != nullptr && reassigned_rank->size() == n);
  for (size_t i = 0; i < n; ++i) {
    const auto& e = experts[i];
    if (e.layer < 0 || static_cast<size_t>(e.layer) >= nL) continue;
    const uint64_t pb = e.pair_bytes();
    if (pb == 0ULL) continue;
    if (plan.tier[i] == M5ExpertTier::LocalVram) {
      int r = e.rank;
      if (use_re && (*reassigned_rank)[i] >= 0 && (*reassigned_rank)[i] < W) r = (*reassigned_rank)[i];
      if (r >= 0 && r < W) rl_bytes[static_cast<size_t>(r)][static_cast<size_t>(e.layer)] += pb;
    } else if (plan.tier[i] == M5ExpertTier::RemoteAux) {
      rem_layer_bytes[static_cast<size_t>(e.layer)] += pb;
    }
  }

  const double nv_w = std::max(0.1, nv_load_weight);
  const double rem_coef = kM5RemGpuCritWeight * m5_max_worker_share(worker_gpu_budgets);
  double total = 0.0;
  for (size_t l = 0; l < nL; ++l) {
    uint64_t max_nv = 0ULL;
    for (int r = 0; r < n_nv; ++r) {
      max_nv = std::max(max_nv, rl_bytes[static_cast<size_t>(r)][l]);
    }
    uint64_t max_aux = 0ULL;
    for (int r = n_nv; r < W; ++r) {
      max_aux = std::max(max_aux, rl_bytes[static_cast<size_t>(r)][l]);
    }
    const double t_nv = nv_w * static_cast<double>(max_nv);
    const double t_aux = static_cast<double>(max_aux);
    const double t_rem = rem_coef * static_cast<double>(rem_layer_bytes[l]);
    total += std::max(t_nv, std::max(t_aux, t_rem));
  }
  return total;
}

M5RemoteRebalanceStats rebalance_m5_3tier_remote_first(
    const std::vector<M5PlacementExpert>& experts,
    M5ThreeTierPlan& plan,
    const std::vector<uint64_t>& worker_gpu_budgets,
    int n_nv,
    int n_aux,
    double max_remote_fill_frac,
    double max_remote_share_frac,
    double nv_load_weight,
    const std::vector<uint64_t>* local_rank_budgets,
    std::vector<int32_t>* out_reassigned_rank,
    uint32_t max_nv_to_aux_moves) {
  M5RemoteRebalanceStats stats{};
  stats.remote_bytes_before = plan.remote_vram_bytes;
  stats.remote_bytes_after = plan.remote_vram_bytes;
  for (uint64_t b : worker_gpu_budgets) stats.remote_budget_total += b;
  const size_t n = experts.size();
  if (out_reassigned_rank != nullptr) {
    out_reassigned_rank->assign(n, -1);
  }
  const int W = n_nv + std::max(0, n_aux);
  const size_t G = worker_gpu_budgets.size();
  if (!plan.all_vram_2server || plan.local_ram_count > 0u || plan.remote_vram_count == 0u ||
      n == 0u || plan.tier.size() != n || plan.remote_gpu.size() != n || W <= 0 || n_nv <= 0 || G == 0u) {
    return stats;
  }

  const double fill_frac = std::clamp(max_remote_fill_frac, 0.0, 1.0);
  const double share_frac = std::clamp(max_remote_share_frac, 0.0, 1.0);
  const double nv_w = std::max(0.1, nv_load_weight);
  const double rem_coef = kM5RemGpuCritWeight * m5_max_worker_share(worker_gpu_budgets);

  std::vector<uint64_t> cap_g(G, 0ULL);
  std::vector<uint64_t> rem_used(G, 0ULL);
  for (size_t g = 0; g < G; ++g) {
    const uint64_t b = worker_gpu_budgets[g];
    const uint64_t c = static_cast<uint64_t>(static_cast<double>(b) * fill_frac);
    cap_g[g] = std::min(b, c);
  }

  int max_layer = -1;
  uint64_t tot_live_bytes = 0ULL;
  std::vector<uint64_t> loc_used(static_cast<size_t>(W), 0ULL);
  for (size_t i = 0; i < n; ++i) {
    const auto& e = experts[i];
    if (e.layer > max_layer) max_layer = e.layer;
    const uint64_t pb = e.pair_bytes();
    if (plan.tier[i] == M5ExpertTier::LocalVram) {
      tot_live_bytes += pb;
      if (e.rank >= 0 && e.rank < W) loc_used[static_cast<size_t>(e.rank)] += pb;
    } else if (plan.tier[i] == M5ExpertTier::RemoteAux) {
      tot_live_bytes += pb;
      const int32_t rg = plan.remote_gpu[i];
      if (rg >= 0 && static_cast<size_t>(rg) < G) {
        rem_used[static_cast<size_t>(rg)] += e.aligned_pair_bytes();
      }
    }
  }
  if (max_layer < 0 || tot_live_bytes == 0ULL) return stats;

  const size_t nL = static_cast<size_t>(max_layer + 1);
  // Group movable LocalVram experts by (rank, layer) and track exact per-layer tier bytes.
  std::vector<std::vector<std::vector<size_t>>> rl_exps(
      static_cast<size_t>(W), std::vector<std::vector<size_t>>(nL));
  std::vector<std::vector<size_t>> rl_pos(static_cast<size_t>(W), std::vector<size_t>(nL, 0u));
  std::vector<std::vector<uint64_t>> rl_bytes(static_cast<size_t>(W), std::vector<uint64_t>(nL, 0ULL));
  std::vector<uint64_t> rem_layer_bytes(nL, 0ULL);

  for (size_t i = 0; i < n; ++i) {
    const auto& e = experts[i];
    if (e.layer < 0 || static_cast<size_t>(e.layer) >= nL) continue;
    const uint64_t pb = e.pair_bytes();
    if (plan.tier[i] == M5ExpertTier::LocalVram) {
      if (e.rank < 0 || e.rank >= W || e.exp_ff <= 0 || pb == 0ULL) continue;
      rl_exps[static_cast<size_t>(e.rank)][static_cast<size_t>(e.layer)].push_back(i);
      rl_bytes[static_cast<size_t>(e.rank)][static_cast<size_t>(e.layer)] += pb;
    } else if (plan.tier[i] == M5ExpertTier::RemoteAux) {
      rem_layer_bytes[static_cast<size_t>(e.layer)] += pb;
    }
  }

  auto layer_exact_cost_custom = [&](size_t l, int mod_r1, int64_t d_r1, int mod_r2, int64_t d_r2,
                                     int64_t d_rem) -> double {
    auto eval_rl = [&](int r) -> uint64_t {
      uint64_t v = rl_bytes[static_cast<size_t>(r)][l];
      if (r == mod_r1) {
        if (d_r1 >= 0) v += static_cast<uint64_t>(d_r1);
        else v = (v > static_cast<uint64_t>(-d_r1)) ? (v - static_cast<uint64_t>(-d_r1)) : 0ULL;
      }
      if (r == mod_r2) {
        if (d_r2 >= 0) v += static_cast<uint64_t>(d_r2);
        else v = (v > static_cast<uint64_t>(-d_r2)) ? (v - static_cast<uint64_t>(-d_r2)) : 0ULL;
      }
      return v;
    };
    uint64_t max_nv = 0ULL;
    for (int r = 0; r < n_nv; ++r) max_nv = std::max(max_nv, eval_rl(r));
    uint64_t max_aux = 0ULL;
    for (int r = n_nv; r < W; ++r) max_aux = std::max(max_aux, eval_rl(r));
    uint64_t rem_b = rem_layer_bytes[l];
    if (d_rem >= 0) rem_b += static_cast<uint64_t>(d_rem);
    else rem_b = (rem_b > static_cast<uint64_t>(-d_rem)) ? (rem_b - static_cast<uint64_t>(-d_rem)) : 0ULL;
    const double t_nv = nv_w * static_cast<double>(max_nv);
    const double t_aux = static_cast<double>(max_aux);
    const double t_rem = rem_coef * static_cast<double>(rem_b);
    return std::max(t_nv, std::max(t_aux, t_rem));
  };
  auto layer_exact_cost = [&](size_t l) -> double {
    return layer_exact_cost_custom(l, -1, 0, -1, 0, 0);
  };
  auto total_exact_cost = [&]() -> double {
    double s = 0.0;
    for (size_t l = 0; l < nL; ++l) s += layer_exact_cost(l);
    return s;
  };
  // Smooth critical-path cost adds a tiny (1e-4) tier-mean tie-breaker ON TOP of exact max cost so it
  // NEVER underestimates max_nv/max_aux relative to t_rem while still breaking flat multi-rank plateaus.
  auto layer_smooth_cost_custom = [&](size_t l, int mod_r1, int64_t d_r1, int mod_r2, int64_t d_r2,
                                      int64_t d_rem) -> double {
    auto eval_rl = [&](int r) -> uint64_t {
      uint64_t v = rl_bytes[static_cast<size_t>(r)][l];
      if (r == mod_r1) {
        if (d_r1 >= 0) v += static_cast<uint64_t>(d_r1);
        else v = (v > static_cast<uint64_t>(-d_r1)) ? (v - static_cast<uint64_t>(-d_r1)) : 0ULL;
      }
      if (r == mod_r2) {
        if (d_r2 >= 0) v += static_cast<uint64_t>(d_r2);
        else v = (v > static_cast<uint64_t>(-d_r2)) ? (v - static_cast<uint64_t>(-d_r2)) : 0ULL;
      }
      return v;
    };
    uint64_t max_nv = 0ULL;
    double sum_nv = 0.0;
    for (int r = 0; r < n_nv; ++r) {
      const uint64_t v = eval_rl(r);
      if (v > max_nv) max_nv = v;
      sum_nv += static_cast<double>(v);
    }
    uint64_t max_aux = 0ULL;
    double sum_aux = 0.0;
    for (int r = n_nv; r < W; ++r) {
      const uint64_t v = eval_rl(r);
      if (v > max_aux) max_aux = v;
      sum_aux += static_cast<double>(v);
    }
    uint64_t rem_b = rem_layer_bytes[l];
    if (d_rem >= 0) rem_b += static_cast<uint64_t>(d_rem);
    else rem_b = (rem_b > static_cast<uint64_t>(-d_rem)) ? (rem_b - static_cast<uint64_t>(-d_rem)) : 0ULL;
    const double exact =
        std::max(nv_w * static_cast<double>(max_nv),
                 std::max(static_cast<double>(max_aux), rem_coef * static_cast<double>(rem_b)));
    const double mean_tie =
        nv_w * (sum_nv / static_cast<double>(n_nv)) +
        ((n_aux > 0) ? (sum_aux / static_cast<double>(n_aux)) : 0.0);
    return exact + 1e-4 * mean_tie;
  };

  stats.crit_path_before = total_exact_cost();
  stats.crit_path_after = stats.crit_path_before;

  const uint64_t max_remote_bytes = static_cast<uint64_t>(static_cast<double>(tot_live_bytes) * share_frac);
  bool any_gpu_slack = false;
  for (size_t g = 0; g < G; ++g) {
    if (rem_used[g] < cap_g[g]) {
      any_gpu_slack = true;
      break;
    }
  }
  const bool has_local_budgets =
      (local_rank_budgets != nullptr && local_rank_budgets->size() == static_cast<size_t>(W));
  bool any_overbudget = false;
  if (has_local_budgets) {
    for (int r = 0; r < W; ++r) {
      if (loc_used[static_cast<size_t>(r)] > (*local_rank_budgets)[static_cast<size_t>(r)]) {
        any_overbudget = true;
        break;
      }
    }
  }
  const bool want_step0 = any_gpu_slack && any_overbudget;
  const bool want_step1 = any_gpu_slack && (plan.remote_vram_bytes < max_remote_bytes);
  const bool want_step2 = (n_aux > 0 && has_local_budgets &&
                           out_reassigned_rank != nullptr && max_nv_to_aux_moves > 0u);
  const bool want_step3 = (nL >= 2u && fill_frac > 0.0 && plan.remote_vram_count > 0u);
  if (!want_step0 && !want_step1 && !want_step2 && !want_step3) return stats;

  auto move_order_cmp = [&](size_t a, size_t b) {
    const auto& ea = experts[a];
    const auto& eb = experts[b];
    const double sa = static_cast<double>(ea.prior_pop) / static_cast<double>(ea.pair_bytes());
    const double sb = static_cast<double>(eb.prior_pop) / static_cast<double>(eb.pair_bytes());
    if (sa != sb) return sa < sb;
    if (ea.pair_bytes() != eb.pair_bytes()) return ea.pair_bytes() > eb.pair_bytes();
    return ea.global_exp > eb.global_exp;
  };
  for (int r = 0; r < W; ++r) {
    for (size_t l = 0; l < nL; ++l) {
      auto& v = rl_exps[static_cast<size_t>(r)][l];
      if (v.size() > 1u) std::sort(v.begin(), v.end(), move_order_cmp);
    }
  }

  auto find_best_gpu_in = [&](uint64_t need_aligned,
                              const std::vector<uint64_t>& cur_rem_used,
                              const std::vector<uint64_t>& gpu_caps) -> int {
    int best_g = -1;
    double best_frac = -1.0;
    uint64_t best_rem = 0ULL;
    for (size_t g = 0; g < G; ++g) {
      if (worker_gpu_budgets[g] == 0ULL || cur_rem_used[g] + need_aligned > gpu_caps[g]) continue;
      const uint64_t slack = gpu_caps[g] - cur_rem_used[g];
      const double frac = static_cast<double>(slack) / static_cast<double>(worker_gpu_budgets[g]);
      if (best_g < 0 || frac > best_frac + 1e-12 ||
          (std::fabs(frac - best_frac) <= 1e-12 && slack > best_rem)) {
        best_g = static_cast<int>(g);
        best_frac = frac;
        best_rem = slack;
      }
    }
    return best_g;
  };

  std::vector<int> rank_order(static_cast<size_t>(W));
  for (int r = 0; r < W; ++r) rank_order[static_cast<size_t>(r)] = r;

  auto drain_one_to_remote = [&](int r, uint64_t max_gpu_slack, bool enforce_share_cap, bool is_overbudget) -> bool {
    const size_t ru = static_cast<size_t>(r);
    if (loc_used[ru] == 0ULL) return false;
    bool found = false;
    size_t best_l = 0u;
    size_t best_pick_pos = 0u;
    int best_g = -1;
    double best_dpb = -1e300;
    uint64_t best_rl_b = 0ULL;
    uint64_t best_pb = 0ULL;
    size_t best_rem_cnt = 0u;

    for (size_t l = 0; l < nL; ++l) {
      const auto& lst = rl_exps[ru][l];
      const size_t cur = rl_pos[ru][l];
      if (cur >= lst.size()) continue;
      size_t pick_pos = lst.size();
      int target_g = -1;
      for (size_t p = cur; p < lst.size(); ++p) {
        const auto& e = experts[lst[p]];
        const uint64_t pb = e.pair_bytes();
        const uint64_t aligned = e.aligned_pair_bytes();
        if (aligned > max_gpu_slack) continue;
        if (enforce_share_cap && plan.remote_vram_bytes + pb > max_remote_bytes) continue;
        const int g = find_best_gpu_in(aligned, rem_used, cap_g);
        if (g >= 0) {
          pick_pos = p;
          target_g = g;
          break;
        }
      }
      if (target_g < 0) continue;

      const uint64_t pb = experts[lst[pick_pos]].pair_bytes();
      const double c_before = layer_smooth_cost_custom(l, -1, 0, -1, 0, 0);
      const double c_after =
          layer_smooth_cost_custom(l, r, -static_cast<int64_t>(pb), -1, 0, static_cast<int64_t>(pb));
      const double dpb = (c_before - c_after) / static_cast<double>(pb);
      const uint64_t rlb = rl_bytes[ru][l];
      const size_t rem_cnt = lst.size() - cur;
      bool better = !found;
      if (!better) {
        if (dpb > best_dpb + 1e-9) better = true;
        else if (std::fabs(dpb - best_dpb) <= 1e-9) {
          if (rlb != best_rl_b) better = (rlb > best_rl_b);
          else if (pb != best_pb) better = (pb > best_pb);
          else if (rem_cnt != best_rem_cnt) better = (rem_cnt > best_rem_cnt);
          else better = (l < best_l);
        }
      }
      if (better) {
        found = true;
        best_l = l;
        best_pick_pos = pick_pos;
        best_g = target_g;
        best_dpb = dpb;
        best_rl_b = rlb;
        best_pb = pb;
        best_rem_cnt = rem_cnt;
      }
    }
    if (!found) return false;

    auto& lst = rl_exps[ru][best_l];
    size_t& cur = rl_pos[ru][best_l];
    const size_t idx = lst[best_pick_pos];
    if (best_pick_pos != cur) std::swap(lst[cur], lst[best_pick_pos]);
    ++cur;
    const uint64_t pb = experts[idx].pair_bytes();
    const uint64_t aligned = experts[idx].aligned_pair_bytes();
    plan.tier[idx] = M5ExpertTier::RemoteAux;
    plan.remote_gpu[idx] = static_cast<int32_t>(best_g);
    plan.local_vram_count -= 1u;
    plan.local_vram_bytes -= pb;
    plan.remote_vram_count += 1u;
    plan.remote_vram_bytes += pb;
    rem_used[static_cast<size_t>(best_g)] += aligned;
    loc_used[ru] -= pb;
    rl_bytes[ru][best_l] -= pb;
    rem_layer_bytes[best_l] += pb;
    ++stats.moved_count;
    stats.moved_bytes += pb;
    if (is_overbudget) ++stats.moved_overbudget;
    if (r >= n_nv) ++stats.moved_from_aux;
    else ++stats.moved_from_nv;
    return true;
  };

  // Step 0: Mandatory over-budget relief -> RemoteAux FIRST (drains any local rank exceeding its post-workspace
  // safe budget, largest byte excess first, PCIeAux tie-break first, strictly respecting worker cap_g[g]).
  if (want_step0) {
    std::vector<int> over_ranks;
    over_ranks.reserve(static_cast<size_t>(W));
    while (true) {
      uint64_t max_gpu_slack = 0ULL;
      for (size_t g = 0; g < G; ++g) {
        if (cap_g[g] > rem_used[g]) max_gpu_slack = std::max(max_gpu_slack, cap_g[g] - rem_used[g]);
      }
      if (max_gpu_slack == 0ULL) break;

      over_ranks.clear();
      for (int r = 0; r < W; ++r) {
        const size_t ru = static_cast<size_t>(r);
        if (loc_used[ru] > (*local_rank_budgets)[ru]) over_ranks.push_back(r);
      }
      if (over_ranks.empty()) break;

      std::sort(over_ranks.begin(), over_ranks.end(), [&](int a, int b) {
        const uint64_t ex_a = loc_used[static_cast<size_t>(a)] - (*local_rank_budgets)[static_cast<size_t>(a)];
        const uint64_t ex_b = loc_used[static_cast<size_t>(b)] - (*local_rank_budgets)[static_cast<size_t>(b)];
        if (ex_a != ex_b) return ex_a > ex_b;
        const bool aux_a = (a >= n_nv);
        const bool aux_b = (b >= n_nv);
        if (aux_a != aux_b) return aux_a;
        if (loc_used[static_cast<size_t>(a)] != loc_used[static_cast<size_t>(b)]) {
          return loc_used[static_cast<size_t>(a)] > loc_used[static_cast<size_t>(b)];
        }
        return a < b;
      });

      bool moved_one = false;
      for (int r : over_ranks) {
        if (drain_one_to_remote(r, max_gpu_slack, /*enforce_share_cap=*/false, /*is_overbudget=*/true)) {
          moved_one = true;
          break;
        }
      }
      if (!moved_one) break;
    }
  }

  // Step 1: Drain overloaded local ranks (NVLink weighted by nv_load_weight) into remaining spare RemoteAux VRAM.
  if (want_step1) {
    while (plan.remote_vram_bytes < max_remote_bytes) {
      uint64_t max_gpu_slack = 0ULL;
      for (size_t g = 0; g < G; ++g) {
        if (cap_g[g] > rem_used[g]) max_gpu_slack = std::max(max_gpu_slack, cap_g[g] - rem_used[g]);
      }
      if (max_gpu_slack == 0ULL) break;

      auto rank_work = [&](int r) -> double {
        const double w = (r < n_nv) ? nv_w : 1.0;
        return static_cast<double>(loc_used[static_cast<size_t>(r)]) * w;
      };
      std::sort(rank_order.begin(), rank_order.end(), [&](int a, int b) {
        const double wa = rank_work(a);
        const double wb = rank_work(b);
        if (std::fabs(wa - wb) > 1e-6) return wa > wb;
        if (loc_used[static_cast<size_t>(a)] != loc_used[static_cast<size_t>(b)]) {
          return loc_used[static_cast<size_t>(a)] > loc_used[static_cast<size_t>(b)];
        }
        return a < b;
      });

      bool moved_one = false;
      for (int r : rank_order) {
        if (drain_one_to_remote(r, max_gpu_slack, /*enforce_share_cap=*/true, /*is_overbudget=*/false)) {
          moved_one = true;
          break;
        }
      }
      if (!moved_one) break;
    }
  }

  // Step 2: Local 4x NVLink -> 2x PCIeAux equalizer strictly within safe PCIeAux VRAM cap (0.98 * local_rank_budgets[ar]).
  if (want_step2) {
    std::vector<uint64_t> aux_cap(static_cast<size_t>(n_aux), 0ULL);
    for (int a = 0; a < n_aux; ++a) {
      const uint64_t b = (*local_rank_budgets)[static_cast<size_t>(n_nv + a)];
      const uint64_t c = static_cast<uint64_t>(static_cast<double>(b) * 0.98);
      aux_cap[static_cast<size_t>(a)] = std::min(b, c);
    }
    std::vector<int> nv_order(static_cast<size_t>(n_nv));
    for (int r = 0; r < n_nv; ++r) nv_order[static_cast<size_t>(r)] = r;
    while (stats.moved_nv_to_aux < max_nv_to_aux_moves) {
      int best_a = -1;
      uint64_t best_aux_used = std::numeric_limits<uint64_t>::max();
      for (int a = 0; a < n_aux; ++a) {
        const size_t ar = static_cast<size_t>(n_nv + a);
        if (loc_used[ar] >= aux_cap[static_cast<size_t>(a)]) continue;
        if (best_a < 0 || loc_used[ar] < best_aux_used) {
          best_a = a;
          best_aux_used = loc_used[ar];
        }
      }
      if (best_a < 0) break;

      std::sort(nv_order.begin(), nv_order.end(), [&](int a, int b) {
        if (loc_used[static_cast<size_t>(a)] != loc_used[static_cast<size_t>(b)]) {
          return loc_used[static_cast<size_t>(a)] > loc_used[static_cast<size_t>(b)];
        }
        return a < b;
      });
      if (loc_used[static_cast<size_t>(nv_order[0])] == 0ULL) break;
      if (static_cast<double>(loc_used[static_cast<size_t>(nv_order[0])]) * nv_w <=
          static_cast<double>(best_aux_used)) {
        break;
      }

      bool moved_one = false;
      for (int r : nv_order) {
        const size_t ru = static_cast<size_t>(r);
        if (loc_used[ru] == 0ULL) continue;
        if (static_cast<double>(loc_used[ru]) * nv_w <= static_cast<double>(best_aux_used)) {
          continue;
        }
        bool found = false;
        size_t best_l = 0u;
        size_t best_pick_pos = 0u;
        int best_dst_aux = -1;
        double best_dpb = -1e300;
        uint64_t best_rl_b = 0ULL;
        uint64_t best_pb = 0ULL;

        for (size_t l = 0; l < nL; ++l) {
          const auto& lst = rl_exps[ru][l];
          const size_t cur = rl_pos[ru][l];
          if (cur >= lst.size()) continue;
          size_t pick_pos = lst.size();
          int dst_aux_rank = -1;
          for (size_t p = cur; p < lst.size(); ++p) {
            const uint64_t pb = experts[lst[p]].pair_bytes();
            int cand_a = -1;
            uint64_t cand_used = std::numeric_limits<uint64_t>::max();
            for (int a = 0; a < n_aux; ++a) {
              const size_t ar = static_cast<size_t>(n_nv + a);
              if (loc_used[ar] + pb > aux_cap[static_cast<size_t>(a)]) continue;
              if (static_cast<double>(loc_used[ru]) * nv_w <= static_cast<double>(loc_used[ar])) {
                continue;
              }
              if (cand_a < 0 || loc_used[ar] < cand_used) {
                cand_a = a;
                cand_used = loc_used[ar];
              }
            }
            if (cand_a >= 0) {
              pick_pos = p;
              dst_aux_rank = n_nv + cand_a;
              break;
            }
          }
          if (dst_aux_rank < 0) continue;

          const uint64_t pb = experts[lst[pick_pos]].pair_bytes();
          const double c_before = layer_smooth_cost_custom(l, -1, 0, -1, 0, 0);
          const double c_after = layer_smooth_cost_custom(
              l, r, -static_cast<int64_t>(pb), dst_aux_rank, static_cast<int64_t>(pb), 0);
          const double dpb = (c_before - c_after) / static_cast<double>(pb);
          const uint64_t rlb = rl_bytes[ru][l];
          bool better = !found;
          if (!better) {
            if (dpb > best_dpb + 1e-9) better = true;
            else if (std::fabs(dpb - best_dpb) <= 1e-9) {
              if (rlb != best_rl_b) better = (rlb > best_rl_b);
              else if (pb != best_pb) better = (pb > best_pb);
              else better = (l < best_l);
            }
          }
          if (better) {
            found = true;
            best_l = l;
            best_pick_pos = pick_pos;
            best_dst_aux = dst_aux_rank;
            best_dpb = dpb;
            best_rl_b = rlb;
            best_pb = pb;
          }
        }
        if (!found) continue;

        auto& lst = rl_exps[ru][best_l];
        size_t& cur = rl_pos[ru][best_l];
        const size_t idx = lst[best_pick_pos];
        if (best_pick_pos != cur) std::swap(lst[cur], lst[best_pick_pos]);
        ++cur;
        const uint64_t pb = experts[idx].pair_bytes();
        (*out_reassigned_rank)[idx] = best_dst_aux;
        loc_used[ru] -= pb;
        rl_bytes[ru][best_l] -= pb;
        loc_used[static_cast<size_t>(best_dst_aux)] += pb;
        rl_bytes[static_cast<size_t>(best_dst_aux)][best_l] += pb;
        ++stats.moved_nv_to_aux;
        stats.moved_nv_to_aux_bytes += pb;
        moved_one = true;
        break;
      }
      if (!moved_one) break;
    }
  }

  // Step 3: Zero-Net-VRAM Cross-Layer Critical-Path Equalizer (same-rank m-for-k LocalVram <-> RemoteAux swaps).
  // Pulls large Remote-bottlenecked upper-layer experts back to LocalVram on their owning rank r and pushes
  // smaller Local-bottlenecked lower-layer experts from rank r to RemoteAux, strictly lowering total J while
  // preserving local/worker GPU budgets, 0 LocalRam, and 100% expert conservation.
  if (want_step3) {
    uint64_t max_exp_pb = 0ULL;
    for (size_t i = 0; i < n; ++i) {
      if (plan.tier[i] == M5ExpertTier::LocalVram || plan.tier[i] == M5ExpertTier::RemoteAux) {
        max_exp_pb = std::max(max_exp_pb, experts[i].aligned_pair_bytes());
      }
    }
    std::vector<uint64_t> step3_rank_cap(static_cast<size_t>(W), 0ULL);
    for (int r = 0; r < W; ++r) {
      const size_t ru = static_cast<size_t>(r);
      step3_rank_cap[ru] =
          has_local_budgets ? std::min(loc_used[ru], (*local_rank_budgets)[ru]) : loc_used[ru];
    }
    std::vector<uint64_t> step3_gpu_cap(G, 0ULL);
    for (size_t g = 0; g < G; ++g) {
      const uint64_t base_g = std::max(cap_g[g], rem_used[g]);
      const uint64_t with_hr =
          (base_g <= std::numeric_limits<uint64_t>::max() - max_exp_pb) ? (base_g + max_exp_pb) : worker_gpu_budgets[g];
      step3_gpu_cap[g] = std::min(worker_gpu_budgets[g], with_hr);
    }
    const uint64_t base_rem_cap = std::max(max_remote_bytes, plan.remote_vram_bytes);
    const uint64_t step3_rem_cap =
        (base_rem_cap <= std::numeric_limits<uint64_t>::max() - max_exp_pb)
            ? (base_rem_cap + max_exp_pb)
            : std::numeric_limits<uint64_t>::max();

    // loc_pool[r][l]: remaining non-reassigned LocalVram experts owned by r, coldest at back() for O(1) pop.
    // rem_pool[r][l]: RemoteAux experts owned by r, largest & hottest at back() for O(1) pop.
    std::vector<std::vector<std::vector<size_t>>> loc_pool(
        static_cast<size_t>(W), std::vector<std::vector<size_t>>(nL));
    std::vector<std::vector<std::vector<size_t>>> rem_pool(
        static_cast<size_t>(W), std::vector<std::vector<size_t>>(nL));
    for (int r = 0; r < W; ++r) {
      const size_t ru = static_cast<size_t>(r);
      for (size_t l = 0; l < nL; ++l) {
        const auto& src = rl_exps[ru][l];
        const size_t cur = rl_pos[ru][l];
        if (cur < src.size()) {
          auto& dst = loc_pool[ru][l];
          dst.assign(src.begin() + static_cast<std::ptrdiff_t>(cur), src.end());
          std::reverse(dst.begin(), dst.end());
        }
      }
    }
    for (size_t i = 0; i < n; ++i) {
      if (plan.tier[i] != M5ExpertTier::RemoteAux) continue;
      const auto& e = experts[i];
      if (e.rank < 0 || e.rank >= W || e.layer < 0 || static_cast<size_t>(e.layer) >= nL) continue;
      if (e.exp_ff <= 0 || e.pair_bytes() == 0ULL) continue;
      rem_pool[static_cast<size_t>(e.rank)][static_cast<size_t>(e.layer)].push_back(i);
    }
    auto rem_pull_asc_cmp = [&](size_t a, size_t b) {
      const auto& ea = experts[a];
      const auto& eb = experts[b];
      if (ea.pair_bytes() != eb.pair_bytes()) return ea.pair_bytes() < eb.pair_bytes();
      if (plan.remote_gpu[a] != plan.remote_gpu[b]) return plan.remote_gpu[a] < plan.remote_gpu[b];
      const double sa = static_cast<double>(ea.prior_pop) / static_cast<double>(ea.pair_bytes());
      const double sb = static_cast<double>(eb.prior_pop) / static_cast<double>(eb.pair_bytes());
      if (sa != sb) return sa < sb;
      return ea.global_exp > eb.global_exp;
    };
    for (int r = 0; r < W; ++r) {
      const size_t ru = static_cast<size_t>(r);
      for (size_t l = 0; l < nL; ++l) {
        auto& rv = rem_pool[ru][l];
        if (rv.size() > 1u) std::sort(rv.begin(), rv.end(), rem_pull_asc_cmp);
      }
    }

    struct Step3Flip {
      size_t idx = 0u;
      int32_t old_gpu = -1;
      bool pulled_to_local = false;  // true: RemoteAux -> LocalVram; false: LocalVram -> RemoteAux
    };
    std::vector<Step3Flip> undo_log;
    undo_log.reserve(8192u);

    auto apply_pull = [&](size_t idx) {
      const auto& e = experts[idx];
      const size_t ru = static_cast<size_t>(e.rank);
      const size_t lu = static_cast<size_t>(e.layer);
      const uint64_t pb = e.pair_bytes();
      const uint64_t al = e.aligned_pair_bytes();
      const int32_t old_g = plan.remote_gpu[idx];
      rem_pool[ru][lu].pop_back();
      plan.tier[idx] = M5ExpertTier::LocalVram;
      plan.remote_gpu[idx] = -1;
      plan.remote_vram_count -= 1u;
      plan.remote_vram_bytes -= pb;
      plan.local_vram_count += 1u;
      plan.local_vram_bytes += pb;
      if (old_g >= 0 && static_cast<size_t>(old_g) < G) {
        const size_t gu = static_cast<size_t>(old_g);
        rem_used[gu] = (rem_used[gu] > al) ? (rem_used[gu] - al) : 0ULL;
      }
      rem_layer_bytes[lu] = (rem_layer_bytes[lu] > pb) ? (rem_layer_bytes[lu] - pb) : 0ULL;
      loc_used[ru] += pb;
      rl_bytes[ru][lu] += pb;
      undo_log.push_back({idx, old_g, true});
    };

    auto apply_push = [&](size_t idx, int32_t dst_g) {
      const auto& e = experts[idx];
      const size_t ru = static_cast<size_t>(e.rank);
      const size_t lu = static_cast<size_t>(e.layer);
      const uint64_t pb = e.pair_bytes();
      const uint64_t al = e.aligned_pair_bytes();
      loc_pool[ru][lu].pop_back();
      plan.tier[idx] = M5ExpertTier::RemoteAux;
      plan.remote_gpu[idx] = dst_g;
      plan.local_vram_count -= 1u;
      plan.local_vram_bytes -= pb;
      plan.remote_vram_count += 1u;
      plan.remote_vram_bytes += pb;
      if (dst_g >= 0 && static_cast<size_t>(dst_g) < G) {
        rem_used[static_cast<size_t>(dst_g)] += al;
      }
      rem_layer_bytes[lu] += pb;
      loc_used[ru] = (loc_used[ru] > pb) ? (loc_used[ru] - pb) : 0ULL;
      rl_bytes[ru][lu] = (rl_bytes[ru][lu] > pb) ? (rl_bytes[ru][lu] - pb) : 0ULL;
      undo_log.push_back({idx, dst_g, false});
    };

    auto undo_to = [&](size_t target_len) {
      while (undo_log.size() > target_len) {
        const Step3Flip fl = undo_log.back();
        undo_log.pop_back();
        const auto& e = experts[fl.idx];
        const size_t ru = static_cast<size_t>(e.rank);
        const size_t lu = static_cast<size_t>(e.layer);
        const uint64_t pb = e.pair_bytes();
        const uint64_t al = e.aligned_pair_bytes();
        if (fl.pulled_to_local) {
          plan.tier[fl.idx] = M5ExpertTier::RemoteAux;
          plan.remote_gpu[fl.idx] = fl.old_gpu;
          plan.local_vram_count -= 1u;
          plan.local_vram_bytes -= pb;
          plan.remote_vram_count += 1u;
          plan.remote_vram_bytes += pb;
          if (fl.old_gpu >= 0 && static_cast<size_t>(fl.old_gpu) < G) {
            rem_used[static_cast<size_t>(fl.old_gpu)] += al;
          }
          rem_layer_bytes[lu] += pb;
          loc_used[ru] = (loc_used[ru] > pb) ? (loc_used[ru] - pb) : 0ULL;
          rl_bytes[ru][lu] = (rl_bytes[ru][lu] > pb) ? (rl_bytes[ru][lu] - pb) : 0ULL;
          rem_pool[ru][lu].push_back(fl.idx);
        } else {
          plan.tier[fl.idx] = M5ExpertTier::LocalVram;
          plan.remote_gpu[fl.idx] = -1;
          plan.remote_vram_count -= 1u;
          plan.remote_vram_bytes -= pb;
          plan.local_vram_count += 1u;
          plan.local_vram_bytes += pb;
          if (fl.old_gpu >= 0 && static_cast<size_t>(fl.old_gpu) < G) {
            const size_t gu = static_cast<size_t>(fl.old_gpu);
            rem_used[gu] = (rem_used[gu] > al) ? (rem_used[gu] - al) : 0ULL;
          }
          rem_layer_bytes[lu] = (rem_layer_bytes[lu] > pb) ? (rem_layer_bytes[lu] - pb) : 0ULL;
          loc_used[ru] += pb;
          rl_bytes[ru][lu] += pb;
          loc_pool[ru][lu].push_back(fl.idx);
        }
      }
    };

    std::vector<int64_t> trial_rl_delta(nL, 0);
    std::vector<int64_t> trial_rem_delta(nL, 0);
    std::vector<size_t> trial_loc_pop(nL, 0u);
    std::vector<size_t> touched_layers;
    touched_layers.reserve(16u);
    std::vector<uint8_t> layer_touched(nL, 0u);
    std::vector<uint64_t> trial_rem_used(G, 0ULL);

    auto try_one_swap_on_rank = [&](int r) -> bool {
      const size_t ru = static_cast<size_t>(r);
      const double rw = (r < n_nv) ? nv_w : 1.0;

      // Rank up to 4 best Remote-heavy candidate pull layers for rank r where pulling does NOT regress
      // exact layer cost, breaking ties on SMALLEST rl_bytes[ru][l] so pulls spread evenly across ranks
      // instead of creating single-rank spikes (e.g. [0, 12, 0, 0]).
      struct PullCand {
        int tier_pri = 0;
        double score = 0.0;
        uint64_t self_rl_b = 0ULL;
        uint64_t rem_b = 0ULL;
        size_t layer = 0u;
      };
      std::vector<PullCand> pull_cands;
      pull_cands.reserve(nL);
      for (size_t l = 0; l < nL; ++l) {
        const auto& rv = rem_pool[ru][l];
        if (rv.empty()) continue;
        const uint64_t pb = experts[rv.back()].pair_bytes();
        const double e0 = layer_exact_cost_custom(l, -1, 0, -1, 0, 0);
        const double e1 =
            layer_exact_cost_custom(l, r, static_cast<int64_t>(pb), -1, 0, -static_cast<int64_t>(pb));
        const double edpb = (e0 - e1) / static_cast<double>(pb);
        const uint64_t rem_after = (rem_layer_bytes[l] > pb) ? (rem_layer_bytes[l] - pb) : 0ULL;
        const double t_rem_after = rem_coef * static_cast<double>(rem_after);
        const double t_self_after = rw * static_cast<double>(rl_bytes[ru][l] + pb);
        if (edpb > 1e-9) {
          pull_cands.push_back({2, edpb, rl_bytes[ru][l], rem_layer_bytes[l], l});
        } else if (edpb >= -1e-9 && t_self_after <= t_rem_after + 1e-3) {
          const double exc =
              rem_coef * static_cast<double>(rem_layer_bytes[l]) - rw * static_cast<double>(rl_bytes[ru][l]);
          if (exc > 1e-3) {
            pull_cands.push_back({1, exc, rl_bytes[ru][l], rem_layer_bytes[l], l});
          }
        }
      }
      if (pull_cands.empty()) return false;
      std::sort(pull_cands.begin(), pull_cands.end(), [](const PullCand& a, const PullCand& b) {
        if (a.tier_pri != b.tier_pri) return a.tier_pri > b.tier_pri;
        const double tol = (a.tier_pri == 2) ? 1e-9 : 1e-3;
        if (std::fabs(a.score - b.score) > tol) return a.score > b.score;
        if (a.self_rl_b != b.self_rl_b) return a.self_rl_b < b.self_rl_b;
        if (a.rem_b != b.rem_b) return a.rem_b > b.rem_b;
        return a.layer < b.layer;
      });
      const size_t n_cand_pull = std::min<size_t>(4u, pull_cands.size());

      for (size_t ci = 0u; ci < n_cand_pull; ++ci) {
        const size_t l_rem = pull_cands[ci].layer;
        const auto& rpool = rem_pool[ru][l_rem];
        const size_t max_m = std::min<size_t>(4u, rpool.size());
        for (size_t m_pull = 1u; m_pull <= max_m; ++m_pull) {
          uint64_t sum_pull_pb = 0ULL;
          size_t pull_idxs[4] = {0u, 0u, 0u, 0u};
          trial_rem_used = rem_used;
          for (size_t k = 0u; k < m_pull; ++k) {
            const size_t pidx = rpool[rpool.size() - 1u - k];
            pull_idxs[k] = pidx;
            sum_pull_pb += experts[pidx].pair_bytes();
            const int32_t pg = plan.remote_gpu[pidx];
            if (pg >= 0 && static_cast<size_t>(pg) < G) {
              const size_t pgu = static_cast<size_t>(pg);
              const uint64_t pal = experts[pidx].aligned_pair_bytes();
              trial_rem_used[pgu] = (trial_rem_used[pgu] > pal) ? (trial_rem_used[pgu] - pal) : 0ULL;
            }
          }

          const uint64_t new_if_only_pull = loc_used[ru] + sum_pull_pb;
          const uint64_t min_push_bytes =
              (new_if_only_pull > step3_rank_cap[ru]) ? (new_if_only_pull - step3_rank_cap[ru]) : 0ULL;

          // Initialize sparse trial state (reset only touched layers on exit).
          touched_layers.clear();
          auto mark_touched = [&](size_t l) {
            if (!layer_touched[l]) {
              layer_touched[l] = 1u;
              touched_layers.push_back(l);
            }
          };
          mark_touched(l_rem);
          trial_rl_delta[l_rem] = static_cast<int64_t>(sum_pull_pb);
          trial_rem_delta[l_rem] = -static_cast<int64_t>(sum_pull_pb);

          std::vector<std::pair<size_t, int32_t>> push_picks;
          push_picks.reserve(16u);
          uint64_t sum_push_pb = 0ULL;
          constexpr size_t kMaxPushPerSwap = 16u;

          while (sum_push_pb < min_push_bytes && push_picks.size() < kMaxPushPerSwap) {
            bool found_push = false;
            size_t best_pl = 0u;
            size_t best_pidx = 0u;
            int best_pg = -1;
            double best_edpb = -1e300;
            double best_sdpb = -1e300;
            double best_loc_exc = -1e300;
            uint64_t best_rl_b = 0ULL;

            for (size_t l = 0; l < nL; ++l) {
              if (l == l_rem) continue;
              const auto& lpool = loc_pool[ru][l];
              const size_t used_p = trial_loc_pop[l];
              if (used_p >= lpool.size()) continue;
              const size_t cidx = lpool[lpool.size() - 1u - used_p];
              const uint64_t cpb = experts[cidx].pair_bytes();
              const uint64_t cal = experts[cidx].aligned_pair_bytes();
              const uint64_t new_tot_rem =
                  (plan.remote_vram_bytes + sum_push_pb + cpb > sum_pull_pb)
                      ? (plan.remote_vram_bytes + sum_push_pb + cpb - sum_pull_pb)
                      : 0ULL;
              if (new_tot_rem > step3_rem_cap) continue;
              const int cg = find_best_gpu_in(cal, trial_rem_used, step3_gpu_cap);
              if (cg < 0) continue;

              const int64_t cur_drl = trial_rl_delta[l];
              const int64_t cur_drem = trial_rem_delta[l];
              const double e0 = layer_exact_cost_custom(l, r, cur_drl, -1, 0, cur_drem);
              const double e1 = layer_exact_cost_custom(
                  l, r, cur_drl - static_cast<int64_t>(cpb), -1, 0, cur_drem + static_cast<int64_t>(cpb));
              const double edpb = (e0 - e1) / static_cast<double>(cpb);
              const double c0 = layer_smooth_cost_custom(l, r, cur_drl, -1, 0, cur_drem);
              const double c1 = layer_smooth_cost_custom(
                  l, r, cur_drl - static_cast<int64_t>(cpb), -1, 0, cur_drem + static_cast<int64_t>(cpb));
              const double sdpb = (c0 - c1) / static_cast<double>(cpb);
              const uint64_t cur_rlb =
                  (cur_drl >= 0)
                      ? (rl_bytes[ru][l] + static_cast<uint64_t>(cur_drl))
                      : ((rl_bytes[ru][l] > static_cast<uint64_t>(-cur_drl))
                             ? (rl_bytes[ru][l] - static_cast<uint64_t>(-cur_drl))
                             : 0ULL);
              const uint64_t cur_remb =
                  (cur_drem >= 0)
                      ? (rem_layer_bytes[l] + static_cast<uint64_t>(cur_drem))
                      : ((rem_layer_bytes[l] > static_cast<uint64_t>(-cur_drem))
                             ? (rem_layer_bytes[l] - static_cast<uint64_t>(-cur_drem))
                             : 0ULL);
              const double loc_exc = rw * static_cast<double>(cur_rlb) - rem_coef * static_cast<double>(cur_remb);

              bool better = !found_push;
              if (!better) {
                if (edpb > best_edpb + 1e-9) better = true;
                else if (std::fabs(edpb - best_edpb) <= 1e-9) {
                  if (sdpb > best_sdpb + 1e-9) better = true;
                  else if (std::fabs(sdpb - best_sdpb) <= 1e-9) {
                    if (loc_exc > best_loc_exc + 1e-3) better = true;
                    else if (std::fabs(loc_exc - best_loc_exc) <= 1e-3) {
                      if (cur_rlb != best_rl_b) better = (cur_rlb > best_rl_b);
                      else better = (l < best_pl);
                    }
                  }
                }
              }
              if (better) {
                found_push = true;
                best_pl = l;
                best_pidx = cidx;
                best_pg = cg;
                best_edpb = edpb;
                best_sdpb = sdpb;
                best_loc_exc = loc_exc;
                best_rl_b = cur_rlb;
              }
            }
            if (!found_push) break;

            const uint64_t cpb = experts[best_pidx].pair_bytes();
            const uint64_t cal = experts[best_pidx].aligned_pair_bytes();
            mark_touched(best_pl);
            trial_rl_delta[best_pl] -= static_cast<int64_t>(cpb);
            trial_rem_delta[best_pl] += static_cast<int64_t>(cpb);
            trial_loc_pop[best_pl] += 1u;
            trial_rem_used[static_cast<size_t>(best_pg)] += cal;
            sum_push_pb += cpb;
            push_picks.push_back({best_pidx, static_cast<int32_t>(best_pg)});
          }

          double total_delta_exact = -1.0;
          double total_delta_smooth = -1.0;
          if (sum_push_pb >= min_push_bytes) {
            total_delta_exact = 0.0;
            total_delta_smooth = 0.0;
            for (size_t tl : touched_layers) {
              const double e0 = layer_exact_cost_custom(tl, -1, 0, -1, 0, 0);
              const double e1 = layer_exact_cost_custom(tl, r, trial_rl_delta[tl], -1, 0, trial_rem_delta[tl]);
              total_delta_exact += (e0 - e1);
              const double c0 = layer_smooth_cost_custom(tl, -1, 0, -1, 0, 0);
              const double c1 = layer_smooth_cost_custom(tl, r, trial_rl_delta[tl], -1, 0, trial_rem_delta[tl]);
              total_delta_smooth += (c0 - c1);
            }
          }

          // Clean sparse trial arrays before returning or trying next m_pull.
          for (size_t tl : touched_layers) {
            trial_rl_delta[tl] = 0;
            trial_rem_delta[tl] = 0;
            trial_loc_pop[tl] = 0u;
            layer_touched[tl] = 0u;
          }

          if (sum_push_pb >= min_push_bytes && total_delta_exact >= -1e-3 &&
              (total_delta_exact > 1e-3 || total_delta_smooth > 1e-3) &&
              static_cast<size_t>(plan.remote_vram_count) + push_picks.size() > m_pull) {
            for (size_t k = 0u; k < m_pull; ++k) apply_pull(pull_idxs[k]);
            for (const auto& pp : push_picks) apply_push(pp.first, pp.second);
            return true;
          }
          // If sum_push_pb >= min_push_bytes already fit into worker GPUs but didn't improve exact/smooth cost,
          // pulling even more experts from l_rem won't help; stop escalating m_pull for this l_rem.
          if (sum_push_pb >= min_push_bytes) break;
        }
      }
      return false;
    };

    double best_exact_j = total_exact_cost();
    size_t best_undo_len = 0u;
    uint32_t committed_swaps = 0u;
    uint32_t pending_swaps = 0u;
    int stale_sweeps = 0;
    constexpr int kMaxSweeps = 2048;
    constexpr int kMaxStaleSweeps = 8;

    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
      uint32_t sweep_swaps = 0u;
      for (int r = n_nv; r < W; ++r) {
        if (try_one_swap_on_rank(r)) ++sweep_swaps;
      }
      for (int r = 0; r < n_nv; ++r) {
        if (try_one_swap_on_rank(r)) ++sweep_swaps;
      }
      if (sweep_swaps == 0u) break;
      pending_swaps += sweep_swaps;
      const double cur_exact_j = total_exact_cost();
      if (cur_exact_j < best_exact_j - 1e-3) {
        best_exact_j = cur_exact_j;
        best_undo_len = undo_log.size();
        committed_swaps += pending_swaps;
        pending_swaps = 0u;
        stale_sweeps = 0;
      } else if (cur_exact_j <= best_exact_j + 1e-3 && stale_sweeps < kMaxStaleSweeps) {
        ++stale_sweeps;
      } else {
        break;
      }
    }
    undo_to(best_undo_len);
    stats.swapped_cross_layer = committed_swaps;
  }

  if (stats.moved_count > 0u || stats.swapped_cross_layer > 0u) {
    // Re-partition the final RemoteAux set per-layer across all worker GPUs so every layer executes in parallel.
    std::vector<size_t> rem_idxs;
    std::vector<M5PlacementExpert> rem_items;
    rem_idxs.reserve(plan.remote_vram_count);
    rem_items.reserve(plan.remote_vram_count);
    for (size_t i = 0; i < n; ++i) {
      if (plan.tier[i] == M5ExpertTier::RemoteAux) {
        rem_idxs.push_back(i);
        rem_items.push_back(experts[i]);
      }
    }
    const M5WorkerPartitionResult wp = plan_m5_worker_gpu_partition(rem_items, worker_gpu_budgets);
    if (wp.unfit_count == 0u) {
      bool within_budget = true;
      for (size_t g = 0; g < G; ++g) {
        if (wp.bytes_per_gpu[g] > worker_gpu_budgets[g]) {
          within_budget = false;
          break;
        }
      }
      if (within_budget) {
        for (size_t k = 0; k < rem_idxs.size(); ++k) {
          plan.remote_gpu[rem_idxs[k]] = wp.gpu_of_item[k];
        }
      }
    }
  }
  stats.remote_bytes_after = plan.remote_vram_bytes;
  stats.crit_path_after = total_exact_cost();
  return stats;
}

// ---- M5RemoteAuxLink (40GbE RoCEv2 ibverbs RDMA + Low-Latency TCP Fallback) ----

#if defined(__linux__)
namespace {

inline constexpr uint32_t kM5RdmaSlots = 8u;                      // 8 pipelined ring slots
inline constexpr uint32_t kM5RdmaSlotBytes = 2u * 1024u * 1024u;  // 2 MiB/slot -> 16 MiB TX + 16 MiB RX
inline constexpr uint64_t kM5RdmaRingBytes =
    static_cast<uint64_t>(kM5RdmaSlots) * static_cast<uint64_t>(kM5RdmaSlotBytes);
inline constexpr uint64_t kM5RdmaTailBytes = 4096u;  // mlx4-safe dummy SGE tail for RQ & credit SEND
inline constexpr int kM5RdmaRecvDepth = 64;
inline constexpr int kM5RdmaSendDepth = 64;
inline constexpr int kM5RdmaCqDepth = 256;
inline constexpr int kM5RdmaMaxSqInflight = 48;
inline constexpr uint32_t kM5RdmaCreditFlushThresh = 2u;
inline constexpr uint32_t kM5ImmCreditFlag = 0x80000000u;
inline constexpr uint64_t kM5WrIdCredit = 0xFF00ULL;
inline constexpr uint64_t kM5WrIdRecvBase = 0xAA00ULL;
inline constexpr uint32_t kM5ProbeMagic = 0x56584D35u;  // "VXM5"
inline constexpr int kM5RdmaBusyPollSpinUs = 5000;      // 5 ms tight user-space CQ spin before sleep

inline uint32_t m5_ibv_mtu_to_bytes(uint8_t mtu) {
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
bool m5_load_ibv_sym(void* handle, const char* name, Fn* out) {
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

struct M5IbvApi {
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

  M5IbvApi() {
    lib = ::dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      const char* e = ::dlerror();
      load_err = e ? e : "dlopen(libibverbs.so.1) failed";
      return;
    }
    const bool ok =
        m5_load_ibv_sym(lib, "ibv_get_device_list", &p_get_device_list) &&
        m5_load_ibv_sym(lib, "ibv_free_device_list", &p_free_device_list) &&
        m5_load_ibv_sym(lib, "ibv_get_device_name", &p_get_device_name) &&
        m5_load_ibv_sym(lib, "ibv_open_device", &p_open_device) &&
        m5_load_ibv_sym(lib, "ibv_close_device", &p_close_device) &&
        m5_load_ibv_sym(lib, "ibv_query_device", &p_query_device) &&
        m5_load_ibv_sym(lib, "ibv_query_port", &p_query_port) &&
        m5_load_ibv_sym(lib, "ibv_query_gid", &p_query_gid) &&
        m5_load_ibv_sym(lib, "ibv_alloc_pd", &p_alloc_pd) &&
        m5_load_ibv_sym(lib, "ibv_dealloc_pd", &p_dealloc_pd) &&
        m5_load_ibv_sym(lib, "ibv_reg_mr", &p_reg_mr) &&
        m5_load_ibv_sym(lib, "ibv_dereg_mr", &p_dereg_mr) &&
        m5_load_ibv_sym(lib, "ibv_create_cq", &p_create_cq) &&
        m5_load_ibv_sym(lib, "ibv_destroy_cq", &p_destroy_cq) &&
        m5_load_ibv_sym(lib, "ibv_create_qp", &p_create_qp) &&
        m5_load_ibv_sym(lib, "ibv_modify_qp", &p_modify_qp) &&
        m5_load_ibv_sym(lib, "ibv_destroy_qp", &p_destroy_qp);
    (void)m5_load_ibv_sym(lib, "ibv_wc_status_str", &p_wc_status_str);
    if (!ok) {
      load_err = "missing required IBVERBS_1.1 symbol in libibverbs.so.1";
      return;
    }
    loaded = true;
  }

  static const M5IbvApi& instance() {
    static const M5IbvApi kApi;
    return kApi;
  }
};

std::string m5_read_sysfs_trimmed(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return {};
  std::string line;
  std::getline(ifs, line);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
    line.pop_back();
  }
  return line;
}

bool m5_find_local_sock_ipv4_and_ifname(int sock_fd, uint32_t* out_ip_be,
                                        std::string* out_ip_str, std::string* out_ifname) {
  sockaddr_in sa{};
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

bool m5_tcp_peer_closed(int fd) {
  if (fd < 0) return true;
  struct pollfd pfd{};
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

struct M5SelectedRdmaDev {
  struct ibv_context* ctx = nullptr;
  std::string dev_name;
  std::string gid_type;
  uint8_t port_num = 1;
  int gid_idx = 0;
  union ibv_gid gid{};
  struct ibv_port_attr port_attr{};
  bool is_ethernet = true;
  bool is_roce_v2 = false;
};

bool m5_select_rdma_device_for_socket(const M5IbvApi& api, int sock_fd,
                                      M5SelectedRdmaDev* out, std::string* reason) {
  uint32_t local_ip_be = 0;
  std::string local_ip_str;
  std::string local_ifname;
  if (!m5_find_local_sock_ipv4_and_ifname(sock_fd, &local_ip_be, &local_ip_str, &local_ifname)) {
    if (reason) *reason = "getsockname() failed on control socket";
    return false;
  }

  const char* env_dev = std::getenv("VX_M5_RDMA_DEV");
  if (!env_dev || !*env_dev) env_dev = std::getenv("VXDS_RDMA_DEV");
  const bool has_forced_dev = (env_dev != nullptr && env_dev[0] != '\0');
  const char* env_gid = std::getenv("VX_M5_RDMA_GID_IDX");
  if (!env_gid || !*env_gid) env_gid = std::getenv("VXDS_RDMA_GID_IDX");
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
    union ibv_gid gid{};
    struct ibv_port_attr port_attr{};
    bool is_ethernet = true;
    bool is_roce_v2 = false;
  };
  Candidate best{};

  for (int di = 0; di < num_devs; ++di) {
    const char* dname_c = api.p_get_device_name(dev_list[di]);
    if (!dname_c) continue;
    const std::string dname(dname_c);
    if (has_forced_dev && dname != env_dev) continue;

    struct ibv_context* ctx = api.p_open_device(dev_list[di]);
    if (!ctx) continue;

    struct ibv_device_attr dattr{};
    const int drc = api.p_query_device(ctx, &dattr);
    const int n_ports = (drc == 0 && dattr.phys_port_cnt > 0) ? static_cast<int>(dattr.phys_port_cnt) : 2;

    for (int p = 1; p <= n_ports; ++p) {
      struct ibv_port_attr pattr{};
      std::memset(&pattr, 0, sizeof(pattr));
      if (api.p_query_port(ctx, static_cast<uint8_t>(p), reinterpret_cast<void*>(&pattr)) != 0) continue;
      if (pattr.state != IBV_PORT_ACTIVE) continue;

      const int gid_len = std::min(pattr.gid_tbl_len, 256);
      if (gid_len <= 0) continue;
      const int idx_begin = (forced_gid_idx >= 0) ? forced_gid_idx : 0;
      const int idx_end = (forced_gid_idx >= 0) ? std::min(forced_gid_idx + 1, gid_len) : gid_len;

      for (int idx = idx_begin; idx < idx_end; ++idx) {
        union ibv_gid gid{};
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
        const std::string ndev_str = m5_read_sysfs_trimmed(base + "ndevs/" + std::to_string(idx));
        const std::string type_str = m5_read_sysfs_trimmed(base + "types/" + std::to_string(idx));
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

}  // namespace
#endif  // __linux__

struct M5RemoteAuxLink::RdmaState {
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

  uint32_t tx_seq = 0;
  bool tx_slot_busy[kM5RdmaSlots] = {};
  uint32_t remote_credits = kM5RdmaSlots;
  uint32_t pending_credits_to_send = 0;
  int sq_inflight = 0;

  struct RxReady {
    uint32_t slot = 0;
    uint32_t len = 0;
  };
  RxReady rx_q[kM5RdmaSlots] = {};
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

bool m5_rdma_post_one_recv(M5RemoteAuxLink::RdmaState& r, uint64_t wr_id, std::string* err) {
  struct ibv_sge sge{};
  sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.rx_buf + kM5RdmaRingBytes));
  sge.length = 64u;  // valid 64B dummy SGE (ConnectX-3 mlx4 rejects num_sge == 0)
  sge.lkey = r.rx_mr->lkey;

  struct ibv_recv_wr wr{};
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

int m5_rdma_poll_send_cq_once(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r, std::string* err) {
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
        *err = std::string("M5 RDMA send WC error: ") + st + " (status=" +
               std::to_string(static_cast<int>(wcs[i].status)) +
               ", vendor_err=" + std::to_string(wcs[i].vendor_err) + ")";
      }
      return -1;
    }
    if (r.sq_inflight > 0) --r.sq_inflight;
    if (wcs[i].wr_id < kM5RdmaSlots) {
      r.tx_slot_busy[wcs[i].wr_id] = false;
    }
  }
  return n;
}

int m5_rdma_poll_recv_cq_once(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r, std::string* err) {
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
        *err = std::string("M5 RDMA recv WC error: ") + st + " (status=" +
               std::to_string(static_cast<int>(wcs[i].status)) + ")";
      }
      return -1;
    }
    if (!m5_rdma_post_one_recv(r, wcs[i].wr_id, err)) return -1;
    if ((wcs[i].wc_flags & static_cast<unsigned int>(IBV_WC_WITH_IMM)) == 0u) {
      if (err) *err = "M5 RDMA recv CQE missing immediate data";
      return -1;
    }
    const uint32_t imm = ntohl(wcs[i].imm_data);
    if ((imm & kM5ImmCreditFlag) != 0u) {
      r.remote_credits += (imm & 0xFFu);
    } else {
      const uint32_t piggy = (imm >> 24) & 0x0Fu;
      r.remote_credits += piggy;
      const uint32_t slot = (imm >> 28) & 0x07u;
      const uint32_t len = (imm & 0x003FFFFFu) + 1u;
      if (slot != r.rx_expected_slot || len > kM5RdmaSlotBytes || r.rx_q_count >= kM5RdmaSlots) {
        if (err) {
          *err = "M5 RDMA RX ring protocol violation (slot=" + std::to_string(slot) +
                 ", expected=" + std::to_string(r.rx_expected_slot) +
                 ", len=" + std::to_string(len) + ")";
        }
        return -1;
      }
      r.rx_q[r.rx_q_tail] = {slot, len};
      r.rx_q_tail = (r.rx_q_tail + 1u) & (kM5RdmaSlots - 1u);
      ++r.rx_q_count;
      r.rx_expected_slot = (r.rx_expected_slot + 1u) & (kM5RdmaSlots - 1u);
    }
  }
  return n;
}

bool m5_rdma_wait_sq_room(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r, int sock_fd,
                          const std::atomic<bool>& aborted,
                          int max_allowed_inflight, int timeout_ms, std::string* err) {
  if (aborted.load(std::memory_order_relaxed) && aborted.load(std::memory_order_acquire)) {
    if (err) *err = "M5 RDMA send interrupted";
    return false;
  }
  if (r.sq_inflight <= max_allowed_inflight) return true;
  const auto t0 = std::chrono::steady_clock::now();
  int iter = 0;
  bool idle_yield = false;
  while (r.sq_inflight > max_allowed_inflight) {
    if (aborted.load(std::memory_order_relaxed) && aborted.load(std::memory_order_acquire)) {
      if (err) *err = "M5 RDMA send interrupted";
      return false;
    }
    if (m5_rdma_poll_send_cq_once(api, r, err) < 0) return false;
    if (r.sq_inflight <= max_allowed_inflight) return true;
    if (!idle_yield) cpu_pause_hint();
    if (idle_yield || (++iter & 255) == 0) {
      const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
      if (timeout_ms >= 0 && elapsed_us >= static_cast<int64_t>(timeout_ms) * 1000LL) {
        if (err) *err = "M5 RDMA send completion timeout";
        return false;
      }
      if (elapsed_us >= kM5RdmaBusyPollSpinUs) {
        idle_yield = true;
        if (m5_tcp_peer_closed(sock_fd)) {
          if (err) *err = aborted.load(std::memory_order_acquire) ? "M5 RDMA send interrupted" : "M5 RDMA peer disconnected";
          return false;
        }
        ::usleep(50);
      }
    }
  }
  return true;
}

bool m5_rdma_flush_credits(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r, int sock_fd,
                           const std::atomic<bool>& aborted, int timeout_ms, std::string* err) {
  while (r.pending_credits_to_send > 0u) {
    if (!m5_rdma_wait_sq_room(api, r, sock_fd, aborted, kM5RdmaMaxSqInflight - 1, timeout_ms, err)) return false;
    const uint32_t n_cred = std::min<uint32_t>(r.pending_credits_to_send, 255u);
    r.pending_credits_to_send -= n_cred;

    struct ibv_sge sge{};
    sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.tx_buf + kM5RdmaRingBytes));
    sge.length = 4u;
    sge.lkey = r.tx_mr->lkey;

    struct ibv_send_wr wr{};
    wr.wr_id = kM5WrIdCredit;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND_WITH_IMM;
    wr.send_flags = static_cast<unsigned int>(IBV_SEND_SIGNALED);
    if (r.max_inline_bytes >= 4u) {
      wr.send_flags |= static_cast<unsigned int>(IBV_SEND_INLINE);
    }
    wr.imm_data = htonl(kM5ImmCreditFlag | n_cred);

    struct ibv_send_wr* bad_wr = nullptr;
    const int rc = ibv_post_send(r.qp, &wr, &bad_wr);
    if (rc != 0) {
      if (err) *err = "ibv_post_send(credit) failed (rc=" + std::to_string(rc) + ")";
      return false;
    }
    ++r.sq_inflight;
    if (m5_rdma_poll_send_cq_once(api, r, err) < 0) return false;
  }
  return true;
}

bool m5_rdma_wait_tx_slot(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r, int sock_fd,
                          const std::atomic<bool>& aborted,
                          uint32_t slot, int timeout_ms, std::string* err) {
  if (aborted.load(std::memory_order_relaxed) && aborted.load(std::memory_order_acquire)) {
    if (err) *err = "M5 RDMA send interrupted";
    return false;
  }
  if (!r.tx_slot_busy[slot] && r.remote_credits > 0u && r.sq_inflight < kM5RdmaMaxSqInflight) {
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  int iter = 0;
  bool idle_yield = false;
  while (r.tx_slot_busy[slot] || r.remote_credits == 0u || r.sq_inflight >= kM5RdmaMaxSqInflight) {
    if (aborted.load(std::memory_order_relaxed) && aborted.load(std::memory_order_acquire)) {
      if (err) *err = "M5 RDMA send interrupted";
      return false;
    }
    if (m5_rdma_poll_send_cq_once(api, r, err) < 0) return false;
    if (r.remote_credits == 0u) {
      if (m5_rdma_poll_recv_cq_once(api, r, err) < 0) return false;
    }
    if (!r.tx_slot_busy[slot] && r.remote_credits > 0u && r.sq_inflight < kM5RdmaMaxSqInflight) {
      return true;
    }
    if (!idle_yield) cpu_pause_hint();
    if (idle_yield || (++iter & 255) == 0) {
      const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
      if (timeout_ms >= 0 && elapsed_us >= static_cast<int64_t>(timeout_ms) * 1000LL) {
        if (err) *err = "M5 RDMA TX credit/slot wait timeout";
        return false;
      }
      if (elapsed_us >= kM5RdmaBusyPollSpinUs) {
        idle_yield = true;
        if (m5_tcp_peer_closed(sock_fd)) {
          if (err) *err = aborted.load(std::memory_order_acquire) ? "M5 RDMA send interrupted" : "M5 RDMA peer disconnected";
          return false;
        }
        ::usleep(50);
      }
    }
  }
  return true;
}

bool m5_rdma_post_data_slot(const M5IbvApi& api, M5RemoteAuxLink::RdmaState& r,
                            uint32_t slot, uint32_t filled, std::string* err) {
  const uint32_t piggy = std::min<uint32_t>(r.pending_credits_to_send, 15u);
  r.pending_credits_to_send -= piggy;
  const uint32_t imm = (slot << 28) | (piggy << 24) | (filled - 1u);

  struct ibv_sge sge{};
  sge.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.tx_buf + static_cast<size_t>(slot) * kM5RdmaSlotBytes));
  sge.length = filled;
  sge.lkey = r.tx_mr->lkey;

  struct ibv_send_wr wr{};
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
  wr.wr.rdma.remote_addr = r.peer_raddr_rx + static_cast<uint64_t>(slot) * kM5RdmaSlotBytes;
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
  r.tx_seq = (r.tx_seq + 1u) & (kM5RdmaSlots - 1u);
  if (m5_rdma_poll_send_cq_once(api, r, err) < 0) return false;
  return true;
}

}  // namespace
#endif  // __linux__

M5RemoteAuxLink::M5RemoteAuxLink() {
#if defined(_WIN32)
  ensure_wsa_initialized();
#endif
}

M5RemoteAuxLink::~M5RemoteAuxLink() { close(); }

bool M5RemoteAuxLink::is_rdma() const { return rdma_ != nullptr && rdma_->active; }

const char* M5RemoteAuxLink::transport_name() const { return is_rdma() ? "RoCEv2 RDMA" : "TCP"; }

std::string M5RemoteAuxLink::transport_detail() const {
  if (is_rdma() && !rdma_->detail.empty()) return rdma_->detail;
  return "TCP";
}

void M5RemoteAuxLink::teardown_rdma() {
#if defined(__linux__)
  if (!rdma_) return;
  const auto& api = M5IbvApi::instance();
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

void M5RemoteAuxLink::tune_socket(intptr_t fd) {
  if (fd == -1) return;
#if defined(_WIN32)
  const SOCKET s = static_cast<SOCKET>(fd);
  BOOL one = TRUE;
  int buf = 4 * 1024 * 1024;
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
  (void)set_nonblocking(s, true);
#elif defined(__linux__)
  const int s = static_cast<int>(fd);
  int one = 1;
  int buf = 16 * 1024 * 1024;
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
#ifdef TCP_QUICKACK
  (void)::setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
  int busy_us = 50;
  (void)::setsockopt(s, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us));
#endif
  (void)set_nonblocking(s, true);
#endif
}

bool M5RemoteAuxLink::bind_and_listen(const std::string& bind_ip, uint16_t port, std::string* err) {
  close();
  aborted_.store(false, std::memory_order_release);
#if defined(_WIN32)
  SOCKET lfd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (lfd == INVALID_SOCKET) {
    if (err) *err = "socket() failed: " + last_sock_err();
    return false;
  }
  BOOL reuse = TRUE;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_ip.empty() || bind_ip == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
    ::closesocket(lfd);
    if (err) *err = "invalid bind IP '" + bind_ip + "'";
    return false;
  }
  if (::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string e = last_sock_err();
    ::closesocket(lfd);
    if (err) *err = "bind(" + bind_ip + ":" + std::to_string(port) + ") failed: " + e;
    return false;
  }
  if (::listen(lfd, 8) != 0) {
    const std::string e = last_sock_err();
    ::closesocket(lfd);
    if (err) *err = "listen() failed: " + e;
    return false;
  }
  listen_fd_.store(static_cast<intptr_t>(lfd), std::memory_order_release);
  return true;
#elif defined(__linux__)
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
    return false;
  }
  int reuse = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_ip.empty() || bind_ip == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
    ::close(lfd);
    if (err) *err = "invalid bind IP '" + bind_ip + "'";
    return false;
  }
  if (::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string e = std::strerror(errno);
    ::close(lfd);
    if (err) *err = "bind(" + bind_ip + ":" + std::to_string(port) + ") failed: " + e;
    return false;
  }
  if (::listen(lfd, 8) != 0) {
    const std::string e = std::strerror(errno);
    ::close(lfd);
    if (err) *err = "listen() failed: " + e;
    return false;
  }
  listen_fd_.store(static_cast<intptr_t>(lfd), std::memory_order_release);
  return true;
#else
  (void)bind_ip;
  (void)port;
  if (err) *err = "M5RemoteAuxLink unsupported platform";
  return false;
#endif
}

uint16_t M5RemoteAuxLink::local_listen_port() const {
  const intptr_t lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd == -1) return 0;
  sockaddr_in addr{};
#if defined(_WIN32)
  int len = sizeof(addr);
  if (::getsockname(static_cast<SOCKET>(lfd), reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    return ntohs(addr.sin_port);
  }
#elif defined(__linux__)
  socklen_t len = sizeof(addr);
  if (::getsockname(static_cast<int>(lfd), reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    return ntohs(addr.sin_port);
  }
#endif
  return 0;
}

bool M5RemoteAuxLink::accept_next(std::string* err, std::string* peer_ip_out) {
  close_client();
  aborted_.store(false, std::memory_order_release);
  const intptr_t lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd == -1) {
    if (err) *err = "accept_next() on unbound listener";
    return false;
  }
  sockaddr_in peer{};
#if defined(_WIN32)
  int plen = sizeof(peer);
  SOCKET cfd = ::accept(static_cast<SOCKET>(lfd), reinterpret_cast<sockaddr*>(&peer), &plen);
  if (cfd == INVALID_SOCKET) {
    if (err) *err = "accept() failed: " + last_sock_err();
    return false;
  }
  tune_socket(static_cast<intptr_t>(cfd));
  sock_.store(static_cast<intptr_t>(cfd), std::memory_order_release);
  if (peer_ip_out) {
    char buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, buf, sizeof(buf))) *peer_ip_out = buf;
  }
  return true;
#elif defined(__linux__)
  socklen_t plen = sizeof(peer);
  int cfd = -1;
  while (true) {
    cfd = ::accept(static_cast<int>(lfd), reinterpret_cast<sockaddr*>(&peer), &plen);
    if (cfd >= 0) break;
    if (errno == EINTR) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "accept() interrupted";
        return false;
      }
      continue;
    }
    if (err) *err = "accept() failed: " + std::string(std::strerror(errno));
    return false;
  }
  tune_socket(static_cast<intptr_t>(cfd));
  sock_.store(static_cast<intptr_t>(cfd), std::memory_order_release);
  if (peer_ip_out) {
    char buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, buf, sizeof(buf))) *peer_ip_out = buf;
  }
  return true;
#else
  (void)peer_ip_out;
  if (err) *err = "unsupported platform";
  return false;
#endif
}

bool M5RemoteAuxLink::connect_to(const std::string& host, uint16_t port, int timeout_ms, std::string* err) {
  close();
  aborted_.store(false, std::memory_order_release);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, timeout_ms));
  std::string last_e;

#if defined(_WIN32) || defined(__linux__)
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  const int gai_rc = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
  if (gai_rc != 0 || !res) {
    if (err) *err = "getaddrinfo(" + host + ":" + port_s + ") failed";
    return false;
  }
  sockaddr_in target{};
  std::memcpy(&target, res->ai_addr, sizeof(target));
  ::freeaddrinfo(res);

  while (true) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "connect interrupted";
      return false;
    }
#if defined(_WIN32)
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) {
      if (err) *err = "socket() failed: " + last_sock_err();
      return false;
    }
    (void)set_nonblocking(fd, true);
    int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&target), sizeof(target));
    if (rc == 0) {
      tune_socket(static_cast<intptr_t>(fd));
      sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
      return true;
    }
    const int werr = ::WSAGetLastError();
    if (werr == WSAEWOULDBLOCK || werr == WSAEINPROGRESS) {
      if (sock_wait_ready(fd, aborted_, POLLWRNORM, true, deadline, "connect", &last_e)) {
        int so_err = 0;
        int slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &slen) == 0 && so_err == 0) {
          tune_socket(static_cast<intptr_t>(fd));
          sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
          return true;
        }
        last_e = "connect SO_ERROR=" + std::to_string(so_err);
      }
    } else {
      last_e = "connect failed: WSA error " + std::to_string(werr);
    }
    ::closesocket(fd);
#else
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
      return false;
    }
    (void)set_nonblocking(fd, true);
    const int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&target), sizeof(target));
    if (rc == 0) {
      tune_socket(static_cast<intptr_t>(fd));
      sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
      return true;
    }
    if (errno == EINPROGRESS) {
      if (sock_wait_ready(fd, aborted_, POLLOUT, true, deadline, "connect", &last_e)) {
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
          tune_socket(static_cast<intptr_t>(fd));
          sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
          return true;
        }
        last_e = "connect failed: " + std::string(std::strerror(so_err));
      }
    } else {
      last_e = "connect failed: " + std::string(std::strerror(errno));
    }
    ::close(fd);
#endif
    if (std::chrono::steady_clock::now() >= deadline) {
      if (err) *err = "connect(" + host + ":" + port_s + ") timed out: " + last_e;
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
#else
  (void)host;
  (void)port;
  (void)timeout_ms;
  if (err) *err = "unsupported platform";
  return false;
#endif
}

void M5RemoteAuxLink::interrupt() {
  aborted_.store(true, std::memory_order_release);
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd != -1) {
#if defined(_WIN32)
    (void)::shutdown(static_cast<SOCKET>(fd), SD_BOTH);
#elif defined(__linux__)
    (void)::shutdown(static_cast<int>(fd), SHUT_RDWR);
#endif
  }
}

void M5RemoteAuxLink::close_client() {
  const intptr_t fd = sock_.exchange(-1, std::memory_order_acq_rel);
  if (fd != -1) {
#if defined(_WIN32)
    (void)::shutdown(static_cast<SOCKET>(fd), SD_BOTH);
#elif defined(__linux__)
    (void)::shutdown(static_cast<int>(fd), SHUT_RDWR);
#endif
  }
  teardown_rdma();
  if (fd != -1) {
#if defined(_WIN32)
    (void)::closesocket(static_cast<SOCKET>(fd));
#elif defined(__linux__)
    (void)::close(static_cast<int>(fd));
#endif
  }
}

void M5RemoteAuxLink::close() {
  close_client();
  const intptr_t lfd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
  if (lfd != -1) {
#if defined(_WIN32)
    (void)::closesocket(static_cast<SOCKET>(lfd));
#elif defined(__linux__)
    (void)::close(static_cast<int>(lfd));
#endif
  }
}

bool M5RemoteAuxLink::send_all(const void* data, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
    if (err) *err = "send() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t off = 0;
  while (off < nbytes) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "M5RemoteAux TCP send interrupted";
      return false;
    }
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<uint64_t>(nbytes - off, 1ULL << 26));
    const int n = ::send(static_cast<SOCKET>(fd), reinterpret_cast<const char*>(p + off), chunk, 0);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    const int werr = ::WSAGetLastError();
    if (n < 0 && werr == WSAEWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<SOCKET>(fd), aborted_, POLLWRNORM, has_dl, deadline, "M5RA send", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "send() failed: WSA error " + std::to_string(werr);
    return false;
#elif defined(__linux__)
    const ssize_t n = ::send(static_cast<int>(fd), p + off, static_cast<size_t>(nbytes - off),
                             MSG_NOSIGNAL | MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLOUT, has_dl, deadline, "M5RA send", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "send() failed: " + std::string(std::strerror(errno));
    return false;
#else
    (void)p;
    if (err) *err = "unsupported platform";
    return false;
#endif
  }
  return true;
}

bool M5RemoteAuxLink::recv_all(void* data, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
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
      if (err) *err = "M5RemoteAux TCP recv interrupted";
      return false;
    }
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<uint64_t>(nbytes - off, 1ULL << 26));
    const int n = ::recv(static_cast<SOCKET>(fd), reinterpret_cast<char*>(p + off), chunk, 0);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted_.load(std::memory_order_acquire) ? "M5RA recv interrupted" : "recv() EOF";
      return false;
    }
    const int werr = ::WSAGetLastError();
    if (werr == WSAEWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<SOCKET>(fd), aborted_, POLLRDNORM, has_dl, deadline, "M5RA recv", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "recv() failed: WSA error " + std::to_string(werr);
    return false;
#elif defined(__linux__)
    const ssize_t n = ::recv(static_cast<int>(fd), p + off, static_cast<size_t>(nbytes - off), MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted_.load(std::memory_order_acquire) ? "M5RA recv interrupted" : "recv() EOF";
      return false;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLIN, has_dl, deadline, "M5RA recv", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "recv() failed: " + std::string(std::strerror(errno));
    return false;
#else
    (void)p;
    if (err) *err = "unsupported platform";
    return false;
#endif
  }
#if defined(__linux__) && defined(TCP_QUICKACK)
  int one = 1;
  (void)::setsockopt(static_cast<int>(fd), IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  return true;
}

bool M5RemoteAuxLink::tcp_send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count,
                                         std::string* err) {
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
    if (err) *err = "send_frame_iov() on closed socket";
    return false;
  }
  uint64_t total = 0;
  for (int i = 0; i < count; ++i) total += lens[i];
  M5RaFrameHdr hdr{kM5RaMagic, static_cast<uint32_t>(type), total};

#if defined(__linux__)
  if (count <= 15) {
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    const bool has_dl = (tmo >= 0);
    const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                                 : std::chrono::steady_clock::time_point{};
    struct iovec iov[16];
    iov[0].iov_base = &hdr;
    iov[0].iov_len = sizeof(hdr);
    int nvec = 1;
    for (int i = 0; i < count; ++i) {
      if (lens[i] == 0) continue;
      iov[nvec].iov_base = const_cast<void*>(ptrs[i]);
      iov[nvec].iov_len = static_cast<size_t>(lens[i]);
      ++nvec;
    }
    int cur = 0;
    while (cur < nvec) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "M5RA sendmsg interrupted";
        return false;
      }
      struct msghdr msg{};
      msg.msg_iov = &iov[cur];
      msg.msg_iovlen = static_cast<size_t>(nvec - cur);
      const ssize_t n = ::sendmsg(static_cast<int>(fd), &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLOUT, has_dl, deadline, "M5RA sendmsg", err)) {
            return false;
          }
          continue;
        }
        if (err) *err = "sendmsg() failed: " + std::string(std::strerror(errno));
        return false;
      }
      if (n == 0) {
        if (err) *err = "sendmsg() peer closed";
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
#endif
  // Coalesce small frames (<= 64 KiB) into one send() on Windows or >15 segments to prevent tiny packets.
  if (sizeof(hdr) + total <= 65536ULL) {
    uint8_t stack_buf[65536];
    std::memcpy(stack_buf, &hdr, sizeof(hdr));
    size_t off = sizeof(hdr);
    for (int i = 0; i < count; ++i) {
      if (lens[i] > 0) {
        std::memcpy(stack_buf + off, ptrs[i], static_cast<size_t>(lens[i]));
        off += static_cast<size_t>(lens[i]);
      }
    }
    return send_all(stack_buf, static_cast<uint64_t>(off), err);
  }
  if (!send_all(&hdr, sizeof(hdr), err)) return false;
  for (int i = 0; i < count; ++i) {
    if (lens[i] > 0 && !send_all(ptrs[i], lens[i], err)) return false;
  }
  return true;
}

bool M5RemoteAuxLink::tcp_send_frame(M5RaMsgType type, const void* payload, uint64_t nbytes, std::string* err) {
  const void* ptrs[1] = {payload};
  const uint64_t lens[1] = {nbytes};
  return tcp_send_frame_iov(type, ptrs, lens, nbytes > 0 ? 1 : 0, err);
}

bool M5RemoteAuxLink::tcp_recv_header(M5RaFrameHdr* out_hdr, std::string* err) {
  M5RaFrameHdr hdr{};
  if (!recv_all(&hdr, sizeof(hdr), err)) return false;
  if (hdr.magic != kM5RaMagic) {
    if (err) *err = "M5RA frame magic mismatch";
    return false;
  }
  *out_hdr = hdr;
  return true;
}

bool M5RemoteAuxLink::tcp_recv_payload(void* dst, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  return recv_all(dst, nbytes, err);
}

bool M5RemoteAuxLink::tcp_recv_frame(M5RaMsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err) {
  M5RaFrameHdr hdr{};
  if (!tcp_recv_header(&hdr, err)) return false;
  if (out_type) *out_type = static_cast<M5RaMsgType>(hdr.type);
  if (out_payload) {
    out_payload->resize(static_cast<size_t>(hdr.payload_bytes));
    if (hdr.payload_bytes > 0 && !tcp_recv_payload(out_payload->data(), hdr.payload_bytes, err)) return false;
  } else if (hdr.payload_bytes > 0) {
    std::vector<uint8_t> drain(static_cast<size_t>(hdr.payload_bytes));
    if (!tcp_recv_payload(drain.data(), hdr.payload_bytes, err)) return false;
  }
  return true;
}

bool M5RemoteAuxLink::rdma_send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count,
                                          std::string* err) {
#if !defined(__linux__)
  (void)type;
  (void)ptrs;
  (void)lens;
  (void)count;
  if (err) *err = "M5 RDMA requires Linux";
  return false;
#else
  auto& r = *rdma_;
  const auto& api = M5IbvApi::instance();

  uint64_t total_payload = 0;
  for (int i = 0; i < count; ++i) total_payload += lens[i];
  M5RaFrameHdr hdr{kM5RaMagic, static_cast<uint32_t>(type), total_payload};

  int seg = 0;
  uint64_t seg_off = 0;
  const int n_segs = count + 1;
  auto cur_seg_ptr = [&](int s) -> const uint8_t* {
    return (s == 0) ? reinterpret_cast<const uint8_t*>(&hdr) : static_cast<const uint8_t*>(ptrs[s - 1]);
  };
  auto cur_seg_len = [&](int s) -> uint64_t {
    return (s == 0) ? sizeof(hdr) : lens[s - 1];
  };

  const int fd = static_cast<int>(sock_.load(std::memory_order_acquire));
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
    if (aborted_.load(std::memory_order_relaxed) && aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "M5 RDMA send interrupted";
      return false;
    }
    while (seg < n_segs && seg_off >= cur_seg_len(seg)) {
      ++seg;
      seg_off = 0;
    }
    if (seg >= n_segs) break;

    const uint32_t slot = r.tx_seq;
    if (!m5_rdma_wait_tx_slot(api, r, fd, aborted_, slot, rem_timeout_ms(), err)) return false;

    uint8_t* dst = r.tx_buf + static_cast<size_t>(slot) * kM5RdmaSlotBytes;
    uint32_t filled = 0u;
    while (seg < n_segs && filled < kM5RdmaSlotBytes) {
      const uint64_t slen = cur_seg_len(seg);
      if (seg_off >= slen) {
        ++seg;
        seg_off = 0;
        continue;
      }
      const uint64_t avail = slen - seg_off;
      const uint32_t room = kM5RdmaSlotBytes - filled;
      const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(avail, room));
      std::memcpy(dst + filled, cur_seg_ptr(seg) + seg_off, take);
      filled += take;
      seg_off += take;
    }
    if (filled > 0u) {
      if (!m5_rdma_post_data_slot(api, r, slot, filled, err)) return false;
    }
  }
  return true;
#endif
}

bool M5RemoteAuxLink::rdma_recv_bytes(void* dst, uint64_t nbytes, int timeout_ms, std::string* err) {
#if !defined(__linux__)
  (void)dst;
  (void)nbytes;
  (void)timeout_ms;
  if (err) *err = "M5 RDMA requires Linux";
  return false;
#else
  if (nbytes == 0) return true;
  auto& r = *rdma_;
  const auto& api = M5IbvApi::instance();
  const int fd = static_cast<int>(sock_.load(std::memory_order_acquire));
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
    if (aborted_.load(std::memory_order_relaxed) && aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "M5 RDMA recv interrupted";
      return false;
    }
    if (!r.rx_has_cur) {
      if (r.rx_q_count == 0u) {
        const auto t0 = std::chrono::steady_clock::now();
        int iter = 0;
        bool idle_yield = false;
        while (r.rx_q_count == 0u) {
          if (aborted_.load(std::memory_order_relaxed) && aborted_.load(std::memory_order_acquire)) {
            if (err) *err = "M5 RDMA recv interrupted";
            return false;
          }
          if (m5_rdma_poll_recv_cq_once(api, r, err) < 0) return false;
          if (r.sq_inflight > 0) {
            if (m5_rdma_poll_send_cq_once(api, r, err) < 0) return false;
          }
          if (r.rx_q_count > 0u) break;
          if (!idle_yield) cpu_pause_hint();
          if (idle_yield || (++iter & 255) == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (total_limit_us >= 0) {
              const auto total_elapsed_us =
                  std::chrono::duration_cast<std::chrono::microseconds>(now - t0_total).count();
              if (total_elapsed_us >= total_limit_us) {
                if (err) *err = "M5 RDMA recv timeout";
                return false;
              }
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count();
            if (elapsed_us >= kM5RdmaBusyPollSpinUs) {
              idle_yield = true;
              if (m5_tcp_peer_closed(fd)) {
                if (err) *err = aborted_.load(std::memory_order_acquire) ? "M5 RDMA recv interrupted" : "M5 RDMA peer disconnected";
                return false;
              }
              ::usleep(50);
            }
          }
        }
      }
      const auto item = r.rx_q[r.rx_q_head];
      r.rx_q_head = (r.rx_q_head + 1u) & (kM5RdmaSlots - 1u);
      --r.rx_q_count;
      r.rx_cur_slot = item.slot;
      r.rx_cur_off = 0u;
      r.rx_cur_len = item.len;
      r.rx_has_cur = true;
    }

    const uint32_t avail = r.rx_cur_len - r.rx_cur_off;
    const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(rem, avail));
    const uint8_t* src = r.rx_buf + static_cast<size_t>(r.rx_cur_slot) * kM5RdmaSlotBytes + r.rx_cur_off;
    std::memcpy(out, src, take);
    out += take;
    rem -= take;
    r.rx_cur_off += take;

    if (r.rx_cur_off == r.rx_cur_len) {
      r.rx_has_cur = false;
      ++r.pending_credits_to_send;
      if (r.pending_credits_to_send >= kM5RdmaCreditFlushThresh) {
        if (!m5_rdma_flush_credits(api, r, fd, aborted_, rem_timeout_ms(), err)) return false;
      }
    }
  }
  return true;
#endif
}

M5RdmaUpgradeStatus M5RemoteAuxLink::try_upgrade_rdma(bool is_server, bool rdma_allowed, std::string* err) {
#if !defined(__linux__)
  if (!is_connected()) {
    if (err) *err = "try_upgrade_rdma() called on disconnected link";
    return M5RdmaUpgradeStatus::Fatal;
  }
  const int saved_tmo = io_timeout_ms();
  const int hs_tmo = (saved_tmo > 0) ? std::min(saved_tmo, 10000) : 10000;
  set_io_timeout_ms(hs_tmo);
  struct TmoGuard {
    M5RemoteAuxLink* self;
    int tmo;
    ~TmoGuard() { self->set_io_timeout_ms(tmo); }
  } tmo_guard{this, saved_tmo};

  // Exchange decline handshake on non-Linux hosts so cross-platform peers fall back cleanly to TCP.
  M5RaRdmaHandshakeMsg local_hs{};
  local_hs.magic = kM5RaRdmaHandshakeMagic;
  local_hs.status = 1u;
  M5RaMsgType mt{};
  std::vector<uint8_t> pay;
  std::string xerr;
  M5RaRdmaHandshakeMsg peer_hs{};
  auto recv_and_validate_hs = [&]() -> bool {
    if (!tcp_recv_frame(&mt, &pay, &xerr) || mt != M5RaMsgType::RdmaHandshake ||
        pay.size() != sizeof(M5RaRdmaHandshakeMsg)) {
      if (xerr.empty()) xerr = "invalid peer RdmaHandshake frame";
      return false;
    }
    std::memcpy(&peer_hs, pay.data(), sizeof(peer_hs));
    if (peer_hs.magic != kM5RaRdmaHandshakeMagic) {
      xerr = "invalid peer RdmaHandshake magic";
      return false;
    }
    return true;
  };
  const bool ok =
      is_server
          // Validate peer frame & magic BEFORE replying so a corrupt peer gets EOF (Fatal) and reconnects cleanly.
          ? (recv_and_validate_hs() &&
             tcp_send_frame(M5RaMsgType::RdmaHandshake, &local_hs, sizeof(local_hs), &xerr))
          : (tcp_send_frame(M5RaMsgType::RdmaHandshake, &local_hs, sizeof(local_hs), &xerr) &&
             recv_and_validate_hs());
  (void)rdma_allowed;
  if (!ok) {
    teardown_rdma();
    close_client();
    if (err) *err = xerr.empty() ? "invalid peer RdmaHandshake frame" : ("handshake TCP error: " + xerr);
    return M5RdmaUpgradeStatus::Fatal;
  }
  if (err) *err = "RDMA requires Linux";
  return M5RdmaUpgradeStatus::NegotiatedTcp;
#else
  const int fd = static_cast<int>(sock_.load(std::memory_order_acquire));
  if (fd < 0) {
    if (err) *err = "try_upgrade_rdma() called on disconnected link";
    return M5RdmaUpgradeStatus::Fatal;
  }
  if (is_rdma()) return M5RdmaUpgradeStatus::RdmaActive;

  const int saved_tmo = io_timeout_ms();
  const int hs_tmo = (saved_tmo > 0) ? std::min(saved_tmo, 10000) : 10000;
  set_io_timeout_ms(hs_tmo);
  struct TmoGuard {
    M5RemoteAuxLink* self;
    int tmo;
    ~TmoGuard() { self->set_io_timeout_ms(tmo); }
  } tmo_guard{this, saved_tmo};

  auto exchange_hs = [&](const M5RaRdmaHandshakeMsg& local_msg, M5RaRdmaHandshakeMsg* peer_msg,
                         std::string* xerr) -> bool {
    M5RaMsgType mt{};
    std::vector<uint8_t> pay;
    auto recv_and_validate = [&]() -> bool {
      if (!tcp_recv_frame(&mt, &pay, xerr) || mt != M5RaMsgType::RdmaHandshake ||
          pay.size() != sizeof(M5RaRdmaHandshakeMsg)) {
        if (xerr && xerr->empty()) *xerr = "invalid peer RdmaHandshake frame";
        return false;
      }
      std::memcpy(peer_msg, pay.data(), sizeof(M5RaRdmaHandshakeMsg));
      if (peer_msg->magic != kM5RaRdmaHandshakeMagic) {
        if (xerr) *xerr = "invalid peer RdmaHandshake magic";
        return false;
      }
      return true;
    };
    if (is_server) {
      // Validate peer frame & magic BEFORE transmitting server response so a corrupt peer
      // never receives a valid NegotiatedTcp/RdmaActive reply before the server closes the socket.
      if (!recv_and_validate()) return false;
      if (!tcp_send_frame(M5RaMsgType::RdmaHandshake, &local_msg, sizeof(local_msg), xerr)) return false;
    } else {
      if (!tcp_send_frame(M5RaMsgType::RdmaHandshake, &local_msg, sizeof(local_msg), xerr)) return false;
      if (!recv_and_validate()) return false;
    }
    return true;
  };

  auto negotiated_tcp = [&](const std::string& reason) -> M5RdmaUpgradeStatus {
    teardown_rdma();
    if (err) *err = reason;
    std::fprintf(stderr, "[m5-remote-aux] RDMA unavailable (%s); using TCP transport\n", reason.c_str());
    std::fflush(stderr);
    return M5RdmaUpgradeStatus::NegotiatedTcp;
  };

  auto fatal_hs = [&](const std::string& reason) -> M5RdmaUpgradeStatus {
    teardown_rdma();
    close_client();
    if (err) *err = reason;
    std::fprintf(stderr, "[m5-remote-aux] RDMA handshake fatal (%s); closing tainted TCP connection\n", reason.c_str());
    std::fflush(stderr);
    return M5RdmaUpgradeStatus::Fatal;
  };

  const bool env_enabled = rdma_allowed && m5_ra_rdma_enabled_env();
  M5RaRdmaHandshakeMsg local_hs{};
  local_hs.magic = kM5RaRdmaHandshakeMagic;
  local_hs.status = 1u;
  std::string local_reason;

  const auto& api = M5IbvApi::instance();
  if (!env_enabled) {
    local_reason = rdma_allowed ? "disabled (VX_M5_RDMA=0)" : "disabled by caller";
  } else if (!api.loaded) {
    local_reason = api.load_err.empty() ? "libibverbs.so.1 unavailable" : api.load_err;
  } else {
    M5SelectedRdmaDev sel{};
    if (m5_select_rdma_device_for_socket(api, fd, &sel, &local_reason)) {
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

        const size_t alloc_bytes = static_cast<size_t>(kM5RdmaRingBytes + kM5RdmaTailBytes);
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

        r.send_cq = api.p_create_cq(r.ctx, kM5RdmaCqDepth, nullptr, nullptr, 0);
        r.recv_cq = api.p_create_cq(r.ctx, kM5RdmaCqDepth, nullptr, nullptr, 0);
        if (!r.send_cq || !r.recv_cq) {
          local_reason = "ibv_create_cq failed";
          return false;
        }

        const uint32_t try_inline[3] = {256u, 64u, 0u};
        for (uint32_t inl : try_inline) {
          struct ibv_qp_init_attr qinit{};
          qinit.send_cq = r.send_cq;
          qinit.recv_cq = r.recv_cq;
          qinit.qp_type = IBV_QPT_RC;
          qinit.sq_sig_all = 0;
          qinit.cap.max_send_wr = static_cast<uint32_t>(kM5RdmaSendDepth);
          qinit.cap.max_recv_wr = static_cast<uint32_t>(kM5RdmaRecvDepth);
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

        struct ibv_qp_attr attr{};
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

        for (int i = 0; i < kM5RdmaRecvDepth; ++i) {
          if (!m5_rdma_post_one_recv(r, kM5WrIdRecvBase + static_cast<uint64_t>(i), &local_reason)) {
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
        local_hs.buf_bytes = kM5RdmaRingBytes;
        std::memcpy(local_hs.gid, sel.gid.raw, 16);
      } else {
        teardown_rdma();
      }
    }
  }

  // Phase 1: Exchange QP/GID/MR metadata over TCP control socket
  M5RaRdmaHandshakeMsg peer_hs{};
  std::string xerr;
  if (!exchange_hs(local_hs, &peer_hs, &xerr)) {
    return fatal_hs("handshake phase1 TCP error: " + xerr);
  }
  if (peer_hs.magic != kM5RaRdmaHandshakeMagic) {
    return fatal_hs("handshake phase1 invalid peer magic");
  }
  if (local_hs.status != 0u) {
    return negotiated_tcp(local_reason.empty() ? "local RDMA init failed" : local_reason);
  }
  if (peer_hs.status != 0u || peer_hs.buf_bytes != kM5RdmaRingBytes) {
    return negotiated_tcp("peer declined RDMA or buffer mismatch");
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
    struct ibv_qp_attr attr{};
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
    struct ibv_qp_attr attr{};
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

  M5RaRdmaHandshakeMsg local_p2{};
  local_p2.magic = kM5RaRdmaHandshakeMagic;
  local_p2.status = rts_ok ? 0u : 2u;
  M5RaRdmaHandshakeMsg peer_p2{};
  if (!exchange_hs(local_p2, &peer_p2, &xerr)) {
    return fatal_hs("handshake phase2 TCP error: " + xerr);
  }
  if (peer_p2.magic != kM5RaRdmaHandshakeMagic) {
    return fatal_hs("handshake phase2 invalid peer magic");
  }
  if (!rts_ok) {
    return negotiated_tcp(local_reason);
  }
  if (peer_p2.status != 0u) {
    return negotiated_tcp("peer QP transition to RTS failed");
  }

  // Phase 3: 16-byte wire connectivity probe (300 ms bounded) + TCP commit
  const auto probe_t0 = std::chrono::steady_clock::now();
  bool probe_ok = true;
  std::string probe_err;
  const uint32_t probe_tx[4] = {kM5ProbeMagic, 1u, 2u, 3u};
  uint32_t probe_rx[4] = {};

  if (!is_server) {
    const uint32_t slot = r.tx_seq;
    if (!m5_rdma_wait_tx_slot(api, r, fd, aborted_, slot, 300, &probe_err)) {
      probe_ok = false;
    } else {
      std::memcpy(r.tx_buf + static_cast<size_t>(slot) * kM5RdmaSlotBytes, probe_tx, sizeof(probe_tx));
      if (!m5_rdma_post_data_slot(api, r, slot, static_cast<uint32_t>(sizeof(probe_tx)), &probe_err) ||
          !rdma_recv_bytes(probe_rx, sizeof(probe_rx), 300, &probe_err) ||
          std::memcmp(probe_rx, probe_tx, sizeof(probe_tx)) != 0 ||
          !m5_rdma_wait_sq_room(api, r, fd, aborted_, 0, 300, &probe_err)) {
        if (probe_err.empty()) probe_err = "RDMA probe payload mismatch";
        probe_ok = false;
      }
    }
  } else {
    if (!rdma_recv_bytes(probe_rx, sizeof(probe_rx), 300, &probe_err) ||
        std::memcmp(probe_rx, probe_tx, sizeof(probe_tx)) != 0) {
      if (probe_err.empty()) probe_err = "RDMA probe payload mismatch";
      probe_ok = false;
    } else {
      const uint32_t slot = r.tx_seq;
      if (!m5_rdma_wait_tx_slot(api, r, fd, aborted_, slot, 300, &probe_err)) {
        probe_ok = false;
      } else {
        std::memcpy(r.tx_buf + static_cast<size_t>(slot) * kM5RdmaSlotBytes, probe_rx, sizeof(probe_rx));
        if (!m5_rdma_post_data_slot(api, r, slot, static_cast<uint32_t>(sizeof(probe_rx)), &probe_err) ||
            !m5_rdma_wait_sq_room(api, r, fd, aborted_, 0, 300, &probe_err)) {
          probe_ok = false;
        }
      }
    }
  }
  const double probe_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - probe_t0).count();

  M5RaRdmaHandshakeMsg local_p3{};
  local_p3.magic = kM5RaRdmaHandshakeMagic;
  local_p3.status = probe_ok ? 0u : 3u;
  M5RaRdmaHandshakeMsg peer_p3{};
  if (!exchange_hs(local_p3, &peer_p3, &xerr)) {
    return fatal_hs("handshake phase3 TCP error: " + xerr);
  }
  if (peer_p3.magic != kM5RaRdmaHandshakeMagic) {
    return fatal_hs("handshake phase3 invalid peer magic");
  }
  if (!probe_ok) {
    return negotiated_tcp("RoCEv2 probe failed: " + probe_err);
  }
  if (peer_p3.status != 0u) {
    return negotiated_tcp("peer RoCEv2 probe failed");
  }

  r.active = true;
  r.detail = "RoCEv2 RDMA (" + r.dev_name + ":" + std::to_string(static_cast<unsigned>(r.local_port)) +
             " gid=" + std::to_string(r.local_gid_idx) +
             " mtu=" + std::to_string(m5_ibv_mtu_to_bytes(r.active_mtu)) +
             " inline=" + std::to_string(r.max_inline_bytes) + "B)";
  if (err) *err = r.detail;
  std::fprintf(stderr, "[m5-remote-aux] %s active (probe=%.1f us)\n", r.detail.c_str(), probe_us);
  std::fflush(stderr);
  return M5RdmaUpgradeStatus::RdmaActive;
#endif
}

bool M5RemoteAuxLink::send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count,
                                     std::string* err) {
  if (is_rdma()) return rdma_send_frame_iov(type, ptrs, lens, count, err);
  return tcp_send_frame_iov(type, ptrs, lens, count, err);
}

bool M5RemoteAuxLink::send_frame(M5RaMsgType type, const void* payload, uint64_t nbytes, std::string* err) {
  const void* ptrs[1] = {payload};
  const uint64_t lens[1] = {nbytes};
  return send_frame_iov(type, ptrs, lens, nbytes > 0 ? 1 : 0, err);
}

bool M5RemoteAuxLink::recv_header(M5RaFrameHdr* out_hdr, std::string* err) {
  if (is_rdma()) {
    M5RaFrameHdr hdr{};
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    if (!rdma_recv_bytes(&hdr, sizeof(hdr), tmo, err)) return false;
    if (hdr.magic != kM5RaMagic) {
      if (err) *err = "M5RA RDMA frame magic mismatch";
      return false;
    }
    *out_hdr = hdr;
    return true;
  }
  return tcp_recv_header(out_hdr, err);
}

bool M5RemoteAuxLink::recv_payload(void* dst, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  if (is_rdma()) {
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    return rdma_recv_bytes(dst, nbytes, tmo, err);
  }
  return tcp_recv_payload(dst, nbytes, err);
}

bool M5RemoteAuxLink::recv_frame(M5RaMsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err) {
  M5RaFrameHdr hdr{};
  if (!recv_header(&hdr, err)) return false;
  if (out_type) *out_type = static_cast<M5RaMsgType>(hdr.type);
  if (out_payload) {
    out_payload->resize(static_cast<size_t>(hdr.payload_bytes));
    if (hdr.payload_bytes > 0 && !recv_payload(out_payload->data(), hdr.payload_bytes, err)) return false;
  } else if (hdr.payload_bytes > 0) {
    std::vector<uint8_t> drain(static_cast<size_t>(hdr.payload_bytes));
    if (!recv_payload(drain.data(), hdr.payload_bytes, err)) return false;
  }
  return true;
}

// ---- M5RemoteAuxClient (Persistent Low-Latency Async I/O Thread) ----

struct M5RemoteAuxClient::Impl {
  M5RemoteAuxLink link;
  M5RaHelloAck caps{};
  M5RaAssignAck assigned{};
  M5RaExecReqHdr req_hdr{};
  M5RemoteAuxStats stats{};
  std::string peer_label;
  std::atomic<bool> ready{false};
  std::atomic<bool> faulted{false};
  mutable std::mutex fault_mu;
  std::string fault_err;
  bool force_fp32 = m5_ra_force_fp32_env();
  int rpc_timeout_ms = m5_ra_timeout_ms_env();
  uint64_t next_seq = 1;

  void mark_faulted(const std::string& msg) {
    link.close();
    ready.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> flk(fault_mu);
      if (fault_err.empty()) {
        fault_err = msg.empty() ? "M5 RemoteAux transport fault" : msg;
      }
    }
    faulted.store(true, std::memory_order_release);
  }

  std::string get_fault_err() const {
    std::lock_guard<std::mutex> flk(fault_mu);
    return fault_err;
  }

  // Persistent spinning/CV I/O thread (0 pthread_create per layer!)
  std::thread io_thread;
  std::mutex mu;
  std::condition_variable cv;
  std::mutex done_mu;
  std::condition_variable done_cv;
  std::atomic<bool> stop{false};
  uint64_t pad_ep0_[7]{};  // cache-line separation without triggering MSVC C4324
  std::atomic<uint64_t> epoch{0};
  uint64_t pad_ep1_[7]{};
  std::atomic<uint64_t> done_ep{0};
  uint64_t pad_ep2_[7]{};
  uint64_t launched_ep = 0;
  int spin_us = 25000;
  bool inflight = false;

  // Per-request state
  const float* req_z_in_f32 = nullptr;
  const uint16_t* req_z_in_f16 = nullptr;
  const M5RaExecGroupDesc* req_groups = nullptr;
  const int32_t* req_rows = nullptr;
  const float* req_w = nullptr;
  void* req_out_buf = nullptr;
  std::vector<uint16_t> tx_z_f16;

  bool resp_is_fp16 = false;
  bool io_ok = true;
  std::string io_err;
  std::vector<uint8_t> rx_tmp;
  double last_send_us = 0.0;
  double last_wait_us = 0.0;
  double last_worker_us = 0.0;

  void start_io_thread() {
    if (io_thread.joinable()) return;
    stop.store(false, std::memory_order_relaxed);
    epoch.store(0, std::memory_order_relaxed);
    done_ep.store(0, std::memory_order_relaxed);
    launched_ep = 0;
    if (const char* e = std::getenv("VX_M5_REMOTE_AUX_SPIN_MS"); e && *e) {
      const int ms = std::atoi(e);
      if (ms >= 0 && ms <= 500) spin_us = ms * 1000;
    }
    io_thread = std::thread([this]() { io_loop(); });
  }

  void stop_io_thread() {
    if (!io_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      stop.store(true, std::memory_order_release);
      epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    link.interrupt();
    cv.notify_one();
    io_thread.join();
    {
      std::lock_guard<std::mutex> dlk(done_mu);
      done_ep.store(launched_ep, std::memory_order_release);
    }
    done_cv.notify_all();
    inflight = false;
  }

  void io_loop() {
    uint64_t my_ep = 0;
    while (true) {
      uint64_t cur = epoch.load(std::memory_order_acquire);
      if (cur == my_ep && !stop.load(std::memory_order_acquire)) {
        if (spin_us > 0) {
          const auto t0 = std::chrono::steady_clock::now();
          int it = 0;
          while ((cur = epoch.load(std::memory_order_acquire)) == my_ep && !stop.load(std::memory_order_acquire)) {
            cpu_pause_hint();
            if ((++it & 255) == 0) {
              if (std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count() >= spin_us) {
                break;
              }
            }
          }
        }
        if (cur == my_ep && !stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&]() {
            return stop.load(std::memory_order_acquire) || epoch.load(std::memory_order_acquire) != my_ep;
          });
          cur = epoch.load(std::memory_order_acquire);
        }
      }
      if (stop.load(std::memory_order_acquire)) return;
      my_ep = cur;

      io_ok = true;
      io_err.clear();
      resp_is_fp16 = false;

      if (faulted.load(std::memory_order_acquire) || !link.is_connected()) {
        io_ok = false;
        const std::string prev = get_fault_err();
        io_err = prev.empty()
                     ? "M5 RemoteAux session is closed/faulted; reconnect and re-ASSIGN required"
                     : ("M5 RemoteAux session faulted (" + prev + "); reconnect and re-ASSIGN required");
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          done_ep.store(my_ep, std::memory_order_release);
        }
        done_cv.notify_one();
        continue;
      }

      const auto send_t0 = std::chrono::steady_clock::now();
      const size_t z_elems = static_cast<size_t>(req_hdr.R) * static_cast<size_t>(req_hdr.d_lat);
      const bool pre_f16 = ((req_hdr.flags & kM5RaFlagInputFp16) != 0u) && (req_z_in_f16 != nullptr);
      const bool use_in_f16 = pre_f16 ||
                              (((req_hdr.flags & kM5RaFlagInputFp16) != 0u) &&
                               m5_ra_fp32_safe_for_fp16(req_z_in_f32, z_elems));
      M5RaExecReqHdr wire_hdr = req_hdr;
      const void* z_ptr = req_z_in_f32;
      uint64_t z_bytes = static_cast<uint64_t>(z_elems) * sizeof(float);
      if (pre_f16) {
        z_ptr = req_z_in_f16;
        z_bytes = static_cast<uint64_t>(z_elems) * sizeof(uint16_t);
      } else if (use_in_f16) {
        tx_z_f16.resize(z_elems);
        m5_ra_f32_to_f16(req_z_in_f32, tx_z_f16.data(), z_elems);
        z_ptr = tx_z_f16.data();
        z_bytes = static_cast<uint64_t>(z_elems) * sizeof(uint16_t);
      } else {
        wire_hdr.flags &= ~kM5RaFlagInputFp16;
      }

      const uint64_t g_bytes = static_cast<uint64_t>(wire_hdr.n_groups) * sizeof(M5RaExecGroupDesc);
      const uint64_t r_bytes = static_cast<uint64_t>(wire_hdr.total_cells) * sizeof(int32_t);
      const uint64_t w_bytes = static_cast<uint64_t>(wire_hdr.total_cells) * sizeof(float);
      const void* ptrs[5] = {&wire_hdr, z_ptr, req_groups, req_rows, req_w};
      const uint64_t lens[5] = {sizeof(wire_hdr), z_bytes, g_bytes, r_bytes, w_bytes};

      const int tmo = rpc_timeout_ms;
      const auto rpc_t0 = std::chrono::steady_clock::now();
      auto rem_tmo_ms = [&]() -> int {
        if (tmo < 0) return -1;
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - rpc_t0)
                            .count();
        return static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(tmo) - el));
      };

      last_worker_us = 0.0;
      auto validate_resp_hdr = [&](const M5RaExecRespHdr& rhdr, uint64_t data_bytes, bool* out_f16) -> bool {
        if (rhdr.seq != wire_hdr.seq) {
          io_err = "M5 RemoteAux ExecResp sequence mismatch (expected " + std::to_string(wire_hdr.seq) +
                   ", got " + std::to_string(rhdr.seq) + ")";
          return false;
        }
        if (rhdr.R != wire_hdr.R || rhdr.d_lat != wire_hdr.d_lat) {
          io_err = "M5 RemoteAux ExecResp shape mismatch";
          return false;
        }
        if (rhdr.status != 0) {
          io_err = "M5 RemoteAux worker returned ExecResp error status " + std::to_string(rhdr.status);
          return false;
        }
        const bool is_f16 = (rhdr.flags & kM5RaFlagWantOutFp16) != 0u;
        const uint64_t expect_b = static_cast<uint64_t>(z_elems) * (is_f16 ? sizeof(uint16_t) : sizeof(float));
        if (data_bytes != expect_b) {
          io_err = "M5 RemoteAux ExecResp payload size mismatch";
          return false;
        }
        uint32_t wus = 0u;
        if (m5_ra_unpack_worker_us(rhdr.flags, &wus)) {
          last_worker_us = static_cast<double>(wus);
          stats.total_worker_ms += last_worker_us * 1e-3;
        }
        *out_f16 = is_f16;
        return true;
      };

      link.set_io_timeout_ms(tmo);
      if (!link.send_frame_iov(M5RaMsgType::ExecReq, ptrs, lens, 5, &io_err)) {
        io_ok = false;
      } else {
        last_send_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - send_t0).count();
        stats.total_send_ms += last_send_us * 1e-3;
        stats.tx_bytes += sizeof(M5RaFrameHdr) + sizeof(wire_hdr) + z_bytes + g_bytes + r_bytes + w_bytes;
        M5RaFrameHdr fhdr{};
        link.set_io_timeout_ms(rem_tmo_ms());
        if (!link.recv_header(&fhdr, &io_err)) {
          io_ok = false;
        } else if (static_cast<M5RaMsgType>(fhdr.type) != M5RaMsgType::ExecResp ||
                   fhdr.payload_bytes < sizeof(M5RaExecRespHdr)) {
          io_ok = false;
          io_err = "Unexpected ExecResp frame from M5 RemoteAux worker";
        } else {
          M5RaExecRespHdr rhdr{};
          const uint64_t data_bytes = fhdr.payload_bytes - sizeof(M5RaExecRespHdr);
          // Receive header + output payload; coalesce small responses into 1 recv_payload!
          if (fhdr.payload_bytes <= 65536ULL) {
            rx_tmp.resize(static_cast<size_t>(fhdr.payload_bytes));
            link.set_io_timeout_ms(rem_tmo_ms());
            if (!link.recv_payload(rx_tmp.data(), fhdr.payload_bytes, &io_err)) {
              io_ok = false;
            } else {
              std::memcpy(&rhdr, rx_tmp.data(), sizeof(rhdr));
              stats.rx_bytes += sizeof(M5RaFrameHdr) + fhdr.payload_bytes;
              bool is_f16 = false;
              if (!validate_resp_hdr(rhdr, data_bytes, &is_f16)) {
                io_ok = false;
              } else {
                if (data_bytes > 0 && req_out_buf) {
                  std::memcpy(req_out_buf, rx_tmp.data() + sizeof(rhdr), static_cast<size_t>(data_bytes));
                }
                resp_is_fp16 = is_f16;
              }
            }
          } else {
            link.set_io_timeout_ms(rem_tmo_ms());
            if (!link.recv_payload(&rhdr, sizeof(rhdr), &io_err)) {
              io_ok = false;
            } else {
              bool is_f16 = false;
              if (!validate_resp_hdr(rhdr, data_bytes, &is_f16)) {
                io_ok = false;
              } else {
                link.set_io_timeout_ms(rem_tmo_ms());
                if (data_bytes > 0 && !link.recv_payload(req_out_buf, data_bytes, &io_err)) {
                  io_ok = false;
                } else {
                  stats.rx_bytes += sizeof(M5RaFrameHdr) + fhdr.payload_bytes;
                  resp_is_fp16 = is_f16;
                }
              }
            }
          }
        }
      }
      if (!io_ok) {
        // Tear down the TCP socket immediately on any timeout/transport/framing/protocol failure so a
        // delayed or misaligned response from this request can NEVER contaminate a subsequent EXEC call.
        mark_faulted(io_err);
      }
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        done_ep.store(my_ep, std::memory_order_release);
      }
      done_cv.notify_one();
    }
  }
};

M5RemoteAuxClient::M5RemoteAuxClient() : impl_(std::make_unique<Impl>()) {}
M5RemoteAuxClient::~M5RemoteAuxClient() { shutdown(); }

void M5RemoteAuxClient::shutdown() {
  if (!impl_) return;
  impl_->stop_io_thread();
  impl_->link.close();
  impl_->ready.store(false, std::memory_order_release);
  impl_->faulted.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> flk(impl_->fault_mu);
    impl_->fault_err.clear();
  }
}

void M5RemoteAuxClient::set_rpc_timeout_ms(int timeout_ms) {
  if (!impl_) return;
  impl_->rpc_timeout_ms = timeout_ms;
  impl_->link.set_io_timeout_ms(timeout_ms);
}

int M5RemoteAuxClient::rpc_timeout_ms() const { return impl_ ? impl_->rpc_timeout_ms : 60000; }
bool M5RemoteAuxClient::is_connected() const { return impl_ && impl_->link.is_connected(); }
bool M5RemoteAuxClient::is_ready() const {
  return impl_ && impl_->ready.load(std::memory_order_acquire) &&
         !impl_->faulted.load(std::memory_order_acquire) && impl_->link.is_connected();
}
bool M5RemoteAuxClient::is_faulted() const { return impl_ && impl_->faulted.load(std::memory_order_acquire); }
bool M5RemoteAuxClient::is_rdma() const { return impl_ && impl_->link.is_rdma(); }
bool M5RemoteAuxClient::force_fp32_wire() const { return !impl_ || impl_->force_fp32; }
const char* M5RemoteAuxClient::transport_name() const { return impl_ ? impl_->link.transport_name() : "TCP"; }
std::string M5RemoteAuxClient::transport_detail() const { return impl_ ? impl_->link.transport_detail() : "TCP"; }
double M5RemoteAuxClient::last_rpc_send_us() const { return impl_ ? impl_->last_send_us : 0.0; }
double M5RemoteAuxClient::last_rpc_wait_us() const { return impl_ ? impl_->last_wait_us : 0.0; }
double M5RemoteAuxClient::last_rpc_worker_us() const { return impl_ ? impl_->last_worker_us : 0.0; }
std::string M5RemoteAuxClient::last_error() const { return impl_ ? impl_->get_fault_err() : std::string{}; }
const std::string& M5RemoteAuxClient::peer_label() const { return impl_->peer_label; }
const M5RaHelloAck& M5RemoteAuxClient::caps() const { return impl_->caps; }
const M5RaAssignAck& M5RemoteAuxClient::assigned() const { return impl_->assigned; }
const M5RemoteAuxStats& M5RemoteAuxClient::stats() const { return impl_->stats; }

bool M5RemoteAuxClient::connect_and_hello(const std::string& host, uint16_t port,
                                          int n_layer, int n_moe, int n_expert, int d_lat,
                                          int max_rows, float clamp_c,
                                          M5CheckpointFingerprint checkpoint_fp,
                                          M5RaHelloAck* out_ack, std::string* err) {
  shutdown();
  if (!checkpoint_fp.valid()) {
    if (err) *err = "Invalid zero checkpoint fingerprint for M5 RemoteAux HELLO";
    return false;
  }
  if (!std::isfinite(clamp_c)) {
    if (err) *err = "Non-finite clamp_c for M5 RemoteAux HELLO";
    return false;
  }
  const bool env_want_rdma = m5_ra_rdma_enabled_env();
  auto attempt_connect = [&](bool allow_rdma, bool* out_rdma_fatal) -> bool {
    if (out_rdma_fatal) *out_rdma_fatal = false;
    shutdown();
    impl_->peer_label = host + ":" + std::to_string(port);
    impl_->force_fp32 = m5_ra_force_fp32_env();
    impl_->next_seq = 1;
    const int conn_tmo = (impl_->rpc_timeout_ms > 0) ? std::min(15000, impl_->rpc_timeout_ms) : 15000;
    if (!impl_->link.connect_to(host, port, conn_tmo, err)) return false;
    impl_->link.set_io_timeout_ms(impl_->rpc_timeout_ms);

    const uint32_t req_caps = (allow_rdma ? kM5RaCapRdma : 0u) | kM5RaCapWorkerUs;
    M5RaHelloReq req{kM5RaProtoVer, n_layer, n_moe, n_expert, d_lat, max_rows, clamp_c, req_caps,
                     checkpoint_fp.lo, checkpoint_fp.hi};
    if (!impl_->link.send_frame(M5RaMsgType::Hello, &req, sizeof(req), err)) {
      shutdown();
      return false;
    }
    M5RaMsgType mt{};
    std::vector<uint8_t> pay;
    if (!impl_->link.recv_frame(&mt, &pay, err) || mt != M5RaMsgType::HelloAck ||
        pay.size() != sizeof(M5RaHelloAck)) {
      if (err && err->empty()) *err = "Invalid HelloAck from M5 RemoteAux worker " + impl_->peer_label;
      shutdown();
      return false;
    }
    M5RaHelloAck ack{};
    std::memcpy(&ack, pay.data(), sizeof(ack));
    const M5CheckpointFingerprint wfp{ack.checkpoint_fp_lo, ack.checkpoint_fp_hi};
    if (ack.status != 0 || ack.n_gpus <= 0 || ack.n_gpus > kM5RaMaxGpus) {
      if (err) {
        if (ack.status == -2) {
          *err = "M5 RemoteAux worker " + impl_->peer_label +
                 " rejected Hello: checkpoint fingerprint mismatch (primary=" +
                 format_m5_checkpoint_fingerprint(checkpoint_fp) + ", worker=" +
                 format_m5_checkpoint_fingerprint(wfp) + ")";
        } else if (ack.status == -3) {
          *err = "M5 RemoteAux worker " + impl_->peer_label +
                 " rejected Hello: relu_sqr_clamp mismatch (primary=" + std::to_string(clamp_c) +
                 ", worker=" + std::to_string(ack.clamp_c) + ")";
        } else {
          *err = "M5 RemoteAux worker " + impl_->peer_label + " rejected Hello (status=" + std::to_string(ack.status) +
                 ", n_gpus=" + std::to_string(ack.n_gpus) + ")";
        }
      }
      shutdown();
      return false;
    }
    if (wfp != checkpoint_fp) {
      if (err) {
        *err = "M5 RemoteAux worker " + impl_->peer_label +
               " HelloAck checkpoint fingerprint mismatch (primary=" +
               format_m5_checkpoint_fingerprint(checkpoint_fp) + ", worker=" +
               format_m5_checkpoint_fingerprint(wfp) + ")";
      }
      shutdown();
      return false;
    }
    if (!std::isfinite(ack.clamp_c) || std::fabs(ack.clamp_c - clamp_c) > 1e-6f) {
      if (err) {
        *err = "M5 RemoteAux worker " + impl_->peer_label +
               " HelloAck relu_sqr_clamp mismatch (primary=" + std::to_string(clamp_c) +
               ", worker=" + std::to_string(ack.clamp_c) + ")";
      }
      shutdown();
      return false;
    }
    impl_->caps = ack;
    if (allow_rdma && (ack.reserved0 & kM5RaCapRdma) != 0u) {
      std::string rdma_info;
      const M5RdmaUpgradeStatus ust =
          impl_->link.try_upgrade_rdma(/*is_server=*/false, /*rdma_allowed=*/true, &rdma_info);
      if (ust == M5RdmaUpgradeStatus::Fatal) {
        std::fprintf(stderr,
                     "[m5-remote-aux] RDMA handshake failed on control channel (%s); "
                     "closing tainted socket and reconnecting with TCP-only HELLO\n",
                     rdma_info.c_str());
        std::fflush(stderr);
        if (err) *err = "RDMA handshake failed: " + rdma_info;
        shutdown();
        if (out_rdma_fatal) *out_rdma_fatal = true;
        return false;
      }
    }
    impl_->stats.transport_name = impl_->link.transport_name();
    if (out_ack) *out_ack = ack;
    return true;
  };

  bool rdma_fatal = false;
  if (attempt_connect(env_want_rdma, &rdma_fatal)) return true;
  if (env_want_rdma && rdma_fatal) {
    if (err) err->clear();
    return attempt_connect(/*allow_rdma=*/false, nullptr);
  }
  return false;
}

bool M5RemoteAuxClient::assign_experts(const std::vector<M5RaAssignEntry>& entries, uint64_t expected_bytes,
                                       M5RaAssignAck* out_ack, std::string* err) {
  if (!is_connected()) {
    if (err) *err = "M5RemoteAuxClient not connected";
    return false;
  }
  // Loading 60+ GiB from cold HDD/NFS/SSHFS on a remote worker can take ~15 min on cold page cache; allow >= 1800s for ASSIGN.
  const int prev_tmo = impl_->rpc_timeout_ms;
  impl_->link.set_io_timeout_ms(std::max(prev_tmo, 1800000));

  M5RaAssignHdr ah{static_cast<uint32_t>(entries.size()), 0u, expected_bytes};
  const void* ptrs[2] = {&ah, entries.empty() ? nullptr : entries.data()};
  const uint64_t lens[2] = {sizeof(ah), static_cast<uint64_t>(entries.size()) * sizeof(M5RaAssignEntry)};
  if (!impl_->link.send_frame_iov(M5RaMsgType::Assign, ptrs, lens, entries.empty() ? 1 : 2, err)) {
    impl_->link.set_io_timeout_ms(prev_tmo);
    shutdown();
    return false;
  }
  M5RaMsgType mt{};
  std::vector<uint8_t> pay;
  if (!impl_->link.recv_frame(&mt, &pay, err) || mt != M5RaMsgType::AssignAck ||
      pay.size() != sizeof(M5RaAssignAck)) {
    impl_->link.set_io_timeout_ms(prev_tmo);
    if (err && err->empty()) *err = "Invalid AssignAck from M5 RemoteAux worker " + impl_->peer_label;
    shutdown();
    return false;
  }
  impl_->link.set_io_timeout_ms(prev_tmo);
  M5RaAssignAck ack{};
  std::memcpy(&ack, pay.data(), sizeof(ack));
  if (ack.status != 0) {
    if (err) *err = "M5 RemoteAux worker ASSIGN failed (status=" + std::to_string(ack.status) + ")";
    shutdown();
    return false;
  }
  impl_->assigned = ack;
  impl_->faulted.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> flk(impl_->fault_mu);
    impl_->fault_err.clear();
  }
  impl_->ready.store(true, std::memory_order_release);
  impl_->start_io_thread();
  if (out_ack) *out_ack = ack;
  return true;
}

void M5RemoteAuxClient::dispatch_async(int layer, int R, int d_lat, const float* z_in_f32,
                                       const M5RaExecGroupDesc* groups, int n_groups,
                                       const int32_t* cell_rows, const float* cell_w, int total_cells,
                                       bool exact_mode, bool det_reduce, bool use_pf_f16,
                                       void* out_buf, const uint16_t* z_in_f16) {
  impl_->req_hdr.layer = layer;
  impl_->req_hdr.R = R;
  impl_->req_hdr.n_groups = n_groups;
  impl_->req_hdr.total_cells = total_cells;
  impl_->req_hdr.d_lat = d_lat;
  uint32_t flags = 0u;
  if (!det_reduce && !exact_mode && !impl_->force_fp32) {
    flags |= kM5RaFlagInputFp16 | kM5RaFlagWantOutFp16;
  }
  if (exact_mode) flags |= kM5RaFlagExactMode;
  if (det_reduce) flags |= kM5RaFlagDetReduce;
  if (use_pf_f16 && !det_reduce && !exact_mode) flags |= kM5RaFlagUsePfF16;
  impl_->req_hdr.flags = flags;
  impl_->req_hdr.seq = impl_->next_seq++;
  impl_->req_z_in_f32 = z_in_f32;
  impl_->req_z_in_f16 = z_in_f16;
  impl_->req_groups = groups;
  impl_->req_rows = cell_rows;
  impl_->req_w = cell_w;
  impl_->req_out_buf = out_buf;
  impl_->stats.exec_calls += 1;
  impl_->stats.exec_cells += static_cast<uint64_t>(total_cells);

  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->launched_ep = impl_->epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    impl_->inflight = true;
  }
  impl_->cv.notify_one();
}

void M5RemoteAuxClient::wait_no_throw() noexcept {
  if (!impl_ || !impl_->inflight) return;
  const uint64_t target = impl_->launched_ep;
  int it = 0;
  while (impl_->done_ep.load(std::memory_order_acquire) < target) {
    cpu_pause_hint();
    if (++it > 4000) {
      std::unique_lock<std::mutex> dlk(impl_->done_mu);
      impl_->done_cv.wait(dlk, [&]() { return impl_->done_ep.load(std::memory_order_acquire) >= target; });
      break;
    }
  }
  impl_->inflight = false;
}

bool M5RemoteAuxClient::wait_and_receive(bool* out_is_fp16, std::string* err) {
  if (!impl_) return false;
  if (!impl_->inflight) {
    if (out_is_fp16) *out_is_fp16 = false;
    return true;
  }
  const auto wt0 = std::chrono::steady_clock::now();
  wait_no_throw();
  impl_->last_wait_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wt0).count();
  impl_->stats.total_wait_ms += impl_->last_wait_us * 1e-3;
  if (!impl_->io_ok) {
    if (err) *err = impl_->io_err.empty() ? "M5 RemoteAux RPC failed" : impl_->io_err;
    return false;
  }
  if (out_is_fp16) *out_is_fp16 = impl_->resp_is_fp16;
  return true;
}

#if !defined(VX_M5_HAVE_CUDA_WORKER)
bool run_m5_aux_worker(const M5AuxWorkerConfig& cfg, std::string* err) {
  (void)cfg;
  if (err) *err = "m5-aux-worker requires a CUDA build (built with -DVX_CUDA=OFF)";
  return false;
}
#endif

}  // namespace vx::mistral5
