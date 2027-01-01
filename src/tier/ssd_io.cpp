// S5 SSD queue and rate meter, see ssd_io.h.
#include "tier/ssd_io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <thread>

#include "core/error.h"
#include "platform/platform.h"

#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>

#ifndef IORING_SETUP_COOP_TASKRUN
#define IORING_SETUP_COOP_TASKRUN (1U << 8)
#endif
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif
#ifndef IORING_REGISTER_BUFFERS
#define IORING_REGISTER_BUFFERS 0
#endif
#ifndef IORING_UNREGISTER_BUFFERS
#define IORING_UNREGISTER_BUFFERS 1
#endif
#ifndef IORING_OP_READ_FIXED
#define IORING_OP_READ_FIXED 4
#endif

#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace vx::tier {

// ---- RateMeter -------------------------------------------------------------------------------------------------------
namespace {
constexpr double kShortTau = 1.0, kLongTau = 30.0;   // seconds of busy time
constexpr uint64_t kSampleNs = 50'000'000;          // a rate sample per 50 ms of busy time

std::vector<std::filesystem::path> parse_stripe_env(const char* s) {
  std::vector<std::filesystem::path> out;
  if (!s || !*s) return out;
  std::string cur;
  for (const char* p = s; *p; ++p) {
    const char ch = *p;
#if defined(_WIN32)
    const bool sep = (ch == ',' || ch == ';' || ch == '|');
#else
    const bool sep = (ch == ',' || ch == ';' || ch == '|' || ch == ':');
#endif
    if (sep) {
      if (!cur.empty()) out.emplace_back(cur), cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) out.emplace_back(cur);
  return out;
}

#if defined(__linux__)
// ---- Self-contained runtime dlopen("libcufile.so") GPUDirect Storage (GDS) ABI (zero link dependency) ----------------
struct GdsError {
  int err;
  int cu_err;
};

struct GdsDescr {
  int type;  // 1 == CU_FILE_HANDLE_TYPE_OPAQUE_FD
  union {
    int fd;
    void* handle;
  } handle;
  const void* fs_ops;
};

using GdsHandle = void*;
using FnCuFileDriverOpen = GdsError (*)();
using FnCuFileDriverClose = GdsError (*)();
using FnCuFileHandleRegister = GdsError (*)(GdsHandle*, GdsDescr*);
using FnCuFileHandleDeregister = void (*)(GdsHandle);
using FnCuFileBufRegister = GdsError (*)(const void*, size_t, int);
using FnCuFileBufDeregister = GdsError (*)(const void*);
using FnCuFileRead = ssize_t (*)(GdsHandle, void*, size_t, off_t, off_t);

struct GdsRuntime {
  void* lib = nullptr;
  FnCuFileDriverOpen driver_open = nullptr;
  FnCuFileDriverClose driver_close = nullptr;
  FnCuFileHandleRegister handle_reg = nullptr;
  FnCuFileHandleDeregister handle_dereg = nullptr;
  FnCuFileBufRegister buf_reg = nullptr;
  FnCuFileBufDeregister buf_dereg = nullptr;
  FnCuFileRead read_fn = nullptr;
  bool ready = false;

  GdsRuntime() {
    lib = ::dlopen("libcufile.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libcufile.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    driver_open = reinterpret_cast<FnCuFileDriverOpen>(::dlsym(lib, "cuFileDriverOpen"));
    driver_close = reinterpret_cast<FnCuFileDriverClose>(::dlsym(lib, "cuFileDriverClose"));
    handle_reg = reinterpret_cast<FnCuFileHandleRegister>(::dlsym(lib, "cuFileHandleRegister"));
    handle_dereg = reinterpret_cast<FnCuFileHandleDeregister>(::dlsym(lib, "cuFileHandleDeregister"));
    buf_reg = reinterpret_cast<FnCuFileBufRegister>(::dlsym(lib, "cuFileBufRegister"));
    buf_dereg = reinterpret_cast<FnCuFileBufDeregister>(::dlsym(lib, "cuFileBufDeregister"));
    read_fn = reinterpret_cast<FnCuFileRead>(::dlsym(lib, "cuFileRead"));
    if (driver_open && driver_close && handle_reg && handle_dereg && buf_reg && buf_dereg && read_fn) {
      const GdsError st = driver_open();
      if (st.err == 0 && st.cu_err == 0) ready = true;
    }
  }
  ~GdsRuntime() {
    if (ready && driver_close) (void)driver_close();
    // Do not dlclose(lib) at process teardown to avoid unloading TLS/atexit hooks inside libcufile.so.
  }
};

GdsRuntime& gds_runtime() {
  static GdsRuntime rt;
  return rt;
}

int parse_odirect_env() {
  const char* e = std::getenv("VX_SSD_ODIRECT");
  if (!e || !*e || std::strcmp(e, "auto") == 0) return 1;  // auto: try O_DIRECT, fallback on EINVAL/EOPNOTSUPP
  if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
  return 2;  // "1" / "force": require O_DIRECT
}

bool parse_fixed_bufs_env() {
  const char* e = std::getenv("VX_URING_FIXED_BUFS");
  return !(e && *e && std::atoi(e) == 0);  // default 1
}

bool parse_gds_env_default() {
  const char* e = std::getenv("VX_GDS");
  if (!e || !*e || std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return false;
  return std::strcmp(e, "1") == 0 || std::strcmp(e, "auto") == 0 || std::strcmp(e, "on") == 0;
}
#elif defined(_WIN32)
// ---- Self-contained Windows 11 KernelBase.dll IoRing dynamic loader (zero SDK/link dependency) -----------------------
struct WinIoRingCreateFlags {
  uint32_t required;
  uint32_t advisory;
};

struct WinIoRingCapabilities {
  uint32_t max_version;
  uint32_t max_sq_size;
  uint32_t max_cq_size;
  uint32_t feature_flags;
};

struct WinIoRingHandleRef {
  uint32_t kind;  // 0 = IORING_REF_RAW
  union {
    HANDLE handle;
    uint32_t index;
  } u;
};

struct WinIoRingBufferRef {
  uint32_t kind;  // 0 = IORING_REF_RAW
  union {
    void* address;
    struct {
      uint32_t index;
      uint32_t offset;
    } reg;
  } u;
};

struct WinIoRingCqe {
  uintptr_t user_data;
  HRESULT result_code;
  uintptr_t information;
};

using HIoRingOpaque = void*;
using FnQueryIoRingCapabilities = HRESULT(WINAPI*)(WinIoRingCapabilities*);
using FnCreateIoRing = HRESULT(WINAPI*)(uint32_t, WinIoRingCreateFlags, uint32_t, uint32_t, HIoRingOpaque*);
using FnBuildIoRingReadFile = HRESULT(WINAPI*)(HIoRingOpaque, WinIoRingHandleRef, WinIoRingBufferRef, uint32_t, uint64_t, uintptr_t, uint32_t);
using FnBuildIoRingCancelRequest = HRESULT(WINAPI*)(HIoRingOpaque, WinIoRingHandleRef, uintptr_t, uintptr_t);
using FnSubmitIoRing = HRESULT(WINAPI*)(HIoRingOpaque, uint32_t, uint32_t, uint32_t*);
using FnPopIoRingCompletion = HRESULT(WINAPI*)(HIoRingOpaque, WinIoRingCqe*);
using FnCloseIoRing = HRESULT(WINAPI*)(HIoRingOpaque);

struct WinIoRingApi {
  FnQueryIoRingCapabilities query_caps = nullptr;
  FnCreateIoRing create_ring = nullptr;
  FnBuildIoRingReadFile build_read = nullptr;
  FnBuildIoRingCancelRequest build_cancel = nullptr;
  FnSubmitIoRing submit = nullptr;
  FnPopIoRingCompletion pop_cqe = nullptr;
  FnCloseIoRing close_ring = nullptr;
  bool available = false;

  WinIoRingApi() {
    HMODULE kb = GetModuleHandleW(L"KernelBase.dll");
    if (!kb) return;
    auto sym = [&](const char* name) -> void* {
      return reinterpret_cast<void*>(GetProcAddress(kb, name));
    };
    query_caps = reinterpret_cast<FnQueryIoRingCapabilities>(sym("QueryIoRingCapabilities"));
    create_ring = reinterpret_cast<FnCreateIoRing>(sym("CreateIoRing"));
    build_read = reinterpret_cast<FnBuildIoRingReadFile>(sym("BuildIoRingReadFile"));
    build_cancel = reinterpret_cast<FnBuildIoRingCancelRequest>(sym("BuildIoRingCancelRequest"));
    submit = reinterpret_cast<FnSubmitIoRing>(sym("SubmitIoRing"));
    pop_cqe = reinterpret_cast<FnPopIoRingCompletion>(sym("PopIoRingCompletion"));
    close_ring = reinterpret_cast<FnCloseIoRing>(sym("CloseIoRing"));
    if (query_caps && create_ring && build_read && submit && pop_cqe && close_ring) {
      WinIoRingCapabilities caps{};
      if (SUCCEEDED(query_caps(&caps)) && caps.max_version >= 1) available = true;
    }
  }
};

const WinIoRingApi& win_ioring_api() {
  static WinIoRingApi api;
  return api;
}

bool parse_win_ioring_env() {
  const char* e = std::getenv("VX_WIN_IORING");
  if (!e || !*e || std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return false;  // default 0 opt-in
  return std::strcmp(e, "1") == 0 || std::strcmp(e, "auto") == 0 || std::strcmp(e, "on") == 0;
}

// 0 = off, 1 = auto (default), 2 = force direct on aligned reads
int parse_win_adaptive_direct_env() {
  const char* e = std::getenv("VX_WIN_ADAPTIVE_DIRECT");
  if (!e || !*e || std::strcmp(e, "auto") == 0) return 1;
  if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
  return 2;
}
#endif
}  // namespace

static uint64_t add_sat_u64(uint64_t a, uint64_t b) {
  const uint64_t kMax = std::numeric_limits<uint64_t>::max();
  return b > kMax - a ? kMax : a + b;
}

void RateMeter::submitted(uint64_t now_ns, int inflight_before) {
  if (inflight_before <= 0 && !busy_) {
    busy_ = true;
    busy_since_ = now_ns;
  }
}

void RateMeter::completed(uint64_t now_ns, uint64_t bytes, double lat_us, int inflight_after) {
  bytes_ = add_sat_u64(bytes_, bytes);
  sample_bytes_ = add_sat_u64(sample_bytes_, bytes);
  if (std::isfinite(lat_us) && lat_us >= 0.0) {
    if (lat_n_ < std::numeric_limits<uint64_t>::max()) ++lat_n_;
    const double delta = lat_us - lat_mean_;
    const double next = lat_mean_ + delta / static_cast<double>(lat_n_);
    if (std::isfinite(next)) lat_mean_ = next;
  }
  if (busy_) {
    const uint64_t d = now_ns >= busy_since_ ? now_ns - busy_since_ : 0;
    busy_ns_ = add_sat_u64(busy_ns_, d);
    sample_busy_ = add_sat_u64(sample_busy_, d);
    if (now_ns > busy_since_) busy_since_ = now_ns;
    if (inflight_after <= 0) busy_ = false;
  }
  if (sample_busy_ >= kSampleNs) {
    const double dt = static_cast<double>(sample_busy_) * 1e-9;
    const double r = static_cast<double>(sample_bytes_) / dt * 1e-9;  // GB/s
    if (std::isfinite(r) && r >= 0.0) {
      const double as = 1.0 - std::exp(-dt / kShortTau), al = 1.0 - std::exp(-dt / kLongTau);
      short_ = short_ > 0 ? short_ + as * (r - short_) : r;
      long_ = long_ > 0 ? long_ + al * (r - long_) : r;
    }
    sample_bytes_ = sample_busy_ = 0;
  }
}

double RateMeter::service_gbs() const {
  if (busy_ns_ < 1'000'000'000ull) return short_ > 0 ? short_ : fallback_;
  return std::min(short_gbs(), long_gbs());
}

double RateMeter::busy_s() const { return static_cast<double>(busy_ns_) * 1e-9; }

double RateMeter::utilisation(uint64_t now_ns) {
  const uint64_t busy = add_sat_u64(busy_ns_, (busy_ && now_ns >= busy_since_ ? now_ns - busy_since_ : 0));
  double u = 0.0;
  if (util_init_ && now_ns > util_wall0_) {
    const double wall = static_cast<double>(now_ns - util_wall0_);
    u = busy >= util_busy0_ ? static_cast<double>(busy - util_busy0_) / wall : 0.0;
  }
  if (!util_init_ || now_ns >= util_wall0_) {
    util_init_ = true;
    util_wall0_ = now_ns;
    util_busy0_ = busy;
  }
  return std::isfinite(u) ? std::clamp(u, 0.0, 1.0) : 0.0;
}

// ---- io_uring + GDS ring (Linux) / IoRing + IOCP ring (Windows) -----------------------------------------------------
#if defined(__linux__)
struct SsdQueue::Ring {
  int fd = -1;
  unsigned *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
  io_uring_sqe* sqes = nullptr;
  unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  void* sq_map = nullptr;
  void* cq_map = nullptr;
  size_t sq_sz = 0, cq_sz = 0, sqe_sz = 0;
  unsigned entries = 0;
  unsigned req_entries = 0;
  unsigned setup_flags = 0;
  pid_t issuer_tid = 0;
  bool allow_fixed = true;
  bool fixed_registered = false;

  struct RegBuf {
    uintptr_t base = 0;
    size_t bytes = 0;
    uint16_t index = 0;
  };
  std::vector<RegBuf> reg_bufs;
  std::vector<std::pair<void*, size_t>> saved_fixed_spec;

  // GDS async worker state (cuFileRead is synchronous per thread; concurrent workers saturate NVMe -> VRAM DMA)
  bool gds_on = false;
  struct GdsJob {
    int slot = -1;
    void* cfh = nullptr;
    void* dev_base = nullptr;
    uint64_t dev_off = 0;
    uint64_t file_off = 0;
    uint32_t len = 0;
  };
  struct GdsDoneItem {
    int slot = -1;
    int64_t res = 0;
  };
  std::mutex gds_mu;
  std::condition_variable gds_cv;
  std::condition_variable gds_done_cv;
  std::deque<GdsJob> gds_q;
  std::deque<GdsDoneItem> gds_done;
  std::vector<std::thread> gds_workers;
  bool gds_stop = false;
  int gds_inflight = 0;

  void unmap_ring() {
    if (fixed_registered && fd >= 0) {
      (void)syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
    }
    fixed_registered = false;
    reg_bufs.clear();
    if (sqes && sqes != MAP_FAILED) munmap(sqes, sqe_sz);
    if (cq_map && cq_map != sq_map && cq_map != MAP_FAILED) munmap(cq_map, cq_sz);
    if (sq_map && sq_map != MAP_FAILED) munmap(sq_map, sq_sz);
    if (fd >= 0) ::close(fd);
    fd = -1;
    sqes = nullptr;
    cqes = nullptr;
    sq_map = cq_map = nullptr;
    sq_tail = sq_mask = sq_array = nullptr;
    cq_head = cq_tail = cq_mask = nullptr;
  }

  bool init_with_mode(unsigned n, bool permit_single_issuer) {
    unmap_ring();
    req_entries = n;
    allow_fixed = parse_fixed_bufs_env();
    const char* em = std::getenv("VX_URING_MODERN");
    const bool modern = !(em && *em && std::atoi(em) == 0);
    const char* esi = std::getenv("VX_URING_SINGLE_ISSUER");
    const bool want_si = permit_single_issuer && esi && *esi && std::atoi(esi) != 0;

    const unsigned candidates[3] = {
        modern && want_si
            ? (IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_DEFER_TASKRUN)
            : (modern ? IORING_SETUP_COOP_TASKRUN : 0u),
        modern ? IORING_SETUP_COOP_TASKRUN : 0u,
        0u,
    };

    io_uring_params p;
    for (int a = 0; a < 3; ++a) {
      if (a > 0 && candidates[a] == candidates[a - 1]) continue;
      std::memset(&p, 0, sizeof p);
      p.flags = candidates[a];
      fd = static_cast<int>(syscall(__NR_io_uring_setup, n, &p));
      if (fd >= 0) {
        setup_flags = candidates[a];
        break;
      }
      if (errno != EINVAL && errno != EPERM && errno != EOPNOTSUPP) break;
    }
    if (fd < 0) return false;

    issuer_tid = static_cast<pid_t>(syscall(SYS_gettid));
    entries = p.sq_entries;
    sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) sq_sz = cq_sz = std::max(sq_sz, cq_sz);
    sq_map = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_map == MAP_FAILED) {
      const int saved_err = errno;
      unmap_ring();
      errno = saved_err;
      return false;
    }
    cq_map = single ? sq_map : mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    if (cq_map == MAP_FAILED) {
      const int saved_err = errno;
      unmap_ring();
      errno = saved_err;
      return false;
    }
    char* sq = static_cast<char*>(sq_map);
    char* cq = static_cast<char*>(cq_map);
    sq_tail = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask = reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    sqe_sz = p.sq_entries * sizeof(io_uring_sqe);
    void* s = mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (s == MAP_FAILED) {
      const int saved_err = errno;
      unmap_ring();
      errno = saved_err;
      return false;
    }
    sqes = static_cast<io_uring_sqe*>(s);
    cq_head = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask = reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);

    if (!saved_fixed_spec.empty()) {
      const auto spec = saved_fixed_spec;
      if (!register_bufs(spec)) {
        fixed_registered = false;
        reg_bufs.clear();
      }
    }
    return true;
  }

  bool init(unsigned n) { return init_with_mode(n, false); }

  bool register_bufs(const std::vector<std::pair<void*, size_t>>& bufs) {
    saved_fixed_spec = bufs;
    if (!allow_fixed || fd < 0 || bufs.empty()) return false;
    if (fixed_registered) {
      (void)syscall(__NR_io_uring_register, fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
      fixed_registered = false;
      reg_bufs.clear();
    }
    // Split any >1 GiB region into <=1 GiB chunks (kernel iovec limit, max 1024 iovecs).
    constexpr size_t kMaxIovChunk = 1ull << 30;
    constexpr size_t kMaxIov = 1024;
    std::vector<iovec> iovs;
    for (const auto& [ptr, sz] : bufs) {
      if (!ptr || sz == 0) continue;
      uint8_t* p = static_cast<uint8_t*>(ptr);
      size_t rem = sz;
      while (rem > 0 && iovs.size() < kMaxIov) {
        const size_t chunk = std::min(rem, kMaxIovChunk);
        iovec v{};
        v.iov_base = p;
        v.iov_len = chunk;
        iovs.push_back(v);
        p += chunk;
        rem -= chunk;
      }
    }
    if (iovs.empty()) return false;
    size_t n_reg = iovs.size();
    long rc = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, iovs.data(), static_cast<unsigned>(n_reg));
    if (rc < 0 && n_reg > 64) {
      // If a multi-GB L1 arena exceeded RLIMIT_MEMLOCK, retry registering just the small bounce prefix (<= 64 buffers).
      size_t prefix = 0;
      while (prefix < n_reg && prefix < 64 && iovs[prefix].iov_len <= (64ull << 20)) ++prefix;
      if (prefix > 0) {
        n_reg = prefix;
        rc = syscall(__NR_io_uring_register, fd, IORING_REGISTER_BUFFERS, iovs.data(), static_cast<unsigned>(n_reg));
      }
    }
    if (rc < 0) return false;
    fixed_registered = true;
    reg_bufs.reserve(n_reg);
    for (size_t i = 0; i < n_reg; ++i) {
      reg_bufs.push_back({reinterpret_cast<uintptr_t>(iovs[i].iov_base), iovs[i].iov_len, static_cast<uint16_t>(i)});
    }
    return true;
  }

  int find_fixed_buf(const void* buf, unsigned len) const noexcept {
    if (!fixed_registered || reg_bufs.empty()) return -1;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(buf);
    const uintptr_t end = addr + static_cast<uintptr_t>(len);
    for (const RegBuf& rb : reg_bufs) {
      if (addr >= rb.base && end <= rb.base + rb.bytes) return static_cast<int>(rb.index);
    }
    return -1;
  }

  void push(int file_fd, void* buf, unsigned len, uint64_t off, uint64_t ud) {
    const unsigned tail = *sq_tail, idx = tail & *sq_mask;
    io_uring_sqe* e = &sqes[idx];
    std::memset(e, 0, sizeof *e);
    const int bi = find_fixed_buf(buf, len);
    if (bi >= 0) {
      e->opcode = IORING_OP_READ_FIXED;
      e->buf_index = static_cast<uint16_t>(bi);
    } else {
      e->opcode = IORING_OP_READ;
    }
    e->fd = file_fd;
    e->addr = reinterpret_cast<uint64_t>(buf);
    e->len = len;
    e->off = off;
    e->user_data = ud;
    sq_array[idx] = idx;
    __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
  }

  void ensure_gds_workers() {
    if (!gds_workers.empty()) return;
    const int nw = 4;
    gds_stop = false;
    for (int i = 0; i < nw; ++i) {
      gds_workers.emplace_back([this] {
        auto& gr = gds_runtime();
        for (;;) {
          GdsJob j;
          {
            std::unique_lock<std::mutex> lk(gds_mu);
            gds_cv.wait(lk, [&] { return gds_stop || !gds_q.empty(); });
            if (gds_stop && gds_q.empty()) return;
            j = gds_q.front();
            gds_q.pop_front();
          }
          ssize_t r = -ENOSYS;
          if (gr.ready && gr.read_fn && j.cfh) {
            r = gr.read_fn(j.cfh, j.dev_base, j.len, static_cast<off_t>(j.file_off), static_cast<off_t>(j.dev_off));
            if (r < 0 && errno != 0 && r == -1) r = -errno;
          }
          {
            std::lock_guard<std::mutex> lk(gds_mu);
            gds_done.push_back({j.slot, static_cast<int64_t>(r)});
            gds_done_cv.notify_one();
          }
        }
      });
    }
  }

  void stop_gds_workers() {
    if (gds_workers.empty()) return;
    {
      std::lock_guard<std::mutex> lk(gds_mu);
      gds_stop = true;
    }
    gds_cv.notify_all();
    for (auto& t : gds_workers)
      if (t.joinable()) t.join();
    gds_workers.clear();
  }

  ~Ring() {
    stop_gds_workers();
    unmap_ring();
  }
};

struct SsdQueue::PreadPool {
  struct Job {
    int slot = -1;
    int fd = -1;
    void* dst = nullptr;
    uint32_t len = 0;
    uint64_t off = 0;
    uint64_t expected = 0;
    bool direct = false;
  };
  struct Done {
    int slot = -1;
    int64_t res = 0;
  };
  std::mutex mu;
  std::condition_variable cv;
  std::condition_variable done_cv;
  std::deque<Job> q;
  std::deque<Done> done;
  std::vector<std::thread> workers;
  bool stop = false;

  void start(int nw) {
    if (!workers.empty()) return;
    stop = false;
    workers.reserve(static_cast<size_t>(nw));
    for (int i = 0; i < nw; ++i) {
      workers.emplace_back([this] {
        for (;;) {
          Job j;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || !q.empty(); });
            if (stop && q.empty()) return;
            j = q.front();
            q.pop_front();
          }
          const uint64_t target = std::min<uint64_t>(j.len, j.expected);
          uint64_t got_b = 0;
          int64_t res = 0;
          while (got_b < target) {
            const ssize_t n = ::pread(j.fd, static_cast<uint8_t*>(j.dst) + got_b,
                                      static_cast<size_t>(j.len - got_b),
                                      static_cast<off_t>(j.off + got_b));
            if (n < 0) {
              if (errno == EINTR) continue;
              res = -static_cast<int64_t>(errno ? errno : EIO);
              break;
            }
            if (n == 0) break;
            got_b += static_cast<uint64_t>(n);
            if (got_b >= target || (j.direct && (got_b % kAlign) != 0)) break;
          }
          if (res == 0) res = static_cast<int64_t>(got_b);
          {
            std::lock_guard<std::mutex> lk(mu);
            done.push_back(Done{j.slot, res});
            done_cv.notify_one();
          }
        }
      });
    }
  }

  void shutdown() {
    if (workers.empty()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
  }

  ~PreadPool() { shutdown(); }
};
#elif defined(_WIN32)
struct SsdQueue::Ring {
  HANDLE iocp = nullptr;
  HIoRingOpaque ioring = nullptr;
  bool ioring_active = false;
  uint32_t ioring_unsubmitted = 0;
  int ioring_inflight = 0;
  int iocp_inflight = 0;
  std::vector<OVERLAPPED> ovs;
  std::vector<HANDLE> slot_fh;
  std::vector<uint8_t> fds_iocp_bound;
  bool buffered = false;
  bool direct_fill = false;
  bool direct_cold = true;
  int adaptive_direct_mode = 1;  // 0 = off, 1 = auto, 2 = force
  uint64_t phys_ram_bytes = 0;
  uint64_t avail_phys_bytes = 0;
  double lat_ewma_us = 0.0;
  bool cold_unbuffered_latched = false;

  bool init(unsigned n) {
    iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (!iocp) return false;
    ovs.resize(n);
    slot_fh.assign(n, nullptr);
    const char* e = std::getenv("VX_WIN_BUFFERED_IO");
    buffered = !(e && *e && std::atoi(e) == 0);
    const char* df = std::getenv("VX_WIN_DIRECT_FILL");
    direct_fill = buffered && df && std::atoi(df) != 0;
    const char* dc = std::getenv("VX_WIN_DIRECT_COLD");
    direct_cold = dc && *dc && std::atoi(dc) != 0;
    adaptive_direct_mode = parse_win_adaptive_direct_env();

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
      phys_ram_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
      avail_phys_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }

    if (parse_win_ioring_env()) {
      const auto& api = win_ioring_api();
      if (api.available) {
        WinIoRingCapabilities caps{};
        if (SUCCEEDED(api.query_caps(&caps))) {
          const uint32_t sq = std::min<uint32_t>(std::max<uint32_t>(64u, n * 2u), std::max<uint32_t>(64u, caps.max_sq_size));
          const uint32_t cq = std::min<uint32_t>(std::max<uint32_t>(128u, n * 4u), std::max<uint32_t>(128u, caps.max_cq_size));
          const uint32_t vers[2] = {caps.max_version >= 2 ? 2u : 1u, 1u};
          WinIoRingCreateFlags fl{0u, 0u};
          for (int k = 0; k < 2 && !ioring; ++k) {
            HIoRingOpaque h = nullptr;
            if (SUCCEEDED(api.create_ring(vers[k], fl, sq, cq, &h)) && h) {
              ioring = h;
              ioring_active = true;
            }
          }
        }
      }
    }
    return true;
  }

  bool bind_handle_iocp(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE || !iocp) return false;
    if (CreateIoCompletionPort(h, iocp, 0, 0)) return true;
    // ERROR_INVALID_PARAMETER occurs if handle was already associated with this IOCP.
    return GetLastError() == ERROR_INVALID_PARAMETER;
  }

  ~Ring() {
    if (ioring) {
      const auto& api = win_ioring_api();
      if (api.close_ring) (void)api.close_ring(ioring);
      ioring = nullptr;
    }
    if (iocp) CloseHandle(iocp);
  }
};
struct SsdQueue::PreadPool {};
#else
struct SsdQueue::Ring {};
struct SsdQueue::PreadPool {};
#endif

// ---- SsdQueue ----------------------------------------------------------------------------------------------------------
void SsdQueue::ensure_pread_pool() {
#if defined(__linux__)
  if (force_sync_ || pread_pool_) return;
  const char* et = std::getenv("VX_PREAD_THREADS");
  const int def_nw = std::clamp(depth_, 1, 6);
  const int nw = (et && *et) ? std::clamp(std::atoi(et), 1, 16) : def_nw;
  auto pool = std::make_unique<PreadPool>();
  pool->start(nw);
  pread_pool_ = std::move(pool);
#endif
}

#if defined(__linux__)
namespace {
int64_t pread_full_linux(int fd, void* dst, size_t len, uint64_t off, uint64_t expected, bool direct) {
  const size_t target = static_cast<size_t>(std::min<uint64_t>(len, expected));
  size_t got = 0;
  while (got < target) {
    const ssize_t n = ::pread(fd, static_cast<uint8_t*>(dst) + got, len - got, static_cast<off_t>(off + got));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -static_cast<int64_t>(errno ? errno : EIO);
    }
    if (n == 0) break;
    got += static_cast<size_t>(n);
    if (got >= target || (direct && (got % kAlign) != 0)) break;
  }
  return static_cast<int64_t>(got);
}
}  // namespace
#endif

SsdQueue::SsdQueue(int depth, bool force_sync) : depth_(std::clamp(depth, 1, 1 << 20)), force_sync_(force_sync) {
  slots_.resize(static_cast<size_t>(depth_));
  for (int i = depth_ - 1; i >= 0; --i) free_slots_.push_back(i);
  stripe_paths_ = parse_stripe_env(std::getenv("VX_TIER_STRIPE_PATHS"));
#if defined(__linux__) || defined(_WIN32)
  if (!force_sync) {
    unsigned n = 1;
    while (static_cast<int>(n) < depth_) n <<= 1;
    auto r = std::make_unique<Ring>();
    if (r->init(n)) {
      ring_ = std::move(r);
#if defined(__linux__)
      if (parse_gds_env_default()) (void)configure_gds(1);
#endif
    } else {
#if defined(__linux__)
      const int init_err = errno;
      ensure_pread_pool();
      const int nw = pread_pool_ ? static_cast<int>(pread_pool_->workers.size()) : 1;
      if (init_err == EPERM || init_err == ENOSYS || init_err == EACCES) {
        std::fprintf(stderr,
                     "tier: io_uring_setup(depth=%u) blocked by kernel/seccomp (errno=%d: %s); falling back to parallel pread pool (%d threads). "
                     "For full io_uring NVMe throughput in containers, pass --security-opt seccomp=unconfined\n",
                     n, init_err, std::strerror(init_err), nw);
      } else {
        std::fprintf(stderr,
                     "tier: io_uring_setup(depth=%u) failed (errno=%d: %s); falling back to parallel pread pool (%d threads)\n",
                     n, init_err, std::strerror(init_err), nw);
      }
#endif
    }
  }
#else
  (void)force_sync;
#endif
}

SsdQueue::~SsdQueue() {
  // Drop any unsubmitted queued reads first so teardown never launches new I/O into unwinding buffers.
  q0_.clear();
  qbg_.clear();
  sync_failed_.clear();
  // in-flight reads write into caller-retained buffers until reaped: drain all completions before closing descriptors
  try {
    std::vector<SsdDone> sink;
    while (inflight_ > 0) poll(sink, true), sink.clear();
  } catch (...) {
  }
#if defined(__linux__)
  if (ring_) ring_->stop_gds_workers();
  if (pread_pool_) pread_pool_->shutdown();
  auto& gr = gds_runtime();
  for (auto& reps : replicas_) {
    for (Replica& rp : reps) {
      if (rp.gds_fh && gr.ready && gr.handle_dereg) gr.handle_dereg(rp.gds_fh);
      if (rp.fd >= 0) ::close(static_cast<int>(rp.fd));
    }
  }
#elif defined(_WIN32)
  if (ring_) {
    for (auto& reps : replicas_) {
      for (Replica& rp : reps) {
        if (rp.fd_direct && rp.fd_direct != -1) CloseHandle(reinterpret_cast<HANDLE>(rp.fd_direct));
        if (rp.fd && rp.fd != -1) CloseHandle(reinterpret_cast<HANDLE>(rp.fd));
      }
    }
  } else {
    for (intptr_t h : fds_) delete reinterpret_cast<platform::DirectFile*>(h);
  }
#else
  for (intptr_t h : fds_) delete reinterpret_cast<platform::DirectFile*>(h);
#endif
}

void SsdQueue::add_stripe_paths(const std::vector<std::filesystem::path>& paths) {
  for (const auto& p : paths) {
    if (!p.empty()) stripe_paths_.push_back(p);
  }
}

size_t SsdQueue::stripe_replicas(int file) const {
  if (file < 0 || static_cast<size_t>(file) >= replicas_.size()) return 0;
  return replicas_[static_cast<size_t>(file)].size();
}

bool SsdQueue::configure_gds(int mode) {
#if defined(__linux__)
  if (!ring_) return false;
  if (mode < 0) {
    ring_->gds_on = false;
    return false;
  }
  if (mode == 0 && !parse_gds_env_default()) return false;
  auto& gr = gds_runtime();
  if (!gr.ready) return false;
  ring_->gds_on = true;
  for (auto& reps : replicas_) {
    for (Replica& rp : reps) {
      if (!rp.gds_fh && rp.fd >= 0 && rp.direct) {
        GdsDescr d{};
        d.type = 1;  // CU_FILE_HANDLE_TYPE_OPAQUE_FD
        d.handle.fd = static_cast<int>(rp.fd);
        d.fs_ops = nullptr;
        GdsHandle cfh = nullptr;
        const GdsError st = gr.handle_reg(&cfh, &d);
        if (st.err == 0 && st.cu_err == 0 && cfh) rp.gds_fh = cfh;
      }
    }
  }
  return true;
#else
  (void)mode;
  return false;
#endif
}

bool SsdQueue::gds_active() const {
#if defined(__linux__)
  return ring_ && ring_->gds_on && gds_runtime().ready;
#else
  return false;
#endif
}

bool SsdQueue::register_gds_buffer(void* dev_base, size_t bytes) {
#if defined(__linux__)
  if (!dev_base || bytes == 0 || !gds_active()) return false;
  auto& gr = gds_runtime();
  const GdsError st = gr.buf_reg(dev_base, bytes, 0);
  return st.err == 0 && st.cu_err == 0;
#else
  (void)dev_base;
  (void)bytes;
  return false;
#endif
}

void SsdQueue::unregister_gds_buffer(void* dev_base) {
#if defined(__linux__)
  if (!dev_base || !gds_runtime().ready) return;
  (void)gds_runtime().buf_dereg(dev_base);
#else
  (void)dev_base;
#endif
}

int64_t SsdQueue::gds_read_sync(int file, uint64_t file_off, void* dev_base, uint64_t dev_off, size_t bytes) {
#if defined(__linux__)
  if (!gds_active() || file < 0 || static_cast<size_t>(file) >= replicas_.size() || !dev_base) return -ENOSYS;
  const int rep_idx = pick_replica(file, true);
  if (rep_idx < 0) return -ENOSYS;
  Replica& rp = replicas_[static_cast<size_t>(file)][static_cast<size_t>(rep_idx)];
  if (!rp.gds_fh) return -ENOSYS;
  ++rp.inflight;
  const uint64_t t0 = platform::now_ns();
  meter_.submitted(t0, inflight_);
  const ssize_t r = gds_runtime().read_fn(rp.gds_fh, dev_base, bytes, static_cast<off_t>(file_off), static_cast<off_t>(dev_off));
  const int64_t res = (r < 0 && r == -1 && errno != 0) ? -static_cast<int64_t>(errno) : static_cast<int64_t>(r);
  --rp.inflight;
  const uint64_t t1 = platform::now_ns();
  meter_.completed(t1, res > 0 ? static_cast<uint64_t>(res) : 0, static_cast<double>(t1 - t0) * 1e-3, inflight_);
  return res;
#else
  (void)file;
  (void)file_off;
  (void)dev_base;
  (void)dev_off;
  (void)bytes;
  return -1;
#endif
}

bool SsdQueue::register_fixed_buffers(const std::vector<std::pair<void*, size_t>>& bufs) {
#if defined(__linux__)
  if (!ring_) return false;
  return ring_->register_bufs(bufs);
#else
  (void)bufs;
  return false;
#endif
}

bool SsdQueue::fixed_buffers_active() const {
#if defined(__linux__)
  return ring_ && ring_->fixed_registered;
#else
  return false;
#endif
}

bool SsdQueue::direct_io(int file) const {
  if (file < 0 || static_cast<size_t>(file) >= direct_ok_.size()) return false;
  return direct_ok_[static_cast<size_t>(file)] != 0;
}

bool SsdQueue::buffered_io() const {
#if defined(_WIN32)
  return ring_ && ring_->buffered;
#elif defined(__linux__)
  return !direct_ok_.empty() && direct_ok_[0] == 0;
#else
  return false;
#endif
}

bool SsdQueue::cold_direct_active() const {
#if defined(_WIN32)
  if (!ring_ || !ring_->buffered) return false;
  if (ring_->adaptive_direct_mode == 2) return true;
  if (ring_->adaptive_direct_mode == 1 && os_standby_l2_bytes_ == 0) {
    const uint64_t ws_bytes = working_set_bytes_ > 0 ? working_set_bytes_ : total_opened_bytes_;
    const uint64_t avail_b = avail_ram_bytes_ > 0 ? avail_ram_bytes_ : ring_->avail_phys_bytes;
    if (ring_->direct_cold && avail_b > 0 && ws_bytes > avail_b + 2'000'000'000ULL) return true;
    if (ring_->phys_ram_bytes > 0 && ws_bytes > ring_->phys_ram_bytes && ring_->cold_unbuffered_latched) return true;
  }
  return false;
#else
  return false;
#endif
}

bool SsdQueue::prefer_aligned_direct() const {
#if defined(_WIN32)
  if (!ring_ || !ring_->buffered) return true;
  return cold_direct_active();
#else
  return true;
#endif
}

int SsdQueue::open(const std::filesystem::path& p) {
  auto resolve_replica_candidates = [&](uint64_t expected_sz) -> std::vector<std::filesystem::path> {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (const auto& sp : stripe_paths_) {
      std::filesystem::path cand = sp;
      if (std::filesystem::is_directory(sp, ec)) cand = sp / p.filename();
      if (!std::filesystem::is_regular_file(cand, ec)) continue;
      if (std::filesystem::file_size(cand, ec) != expected_sz || ec) continue;
      if (std::filesystem::equivalent(p, cand, ec) && !ec) continue;
      bool dup = false;
      for (const auto& ex : out) {
        if (std::filesystem::equivalent(ex, cand, ec) && !ec) { dup = true; break; }
      }
      if (!dup) out.push_back(cand);
    }
    return out;
  };

#if defined(__linux__)
  const int od_mode = parse_odirect_env();
  auto open_one_linux = [&](const std::filesystem::path& fp, bool required, int eff_od_mode, Replica& out_rep) -> uint64_t {
    int fd = -1;
    uint8_t is_dir = 0;
    if (eff_od_mode > 0) {
      fd = ::open(fp.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (fd >= 0) {
        is_dir = 1;
      } else if (eff_od_mode == 1 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0 && required)
          std::fprintf(stderr, "tier: O_DIRECT not supported on %s; falling back to buffered reads\n", fp.string().c_str());
      }
    } else {
      fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd < 0) {
      if (required) fail("tier: cannot open {} for reads (errno {})", fp.string(), errno);
      return 0;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      if (required) fail("tier: cannot stat {}", fp.string());
      return 0;
    }
    out_rep.fd = fd;
    out_rep.direct = is_dir;
    if (ring_ && ring_->gds_on && is_dir && gds_runtime().ready) {
      GdsDescr d{};
      d.type = 1;
      d.handle.fd = fd;
      d.fs_ops = nullptr;
      GdsHandle cfh = nullptr;
      const GdsError ge = gds_runtime().handle_reg(&cfh, &d);
      if (ge.err == 0 && ge.cu_err == 0 && cfh) out_rep.gds_fh = cfh;
    }
    return static_cast<uint64_t>(st.st_size);
  };

  Replica primary{};
  const uint64_t fsz = open_one_linux(p, true, od_mode, primary);
  const int rep_od_mode = primary.direct ? od_mode : 0;
  std::vector<Replica> reps;
  reps.push_back(primary);
  for (const auto& cand : resolve_replica_candidates(fsz)) {
    Replica r{};
    if (open_one_linux(cand, false, rep_od_mode, r) == fsz && r.fd >= 0) reps.push_back(r);
    else {
      auto& gr = gds_runtime();
      if (r.gds_fh && gr.ready && gr.handle_dereg) gr.handle_dereg(r.gds_fh);
      if (r.fd >= 0) ::close(static_cast<int>(r.fd));
    }
  }
  fds_.push_back(primary.fd);
  sizes_.push_back(fsz);
  direct_ok_.push_back(primary.direct);
  replicas_.push_back(std::move(reps));
  total_opened_bytes_ += fsz;
#elif defined(_WIN32)
  if (ring_) {
    auto open_one_win = [&](const std::filesystem::path& fp, bool required, Replica& out_rep) -> uint64_t {
      const DWORD flags = FILE_FLAG_OVERLAPPED | (ring_->buffered ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_NO_BUFFERING);
      HANDLE h = CreateFileW(fp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
      if (h == INVALID_HANDLE_VALUE) {
        if (required) fail("tier: cannot open {} for overlapped I/O (error {})", fp.string(), GetLastError());
        return 0;
      }
      if (!ring_->ioring_active && !ring_->bind_handle_iocp(h)) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        if (required) fail("tier: cannot bind {} to IOCP (error {})", fp.string(), err);
        return 0;
      }
      HANDLE h_dir = nullptr;
      if (ring_->buffered && (ring_->direct_fill || ring_->adaptive_direct_mode > 0)) {
        h_dir = CreateFileW(fp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, nullptr);
        if (h_dir != INVALID_HANDLE_VALUE) {
          if (!ring_->ioring_active && !ring_->bind_handle_iocp(h_dir)) {
            CloseHandle(h_dir);
            h_dir = nullptr;
          }
        } else {
          h_dir = nullptr;
        }
      }
      LARGE_INTEGER sz{};
      if (!GetFileSizeEx(h, &sz)) {
        if (h_dir) CloseHandle(h_dir);
        CloseHandle(h);
        if (required) fail("tier: cannot stat {}", fp.string());
        return 0;
      }
      out_rep.fd = reinterpret_cast<intptr_t>(h);
      out_rep.fd_direct = reinterpret_cast<intptr_t>(h_dir);
      out_rep.direct = (!ring_->buffered || h_dir != nullptr) ? 1 : 0;
      return static_cast<uint64_t>(sz.QuadPart);
    };

    Replica primary{};
    const uint64_t fsz = open_one_win(p, true, primary);
    std::vector<Replica> reps;
    reps.push_back(primary);
    for (const auto& cand : resolve_replica_candidates(fsz)) {
      Replica r{};
      if (open_one_win(cand, false, r) == fsz && r.fd != 0 && r.fd != -1) reps.push_back(r);
      else {
        if (r.fd_direct && r.fd_direct != -1) CloseHandle(reinterpret_cast<HANDLE>(r.fd_direct));
        if (r.fd && r.fd != -1) CloseHandle(reinterpret_cast<HANDLE>(r.fd));
      }
    }
    fds_.push_back(primary.fd);
    sizes_.push_back(fsz);
    direct_ok_.push_back(primary.direct);
    replicas_.push_back(std::move(reps));
    total_opened_bytes_ += fsz;
  } else {
    auto* f = new platform::DirectFile(p);
    fds_.push_back(reinterpret_cast<intptr_t>(f));
    sizes_.push_back(f->size());
    direct_ok_.push_back(1);
    replicas_.push_back({Replica{reinterpret_cast<intptr_t>(f), 0, nullptr, 0, 1}});
    total_opened_bytes_ += f->size();
  }
#else
  auto* f = new platform::DirectFile(p);
  fds_.push_back(reinterpret_cast<intptr_t>(f));
  sizes_.push_back(f->size());
  direct_ok_.push_back(1);
  replicas_.push_back({Replica{reinterpret_cast<intptr_t>(f), 0, nullptr, 0, 1}});
  total_opened_bytes_ += f->size();
#endif
  return static_cast<int>(fds_.size()) - 1;
}

uint64_t SsdQueue::file_size(int file) const { return sizes_.at(static_cast<size_t>(file)); }

int SsdQueue::pick_replica(int file, bool require_gds) {
  auto& reps = replicas_[static_cast<size_t>(file)];
  const size_t n = reps.size();
  if (n == 0) return -1;
  const size_t start = static_cast<size_t>(stripe_rr_++ % n);
  int best = -1;
  int best_inf = std::numeric_limits<int>::max();
  for (size_t k = 0; k < n; ++k) {
    const size_t idx = (start + k) % n;
    if (require_gds && !reps[idx].gds_fh) continue;
    if (best < 0 || reps[idx].inflight < best_inf) {
      best_inf = reps[idx].inflight;
      best = static_cast<int>(idx);
    }
  }
  return best;
}

void SsdQueue::submit(const SsdRead& r) {
  if (r.file < 0 || static_cast<size_t>(r.file) >= fds_.size()) fail("tier: read of unknown file {}", r.file);
#if defined(_WIN32)
  const bool need_align = !(ring_ && ring_->buffered && !(ring_->direct_fill && r.grade > 1));
#elif defined(__linux__)
  const bool need_align = (r.gds_dev_base == nullptr) && (direct_ok_[static_cast<size_t>(r.file)] != 0);
#else
  const bool need_align = true;
#endif
  if (need_align && (r.off % kAlign || r.len % kAlign || reinterpret_cast<uintptr_t>(r.dst) % kAlign))
    fail("tier: unaligned direct read (off {}, len {})", r.off, r.len);
  (r.grade == 0 ? q0_ : qbg_).push_back(r);
}

bool SsdQueue::push_one(const SsdRead& r) {
  if (free_slots_.empty()) return false;
  const int s = free_slots_.back();
  const uint64_t t_sub = platform::now_ns();
  const bool want_gds = (r.gds_dev_base != nullptr);
  int rep_idx = want_gds ? pick_replica(r.file, true) : pick_replica(r.file, false);
  if (rep_idx < 0 && want_gds && r.dst != nullptr) {
    rep_idx = pick_replica(r.file, false);
  }
  if (rep_idx < 0) {
    sync_failed_.push_back(SsdDone{r.tag, -ENOSYS, 0.0});
    return true;
  }
  Replica& rep = replicas_[static_cast<size_t>(r.file)][static_cast<size_t>(rep_idx)];
  uint8_t via_gds = 0;
  uint8_t via_ioring = 0;

#if defined(__linux__)
  if (ring_) {
    // If explicit SINGLE_ISSUER mode was requested and the ring is idle across a thread switch, re-initialize;
    // if re-initialization fails, degrade cleanly to the parallel pread pool instead of touching an unmapped ring.
    if ((ring_->setup_flags & IORING_SETUP_SINGLE_ISSUER) && inflight_ == 0 && to_submit_ == 0) {
      const pid_t cur_tid = static_cast<pid_t>(syscall(SYS_gettid));
      if (cur_tid != ring_->issuer_tid && !ring_->init_with_mode(ring_->req_entries, false)) {
        ring_->stop_gds_workers();
        ring_.reset();
        to_submit_ = 0;
        ensure_pread_pool();
      }
    }
  }
  if (ring_) {
    if (r.gds_dev_base != nullptr && ring_->gds_on && rep.gds_fh && gds_runtime().ready) {
      ring_->ensure_gds_workers();
      {
        std::lock_guard<std::mutex> lk(ring_->gds_mu);
        ring_->gds_q.push_back(Ring::GdsJob{s, rep.gds_fh, r.gds_dev_base, r.gds_dev_off, r.off, r.len});
      }
      ring_->gds_cv.notify_one();
      ++ring_->gds_inflight;
      via_gds = 1;
    } else if (r.gds_dev_base != nullptr && r.dst == nullptr) {
      sync_failed_.push_back(SsdDone{r.tag, -ENOSYS, 0.0});
      return true;
    } else {
      ring_->push(static_cast<int>(rep.fd), r.dst, r.len, r.off, static_cast<uint64_t>(s));
      ++to_submit_;
    }
  } else if (r.gds_dev_base != nullptr && r.dst == nullptr) {
    sync_failed_.push_back(SsdDone{r.tag, -ENOSYS, 0.0});
    return true;
  } else if (pread_pool_) {
    const uint64_t fsz = sizes_[static_cast<size_t>(r.file)];
    const uint64_t exp = fsz > r.off ? std::min<uint64_t>(r.len, fsz - r.off) : 0;
    {
      std::lock_guard<std::mutex> lk(pread_pool_->mu);
      pread_pool_->q.push_back(PreadPool::Job{s, static_cast<int>(rep.fd), r.dst, r.len, r.off, exp, rep.direct != 0});
    }
    pread_pool_->cv.notify_one();
  }
#elif defined(_WIN32)
  if (r.gds_dev_base != nullptr && r.dst == nullptr) {
    sync_failed_.push_back(SsdDone{r.tag, -ENOSYS, 0.0});
    return true;
  }
  if (ring_) {
    const bool aligned = (r.off % kAlign == 0) && (r.len % kAlign == 0) &&
                         (reinterpret_cast<uintptr_t>(r.dst) % kAlign == 0);
    const bool cold_over_ram = cold_direct_active();
    const bool want_direct_handle =
        aligned && rep.fd_direct != 0 &&
        ((ring_->direct_fill && r.grade > 1) || cold_over_ram);
    const HANDLE fh = want_direct_handle ? reinterpret_cast<HANDLE>(rep.fd_direct) : reinterpret_cast<HANDLE>(rep.fd);

    bool queued_ioring = false;
    if (ring_->ioring_active && ring_->ioring) {
      const auto& api = win_ioring_api();
      WinIoRingHandleRef href{};
      href.kind = 0;
      href.u.handle = fh;
      WinIoRingBufferRef bref{};
      bref.kind = 0;
      bref.u.address = r.dst;
      const HRESULT hr = api.build_read(ring_->ioring, href, bref, r.len, r.off, static_cast<uintptr_t>(s + 1), 0u);
      if (SUCCEEDED(hr)) {
        ring_->slot_fh[static_cast<size_t>(s)] = fh;
        ++ring_->ioring_unsubmitted;
        ++ring_->ioring_inflight;
        via_ioring = 1;
        queued_ioring = true;
      } else if (ring_->ioring_inflight == 0 && ring_->ioring_unsubmitted == 0) {
        // Unsupported handle / filesystem for IoRing: bind handles to IOCP and fall back cleanly.
        ring_->ioring_active = false;
        for (auto& fr : replicas_) {
          for (Replica& x : fr) {
            (void)ring_->bind_handle_iocp(reinterpret_cast<HANDLE>(x.fd));
            if (x.fd_direct) (void)ring_->bind_handle_iocp(reinterpret_cast<HANDLE>(x.fd_direct));
          }
        }
      } else {
        return false;  // SQ temporarily full: wait for poll() to submit & drain
      }
    }
    if (!queued_ioring) {
      (void)ring_->bind_handle_iocp(fh);
      OVERLAPPED& ov = ring_->ovs[static_cast<size_t>(s)];
      std::memset(&ov, 0, sizeof ov);
      ov.Offset = static_cast<DWORD>(r.off & 0xffffffffu);
      ov.OffsetHigh = static_cast<DWORD>(r.off >> 32);
      DWORD got_sync = 0;
      ring_->slot_fh[static_cast<size_t>(s)] = fh;
      if (!ReadFile(fh, r.dst, r.len, &got_sync, &ov)) {
        const DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) {
          ring_->slot_fh[static_cast<size_t>(s)] = nullptr;
          sync_failed_.push_back(SsdDone{r.tag, -static_cast<int64_t>(err ? err : ERROR_GEN_FAILURE), 0.0});
          return true;
        }
      }
      ++ring_->iocp_inflight;
    }
  }
#else
  if (r.gds_dev_base != nullptr && r.dst == nullptr) {
    sync_failed_.push_back(SsdDone{r.tag, -ENOSYS, 0.0});
    return true;
  }
#endif
  free_slots_.pop_back();
  Slot& sl = slots_[static_cast<size_t>(s)];
  sl.r = r;
  sl.replica = rep_idx;
  sl.via_gds = via_gds;
  sl.via_ioring = via_ioring;
  sl.used = true;
  sl.t_sub = t_sub;
  ++rep.inflight;
  meter_.submitted(sl.t_sub, inflight_);
  ++inflight_;
  if (r.grade != 0) ++inflight_bg_;
  return true;
}

bool SsdQueue::bg_submit_requires_owner_thread() const noexcept {
#if defined(_WIN32)
  return ring_ != nullptr && !ring_->ioring_active;
#else
  return false;
#endif
}

int SsdQueue::poll(std::vector<SsdDone>& out, bool wait, bool allow_bg_submit) {
  // fill the device queue: demand first; background reads only up to their share while demand is around
  while (!q0_.empty() && push_one(q0_.front())) q0_.pop_front();
  if (allow_bg_submit) {
    const bool demand = !q0_.empty() || inflight_ > inflight_bg_;
    while (!qbg_.empty() && (!demand || inflight_bg_ < bg_cap_) && push_one(qbg_.front())) qbg_.pop_front();
  }
#if defined(VX_S5_DRAIN_FIXTURE)
  if (fixture_hold_.load(std::memory_order_acquire)) return 0;
#endif
  int got = 0;
  if (!sync_failed_.empty()) {
    for (const SsdDone& d : sync_failed_) {
      out.push_back(d);
      ++got;
    }
    sync_failed_.clear();
  }
  (void)wait;
#if defined(__linux__)
  if (ring_) {
    if (inflight_ == 0) return got;
    // Reap any GDS completions first (and wait on GDS if only GDS reads are in flight).
    const int uring_inflight = inflight_ - ring_->gds_inflight;
    if (ring_->gds_inflight > 0) {
      std::deque<Ring::GdsDoneItem> gdone;
      {
        std::unique_lock<std::mutex> lk(ring_->gds_mu);
        if (wait && got == 0 && uring_inflight == 0 && ring_->gds_done.empty()) {
          ring_->gds_done_cv.wait(lk, [&] { return !ring_->gds_done.empty(); });
        }
        gdone.swap(ring_->gds_done);
      }
      if (!gdone.empty()) {
        const uint64_t now = platform::now_ns();
        for (const auto& gi : gdone) {
          Slot& sl = slots_[static_cast<size_t>(gi.slot)];
          SsdDone d{sl.r.tag, gi.res, static_cast<double>(now - sl.t_sub) * 1e-3};
          --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
          --ring_->gds_inflight;
          --inflight_;
          if (sl.r.grade != 0) --inflight_bg_;
          meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
          sl.used = false;
          free_slots_.push_back(gi.slot);
          out.push_back(d);
          ++got;
        }
      }
    }

    if (inflight_ - ring_->gds_inflight > 0 || to_submit_ > 0) {
      for (;;) {
        const unsigned min_complete = (wait && got == 0 && inflight_ > ring_->gds_inflight) ? 1u : 0u;
        const unsigned flags = min_complete ? IORING_ENTER_GETEVENTS : 0u;
        if (to_submit_ || min_complete || (ring_->setup_flags & IORING_SETUP_DEFER_TASKRUN)) {
          const unsigned enter_flags = (ring_->setup_flags & IORING_SETUP_DEFER_TASKRUN) ? IORING_ENTER_GETEVENTS : flags;
          const long rc = syscall(__NR_io_uring_enter, ring_->fd, to_submit_, min_complete, enter_flags, nullptr, 0);
          if (rc < 0) {
            if (errno == EINTR) continue;
            if (errno == EEXIST && (ring_->setup_flags & IORING_SETUP_SINGLE_ISSUER)) {
              // Another thread entered a SINGLE_ISSUER ring while non-idle: tear down the
              // old ring first so no kernel taskrun writes to sl.r.dst concurrently, then
              // rescue pending non-GDS slots via pread and downgrade the ring.
              ring_->unmap_ring();
              const uint64_t now = platform::now_ns();
              for (int s = 0; s < depth_; ++s) {
                Slot& sl = slots_[static_cast<size_t>(s)];
                if (!sl.used || sl.via_gds) continue;
                Replica& rp = replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)];
                const uint64_t fsz = sizes_[static_cast<size_t>(sl.r.file)];
                const uint64_t exp = fsz > sl.r.off ? std::min<uint64_t>(sl.r.len, fsz - sl.r.off) : 0;
                const int64_t n = pread_full_linux(static_cast<int>(rp.fd), sl.r.dst, sl.r.len, sl.r.off, exp, rp.direct != 0);
                SsdDone d{sl.r.tag, n, static_cast<double>(now - sl.t_sub) * 1e-3};
                --rp.inflight;
                --inflight_;
                if (sl.r.grade != 0) --inflight_bg_;
                meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
                sl.used = false;
                free_slots_.push_back(s);
                out.push_back(d);
                ++got;
              }
              to_submit_ = 0;
              if (!ring_->init_with_mode(ring_->req_entries, false)) {
                ring_->stop_gds_workers();
                const uint64_t now2 = platform::now_ns();
                for (const auto& gi : ring_->gds_done) {
                  Slot& sl = slots_[static_cast<size_t>(gi.slot)];
                  if (!sl.used) continue;
                  SsdDone d{sl.r.tag, gi.res, static_cast<double>(now2 - sl.t_sub) * 1e-3};
                  --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
                  --ring_->gds_inflight;
                  --inflight_;
                  if (sl.r.grade != 0) --inflight_bg_;
                  meter_.completed(now2, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
                  sl.used = false;
                  free_slots_.push_back(gi.slot);
                  out.push_back(d);
                  ++got;
                }
                ring_->gds_done.clear();
                for (int s = 0; s < depth_; ++s) {
                  Slot& sl = slots_[static_cast<size_t>(s)];
                  if (!sl.used || !sl.via_gds) continue;
                  SsdDone d{sl.r.tag, -EIO, static_cast<double>(now2 - sl.t_sub) * 1e-3};
                  --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
                  --ring_->gds_inflight;
                  --inflight_;
                  if (sl.r.grade != 0) --inflight_bg_;
                  meter_.completed(now2, 0, d.lat_us, inflight_);
                  sl.used = false;
                  free_slots_.push_back(s);
                  out.push_back(d);
                  ++got;
                }
                ring_.reset();
                ensure_pread_pool();
              }
              return got;
            }
            fail("tier: io_uring_enter failed (errno {})", errno);
          }
          to_submit_ -= std::min<unsigned>(to_submit_, static_cast<unsigned>(rc));
        }
        break;
      }
      unsigned head = *ring_->cq_head;
      const unsigned tail = __atomic_load_n(ring_->cq_tail, __ATOMIC_ACQUIRE);
      const uint64_t now = platform::now_ns();
      for (; head != tail; ++head) {
        const io_uring_cqe& c = ring_->cqes[head & *ring_->cq_mask];
        const int s = static_cast<int>(c.user_data);
        Slot& sl = slots_[static_cast<size_t>(s)];
        Replica& rp = replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)];
        SsdDone d;
        d.tag = sl.r.tag;
        d.res = c.res;
        const uint64_t fsz = sizes_[static_cast<size_t>(sl.r.file)];
        const uint64_t exp = fsz > sl.r.off ? std::min<uint64_t>(sl.r.len, fsz - sl.r.off) : 0;
        const bool direct = rp.direct != 0;
        if (d.res == -EINVAL || d.res == -EOPNOTSUPP || d.res == -ENOSYS || d.res == -EFAULT ||
            d.res == -EINTR || d.res == -EAGAIN) {
          d.res = pread_full_linux(static_cast<int>(rp.fd), sl.r.dst, sl.r.len, sl.r.off, exp, direct);
        } else if (d.res >= 0 && static_cast<uint64_t>(d.res) < exp) {
          const uint64_t got_u = static_cast<uint64_t>(d.res);
          if (!direct || (got_u % kAlign) == 0) {
            const int64_t rem = pread_full_linux(static_cast<int>(rp.fd),
                                                 static_cast<uint8_t*>(sl.r.dst) + got_u,
                                                 sl.r.len - static_cast<size_t>(got_u),
                                                 sl.r.off + got_u,
                                                 exp - got_u,
                                                 direct);
            d.res = (rem >= 0) ? (d.res + rem) : rem;
          } else {
            d.res = pread_full_linux(static_cast<int>(rp.fd), sl.r.dst, sl.r.len, sl.r.off, exp, direct);
          }
        }
        d.lat_us = static_cast<double>(now - sl.t_sub) * 1e-3;
        --rp.inflight;
        --inflight_;
        if (sl.r.grade != 0) --inflight_bg_;
        meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
        sl.used = false;
        free_slots_.push_back(s);
        out.push_back(d);
        ++got;
      }
      __atomic_store_n(ring_->cq_head, head, __ATOMIC_RELEASE);
    }
    return got;
  }
  if (pread_pool_) {
    if (inflight_ == 0) return got;
    std::deque<PreadPool::Done> pdone;
    {
      std::unique_lock<std::mutex> lk(pread_pool_->mu);
      if (wait && got == 0 && inflight_ > 0 && pread_pool_->done.empty()) {
        pread_pool_->done_cv.wait(lk, [&] { return !pread_pool_->done.empty(); });
      }
      pdone.swap(pread_pool_->done);
    }
    if (!pdone.empty()) {
      const uint64_t now = platform::now_ns();
      for (const auto& pi : pdone) {
        Slot& sl = slots_[static_cast<size_t>(pi.slot)];
        Replica& rp = replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)];
        SsdDone d{sl.r.tag, pi.res, static_cast<double>(now - sl.t_sub) * 1e-3};
        --rp.inflight;
        --inflight_;
        if (sl.r.grade != 0) --inflight_bg_;
        meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
        sl.used = false;
        free_slots_.push_back(pi.slot);
        out.push_back(d);
        ++got;
      }
    }
    return got;
  }
#elif defined(_WIN32)
  if (ring_) {
    if (inflight_ == 0) return got;
    auto update_adaptive_lat = [&](double lat_us) {
      ring_->lat_ewma_us = ring_->lat_ewma_us > 0.0 ? 0.85 * ring_->lat_ewma_us + 0.15 * lat_us : lat_us;
      if (ring_->lat_ewma_us > 5000.0) ring_->cold_unbuffered_latched = true;
      else if (ring_->lat_ewma_us < 2000.0) ring_->cold_unbuffered_latched = false;
    };

    if (ring_->ioring && (ring_->ioring_inflight > 0 || ring_->ioring_unsubmitted > 0)) {
      const auto& api = win_ioring_api();
      auto pop_ioring_cqes = [&]() {
        WinIoRingCqe cqe{};
        const uint64_t now_cqe = platform::now_ns();
        while (api.pop_cqe(ring_->ioring, &cqe) == S_OK) {
          if (cqe.user_data == 0 || cqe.user_data > slots_.size()) continue;
          const int s = static_cast<int>(cqe.user_data - 1);
          Slot& sl = slots_[static_cast<size_t>(s)];
          if (!sl.used || !sl.via_ioring) continue;
          SsdDone d;
          d.tag = sl.r.tag;
          d.res = SUCCEEDED(cqe.result_code) ? static_cast<int64_t>(cqe.information)
                                             : -static_cast<int64_t>(static_cast<uint32_t>(cqe.result_code));
          d.lat_us = static_cast<double>(now_cqe - sl.t_sub) * 1e-3;
          update_adaptive_lat(d.lat_us);
          --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
          --ring_->ioring_inflight;
          --inflight_;
          if (sl.r.grade != 0) --inflight_bg_;
          meter_.completed(now_cqe, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
          sl.used = false;
          sl.via_ioring = 0;
          ring_->slot_fh[static_cast<size_t>(s)] = nullptr;
          free_slots_.push_back(s);
          out.push_back(d);
          ++got;
        }
      };

      const uint32_t wait_ops = (wait && got == 0 && ring_->iocp_inflight == 0 && ring_->ioring_inflight > 0) ? 1u : 0u;
      const uint32_t wait_ms = wait_ops ? INFINITE : 0u;
      if (ring_->ioring_unsubmitted > 0 || wait_ops > 0) {
        const uint32_t prev_unsubmitted = ring_->ioring_unsubmitted;
        const int prev_submitted_inflight = std::max(0, ring_->ioring_inflight - static_cast<int>(prev_unsubmitted));
        uint32_t submitted = 0;
        const HRESULT hr = api.submit(ring_->ioring, wait_ops, wait_ms, &submitted);
        ring_->ioring_unsubmitted = 0;
        if (FAILED(hr) && ring_->ioring_inflight > 0) {
          // Terminal IoRing submit error: disable IoRing, reap already-completed CQEs, cancel kernel-live ops,
          // and never recycle slots whose kernel DMA completion could not be verified.
          ring_->ioring_active = false;
          pop_ioring_cqes();
          const bool any_kernel_live = (prev_submitted_inflight > 0) || (submitted > 0);
          if (any_kernel_live && ring_->ioring_inflight > 0) {
            std::vector<HANDLE> cancel_handles;
            bool built_cancel = false;
            for (int s = 0; s < depth_; ++s) {
              Slot& sl = slots_[static_cast<size_t>(s)];
              if (!sl.used || !sl.via_ioring) continue;
              const HANDLE fh = ring_->slot_fh[static_cast<size_t>(s)];
              if (!fh || fh == INVALID_HANDLE_VALUE) continue;
              if (api.build_cancel) {
                WinIoRingHandleRef href{};
                href.kind = 0;
                href.u.handle = fh;
                if (SUCCEEDED(api.build_cancel(ring_->ioring, href, static_cast<uintptr_t>(s + 1), 0u))) {
                  built_cancel = true;
                }
              }
              if (std::find(cancel_handles.begin(), cancel_handles.end(), fh) == cancel_handles.end()) {
                cancel_handles.push_back(fh);
              }
            }
            if (built_cancel) {
              uint32_t ignored = 0;
              (void)api.submit(ring_->ioring, 0u, 0u, &ignored);
            }
            for (HANDLE fh : cancel_handles) (void)CancelIoEx(fh, nullptr);
            for (int tries = 0; tries < 64 && ring_->ioring_inflight > 0; ++tries) {
              pop_ioring_cqes();
              if (ring_->ioring_inflight <= 0) break;
              uint32_t ignored = 0;
              if (FAILED(api.submit(ring_->ioring, 1u, 50u, &ignored))) Sleep(1);
              pop_ioring_cqes();
            }
          }
          const uint64_t now = platform::now_ns();
          for (int s = 0; s < depth_; ++s) {
            Slot& sl = slots_[static_cast<size_t>(s)];
            if (!sl.used || !sl.via_ioring) continue;
            --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
            --ring_->ioring_inflight;
            --inflight_;
            if (sl.r.grade != 0) --inflight_bg_;
            // If kernel DMA may still be active, signal permanent -EBADF so callers latch io_fault and do not reuse buffers.
            const int64_t err_res = any_kernel_live
                                        ? -static_cast<int64_t>(EBADF)
                                        : -static_cast<int64_t>(static_cast<uint32_t>(hr));
            SsdDone d{sl.r.tag, err_res, static_cast<double>(now - sl.t_sub) * 1e-3};
            meter_.completed(now, 0, d.lat_us, inflight_);
            sl.used = false;
            sl.via_ioring = 0;
            ring_->slot_fh[static_cast<size_t>(s)] = nullptr;
            if (!any_kernel_live) free_slots_.push_back(s);  // keep kernel-unretired slots out of free_slots_
            out.push_back(d);
            ++got;
          }
        }
      }
      pop_ioring_cqes();
    }

    if (ring_->iocp_inflight > 0) {
      OVERLAPPED_ENTRY entries[64];
      ULONG removed = 0;
      const DWORD timeout = (wait && got == 0) ? INFINITE : 0;
      if (!GetQueuedCompletionStatusEx(ring_->iocp, entries, static_cast<ULONG>(std::min<size_t>(64, slots_.size())), &removed, timeout, FALSE)) {
        const DWORD err = GetLastError();
        if (err == WAIT_TIMEOUT) return got;
        const uint64_t now = platform::now_ns();
        const int64_t err_res = -static_cast<int64_t>(err ? err : ERROR_GEN_FAILURE);
        for (size_t s = 0; s < slots_.size(); ++s) {
          Slot& sl = slots_[s];
          if (!sl.used || sl.via_ioring) continue;
          const HANDLE fh = ring_->slot_fh[s];
          ring_->slot_fh[s] = nullptr;
          if (fh) {
            CancelIoEx(fh, &ring_->ovs[s]);
            DWORD ignored = 0;
            GetOverlappedResult(fh, &ring_->ovs[s], &ignored, TRUE);
          }
          SsdDone d;
          d.tag = sl.r.tag;
          d.res = err_res;
          d.lat_us = static_cast<double>(now - sl.t_sub) * 1e-3;
          --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
          --ring_->iocp_inflight;
          --inflight_;
          if (sl.r.grade != 0) --inflight_bg_;
          meter_.completed(now, 0, d.lat_us, inflight_);
          sl.used = false;
          free_slots_.push_back(static_cast<int>(s));
          out.push_back(d);
          ++got;
        }
        return got;
      }
      const uint64_t now = platform::now_ns();
      for (ULONG i = 0; i < removed; ++i) {
        const int s = static_cast<int>(entries[i].lpOverlapped - ring_->ovs.data());
        Slot& sl = slots_[static_cast<size_t>(s)];
        SsdDone d;
        d.tag = sl.r.tag;
        DWORD bytes = 0;
        const HANDLE fh = ring_->slot_fh[static_cast<size_t>(s)];
        ring_->slot_fh[static_cast<size_t>(s)] = nullptr;
        if (fh && GetOverlappedResult(fh, &ring_->ovs[static_cast<size_t>(s)], &bytes, FALSE)) {
          d.res = static_cast<int64_t>(bytes);
        } else {
          const DWORD err = GetLastError();
          d.res = -static_cast<int64_t>(err ? err : ERROR_GEN_FAILURE);
        }
        d.lat_us = static_cast<double>(now - sl.t_sub) * 1e-3;
        update_adaptive_lat(d.lat_us);
        --replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)].inflight;
        --ring_->iocp_inflight;
        --inflight_;
        if (sl.r.grade != 0) --inflight_bg_;
        meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
        sl.used = false;
        free_slots_.push_back(s);
        out.push_back(d);
        ++got;
      }
    }
    return got;
  }
#endif
  // synchronous path: run every pushed read now (in submission order)
  for (int s = 0; s < depth_; ++s) {
    Slot& sl = slots_[static_cast<size_t>(s)];
    if (!sl.used) continue;
    Replica& rp = replicas_[static_cast<size_t>(sl.r.file)][static_cast<size_t>(sl.replica)];
    SsdDone d;
    d.tag = sl.r.tag;
#if defined(__linux__)
    const uint64_t fsz = sizes_[static_cast<size_t>(sl.r.file)];
    const uint64_t exp = fsz > sl.r.off ? std::min<uint64_t>(sl.r.len, fsz - sl.r.off) : 0;
    d.res = pread_full_linux(static_cast<int>(rp.fd), sl.r.dst, sl.r.len, sl.r.off, exp, rp.direct != 0);
#else
    const auto* f = reinterpret_cast<const platform::DirectFile*>(rp.fd);
    try {
      d.res = static_cast<int64_t>(f->read(sl.r.off, sl.r.len, sl.r.dst));
    } catch (const std::exception&) {
      d.res = -1;  // deliver a terminal failure; do not unwind a live service thread
    }
#endif
    const uint64_t now = platform::now_ns();
    d.lat_us = static_cast<double>(now - sl.t_sub) * 1e-3;
    --rp.inflight;
    --inflight_;
    if (sl.r.grade != 0) --inflight_bg_;
    meter_.completed(now, d.res > 0 ? static_cast<uint64_t>(d.res) : 0, d.lat_us, inflight_);
    sl.used = false;
    free_slots_.push_back(s);
    out.push_back(d);
    ++got;
  }
  return got;
}

std::string SsdQueue::describe() const {
  size_t total_reps = 0;
  for (const auto& r : replicas_) total_reps += r.size();
#if defined(_WIN32)
  const bool cold_direct_on = cold_direct_active();
  const bool standby_l2_on = ring_ && ring_->buffered && os_standby_l2_bytes_ > 0 && ring_->adaptive_direct_mode == 1 && !cold_direct_on;
  const char* mode_str = !ring_ ? "synchronous direct reads"
                       : ring_->ioring_active
                             ? (ring_->buffered ? (cold_direct_on ? "Win11 IoRing + cold NO_BUFFERING"
                                                   : standby_l2_on ? "Win11 IoRing + FILE_FLAG_RANDOM_ACCESS (OS Standby L2)"
                                                                   : "Win11 IoRing + adaptive direct")
                                                : "Win11 IoRing + NO_BUFFERING")
                             : (ring_->buffered ? (cold_direct_on ? "IOCP + cold NO_BUFFERING"
                                                   : standby_l2_on ? "IOCP + FILE_FLAG_RANDOM_ACCESS (OS Standby L2)"
                                                                   : (ring_->adaptive_direct_mode > 0 ? "IOCP + adaptive direct"
                                                                                                      : "IOCP + FILE_FLAG_RANDOM_ACCESS"))
                                                : "IOCP + FILE_FLAG_NO_BUFFERING");
#elif defined(__linux__)
  std::string mode_buf = "synchronous direct reads";
  if (ring_) {
    mode_buf = (!direct_ok_.empty() && direct_ok_[0] == 0) ? "io_uring + buffered" : "io_uring + O_DIRECT";
    if (ring_->setup_flags & IORING_SETUP_DEFER_TASKRUN) mode_buf += " (DEFER_TASKRUN)";
    else if (ring_->setup_flags & IORING_SETUP_COOP_TASKRUN) mode_buf += " (COOP_TASKRUN)";
    if (ring_->fixed_registered) mode_buf += " + FIXED_BUFS";
    if (ring_->gds_on && gds_runtime().ready) mode_buf += " + GDS";
  } else if (pread_pool_) {
    mode_buf = std::format("parallel pread pool ({} threads, {})", pread_pool_->workers.size(),
                           (!direct_ok_.empty() && direct_ok_[0] == 0) ? "buffered" : "O_DIRECT");
  }
  const char* mode_str = mode_buf.c_str();
#else
  const char* mode_str = "synchronous direct reads";
#endif
  return std::format("SSD queue: {} depth {}, {} file(s) ({} stripe handle(s)), service {:.3f} GB/s (short {:.3f} / long {:.3f}), {} reads {:.2f} GB, busy {:.1f} s",
                     mode_str, depth_, fds_.size(), total_reps, meter_.service_gbs(),
                     meter_.short_gbs(), meter_.long_gbs(), meter_.reads(), static_cast<double>(meter_.bytes()) / 1e9, meter_.busy_s());
}

}  // namespace vx::tier
