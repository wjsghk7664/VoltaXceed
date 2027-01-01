#pragma once
// Asynchronous direct SSD read queue (QD >= 16) with continuous online service-rate measurement.
//  - Linux: modernized io_uring (raw syscalls, SINGLE_ISSUER | COOP_TASKRUN | DEFER_TASKRUN with kernel fallback,
//    optional IORING_REGISTER_BUFFERS + IORING_OP_READ_FIXED) on O_DIRECT descriptors, plus optional runtime
//    dlopen("libcufile.so") GPUDirect Storage (GDS) NVMe -> VRAM DMA (zero link-time dependency).
//  - Windows: dynamic KernelBase.dll Windows 11 IoRing (VX_WIN_IORING=1, clean IOCP fallback on Win10) + IOCP with
//    adaptive cold unbuffered I/O (VX_WIN_ADAPTIVE_DIRECT=auto).
//  - Multi-NVMe striping: VX_TIER_STRIPE_PATHS / s3:stripe dispatches reads least-in-flight / round-robin across
//    replica shard files on multiple NVMe drives.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(VX_S5_DRAIN_FIXTURE)
#include <atomic>
#endif
#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vx::tier {

inline constexpr uint64_t kAlign = 4096;
inline uint64_t align_down(uint64_t v) { return v / kAlign * kAlign; }
inline uint64_t align_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct SsdRead {
  int file = 0;                 // index from SsdQueue::open
  uint64_t off = 0;             // multiple of kAlign (unless buffered / GDS sub-aligned)
  uint32_t len = 0;             // multiple of kAlign (unless buffered / GDS sub-aligned)
  void* dst = nullptr;          // host destination (kAlign-aligned for direct reads)
  uint64_t tag = 0;             // returned with the completion
  uint8_t grade = 0;            // 0 = demand (served first), 1 = prefetch, 2 / 3 = background
  void* gds_dev_base = nullptr; // optional GDS device buffer base (when non-null & gds_active(), DMA -> VRAM)
  uint64_t gds_dev_off = 0;     // byte offset inside gds_dev_base
};

struct SsdDone {
  uint64_t tag = 0;
  int64_t res = 0;       // bytes read, or -errno
  double lat_us = 0;     // submit -> completion seen
};

// Service rate of one device, measured on its own completions. Busy time = time with at least one read in flight.
class RateMeter {
 public:
  // fallback before enough has been read: the probe's value (or the class default) in GB/s
  explicit RateMeter(double fallback_gbs = 0.5)
      : fallback_((std::isfinite(fallback_gbs) && fallback_gbs > 0.0) ? std::clamp(fallback_gbs, 1e-3, 1e4) : 0.5) {}
  void set_fallback(double gbs) {
    fallback_ = (std::isfinite(gbs) && gbs > 0.0) ? std::clamp(gbs, 1e-3, 1e4) : 0.5;
  }
  void submitted(uint64_t now_ns, int inflight_before);
  void completed(uint64_t now_ns, uint64_t bytes, double lat_us, int inflight_after);

  double short_gbs() const { return short_ > 0 ? short_ : fallback_; }   // ~1 s of busy time
  double long_gbs() const { return long_ > 0 ? long_ : fallback_; }      // ~30 s of busy time
  // what the market and the SSD lane use: the smaller of the two once a second of busy time was seen
  double service_gbs() const;
  double lat_mean_us() const { return lat_n_ ? lat_mean_ : 0.0; }
  uint64_t bytes() const { return bytes_; }
  uint64_t reads() const { return lat_n_; }
  double busy_s() const;
  // busy share of wall time since the last call (SSD utilisation of the reporting interval)
  double utilisation(uint64_t now_ns);

 private:
  double fallback_;
  double short_ = 0, long_ = 0;
  uint64_t bytes_ = 0, lat_n_ = 0;
  double lat_mean_ = 0;
  uint64_t busy_ns_ = 0, busy_since_ = 0;
  bool busy_ = false;
  uint64_t sample_bytes_ = 0, sample_busy_ = 0;   // since the last rate sample
  bool util_init_ = false;
  uint64_t util_wall0_ = 0, util_busy0_ = 0;
};

class SsdQueue {
 public:
  // depth = reads kept in flight (>= 16 by default); force_sync = Linux test path without io_uring
  explicit SsdQueue(int depth = 32, bool force_sync = false);
  ~SsdQueue();
  SsdQueue(const SsdQueue&) = delete;
  SsdQueue& operator=(const SsdQueue&) = delete;

  // Configure multi-NVMe stripe replica paths/directories before open() (merged with VX_TIER_STRIPE_PATHS).
  void add_stripe_paths(const std::vector<std::filesystem::path>& paths);
  size_t stripe_replicas(int file) const;

  // Configure runtime GPUDirect Storage (GDS) mode before/after open():
  //   mode == 0: follow VX_GDS env (default "0" off; "1" or "auto" active)
  //   mode > 0 : enable GDS via runtime dlopen("libcufile.so.0" / "libcufile.so")
  //   mode < 0 : force GDS off
  bool configure_gds(int mode);
  bool gds_active() const;
  bool register_gds_buffer(void* dev_base, size_t bytes);
  void unregister_gds_buffer(void* dev_base);
  int64_t gds_read_sync(int file, uint64_t file_off, void* dev_base, uint64_t dev_off, size_t bytes);

  // Register pinned bounce/arena host buffers with io_uring (IORING_REGISTER_BUFFERS + IORING_OP_READ_FIXED).
  // Controlled by VX_URING_FIXED_BUFS (default 1). Gracefully returns false if unsupported or RLIMIT_MEMLOCK refuses.
  bool register_fixed_buffers(const std::vector<std::pair<void*, size_t>>& bufs);
  bool fixed_buffers_active() const;

  // Hint total model working set bytes (for Windows VX_WIN_ADAPTIVE_DIRECT=auto cold unbuffered routing).
  void set_working_set_bytes(uint64_t bytes) { working_set_bytes_ = bytes; }
  // Hint host available physical RAM bytes at startup so cold S5 working sets (> avail RAM) bypass OS Standby thrashing from the first read.
  void set_avail_ram_bytes(uint64_t bytes) { avail_ram_bytes_ = bytes; }
  // When > 0 on Windows (VX_WIN_BUFFERED_IO=1), OS Standby List serves as the S5 L2 cache tier and must not be bypassed by auto NO_BUFFERING.
  void set_os_standby_l2_bytes(uint64_t bytes) { os_standby_l2_bytes_ = bytes; }

  int open(const std::filesystem::path& p);   // O_DIRECT (VX_SSD_ODIRECT=auto|1|0), read-only; returns file index
  uint64_t file_size(int file) const;
  bool direct_io(int file) const;             // true when opened with O_DIRECT / FILE_FLAG_NO_BUFFERING
  bool buffered_io() const;                   // true when primary OS handle is buffered (e.g. VX_WIN_BUFFERED_IO=1)
  bool prefer_aligned_direct() const;         // true when Win adaptive direct wants 4096-aligned NO_BUFFERING reads

  // queue a read; grade-0 reads go before queued background reads. Never blocks.
  void submit(const SsdRead& r);
  // move queued reads into the device queue, then collect completions into `out` (appended). wait = block until at
  // least one completes when something is in flight. allow_bg_submit = false defers background (qbg_) OS submission
  // so short-lived caller threads never issue Windows IOCP background reads that abort on thread exit.
  int poll(std::vector<SsdDone>& out, bool wait, bool allow_bg_submit = true);
  int in_flight() const { return inflight_; }
  size_t queued() const { return q0_.size() + qbg_.size(); }
  bool has_bg_queued() const noexcept { return !qbg_.empty(); }
  // True on Windows IOCP (when IoRing is inactive), where pending overlapped ReadFile IRPs are cancelled by the OS
  // if the submitting thread exits before completion.
  bool bg_submit_requires_owner_thread() const noexcept;
  // background reads allowed in flight while demand reads are queued or in flight (WiSP: demand first, bounded prefetch)
  void set_background_share(int max_bg_inflight) { bg_cap_ = max_bg_inflight; }
  bool uring() const { return ring_ != nullptr; }
  int depth() const { return depth_; }
  RateMeter& meter() { return meter_; }
  const RateMeter& meter() const { return meter_; }
  std::string describe() const;

#if defined(VX_S5_DRAIN_FIXTURE)
  // Host fixture seam: keep actual submitted Slot/inflight accounting outstanding.
  // No file IO result or completion is invented; release resumes the normal path.
  void fixture_hold_completions(bool hold) { fixture_hold_.store(hold, std::memory_order_release); }
#endif

  struct Ring;
  struct PreadPool;

 private:
  void ensure_pread_pool();
  bool cold_direct_active() const;
  int pick_replica(int file, bool require_gds = false);
  bool push_one(const SsdRead& r);
  int depth_;
  bool force_sync_ = false;
  int inflight_ = 0, inflight_bg_ = 0, bg_cap_ = 1 << 30;
  std::vector<intptr_t> fds_;
  std::vector<uint64_t> sizes_;
  std::vector<uint8_t> direct_ok_;
  struct Replica {
    intptr_t fd = -1;
    intptr_t fd_direct = 0;   // Windows companion FILE_FLAG_NO_BUFFERING handle
    void* gds_fh = nullptr;   // Linux CUfileHandle_t when GDS is active
    int inflight = 0;
    uint8_t direct = 0;
  };
  std::vector<std::vector<Replica>> replicas_;
  std::vector<std::filesystem::path> stripe_paths_;
  uint64_t stripe_rr_ = 0;
  uint64_t working_set_bytes_ = 0;
  uint64_t avail_ram_bytes_ = 0;
  uint64_t os_standby_l2_bytes_ = 0;
  uint64_t total_opened_bytes_ = 0;
  std::deque<SsdRead> q0_, qbg_;
  struct Slot {
    SsdRead r;
    uint64_t t_sub = 0;
    int replica = 0;
    uint8_t via_gds = 0;
    uint8_t via_ioring = 0;
    bool used = false;
  };
  std::vector<Slot> slots_;
  std::vector<int> free_slots_;
  std::vector<SsdDone> sync_failed_;
  std::unique_ptr<Ring> ring_;
  std::unique_ptr<PreadPool> pread_pool_;
  unsigned to_submit_ = 0;
  RateMeter meter_;
#if defined(VX_S5_DRAIN_FIXTURE)
  std::atomic<bool> fixture_hold_{false};
#endif
};

}  // namespace vx::tier
