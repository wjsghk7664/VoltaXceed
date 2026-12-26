#include "ds41/ds41_engram.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
#include <immintrin.h>
#define VXDS_ENGRAM_AVX2 1
#else
#define VXDS_ENGRAM_AVX2 0
#endif

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define VXDS_HAS_IO_URING 1
#endif
#endif
#endif
#endif
#ifndef VXDS_HAS_IO_URING
#define VXDS_HAS_IO_URING 0
#endif

#include "quant/nl3.h"
#include "quant/nvfp4.h"

namespace vx::ds41 {

namespace {

uint64_t detect_host_ram_bytes() {
#if defined(__linux__)
  uint64_t ram_b = 512ULL << 30;
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long psize = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && psize > 0) {
    ram_b = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
  }
  // Pack #DS1C: Clamp by container cgroup v2/v1 memory limit (e.g., Vast.ai Docker memory.max)
  // so tight-RAM containers auto-select NVMe io_uring/pread instead of exceeding cgroup RAM!
  auto clamp_cgroup = [&](const char* path) {
    if (FILE* f = std::fopen(path, "r")) {
      char buf[64] = {};
      if (std::fgets(buf, sizeof(buf), f)) {
        if (std::strncmp(buf, "max", 3) != 0) {
          unsigned long long lim = std::strtoull(buf, nullptr, 10);
          if (lim >= (1ULL << 30) && lim < ram_b) ram_b = static_cast<uint64_t>(lim);
        }
      }
      std::fclose(f);
    }
  };
  clamp_cgroup("/sys/fs/cgroup/memory.max");
  clamp_cgroup("/sys/fs/cgroup/memory/memory.limit_in_bytes");
  return ram_b;
#else
  return 512ULL << 30;
#endif
}

const char* engram_io_env() {
  if (const char* env = std::getenv("VX_DS41_ENGRAM_IO"); env && *env) return env;
  if (const char* env = std::getenv("VXDS_ENGRAM_MODE"); env && *env) return env;
  return nullptr;
}

bool should_use_pread_mode(bool has_valid_fds) {
  return ds41_engram_should_use_ssd_mode(has_valid_fds, engram_io_env(), detect_host_ram_bytes());
}

#if defined(__linux__)
bool should_use_direct_io() {
  if (const char* env = std::getenv("VX_DS41_ENGRAM_DIRECT"); env && *env) {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
  }
  if (const char* env = std::getenv("VXDS_ENGRAM_DIRECT"); env && *env) {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
  }
  if (const char* env = engram_io_env()) {
    if (std::strcmp(env, "direct") == 0) return true;
  }
  return false;
}

#if VXDS_HAS_IO_URING
bool env_io_uring_allowed() {
  if (const char* env = std::getenv("VX_DS41_ENGRAM_IO_URING"); env && *env) {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
  }
  if (const char* env = std::getenv("VXDS_ENGRAM_IO_URING"); env && *env) {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "off") != 0;
  }
  if (const char* env = engram_io_env()) {
    if (std::strcmp(env, "pread") == 0) return false;
  }
  return true;
}
#endif

bool probe_io_uring_supported() {
#if VXDS_HAS_IO_URING
  if (!env_io_uring_allowed()) return false;
  struct io_uring_params p;
  std::memset(&p, 0, sizeof(p));
  const int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 8u, &p));
  if (fd >= 0) {
    ::close(fd);
    return true;
  }
#endif
  return false;
}

bool pread_exact(int fd, uint8_t* dst, size_t len, uint64_t off) {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
    if (n > 0) {
      done += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return false;
    }
  }
  return true;
}

// Per-thread lock-free batched async NVMe reader (raw Linux io_uring syscalls + optional O_DIRECT
// 4096-byte aligned bounce buffer, with automatic runtime fallback to pread if io_uring is unavailable).
struct LinuxEngramBatchReader {
  static constexpr uint64_t kDirectAlign = 4096ULL;
  static constexpr uint32_t kDefaultQueueDepth = 512u;

  struct ReadReq {
    int fd = -1;
    int fallback_fd = -1;
    uint64_t raw_off = 0;
    uint64_t aligned_off = 0;
    uint32_t raw_len = 0;
    uint32_t aligned_len = 0;
    uint32_t intra_off = 0;
    uint8_t* buf_ptr = nullptr;
    bool is_direct = false;
  };

#if VXDS_HAS_IO_URING
  int ring_fd = -1;
  bool ring_probed = false;
  bool ring_ready = false;
  bool single_mmap = false;
  void* sq_ptr = nullptr;
  size_t sq_mmap_sz = 0;
  void* cq_ptr = nullptr;
  size_t cq_mmap_sz = 0;
  struct io_uring_sqe* sqes = nullptr;
  size_t sqes_mmap_sz = 0;
  uint32_t sq_entries = 0;
  uint32_t* sq_tail = nullptr;
  uint32_t* sq_ring_mask = nullptr;
  uint32_t* sq_array = nullptr;
  uint32_t* cq_head = nullptr;
  uint32_t* cq_tail = nullptr;
  uint32_t* cq_ring_mask = nullptr;
  struct io_uring_cqe* cqes = nullptr;
  std::vector<struct iovec> iovs;
#endif

  uint8_t* aligned_buf = nullptr;
  size_t aligned_cap = 0;
  std::vector<uint8_t> plain_buf;
  std::vector<ReadReq> reqs;
  std::vector<int32_t> cqe_res;

  ~LinuxEngramBatchReader() {
    destroy_ring();
    if (aligned_buf != nullptr) {
      std::free(aligned_buf);
      aligned_buf = nullptr;
      aligned_cap = 0;
    }
  }

  void destroy_ring() {
#if VXDS_HAS_IO_URING
    if (sqes != nullptr) {
      ::munmap(sqes, sqes_mmap_sz);
      sqes = nullptr;
      sqes_mmap_sz = 0;
    }
    if (cq_ptr != nullptr && !single_mmap) {
      ::munmap(cq_ptr, cq_mmap_sz);
    }
    cq_ptr = nullptr;
    cq_mmap_sz = 0;
    if (sq_ptr != nullptr) {
      ::munmap(sq_ptr, sq_mmap_sz);
      sq_ptr = nullptr;
      sq_mmap_sz = 0;
    }
    if (ring_fd >= 0) {
      ::close(ring_fd);
      ring_fd = -1;
    }
    single_mmap = false;
    ring_ready = false;
    sq_entries = 0;
    sq_tail = nullptr;
    sq_ring_mask = nullptr;
    sq_array = nullptr;
    cq_head = nullptr;
    cq_tail = nullptr;
    cq_ring_mask = nullptr;
    cqes = nullptr;
#endif
  }

  bool ensure_aligned_buf(size_t need_bytes) {
    if (need_bytes <= aligned_cap) return true;
    const size_t alloc_bytes = ((need_bytes + kDirectAlign - 1u) / kDirectAlign) * kDirectAlign;
    void* p = nullptr;
    if (::posix_memalign(&p, static_cast<size_t>(kDirectAlign), alloc_bytes) != 0 || p == nullptr) {
      return false;
    }
    if (aligned_buf != nullptr) std::free(aligned_buf);
    aligned_buf = static_cast<uint8_t*>(p);
    aligned_cap = alloc_bytes;
    return true;
  }

  bool ensure_ring(bool allow_uring) {
#if VXDS_HAS_IO_URING
    if (!allow_uring) return false;
    if (ring_probed) return ring_ready;
    ring_probed = true;
    constexpr uint32_t kTryDepths[3] = {kDefaultQueueDepth, 256u, 128u};
    for (uint32_t depth : kTryDepths) {
      struct io_uring_params p;
      std::memset(&p, 0, sizeof(p));
      const int fd = static_cast<int>(::syscall(__NR_io_uring_setup, depth, &p));
      if (fd < 0) {
        if (errno == ENOMEM) continue;
        return false;
      }
      size_t sring_sz = static_cast<size_t>(p.sq_off.array) + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
      size_t cring_sz =
          static_cast<size_t>(p.cq_off.cqes) + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
      bool smap = false;
#ifdef IORING_FEAT_SINGLE_MMAP
      if ((p.features & IORING_FEAT_SINGLE_MMAP) != 0u) {
        smap = true;
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
      }
#endif
      void* sp = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                        static_cast<off_t>(IORING_OFF_SQ_RING));
      if (sp == MAP_FAILED) {
        ::close(fd);
        if (errno == ENOMEM) continue;
        return false;
      }
      void* cp = smap ? sp
                      : ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                               static_cast<off_t>(IORING_OFF_CQ_RING));
      if (cp == MAP_FAILED) {
        ::munmap(sp, sring_sz);
        ::close(fd);
        if (errno == ENOMEM) continue;
        return false;
      }
      const size_t sqe_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
      void* sqep = ::mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                          static_cast<off_t>(IORING_OFF_SQES));
      if (sqep == MAP_FAILED) {
        if (!smap) ::munmap(cp, cring_sz);
        ::munmap(sp, sring_sz);
        ::close(fd);
        if (errno == ENOMEM) continue;
        return false;
      }
      ring_fd = fd;
      single_mmap = smap;
      sq_ptr = sp;
      sq_mmap_sz = sring_sz;
      cq_ptr = cp;
      cq_mmap_sz = cring_sz;
      sqes = reinterpret_cast<struct io_uring_sqe*>(sqep);
      sqes_mmap_sz = sqe_sz;
      sq_entries = p.sq_entries;
      uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
      uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
      sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
      sq_ring_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
      sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
      cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
      cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
      cq_ring_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
      cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
      iovs.resize(sq_entries);
      ring_ready = true;
      return true;
    }
    return false;
#else
    (void)allow_uring;
    return false;
#endif
  }

  uint32_t max_batch_reqs(bool allow_uring) {
#if VXDS_HAS_IO_URING
    if (ensure_ring(allow_uring) && sq_entries > 0u) return sq_entries;
#else
    (void)allow_uring;
#endif
    return kDefaultQueueDepth;
  }

  void execute_batch(bool allow_uring) {
    const uint32_t n = static_cast<uint32_t>(reqs.size());
    if (n == 0u) return;
    cqe_res.assign(n, -1);

#if VXDS_HAS_IO_URING
    if (ensure_ring(allow_uring) && n <= sq_entries) {
      uint32_t tail = *sq_tail;
      const uint32_t smask = *sq_ring_mask;
      for (uint32_t k = 0; k < n; ++k) {
        const ReadReq& r = reqs[k];
        const uint32_t idx = tail & smask;
        struct io_uring_sqe& sqe = sqes[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READV;
        sqe.fd = r.fd;
        sqe.off = r.aligned_off;
        iovs[k].iov_base = r.buf_ptr;
        iovs[k].iov_len = static_cast<size_t>(r.aligned_len);
        sqe.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&iovs[k]));
        sqe.len = 1u;
        sqe.user_data = static_cast<uint64_t>(k);
        sq_array[idx] = idx;
        ++tail;
      }
      __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);

      uint32_t submitted = 0u;
      uint32_t reaped = 0u;
      uint32_t busy_retries = 0u;
      bool fatal = false;
      const uint32_t cmask = *cq_ring_mask;
      while (reaped < n) {
        const uint32_t rem_sub = n - submitted;
        const uint32_t rem_wait = n - reaped;
        uint32_t c_head = *cq_head;
        uint32_t c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (rem_sub > 0u || c_head == c_tail) {
          const long ret = ::syscall(__NR_io_uring_enter, ring_fd, rem_sub, rem_wait,
                                     static_cast<unsigned int>(IORING_ENTER_GETEVENTS),
                                     static_cast<const void*>(nullptr), static_cast<size_t>(0));
          if (ret < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EBUSY) {
              if (++busy_retries > 16u) {
                fatal = true;
                break;
              }
            } else {
              fatal = true;
              break;
            }
          } else {
            submitted += static_cast<uint32_t>(ret);
            busy_retries = 0u;
          }
          c_head = *cq_head;
          c_tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        }
        while (c_head != c_tail) {
          const struct io_uring_cqe& cqe = cqes[c_head & cmask];
          if (cqe.user_data < static_cast<uint64_t>(n)) {
            cqe_res[static_cast<size_t>(cqe.user_data)] = cqe.res;
          }
          ++c_head;
          ++reaped;
        }
        __atomic_store_n(cq_head, c_head, __ATOMIC_RELEASE);
      }
      if (fatal) {
        destroy_ring();
      }
      // Verify every completion; retry any short/errored read cleanly via pread on buffered fd.
      for (uint32_t k = 0; k < n; ++k) {
        const ReadReq& r = reqs[k];
        const int32_t need = static_cast<int32_t>(r.intra_off + r.raw_len);
        if (cqe_res[k] < need) {
          if (pread_exact(r.fallback_fd, r.buf_ptr + r.intra_off, r.raw_len, r.raw_off)) {
            cqe_res[k] = need;
          }
        }
      }
      return;
    }
#else
    (void)allow_uring;
#endif

    // Clean pread fallback (still honors O_DIRECT aligned reads when enabled).
    for (uint32_t k = 0; k < n; ++k) {
      const ReadReq& r = reqs[k];
      const int32_t need = static_cast<int32_t>(r.intra_off + r.raw_len);
      if (r.is_direct) {
        ssize_t got = -1;
        do {
          got = ::pread(r.fd, r.buf_ptr, r.aligned_len, static_cast<off_t>(r.aligned_off));
        } while (got < 0 && errno == EINTR);
        if (got >= static_cast<ssize_t>(need)) {
          cqe_res[k] = static_cast<int32_t>(got);
          continue;
        }
      }
      if (pread_exact(r.fallback_fd, r.buf_ptr + r.intra_off, r.raw_len, r.raw_off)) {
        cqe_res[k] = need;
      }
    }
  }

  template <typename DequantRowFn>
  void gather_range_ssd(const EngramHostRuntime& rt, int li, const int64_t* hashes_all_layers,
                        int t_begin, int t_end, DequantRowFn&& dequant_row_cb) {
    const uint8_t* W = rt.weight_fp8[li];
    const uint8_t* S = rt.scale_e8m0[li];
    const int64_t max_rows = rt.num_embeddings[li];
    const uint32_t max_reqs = max_batch_reqs(rt.use_io_uring);
    const int max_toks =
        std::max(1, static_cast<int>(max_reqs / static_cast<uint32_t>(2 * EngramHostRuntime::kHashCols)));
    const bool w_direct = (rt.direct_weight_fd[li] >= 0);
    const bool s_direct = (rt.direct_scale_fd[li] >= 0);
    const int w_fd = w_direct ? rt.direct_weight_fd[li] : rt.weight_fd[li];
    const int s_fd = s_direct ? rt.direct_scale_fd[li] : rt.scale_fd[li];

    for (int t0 = t_begin; t0 < t_end; t0 += max_toks) {
      const int t1 = std::min(t_end, t0 + max_toks);
      const size_t n_rows = static_cast<size_t>(t1 - t0) * EngramHostRuntime::kHashCols;
      reqs.clear();
      reqs.reserve(n_rows * 2u);

      size_t direct_bytes = 0u;
      size_t plain_bytes = 0u;
      for (int t = t0; t < t1; ++t) {
        const int64_t* hrow =
            hashes_all_layers +
            (static_cast<size_t>(t) * EngramHostRuntime::kNumLayers + static_cast<size_t>(li)) *
                EngramHostRuntime::kHashCols;
        for (int c = 0; c < EngramHostRuntime::kHashCols; ++c) {
          int64_t row_id = hrow[c];
          if (row_id < 0 || row_id >= max_rows) row_id = 0;

          auto push_req = [&](int fd, int fb_fd, uint64_t raw_off, uint32_t raw_len, bool is_dir) {
            ReadReq rq;
            rq.fd = fd;
            rq.fallback_fd = fb_fd;
            rq.raw_off = raw_off;
            rq.raw_len = raw_len;
            rq.is_direct = is_dir;
            if (is_dir) {
              rq.aligned_off = raw_off & ~(kDirectAlign - 1ULL);
              rq.intra_off = static_cast<uint32_t>(raw_off - rq.aligned_off);
              const uint64_t a_end = (raw_off + raw_len + kDirectAlign - 1ULL) & ~(kDirectAlign - 1ULL);
              rq.aligned_len = static_cast<uint32_t>(a_end - rq.aligned_off);
              direct_bytes += rq.aligned_len;
            } else {
              rq.aligned_off = raw_off;
              rq.intra_off = 0u;
              rq.aligned_len = raw_len;
              plain_bytes += raw_len;
            }
            reqs.push_back(rq);
          };

          push_req(w_fd, rt.weight_fd[li],
                   rt.weight_file_off[li] + static_cast<uint64_t>(row_id) * EngramHostRuntime::kHeadDim,
                   static_cast<uint32_t>(EngramHostRuntime::kHeadDim), w_direct);
          push_req(s_fd, rt.scale_fd[li],
                   rt.scale_file_off[li] + static_cast<uint64_t>(row_id) * EngramHostRuntime::kScaleCols,
                   static_cast<uint32_t>(EngramHostRuntime::kScaleCols), s_direct);
        }
      }

      const bool use_dir_ok = (direct_bytes == 0u) || ensure_aligned_buf(direct_bytes);
      if (!use_dir_ok) {
        plain_bytes = 0u;
        for (auto& rq : reqs) {
          rq.is_direct = false;
          rq.fd = rq.fallback_fd;
          rq.aligned_off = rq.raw_off;
          rq.intra_off = 0u;
          rq.aligned_len = rq.raw_len;
          plain_bytes += rq.raw_len;
        }
      }
      if (plain_buf.size() < plain_bytes) plain_buf.resize(plain_bytes);

      size_t d_off = 0u;
      size_t p_off = 0u;
      for (auto& rq : reqs) {
        if (rq.is_direct) {
          rq.buf_ptr = aligned_buf + d_off;
          d_off += rq.aligned_len;
        } else {
          rq.buf_ptr = plain_buf.data() + p_off;
          p_off += rq.aligned_len;
        }
      }

      execute_batch(rt.use_io_uring);

      size_t req_idx = 0u;
      for (int t = t0; t < t1; ++t) {
        const int64_t* hrow =
            hashes_all_layers +
            (static_cast<size_t>(t) * EngramHostRuntime::kNumLayers + static_cast<size_t>(li)) *
                EngramHostRuntime::kHashCols;
        for (int c = 0; c < EngramHostRuntime::kHashCols; ++c) {
          int64_t row_id = hrow[c];
          if (row_id < 0 || row_id >= max_rows) row_id = 0;
          const auto& rw = reqs[req_idx + 0u];
          const auto& rs = reqs[req_idx + 1u];
          const bool w_ok = cqe_res[req_idx + 0u] >= static_cast<int32_t>(rw.intra_off + rw.raw_len);
          const bool s_ok = cqe_res[req_idx + 1u] >= static_cast<int32_t>(rs.intra_off + rs.raw_len);
          req_idx += 2u;
          const uint8_t* w = w_ok ? (rw.buf_ptr + rw.intra_off) : (W + static_cast<size_t>(row_id) * EngramHostRuntime::kHeadDim);
          const uint8_t* s = s_ok ? (rs.buf_ptr + rs.intra_off) : (S + static_cast<size_t>(row_id) * EngramHostRuntime::kScaleCols);
          dequant_row_cb(t, c, w, s);
        }
      }
    }
  }
};
#endif

#if !VXDS_ENGRAM_AVX2
struct E4M3Table {
  float val[256];
  E4M3Table() {
    for (int i = 0; i < 256; ++i) val[i] = vx::quant::nvfp::e4m3_to_f32(static_cast<uint8_t>(i));
  }
};
const E4M3Table kE4M3Lut;
#endif

struct UE8M0Table {
  float val[256];
  UE8M0Table() {
    for (int i = 0; i < 256; ++i) val[i] = vx::quant::nvfp::ue8m0_to_f32(static_cast<uint8_t>(i));
  }
};
const UE8M0Table kUE8M0Lut;

#if VXDS_ENGRAM_AVX2
// Pure register-only AVX2 OCP FP8 E4M3 -> IEEE-754 FP32 decoder (0 memory lookups, 0-ULP bit-exact
// against vx::quant::nvfp::e4m3_to_f32 for all 256 byte values 0x00..0xFF, FTZ/DAZ-proof).
inline __m256 e4m3x8_to_f32_avx2(__m128i raw8_lo) {
  const __m256i c_sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i c_0x7f = _mm256_set1_epi32(0x7f);
  const __m256i c_bias_120 = _mm256_set1_epi32(static_cast<int>(120u << 23));
  const __m256i c_8 = _mm256_set1_epi32(8);
  const __m256 c_qnan = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x7fc00000u)));
  // Exact FP32 bit patterns for E4M3 e == 0, m = 0..7 (0, 2^-9, 2^-8, 3*2^-9, 2^-7, 5*2^-9, 6*2^-9, 7*2^-9).
  const __m256i c_subnorm = _mm256_setr_epi32(
      0x00000000,
      static_cast<int>(118u << 23),
      static_cast<int>(119u << 23),
      static_cast<int>((119u << 23) | (1u << 22)),
      static_cast<int>(120u << 23),
      static_cast<int>((120u << 23) | (1u << 21)),
      static_cast<int>((120u << 23) | (2u << 21)),
      static_cast<int>((120u << 23) | (3u << 21)));

  const __m256i v = _mm256_cvtepu8_epi32(raw8_lo);
  const __m256 sign = _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(v, 24), c_sign_mask));
  const __m256i mag = _mm256_and_si256(v, c_0x7f);
  // Normal finite E4M3: ((e + 120) << 23) | (m << 20) == (mag << 20) + (120 << 23)
  const __m256 norm = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(mag, 20), c_bias_120));
  // Subnormal & zero (e == 0, i.e., mag < 8): single-instruction in-register vpermd lookup
  const __m256 sub = _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(c_subnorm, mag));
  const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(c_8, mag));
  const __m256 is_nan = _mm256_castsi256_ps(_mm256_cmpeq_epi32(mag, c_0x7f));
  __m256 mag_f32 = _mm256_blendv_ps(norm, sub, is_sub);
  mag_f32 = _mm256_blendv_ps(mag_f32, c_qnan, is_nan);
  return _mm256_or_ps(mag_f32, sign);
}
#endif

inline void dequant_row_f16(const uint8_t* w, const uint8_t* s, uint16_t* dst) {
  for (int blk = 0; blk < EngramHostRuntime::kScaleCols; ++blk) {
    const float sc = kUE8M0Lut.val[s[blk]];
    const uint8_t* wb = w + blk * Config::kFp8BlockSize;
    uint16_t* db = dst + blk * Config::kFp8BlockSize;
#if VXDS_ENGRAM_AVX2
    static_assert(Config::kFp8BlockSize % 16 == 0, "kFp8BlockSize must be a multiple of 16");
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int i = 0; i < Config::kFp8BlockSize; i += 16) {
      const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
      const __m256 vf0 = e4m3x8_to_f32_avx2(raw16);
      const __m256 vf1 = e4m3x8_to_f32_avx2(_mm_srli_si128(raw16, 8));
      const __m128i vh0 = _mm256_cvtps_ph(_mm256_mul_ps(vf0, vsc), _MM_FROUND_TO_NEAREST_INT);
      const __m128i vh1 = _mm256_cvtps_ph(_mm256_mul_ps(vf1, vsc), _MM_FROUND_TO_NEAREST_INT);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(db + i + 0), vh0);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(db + i + 8), vh1);
    }
#else
    for (int i = 0; i < Config::kFp8BlockSize; ++i) {
      db[i] = vx::quant::nl3::float_half(kE4M3Lut.val[wb[i]] * sc);
    }
#endif
  }
}

inline void dequant_row_f32(const uint8_t* w, const uint8_t* s, float* dst) {
  for (int blk = 0; blk < EngramHostRuntime::kScaleCols; ++blk) {
    const float sc = kUE8M0Lut.val[s[blk]];
    const uint8_t* wb = w + blk * Config::kFp8BlockSize;
    float* db = dst + blk * Config::kFp8BlockSize;
#if VXDS_ENGRAM_AVX2
    static_assert(Config::kFp8BlockSize % 16 == 0, "kFp8BlockSize must be a multiple of 16");
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int i = 0; i < Config::kFp8BlockSize; i += 16) {
      const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
      const __m256 vf0 = _mm256_mul_ps(e4m3x8_to_f32_avx2(raw16), vsc);
      const __m256 vf1 = _mm256_mul_ps(e4m3x8_to_f32_avx2(_mm_srli_si128(raw16, 8)), vsc);
      _mm256_storeu_ps(db + i + 0, vf0);
      _mm256_storeu_ps(db + i + 8, vf1);
    }
#else
    for (int i = 0; i < Config::kFp8BlockSize; ++i) {
      db[i] = kE4M3Lut.val[wb[i]] * sc;
    }
#endif
  }
}

}  // namespace

EngramHostRuntime::~EngramHostRuntime() { close_direct_fds(); }

EngramHostRuntime::EngramHostRuntime(EngramHostRuntime&& o) noexcept
    : token_map(std::move(o.token_map)),
      pad_compressed_id(o.pad_compressed_id),
      owned_direct_fds(std::move(o.owned_direct_fds)),
      use_pread_mode(o.use_pread_mode),
      use_direct_io(o.use_direct_io),
      use_io_uring(o.use_io_uring),
      slot_caches(std::move(o.slot_caches)) {
  std::memcpy(primes, o.primes, sizeof(primes));
  std::memcpy(offsets, o.offsets, sizeof(offsets));
  std::memcpy(multipliers, o.multipliers, sizeof(multipliers));
  for (int li = 0; li < kNumLayers; ++li) {
    weight_fp8[li] = o.weight_fp8[li];
    scale_e8m0[li] = o.scale_e8m0[li];
    weight_fd[li] = o.weight_fd[li];
    scale_fd[li] = o.scale_fd[li];
    direct_weight_fd[li] = o.direct_weight_fd[li];
    direct_scale_fd[li] = o.direct_scale_fd[li];
    weight_file_off[li] = o.weight_file_off[li];
    scale_file_off[li] = o.scale_file_off[li];
    num_embeddings[li] = o.num_embeddings[li];
    o.direct_weight_fd[li] = -1;
    o.direct_scale_fd[li] = -1;
  }
  o.owned_direct_fds.clear();
  o.use_direct_io = false;
}

EngramHostRuntime& EngramHostRuntime::operator=(EngramHostRuntime&& o) noexcept {
  if (this != &o) {
    close_direct_fds();
    token_map = std::move(o.token_map);
    pad_compressed_id = o.pad_compressed_id;
    std::memcpy(primes, o.primes, sizeof(primes));
    std::memcpy(offsets, o.offsets, sizeof(offsets));
    std::memcpy(multipliers, o.multipliers, sizeof(multipliers));
    owned_direct_fds = std::move(o.owned_direct_fds);
    use_pread_mode = o.use_pread_mode;
    use_direct_io = o.use_direct_io;
    use_io_uring = o.use_io_uring;
    slot_caches = std::move(o.slot_caches);
    for (int li = 0; li < kNumLayers; ++li) {
      weight_fp8[li] = o.weight_fp8[li];
      scale_e8m0[li] = o.scale_e8m0[li];
      weight_fd[li] = o.weight_fd[li];
      scale_fd[li] = o.scale_fd[li];
      direct_weight_fd[li] = o.direct_weight_fd[li];
      direct_scale_fd[li] = o.direct_scale_fd[li];
      weight_file_off[li] = o.weight_file_off[li];
      scale_file_off[li] = o.scale_file_off[li];
      num_embeddings[li] = o.num_embeddings[li];
      o.direct_weight_fd[li] = -1;
      o.direct_scale_fd[li] = -1;
    }
    o.owned_direct_fds.clear();
    o.use_direct_io = false;
  }
  return *this;
}

void EngramHostRuntime::close_direct_fds() {
#if defined(__linux__)
  for (int fd : owned_direct_fds) {
    if (fd >= 0) ::close(fd);
  }
#endif
  owned_direct_fds.clear();
  for (int li = 0; li < kNumLayers; ++li) {
    direct_weight_fd[li] = -1;
    direct_scale_fd[li] = -1;
  }
  use_direct_io = false;
}

bool EngramHostRuntime::init_from_shard(const VxdsShard& shard, int max_seq_len,
                                        std::string* err, int max_slots) {
  close_direct_fds();
  const auto* t_map = shard.find("engram.meta.token_map");
  const auto* t_primes = shard.find("engram.meta.primes");
  const auto* t_offsets = shard.find("engram.meta.offsets");
  const auto* t_mults = shard.find("engram.meta.multipliers");
  if (!t_map || !t_primes || !t_offsets || !t_mults) {
    if (err) *err = "engram shard missing metadata tensors (token_map/primes/offsets/multipliers)";
    return false;
  }
  if (t_map->nbytes != static_cast<uint64_t>(Config::kVocabSize) * sizeof(int32_t)) {
    if (err) *err = "engram token_map size mismatch";
    return false;
  }
  token_map.resize(Config::kVocabSize);
  std::memcpy(token_map.data(), t_map->ptr, t_map->nbytes);
  pad_compressed_id = token_map[Config::kEngramPadTokenId];

  if (t_primes->nbytes != sizeof(primes) || t_offsets->nbytes != sizeof(offsets) ||
      t_mults->nbytes != sizeof(multipliers)) {
    if (err) *err = "engram primes/offsets/multipliers size mismatch";
    return false;
  }
  std::memcpy(primes, t_primes->ptr, sizeof(primes));
  std::memcpy(offsets, t_offsets->ptr, sizeof(offsets));
  std::memcpy(multipliers, t_mults->ptr, sizeof(multipliers));

  bool all_fds_valid = true;
  for (int li = 0; li < kNumLayers; ++li) {
    const int layer_id = Config::kEngramLayerIds[li];
    const std::string wname = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string sname = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    const auto* tw = shard.find(wname);
    const auto* ts = shard.find(sname);
    if (!tw || !ts) {
      if (err) *err = "engram shard missing " + wname + " or " + sname;
      return false;
    }
    weight_fp8[li] = tw->ptr;
    scale_e8m0[li] = ts->ptr;
    weight_fd[li] = tw->fd;
    scale_fd[li] = ts->fd;
    weight_file_off[li] = tw->file_offset;
    scale_file_off[li] = ts->file_offset;
    num_embeddings[li] = tw->shape[0];
    if (tw->fd < 0 || ts->fd < 0) all_fds_valid = false;
  }

  use_pread_mode = should_use_pread_mode(all_fds_valid);
  use_io_uring = false;
  use_direct_io = false;
#if defined(__linux__)
  if (use_pread_mode) {
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    const uint64_t ps = (page_sz > 0) ? static_cast<uint64_t>(page_sz) : 4096ULL;
    const bool want_direct = should_use_direct_io();
    std::vector<std::pair<int, int>> src_to_direct;
#ifdef O_DIRECT
    auto open_direct_dup = [&](int src_fd) -> int {
      if (!want_direct || src_fd < 0) return -1;
      for (const auto& kv : src_to_direct) {
        if (kv.first == src_fd) return kv.second;
      }
      char proc_path[64];
      std::snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", src_fd);
      const int dfd = ::open(proc_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (dfd >= 0) {
        owned_direct_fds.push_back(dfd);
        src_to_direct.push_back({src_fd, dfd});
      }
      return dfd;
    };
#else
    (void)want_direct;
    (void)src_to_direct;
#endif
    for (int li = 0; li < kNumLayers; ++li) {
      const uint64_t wb = static_cast<uint64_t>(num_embeddings[li]) * kHeadDim;
      const uint64_t sb = static_cast<uint64_t>(num_embeddings[li]) * kScaleCols;
      (void)::posix_fadvise(weight_fd[li], static_cast<off_t>(weight_file_off[li]), static_cast<off_t>(wb), POSIX_FADV_RANDOM);
      (void)::posix_fadvise(scale_fd[li], static_cast<off_t>(scale_file_off[li]), static_cast<off_t>(sb), POSIX_FADV_RANDOM);
      const uintptr_t wa = (reinterpret_cast<uintptr_t>(weight_fp8[li]) + ps - 1) & ~(ps - 1);
      const uintptr_t we = (reinterpret_cast<uintptr_t>(weight_fp8[li]) + wb) & ~(ps - 1);
      if (we > wa) ::madvise(reinterpret_cast<void*>(wa), static_cast<size_t>(we - wa), MADV_DONTNEED);
      const uintptr_t sa = (reinterpret_cast<uintptr_t>(scale_e8m0[li]) + ps - 1) & ~(ps - 1);
      const uintptr_t se = (reinterpret_cast<uintptr_t>(scale_e8m0[li]) + sb) & ~(ps - 1);
      if (se > sa) ::madvise(reinterpret_cast<void*>(sa), static_cast<size_t>(se - sa), MADV_DONTNEED);
#ifdef O_DIRECT
      direct_weight_fd[li] = open_direct_dup(weight_fd[li]);
      direct_scale_fd[li] = open_direct_dup(scale_fd[li]);
      if (direct_weight_fd[li] >= 0 || direct_scale_fd[li] >= 0) {
        use_direct_io = true;
      }
#endif
    }
    use_io_uring = probe_io_uring_supported();
    std::fprintf(stderr, "[ds41 engram] mode=ssd backend=%s direct=%d (host_ram=%.1f GiB)\n",
                 use_io_uring ? "io_uring" : "pread", use_direct_io ? 1 : 0,
                 static_cast<double>(detect_host_ram_bytes()) / static_cast<double>(1ULL << 30));
  } else {
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    const uint64_t ps = (page_sz > 0) ? static_cast<uint64_t>(page_sz) : 4096ULL;
    for (int li = 0; li < kNumLayers; ++li) {
      const uint64_t wb = static_cast<uint64_t>(num_embeddings[li]) * kHeadDim;
      const uint64_t sb = static_cast<uint64_t>(num_embeddings[li]) * kScaleCols;
      if (weight_fp8[li] != nullptr && wb >= ps) {
        const uintptr_t wa = (reinterpret_cast<uintptr_t>(weight_fp8[li]) + ps - 1) & ~(ps - 1);
        const uintptr_t we = (reinterpret_cast<uintptr_t>(weight_fp8[li]) + wb) & ~(ps - 1);
        if (we > wa) ::madvise(reinterpret_cast<void*>(wa), static_cast<size_t>(we - wa), MADV_RANDOM);
      }
      if (scale_e8m0[li] != nullptr && sb >= ps) {
        const uintptr_t sa = (reinterpret_cast<uintptr_t>(scale_e8m0[li]) + ps - 1) & ~(ps - 1);
        const uintptr_t se = (reinterpret_cast<uintptr_t>(scale_e8m0[li]) + sb) & ~(ps - 1);
        if (se > sa) ::madvise(reinterpret_cast<void*>(sa), static_cast<size_t>(se - sa), MADV_RANDOM);
      }
    }
    std::fprintf(stderr, "[ds41 engram] mode=ram (host_ram=%.1f GiB)\n",
                 static_cast<double>(detect_host_ram_bytes()) / static_cast<double>(1ULL << 30));
  }
#endif

  const int n_slots = std::max(1, max_slots);
  const size_t init_cap = static_cast<size_t>(std::max(max_seq_len, 4096));
  slot_caches.assign(static_cast<size_t>(n_slots), std::vector<int32_t>(init_cap, kDeadToken));
  return true;
}

void EngramHostRuntime::ensure_slot(int slot_id) {
  if (slot_id < 0) return;
  if (static_cast<size_t>(slot_id) >= slot_caches.size()) {
    const size_t cap = slot_caches.empty() ? 4096u : slot_caches[0].size();
    slot_caches.resize(static_cast<size_t>(slot_id + 1), std::vector<int32_t>(cap, kDeadToken));
  }
}

void EngramHostRuntime::reset_slot(int slot_id) {
  ensure_slot(slot_id);
  auto& sc = slot_caches[static_cast<size_t>(std::max(0, slot_id))];
  std::fill(sc.begin(), sc.end(), kDeadToken);
}

void EngramHostRuntime::rollback_slot_to(int slot_id, int new_pos) {
  ensure_slot(slot_id);
  if (new_pos < 0) new_pos = 0;
  auto& sc = slot_caches[static_cast<size_t>(std::max(0, slot_id))];
  const size_t p = static_cast<size_t>(new_pos);
  if (p < sc.size()) {
    std::fill(sc.begin() + static_cast<std::ptrdiff_t>(p), sc.end(), kDeadToken);
  }
}

void EngramHostRuntime::compute_hashes_slot(int slot_id, const int32_t* input_ids, int seqlen, int start_pos,
                                            const uint8_t* token_mask, int64_t* out_hashes) {
  ensure_slot(slot_id);
  auto& sc = slot_caches[static_cast<size_t>(std::max(0, slot_id))];
  const size_t need = static_cast<size_t>(start_pos + seqlen);
  if (need > sc.size()) {
    sc.resize(std::max(need, sc.size() * 2), kDeadToken);
  }
  for (int t = 0; t < seqlen; ++t) {
    const int32_t tid = input_ids[t];
    const bool alive = (token_mask == nullptr) || (token_mask[t] != 0);
    if (!alive || tid < 0 || tid >= Config::kVocabSize) {
      sc[static_cast<size_t>(start_pos + t)] = kDeadToken;
    } else {
      sc[static_cast<size_t>(start_pos + t)] = token_map[static_cast<size_t>(tid)];
    }
  }

  for (int t = 0; t < seqlen; ++t) {
    const int pos = start_pos + t;
    int64_t tok[kMaxNgram];
    bool blocked = false;
    for (int shift = 0; shift < kMaxNgram; ++shift) {
      const int idx = std::max(0, pos - shift);
      const int32_t src = sc[static_cast<size_t>(idx)];
      if (pos < shift || src == kDeadToken) blocked = true;
      tok[shift] = blocked ? static_cast<int64_t>(pad_compressed_id) : static_cast<int64_t>(src);
    }

    for (int li = 0; li < kNumLayers; ++li) {
      int64_t* dst = out_hashes + (static_cast<size_t>(t) * kNumLayers + static_cast<size_t>(li)) * kHashCols;
      int64_t rolling = tok[0] * multipliers[li][0];
      int col = 0;
      for (int order = 1; order < kMaxNgram; ++order) {
        rolling ^= (tok[order] * multipliers[li][order]);
        for (int h = 0; h < kNumHeads; ++h) {
          const int64_t p = primes[li][order - 1][h];
          int64_t rem = rolling % p;
          if (rem < 0) rem += p;
          dst[col] = rem + offsets[li][col];
          ++col;
        }
      }
    }
  }
}

void EngramHostRuntime::compute_hashes_tree_slot(int slot_id, const int32_t* input_ids, const int8_t* parent,
                                                 int M, int start_pos, int64_t* out_hashes) const {
  const size_t sid = (slot_id >= 0 && static_cast<size_t>(slot_id) < slot_caches.size())
                         ? static_cast<size_t>(slot_id)
                         : 0u;
  const auto& sc = slot_caches[sid];
  int32_t comp_node[Config::kMaxSpecWindow];
  for (int u = 0; u < M; ++u) {
    const int32_t tid = input_ids[u];
    comp_node[u] = (tid >= 0 && tid < Config::kVocabSize) ? token_map[static_cast<size_t>(tid)] : kDeadToken;
  }

  for (int u = 0; u < M; ++u) {
    int64_t tok[kMaxNgram];
    bool blocked = false;
    int cur_node = u;
    int hist_pos = start_pos - 1;
    for (int shift = 0; shift < kMaxNgram; ++shift) {
      int32_t src = kDeadToken;
      if (cur_node >= 0) {
        src = comp_node[cur_node];
        cur_node = static_cast<int>(parent[cur_node]);
      } else {
        if (hist_pos >= 0 && static_cast<size_t>(hist_pos) < sc.size()) {
          src = sc[static_cast<size_t>(hist_pos)];
        } else {
          blocked = true;
        }
        --hist_pos;
      }
      if (src == kDeadToken) blocked = true;
      tok[shift] = blocked ? static_cast<int64_t>(pad_compressed_id) : static_cast<int64_t>(src);
    }

    for (int li = 0; li < kNumLayers; ++li) {
      int64_t* dst = out_hashes + (static_cast<size_t>(u) * kNumLayers + static_cast<size_t>(li)) * kHashCols;
      int64_t rolling = tok[0] * multipliers[li][0];
      int col = 0;
      for (int order = 1; order < kMaxNgram; ++order) {
        rolling ^= (tok[order] * multipliers[li][order]);
        for (int h = 0; h < kNumHeads; ++h) {
          const int64_t p = primes[li][order - 1][h];
          int64_t rem = rolling % p;
          if (rem < 0) rem += p;
          dst[col] = rem + offsets[li][col];
          ++col;
        }
      }
    }
  }
}

void EngramHostRuntime::commit_tokens_slot(int slot_id, const int32_t* accepted_ids, int n_acc, int start_pos) {
  ensure_slot(slot_id);
  auto& sc = slot_caches[static_cast<size_t>(std::max(0, slot_id))];
  const size_t need = static_cast<size_t>(start_pos + n_acc);
  if (need > sc.size()) {
    sc.resize(std::max(need, sc.size() * 2), kDeadToken);
  }
  for (int i = 0; i < n_acc; ++i) {
    const int32_t tid = accepted_ids[i];
    sc[static_cast<size_t>(start_pos + i)] =
        (tid >= 0 && tid < Config::kVocabSize) ? token_map[static_cast<size_t>(tid)] : kDeadToken;
  }
}

void EngramHostRuntime::gather_dequant_f32(int li, const int64_t* hashes_all_layers,
                                           int seqlen, float* out_f32) const {
  if (seqlen <= 0) return;
  const uint8_t* W = weight_fp8[li];
  const uint8_t* S = scale_e8m0[li];
  const int64_t max_rows = num_embeddings[li];

#if defined(__linux__)
  if (use_pread_mode && weight_fd[li] >= 0 && scale_fd[li] >= 0) {
    thread_local LinuxEngramBatchReader reader;
    reader.gather_range_ssd(*this, li, hashes_all_layers, 0, seqlen,
                            [&](int t, int c, const uint8_t* w, const uint8_t* s) {
                              float* dst = out_f32 + static_cast<size_t>(t) * kOutDim + static_cast<size_t>(c) * kHeadDim;
                              dequant_row_f32(w, s, dst);
                            });
    return;
  }
#endif

  for (int t = 0; t < seqlen; ++t) {
    const int64_t* hrow = hashes_all_layers + (static_cast<size_t>(t) * kNumLayers + static_cast<size_t>(li)) * kHashCols;
    float* dst_tok = out_f32 + static_cast<size_t>(t) * kOutDim;

    for (int c = 0; c < kHashCols; ++c) {
      int64_t row_id = hrow[c];
      if (row_id < 0 || row_id >= max_rows) row_id = 0;
      const uint8_t* w = W + static_cast<size_t>(row_id) * kHeadDim;
      const uint8_t* s = S + static_cast<size_t>(row_id) * kScaleCols;
      dequant_row_f32(w, s, dst_tok + static_cast<size_t>(c) * kHeadDim);
    }
  }
}

void EngramHostRuntime::gather_dequant_f16_range(int li, const int64_t* hashes_all_layers,
                                                 int t_begin, int t_end, uint16_t* out_f16) const {
  if (t_begin >= t_end) return;
  const uint8_t* W = weight_fp8[li];
  const uint8_t* S = scale_e8m0[li];
  const int64_t max_rows = num_embeddings[li];

  auto run_slice = [&](int tb, int te) {
#if defined(__linux__)
    if (use_pread_mode && weight_fd[li] >= 0 && scale_fd[li] >= 0) {
      thread_local LinuxEngramBatchReader reader;
      reader.gather_range_ssd(*this, li, hashes_all_layers, tb, te,
                              [&](int t, int c, const uint8_t* w, const uint8_t* s) {
                                uint16_t* dst =
                                    out_f16 + static_cast<size_t>(t) * kOutDim + static_cast<size_t>(c) * kHeadDim;
                                dequant_row_f16(w, s, dst);
                              });
      return;
    }
#endif
    for (int t = tb; t < te; ++t) {
      const int64_t* hrow =
          hashes_all_layers + (static_cast<size_t>(t) * kNumLayers + static_cast<size_t>(li)) * kHashCols;
      uint16_t* dst_tok = out_f16 + static_cast<size_t>(t) * kOutDim;

#if VXDS_ENGRAM_AVX2
      for (int c = 0; c < kHashCols; ++c) {
        int64_t rid = hrow[c];
        if (rid < 0 || rid >= max_rows) rid = 0;
        const char* wp = reinterpret_cast<const char*>(W + static_cast<size_t>(rid) * kHeadDim);
        const char* sp = reinterpret_cast<const char*>(S + static_cast<size_t>(rid) * kScaleCols);
        _mm_prefetch(sp, _MM_HINT_T0);
        _mm_prefetch(wp + 0, _MM_HINT_T0);
        _mm_prefetch(wp + 64, _MM_HINT_T0);
        _mm_prefetch(wp + 128, _MM_HINT_T0);
        _mm_prefetch(wp + 192, _MM_HINT_T0);
      }
#endif

      for (int c = 0; c < kHashCols; ++c) {
        int64_t row_id = hrow[c];
        if (row_id < 0 || row_id >= max_rows) row_id = 0;
        const uint8_t* w = W + static_cast<size_t>(row_id) * kHeadDim;
        const uint8_t* s = S + static_cast<size_t>(row_id) * kScaleCols;
        dequant_row_f16(w, s, dst_tok + static_cast<size_t>(c) * kHeadDim);
      }
    }
  };

  // Pack #DS3: Parallelize prefill Engram gather across threads:
  //   - When seccomp blocks io_uring (`use_pread_mode && !use_io_uring`), QD=1 synchronous pread stalls prefill;
  //     fanning across up to 16 threads restores QD=16 NVMe/page-cache parallelism!
  //   - In RAM/mmap mode (`!use_pread_mode`), fanning >= 64 tokens across up to 8 threads accelerates AVX2 dequant.
  const int n_tok = t_end - t_begin;
  int n_th = 1;
#if defined(__linux__)
  if (use_pread_mode && !use_io_uring && weight_fd[li] >= 0 && scale_fd[li] >= 0 && n_tok >= 16) {
    n_th = std::min(16, (n_tok + 7) / 8);
  } else
#endif
  if (!use_pread_mode && n_tok >= 64) {
    n_th = std::min(8, n_tok / 32);
  }
  if (n_th <= 1) {
    run_slice(t_begin, t_end);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(n_th - 1));
  for (int ti = 1; ti < n_th; ++ti) {
    const int s0 = t_begin + (ti * n_tok) / n_th;
    const int s1 = t_begin + ((ti + 1) * n_tok) / n_th;
    if (s0 < s1) {
      workers.emplace_back([&, s0, s1]() { run_slice(s0, s1); });
    }
  }
  run_slice(t_begin, t_begin + n_tok / n_th);
  for (auto& th : workers) th.join();
}

void EngramHostRuntime::gather_dequant_f16(int li, const int64_t* hashes_all_layers,
                                           int seqlen, uint16_t* out_f16) const {
  gather_dequant_f16_range(li, hashes_all_layers, 0, seqlen, out_f16);
}

}  // namespace vx::ds41
