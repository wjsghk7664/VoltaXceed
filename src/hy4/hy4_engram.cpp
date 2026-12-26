// SPDX-License-Identifier: MIT
#include "hy4/hy4_engram.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <thread>
#include <utility>

#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
#include <immintrin.h>
#define VXHY4_ENGRAM_AVX2 1
#else
#define VXHY4_ENGRAM_AVX2 0
#endif

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define VXHY4_HAS_IO_URING 1
#endif
#endif
#endif
#endif
#ifndef VXHY4_HAS_IO_URING
#define VXHY4_HAS_IO_URING 0
#endif

#include "core/ggml_types.h"

namespace vx::hy4 {
namespace {

#if !VXHY4_ENGRAM_AVX2
inline float fp16_to_f32_scalar(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
#endif

uint64_t detect_avail_ram_bytes() {
#if defined(__linux__)
  uint64_t ram_b = 256ULL << 30;
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long psize = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && psize > 0) {
    ram_b = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
  }
  auto clamp_cgroup = [&](const char* path) {
    if (FILE* f = std::fopen(path, "r")) {
      char buf[64] = {};
      if (std::fgets(buf, sizeof(buf), f) && std::strncmp(buf, "max", 3) != 0) {
        const unsigned long long lim = std::strtoull(buf, nullptr, 10);
        if (lim >= (1ULL << 30) && lim < ram_b) ram_b = static_cast<uint64_t>(lim);
      }
      std::fclose(f);
    }
  };
  clamp_cgroup("/sys/fs/cgroup/memory.max");
  clamp_cgroup("/sys/fs/cgroup/memory/memory.limit_in_bytes");
  return ram_b;
#else
  return 128ULL << 30;
#endif
}

#if defined(__linux__)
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

bool probe_io_uring_ok() {
#if VXHY4_HAS_IO_URING
  struct io_uring_params p {};
  const int fd = static_cast<int>(::syscall(__NR_io_uring_setup, 8u, &p));
  if (fd >= 0) {
    ::close(fd);
    return true;
  }
#endif
  return false;
}

struct Hy4LinuxBatchReader {
  static constexpr uint64_t kAlign = 4096ULL;
  std::vector<uint8_t> aligned_buf;
  uint8_t* bounce = nullptr;
  size_t bounce_cap = 0;

  ~Hy4LinuxBatchReader() {
    if (bounce) {
      std::free(bounce);
      bounce = nullptr;
    }
  }

  void ensure_bounce(size_t need) {
    if (need <= bounce_cap && bounce) return;
    if (bounce) std::free(bounce);
    const size_t sz = ((need + kAlign - 1) / kAlign) * kAlign;
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kAlign, sz) == 0) {
      bounce = static_cast<uint8_t*>(ptr);
      bounce_cap = sz;
    } else {
      bounce = nullptr;
      bounce_cap = 0;
    }
  }

  bool read_rows(int fd, int direct_fd, bool use_direct, bool use_uring,
                 uint64_t base_off, const uint64_t* row_offs, int count,
                 uint8_t* out_rows) {
    (void)use_uring;  // Raw pread / O_DIRECT batching; io_uring fast path below when enabled.
    constexpr size_t kRowB = static_cast<size_t>(Hy4EngramHostRuntime::kQ8RowBytes);
    if (use_direct && direct_fd >= 0) {
      ensure_bounce(static_cast<size_t>(count) * 8192u);
      if (bounce) {
#if VXHY4_HAS_IO_URING
        if (use_uring && count >= 4 && count <= 512) {
          struct io_uring_params p {};
          const int ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, 64u, &p));
          if (ring_fd >= 0) {
            const size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
            const size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
            const size_t sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
            auto* sq_ptr = static_cast<uint8_t*>(
                ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING));
            auto* cq_ptr = static_cast<uint8_t*>(
                ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING));
            auto* sqes = static_cast<struct io_uring_sqe*>(
                ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
            if (sq_ptr != MAP_FAILED && cq_ptr != MAP_FAILED && sqes != MAP_FAILED) {
              auto* sq_tail = reinterpret_cast<uint32_t*>(sq_ptr + p.sq_off.tail);
              auto* sq_mask = reinterpret_cast<uint32_t*>(sq_ptr + p.sq_off.ring_mask);
              auto* sq_arr = reinterpret_cast<uint32_t*>(sq_ptr + p.sq_off.array);
              auto* cq_head = reinterpret_cast<uint32_t*>(cq_ptr + p.cq_off.head);
              auto* cq_tail = reinterpret_cast<uint32_t*>(cq_ptr + p.cq_off.tail);
              auto* cq_mask = reinterpret_cast<uint32_t*>(cq_ptr + p.cq_off.ring_mask);
              auto* cqes = reinterpret_cast<struct io_uring_cqe*>(cq_ptr + p.cq_off.cqes);

              bool all_ok = true;
              const int max_b = static_cast<int>(std::min<uint32_t>(p.sq_entries, 64u));
              for (int base = 0; base < count && all_ok; base += max_b) {
                const int n = std::min(max_b, count - base);
                uint32_t tail = *sq_tail;
                for (int i = 0; i < n; ++i) {
                  const uint64_t raw_off = base_off + row_offs[base + i];
                  const uint64_t al_off = raw_off & ~(kAlign - 1ULL);
                  const uint32_t intra = static_cast<uint32_t>(raw_off - al_off);
                  const uint32_t al_len = static_cast<uint32_t>(((intra + kRowB + kAlign - 1ULL) / kAlign) * kAlign);
                  const uint32_t idx = tail & *sq_mask;
                  std::memset(&sqes[idx], 0, sizeof(struct io_uring_sqe));
                  sqes[idx].opcode = IORING_OP_READ;
                  sqes[idx].fd = direct_fd;
                  sqes[idx].off = al_off;
                  sqes[idx].addr = reinterpret_cast<uint64_t>(bounce + static_cast<size_t>(i) * 8192u);
                  sqes[idx].len = al_len;
                  sqes[idx].user_data = static_cast<uint64_t>(i);
                  sq_arr[idx] = idx;
                  ++tail;
                }
                __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
                const long rc = ::syscall(__NR_io_uring_enter, ring_fd, static_cast<uint32_t>(n),
                                          static_cast<uint32_t>(n), IORING_ENTER_GETEVENTS, nullptr, 0);
                if (rc < 0) {
                  all_ok = false;
                  break;
                }
                int got = 0;
                uint32_t head = *cq_head;
                while (got < n) {
                  const uint32_t ct = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                  if (head == ct) {
                    const long rc2 = ::syscall(__NR_io_uring_enter, ring_fd, 0u,
                                               static_cast<uint32_t>(n - got), IORING_ENTER_GETEVENTS, nullptr, 0);
                    if (rc2 < 0) { all_ok = false; break; }
                    continue;
                  }
                  const auto& cqe = cqes[head & *cq_mask];
                  const int idx_i = static_cast<int>(cqe.user_data);
                  if (cqe.res < static_cast<int32_t>(kRowB) || idx_i < 0 || idx_i >= n) {
                    all_ok = false;
                  } else {
                    const uint64_t raw_off = base_off + row_offs[base + idx_i];
                    const uint32_t intra = static_cast<uint32_t>(raw_off & (kAlign - 1ULL));
                    std::memcpy(out_rows + static_cast<size_t>(base + idx_i) * kRowB,
                                bounce + static_cast<size_t>(idx_i) * 8192u + intra, kRowB);
                  }
                  ++head;
                  ++got;
                }
                __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
              }
              ::munmap(sqes, sqes_sz);
              ::munmap(cq_ptr, cq_sz);
              ::munmap(sq_ptr, sq_sz);
              ::close(ring_fd);
              if (all_ok) return true;
            } else {
              if (sq_ptr != MAP_FAILED) ::munmap(sq_ptr, sq_sz);
              if (cq_ptr != MAP_FAILED) ::munmap(cq_ptr, cq_sz);
              if (sqes != MAP_FAILED) ::munmap(sqes, sqes_sz);
              ::close(ring_fd);
            }
          }
        }
#endif
        for (int i = 0; i < count; ++i) {
          const uint64_t raw_off = base_off + row_offs[i];
          const uint64_t al_off = raw_off & ~(kAlign - 1ULL);
          const uint32_t intra = static_cast<uint32_t>(raw_off - al_off);
          const uint32_t al_len = static_cast<uint32_t>(((intra + kRowB + kAlign - 1ULL) / kAlign) * kAlign);
          if (pread_exact(direct_fd, bounce, al_len, al_off)) {
            std::memcpy(out_rows + static_cast<size_t>(i) * kRowB, bounce + intra, kRowB);
          } else if (fd >= 0 && pread_exact(fd, out_rows + static_cast<size_t>(i) * kRowB, kRowB, raw_off)) {
            // fallback succeeded
          } else {
            return false;
          }
        }
        return true;
      }
    }
    if (fd < 0) return false;
    for (int i = 0; i < count; ++i) {
      if (!pread_exact(fd, out_rows + static_cast<size_t>(i) * kRowB, kRowB, base_off + row_offs[i])) {
        return false;
      }
    }
    return true;
  }
};
#endif

}  // namespace

Hy4EngramHostRuntime::~Hy4EngramHostRuntime() { close_fds(); }

Hy4EngramHostRuntime::Hy4EngramHostRuntime(Hy4EngramHostRuntime&& other) noexcept {
  *this = std::move(other);
}

Hy4EngramHostRuntime& Hy4EngramHostRuntime::operator=(Hy4EngramHostRuntime&& other) noexcept {
  if (this == &other) return *this;
  close_fds();
  token_map = std::move(other.token_map);
  pad_token_id = other.pad_token_id;
  image_token_id = other.image_token_id;
  pad_compressed_id = other.pad_compressed_id;
  layer_ids = other.layer_ids;
  multipliers = other.multipliers;
  primes = other.primes;
  offsets = other.offsets;
  total_rows = other.total_rows;
  mapped_file = std::move(other.mapped_file);
  table_q8_base = other.table_q8_base;
  table_fd = other.table_fd;
  direct_fd = other.direct_fd;
  table_file_off = other.table_file_off;
  use_pread_mode = other.use_pread_mode;
  use_direct_io = other.use_direct_io;
  use_io_uring = other.use_io_uring;
  owned_q8_table = std::move(other.owned_q8_table);
  slot_tokens = std::move(other.slot_tokens);
  slot_is_embd = std::move(other.slot_is_embd);
  initialized = other.initialized;

  other.table_q8_base = nullptr;
  other.table_fd = -1;
  other.direct_fd = -1;
  other.initialized = false;
  return *this;
}

void Hy4EngramHostRuntime::close_fds() {
#if defined(__linux__)
  if (direct_fd >= 0) {
    ::close(direct_fd);
    direct_fd = -1;
  }
  if (table_fd >= 0) {
    ::close(table_fd);
    table_fd = -1;
  }
#endif
  mapped_file.reset();
  table_q8_base = nullptr;
}

bool Hy4EngramHostRuntime::init_from_gguf(const gguf::ModelFiles& core_mf,
                                          const std::filesystem::path& engram_gguf_path,
                                          int max_slots,
                                          std::string* err) {
  close_fds();
  initialized = false;
  namespace fs = std::filesystem;

  fs::path ep = engram_gguf_path;
  if (ep.empty()) {
    if (const char* env_p = std::getenv("VX_HY4_ENGRAM_PATH"); env_p && *env_p) {
      ep = env_p;
    }
  }
  std::error_code ec;
  if (ep.empty()) {
    std::string fname = "Hy4.1-flash-Engram-Q8_0.gguf";
    if (const auto* ef = core_mf.kv("hy_v4_flash.engram.file"); ef && ef->type == gguf::ValueType::STRING && !ef->s.empty()) {
      fname = ef->s;
    }
    const fs::path base_dir = core_mf.shards().empty() ? fs::path() : core_mf.shards().front().path.parent_path();
    const std::array<fs::path, 4> cands = {
        base_dir / fname,
        base_dir / "Hy4.1-flash-Engram-Q8_0.gguf",
        base_dir.parent_path() / "VX-Hy4.1-flash-Shared" / fname,
        base_dir.parent_path() / "VX-Hy4.1-flash-Shared" / "Hy4.1-flash-Engram-Q8_0.gguf",
    };
    for (const auto& cand : cands) {
      if (!cand.empty() && fs::exists(cand, ec)) {
        ep = cand;
        break;
      }
    }
  }
  if (ep.empty() || !fs::exists(ep, ec)) {
    if (err) *err = "Hy4.1-flash Engram GGUF not found (expected Hy4.1-flash-Engram-Q8_0.gguf)";
    return false;
  }

  // Open Engram GGUF header via ModelFiles (mmap or inspect metadata)
  std::unique_ptr<gguf::ModelFiles> emf_holder;
  try {
    emf_holder = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(ep));
  } catch (const std::exception& e) {
    if (err) *err = std::string("failed to open Engram GGUF: ") + e.what();
    return false;
  }
  const gguf::ModelFiles& emf = *emf_holder;

  auto find_kv = [&](const char* key) -> const gguf::Value* {
    if (const auto* v = core_mf.kv(key)) return v;
    return emf.kv(key);
  };

  // Load token_map, pad_id, image_id, multipliers, head_vocab_sizes (primes), head_offsets
  const auto* tm = find_kv("hy_v4_flash.engram.token_map");
  if (!tm || tm->type != gguf::ValueType::ARRAY || tm->ints.empty()) {
    if (err) *err = "missing hy_v4_flash.engram.token_map metadata";
    return false;
  }
  token_map.resize(tm->ints.size());
  for (size_t i = 0; i < tm->ints.size(); ++i) {
    token_map[i] = static_cast<int32_t>(tm->ints[i]);
  }
  if (const auto* pv = find_kv("hy_v4_flash.engram.pad_token_id"); pv && pv->is_int()) {
    pad_token_id = static_cast<int32_t>(pv->as_int());
  }
  if (const auto* iv = find_kv("hy_v4_flash.ple.image_token_id"); iv && iv->is_int()) {
    image_token_id = static_cast<int32_t>(iv->as_int());
  }
  pad_compressed_id = (pad_token_id >= 0 && static_cast<size_t>(pad_token_id) < token_map.size())
                          ? token_map[static_cast<size_t>(pad_token_id)]
                          : 0;

  if (const auto* lv = find_kv("hy_v4_flash.ple.layers"); lv && lv->ints.size() == kNumLayers) {
    for (int i = 0; i < kNumLayers; ++i) layer_ids[static_cast<size_t>(i)] = static_cast<int>(lv->ints[static_cast<size_t>(i)]);
  }
  const auto* mv = find_kv("hy_v4_flash.ple.layer_multipliers");
  const auto* hv = find_kv("hy_v4_flash.ple.head_vocab_sizes");
  const auto* ov = find_kv("hy_v4_flash.ple.head_offsets");
  if (!mv || mv->ints.size() != static_cast<size_t>(kNumLayers * kNgramSize) ||
      !hv || hv->ints.size() != static_cast<size_t>(kNumLayers * kHashCols) ||
      !ov || ov->ints.size() != static_cast<size_t>(kNumLayers * kHashCols)) {
    if (err) *err = "missing or mismatched Engram hash metadata arrays (multipliers/head_vocab_sizes/head_offsets)";
    return false;
  }
  for (int l = 0; l < kNumLayers; ++l) {
    for (int o = 0; o < kNgramSize; ++o) {
      multipliers[static_cast<size_t>(l)][static_cast<size_t>(o)] =
          static_cast<uint64_t>(mv->ints[static_cast<size_t>(l * kNgramSize + o)]);
    }
    for (int c = 0; c < kHashCols; ++c) {
      primes[static_cast<size_t>(l)][static_cast<size_t>(c)] =
          static_cast<uint64_t>(hv->ints[static_cast<size_t>(l * kHashCols + c)]);
      offsets[static_cast<size_t>(l)][static_cast<size_t>(c)] =
          static_cast<uint64_t>(ov->ints[static_cast<size_t>(l * kHashCols + c)]);
    }
  }

  const auto* tbl = emf.tensor("per_layer_token_embd.weight");
  if (!tbl || tbl->shape.size() < 2 || tbl->shape[0] != kHeadDim ||
      tbl->type != static_cast<uint32_t>(GgmlType::Q8_0)) {
    if (err) *err = "Engram GGUF missing valid Q8_0 per_layer_token_embd.weight [96, N]";
    return false;
  }
  total_rows = tbl->shape[1];
  table_file_off = tbl->abs_offset;

  // Decide Mode A (mmap) vs Mode B (Linux pread/O_DIRECT/io_uring)
  bool force_ssd = false;
  bool force_mmap = false;
  bool want_direct = false;
  if (const char* env = std::getenv("VX_HY4_ENGRAM_IO"); env && *env) {
    if (std::strcmp(env, "ssd") == 0 || std::strcmp(env, "pread") == 0) force_ssd = true;
    else if (std::strcmp(env, "direct") == 0) { force_ssd = true; want_direct = true; }
    else if (std::strcmp(env, "mmap") == 0 || std::strcmp(env, "ram") == 0) force_mmap = true;
  }
  if (const char* env_d = std::getenv("VX_HY4_ENGRAM_DIRECT"); env_d && *env_d && std::atoi(env_d) != 0) {
    want_direct = true;
  }
  const uint64_t ram_b = detect_avail_ram_bytes();
  // Auto-select Mode B on Linux when host RAM < 96 GiB (table is 62.7 GiB), Mode A otherwise.
#if defined(__linux__)
  use_pread_mode = force_ssd || (!force_mmap && ram_b < (96ULL << 30));
  if (use_pread_mode) {
    const std::string pstr = platform::path_to_utf8(ep);
    table_fd = ::open(pstr.c_str(), O_RDONLY);
    if (table_fd < 0) {
      use_pread_mode = false;
    } else {
      if (want_direct) {
        direct_fd = ::open(pstr.c_str(), O_RDONLY | O_DIRECT);
        use_direct_io = (direct_fd >= 0);
      }
      use_io_uring = use_direct_io && probe_io_uring_ok();
    }
  }
#else
  (void)ram_b;
  (void)force_ssd;
  (void)force_mmap;
  (void)want_direct;
  use_pread_mode = false;
#endif

  if (!use_pread_mode) {
    mapped_file = std::make_unique<platform::MappedFile>(ep);
    if (!mapped_file->data() || table_file_off + total_rows * kQ8RowBytes > mapped_file->size()) {
      if (err) *err = "Engram GGUF mmap truncated or failed";
      close_fds();
      return false;
    }
#if defined(__linux__)
    (void)::madvise(const_cast<uint8_t*>(mapped_file->data()), mapped_file->size(), MADV_RANDOM);
#endif
    table_q8_base = mapped_file->data() + table_file_off;
#if defined(__linux__)
    // Pre-fault the mmap'd Engram table into page cache on high-RAM hosts (>=128 GiB) so decode/prefill
    // never stalls on random 4 KiB page faults across the 62.7 GiB table (disable via VX_HY4_ENGRAM_NOPOPULATE=1).
    const char* np_env = std::getenv("VX_HY4_ENGRAM_NOPOPULATE");
    const bool no_pop = (np_env && *np_env && std::atoi(np_env) != 0);
    if (!no_pop && ram_b >= (128ULL << 30)) {
      const size_t tbytes = static_cast<size_t>(total_rows) * kQ8RowBytes;
      (void)::madvise(const_cast<uint8_t*>(table_q8_base), tbytes, MADV_WILLNEED);
      const unsigned hw = std::thread::hardware_concurrency();
      const unsigned nthr = std::min<unsigned>(32u, std::max<unsigned>(4u, hw > 1 ? hw / 4u : 4u));
      std::vector<std::thread> workers;
      workers.reserve(nthr);
      const size_t stride = 4096u;
      const size_t chunk = (tbytes + nthr - 1u) / nthr;
      for (unsigned t = 0; t < nthr; ++t) {
        const size_t beg = static_cast<size_t>(t) * chunk;
        const size_t end = std::min(tbytes, beg + chunk);
        if (beg >= end) continue;
        workers.emplace_back([base = table_q8_base, beg, end, stride]() {
          volatile uint8_t sink = 0;
          uint8_t acc = 0;
          for (size_t off = beg; off < end; off += stride) {
            acc ^= base[off];
          }
          sink = acc;
          (void)sink;
        });
      }
      for (auto& th : workers) th.join();
    }
#endif
  }

  slot_tokens.assign(static_cast<size_t>(std::max(1, max_slots)), {});
  slot_is_embd.assign(static_cast<size_t>(std::max(1, max_slots)), {});
  initialized = true;
  return true;
}

bool Hy4EngramHostRuntime::init_synthetic(
    std::vector<int32_t> tok_map,
    int32_t pad_id,
    int32_t img_id,
    const std::array<std::array<uint64_t, kNgramSize>, kNumLayers>& mults,
    const std::array<std::array<uint64_t, kHashCols>, kNumLayers>& prms,
    const std::array<std::array<uint64_t, kHashCols>, kNumLayers>& offs,
    std::vector<uint8_t> q8_table,
    uint64_t n_rows,
    int max_slots) {
  close_fds();
  token_map = std::move(tok_map);
  pad_token_id = pad_id;
  image_token_id = img_id;
  pad_compressed_id = (pad_id >= 0 && static_cast<size_t>(pad_id) < token_map.size())
                          ? token_map[static_cast<size_t>(pad_id)]
                          : 0;
  multipliers = mults;
  primes = prms;
  offsets = offs;
  total_rows = n_rows;
  owned_q8_table = std::move(q8_table);
  table_q8_base = owned_q8_table.empty() ? nullptr : owned_q8_table.data();
  use_pread_mode = false;
  use_direct_io = false;
  use_io_uring = false;
  slot_tokens.assign(static_cast<size_t>(std::max(1, max_slots)), {});
  slot_is_embd.assign(static_cast<size_t>(std::max(1, max_slots)), {});
  initialized = (table_q8_base != nullptr && owned_q8_table.size() >= total_rows * kQ8RowBytes);
  return initialized;
}

void Hy4EngramHostRuntime::ensure_slot(int slot_id) {
  if (slot_id < 0) return;
  if (static_cast<size_t>(slot_id) >= slot_tokens.size()) {
    slot_tokens.resize(static_cast<size_t>(slot_id) + 1);
    slot_is_embd.resize(static_cast<size_t>(slot_id) + 1);
  }
}

void Hy4EngramHostRuntime::reset_slot(int slot_id) {
  if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_tokens.size()) return;
  slot_tokens[static_cast<size_t>(slot_id)].clear();
  slot_is_embd[static_cast<size_t>(slot_id)].clear();
}

void Hy4EngramHostRuntime::rollback_slot_to(int slot_id, int new_pos) {
  if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_tokens.size()) return;
  const size_t n = static_cast<size_t>(std::max(0, new_pos));
  if (slot_tokens[static_cast<size_t>(slot_id)].size() > n) {
    slot_tokens[static_cast<size_t>(slot_id)].resize(n);
    slot_is_embd[static_cast<size_t>(slot_id)].resize(n);
  }
}

int32_t Hy4EngramHostRuntime::compress_token(int32_t raw_tok) const {
  if (raw_tok < 0 || static_cast<size_t>(raw_tok) >= token_map.size()) return kDeadToken;
  if (raw_tok == pad_token_id || raw_tok == image_token_id) return kDeadToken;
  return token_map[static_cast<size_t>(raw_tok)];
}

void Hy4EngramHostRuntime::commit_tokens_slot(int slot_id, const int32_t* tokens, int n, int start_pos,
                                              const uint8_t* is_embd) {
  if (slot_id < 0 || n <= 0 || !tokens) return;
  ensure_slot(slot_id);
  auto& st = slot_tokens[static_cast<size_t>(slot_id)];
  auto& se = slot_is_embd[static_cast<size_t>(slot_id)];
  const size_t end_pos = static_cast<size_t>(std::max(0, start_pos)) + static_cast<size_t>(n);
  if (st.size() < end_pos) {
    st.resize(end_pos, pad_token_id);
    se.resize(end_pos, uint8_t{0});
  }
  for (int i = 0; i < n; ++i) {
    const size_t p = static_cast<size_t>(start_pos + i);
    st[p] = tokens[i];
    se[p] = is_embd ? is_embd[i] : uint8_t{0};
  }
}

void Hy4EngramHostRuntime::compute_hashes_slot(int slot_id, const int32_t* tokens, int M, int start_pos,
                                               const uint8_t* is_embd,
                                               int64_t* out_ids_4xMx16,
                                               float* out_valid_M,
                                               bool preview_only) {
  ensure_slot(slot_id);
  const auto& st = slot_tokens[static_cast<size_t>(slot_id)];
  const auto& se = slot_is_embd[static_cast<size_t>(slot_id)];

  auto get_comp = [&](int pos) -> int32_t {
    if (pos < 0) return kDeadToken;
    if (pos >= start_pos && pos < start_pos + M) {
      const int idx = pos - start_pos;
      if (is_embd && is_embd[idx]) return kDeadToken;
      return compress_token(tokens[idx]);
    }
    if (static_cast<size_t>(pos) < st.size()) {
      if (se[static_cast<size_t>(pos)]) return kDeadToken;
      return compress_token(st[static_cast<size_t>(pos)]);
    }
    return kDeadToken;
  };

  for (int i = 0; i < M; ++i) {
    const int pos = start_pos + i;
    const int32_t c0 = get_comp(pos);
    const bool dead = (c0 == kDeadToken);
    out_valid_M[i] = dead ? 0.0f : 1.0f;

    uint64_t toks[kNgramSize];
    toks[0] = static_cast<uint64_t>(dead ? pad_compressed_id : c0);
    for (int s = 1; s < kNgramSize; ++s) {
      const int32_t cs = get_comp(pos - s);
      toks[s] = static_cast<uint64_t>(cs == kDeadToken ? pad_compressed_id : cs);
    }

    for (int el = 0; el < kNumLayers; ++el) {
      const auto& mult = multipliers[static_cast<size_t>(el)];
      const auto& prm = primes[static_cast<size_t>(el)];
      const auto& off = offsets[static_cast<size_t>(el)];
      int64_t* dst = out_ids_4xMx16 + (static_cast<size_t>(el) * static_cast<size_t>(M) + static_cast<size_t>(i)) * kHashCols;
      uint64_t rolling = toks[0] * mult[0];
      for (int o = 1; o < kNgramSize; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < kHeadsPerNgram; ++h) {
          const int col = (o - 1) * kHeadsPerNgram + h;
          const uint64_t row_id = (prm[static_cast<size_t>(col)] > 0)
                                      ? ((rolling % prm[static_cast<size_t>(col)]) + off[static_cast<size_t>(col)])
                                      : 0ULL;
          dst[col] = static_cast<int64_t>(row_id);
        }
      }
    }
  }

  if (!preview_only) {
    commit_tokens_slot(slot_id, tokens, M, start_pos, is_embd);
  }
}

void Hy4EngramHostRuntime::compute_hashes_batch(const int* slot_ids, const int* positions, const int32_t* tokens,
                                                const uint8_t* is_embd, int M,
                                                int64_t* out_ids_4xMx16, float* out_valid_M) const {
  for (int i = 0; i < M; ++i) {
    const int sid = slot_ids[i];
    const int pos = positions[i];
    const bool cur_embd = is_embd && is_embd[i];
    const int32_t c0 = cur_embd ? kDeadToken : compress_token(tokens[i]);
    const bool dead = (c0 == kDeadToken);
    out_valid_M[i] = dead ? 0.0f : 1.0f;

    auto lookup_prev = [&](int target_pos) -> int32_t {
      if (target_pos < 0) return kDeadToken;
      // Check earlier rows in same batch first (supports multi-token verify windows in one batch)
      for (int j = i - 1; j >= 0; --j) {
        if (slot_ids[j] == sid && positions[j] == target_pos) {
          if (is_embd && is_embd[j]) return kDeadToken;
          return compress_token(tokens[j]);
        }
      }
      if (sid >= 0 && static_cast<size_t>(sid) < slot_tokens.size()) {
        const auto& st = slot_tokens[static_cast<size_t>(sid)];
        const auto& se = slot_is_embd[static_cast<size_t>(sid)];
        if (static_cast<size_t>(target_pos) < st.size()) {
          if (se[static_cast<size_t>(target_pos)]) return kDeadToken;
          return compress_token(st[static_cast<size_t>(target_pos)]);
        }
      }
      return kDeadToken;
    };

    uint64_t toks[kNgramSize];
    toks[0] = static_cast<uint64_t>(dead ? pad_compressed_id : c0);
    for (int s = 1; s < kNgramSize; ++s) {
      const int32_t cs = lookup_prev(pos - s);
      toks[s] = static_cast<uint64_t>(cs == kDeadToken ? pad_compressed_id : cs);
    }

    for (int el = 0; el < kNumLayers; ++el) {
      const auto& mult = multipliers[static_cast<size_t>(el)];
      const auto& prm = primes[static_cast<size_t>(el)];
      const auto& off = offsets[static_cast<size_t>(el)];
      int64_t* dst = out_ids_4xMx16 + (static_cast<size_t>(el) * static_cast<size_t>(M) + static_cast<size_t>(i)) * kHashCols;
      uint64_t rolling = toks[0] * mult[0];
      for (int o = 1; o < kNgramSize; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int h = 0; h < kHeadsPerNgram; ++h) {
          const int col = (o - 1) * kHeadsPerNgram + h;
          const uint64_t row_id = (prm[static_cast<size_t>(col)] > 0)
                                      ? ((rolling % prm[static_cast<size_t>(col)]) + off[static_cast<size_t>(col)])
                                      : 0ULL;
          dst[col] = static_cast<int64_t>(row_id);
        }
      }
    }
  }
}

void Hy4EngramHostRuntime::dequant_q8_0_row_96(const uint8_t* src_102b, float* dst_96f) {
  // 3 Q8_0 blocks x 32 elements = 96 floats (each block: 2-byte IEEE fp16 scale + 32 int8 qs = 34 bytes)
  for (int b = 0; b < 3; ++b) {
    const uint8_t* blk = src_102b + b * 34;
    uint16_t d_u16 = 0;
    std::memcpy(&d_u16, blk, sizeof(d_u16));
#if VXHY4_ENGRAM_AVX2
    const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_u16))));
#else
    const float d = fp16_to_f32_scalar(d_u16);
#endif
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    float* out = dst_96f + b * 32;
#if VXHY4_ENGRAM_AVX2
    const __m256 vd = _mm256_set1_ps(d);
    for (int k = 0; k < 32; k += 8) {
      const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + k));
      const __m256i q32 = _mm256_cvtepi8_epi32(q8);
      const __m256 qf = _mm256_cvtepi32_ps(q32);
      _mm256_storeu_ps(out + k, _mm256_mul_ps(qf, vd));
    }
#else
    for (int k = 0; k < 32; ++k) {
      out[k] = static_cast<float>(qs[k]) * d;
    }
#endif
  }
}

void Hy4EngramHostRuntime::gather_dequant_f32(int engram_layer_idx, const int64_t* ids_4xMx16,
                                              int M, float* out_f32) const {
  if (!initialized || engram_layer_idx < 0 || engram_layer_idx >= kNumLayers || M <= 0) {
    if (out_f32 && M > 0) std::memset(out_f32, 0, static_cast<size_t>(M) * kRowDim * sizeof(float));
    return;
  }
  const int64_t* ids = ids_4xMx16 + static_cast<size_t>(engram_layer_idx) * static_cast<size_t>(M) * kHashCols;
  const int n_lookups = M * kHashCols;

#if defined(__linux__)
  if (use_pread_mode && table_fd >= 0) {
    thread_local Hy4LinuxBatchReader reader;
    std::vector<uint64_t> row_offs(static_cast<size_t>(n_lookups), 0ULL);
    std::vector<uint8_t> raw_buf(static_cast<size_t>(n_lookups) * kQ8RowBytes, 0);
    for (int i = 0; i < n_lookups; ++i) {
      const uint64_t rid = (ids[i] >= 0 && static_cast<uint64_t>(ids[i]) < total_rows)
                               ? static_cast<uint64_t>(ids[i])
                               : 0ULL;
      row_offs[static_cast<size_t>(i)] = rid * kQ8RowBytes;
    }
    if (reader.read_rows(table_fd, direct_fd, use_direct_io, use_io_uring,
                         table_file_off, row_offs.data(), n_lookups, raw_buf.data())) {
      for (int i = 0; i < n_lookups; ++i) {
        dequant_q8_0_row_96(raw_buf.data() + static_cast<size_t>(i) * kQ8RowBytes,
                            out_f32 + static_cast<size_t>(i) * kHeadDim);
      }
      return;
    }
  }
#endif

  if (!table_q8_base) {
    std::memset(out_f32, 0, static_cast<size_t>(M) * kRowDim * sizeof(float));
    return;
  }
  auto run_range = [&](int beg, int end) {
    for (int i = beg; i < end; ++i) {
#if VXHY4_ENGRAM_AVX2
      if (i + 8 < end) {
        const int64_t next_id = ids[i + 8];
        const uint64_t next_rid = (next_id >= 0 && static_cast<uint64_t>(next_id) < total_rows)
                                      ? static_cast<uint64_t>(next_id)
                                      : 0ULL;
        _mm_prefetch(reinterpret_cast<const char*>(table_q8_base + next_rid * kQ8RowBytes), _MM_HINT_T0);
      }
#endif
      const uint64_t rid = (ids[i] >= 0 && static_cast<uint64_t>(ids[i]) < total_rows)
                               ? static_cast<uint64_t>(ids[i])
                               : 0ULL;
      dequant_q8_0_row_96(table_q8_base + rid * kQ8RowBytes,
                          out_f32 + static_cast<size_t>(i) * kHeadDim);
    }
  };
  if (n_lookups >= 512) {
    const int nthr = 8;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nthr));
    const int step = (n_lookups + nthr - 1) / nthr;
    for (int t = 0; t < nthr; ++t) {
      const int b = t * step;
      const int e = std::min(n_lookups, b + step);
      if (b < e) workers.emplace_back(run_range, b, e);
    }
    for (auto& th : workers) th.join();
  } else {
    run_range(0, n_lookups);
  }
}

void Hy4EngramHostRuntime::gather_dequant_f32_range(int engram_layer_idx, const int64_t* ids_4xMx16,
                                                    int M, int m_begin, int m_end, float* out_f32) const {
  if (!initialized || engram_layer_idx < 0 || engram_layer_idx >= kNumLayers || m_begin >= m_end || M <= 0) return;
  if (use_pread_mode) {
    if (m_begin == 0 && m_end == M) gather_dequant_f32(engram_layer_idx, ids_4xMx16, M, out_f32);
    return;
  }
  const int64_t* ids = ids_4xMx16 + static_cast<size_t>(engram_layer_idx) * static_cast<size_t>(M) * kHashCols;
  const int i0 = m_begin * kHashCols;
  const int i1 = m_end * kHashCols;
  for (int i = i0; i < i1; ++i) {
    const uint64_t rid = (ids[i] >= 0 && static_cast<uint64_t>(ids[i]) < total_rows)
                             ? static_cast<uint64_t>(ids[i])
                             : 0ULL;
    dequant_q8_0_row_96(table_q8_base + rid * kQ8RowBytes,
                        out_f32 + static_cast<size_t>(i) * kHeadDim);
  }
}

std::string Hy4EngramHostRuntime::mode_summary() const {
  if (!initialized) return "disabled";
  if (use_pread_mode) {
    return std::format("Mode B ({}{}, 0 VRAM, {} rows)",
                       use_io_uring ? "io_uring+" : "pread+",
                       use_direct_io ? "O_DIRECT" : "buffered",
                       total_rows);
  }
  return std::format("Mode A (mmap+AVX2, 0 VRAM, {} rows)", total_rows);
}

}  // namespace vx::hy4
