#include "ds41/ds41_expert_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef __linux__
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "ds41/ds41_cpu_moe.h"
#include "ds41/ds41_kernels.cuh"
#include "gpu/green_ctx.cuh"
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_ds41_sm90.h"
#endif
#include "platform/ram_probe.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace vx::ds41 {

namespace {

std::atomic<int> g_runtime_tail_skip{-1};

// Per-GpuExpertPool optional CUDA 12.5+ Green Context auxiliary stream owner (opt-in via VX_GREEN_CTX=1|auto).
// Keyed by `const GpuExpertPool*` so multi-GPU / multi-pool instances stay completely isolated and every
// entry is deterministically destroyed and erased inside `GpuExpertPool::shutdown()` (zero exit-time CUDA state).
struct PoolGreenCtxState {
  std::unique_ptr<vx::gpu::GreenCtxPartition> part;
  bool h2d_green = false;
  bool promo_green = false;
};

struct PoolGreenCtxRegistry {
  std::mutex mu;
  std::unordered_map<const GpuExpertPool*, PoolGreenCtxState> by_pool;

  static PoolGreenCtxRegistry& instance() {
    static PoolGreenCtxRegistry reg;
    return reg;
  }
};

inline bool create_pool_aux_stream(const GpuExpertPool* pool, int dev, bool is_promo,
                                   cudaStream_t* out_stream) {
  if (!out_stream) return false;
  *out_stream = nullptr;
  // Keep default behavior 100% unchanged when VX_GREEN_CTX is unset or 0; opt in on VX_GREEN_CTX=1|auto.
  const auto gmode = vx::gpu::env_green_ctx_mode(vx::gpu::GreenCtxMode::Off);
  if (gmode != vx::gpu::GreenCtxMode::Off) {
    auto& reg = PoolGreenCtxRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto& st = reg.by_pool[pool];
    if (!st.part) {
      st.part = std::make_unique<vx::gpu::GreenCtxPartition>();
      (void)st.part->init(dev, gmode);
    }
    if (st.part->active()) {
      bool is_green = false;
      if (st.part->create_aux_stream(out_stream, &is_green) && *out_stream != nullptr) {
        if (is_promo) st.promo_green = is_green;
        else st.h2d_green = is_green;
        return true;
      }
    }
  }
  return cudaStreamCreateWithFlags(out_stream, cudaStreamNonBlocking) == cudaSuccess;
}

inline void destroy_pool_aux_stream(const GpuExpertPool* pool, bool is_promo, cudaStream_t& stream) {
  if (!stream) return;
  cudaStream_t s = stream;
  stream = nullptr;
  {
    auto& reg = PoolGreenCtxRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_pool.find(pool);
    if (it != reg.by_pool.end() && it->second.part) {
      bool& flag = is_promo ? it->second.promo_green : it->second.h2d_green;
      if (flag) {
        flag = false;
        it->second.part->destroy_aux_stream(s, true);
        return;
      }
    }
  }
  (void)cudaStreamDestroy(s);
}

inline void release_pool_green_ctx(const GpuExpertPool* pool) {
  std::unique_ptr<vx::gpu::GreenCtxPartition> owned;
  {
    auto& reg = PoolGreenCtxRegistry::instance();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_pool.find(pool);
    if (it != reg.by_pool.end()) {
      owned = std::move(it->second.part);
      reg.by_pool.erase(it);
    }
  }
  if (owned) owned->destroy();
}

// Scoped Linux affinity guard so cudaMallocHost staging slabs physically fault on the GPU's PCIe NUMA node.
struct ScopedGpuNumaPin {
#if defined(__linux__)
  cpu_set_t prev_{};
  bool saved_ = false;
  explicit ScopedGpuNumaPin(int numa_node) {
    if (numa_node >= 0) {
      CPU_ZERO(&prev_);
      if (pthread_getaffinity_np(pthread_self(), sizeof(prev_), &prev_) == 0) {
        if (cpu_moe_pin_current_thread_to_numa(numa_node)) saved_ = true;
      }
    }
  }
  ~ScopedGpuNumaPin() {
    if (saved_) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_), &prev_);
  }
#else
  explicit ScopedGpuNumaPin(int) {}
#endif
};

// Multi-slot lock-free 3-thread AVX2-NT parallel memcpy helper (`w1 | w3 | w2` or 3-way split).
// Up to 4 concurrent TP+EP-4 GPU ranks acquire independent slots with ZERO global mutex contention,
// pinning helpers to the GPU's physical PCIe NUMA node (e.g. NUMA 5 on 6xV100 EPYC) and using
// `_mm256_stream_si256` non-temporal stores so CpuMoePool L2/L3 caches are never evicted!
class ColdCopyPool {
 public:
  static constexpr int kNumSlots = 4;

  static ColdCopyPool& instance() {
    static ColdCopyPool pool;
    return pool;
  }

  void copy3(uint8_t* d0, const uint8_t* s0, size_t n0,
             uint8_t* d1, const uint8_t* s1, size_t n1,
             uint8_t* d2, const uint8_t* s2, size_t n2,
             int gpu_numa_node = -1, int slot_hint = 0) {
    const int base_si = slot_hint & (kNumSlots - 1);
    for (int off = 0; off < kNumSlots; ++off) {
      const int si = (base_si + off) & (kNumSlots - 1);
      auto& sl = slots_[si];
      std::unique_lock<std::mutex> call_lk(sl.call_mu, std::try_to_lock);
      if (!call_lk.owns_lock()) continue;
      sl.ensure_started(gpu_numa_node);
      {
        std::lock_guard<std::mutex> lk(sl.mu);
        sl.dst[0] = d1; sl.src[0] = s1; sl.len[0] = n1;
        sl.dst[1] = d2; sl.src[1] = s2; sl.len[1] = n2;
        sl.pending = 2;
        ++sl.gen;
      }
      sl.cv_work.notify_all();
      if (n0 > 0) cpu_moe_memcpy_nt(d0, s0, n0);
      std::unique_lock<std::mutex> lk(sl.mu);
      sl.cv_done.wait(lk, [&]() { return sl.pending == 0; });
      return;
    }
    if (n0 > 0) cpu_moe_memcpy_nt(d0, s0, n0);
    if (n1 > 0) cpu_moe_memcpy_nt(d1, s1, n1);
    if (n2 > 0) cpu_moe_memcpy_nt(d2, s2, n2);
  }

 private:
  struct Slot {
    ~Slot() {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_work.notify_all();
      for (int i = 0; i < 2; ++i) {
        if (workers[i].joinable()) workers[i].join();
      }
    }

    void ensure_started(int numa_node) {
      if (started) return;
      started = true;
      const int pin_node = (numa_node >= 0) ? numa_node : cpu_moe_numa_node_id(0);
      for (int i = 0; i < 2; ++i) {
        workers[i] = std::thread([this, i, pin_node]() { worker_loop(i, pin_node); });
      }
    }

    void worker_loop(int idx, int pin_node) {
      (void)cpu_moe_pin_current_thread_to_numa_smt_or_any(pin_node);
      uint64_t seen = 0;
      for (;;) {
        uint8_t* d = nullptr;
        const uint8_t* s = nullptr;
        size_t n = 0;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_work.wait(lk, [&]() { return stop || gen != seen; });
          if (stop) break;
          seen = gen;
          d = dst[idx]; s = src[idx]; n = len[idx];
        }
        if (n > 0) cpu_moe_memcpy_nt(d, s, n);
        {
          std::lock_guard<std::mutex> lk(mu);
          if (--pending == 0) cv_done.notify_one();
        }
      }
    }

    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::thread workers[2];
    uint8_t* dst[2] = {nullptr, nullptr};
    const uint8_t* src[2] = {nullptr, nullptr};
    size_t len[2] = {0, 0};
    uint64_t gen = 0;
    int pending = 0;
    bool started = false;
    bool stop = false;
  };

  Slot slots_[kNumSlots];
};

constexpr int kNumExpertBuckets = 8;
constexpr DType kExpertBucketDtypes[kNumExpertBuckets] = {
    DType::MXFP4_BLK32, DType::NVFP3_BLK32,
    DType::VTQ_T2,      DType::VTQ_T25,
    DType::VTQ_T3,      DType::VTQ_T35,
    DType::VTQ_T4,      DType::VTQ_T5,
};

inline int expert_dtype_bucket(DType dt) {
  switch (dt) {
    case DType::MXFP4_BLK32: return 0;
    case DType::NVFP3_BLK32: return 1;
    case DType::VTQ_T2:      return 2;
    case DType::VTQ_T25:     return 3;
    case DType::VTQ_T3:      return 4;
    case DType::VTQ_T35:     return 5;
    case DType::VTQ_T4:      return 6;
    case DType::VTQ_T5:      return 7;
    default:                 return 0;
  }
}

// Transpose Raw HuggingFace `torch.float4_e2m1fn_x2` (adjacent pairs: byte j = elem[2*j] | (elem[2*j+1] << 4))
// + `UE8M0` block scale into VoltaXceed `MXFP4_BLK32` (split halves: byte 1+m = elem[m] | (elem[m+16] << 4)).
inline void pack_raw_fp4_blocks_to_mxfp4(const uint8_t* w_fp4x2, const uint8_t* s_ue8m0,
                                         uint8_t* dst_mxfp4, size_t n_blks) {
  for (size_t b = 0; b < n_blks; ++b) {
    const uint8_t* src = w_fp4x2 + b * 16;
    uint8_t* dst = dst_mxfp4 + b * vx::quant::nvfp::kMxfp4BlockBytes;
    dst[0] = s_ue8m0[b];
    for (int j = 0; j < 8; ++j) {
      const uint8_t a = src[j];
      const uint8_t c = src[j + 8];
      dst[1 + 2 * j + 0] = static_cast<uint8_t>((a & 0x0Fu) | ((c & 0x0Fu) << 4));
      dst[1 + 2 * j + 1] = static_cast<uint8_t>((a >> 4) | (c & 0xF0u));
    }
  }
}

inline void pack_vtq_matrix_qp_by_dtype(DType dt, const uint8_t* src, int64_t src_row_stride,
                                        uint8_t* dst, int M, int nb) {
  using namespace vx::quant::vtq;
  switch (dt) {
    case DType::VTQ_T2:  pack_vtq_matrix_qp_t<kVTQ_T2>(src, src_row_stride, dst, M, nb); break;
    case DType::VTQ_T25: pack_vtq_matrix_qp_t<kVTQ_T2P5>(src, src_row_stride, dst, M, nb); break;
    case DType::VTQ_T3:  pack_vtq_matrix_qp_t<kVTQ_T3>(src, src_row_stride, dst, M, nb); break;
    case DType::VTQ_T35: pack_vtq_matrix_qp_t<kVTQ_T3P5>(src, src_row_stride, dst, M, nb); break;
    case DType::VTQ_T4:  pack_vtq_matrix_qp_t<kVTQ_T4>(src, src_row_stride, dst, M, nb); break;
    case DType::VTQ_T5:  pack_vtq_matrix_qp_t<kVTQ_T5>(src, src_row_stride, dst, M, nb); break;
    default: break;
  }
}

enum class RawSrcKind : uint8_t {
  PackedVxds = 0,   // Single pre-packed `MXFP4_BLK32` / `NVFP3_BLK32` slab (`w1 | w3 | w2`)
  VtqCanonical = 1, // Three canonical 1D GGUF row-major VTQ matrices (`w1`, `w3`, `w2`)
  RawSafetensorsFp4 = 2,  // Three `FP4_E2M1_X2` weight matrices + three `UE8M0` scale matrices
};

struct RawExpertSource {
  RawSrcKind kind = RawSrcKind::PackedVxds;
  const uint8_t* w1 = nullptr;
  const uint8_t* w3 = nullptr;
  const uint8_t* w2 = nullptr;
  const uint8_t* s1 = nullptr;
  const uint8_t* s3 = nullptr;
  const uint8_t* s2 = nullptr;
  int fd_w1 = -1;
  int fd_w3 = -1;
  int fd_w2 = -1;
  int fd_s1 = -1;
  int fd_s3 = -1;
  int fd_s2 = -1;
  uint64_t off_w1 = 0;
  uint64_t off_w3 = 0;
  uint64_t off_w2 = 0;
  uint64_t off_s1 = 0;
  uint64_t off_s3 = 0;
  uint64_t off_s2 = 0;

  const uint8_t* sort_key() const { return w1; }
};

inline void evict_copied_slice(const uint8_t* ptr, int fd, uint64_t file_off, size_t nbytes,
                               uint64_t page_sz, bool drop_page_cache) {
#ifdef __linux__
  if (!ptr || nbytes < page_sz || page_sz == 0) return;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t al_beg = (addr + page_sz - 1) & ~(page_sz - 1);
  const uintptr_t al_end = (addr + nbytes) & ~(page_sz - 1);
  if (al_end > al_beg) {
    (void)::madvise(reinterpret_cast<void*>(al_beg), static_cast<size_t>(al_end - al_beg), MADV_DONTNEED);
  }
  if (drop_page_cache && fd >= 0) {
    const uint64_t f_beg = (file_off + page_sz - 1) & ~(page_sz - 1);
    const uint64_t f_end = (file_off + nbytes) & ~(page_sz - 1);
    if (f_end > f_beg) {
      (void)::posix_fadvise(fd, static_cast<off_t>(f_beg), static_cast<off_t>(f_end - f_beg), POSIX_FADV_DONTNEED);
    }
  }
#else
  (void)ptr;
  (void)fd;
  (void)file_off;
  (void)nbytes;
  (void)page_sz;
  (void)drop_page_cache;
#endif
}

inline void evict_expert_shard_src(const RawExpertSource& src, size_t sz_w1,
                                   int s, int n_shards, uint64_t page_sz, bool drop_page_cache) {
  const size_t slice_b = sz_w1 / static_cast<size_t>(n_shards);
  const size_t off_b = static_cast<size_t>(s) * slice_b;
  if (src.kind == RawSrcKind::PackedVxds) {
    evict_copied_slice(src.w1 + off_b, src.fd_w1, src.off_w1 + off_b, slice_b, page_sz, drop_page_cache);
    evict_copied_slice(src.w1 + sz_w1 + off_b, src.fd_w1, src.off_w1 + sz_w1 + off_b, slice_b, page_sz, drop_page_cache);
    evict_copied_slice(src.w1 + 2 * sz_w1 + off_b, src.fd_w1, src.off_w1 + 2 * sz_w1 + off_b, slice_b, page_sz, drop_page_cache);
    return;
  }
  if (src.kind == RawSrcKind::VtqCanonical) {
    evict_copied_slice(src.w1 + off_b, src.fd_w1, src.off_w1 + off_b, slice_b, page_sz, drop_page_cache);
    evict_copied_slice(src.w3 + off_b, src.fd_w3, src.off_w3 + off_b, slice_b, page_sz, drop_page_cache);
    evict_copied_slice(src.w2 + off_b, src.fd_w2, src.off_w2 + off_b, slice_b, page_sz, drop_page_cache);
    return;
  }
  const size_t blks_per_shard = slice_b / vx::quant::nvfp::kMxfp4BlockBytes;
  const size_t blk_off = static_cast<size_t>(s) * blks_per_shard;
  evict_copied_slice(src.w1 + blk_off * 16, src.fd_w1, src.off_w1 + blk_off * 16, blks_per_shard * 16, page_sz, drop_page_cache);
  evict_copied_slice(src.w3 + blk_off * 16, src.fd_w3, src.off_w3 + blk_off * 16, blks_per_shard * 16, page_sz, drop_page_cache);
  evict_copied_slice(src.w2 + blk_off * 16, src.fd_w2, src.off_w2 + blk_off * 16, blks_per_shard * 16, page_sz, drop_page_cache);
  evict_copied_slice(src.s1 + blk_off, src.fd_s1, src.off_s1 + blk_off, blks_per_shard, page_sz, drop_page_cache);
  evict_copied_slice(src.s3 + blk_off, src.fd_s3, src.off_s3 + blk_off, blks_per_shard, page_sz, drop_page_cache);
  evict_copied_slice(src.s2 + blk_off, src.fd_s2, src.off_s2 + blk_off, blks_per_shard, page_sz, drop_page_cache);
}

// Materialize one expert into `dst` (`3 * sz_w1` bytes) in GPU-ready layout:
// - `PackedVxds`: direct `memcpy` (`MXFP4_BLK32` / `NVFP3_BLK32`)
// - `VtqCanonical`: `[M=8 x K=128]` Volta Quadpair super-tile swizzle (`w1_qp | w3_qp | w2_qp`)
// - `RawSafetensorsFp4`: split-half nibble-transposed `MXFP4_BLK32` (`w1_mx4 | w3_mx4 | w2_mx4`)
inline void pack_expert_for_gpu(const RawExpertSource& src, DType dt, size_t slab_bytes, uint8_t* dst) {
  const size_t sz_w1 = slab_bytes / 3;
  if (src.kind == RawSrcKind::PackedVxds) {
    std::memcpy(dst, src.w1, slab_bytes);
    return;
  }
  if (src.kind == RawSrcKind::VtqCanonical) {
    const size_t bb = vtq_block_bytes_for(dt);
    const int nb_gu = Config::kDim / 128;
    const int nb_dn = Config::kMoeInterDim / 128;
    const int64_t stride_gu = static_cast<int64_t>(nb_gu) * static_cast<int64_t>(bb);
    const int64_t stride_dn = static_cast<int64_t>(nb_dn) * static_cast<int64_t>(bb);
    pack_vtq_matrix_qp_by_dtype(dt, src.w1, stride_gu, dst, Config::kMoeInterDim, nb_gu);
    pack_vtq_matrix_qp_by_dtype(dt, src.w3, stride_gu, dst + sz_w1, Config::kMoeInterDim, nb_gu);
    pack_vtq_matrix_qp_by_dtype(dt, src.w2, stride_dn, dst + 2 * sz_w1, Config::kDim, nb_dn);
    return;
  }
  // RawSafetensorsFp4 -> MXFP4_BLK32
  const size_t n_blks_w1 = static_cast<size_t>(Config::kMoeInterDim) * (Config::kDim / 32);
  const size_t n_blks_w2 = static_cast<size_t>(Config::kDim) * (Config::kMoeInterDim / 32);
  pack_raw_fp4_blocks_to_mxfp4(src.w1, src.s1, dst, n_blks_w1);
  pack_raw_fp4_blocks_to_mxfp4(src.w3, src.s3, dst + sz_w1, n_blks_w1);
  pack_raw_fp4_blocks_to_mxfp4(src.w2, src.s2, dst + 2 * sz_w1, n_blks_w2);
}

// Materialize shard `s` (`0 .. n_shards-1`) of one cold expert into `MPOL_BIND` NUMA-local CPU memory (`base_w1`, `base_w3`, `base_w2`):
// - `PackedVxds`: direct row-slice `memcpy`
// - `VtqCanonical`: canonical 1D GGUF row-slice `memcpy` (consumed directly by lock-free EPYC AVX2 kernels!)
// - `RawSafetensorsFp4`: split-half nibble-transposed `MXFP4_BLK32` row-slice
inline void pack_expert_shard_for_cpu(const RawExpertSource& src, size_t sz_w1,
                                      int s, int n_shards,
                                      uint8_t* dst_w1, uint8_t* dst_w3, uint8_t* dst_w2) {
  const size_t slice_b = sz_w1 / static_cast<size_t>(n_shards);
  const size_t off_b = static_cast<size_t>(s) * slice_b;
  if (src.kind == RawSrcKind::PackedVxds) {
    std::memcpy(dst_w1, src.w1 + off_b, slice_b);
    std::memcpy(dst_w3, src.w1 + sz_w1 + off_b, slice_b);
    std::memcpy(dst_w2, src.w1 + 2 * sz_w1 + off_b, slice_b);
    return;
  }
  if (src.kind == RawSrcKind::VtqCanonical) {
    std::memcpy(dst_w1, src.w1 + off_b, slice_b);
    std::memcpy(dst_w3, src.w3 + off_b, slice_b);
    std::memcpy(dst_w2, src.w2 + off_b, slice_b);
    return;
  }
  // RawSafetensorsFp4 -> MXFP4_BLK32 row-slice (`slice_b` is guaranteed divisible by 17 B!)
  const size_t blks_per_shard = slice_b / vx::quant::nvfp::kMxfp4BlockBytes;
  const size_t blk_off = static_cast<size_t>(s) * blks_per_shard;
  pack_raw_fp4_blocks_to_mxfp4(src.w1 + blk_off * 16, src.s1 + blk_off, dst_w1, blks_per_shard);
  pack_raw_fp4_blocks_to_mxfp4(src.w3 + blk_off * 16, src.s3 + blk_off, dst_w3, blks_per_shard);
  pack_raw_fp4_blocks_to_mxfp4(src.w2 + blk_off * 16, src.s2 + blk_off, dst_w2, blks_per_shard);
}

}  // namespace

static std::atomic<int> g_runtime_tail_skip_renorm{-1};

void set_runtime_tail_skip(int rank) {
  g_runtime_tail_skip.store((rank > 0) ? rank : 0, std::memory_order_relaxed);
}

int get_runtime_tail_skip() {
  int v = g_runtime_tail_skip.load(std::memory_order_relaxed);
  if (v < 0) {
    int init_v = 0;
    if (const char* env = std::getenv("VXDS_TAIL_SKIP")) {
      int ev = std::atoi(env);
      if (ev > 0) init_v = ev;
    }
    g_runtime_tail_skip.store(init_v, std::memory_order_relaxed);
    return init_v;
  }
  return v;
}

void set_runtime_tail_skip_renorm(int enabled) {
  g_runtime_tail_skip_renorm.store(enabled != 0 ? 1 : 0, std::memory_order_relaxed);
}

bool get_runtime_tail_skip_renorm() {
  int v = g_runtime_tail_skip_renorm.load(std::memory_order_relaxed);
  if (v < 0) {
    int init_v = 1;
    if (const char* env = std::getenv("VXDS_TAIL_SKIP_RENORM")) init_v = (std::atoi(env) != 0) ? 1 : 0;
    g_runtime_tail_skip_renorm.store(init_v, std::memory_order_relaxed);
    return init_v != 0;
  }
  return v != 0;
}

GpuExpertPool::~GpuExpertPool() { shutdown(); }

size_t GpuExpertPool::slab_bytes_for_dtype(DType dt) {
  if (is_vtq_dtype(dt)) {
    return 3ULL * static_cast<size_t>(Config::kMoeInterDim) *
           static_cast<size_t>(Config::kDim / 128) * vtq_block_bytes_for(dt);
  }
  if (dt == DType::NVFP3_BLK32) {
    return 3ULL * static_cast<size_t>(Config::kMoeInterDim) *
           static_cast<size_t>(Config::kDim / 32) * vx::quant::nvfp::kNvfp3BlockBytes;
  }
  return 3ULL * static_cast<size_t>(Config::kMoeInterDim) *
         static_cast<size_t>(Config::kDim / 32) * vx::quant::nvfp::kMxfp4BlockBytes;
}

uint64_t GpuExpertPool::estimate_usable_vram_bytes(uint64_t vram_budget_bytes, DType max_expert_dtype,
                                                   bool vram_only_aux, bool s3_promo) {
  const size_t sb = slab_bytes_for_dtype(max_expert_dtype);
  const uint64_t staging_b =
      vram_only_aux
          ? 0ULL
          : ((is_vtq_dtype(max_expert_dtype) ? (s3_promo ? 5ULL : 4ULL) : 2ULL) * static_cast<uint64_t>(sb));
  return (vram_budget_bytes > staging_b + (16ULL << 20)) ? (vram_budget_bytes - staging_b - (16ULL << 20)) : 0ULL;
}

int GpuExpertPool::estimate_vram_slots(uint64_t vram_budget_bytes, DType expert_dtype,
                                       bool vram_only_aux, bool s3_promo) {
  const size_t sb = slab_bytes_for_dtype(expert_dtype);
  const size_t sb_al = (sb + 255ULL) & ~255ULL;
  if (sb_al == 0) return 0;
  const uint64_t usable = estimate_usable_vram_bytes(vram_budget_bytes, expert_dtype, vram_only_aux, s3_promo);
  return static_cast<int>(usable / static_cast<uint64_t>(sb_al));
}

bool GpuExpertPool::has_host_copy(int idx) const {
  if (idx < 0 || static_cast<size_t>(idx) >= host_ptrs_.size()) return false;
  const size_t u = static_cast<size_t>(idx);
  const auto& st = striped_slabs_[u];
  if (st.n_shards > 0) {
    if (st.vtq3_fast || st.vtq2_fast) {
      return (u < raw_cold_w1_.size()) && (raw_cold_w1_[u] != nullptr) && (st.w1[0] != nullptr);
    }
    return st.w1[0] != nullptr;
  }
  return host_ptrs_[u] != nullptr;
}

void GpuExpertPool::bind_gpu_expert_tables(const std::vector<const uint8_t**>& d_ptrs,
                                           const std::vector<uint8_t*>& d_tiers,
                                           const std::vector<std::array<DType, 2>>& layer_tier_dts,
                                           const std::vector<uint8_t>& layer_n_tiers) {
  gpu_d_expert_ptrs_ = d_ptrs;
  gpu_d_expert_tiers_ = d_tiers;
  gpu_layer_tier_dtypes_ = layer_tier_dts;
  gpu_layer_num_tiers_ = layer_n_tiers;
  s3_layer_gen_.assign(d_ptrs.size(), 1ULL);
}

bool GpuExpertPool::get_cold_expert_info(int layer_id, int global_e,
                                         const uint8_t** out_slab,
                                         const NumaStripedSlab** out_striped,
                                         DType* out_dtype) const {
  if (!owns_expert(layer_id, global_e)) return false;
  const int idx = key_to_idx(layer_id, global_e);
  if (idx < 0 || static_cast<size_t>(idx) >= vram_ptrs_.size()) return false;
  if (vram_ptrs_[static_cast<size_t>(idx)] != nullptr) return false;
  if (!has_host_copy(idx)) return false;
  if (out_slab) *out_slab = host_ptrs_[static_cast<size_t>(idx)];
  if (out_striped) {
    *out_striped = (striped_slabs_[static_cast<size_t>(idx)].n_shards > 0)
                       ? &striped_slabs_[static_cast<size_t>(idx)]
                       : nullptr;
  }
  if (out_dtype) *out_dtype = expert_dtypes_[static_cast<size_t>(idx)];
  return true;
}

bool GpuExpertPool::can_promote_s3(int idx) const {
  if (idx < 0 || static_cast<size_t>(idx) >= expert_slabs_.size()) return false;
  if (expert_slabs_[static_cast<size_t>(idx)] > dyn_slot_stride_) return false;
  if (!gpu_d_expert_tiers_.empty() && static_cast<size_t>(idx) < idx_to_global_key_.size()) {
    const uint32_t gkey = idx_to_global_key_[static_cast<size_t>(idx)];
    const int l = static_cast<int>(gkey / static_cast<uint32_t>(global_experts_per_layer_));
    const int li = l - l_begin_;
    if (li >= 0 && static_cast<size_t>(li) < gpu_d_expert_tiers_.size() &&
        gpu_d_expert_tiers_[static_cast<size_t>(li)] != nullptr &&
        static_cast<size_t>(li) < gpu_layer_tier_dtypes_.size() &&
        static_cast<size_t>(li) < gpu_layer_num_tiers_.size()) {
      const DType edt = expert_dtypes_[static_cast<size_t>(idx)];
      const uint8_t nt = gpu_layer_num_tiers_[static_cast<size_t>(li)];
      const auto& dts = gpu_layer_tier_dtypes_[static_cast<size_t>(li)];
      if (nt == 1u) return edt == dts[0];
      if (nt == 2u) return (edt == dts[0] || edt == dts[1]);
      return false;
    }
  }
  return true;
}

void GpuExpertPool::sync_gpu_expert_table_entry(int idx, const uint8_t* dev_ptr, cudaStream_t stream) {
  if (gpu_d_expert_ptrs_.empty() || idx < 0 || static_cast<size_t>(idx) >= idx_to_global_key_.size()) return;
  const uint32_t gkey = idx_to_global_key_[static_cast<size_t>(idx)];
  const int l = static_cast<int>(gkey / static_cast<uint32_t>(global_experts_per_layer_));
  const int ge = static_cast<int>(gkey % static_cast<uint32_t>(global_experts_per_layer_));
  const int li = l - l_begin_;
  if (li < 0 || static_cast<size_t>(li) >= gpu_d_expert_ptrs_.size()) return;
  const uint8_t** d_ptrs = gpu_d_expert_ptrs_[static_cast<size_t>(li)];
  if (d_ptrs == nullptr || ge < 0 || ge >= global_experts_per_layer_) return;
  const uint8_t* const* src_ptr = nullptr;
  const uint8_t* src_tier = nullptr;
  if (dev_ptr == nullptr) {
    evict_null_ptr_ = nullptr;
    evict_null_tier_ = 255u;
    src_ptr = &evict_null_ptr_;
    src_tier = &evict_null_tier_;
  } else {
    promo_sync_ptr_ = dev_ptr;
    uint8_t tc = 0u;
    if (static_cast<size_t>(li) < gpu_layer_tier_dtypes_.size() &&
        static_cast<size_t>(li) < gpu_layer_num_tiers_.size() &&
        gpu_layer_num_tiers_[static_cast<size_t>(li)] == 2u) {
      tc = (expert_dtypes_[static_cast<size_t>(idx)] == gpu_layer_tier_dtypes_[static_cast<size_t>(li)][0]) ? 0u : 1u;
    }
    promo_sync_tier_ = tc;
    src_ptr = &promo_sync_ptr_;
    src_tier = &promo_sync_tier_;
  }
  cudaSetDevice(dev_);
  (void)cudaMemcpyAsync(d_ptrs + ge, src_ptr, sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream);
  if (static_cast<size_t>(li) < gpu_d_expert_tiers_.size() &&
      gpu_d_expert_tiers_[static_cast<size_t>(li)] != nullptr) {
    (void)cudaMemcpyAsync(gpu_d_expert_tiers_[static_cast<size_t>(li)] + ge, src_tier, sizeof(uint8_t),
                          cudaMemcpyHostToDevice, stream);
  }
  if (static_cast<size_t>(li) < s3_layer_gen_.size()) {
    ++s3_layer_gen_[static_cast<size_t>(li)];
  }
}

void GpuExpertPool::evict_one(int vic_slot, bool evict_to_ghost, cudaStream_t stream) {
  if (vic_slot < vram_pinned_cnt_ || vic_slot >= vram_cap_) return;
  const int old_idx = slot_owner_[static_cast<size_t>(vic_slot)];
  if (old_idx >= 0 && static_cast<size_t>(old_idx) < vram_ptrs_.size()) {
    if (vram_ptrs_[static_cast<size_t>(old_idx)] != nullptr) {
      const DType odt = expert_dtypes_[static_cast<size_t>(old_idx)];
      if (odt == DType::MXFP4_BLK32) {
        if (vram_mx4_cnt_ > 0) --vram_mx4_cnt_;
      } else if (odt == DType::NVFP3_BLK32) {
        if (vram_nv3_cnt_ > 0) --vram_nv3_cnt_;
      } else {
        if (vram_vtq_cnt_ > 0) --vram_vtq_cnt_;
      }
    }
    vram_ptrs_[static_cast<size_t>(old_idx)] = nullptr;
    vram_slot_[static_cast<size_t>(old_idx)] = -1;
    s3_freq_[static_cast<size_t>(old_idx)] = 0;
    sync_gpu_expert_table_entry(old_idx, nullptr, stream);
    ++s3_gen_;
    if (evict_to_ghost) {
      s3_queue_[static_cast<size_t>(old_idx)] = 3;
      s3_ghost_q_.push_back(old_idx);
      while (static_cast<int>(s3_ghost_q_.size()) > s3_ghost_cap_) {
        const int g_drop = s3_ghost_q_.front();
        s3_ghost_q_.pop_front();
        if (g_drop >= 0 && static_cast<size_t>(g_drop) < s3_queue_.size() &&
            s3_queue_[static_cast<size_t>(g_drop)] == 3) {
          s3_queue_[static_cast<size_t>(g_drop)] = 0;
          s3_freq_[static_cast<size_t>(g_drop)] = 0;
        }
      }
    } else {
      s3_queue_[static_cast<size_t>(old_idx)] = 0;
    }
  }
  slot_owner_[static_cast<size_t>(vic_slot)] = -1;
}

void GpuExpertPool::start_promo_worker() {
  if (promo_thread_.joinable()) return;
  promo_stop_ = false;
  promo_gpu_recorded_.store(false, std::memory_order_relaxed);
  promo_err_.store(0, std::memory_order_relaxed);
  promo_thread_ = std::thread([this]() {
    while (true) {
      PromoJob job {};
      {
        std::unique_lock<std::mutex> lk(promo_mu_);
        promo_cv_.wait(lk, [&]() { return promo_stop_ || !promo_q_.empty(); });
        if (promo_stop_ && promo_q_.empty()) break;
        job = promo_q_.front();
        promo_q_.pop_front();
      }
      cudaError_t ce = cudaSuccess;
      try {
        const uint8_t* zc_ptr = pinned_zc_cold_ptr(job.cand_idx);
        const uint8_t* h2d_src = zc_ptr;
        if (h2d_src == nullptr) {
          copy_cold_expert_to_buf(job.cand_idx, promo_stage_host_);
          h2d_src = promo_stage_host_;
        }
        ce = cudaSetDevice(dev_);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(promo_stream_, promo_compute_ev_, 0);
        const size_t sb = expert_slabs_[static_cast<size_t>(job.cand_idx)];
        const DType dt = expert_dtypes_[static_cast<size_t>(job.cand_idx)];
        if (job.vic_slot < vram_pinned_cnt_ || job.vic_slot >= vram_cap_ ||
            sb > dyn_slot_stride_ || dyn_arena_base_ == nullptr) {
          ce = cudaErrorInvalidValue;
        } else if (ce == cudaSuccess) {
          uint8_t* dst_slot = dyn_slot_ptr(job.vic_slot);
          if (is_vtq_dtype(dt) && promo_stage_dev_raw_ != nullptr) {
            ce = cudaMemcpyAsync(promo_stage_dev_raw_, h2d_src, sb, cudaMemcpyHostToDevice, promo_stream_);
            if (ce == cudaSuccess) {
              kern::launch_vtq_canon_to_qp_expert_sm70(dt, promo_stage_dev_raw_, dst_slot,
                                                       Config::kDim, Config::kMoeInterDim, promo_stream_);
              ce = cudaGetLastError();
            }
          } else {
            ce = cudaMemcpyAsync(dst_slot, h2d_src, sb, cudaMemcpyHostToDevice, promo_stream_);
          }
        }
        if (ce == cudaSuccess) ce = cudaEventRecord(promo_done_ev_, promo_stream_);
      } catch (...) {
        ce = cudaErrorUnknown;
      }
      if (ce != cudaSuccess) promo_err_.store(static_cast<int>(ce), std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(promo_mu_);
        promo_gpu_recorded_.store(true, std::memory_order_release);
      }
      promo_done_cv_.notify_all();
    }
  });
}

void GpuExpertPool::stop_promo_worker() {
  if (!promo_thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(promo_mu_);
    promo_stop_ = true;
  }
  promo_cv_.notify_all();
  promo_thread_.join();
  promo_q_.clear();
}

void GpuExpertPool::reap_s3_promo(bool block) {
  if (!promo_inflight_) return;
  if (!promo_gpu_recorded_.load(std::memory_order_acquire)) {
    if (!block) return;
    std::unique_lock<std::mutex> lk(promo_mu_);
    promo_done_cv_.wait(lk, [&]() { return promo_gpu_recorded_.load(std::memory_order_acquire) || promo_stop_; });
  }
  const int err_i = promo_err_.exchange(0, std::memory_order_acq_rel);
  if (err_i != 0) {
    std::fprintf(stderr, "[ds41 s3-fifo] GPU %d promotion CUDA error %d; disabling dynamic promotion\n", dev_, err_i);
    if (promo_vic_slot_ >= 0 && promo_vic_slot_ < vram_cap_) {
      slot_owner_[static_cast<size_t>(promo_vic_slot_)] = -1;
    }
    promo_inflight_ = false;
    promo_cand_idx_ = -1;
    promo_vic_slot_ = -1;
    promo_gpu_recorded_.store(false, std::memory_order_release);
    s3_promo_enabled_ = false;
    return;
  }
  if (block) {
    cudaSetDevice(dev_);
    cudaEventSynchronize(promo_done_ev_);
  } else {
    const cudaError_t q = cudaEventQuery(promo_done_ev_);
    if (q == cudaErrorNotReady) return;
    if (q != cudaSuccess) {
      std::fprintf(stderr, "[ds41 s3-fifo] GPU %d event query error %d; disabling dynamic promotion\n",
                   dev_, static_cast<int>(q));
      promo_inflight_ = false;
      promo_cand_idx_ = -1;
      promo_vic_slot_ = -1;
      promo_gpu_recorded_.store(false, std::memory_order_release);
      s3_promo_enabled_ = false;
      return;
    }
  }
  if (promo_cand_idx_ >= 0 && promo_vic_slot_ >= vram_pinned_cnt_ &&
      static_cast<size_t>(promo_cand_idx_) < vram_ptrs_.size() && promo_vic_slot_ < vram_cap_ &&
      dyn_arena_base_ != nullptr) {
    uint8_t* slot_addr = dyn_slot_ptr(promo_vic_slot_);
    vram_ptrs_[static_cast<size_t>(promo_cand_idx_)] = slot_addr;
    vram_slot_[static_cast<size_t>(promo_cand_idx_)] = promo_vic_slot_;
    slot_owner_[static_cast<size_t>(promo_vic_slot_)] = promo_cand_idx_;
    const DType pdt = expert_dtypes_[static_cast<size_t>(promo_cand_idx_)];
    if (pdt == DType::MXFP4_BLK32) ++vram_mx4_cnt_;
    else if (pdt == DType::NVFP3_BLK32) ++vram_nv3_cnt_;
    else ++vram_vtq_cnt_;
    sync_gpu_expert_table_entry(promo_cand_idx_, slot_addr, promo_stream_);
    if (!gpu_d_expert_ptrs_.empty()) {
      cudaStreamSynchronize(promo_stream_);
    }
    s3_freq_[static_cast<size_t>(promo_cand_idx_)] = 0;
    if (promo_to_main_) {
      s3_queue_[static_cast<size_t>(promo_cand_idx_)] = 2;
      s3_main_q_.push_back(promo_vic_slot_);
    } else {
      s3_queue_[static_cast<size_t>(promo_cand_idx_)] = 1;
      s3_small_q_.push_back(promo_vic_slot_);
    }
    ++stats_.s3_promotions;
    ++s3_gen_;
  }
  promo_inflight_ = false;
  promo_to_main_ = false;
  promo_cand_idx_ = -1;
  promo_vic_slot_ = -1;
  promo_gpu_recorded_.store(false, std::memory_order_relaxed);
}

bool GpuExpertPool::select_s3_victim(int cur_layer, const uint8_t active_e[Config::kNumRoutedExperts],
                                     int* out_slot, bool* out_to_ghost) {
  auto is_active = [&](int idx) -> bool {
    if (idx < 0 || static_cast<size_t>(idx) >= idx_to_global_key_.size()) return false;
    const uint32_t gkey = idx_to_global_key_[static_cast<size_t>(idx)];
    const int ol = static_cast<int>(gkey / static_cast<uint32_t>(global_experts_per_layer_));
    const int oe = static_cast<int>(gkey % static_cast<uint32_t>(global_experts_per_layer_));
    return (ol == cur_layer) && (oe >= 0 && oe < Config::kNumRoutedExperts) && (active_e[oe] != 0);
  };

  if (static_cast<int>(s3_small_q_.size()) >= s3_small_cap_ || s3_main_q_.empty()) {
    size_t guard = s3_small_q_.size() + 1;
    while (!s3_small_q_.empty() && guard-- > 0) {
      const int s = s3_small_q_.front();
      s3_small_q_.pop_front();
      if (s < vram_pinned_cnt_ || s >= vram_cap_ || pinned_slot_[static_cast<size_t>(s)]) continue;
      const int old_idx = slot_owner_[static_cast<size_t>(s)];
      if (old_idx < 0) {
        *out_slot = s;
        *out_to_ghost = false;
        return true;
      }
      if (is_active(old_idx)) {
        s3_small_q_.push_back(s);
        continue;
      }
      if (!has_host_copy(old_idx)) {
        s3_queue_[static_cast<size_t>(old_idx)] = 2;
        s3_main_q_.push_back(s);
        continue;
      }
      if (s3_freq_[static_cast<size_t>(old_idx)] > 0) {
        s3_freq_[static_cast<size_t>(old_idx)] = 0;
        s3_queue_[static_cast<size_t>(old_idx)] = 2;
        s3_main_q_.push_back(s);
        if (static_cast<int>(s3_small_q_.size()) < s3_small_cap_ && !s3_main_q_.empty()) break;
      } else {
        *out_slot = s;
        *out_to_ghost = true;
        return true;
      }
    }
  }

  size_t main_guard = s3_main_q_.size() * 4 + 4;
  while (!s3_main_q_.empty() && main_guard-- > 0) {
    const int s = s3_main_q_.front();
    s3_main_q_.pop_front();
    if (s < vram_pinned_cnt_ || s >= vram_cap_ || pinned_slot_[static_cast<size_t>(s)]) continue;
    const int old_idx = slot_owner_[static_cast<size_t>(s)];
    if (old_idx < 0) {
      *out_slot = s;
      *out_to_ghost = false;
      return true;
    }
    if (is_active(old_idx) || !has_host_copy(old_idx)) {
      s3_main_q_.push_back(s);
      continue;
    }
    if (s3_freq_[static_cast<size_t>(old_idx)] > 0) {
      --s3_freq_[static_cast<size_t>(old_idx)];
      s3_main_q_.push_back(s);
    } else {
      *out_slot = s;
      *out_to_ghost = false;
      return true;
    }
  }
  return false;
}

void GpuExpertPool::poll_s3_promo() {
  if (s3_promo_enabled_) {
    reap_s3_promo(/*block=*/false);
  }
}

void GpuExpertPool::track_s3_for_graph(int layer_id, const int32_t* indices_host, const float* weights_host,
                                       int M, int topk, cudaStream_t compute_stream, bool allow_promote) {
  if (vram_ptrs_.empty() || !indices_host || !weights_host || M <= 0 || topk <= 0) return;
  const bool track_s3 = s3_promo_enabled_ && (M <= 64);
  const bool spec_verify_s3_guard =
      track_s3 && (M > 1) && (M <= Config::kMaxSpecWindow) &&
      (static_cast<size_t>(vram_cap_) * 2ULL < vram_ptrs_.size());
  uint8_t active_hot_e[Config::kNumRoutedExperts];
  uint8_t s3_touched_e[Config::kNumRoutedExperts];
  if (track_s3) {
    std::memset(active_hot_e, 0, sizeof(active_hot_e));
    std::memset(s3_touched_e, 0, sizeof(s3_touched_e));
  }
  int best_promo_cand = -1;
  uint8_t best_promo_ghost = 0;
  uint8_t best_promo_freq = 0;

  for (int m = 0; m < M; ++m) {
    const bool s3_row_trusted = !spec_verify_s3_guard || (m < s3_spec_rows_);
    for (int k = 0; k < topk; ++k) {
      const int e = indices_host[m * topk + k];
      if (e < 0 || e >= Config::kNumRoutedExperts || !owns_expert(layer_id, e)) continue;
      if (weights_host[m * topk + k] == 0.0f) continue;
      const int idx = key_to_idx(layer_id, e);
      ++stats_.lookups;
      ++expert_hits_[static_cast<size_t>(idx)];
      if (vram_ptrs_[static_cast<size_t>(idx)] != nullptr) {
        ++stats_.vram_hits;
        if (track_s3 && active_hot_e[e] == 0u) {
          active_hot_e[e] = 1u;
          if (s3_row_trusted) {
            const int sl = vram_slot_[static_cast<size_t>(idx)];
            if (sl >= 0 && !pinned_slot_[static_cast<size_t>(sl)] && s3_freq_[static_cast<size_t>(idx)] < 3u) {
              ++s3_freq_[static_cast<size_t>(idx)];
            }
          }
        }
      } else if (!vram_only_aux_) {
        ++stats_.ram_cpu_misses;
        if (allow_promote && track_s3 && s3_row_trusted && s3_touched_e[e] == 0u && idx != promo_cand_idx_ &&
            has_host_copy(idx) && can_promote_s3(idx)) {
          s3_touched_e[e] = 1u;
          if (s3_freq_[static_cast<size_t>(idx)] < 3u) ++s3_freq_[static_cast<size_t>(idx)];
          if (!promo_inflight_ && s3_cooldown_rem_ == 0) {
            const uint8_t is_gh = (s3_queue_[static_cast<size_t>(idx)] == 3u) ? 1u : 0u;
            const uint8_t fq = s3_freq_[static_cast<size_t>(idx)];
            if (is_gh || fq >= 3u) {
              if (best_promo_cand < 0 || is_gh > best_promo_ghost ||
                  (is_gh == best_promo_ghost && fq > best_promo_freq)) {
                best_promo_cand = idx;
                best_promo_ghost = is_gh;
                best_promo_freq = fq;
              }
            }
          }
        }
      }
    }
  }

  if (allow_promote && track_s3) {
    if (s3_cooldown_rem_ > 0) {
      --s3_cooldown_rem_;
    } else if (!promo_inflight_ && best_promo_cand >= 0) {
      int vic_slot = -1;
      bool evict_to_ghost = false;
      if (select_s3_victim(layer_id, active_hot_e, &vic_slot, &evict_to_ghost) && vic_slot >= vram_pinned_cnt_) {
        const int old_idx = slot_owner_[static_cast<size_t>(vic_slot)];
        if (old_idx < 0 || has_host_copy(old_idx)) {
          cudaSetDevice(dev_);
          cudaEventRecord(promo_compute_ev_, compute_stream);
          evict_one(vic_slot, evict_to_ghost, compute_stream);
          if (s3_queue_[static_cast<size_t>(best_promo_cand)] == 3) {
            s3_queue_[static_cast<size_t>(best_promo_cand)] = 0;
          }
          promo_inflight_ = true;
          promo_to_main_ = (best_promo_ghost != 0);
          promo_cand_idx_ = best_promo_cand;
          promo_vic_slot_ = vic_slot;
          promo_gpu_recorded_.store(false, std::memory_order_relaxed);
          s3_cooldown_rem_ = s3_cooldown_cfg_;
          {
            std::lock_guard<std::mutex> lk(promo_mu_);
            promo_q_.push_back({best_promo_cand, vic_slot});
          }
          promo_cv_.notify_one();
        }
      }
    }
  }
}

void GpuExpertPool::flush_s3_promo() {
  if (s3_promo_enabled_ && promo_inflight_) {
    reap_s3_promo(/*block=*/true);
  }
}

void GpuExpertPool::shutdown() {
  if (s3_promo_enabled_ && promo_inflight_) {
    reap_s3_promo(/*block=*/true);
  }
  stop_promo_worker();
  if (vram_arena_ || stage_dev_[0] || h2d_stream_ || promo_stream_ || !registered_chunks_.empty()) {
    cudaSetDevice(dev_);
  }
  if (promo_stream_) {
    cudaStreamSynchronize(promo_stream_);
    destroy_pool_aux_stream(this, /*is_promo=*/true, promo_stream_);
  }
  if (promo_done_ev_) { cudaEventDestroy(promo_done_ev_); promo_done_ev_ = nullptr; }
  if (promo_compute_ev_) { cudaEventDestroy(promo_compute_ev_); promo_compute_ev_ = nullptr; }
  if (promo_stage_host_) { cudaFreeHost(promo_stage_host_); promo_stage_host_ = nullptr; }
  if (promo_stage_dev_raw_) { cudaFree(promo_stage_dev_raw_); promo_stage_dev_raw_ = nullptr; }
  s3_promo_enabled_ = false;
  s3_gen_ = 0;
  s3_layer_gen_.clear();
  dyn_arena_off_ = 0;
  dyn_arena_base_ = nullptr;
  dyn_slot_stride_ = 0;
  vram_pinned_cnt_ = 0;
  gpu_d_expert_ptrs_.clear();
  gpu_d_expert_tiers_.clear();
  gpu_layer_tier_dtypes_.clear();
  gpu_layer_num_tiers_.clear();
  s3_small_cap_ = s3_main_cap_ = s3_ghost_cap_ = 0;
  s3_cooldown_rem_ = 0;
  s3_spec_rows_ = 1;
  promo_inflight_ = false;
  promo_to_main_ = false;
  promo_cand_idx_ = -1;
  promo_vic_slot_ = -1;
  promo_gpu_recorded_.store(false, std::memory_order_relaxed);
  promo_err_.store(0, std::memory_order_relaxed);
  slot_owner_.clear();
  vram_slot_.clear();
  pinned_slot_.clear();
  s3_freq_.clear();
  s3_queue_.clear();
  s3_small_q_.clear();
  s3_main_q_.clear();
  s3_ghost_q_.clear();

  if (h2d_stream_) {
    cudaStreamSynchronize(h2d_stream_);
  }
  for (int i = 0; i < 2; ++i) {
    stage_h2d_inflight_[i] = false;
    stage_dev_inflight_[i] = false;
    if (stage_ready_[i]) { cudaEventDestroy(stage_ready_[i]); stage_ready_[i] = nullptr; }
    if (stage_done_[i]) { cudaEventDestroy(stage_done_[i]); stage_done_[i] = nullptr; }
    if (stage_h2d_done_[i]) { cudaEventDestroy(stage_h2d_done_[i]); stage_h2d_done_[i] = nullptr; }
    if (stage_host_[i]) { cudaFreeHost(stage_host_[i]); stage_host_[i] = nullptr; }
    if (stage_dev_[i]) { cudaFree(stage_dev_[i]); stage_dev_[i] = nullptr; }
    if (stage_dev_raw_[i]) { cudaFree(stage_dev_raw_[i]); stage_dev_raw_[i] = nullptr; }
  }
  stage_next_slot_ = 0;
  if (x_d2h_done_) { cudaEventDestroy(x_d2h_done_); x_d2h_done_ = nullptr; }
  if (y_h2d_done_) { cudaEventDestroy(y_h2d_done_); y_h2d_done_ = nullptr; }
  y_h2d_pending_ = false;
  if (x_host_pin_) { cudaFreeHost(x_host_pin_); x_host_pin_ = nullptr; }
  if (y_cold_pin_) { cudaFreeHost(y_cold_pin_); y_cold_pin_ = nullptr; }
  if (y_cold_dev_) { cudaFree(y_cold_dev_); y_cold_dev_ = nullptr; }
  max_cpu_m_ = 0;
  if (h2d_stream_) { destroy_pool_aux_stream(this, /*is_promo=*/false, h2d_stream_); }
  release_pool_green_ctx(this);
  if (vram_arena_) { cudaFree(vram_arena_); vram_arena_ = nullptr; }
  if (scratch_inter_dev_) { cudaFree(scratch_inter_dev_); scratch_inter_dev_ = nullptr; }
  if (tok_ids_dev_) { cudaFree(tok_ids_dev_); tok_ids_dev_ = nullptr; }
  if (tok_slots_dev_) { cudaFree(tok_slots_dev_); tok_slots_dev_ = nullptr; }
  if (tok_weights_dev_) { cudaFree(tok_weights_dev_); tok_weights_dev_ = nullptr; }
  if (tok_ids_pin_) { cudaFreeHost(tok_ids_pin_); tok_ids_pin_ = nullptr; }
  if (tok_slots_pin_) { cudaFreeHost(tok_slots_pin_); tok_slots_pin_ = nullptr; }
  if (tok_weights_pin_) { cudaFreeHost(tok_weights_pin_); tok_weights_pin_ = nullptr; }
  if (det_y_slots_dev_) { cudaFree(det_y_slots_dev_); det_y_slots_dev_ = nullptr; }
  det_y_slots_cap_ = 0;
  if (det_slot_to_row_dev_) { cudaFree(det_slot_to_row_dev_); det_slot_to_row_dev_ = nullptr; }
  if (det_slot_to_row_pin_) { cudaFreeHost(det_slot_to_row_pin_); det_slot_to_row_pin_ = nullptr; }
  det_slot_to_row_cap_ = 0;
  deferred_topk_ = 0;
  deferred_use_det_slots_ = false;
  if (hot_tasks_dev_) { cudaFree(hot_tasks_dev_); hot_tasks_dev_ = nullptr; }
  if (hot_tasks_pin_) { cudaFreeHost(hot_tasks_pin_); hot_tasks_pin_ = nullptr; }
  max_hot_tasks_ = 0;
  max_tok_pairs_ = 0;
  max_scratch_toks_ = 0;

  for (void* p : registered_chunks_) {
    cudaHostUnregister(p);
  }
  registered_chunks_.clear();
  expert_pinned_zc_.clear();
  has_pinned_zc_cold_ = false;
  for (const auto& ar : numa_arenas_) {
    cpu_moe_free_numa(ar.first, ar.second);
  }
  numa_arenas_.clear();
  for (void* p : pinned_chunks_) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
  }
  pinned_chunks_.clear();
  key_to_idx_map_.clear();
  idx_to_global_key_.clear();
  use_custom_mask_ = false;
  vram_only_aux_ = false;
  host_ptrs_.clear();
  raw_cold_w1_.clear();
  raw_cold_w3_.clear();
  raw_cold_w2_.clear();
  striped_slabs_.clear();
  expert_dtypes_.clear();
  expert_slabs_.clear();
  vram_ptrs_.clear();
  expert_hits_.clear();
  deferred_gpu_cold_.clear();
  vram_cap_ = 0;
  total_mx4_cnt_ = total_nv3_cnt_ = total_vtq_cnt_ = 0;
  vram_mx4_cnt_ = vram_nv3_cnt_ = vram_vtq_cnt_ = 0;
  mixed_vtq_tiers_ = false;
  has_vtq2_fast_ = false;
  has_vtq3_fast_ = false;
  stats_ = ExpertCacheStats{};
  last_err_ = cudaSuccess;
  last_err_msg_.clear();
}

void GpuExpertPool::copy_cold_expert_to_buf(int idx, uint8_t* dst) const {
  const size_t slab_b = expert_slabs_[static_cast<size_t>(idx)];
  const size_t sz_w1 = slab_b / 3;
  const auto& st = striped_slabs_[static_cast<size_t>(idx)];
  static const int copy_thr_env = []() {
    if (const char* e = std::getenv("VXDS_COPY_THREADS"); e && *e) return std::atoi(e);
    return -1;
  }();
  const bool use_par3 = (copy_thr_env > 1) || (copy_thr_env < 0 && cc_major_ >= 7);

  // Pure contiguous AVX2-NT memcpy for both VTQ (swizzled on GPU at HBM speed) and MXFP4/NVFP3:
  // Multi-slot NUMA-local 3-thread non-temporal copy works concurrently across all sm_70+ ranks!
  if ((st.vtq3_fast || st.vtq2_fast) && static_cast<size_t>(idx) < raw_cold_w1_.size() &&
      raw_cold_w1_[static_cast<size_t>(idx)] != nullptr) {
    if (use_par3) {
      ColdCopyPool::instance().copy3(dst, raw_cold_w1_[static_cast<size_t>(idx)], sz_w1,
                                     dst + sz_w1, raw_cold_w3_[static_cast<size_t>(idx)], sz_w1,
                                     dst + 2 * sz_w1, raw_cold_w2_[static_cast<size_t>(idx)], sz_w1,
                                     stage_numa_node_, dev_);
    } else {
      cpu_moe_memcpy_nt(dst, raw_cold_w1_[static_cast<size_t>(idx)], sz_w1);
      cpu_moe_memcpy_nt(dst + sz_w1, raw_cold_w3_[static_cast<size_t>(idx)], sz_w1);
      cpu_moe_memcpy_nt(dst + 2 * sz_w1, raw_cold_w2_[static_cast<size_t>(idx)], sz_w1);
    }
    return;
  }
  if (st.n_shards <= 0) {
    const uint8_t* src = host_ptrs_[static_cast<size_t>(idx)];
    if (use_par3 && slab_b >= (1ULL << 20)) {
      const size_t c0 = slab_b / 3;
      const size_t c1 = slab_b / 3;
      const size_t c2 = slab_b - c0 - c1;
      ColdCopyPool::instance().copy3(dst, src, c0, dst + c0, src + c0, c1,
                                     dst + c0 + c1, src + c0 + c1, c2, stage_numa_node_, dev_);
    } else {
      cpu_moe_memcpy_nt(dst, src, slab_b);
    }
    return;
  }
  const size_t slice_b = sz_w1 / static_cast<size_t>(st.n_shards);
  uint8_t* d1 = dst;
  uint8_t* d3 = dst + sz_w1;
  uint8_t* d2 = dst + 2 * sz_w1;
  for (int s = 0; s < st.n_shards; ++s) {
    const size_t off = static_cast<size_t>(s) * slice_b;
    if (use_par3) {
      ColdCopyPool::instance().copy3(d1 + off, st.w1[s], slice_b,
                                     d3 + off, st.w3[s], slice_b,
                                     d2 + off, st.w2[s], slice_b, stage_numa_node_, dev_);
    } else {
      cpu_moe_memcpy_nt(d1 + off, st.w1[s], slice_b);
      cpu_moe_memcpy_nt(d3 + off, st.w3[s], slice_b);
      cpu_moe_memcpy_nt(d2 + off, st.w2[s], slice_b);
    }
  }
}

void GpuExpertPool::release_prefill_det_scratch() {
  if (det_y_slots_dev_) {
    cudaSetDevice(dev_);
    size_t f_now = 0, t_now = 0;
    const bool tight = (cudaMemGetInfo(&f_now, &t_now) != cudaSuccess) || (f_now < (96ULL << 20));
    if (det_y_slots_cap_ > 1600ULL || tight) {
      cudaFree(det_y_slots_dev_);
      det_y_slots_dev_ = nullptr;
      det_y_slots_cap_ = 0;
    }
  }
}

void GpuExpertPool::release_unused_all_vram_dispatch_scratch() {
  if (dev_ < 0) return;
  cudaSetDevice(dev_);
  if (scratch_inter_dev_) { cudaFree(scratch_inter_dev_); scratch_inter_dev_ = nullptr; }
  if (tok_ids_dev_) { cudaFree(tok_ids_dev_); tok_ids_dev_ = nullptr; }
  if (tok_slots_dev_) { cudaFree(tok_slots_dev_); tok_slots_dev_ = nullptr; }
  if (tok_weights_dev_) { cudaFree(tok_weights_dev_); tok_weights_dev_ = nullptr; }
  if (tok_ids_pin_) { cudaFreeHost(tok_ids_pin_); tok_ids_pin_ = nullptr; }
  if (tok_slots_pin_) { cudaFreeHost(tok_slots_pin_); tok_slots_pin_ = nullptr; }
  if (tok_weights_pin_) { cudaFreeHost(tok_weights_pin_); tok_weights_pin_ = nullptr; }
  if (hot_tasks_dev_) { cudaFree(hot_tasks_dev_); hot_tasks_dev_ = nullptr; }
  if (hot_tasks_pin_) { cudaFreeHost(hot_tasks_pin_); hot_tasks_pin_ = nullptr; }
  max_scratch_toks_ = 0;
  max_tok_pairs_ = 0;
  max_hot_tasks_ = 0;
}

bool GpuExpertPool::init(int device_id, int l_begin, int l_end, const VxdsShard& shard,
                         uint64_t vram_budget_bytes, DType expert_dtype,
                         const std::vector<uint32_t>* popularity_order,
                         bool pin_host_ram, std::string* err,
                         int ep_rank, int ep_size,
                         const std::vector<uint8_t>* custom_owner_mask,
                         bool vram_only_aux,
                         bool forbid_lossy_vram_pack,
                         uint64_t extra_live_reserve_bytes,
                         ColdRamBudgetCoord* cold_ram_coord,
                         const VxdsShard* overlay_shard,
                         bool overlay_fit_vram,
                         uint64_t overlay_headroom_bytes,
                         int init_max_chunk) {
  struct ColdCoordGuard {
    ColdRamBudgetCoord* coord = nullptr;
    bool registered = false;
    bool released = false;
    uint64_t self_canon = 0ULL;
    ~ColdCoordGuard() {
      if (!coord) return;
      if (!registered) {
        coord->abort_waiters();
      } else if (!released) {
        coord->release_self(self_canon);
      }
    }
  } coord_guard{cold_ram_coord, false, false, 0ULL};
  shutdown();
  dev_ = device_id;
  l_begin_ = l_begin;
  l_end_ = l_end;
  ep_rank_ = ep_rank;
  ep_size_ = std::max(1, ep_size);
  dtype_ = expert_dtype;
  vram_only_aux_ = vram_only_aux;
  strict_lossless_ = forbid_lossy_vram_pack;
  global_experts_per_layer_ = (l_begin >= Config::kNumLayers) ? Config::kDsparkRoutedExperts : Config::kNumRoutedExperts;
  local_experts_per_layer_ = global_experts_per_layer_ / ep_size_;

  if (cudaSetDevice(dev_) != cudaSuccess) {
    if (err) *err = "cudaSetDevice failed for GPU " + std::to_string(dev_);
    return false;
  }
  cc_major_ = 0;
  cc_minor_ = 0;
  (void)cudaDeviceGetAttribute(&cc_major_, cudaDevAttrComputeCapabilityMajor, dev_);
  (void)cudaDeviceGetAttribute(&cc_minor_, cudaDevAttrComputeCapabilityMinor, dev_);
  gpu_numa_node_ = -1;
  stage_numa_node_ = -1;
  {
    char pci_bdf[32] = {};
    if (cudaDeviceGetPCIBusId(pci_bdf, sizeof(pci_bdf), dev_) == cudaSuccess) {
      gpu_numa_node_ = cpu_moe_detect_pci_numa_node(pci_bdf);
    }
    if (gpu_numa_node_ >= 0) {
      int s_nodes[16] = {};
      const int n_snodes = cpu_moe_socket_numa_nodes(gpu_numa_node_, s_nodes, 16);
      stage_numa_node_ = (n_snodes > 0) ? s_nodes[dev_ % n_snodes] : gpu_numa_node_;
    }
  }

  const int n_layers = l_end_ - l_begin_;
  std::vector<uint8_t> idx_mask_kind;  // 1 = VRAM-priority owned, 2 = host-cold owned
  int total = 0;
  if (custom_owner_mask != nullptr) {
    const size_t expected_mask_sz = static_cast<size_t>(n_layers) * static_cast<size_t>(global_experts_per_layer_);
    if (custom_owner_mask->size() != expected_mask_sz) {
      if (err) {
        *err = "custom_owner_mask size mismatch: got " + std::to_string(custom_owner_mask->size()) +
               ", expected " + std::to_string(expected_mask_sz);
      }
      shutdown();
      return false;
    }
    use_custom_mask_ = true;
    key_to_idx_map_.assign(expected_mask_sz, -1);
    for (int l = l_begin_; l < l_end_; ++l) {
      const size_t loff = static_cast<size_t>(l - l_begin_) * static_cast<size_t>(global_experts_per_layer_);
      for (int ge = 0; ge < global_experts_per_layer_; ++ge) {
        const uint8_t mv = (*custom_owner_mask)[loff + static_cast<size_t>(ge)];
        if (mv == 0) continue;
        if (vram_only_aux_ && mv == 2) continue;
        const int idx = total++;
        key_to_idx_map_[loff + static_cast<size_t>(ge)] = idx;
        idx_to_global_key_.push_back(static_cast<uint32_t>(l * global_experts_per_layer_ + ge));
        idx_mask_kind.push_back(mv);
      }
    }
    if (total == 0) {
      return true;
    }
  } else {
    use_custom_mask_ = false;
    total = n_layers * local_experts_per_layer_;
    idx_to_global_key_.resize(static_cast<size_t>(total));
    idx_mask_kind.assign(static_cast<size_t>(total), 1);
    for (int l = l_begin_; l < l_end_; ++l) {
      for (int le = 0; le < local_experts_per_layer_; ++le) {
        const int ge = local_to_global_expert(le);
        const int idx = key_to_idx(l, ge);
        idx_to_global_key_[static_cast<size_t>(idx)] = static_cast<uint32_t>(l * global_experts_per_layer_ + ge);
      }
    }
  }

  host_ptrs_.assign(static_cast<size_t>(total), nullptr);
  raw_cold_w1_.assign(static_cast<size_t>(total), nullptr);
  raw_cold_w3_.assign(static_cast<size_t>(total), nullptr);
  raw_cold_w2_.assign(static_cast<size_t>(total), nullptr);
  striped_slabs_.assign(static_cast<size_t>(total), NumaStripedSlab{});
  expert_pinned_zc_.assign(static_cast<size_t>(total), 0u);
  has_pinned_zc_cold_ = false;
  expert_dtypes_.assign(static_cast<size_t>(total), expert_dtype);
  expert_slabs_.assign(static_cast<size_t>(total), 0);
  vram_ptrs_.assign(static_cast<size_t>(total), nullptr);
  expert_hits_.assign(static_cast<size_t>(total), 0);
  std::vector<RawExpertSource> raw_srcs(static_cast<size_t>(total));

  const size_t sz_mx4 = 3ULL * static_cast<size_t>(Config::kMoeInterDim) * (Config::kDim / 32) * vx::quant::nvfp::kMxfp4BlockBytes;
  const size_t sz_nv3 = 3ULL * static_cast<size_t>(Config::kMoeInterDim) * (Config::kDim / 32) * vx::quant::nvfp::kNvfp3BlockBytes;
  max_slab_bytes_ = 0;
  DType first_vtq_dt = DType::VTQ_T3;
  bool any_needs_host_pack = false;

  const int smart_nv3_pct = []() -> int {
    if (const char* env = std::getenv("VXDS_SMART_VRAM_NV3")) {
      int v = std::atoi(env);
      if (v <= 0) return 0;
      return (v > 100) ? 100 : v;
    }
    return 0;
  }();
  if (forbid_lossy_vram_pack && smart_nv3_pct > 0) {
    if (err) {
      *err = "Strict lossless mode forbids lossy VRAM NVFP3 requantization (VXDS_SMART_VRAM_NV3=" +
             std::to_string(smart_nv3_pct) + ")";
    }
    shutdown();
    return false;
  }

  auto bind_one_expert = [&](const VxdsShard& src_shard, const std::string& base, bool optional,
                             RawExpertSource* out_src, DType* out_dt, size_t* out_sz, bool* out_found) -> bool {
    *out_found = false;
    *out_src = RawExpertSource{};
    *out_dt = DType::MXFP4_BLK32;
    *out_sz = 0;
    if (const TensorView* tv_packed = src_shard.find(base + ".packed")) {
      if (tv_packed->dtype != DType::MXFP4_BLK32 && tv_packed->dtype != DType::NVFP3_BLK32) {
        if (err) *err = "Unsupported packed expert dtype on " + base + ".packed";
        return false;
      }
      const DType dt = tv_packed->dtype;
      const size_t expect_sz = (dt == DType::MXFP4_BLK32) ? sz_mx4 : sz_nv3;
      if (tv_packed->nbytes != expect_sz) {
        if (err) *err = "Expert slab byte mismatch on " + base + ".packed";
        return false;
      }
      out_src->kind = RawSrcKind::PackedVxds;
      out_src->w1 = tv_packed->ptr;
      out_src->fd_w1 = tv_packed->fd;
      out_src->off_w1 = tv_packed->file_offset;
      *out_dt = dt;
      *out_sz = expect_sz;
      *out_found = true;
      return true;
    }
    const TensorView* tv_w1 = src_shard.find(base + ".w1.weight");
    const TensorView* tv_w3 = src_shard.find(base + ".w3.weight");
    const TensorView* tv_w2 = src_shard.find(base + ".w2.weight");
    if (!tv_w1 && !tv_w3 && !tv_w2 && optional) {
      return true;
    }
    if (!tv_w1 || !tv_w3 || !tv_w2) {
      if (err) *err = "Missing expert weight tensors for " + base;
      return false;
    }
    if (is_vtq_dtype(tv_w1->dtype)) {
      if (tv_w3->dtype != tv_w1->dtype || tv_w2->dtype != tv_w1->dtype) {
        if (err) *err = "Mismatched VTQ tier across w1/w2/w3 on " + base;
        return false;
      }
      const DType dt = tv_w1->dtype;
      const size_t sz_one = static_cast<size_t>(Config::kMoeInterDim) * (Config::kDim / 128) * vtq_block_bytes_for(dt);
      if (tv_w1->nbytes != sz_one || tv_w3->nbytes != sz_one || tv_w2->nbytes != sz_one) {
        if (err) *err = "VTQ expert tensor byte mismatch on " + base;
        return false;
      }
      out_src->kind = RawSrcKind::VtqCanonical;
      out_src->w1 = tv_w1->ptr;
      out_src->w3 = tv_w3->ptr;
      out_src->w2 = tv_w2->ptr;
      out_src->fd_w1 = tv_w1->fd;
      out_src->fd_w3 = tv_w3->fd;
      out_src->fd_w2 = tv_w2->fd;
      out_src->off_w1 = tv_w1->file_offset;
      out_src->off_w3 = tv_w3->file_offset;
      out_src->off_w2 = tv_w2->file_offset;
      *out_dt = dt;
      *out_sz = 3ULL * sz_one;
      *out_found = true;
      return true;
    }
    if (tv_w1->dtype == DType::FP4_E2M1_X2) {
      const TensorView* tv_s1 = src_shard.find(base + ".w1.scale");
      const TensorView* tv_s3 = src_shard.find(base + ".w3.scale");
      const TensorView* tv_s2 = src_shard.find(base + ".w2.scale");
      if (!tv_s1 || !tv_s3 || !tv_s2) {
        if (err) *err = "Missing UE8M0 scale tensors for Raw FP4 expert " + base;
        return false;
      }
      const size_t n_blks_one = static_cast<size_t>(Config::kMoeInterDim) * (Config::kDim / 32);
      if (tv_w1->nbytes != n_blks_one * 16 || tv_w3->nbytes != n_blks_one * 16 || tv_w2->nbytes != n_blks_one * 16 ||
          tv_s1->nbytes != n_blks_one || tv_s3->nbytes != n_blks_one || tv_s2->nbytes != n_blks_one) {
        if (err) *err = "Raw FP4/UE8M0 expert byte mismatch on " + base;
        return false;
      }
      out_src->kind = RawSrcKind::RawSafetensorsFp4;
      out_src->w1 = tv_w1->ptr;
      out_src->w3 = tv_w3->ptr;
      out_src->w2 = tv_w2->ptr;
      out_src->s1 = tv_s1->ptr;
      out_src->s3 = tv_s3->ptr;
      out_src->s2 = tv_s2->ptr;
      out_src->fd_w1 = tv_w1->fd;
      out_src->fd_w3 = tv_w3->fd;
      out_src->fd_w2 = tv_w2->fd;
      out_src->fd_s1 = tv_s1->fd;
      out_src->fd_s3 = tv_s3->fd;
      out_src->fd_s2 = tv_s2->fd;
      out_src->off_w1 = tv_w1->file_offset;
      out_src->off_w3 = tv_w3->file_offset;
      out_src->off_w2 = tv_w2->file_offset;
      out_src->off_s1 = tv_s1->file_offset;
      out_src->off_s3 = tv_s3->file_offset;
      out_src->off_s2 = tv_s2->file_offset;
      *out_dt = DType::MXFP4_BLK32;
      *out_sz = sz_mx4;
      *out_found = true;
      return true;
    }
    if (err) *err = "Unsupported expert weight dtype on " + base + ".w1.weight";
    return false;
  };

  std::vector<RawExpertSource> ov_srcs;
  std::vector<DType> ov_dts;
  std::vector<size_t> ov_slabs;
  std::vector<uint64_t> base_al(static_cast<size_t>(total), 0ULL);
  std::vector<uint64_t> ov_al(static_cast<size_t>(total), 0ULL);
  if (overlay_shard != nullptr) {
    ov_srcs.resize(static_cast<size_t>(total));
    ov_dts.assign(static_cast<size_t>(total), expert_dtype);
    ov_slabs.assign(static_cast<size_t>(total), 0ULL);
  }

  // Bind all base expert sources owned by this pool (plus optional overlay candidates for VXDS_OVERLAY_FIT_VRAM).
  uint64_t base_aligned_sum = 0ULL;
  bool all_base_mx4 = true;
  bool has_mask2_cold = false;
  int n_overlay_cands = 0;
  for (int idx = 0; idx < total; ++idx) {
    if (idx_mask_kind[static_cast<size_t>(idx)] == 2) has_mask2_cold = true;
    const uint32_t gkey = idx_to_global_key_[static_cast<size_t>(idx)];
    const int l = static_cast<int>(gkey / static_cast<uint32_t>(global_experts_per_layer_));
    const int ge = static_cast<int>(gkey % static_cast<uint32_t>(global_experts_per_layer_));
    const std::string prefix = (l < Config::kNumLayers)
                                   ? ("layers." + std::to_string(l) + ".ffn.experts.")
                                   : ("mtp." + std::to_string(l - Config::kNumLayers) + ".ffn.experts.");
    const std::string base = prefix + std::to_string(ge);
    RawExpertSource src{};
    DType dt = DType::MXFP4_BLK32;
    size_t expect_sz = 0;
    bool found = false;
    if (!bind_one_expert(shard, base, /*optional=*/false, &src, &dt, &expect_sz, &found) || !found) {
      shutdown();
      return false;
    }
    raw_srcs[static_cast<size_t>(idx)] = src;
    expert_dtypes_[static_cast<size_t>(idx)] = dt;
    expert_slabs_[static_cast<size_t>(idx)] = expect_sz;
    const uint64_t al_sz = (static_cast<uint64_t>(expect_sz) + 255ULL) & ~255ULL;
    base_al[static_cast<size_t>(idx)] = al_sz;
    base_aligned_sum += al_sz;
    if (dt != DType::MXFP4_BLK32) all_base_mx4 = false;

    if (overlay_shard != nullptr) {
      RawExpertSource osrc{};
      DType odt = DType::MXFP4_BLK32;
      size_t osz = 0;
      bool ofound = false;
      if (!bind_one_expert(*overlay_shard, base, /*optional=*/true, &osrc, &odt, &osz, &ofound)) {
        shutdown();
        return false;
      }
      if (ofound) {
        ov_srcs[static_cast<size_t>(idx)] = osrc;
        ov_dts[static_cast<size_t>(idx)] = odt;
        ov_slabs[static_cast<size_t>(idx)] = osz;
        ov_al[static_cast<size_t>(idx)] = (static_cast<uint64_t>(osz) + 255ULL) & ~255ULL;
        ++n_overlay_cands;
      }
    }
  }

  // Wave 6A P0-1 + Wave 6C Fix 2C: Pre-size hot-expert task/scratch buffers to prefill chunk capacity BEFORE probing
  // live free VRAM (and cap DSpark pools at kMaxSpecWindow so drafter never reserves 19 MiB of prefill scratch!).
  const int eff_chunk = (l_begin >= Config::kNumLayers) ? Config::kMaxSpecWindow : std::max(1, init_max_chunk);
  max_tok_pairs_ = vram_only_aux_ ? 256 : std::max(256, std::min(eff_chunk * Config::kNumExpertsPerTok, 3072));
  max_scratch_toks_ = vram_only_aux_ ? 256 : std::max(256, std::min(eff_chunk * Config::kNumExpertsPerTok, 2048));
  max_hot_tasks_ = 384;
  if (cudaMalloc(&scratch_inter_dev_, static_cast<size_t>(max_scratch_toks_) * Config::kMoeInterDim * sizeof(float)) != cudaSuccess ||
      !scratch_inter_dev_ ||
      cudaMalloc(&tok_ids_dev_, static_cast<size_t>(max_tok_pairs_) * sizeof(int32_t)) != cudaSuccess ||
      !tok_ids_dev_ ||
      cudaMalloc(&tok_slots_dev_, static_cast<size_t>(max_tok_pairs_) * sizeof(int32_t)) != cudaSuccess ||
      !tok_slots_dev_ ||
      cudaMalloc(&tok_weights_dev_, static_cast<size_t>(max_tok_pairs_) * sizeof(float)) != cudaSuccess ||
      !tok_weights_dev_ ||
      cudaMallocHost(&tok_ids_pin_, static_cast<size_t>(max_tok_pairs_) * sizeof(int32_t)) != cudaSuccess ||
      !tok_ids_pin_ ||
      cudaMallocHost(&tok_slots_pin_, static_cast<size_t>(max_tok_pairs_) * sizeof(int32_t)) != cudaSuccess ||
      !tok_slots_pin_ ||
      cudaMallocHost(&tok_weights_pin_, static_cast<size_t>(max_tok_pairs_) * sizeof(float)) != cudaSuccess ||
      !tok_weights_pin_ ||
      cudaMalloc(&hot_tasks_dev_, static_cast<size_t>(max_hot_tasks_) * sizeof(kern::HotExpertTask)) != cudaSuccess ||
      !hot_tasks_dev_ ||
      cudaMallocHost(&hot_tasks_pin_, static_cast<size_t>(max_hot_tasks_) * sizeof(kern::HotExpertTask)) != cudaSuccess ||
      !hot_tasks_pin_) {
    if (err) *err = "cudaMallocHost/cudaMalloc expert scratch buffers failed on GPU " + std::to_string(dev_);
    shutdown();
    return false;
  }

  // Build popularity-ordered local index list for both VXDS_OVERLAY_FIT_VRAM upgrade selection and VRAM placement.
  std::vector<int> pop_local_order;
  pop_local_order.reserve(static_cast<size_t>(total));
  {
    std::vector<uint8_t> seen(static_cast<size_t>(total), 0u);
    if (popularity_order != nullptr) {
      for (uint32_t global_key : *popularity_order) {
        const int gl = static_cast<int>(global_key / static_cast<uint32_t>(global_experts_per_layer_));
        const int ge = static_cast<int>(global_key % static_cast<uint32_t>(global_experts_per_layer_));
        if (owns_expert(gl, ge)) {
          const int idx = key_to_idx(gl, ge);
          if (idx >= 0 && !seen[static_cast<size_t>(idx)]) {
            seen[static_cast<size_t>(idx)] = 1u;
            pop_local_order.push_back(idx);
          }
        }
      }
    }
    for (int idx = 0; idx < total; ++idx) {
      if (!seen[static_cast<size_t>(idx)]) pop_local_order.push_back(idx);
    }
  }

  // Zero-Staging All-VRAM Check: when every owned base expert fits in VRAM without cold staging, skip allocating
  // cold staging slots (4x max_slab_bytes_, promo reserve, y_cold_dev_, h2d_stream_), freeing ~50-75 MiB/GPU!
  // Note: `scratch_inter_dev_` (up to 18 MiB) was ALREADY allocated above, so subtract exact `scratch_bytes` from
  // caller's pre-init `vram_budget_bytes` while `pre_free_vram` already reflects it.
  const bool want_smart_nv3_cand = !forbid_lossy_vram_pack && (smart_nv3_pct > 0) && !vram_only_aux_ &&
                                   all_base_mx4 && (global_experts_per_layer_ == Config::kNumRoutedExperts);
  const uint64_t scratch_alloc_bytes =
      static_cast<uint64_t>(max_scratch_toks_) * Config::kMoeInterDim * sizeof(float);
  const uint64_t caller_no_stage =
      (vram_budget_bytes > scratch_alloc_bytes) ? (vram_budget_bytes - scratch_alloc_bytes) : 0ULL;
  uint64_t all_vram_usable = caller_no_stage;
  uint64_t overlay_vram_usable = caller_no_stage;
  size_t pre_free_vram = 0, pre_total_vram = 0;
  if (!vram_only_aux_ && cudaMemGetInfo(&pre_free_vram, &pre_total_vram) == cudaSuccess) {
    const uint64_t live_no_stage_res = (64ULL << 20) + extra_live_reserve_bytes;
    const uint64_t live_no_stage =
        (static_cast<uint64_t>(pre_free_vram) > live_no_stage_res)
            ? (static_cast<uint64_t>(pre_free_vram) - live_no_stage_res)
            : 0ULL;
    all_vram_usable = std::min<uint64_t>(all_vram_usable, live_no_stage);
    // Wave 6A P0-1: Split `overlay_headroom_bytes` (e.g. 256 MiB post-prewarm) from `base_reserve` so
    // HotT3 overlay upgrades NEVER starve cuBLAS/CUDA Graphs while still keeping 100% base VTQ_T2 All-VRAM!
    const uint64_t eff_ov_headroom =
        std::max<uint64_t>(live_no_stage_res, overlay_headroom_bytes + extra_live_reserve_bytes);
    overlay_vram_usable = std::min<uint64_t>(
        all_vram_usable,
        ds41_compute_overlay_usable_vram(static_cast<uint64_t>(pre_free_vram), eff_ov_headroom));
  }
  const bool all_base_fits_vram =
      !want_smart_nv3_cand && !has_mask2_cold && (base_aligned_sum <= all_vram_usable);
  uint64_t final_aligned_sum = base_aligned_sum;

  // Per-stage VXDS_OVERLAY_FIT_VRAM popularity-greedy upgrade selection (generalized to any slab delta):
  // accepts ONLY top-popularity overlay upgrades that preserve BOTH 100.0% All-VRAM AND `overlay_headroom_bytes`!
  if (overlay_shard != nullptr && n_overlay_cands > 0) {
    std::vector<uint8_t> use_overlay;
    const Ds41OverlayBudgetResult ov_res = ds41_select_overlay_upgrades(
        pop_local_order, base_al, ov_al, overlay_vram_usable, overlay_fit_vram, &use_overlay);
    final_aligned_sum = ov_res.final_vram_bytes;
    for (int idx = 0; idx < total; ++idx) {
      if (use_overlay[static_cast<size_t>(idx)]) {
        raw_srcs[static_cast<size_t>(idx)] = ov_srcs[static_cast<size_t>(idx)];
        expert_dtypes_[static_cast<size_t>(idx)] = ov_dts[static_cast<size_t>(idx)];
        expert_slabs_[static_cast<size_t>(idx)] = ov_slabs[static_cast<size_t>(idx)];
      }
    }
    if (overlay_fit_vram) {
      std::fprintf(stderr,
                   "[ds41] GPU %d (L%d..%d): VXDS_OVERLAY_FIT_VRAM kept %d/%d hot overlay upgrades "
                   "(%.1f/%.1f MiB ov_budget, base_budget=%.1f MiB%s)\n",
                   dev_, l_begin_, l_end_ - 1,
                   ov_res.accepted_upgrades, ov_res.accepted_upgrades + ov_res.skipped_upgrades,
                   static_cast<double>(ov_res.final_vram_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(overlay_vram_usable) / (1024.0 * 1024.0),
                   static_cast<double>(all_vram_usable) / (1024.0 * 1024.0),
                   all_base_fits_vram ? ", 100% All-VRAM zero-staging" : ", base>VRAM preserving hit-rate");
    }
  }
  const bool skip_cold_staging =
      vram_only_aux_ || (!want_smart_nv3_cand && !has_mask2_cold && (final_aligned_sum <= all_vram_usable));

  // Finalize per-pool dtype counts, max_slab_bytes_, and host_ptrs_ after overlay selection.
  for (int idx = 0; idx < total; ++idx) {
    const DType dt = expert_dtypes_[static_cast<size_t>(idx)];
    const size_t expect_sz = expert_slabs_[static_cast<size_t>(idx)];
    const auto& src = raw_srcs[static_cast<size_t>(idx)];
    if (src.kind == RawSrcKind::PackedVxds) {
      if (!skip_cold_staging) host_ptrs_[static_cast<size_t>(idx)] = src.w1;
    } else {
      any_needs_host_pack = true;
    }
    if (expect_sz > max_slab_bytes_) max_slab_bytes_ = expect_sz;
    if (dt == DType::MXFP4_BLK32) {
      ++total_mx4_cnt_;
    } else if (dt == DType::NVFP3_BLK32) {
      ++total_nv3_cnt_;
    } else {
      if (total_vtq_cnt_ == 0) first_vtq_dt = dt;
      else if (dt != first_vtq_dt) mixed_vtq_tiers_ = true;
      ++total_vtq_cnt_;
    }
  }
  if (total_vtq_cnt_ > 0 && total_mx4_cnt_ == 0 && total_nv3_cnt_ == 0) dtype_ = first_vtq_dt;
  else if (total_mx4_cnt_ == 0 && total_nv3_cnt_ > 0) dtype_ = DType::NVFP3_BLK32;
  else if (total_nv3_cnt_ == 0 && total_mx4_cnt_ > 0) dtype_ = DType::MXFP4_BLK32;

  const bool s3_promo_explicit = (std::getenv("VXDS_S3_PROMO") != nullptr);
  bool want_s3_promo = true;
  if (const char* env_s3 = std::getenv("VXDS_S3_PROMO")) {
    want_s3_promo = (std::atoi(env_s3) != 0);
  } else if (!skip_cold_staging && popularity_order != nullptr && !popularity_order->empty() &&
             max_slab_bytes_ > 0) {
    const uint64_t est_avail = (all_vram_usable > 4ULL * static_cast<uint64_t>(max_slab_bytes_))
                                   ? (all_vram_usable - 4ULL * static_cast<uint64_t>(max_slab_bytes_))
                                   : 0ULL;
    const int est_slots = static_cast<int>(est_avail / ((static_cast<uint64_t>(max_slab_bytes_) + 255ULL) & ~255ULL));
    want_s3_promo = ds41_default_s3_promo_enabled(est_slots, total, /*has_popularity_order=*/true);
  }
  const bool need_vtq_raw_stage = (total_vtq_cnt_ > 0);
  const bool reserve_promo_stage = want_s3_promo && !skip_cold_staging;
  const uint64_t staging_bytes =
      skip_cold_staging
          ? 0ULL
          : ((need_vtq_raw_stage ? (reserve_promo_stage ? 5ULL : 4ULL) : 2ULL) * static_cast<uint64_t>(max_slab_bytes_));

  if (!skip_cold_staging) {
    ScopedGpuNumaPin numa_stage_pin(stage_numa_node_ >= 0 ? stage_numa_node_ : cpu_moe_numa_node_id(0));
    for (int i = 0; i < 2; ++i) {
      if (cudaMallocHost(&stage_host_[i], max_slab_bytes_) != cudaSuccess || !stage_host_[i] ||
          cudaMalloc(&stage_dev_[i], max_slab_bytes_) != cudaSuccess || !stage_dev_[i] ||
          (need_vtq_raw_stage && (cudaMalloc(&stage_dev_raw_[i], max_slab_bytes_) != cudaSuccess || !stage_dev_raw_[i]))) {
        if (err) *err = "cudaMalloc/cudaMallocHost staging slot failed on GPU " + std::to_string(dev_);
        shutdown();
        return false;
      }
      std::memset(stage_host_[i], 0, max_slab_bytes_);
      if (cudaEventCreateWithFlags(&stage_ready_[i], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&stage_done_[i], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&stage_h2d_done_[i], cudaEventDisableTiming) != cudaSuccess) {
        if (err) *err = "cudaEventCreateWithFlags staging event failed on GPU " + std::to_string(dev_);
        shutdown();
        return false;
      }
    }
    if (cudaEventCreateWithFlags(&x_d2h_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&y_h2d_done_, cudaEventDisableTiming) != cudaSuccess ||
        !create_pool_aux_stream(this, dev_, /*is_promo=*/false, &h2d_stream_)) {
      if (err) *err = "cudaStreamCreateWithFlags/cudaEventCreateWithFlags failed on GPU " + std::to_string(dev_);
      shutdown();
      return false;
    }
    y_h2d_pending_ = false;

    max_cpu_m_ = 64;
    if (cudaMallocHost(&x_host_pin_, static_cast<size_t>(max_cpu_m_) * Config::kDim * sizeof(uint16_t)) != cudaSuccess ||
        !x_host_pin_ ||
        cudaMallocHost(&y_cold_pin_, static_cast<size_t>(max_cpu_m_) * Config::kDim * sizeof(float)) != cudaSuccess ||
        !y_cold_pin_ ||
        cudaMalloc(&y_cold_dev_, static_cast<size_t>(max_cpu_m_) * Config::kDim * sizeof(float)) != cudaSuccess ||
        !y_cold_dev_) {
      if (err) *err = "cudaMallocHost/cudaMalloc CPU-cold scratch failed on GPU " + std::to_string(dev_);
      shutdown();
      return false;
    }
  }

  // Build load order:
  //   Pass 1: VRAM-priority experts (idx_mask_kind == 1), popularity-ranked hottest-first if provided.
  //   Pass 2: Host-cold experts (idx_mask_kind == 2, only present in custom Global Waterfill mode).
  std::vector<int> load_order;
  load_order.reserve(static_cast<size_t>(total));
  std::vector<uint8_t> added(static_cast<size_t>(total), 0);
  auto append_kind = [&](uint8_t target_kind) {
    if (popularity_order != nullptr) {
      for (uint32_t global_key : *popularity_order) {
        const int gl = static_cast<int>(global_key / static_cast<uint32_t>(global_experts_per_layer_));
        const int ge = static_cast<int>(global_key % static_cast<uint32_t>(global_experts_per_layer_));
        if (owns_expert(gl, ge)) {
          const int idx = key_to_idx(gl, ge);
          if (idx >= 0 && !added[static_cast<size_t>(idx)] && idx_mask_kind[static_cast<size_t>(idx)] == target_kind) {
            added[static_cast<size_t>(idx)] = 1;
            load_order.push_back(idx);
          }
        }
      }
    }
    if (total_mx4_cnt_ > 0 && total_nv3_cnt_ > 0) {
      for (int idx = 0; idx < total; ++idx) {
        if (!added[static_cast<size_t>(idx)] && idx_mask_kind[static_cast<size_t>(idx)] == target_kind &&
            expert_dtypes_[static_cast<size_t>(idx)] == DType::MXFP4_BLK32) {
          added[static_cast<size_t>(idx)] = 1;
          load_order.push_back(idx);
        }
      }
    }
    for (int idx = 0; idx < total; ++idx) {
      if (!added[static_cast<size_t>(idx)] && idx_mask_kind[static_cast<size_t>(idx)] == target_kind) {
        added[static_cast<size_t>(idx)] = 1;
        load_order.push_back(idx);
      }
    }
  };
  append_kind(1);
  if (use_custom_mask_ && !skip_cold_staging) append_kind(2);

  // Size zero-fragmentation VRAM expert cache arena, always clamped against live free VRAM
  // so no caller passing an oversized static budget (e.g., 1x 16 GiB V100) can trigger OOM.
  // Note: `stage_dev_*` and `stage_dev_raw_*` were ALREADY allocated above (when `!skip_cold_staging`),
  // so `live_free_vram` already reflects them; subtract `staging_bytes` only from the caller's pre-staging budget
  // and reserve only the not-yet-allocated `promo_stage_dev_raw_` against `live_free_vram`.
  const uint64_t caller_usable =
      (vram_budget_bytes > staging_bytes + scratch_alloc_bytes)
          ? (vram_budget_bytes - staging_bytes - scratch_alloc_bytes)
          : 0ULL;
  uint64_t usable_vram = caller_usable;
  size_t live_free_vram = 0, live_total_vram = 0;
  if (!vram_only_aux_ && cudaMemGetInfo(&live_free_vram, &live_total_vram) == cudaSuccess) {
    const uint64_t future_stage_bytes =
        (reserve_promo_stage && need_vtq_raw_stage) ? static_cast<uint64_t>(max_slab_bytes_) : 0ULL;
    const uint64_t live_reserve = (64ULL << 20) + future_stage_bytes + extra_live_reserve_bytes;
    const uint64_t live_usable =
        (static_cast<uint64_t>(live_free_vram) > live_reserve)
            ? (static_cast<uint64_t>(live_free_vram) - live_reserve)
            : 0ULL;
    usable_vram = std::min<uint64_t>(usable_vram, live_usable);
  }
  const bool do_smart_nv3 = !forbid_lossy_vram_pack && (smart_nv3_pct > 0) && !skip_cold_staging &&
                            (total_mx4_cnt_ > 0) && (total_nv3_cnt_ == 0) &&
                            (total_vtq_cnt_ == 0) && (global_experts_per_layer_ == Config::kNumRoutedExperts);
  const size_t k_gu_blks = static_cast<size_t>(Config::kDim / 32);
  const size_t k_dn_blks = static_cast<size_t>(Config::kMoeInterDim / 32);
  const size_t sz_w1_mx4 = static_cast<size_t>(Config::kMoeInterDim) * k_gu_blks * vx::quant::nvfp::kMxfp4BlockBytes;
  const size_t sz_w1_nv3 = static_cast<size_t>(Config::kMoeInterDim) * k_gu_blks * vx::quant::nvfp::kNvfp3BlockBytes;
  const size_t sz_nv3_al = (sz_nv3 + 255ULL) & ~255ULL;

  int keep_mx4_slots = total;
  if (do_smart_nv3) {
    const uint64_t est_all_nv3 = std::min<uint64_t>(static_cast<uint64_t>(total), usable_vram / sz_nv3_al);
    keep_mx4_slots = (smart_nv3_pct >= 100)
                         ? 0
                         : static_cast<int>((est_all_nv3 * static_cast<uint64_t>(100 - smart_nv3_pct)) / 100ULL);
  }

  std::vector<int> vram_idxs;
  std::vector<size_t> vram_offs;
  std::vector<uint8_t> vram_is_nv3;
  uint64_t used_vram = 0;
  for (int idx : load_order) {
    if (use_custom_mask_ && idx_mask_kind[static_cast<size_t>(idx)] == 2) continue;
    const bool pack_nv3 = do_smart_nv3 && (static_cast<int>(vram_idxs.size()) >= keep_mx4_slots);
    const size_t sb = pack_nv3 ? sz_nv3 : expert_slabs_[static_cast<size_t>(idx)];
    const size_t sb_aligned = (sb + 255ULL) & ~255ULL;
    if (used_vram + sb_aligned <= usable_vram) {
      vram_idxs.push_back(idx);
      vram_offs.push_back(static_cast<size_t>(used_vram));
      vram_is_nv3.push_back(pack_nv3 ? 1 : 0);
      used_vram += sb_aligned;
    }
  }

  // Wave E.2: Two-Region VRAM Arena for S3-FIFO (supports BOTH uniform and multi-tier Knapsack checkpoints!):
  //   Region 0 [0 .. cand_pinned_cnt): packed tightly at exact 256B-aligned `expert_slabs_[idx]` (0% padding waste!)
  //   Region 1 [cand_pinned_cnt .. vram_cap_): starts at `cand_dyn_arena_off` with uniform stride
  //     `cand_dyn_stride = align256(max slab over all non-pinned resident + cold experts on this pool)`.
  int s3_pin_pct = 80;
  if (const char* env_pin = std::getenv("VXDS_S3_PIN_PCT"); env_pin && *env_pin) {
    s3_pin_pct = std::clamp(std::atoi(env_pin), 0, 100);
  }
  bool enable_s3_promo = false;
  int cand_pinned_cnt = static_cast<int>(vram_idxs.size());
  int cand_dyn_cnt = 0;
  size_t cand_dyn_arena_off = static_cast<size_t>(used_vram);
  size_t cand_dyn_stride = 0;
  size_t cand_dyn_max_slab = 0;
  const int tight_vram_cnt = static_cast<int>(vram_idxs.size());
  if (!s3_promo_explicit && want_s3_promo) {
    want_s3_promo = ds41_default_s3_promo_enabled(
        tight_vram_cnt, total, popularity_order != nullptr && !popularity_order->empty());
  }
  if (want_s3_promo && !skip_cold_staging && !do_smart_nv3 && s3_pin_pct < 100 &&
      tight_vram_cnt > 0 && tight_vram_cnt < total) {
    const int cold_cnt_est = total - tight_vram_cnt;
    int pin_c = (tight_vram_cnt * s3_pin_pct) / 100;
    int dyn_c_est = tight_vram_cnt - pin_c;
    if (cold_cnt_est > 0 && dyn_c_est > cold_cnt_est * 2) {
      dyn_c_est = std::min(dyn_c_est, std::max(2, cold_cnt_est * 2));
      pin_c = tight_vram_cnt - dyn_c_est;
    }
    if (dyn_c_est >= 2) {
      std::vector<uint8_t> is_pinned_idx(static_cast<size_t>(total), 0);
      uint64_t pin_end = 0;
      for (int s = 0; s < pin_c; ++s) {
        const int pidx = vram_idxs[static_cast<size_t>(s)];
        is_pinned_idx[static_cast<size_t>(pidx)] = 1;
        pin_end += (expert_slabs_[static_cast<size_t>(pidx)] + 255ULL) & ~255ULL;
      }
      size_t dmax_slab = 0;
      for (int idx = 0; idx < total; ++idx) {
        if (!is_pinned_idx[static_cast<size_t>(idx)]) {
          dmax_slab = std::max(dmax_slab, expert_slabs_[static_cast<size_t>(idx)]);
        }
      }
      const size_t dstride = (dmax_slab + 255ULL) & ~255ULL;
      if (dstride > 0 && usable_vram > pin_end) {
        const uint64_t dyn_budget = usable_vram - pin_end;
        const int max_dyn_slots = static_cast<int>(dyn_budget / static_cast<uint64_t>(dstride));
        std::vector<int> two_idxs;
        std::vector<size_t> two_offs;
        two_idxs.reserve(static_cast<size_t>(pin_c + std::max(0, max_dyn_slots)));
        two_offs.reserve(static_cast<size_t>(pin_c + std::max(0, max_dyn_slots)));
        uint64_t cur_off = 0;
        for (int s = 0; s < pin_c; ++s) {
          const int pidx = vram_idxs[static_cast<size_t>(s)];
          two_idxs.push_back(pidx);
          two_offs.push_back(static_cast<size_t>(cur_off));
          cur_off += (expert_slabs_[static_cast<size_t>(pidx)] + 255ULL) & ~255ULL;
        }
        int actual_dyn = 0;
        for (int idx : load_order) {
          if (actual_dyn >= max_dyn_slots) break;
          if (is_pinned_idx[static_cast<size_t>(idx)]) continue;
          if (use_custom_mask_ && idx_mask_kind[static_cast<size_t>(idx)] == 2) continue;
          two_idxs.push_back(idx);
          two_offs.push_back(static_cast<size_t>(pin_end) + static_cast<size_t>(actual_dyn) * dstride);
          ++actual_dyn;
        }
        const int new_cap = pin_c + actual_dyn;
        if (actual_dyn >= 2 && new_cap < total) {
          vram_idxs = std::move(two_idxs);
          vram_offs = std::move(two_offs);
          vram_is_nv3.assign(vram_idxs.size(), 0);
          used_vram = pin_end + static_cast<uint64_t>(actual_dyn) * static_cast<uint64_t>(dstride);
          enable_s3_promo = true;
          cand_pinned_cnt = pin_c;
          cand_dyn_cnt = actual_dyn;
          cand_dyn_arena_off = static_cast<size_t>(pin_end);
          cand_dyn_stride = dstride;
          cand_dyn_max_slab = dmax_slab;
        }
      }
    }
  }
  vram_cap_ = static_cast<int>(vram_idxs.size());
  if (skip_cold_staging && vram_cap_ < total) {
    if (err) {
      *err = std::string(vram_only_aux_ ? "Pure Aux GPU " : "Zero-staging All-VRAM GPU ") +
             std::to_string(dev_) + " VRAM capacity overflow: assigned " +
             std::to_string(total) + " experts, fit only " + std::to_string(vram_cap_);
    }
    shutdown();
    return false;
  }

  // Optional 40-layer FP64 diagonal Hessian iMatrix for damped-sqrt NVFP3 VRAM packing
  std::vector<std::vector<float>> imtx_x, imtx_mid;
  bool have_imtx = false;
  if (do_smart_nv3 && vram_cap_ > keep_mx4_slots) {
    std::vector<std::string> cands;
    if (const char* env_im = std::getenv("VXDS_IMATRIX")) {
      if (*env_im) cands.emplace_back(env_im);
    }
    std::error_code ec;
    const auto shard_dir = std::filesystem::is_directory(shard.path(), ec) ? shard.path() : shard.path().parent_path();
    if (!shard_dir.empty()) {
      cands.push_back((shard_dir / "imatrix_L0_39.bin").string());
      cands.push_back((shard_dir / "single_node_imatrix_L0_39.bin").string());
    }
    for (const std::string& cp : cands) {
      std::ifstream ifs(cp, std::ios::binary);
      if (!ifs) continue;
      struct ImtxHdr { uint32_t magic; int32_t lb, le, dim, inter; } hdr {};
      ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
      if (!ifs || hdr.magic != 0x58544D49u || hdr.dim != Config::kDim || hdr.inter != Config::kMoeInterDim) continue;
      if (hdr.lb > l_begin_ || hdr.le < l_end_) continue;
      const int nl_file = hdr.le - hdr.lb;
      const int nl_local = l_end_ - l_begin_;
      imtx_x.assign(static_cast<size_t>(nl_local), std::vector<float>(Config::kDim, 1.0f));
      imtx_mid.assign(static_cast<size_t>(nl_local), std::vector<float>(Config::kMoeInterDim, 1.0f));
      std::vector<double> tmp_x(Config::kDim), tmp_m(Config::kMoeInterDim);
      auto norm_damp = [](const std::vector<double>& src, std::vector<float>& dst) {
        double mean = 0.0;
        for (double v : src) mean += std::max(0.0, v);
        mean /= std::max<size_t>(1, src.size());
        if (!(mean > 1e-12)) { std::fill(dst.begin(), dst.end(), 1.0f); return; }
        for (size_t j = 0; j < src.size(); ++j) {
          double r = std::sqrt(std::max(0.0, src[j]) / mean);
          if (r < 0.25) r = 0.25;
          else if (r > 4.0) r = 4.0;
          dst[j] = static_cast<float>(r);
        }
      };
      for (int fl = 0; fl < nl_file; ++fl) {
        ifs.read(reinterpret_cast<char*>(tmp_x.data()), static_cast<std::streamsize>(tmp_x.size() * sizeof(double)));
        ifs.read(reinterpret_cast<char*>(tmp_m.data()), static_cast<std::streamsize>(tmp_m.size() * sizeof(double)));
        const int gl = hdr.lb + fl;
        if (gl >= l_begin_ && gl < l_end_) {
          norm_damp(tmp_x, imtx_x[static_cast<size_t>(gl - l_begin_)]);
          norm_damp(tmp_m, imtx_mid[static_cast<size_t>(gl - l_begin_)]);
        }
      }
      have_imtx = static_cast<bool>(ifs);
      if (have_imtx) break;
    }
  }

#ifdef __linux__
  const long os_page_sz = ::sysconf(_SC_PAGESIZE);
  const uint64_t evict_page_sz = (os_page_sz > 0) ? static_cast<uint64_t>(os_page_sz) : 4096ULL;
  uint64_t host_mem_avail_b = 0;
  {
    std::ifstream memf("/proc/meminfo");
    std::string line;
    while (std::getline(memf, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) host_mem_avail_b = kb << 10;
        break;
      }
    }
  }
  // Only evict source page cache incrementally on tight-RAM hosts (< 320 GiB MemAvailable) so high-RAM hosts
  // keep OS page cache warm across runs and avoid redundant SSD re-reads + mmap_lock contention.
  bool incr_evict_src = (host_mem_avail_b > 0 && host_mem_avail_b < (320ULL << 30));
  if (const char* ev = std::getenv("VXDS_INCR_EVICT"); ev && *ev) {
    incr_evict_src = (std::atoi(ev) != 0);
  }
  bool drop_os_page_cache = incr_evict_src;
  if (const char* ev = std::getenv("VXDS_EVICT_PAGE_CACHE"); ev && *ev) {
    drop_os_page_cache = (std::atoi(ev) != 0);
  }
#else
  const uint64_t evict_page_sz = 4096ULL;
  bool incr_evict_src = false;
  bool drop_os_page_cache = false;
#endif

  if (used_vram > 0) {
    if (cudaMalloc(&vram_arena_, static_cast<size_t>(used_vram)) != cudaSuccess) {
      if (err) *err = "cudaMalloc vram_arena failed on GPU " + std::to_string(dev_);
      shutdown();
      return false;
    }
    float* d_imp_x_all = nullptr;
    float* d_imp_mid_all = nullptr;
    const int nl_local = l_end_ - l_begin_;
    if (have_imtx && nl_local > 0) {
      if (cudaMalloc(&d_imp_x_all, static_cast<size_t>(nl_local) * Config::kDim * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_imp_mid_all, static_cast<size_t>(nl_local) * Config::kMoeInterDim * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (d_imp_x_all) { cudaFree(d_imp_x_all); d_imp_x_all = nullptr; }
        if (d_imp_mid_all) { cudaFree(d_imp_mid_all); d_imp_mid_all = nullptr; }
        have_imtx = false;
      } else {
        bool imtx_copy_ok = true;
        for (int li = 0; li < nl_local; ++li) {
          if (cudaMemcpy(d_imp_x_all + static_cast<size_t>(li) * Config::kDim,
                         imtx_x[static_cast<size_t>(li)].data(), Config::kDim * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
              cudaMemcpy(d_imp_mid_all + static_cast<size_t>(li) * Config::kMoeInterDim,
                         imtx_mid[static_cast<size_t>(li)].data(), Config::kMoeInterDim * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            imtx_copy_ok = false;
            break;
          }
        }
        if (!imtx_copy_ok) {
          cudaFree(d_imp_x_all);
          cudaFree(d_imp_mid_all);
          d_imp_x_all = nullptr;
          d_imp_mid_all = nullptr;
          have_imtx = false;
        }
      }
    }
    const int64_t n_blks_w1 = static_cast<int64_t>(Config::kMoeInterDim) * static_cast<int64_t>(k_gu_blks);
    const int64_t n_blks_w2 = static_cast<int64_t>(Config::kDim) * static_cast<int64_t>(k_dn_blks);

    // Parallel host swizzle/pack batch for VTQ (`pack_vtq_matrix_qp`) and Raw Safetensors (`FP4_E2M1_X2 -> MXFP4_BLK32`)
    constexpr size_t kPackBatch = 16;
    std::vector<uint8_t> pack_batch_buf;
    if (any_needs_host_pack && !vram_idxs.empty()) {
      pack_batch_buf.resize(std::min(kPackBatch, vram_idxs.size()) * max_slab_bytes_);
    }

    auto fail_vram_upload = [&](int idx, const char* op, cudaError_t ce) -> bool {
      const uint32_t gkey = idx_to_global_key_[static_cast<size_t>(idx)];
      const int gl = static_cast<int>(gkey / static_cast<uint32_t>(global_experts_per_layer_));
      const int ge = static_cast<int>(gkey % static_cast<uint32_t>(global_experts_per_layer_));
      if (d_imp_x_all) { cudaFree(d_imp_x_all); d_imp_x_all = nullptr; }
      if (d_imp_mid_all) { cudaFree(d_imp_mid_all); d_imp_mid_all = nullptr; }
      if (err) {
        *err = std::string("GpuExpertPool VRAM ") + op + " failed on GPU " + std::to_string(dev_) +
               " (L" + std::to_string(gl) + " E" + std::to_string(ge) + "): " + cudaGetErrorString(ce);
      }
      shutdown();
      return false;
    };

    for (size_t base_i = 0; base_i < vram_idxs.size(); base_i += kPackBatch) {
      const size_t cnt = std::min(kPackBatch, vram_idxs.size() - base_i);
      if (any_needs_host_pack) {
        const size_t hw_c = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t max_th = (ep_size_ > 1 || use_custom_mask_) ? std::min<size_t>(8, hw_c) : hw_c;
        const size_t n_th = std::min<size_t>(cnt, max_th);
        std::vector<std::thread> ths;
        ths.reserve(n_th);
        for (size_t ti = 0; ti < n_th; ++ti) {
          ths.emplace_back([&, ti]() {
            for (size_t bi = ti; bi < cnt; bi += n_th) {
              const int idx = vram_idxs[base_i + bi];
              const auto& rs = raw_srcs[static_cast<size_t>(idx)];
              if (rs.kind == RawSrcKind::PackedVxds) continue;
              pack_expert_for_gpu(rs, expert_dtypes_[static_cast<size_t>(idx)],
                                  expert_slabs_[static_cast<size_t>(idx)],
                                  pack_batch_buf.data() + bi * max_slab_bytes_);
            }
          });
        }
        for (auto& th : ths) th.join();
      }

      for (size_t bi = 0; bi < cnt; ++bi) {
        const size_t i = base_i + bi;
        const int idx = vram_idxs[i];
        const auto& rs = raw_srcs[static_cast<size_t>(idx)];
        const uint8_t* src_gpu_slab = (rs.kind == RawSrcKind::PackedVxds)
                                          ? rs.w1
                                          : (pack_batch_buf.data() + bi * max_slab_bytes_);
        uint8_t* dst = vram_arena_ + vram_offs[i];
        if (vram_is_nv3[i]) {
          cudaError_t ce = cudaMemcpyAsync(stage_dev_[0], src_gpu_slab, expert_slabs_[static_cast<size_t>(idx)],
                                           cudaMemcpyHostToDevice, h2d_stream_);
          if (ce != cudaSuccess) return fail_vram_upload(idx, "NVFP3 H2D copy", ce);
          const int li = static_cast<int>(idx_to_global_key_[static_cast<size_t>(idx)] /
                                          static_cast<uint32_t>(global_experts_per_layer_)) -
                         l_begin_;
          if (have_imtx && d_imp_x_all && d_imp_mid_all) {
            const float* ix = d_imp_x_all + static_cast<size_t>(li) * Config::kDim;
            const float* im = d_imp_mid_all + static_cast<size_t>(li) * Config::kMoeInterDim;
            kern::launch_requant_mxfp4_to_nvfp3_imatrix(stage_dev_[0], dst, ix, static_cast<int>(k_gu_blks), n_blks_w1, h2d_stream_);
            kern::launch_requant_mxfp4_to_nvfp3_imatrix(stage_dev_[0] + sz_w1_mx4, dst + sz_w1_nv3, ix, static_cast<int>(k_gu_blks), n_blks_w1, h2d_stream_);
            kern::launch_requant_mxfp4_to_nvfp3_imatrix(stage_dev_[0] + 2 * sz_w1_mx4, dst + 2 * sz_w1_nv3, im, static_cast<int>(k_dn_blks), n_blks_w2, h2d_stream_);
          } else {
            kern::launch_requant_mxfp4_to_nvfp3(stage_dev_[0], dst, 2 * n_blks_w1 + n_blks_w2, h2d_stream_);
          }
          ce = cudaGetLastError();
          if (ce != cudaSuccess) return fail_vram_upload(idx, "NVFP3 requant launch", ce);
          ce = cudaStreamSynchronize(h2d_stream_);
          if (ce != cudaSuccess) return fail_vram_upload(idx, "NVFP3 requant sync", ce);
          vram_ptrs_[static_cast<size_t>(idx)] = dst;
          expert_dtypes_[static_cast<size_t>(idx)] = DType::NVFP3_BLK32;
          --total_mx4_cnt_;
          ++total_nv3_cnt_;
          ++vram_nv3_cnt_;
        } else {
          cudaError_t ce = cudaMemcpy(dst, src_gpu_slab, expert_slabs_[static_cast<size_t>(idx)], cudaMemcpyHostToDevice);
          if (ce != cudaSuccess) return fail_vram_upload(idx, "H2D copy", ce);
          vram_ptrs_[static_cast<size_t>(idx)] = dst;
          const DType edt = expert_dtypes_[static_cast<size_t>(idx)];
          if (edt == DType::MXFP4_BLK32) ++vram_mx4_cnt_;
          else if (edt == DType::NVFP3_BLK32) ++vram_nv3_cnt_;
          else ++vram_vtq_cnt_;
        }
        // Wave E.3.1: Incrementally free GGUF mmap page cache for pinned VRAM-only experts before allocating NUMA slabs.
        if (incr_evict_src && pin_host_ram && (!enable_s3_promo || i < static_cast<size_t>(cand_pinned_cnt))) {
          evict_expert_shard_src(rs, expert_slabs_[static_cast<size_t>(idx)] / 3, 0, 1, evict_page_sz, drop_os_page_cache);
        }
      }
    }
    if (d_imp_x_all) cudaFree(d_imp_x_all);
    if (d_imp_mid_all) cudaFree(d_imp_mid_all);
  }

  // Synchronize pool dtype_ with post-pack uniform dtype (e.g., if VXDS_SMART_VRAM_NV3=100 packed all VRAM experts to NVFP3).
  if (total_vtq_cnt_ > 0 && total_mx4_cnt_ == 0 && total_nv3_cnt_ == 0 && !mixed_vtq_tiers_) {
    dtype_ = first_vtq_dt;
  } else if (total_mx4_cnt_ == 0 && total_vtq_cnt_ == 0 && total_nv3_cnt_ > 0) {
    dtype_ = DType::NVFP3_BLK32;
  } else if (total_nv3_cnt_ == 0 && total_vtq_cnt_ == 0 && total_mx4_cnt_ > 0) {
    dtype_ = DType::MXFP4_BLK32;
  }

  // Pack cold (non-VRAM) experts into strict MPOL_BIND NUMA-local DDR4 arenas (ZERO cudaHostRegister -> zero Xid 31!).
  // When S3-FIFO dynamic promotion is active, ALSO materialize host cold copies for Region 1 dynamic VRAM slots
  // so evicting any dynamic slot is 100% lossless with ZERO risk of missing host data!
  // In pure Aux mode (`vram_only_aux_ == true`), allocate ZERO host cold slabs.
  const bool need_cold_alloc = !skip_cold_staging && (pin_host_ram || any_needs_host_pack) && vram_cap_ < total;
  std::vector<int> cold_idxs;
  uint64_t self_canon_cold_bytes = 0ULL;
  const int n_numa = cpu_moe_num_numa_nodes();
  const bool stripe_div_ok = (total_vtq_cnt_ > 0)
                                 ? (((Config::kMoeInterDim / 8) % n_numa == 0) && ((Config::kDim / 8) % n_numa == 0))
                                 : (((Config::kMoeInterDim / 32) % n_numa == 0) && ((Config::kDim / 32) % n_numa == 0));
  const bool can_stripe = pin_host_ram && (n_numa >= 1) && stripe_div_ok;
  if (need_cold_alloc) {
    cold_idxs.reserve(static_cast<size_t>(total - vram_cap_) + (enable_s3_promo ? static_cast<size_t>(cand_dyn_cnt) : 0ULL));
    for (int idx = 0; idx < total; ++idx) {
      if (vram_ptrs_[static_cast<size_t>(idx)] == nullptr) cold_idxs.push_back(idx);
    }
    if (enable_s3_promo) {
      for (int s = cand_pinned_cnt; s < vram_cap_; ++s) {
        cold_idxs.push_back(vram_idxs[static_cast<size_t>(s)]);
      }
    }
    // Sort cold experts by source file address so cold SSD loads read 100% sequentially!
    std::sort(cold_idxs.begin(), cold_idxs.end(), [&](int a, int b) {
      return raw_srcs[static_cast<size_t>(a)].sort_key() < raw_srcs[static_cast<size_t>(b)].sort_key();
    });
    for (int idx : cold_idxs) {
      if (can_stripe) {
        const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
        const size_t slice_al = ((sz_w1 / static_cast<size_t>(n_numa)) + 63ULL) & ~63ULL;
        self_canon_cold_bytes += static_cast<uint64_t>(n_numa) * 3ULL * static_cast<uint64_t>(slice_al);
      } else {
        self_canon_cold_bytes += static_cast<uint64_t>((expert_slabs_[static_cast<size_t>(idx)] + 63ULL) & ~63ULL);
      }
    }
  }
  if (cold_ram_coord != nullptr) {
    coord_guard.self_canon = self_canon_cold_bytes;
    cold_ram_coord->register_and_wait(self_canon_cold_bytes);
    coord_guard.registered = true;
  }
  if (need_cold_alloc) {
    size_t cold_vtq3_cnt = 0;
    size_t cold_vtq2_cnt = 0;
    uint64_t canon_vtq2_bytes = 0ULL;
    uint64_t canon_vtq3_bytes = 0ULL;
    for (int idx : cold_idxs) {
      const DType dt = expert_dtypes_[static_cast<size_t>(idx)];
      if (dt == DType::VTQ_T3) {
        ++cold_vtq3_cnt;
        if (can_stripe) {
          const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
          const size_t slice_al = ((sz_w1 / static_cast<size_t>(n_numa)) + 63ULL) & ~63ULL;
          canon_vtq3_bytes += static_cast<uint64_t>(n_numa) * 3ULL * static_cast<uint64_t>(slice_al);
        }
      } else if (dt == DType::VTQ_T2) {
        ++cold_vtq2_cnt;
        if (can_stripe) {
          const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
          const size_t slice_al = ((sz_w1 / static_cast<size_t>(n_numa)) + 63ULL) & ~63ULL;
          canon_vtq2_bytes += static_cast<uint64_t>(n_numa) * 3ULL * static_cast<uint64_t>(slice_al);
        }
      }
    }
    // Pack #DS1C: Zero-copy mmap cold VTQ pool when host/container RAM is tight (or VXDS_MMAP_COLD=1 / !pin_host_ram).
    // Binds NumaStripedSlab directly to mmap'd canonical GGUF w1/w3/w2 slices (0 GiB anon alloc, instant startup, zero OOM!).
    bool all_cold_vtq_canon = !cold_idxs.empty();
    uint64_t cold_total_bytes = 0;
    for (int idx : cold_idxs) {
      if (raw_srcs[static_cast<size_t>(idx)].kind != RawSrcKind::VtqCanonical) all_cold_vtq_canon = false;
      cold_total_bytes += static_cast<uint64_t>(expert_slabs_[static_cast<size_t>(idx)]);
    }
    const auto rp_cold = vx::platform::ram_probe();
    uint64_t avail_ram_bytes = rp_cold.avail;
    if (avail_ram_bytes == 0) {
      const auto mi_cold = vx::platform::memory_info();
      avail_ram_bytes = (mi_cold.available > 0) ? mi_cold.available : mi_cold.total;
    }
    bool use_mmap_cold = false;
    if (all_cold_vtq_canon && stripe_div_ok) {
      if (const char* em = std::getenv("VXDS_MMAP_COLD"); em && *em) {
        use_mmap_cold = (std::atoi(em) != 0);
      } else {
        use_mmap_cold = (!pin_host_ram) ||
                        (avail_ram_bytes > 0 && cold_total_bytes + (24ULL << 30) > avail_ram_bytes);
      }
    }
    bool striped_done = false;
    if (use_mmap_cold) {
      for (int idx : cold_idxs) {
        const auto& rs = raw_srcs[static_cast<size_t>(idx)];
        const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
        const size_t slice_b = sz_w1 / static_cast<size_t>(n_numa);
        auto& st = striped_slabs_[static_cast<size_t>(idx)];
        st.n_shards = n_numa;
        st.vtq3_fast = false;
        st.vtq2_fast = false;
        raw_cold_w1_[static_cast<size_t>(idx)] = rs.w1;
        raw_cold_w3_[static_cast<size_t>(idx)] = rs.w3;
        raw_cold_w2_[static_cast<size_t>(idx)] = rs.w2;
        for (int s = 0; s < n_numa; ++s) {
          const size_t off = static_cast<size_t>(s) * slice_b;
          st.w1[s] = rs.w1 + off;
          st.w3[s] = rs.w3 + off;
          st.w2[s] = rs.w2 + off;
        }
      }
      std::fprintf(stderr,
                   "[ds41] Zero-copy mmap cold VTQ pool active: %zu experts (%.2f GiB, 0 GiB anon alloc, "
                   "n_shards=%d, host_ram=%.1f GiB)\n",
                   cold_idxs.size(), static_cast<double>(cold_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                   n_numa, static_cast<double>(avail_ram_bytes) / (1024.0 * 1024.0 * 1024.0));
      striped_done = true;
    }
    // Serialize cold NUMA arena allocation + sequential disk reads across parallel GPU pools (eliminates 6x8=48-thread
    // SATA SSD random-seek thrashing and ensures each pool sees accurate post-eviction per-NUMA-node availability).
    static std::mutex g_cold_load_mu;
    std::lock_guard<std::mutex> cold_load_lk(g_cold_load_mu);
    // Codex R3 P1-03: Query cgroup-aware available RAM (`vx::platform::ram_probe().avail`) AND subtract all
    // not-yet-allocated mandatory canonical cold arenas across sibling pools before allowing Fast expansion!
    const uint64_t live_mem_avail_b = vx::platform::ram_probe().avail;
    const uint64_t other_pending_canon_b =
        cold_ram_coord ? cold_ram_coord->other_pending_bytes(self_canon_cold_bytes) : 0ULL;
    Ds41VtqFastBudgetInput fbi{};
    fbi.effective_avail_bytes = live_mem_avail_b;
    fbi.self_canon_cold_bytes = self_canon_cold_bytes;
    fbi.other_pending_canon_bytes = other_pending_canon_b;
    fbi.vtq2_eligible = !striped_done && can_stripe && (cold_vtq2_cnt > 0) && cpu_moe_supports_vtq2_fast() &&
                        (Config::kMoeInterDim % n_numa == 0) && (Config::kDim % n_numa == 0);
    fbi.vtq3_eligible = !striped_done && can_stripe && (cold_vtq3_cnt > 0) && cpu_moe_supports_vtq3_fast() &&
                        (Config::kMoeInterDim % n_numa == 0) && (Config::kDim % n_numa == 0);
    if (fbi.vtq2_eligible) {
      const int r1_s = Config::kMoeInterDim / n_numa;
      const int r2_s = Config::kDim / n_numa;
      const size_t f2_w1 = (static_cast<size_t>(r1_s) * vtq2_fast_row_bytes(Config::kDim) + 63ULL) & ~63ULL;
      const size_t f2_w2 = (static_cast<size_t>(r2_s) * vtq2_fast_row_bytes(Config::kMoeInterDim) + 63ULL) & ~63ULL;
      const uint64_t fast_vtq2_b = static_cast<uint64_t>(cold_vtq2_cnt) * static_cast<uint64_t>(n_numa) *
                                   static_cast<uint64_t>(2 * f2_w1 + f2_w2);
      fbi.vtq2_fast_extra_bytes = (fast_vtq2_b > canon_vtq2_bytes) ? (fast_vtq2_b - canon_vtq2_bytes) : 0ULL;
      if (const char* ef2 = std::getenv("VXDS_CPU_VTQ2_FAST"); ef2 && *ef2) {
        fbi.vtq2_env_override = (std::atoi(ef2) != 0) ? 1 : 0;
      }
    }
    if (fbi.vtq3_eligible) {
      const int r1_s = Config::kMoeInterDim / n_numa;
      const int r2_s = Config::kDim / n_numa;
      const size_t f3_w1 = (static_cast<size_t>(r1_s) * vtq3_fast_row_bytes(Config::kDim) + 63ULL) & ~63ULL;
      const size_t f3_w2 = (static_cast<size_t>(r2_s) * vtq3_fast_row_bytes(Config::kMoeInterDim) + 63ULL) & ~63ULL;
      const uint64_t fast_vtq3_b = static_cast<uint64_t>(cold_vtq3_cnt) * static_cast<uint64_t>(n_numa) *
                                   static_cast<uint64_t>(2 * f3_w1 + f3_w2);
      fbi.vtq3_fast_extra_bytes = (fast_vtq3_b > canon_vtq3_bytes) ? (fast_vtq3_b - canon_vtq3_bytes) : 0ULL;
      const char* ec3 = std::getenv("VXDS_CPU_VTQ3_COMPACT");
      const char* ef3 = std::getenv("VXDS_CPU_VTQ_FAST");
      if (ec3 && *ec3) {
        fbi.vtq3_env_override = (std::atoi(ec3) == 0) ? 1 : 0;
      } else if (ef3 && *ef3) {
        fbi.vtq3_env_override = (std::atoi(ef3) != 0) ? 1 : 0;
      }
    }
    const Ds41VtqFastDecision fdec = ds41_decide_vtq_fast_auto(fbi);
    const bool use_vtq2_fast = fdec.use_vtq2_fast;
    const bool use_vtq3_fast = fdec.use_vtq3_fast;
    if (!striped_done && can_stripe) {
      const int rows_w1_per_shard = Config::kMoeInterDim / n_numa;
      const int rows_w2_per_shard = Config::kDim / n_numa;
      const size_t fast_slice_w1 = (static_cast<size_t>(rows_w1_per_shard) * vtq3_fast_row_bytes(Config::kDim) + 63ULL) & ~63ULL;
      const size_t fast_slice_w2 = (static_cast<size_t>(rows_w2_per_shard) * vtq3_fast_row_bytes(Config::kMoeInterDim) + 63ULL) & ~63ULL;
      const size_t fast2_slice_w1 = (static_cast<size_t>(rows_w1_per_shard) * vtq2_fast_row_bytes(Config::kDim) + 63ULL) & ~63ULL;
      const size_t fast2_slice_w2 = (static_cast<size_t>(rows_w2_per_shard) * vtq2_fast_row_bytes(Config::kMoeInterDim) + 63ULL) & ~63ULL;
      std::vector<size_t> shard_offs(cold_idxs.size());
      size_t shard_bytes = 0;
      for (size_t ci = 0; ci < cold_idxs.size(); ++ci) {
        const int idx = cold_idxs[ci];
        const bool exp_vtq3_fast = use_vtq3_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T3);
        const bool exp_vtq2_fast = use_vtq2_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T2);
        if (exp_vtq3_fast) {
          shard_offs[ci] = shard_bytes;
          shard_bytes += 2 * fast_slice_w1 + fast_slice_w2;
        } else if (exp_vtq2_fast) {
          shard_offs[ci] = shard_bytes;
          shard_bytes += 2 * fast2_slice_w1 + fast2_slice_w2;
        } else {
          const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
          const size_t slice_b = sz_w1 / static_cast<size_t>(n_numa);
          const size_t slice_al = (slice_b + 63ULL) & ~63ULL;
          shard_offs[ci] = shard_bytes;
          shard_bytes += 3 * slice_al;
        }
      }
      uint8_t* arenas[kMaxNumaShards] = {};
      bool all_ok = (shard_bytes > 0);
      for (int s = 0; s < n_numa && all_ok; ++s) {
        void* p = cpu_moe_alloc_numa(shard_bytes, cpu_moe_numa_node_id(s));
        if (!p) { all_ok = false; break; }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        {
          const size_t madv_len = (shard_bytes + 4095ULL) & ~4095ULL;
          if (madv_len >= (2ULL << 20)) {
            (void)::madvise(p, madv_len, MADV_HUGEPAGE);
          }
        }
#endif
        numa_arenas_.emplace_back(p, shard_bytes);
        arenas[s] = static_cast<uint8_t*>(p);
      }
      if (all_ok) {
        for (size_t ci = 0; ci < cold_idxs.size(); ++ci) {
          const int idx = cold_idxs[ci];
          const bool exp_vtq3_fast = use_vtq3_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T3);
          const bool exp_vtq2_fast = use_vtq2_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T2);
          auto& st = striped_slabs_[static_cast<size_t>(idx)];
          st.n_shards = n_numa;
          st.vtq3_fast = exp_vtq3_fast;
          st.vtq2_fast = exp_vtq2_fast;
          if (exp_vtq3_fast) {
            const auto& rs = raw_srcs[static_cast<size_t>(idx)];
            raw_cold_w1_[static_cast<size_t>(idx)] = rs.w1;
            raw_cold_w3_[static_cast<size_t>(idx)] = rs.w3;
            raw_cold_w2_[static_cast<size_t>(idx)] = rs.w2;
            for (int s = 0; s < n_numa; ++s) {
              uint8_t* base = arenas[s] + shard_offs[ci];
              st.w1[s] = base;
              st.w3[s] = base + fast_slice_w1;
              st.w2[s] = base + 2 * fast_slice_w1;
            }
            has_vtq3_fast_ = true;
          } else if (exp_vtq2_fast) {
            const auto& rs = raw_srcs[static_cast<size_t>(idx)];
            raw_cold_w1_[static_cast<size_t>(idx)] = rs.w1;
            raw_cold_w3_[static_cast<size_t>(idx)] = rs.w3;
            raw_cold_w2_[static_cast<size_t>(idx)] = rs.w2;
            for (int s = 0; s < n_numa; ++s) {
              uint8_t* base = arenas[s] + shard_offs[ci];
              st.w1[s] = base;
              st.w3[s] = base + fast2_slice_w1;
              st.w2[s] = base + 2 * fast2_slice_w1;
            }
            has_vtq2_fast_ = true;
          } else {
            const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
            const size_t slice_b = sz_w1 / static_cast<size_t>(n_numa);
            const size_t slice_al = (slice_b + 63ULL) & ~63ULL;
            for (int s = 0; s < n_numa; ++s) {
              uint8_t* base = arenas[s] + shard_offs[ci];
              st.w1[s] = base;
              st.w3[s] = base + slice_al;
              st.w2[s] = base + 2 * slice_al;
            }
          }
        }
        // Parallelize BOTH VtqFast packing AND canonical cold-arena memcpy/first-touch page faults across
        // up to 12 threads/NUMA shard (cuts 1-NUMA H100 140 GiB cold startup from ~232 s down to ~25-35 s!).
        const int per_shard_th = std::clamp(cpu_moe_num_threads() / std::max(1, n_numa), 1, 12);
        const size_t kCopyWave = incr_evict_src ? 512ULL : cold_idxs.size();
        for (size_t c0 = 0; c0 < cold_idxs.size(); c0 += kCopyWave) {
          const size_t c1 = std::min(cold_idxs.size(), c0 + kCopyWave);
          std::vector<std::thread> copy_ths;
          copy_ths.reserve(static_cast<size_t>(n_numa) * static_cast<size_t>(per_shard_th));
          for (int s = 0; s < n_numa; ++s) {
            const int target_node = cpu_moe_numa_node_id(s);
            for (int ti = 0; ti < per_shard_th; ++ti) {
              copy_ths.emplace_back([&, s, target_node, ti, per_shard_th, c0, c1]() {
                // Docker-safe NUMA first-touch locality: even if seccomp blocks SYS_mbind (EPERM),
                // pthread_setaffinity_np guarantees every page of shard `s` faults physically on `target_node`!
                (void)cpu_moe_pin_current_thread_to_numa(target_node);
                for (size_t ci = c0 + static_cast<size_t>(ti); ci < c1; ci += static_cast<size_t>(per_shard_th)) {
                  const int idx = cold_idxs[ci];
                  const bool exp_vtq3_fast = use_vtq3_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T3);
                  const bool exp_vtq2_fast = use_vtq2_fast && (expert_dtypes_[static_cast<size_t>(idx)] == DType::VTQ_T2);
                  const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
                  uint8_t* base = arenas[s] + shard_offs[ci];
                  const auto& rs = raw_srcs[static_cast<size_t>(idx)];
                  if (exp_vtq3_fast) {
                    const size_t canon_slice = sz_w1 / static_cast<size_t>(n_numa);
                    const size_t canon_off = static_cast<size_t>(s) * canon_slice;
                    pack_vtq3_canon_rows_to_fast(rs.w1 + canon_off, base, rows_w1_per_shard, Config::kDim);
                    pack_vtq3_canon_rows_to_fast(rs.w3 + canon_off, base + fast_slice_w1, rows_w1_per_shard, Config::kDim);
                    pack_vtq3_canon_rows_to_fast(rs.w2 + canon_off, base + 2 * fast_slice_w1, rows_w2_per_shard, Config::kMoeInterDim);
                  } else if (exp_vtq2_fast) {
                    const size_t canon_slice = sz_w1 / static_cast<size_t>(n_numa);
                    const size_t canon_off = static_cast<size_t>(s) * canon_slice;
                    pack_vtq2_canon_rows_to_fast(rs.w1 + canon_off, base, rows_w1_per_shard, Config::kDim);
                    pack_vtq2_canon_rows_to_fast(rs.w3 + canon_off, base + fast2_slice_w1, rows_w1_per_shard, Config::kDim);
                    pack_vtq2_canon_rows_to_fast(rs.w2 + canon_off, base + 2 * fast2_slice_w1, rows_w2_per_shard, Config::kMoeInterDim);
                  } else {
                    const size_t slice_al = ((sz_w1 / static_cast<size_t>(n_numa)) + 63ULL) & ~63ULL;
                    pack_expert_shard_for_cpu(rs, sz_w1, s, n_numa, base, base + slice_al, base + 2 * slice_al);
                  }
                }
              });
            }
          }
          for (auto& th : copy_ths) th.join();
          if (incr_evict_src) {
            for (size_t ci = c0; ci < c1; ++ci) {
              const int idx = cold_idxs[ci];
              const DType dt_e = expert_dtypes_[static_cast<size_t>(idx)];
              if ((use_vtq3_fast && dt_e == DType::VTQ_T3) || (use_vtq2_fast && dt_e == DType::VTQ_T2)) continue;
              const size_t sz_w1 = expert_slabs_[static_cast<size_t>(idx)] / 3;
              evict_expert_shard_src(raw_srcs[static_cast<size_t>(idx)], sz_w1, 0, 1, evict_page_sz, drop_os_page_cache);
            }
          }
        }
        for (int s = 0; s < n_numa; ++s) {
          cpu_moe_enable_thp_deferred(arenas[s], shard_bytes);
        }
        // Lever #1: Chunked zero-copy `cudaHostRegister(ReadOnly)` on single-NUMA canonical cold arena.
        // Eliminates host-to-host `ColdCopyPool::copy3()` double copy + DDR5 traffic and feeds PCIe DMA directly.
        int pin_cold_env = -1;
        if (const char* ep = std::getenv("VXDS_PIN_COLD_ARENA"); ep && *ep) {
          pin_cold_env = std::atoi(ep);
        }
        Ds41PinColdArenaInput pin_in{};
        pin_in.env_override = pin_cold_env;
        pin_in.n_numa = n_numa;
        pin_in.use_vtq3_fast = use_vtq3_fast;
        pin_in.use_vtq2_fast = use_vtq2_fast;
        pin_in.striped_done = striped_done;
        pin_in.cc_major = cc_major_;
        pin_in.shard_bytes = static_cast<uint64_t>(shard_bytes);
        pin_in.live_mem_avail_bytes = live_mem_avail_b;
        pin_in.other_pending_canon_bytes = other_pending_canon_b;
        if (ds41_decide_pin_cold_arena(pin_in) && arenas[0] != nullptr) {
          constexpr size_t kRegChunkMax = 1ULL << 30;  // 1 GiB page-aligned chunks
          const size_t reg_page = std::max<size_t>(4096ULL, static_cast<size_t>(evict_page_sz));
          const size_t reg_total = (shard_bytes + reg_page - 1ULL) & ~(reg_page - 1ULL);
          std::vector<std::pair<size_t, size_t>> reg_ranges;
          reg_ranges.reserve((reg_total + kRegChunkMax - 1ULL) / kRegChunkMax + 2ULL);
          {
            size_t cur_beg = 0;
            size_t last_aligned = 0;
            for (size_t ci = 0; ci < cold_idxs.size(); ++ci) {
              const size_t e_end = (ci + 1 < cold_idxs.size()) ? shard_offs[ci + 1] : shard_bytes;
              if (e_end > cur_beg && (e_end - cur_beg) > kRegChunkMax) {
                if (last_aligned > cur_beg) {
                  reg_ranges.emplace_back(cur_beg, last_aligned);
                  cur_beg = last_aligned;
                } else {
                  const size_t step = (kRegChunkMax / reg_page) * reg_page;
                  reg_ranges.emplace_back(cur_beg, cur_beg + step);
                  cur_beg += step;
                  last_aligned = cur_beg;
                }
              }
              if ((e_end % reg_page) == 0) {
                last_aligned = e_end;
              }
            }
            while (cur_beg < reg_total) {
              const size_t step = std::min(kRegChunkMax, reg_total - cur_beg);
              reg_ranges.emplace_back(cur_beg, cur_beg + step);
              cur_beg += step;
            }
          }
          std::vector<std::pair<size_t, size_t>> ok_ranges;
          ok_ranges.reserve(reg_ranges.size());
          size_t registered_bytes = 0;
          (void)cudaSetDevice(dev_);
          for (const auto& rr : reg_ranges) {
            const size_t chunk_len = rr.second - rr.first;
            if (chunk_len == 0) continue;
            void* chunk_ptr = arenas[0] + rr.first;
            const cudaError_t rce = cudaHostRegister(chunk_ptr, chunk_len, cudaHostRegisterReadOnly);
            if (rce != cudaSuccess) {
              (void)cudaGetLastError();
              break;
            }
            registered_chunks_.push_back(chunk_ptr);
            ok_ranges.push_back(rr);
            registered_bytes = std::min(shard_bytes, rr.second);
          }
          if (!ok_ranges.empty()) {
            size_t zc_cnt = 0;
            for (int idx : cold_idxs) {
              const size_t u = static_cast<size_t>(idx);
              const auto& st = striped_slabs_[u];
              const size_t slab_b = expert_slabs_[u];
              const size_t sz_w1 = slab_b / 3;
              if (st.n_shards != 1 || st.vtq3_fast || st.vtq2_fast || slab_b == 0) continue;
              if (st.w1[0] == nullptr || st.w3[0] != st.w1[0] + sz_w1 || st.w2[0] != st.w1[0] + 2 * sz_w1) continue;
              if (st.w1[0] < arenas[0]) continue;
              const size_t off_in_arena = static_cast<size_t>(st.w1[0] - arenas[0]);
              if (off_in_arena > registered_bytes || slab_b > registered_bytes - off_in_arena) continue;
              // Require the entire expert slab to sit inside ONE single registered chunk (never straddle registrations).
              auto it = std::upper_bound(
                  ok_ranges.begin(), ok_ranges.end(), off_in_arena,
                  [](size_t pos, const std::pair<size_t, size_t>& r) { return pos < r.first; });
              if (it == ok_ranges.begin()) continue;
              --it;
              const size_t chunk_lim = std::min(shard_bytes, it->second);
              if (off_in_arena >= it->first && off_in_arena <= chunk_lim && slab_b <= chunk_lim - off_in_arena) {
                expert_pinned_zc_[u] = 1u;
                ++zc_cnt;
              }
            }
            if (zc_cnt > 0) {
              has_pinned_zc_cold_ = true;
              std::fprintf(stderr,
                           "[ds41] Zero-copy pinned cold arena active: %zu/%zu cold experts (%.2f GiB registered)\n",
                           zc_cnt, cold_idxs.size(),
                           static_cast<double>(registered_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
          }
        }
        striped_done = true;
      }
    }
    if (!striped_done) {
      // Single-NUMA host or fallback: contiguous MPOL_BIND anonymous RAM arenas (`w1 | w3 | w2` in CPU layout)
      constexpr size_t kPerArena = 16;
      for (size_t off = 0; off < cold_idxs.size(); off += kPerArena) {
        const size_t cnt = std::min(kPerArena, cold_idxs.size() - off);
        size_t bytes = 0;
        for (size_t j = 0; j < cnt; ++j) {
          bytes += (expert_slabs_[static_cast<size_t>(cold_idxs[off + j])] + 63ULL) & ~63ULL;
        }
        void* arena = cpu_moe_alloc_numa(bytes, cpu_moe_numa_node_id(0));
        if (!arena) {
          if (any_needs_host_pack) {
            if (err) *err = "Failed to allocate host RAM arena for cold experts";
            shutdown();
            return false;
          }
          break;
        }
        numa_arenas_.emplace_back(arena, bytes);
        uint8_t* dst_base = static_cast<uint8_t*>(arena);
        size_t cur = 0;
        for (size_t j = 0; j < cnt; ++j) {
          const int idx = cold_idxs[off + j];
          const size_t sb = expert_slabs_[static_cast<size_t>(idx)];
          const size_t sz_w1 = sb / 3;
          uint8_t* dst = dst_base + cur;
          const auto& rs = raw_srcs[static_cast<size_t>(idx)];
          pack_expert_shard_for_cpu(rs, sz_w1, 0, 1, dst, dst + sz_w1, dst + 2 * sz_w1);
          host_ptrs_[static_cast<size_t>(idx)] = dst;
          if (incr_evict_src) {
            evict_expert_shard_src(rs, sz_w1, 0, 1, evict_page_sz, drop_os_page_cache);
          }
          cur += (sb + 63ULL) & ~63ULL;
        }
        cpu_moe_enable_thp_deferred(arena, bytes);
      }
    }
    if (cold_ram_coord != nullptr) {
      cold_ram_coord->release_self(self_canon_cold_bytes);
      coord_guard.released = true;
    }
  } else if (cold_ram_coord != nullptr) {
    cold_ram_coord->release_self(self_canon_cold_bytes);
    coord_guard.released = true;
  }

  // Initialize non-blocking background S3-FIFO promotion worker (Wave E.2 Two-Region Arena:
  // Region 0 tightly packed static-hot, Region 1 uniform `dyn_slot_stride_` dynamic S3-FIFO).
  if (enable_s3_promo && vram_arena_ != nullptr && cand_dyn_stride > 0) {
    ScopedGpuNumaPin numa_promo_pin(stage_numa_node_);
    const size_t promo_stage_bytes = std::min(max_slab_bytes_, std::max<size_t>(1, cand_dyn_max_slab));
    bool promo_alloc_ok =
        (cudaMallocHost(&promo_stage_host_, promo_stage_bytes) == cudaSuccess) &&
        (promo_stage_host_ != nullptr) &&
        (std::memset(promo_stage_host_, 0, promo_stage_bytes), true) &&
        (!need_vtq_raw_stage || cudaMalloc(&promo_stage_dev_raw_, promo_stage_bytes) == cudaSuccess) &&
        create_pool_aux_stream(this, dev_, /*is_promo=*/true, &promo_stream_) &&
        (cudaEventCreateWithFlags(&promo_done_ev_, cudaEventDisableTiming) == cudaSuccess) &&
        (cudaEventCreateWithFlags(&promo_compute_ev_, cudaEventDisableTiming) == cudaSuccess);
    if (promo_alloc_ok) {
      dyn_arena_off_ = cand_dyn_arena_off;
      dyn_arena_base_ = vram_arena_ + dyn_arena_off_;
      dyn_slot_stride_ = cand_dyn_stride;
      vram_pinned_cnt_ = cand_pinned_cnt;
      s3_small_cap_ = std::max(1, cand_dyn_cnt / 10);
      s3_main_cap_ = std::max(1, cand_dyn_cnt - s3_small_cap_);
      s3_ghost_cap_ = cand_dyn_cnt;
      s3_cooldown_cfg_ = ds41_default_s3_cooldown(has_pinned_zc_cold_);
      if (const char* env_cd = std::getenv("VXDS_S3_COOLDOWN"); env_cd && *env_cd) {
        s3_cooldown_cfg_ = std::max(0, std::atoi(env_cd));
      }
      s3_cooldown_rem_ = 0;
      s3_spec_rows_ = ds41_default_s3_spec_rows(has_pinned_zc_cold_);
      if (const char* env_sr = std::getenv("VXDS_S3_SPEC_ROWS"); env_sr && *env_sr) {
        s3_spec_rows_ = std::clamp(std::atoi(env_sr), 1, Config::kMaxSpecWindow);
      }

      slot_owner_.assign(static_cast<size_t>(vram_cap_), -1);
      vram_slot_.assign(static_cast<size_t>(total), -1);
      pinned_slot_.assign(static_cast<size_t>(vram_cap_), 0);
      s3_freq_.assign(static_cast<size_t>(total), 0);
      s3_queue_.assign(static_cast<size_t>(total), 0);
      s3_small_q_.clear();
      s3_main_q_.clear();
      s3_ghost_q_.clear();

      const int main_end = vram_cap_ - s3_small_cap_;
      for (int s = 0; s < vram_cap_; ++s) {
        const int idx = vram_idxs[static_cast<size_t>(s)];
        slot_owner_[static_cast<size_t>(s)] = idx;
        vram_slot_[static_cast<size_t>(idx)] = s;
        if (s < vram_pinned_cnt_) {
          pinned_slot_[static_cast<size_t>(s)] = 1;
        } else if (s < main_end) {
          s3_queue_[static_cast<size_t>(idx)] = 2;  // Main FIFO
          s3_freq_[static_cast<size_t>(idx)] = 1;
          s3_main_q_.push_back(s);
        } else {
          s3_queue_[static_cast<size_t>(idx)] = 1;  // Small FIFO
          s3_freq_[static_cast<size_t>(idx)] = 0;
          s3_small_q_.push_back(s);
        }
      }
      s3_promo_enabled_ = true;
      start_promo_worker();
    } else {
      if (promo_done_ev_) { cudaEventDestroy(promo_done_ev_); promo_done_ev_ = nullptr; }
      if (promo_compute_ev_) { cudaEventDestroy(promo_compute_ev_); promo_compute_ev_ = nullptr; }
      if (promo_stream_) { destroy_pool_aux_stream(this, /*is_promo=*/true, promo_stream_); }
      if (promo_stage_host_) { cudaFreeHost(promo_stage_host_); promo_stage_host_ = nullptr; }
      if (promo_stage_dev_raw_) { cudaFree(promo_stage_dev_raw_); promo_stage_dev_raw_ = nullptr; }
      dyn_arena_off_ = 0;
      dyn_arena_base_ = nullptr;
      dyn_slot_stride_ = 0;
      vram_pinned_cnt_ = 0;
      s3_promo_enabled_ = false;
    }
  }
  return true;
}

void GpuExpertPool::dispatch_layer_moe(int layer_id, const __half* x_dev,
                                       const int32_t* indices_host, const float* weights_host,
                                       int M, int topk, float* y_accum_dev,
                                       cudaStream_t compute_stream,
                                       const uint16_t* x_host_opt,
                                       std::vector<DeferredColdGroup>* out_deferred_cpu_cold,
                                       double* d_imp_mid_dev,
                                       double* h_imp_mid_host,
                                       bool defer_gpu_cold,
                                       int override_cpu_max_nt,
                                       bool skip_cpu_cold_dispatch,
                                       int force_gpu_cold_expert,
                                       const uint8_t* force_gpu_cold_mask) {
  deferred_gpu_cold_.clear();
  last_err_ = cudaSuccess;
  last_err_msg_.clear();
  if (vram_ptrs_.empty() || M <= 0 || topk <= 0) return;

  // Non-blockingly reap any completed background S3-FIFO dynamic VRAM promotion (0 us stall!).
  if (s3_promo_enabled_) {
    reap_s3_promo(/*block=*/false);
  }

  struct Group {
    int expert = 0;
    int n_inline = 0;
    int32_t s_toks[16];
    int32_t s_slots[16];
    float s_wts[16];
    std::vector<int32_t> toks;
    std::vector<int32_t> slots;
    std::vector<float> wts;

    void reset(int e) {
      expert = e;
      n_inline = 0;
      toks.clear();
      slots.clear();
      wts.clear();
    }
    void push(int32_t t, int32_t slot, float w) {
      if (toks.empty()) {
        if (n_inline < 16) {
          s_toks[n_inline] = t;
          s_slots[n_inline] = slot;
          s_wts[n_inline] = w;
          ++n_inline;
          return;
        }
        toks.assign(s_toks, s_toks + 16);
        slots.assign(s_slots, s_slots + 16);
        wts.assign(s_wts, s_wts + 16);
      }
      toks.push_back(t);
      slots.push_back(slot);
      wts.push_back(w);
    }
    int size() const { return toks.empty() ? n_inline : static_cast<int>(toks.size()); }
    const int32_t* tok_data() const { return toks.empty() ? s_toks : toks.data(); }
    const int32_t* slot_data() const { return toks.empty() ? s_slots : slots.data(); }
    const float* wt_data() const { return wts.empty() ? s_wts : wts.data(); }
  };
  int16_t hot_slot[Config::kNumRoutedExperts];
  int16_t cold_slot[Config::kNumRoutedExperts];
  uint8_t cold_min_rank[Config::kNumRoutedExperts];
  uint8_t active_hot_e[Config::kNumRoutedExperts];
  std::memset(hot_slot, -1, sizeof(hot_slot));
  std::memset(cold_slot, -1, sizeof(cold_slot));
  std::memset(cold_min_rank, 99, sizeof(cold_min_rank));
  std::memset(active_hot_e, 0, sizeof(active_hot_e));

  thread_local std::vector<Group> hot_groups;
  thread_local std::vector<Group> all_cold_groups;
  hot_groups.clear();
  all_cold_groups.clear();

  auto add_to = [&](std::vector<Group>& vec, int16_t* slot_arr, int e, int tok, int rslot, float w) {
    int16_t s = slot_arr[e];
    if (s < 0) {
      slot_arr[e] = static_cast<int16_t>(vec.size());
      vec.emplace_back();
      auto& g = vec.back();
      g.reset(e);
      g.push(tok, rslot, w);
    } else {
      vec[static_cast<size_t>(s)].push(tok, rslot, w);
    }
  };

  int best_promo_cand = -1;
  uint8_t best_promo_ghost = 0;
  uint8_t best_promo_freq = 0;
  const bool track_s3 = s3_promo_enabled_ && (M <= 64);
  // Pack #DS5: During speculative verify (1 < M <= kMaxSpecWindow) on low-residency GPUs (<50% VRAM),
  // prevent rejected tail draft rows (m >= 2) from polluting the small S3-FIFO VRAM hot-expert cache!
  const bool spec_verify_s3_guard =
      track_s3 && (M > 1) && (M <= Config::kMaxSpecWindow) &&
      (static_cast<size_t>(vram_cap_) * 2ULL < vram_ptrs_.size());
  uint8_t s3_touched_e[Config::kNumRoutedExperts];
  if (track_s3) std::memset(s3_touched_e, 0, sizeof(s3_touched_e));

  for (int m = 0; m < M; ++m) {
    const bool s3_row_trusted = !spec_verify_s3_guard || (m < s3_spec_rows_);
    for (int k = 0; k < topk; ++k) {
      const int e = indices_host[m * topk + k];
      if (e < 0 || !owns_expert(layer_id, e)) continue;
      const float w = weights_host[m * topk + k];
      if (w == 0.0f) continue;
      const int idx = key_to_idx(layer_id, e);
      ++stats_.lookups;
      ++expert_hits_[static_cast<size_t>(idx)];
      if (vram_ptrs_[static_cast<size_t>(idx)] != nullptr) {
        ++stats_.vram_hits;
        if (s3_promo_enabled_ && hot_slot[e] < 0) {
          active_hot_e[e] = 1;
          if (s3_row_trusted) {
            const int sl = vram_slot_[static_cast<size_t>(idx)];
            if (sl >= 0 && !pinned_slot_[static_cast<size_t>(sl)] && s3_freq_[static_cast<size_t>(idx)] < 3u) {
              ++s3_freq_[static_cast<size_t>(idx)];
            }
          }
        }
        add_to(hot_groups, hot_slot, e, m, m * topk + k, w);
      } else if (!vram_only_aux_) {
        if (track_s3 && s3_row_trusted && s3_touched_e[e] == 0u && idx != promo_cand_idx_ &&
            has_host_copy(idx) && can_promote_s3(idx)) {
          s3_touched_e[e] = 1u;
          if (s3_freq_[static_cast<size_t>(idx)] < 3u) ++s3_freq_[static_cast<size_t>(idx)];
          if (!promo_inflight_ && s3_cooldown_rem_ == 0) {
            const uint8_t is_gh = (s3_queue_[static_cast<size_t>(idx)] == 3u) ? 1u : 0u;
            const uint8_t fq = s3_freq_[static_cast<size_t>(idx)];
            if (is_gh || fq >= 3u) {
              if (best_promo_cand < 0 || is_gh > best_promo_ghost ||
                  (is_gh == best_promo_ghost && fq > best_promo_freq)) {
                best_promo_cand = idx;
                best_promo_ghost = is_gh;
                best_promo_freq = fq;
              }
            }
          }
        }
        if (static_cast<uint8_t>(k) < cold_min_rank[e]) cold_min_rank[e] = static_cast<uint8_t>(k);
        add_to(all_cold_groups, cold_slot, e, m, m * topk + k, w);
      }
    }
  }

  const int tail_skip_rank = get_runtime_tail_skip();
  const int max_cpu_nt = cpu_moe_max_nt();
  // During prefill (M >= 128), balance CPU DDR (VTQ3_FAST VNNI/AVX2) concurrently with GPU PCIe H2D + TC.
  // Pack #DS3: On Blackwell (`cc_major_ >= 12`, PCIe Gen5 x16 56 GB/s + 838 TFLOPS MXFP8 TC), use a true
  // cost-equilibrium greedy partitioner (descending `nt` -> GPU) for BOTH prefill (`M >= 128`) AND
  // single-GPU decode / DSpark (`M <= 16`, `VXDS_DECODE_GPU_COLD` default ON)!
  static const bool cpu_nt_explicit = (std::getenv("VXDS_CPU_COLD_MAX_NT") != nullptr);
  static const int pf_cpu_nt_env = []() {
    if (const char* e = std::getenv("VXDS_PF_CPU_MAX_NT")) return std::atoi(e);
    return -1;
  }();
  static const int dec_gpu_cold_env = []() {
    if (const char* e = std::getenv("VXDS_DECODE_GPU_COLD"); e && *e) return std::atoi(e);
    return -1;
  }();
  static const int dec_gpu_min_cold_env = []() {
    if (const char* e = std::getenv("VXDS_DECODE_GPU_MIN_COLD"); e && *e) return std::max(1, std::atoi(e));
    if (const char* e = std::getenv("VXDS_DEC_GPU_MIN_COLD"); e && *e) return std::max(1, std::atoi(e));
    return -1;
  }();
  static const int dec_gpu_steal_max = []() {
    if (const char* e = std::getenv("VXDS_DECODE_GPU_STEAL_MAX"); e && *e) return std::atoi(e);
    return -1;
  }();
  static const double bw_cpu_base_ms = []() {
    if (const char* e = std::getenv("VXDS_BW_CPU_MS"); e && *e) return std::atof(e);
    return 0.085;
  }();
  static const double bw_cpu_slope_ms = []() {
    if (const char* e = std::getenv("VXDS_BW_CPU_SLOPE_MS"); e && *e) return std::atof(e);
    return 0.038;
  }();
  static const double bw_gpu_pf_ms_env = []() {
    if (const char* e = std::getenv("VXDS_BW_GPU_MS"); e && *e) return std::atof(e);
    return -1.0;
  }();
  static const double bw_gpu_dec_ms_env = []() {
    if (const char* e = std::getenv("VXDS_BW_GPU_DEC_MS"); e && *e) return std::atof(e);
    return -1.0;
  }();

  thread_local std::vector<Group*> cpu_cold;
  thread_local std::vector<Group*> gpu_cold;
  cpu_cold.clear();
  gpu_cold.clear();

  const bool is_ada_or_newer = (cc_major_ >= 9) || (cc_major_ == 8 && cc_minor_ >= 9);
  Ds41HopperDecStealInput steal_in{};
  steal_in.dec_gpu_cold_env = dec_gpu_cold_env;
  steal_in.dec_gpu_min_cold_env = dec_gpu_min_cold_env;
  steal_in.cc_major = cc_major_;
  steal_in.ep_size = ep_size_;
  steal_in.M = M;
  steal_in.has_vtq3_fast = has_vtq3_fast_;
  steal_in.has_pinned_zc_cold = has_pinned_zc_cold_;
  steal_in.cpu_threads = cpu_moe_num_threads();
  const Ds41HopperDecStealPolicy steal_pol = ds41_default_hopper_zc_steal(steal_in);

  const double gpu_pf_ref_ms = (bw_gpu_pf_ms_env > 0.0) ? bw_gpu_pf_ms_env : steal_pol.default_gpu_pf_ref_ms;
  const double gpu_dec_ref_ms = (bw_gpu_dec_ms_env > 0.0) ? bw_gpu_dec_ms_env : steal_pol.default_gpu_dec_ref_ms;
  const int dec_gpu_min_cold = steal_pol.min_cold_experts;

  const bool use_bw_pf_balance =
      (cc_major_ >= 8) && defer_gpu_cold && !skip_cpu_cold_dispatch && (max_cpu_nt > 0) &&
      (M >= 128) && !cpu_nt_explicit && (pf_cpu_nt_env < 0) && (override_cpu_max_nt < 0);
  // Decode GPU steal defaults OFF on high-core Vtq3Fast hosts (where CPU VNNI reads 1x DRAM vs 3x for copy+H2D),
  // but auto-activates on single-GPU Hopper+ (`cc_major >= 9`) when CPU runs canonical VTQ on <=32 threads:
  // M >= 1 (`RAW`, `DSpark`, `C=8/16`) with zero-copy pinned cold arena, or M >= 3 without zero-copy pinning.
  const bool auto_hopper_dec_steal = steal_pol.auto_hopper_dec_steal;
  const bool use_bw_dec_balance =
      is_ada_or_newer && defer_gpu_cold && !skip_cpu_cold_dispatch && (max_cpu_nt > 0) &&
      (M <= Config::kMaxSpecWindow) && !cpu_nt_explicit && (ep_size_ == 1) &&
      ((dec_gpu_cold_env > 0) || auto_hopper_dec_steal);

  if (use_bw_pf_balance || use_bw_dec_balance) {
    thread_local std::vector<Group*> active_cold;
    active_cold.clear();
    for (auto& g : all_cold_groups) {
      if (tail_skip_rank > 0 && M <= 16 && cold_min_rank[g.expert] >= tail_skip_rank) continue;
      active_cold.push_back(&g);
    }
    const bool do_steal =
        use_bw_pf_balance || (static_cast<int>(active_cold.size()) >= dec_gpu_min_cold);
    if (do_steal && !active_cold.empty()) {
      std::sort(active_cold.begin(), active_cold.end(),
                [](const Group* a, const Group* b) { return a->size() > b->size(); });
      auto can_gpu_stage = [&](int idx) -> bool {
        if (idx < 0 || static_cast<size_t>(idx) >= striped_slabs_.size()) return false;
        const auto& st = striped_slabs_[static_cast<size_t>(idx)];
        if (st.vtq3_fast || st.vtq2_fast) {
          return static_cast<size_t>(idx) < raw_cold_w1_.size() && raw_cold_w1_[static_cast<size_t>(idx)] != nullptr;
        }
        return has_host_copy(idx);
      };
      static const bool bw_cpu_base_explicit = (std::getenv("VXDS_BW_CPU_MS") != nullptr);
      static const bool bw_cpu_slope_explicit = (std::getenv("VXDS_BW_CPU_SLOPE_MS") != nullptr);
      const int bal_cpu_thr = std::max(1, cpu_moe_num_threads());
      const double bal_thr_sc = (bal_cpu_thr < 64) ? std::min(3.0, 64.0 / static_cast<double>(bal_cpu_thr)) : 1.0;
      auto est_cpu = [&](int idx, int nt) -> double {
        const double sc = std::max(0.4, static_cast<double>(expert_slabs_[static_cast<size_t>(idx)]) / 13824000.0);
        const auto& st_e = striped_slabs_[static_cast<size_t>(idx)];
        const bool is_fast = st_e.vtq3_fast || st_e.vtq2_fast;
        const double c_base = bw_cpu_base_explicit ? bw_cpu_base_ms : (is_fast ? bw_cpu_base_ms : (0.190 * bal_thr_sc));
        const double c_slope = bw_cpu_slope_explicit ? bw_cpu_slope_ms : (is_fast ? bw_cpu_slope_ms : (0.028 * bal_thr_sc));
        return (c_base + c_slope * static_cast<double>(nt)) * sc;
      };
      auto est_gpu = [&](int idx, int nt) -> double {
        const double sc = std::max(0.4, static_cast<double>(expert_slabs_[static_cast<size_t>(idx)]) / 13824000.0);
        if (use_bw_pf_balance) {
          return gpu_pf_ref_ms * sc + 0.0008 * static_cast<double>(nt);
        }
        return gpu_dec_ref_ms * sc + 0.008 * static_cast<double>(nt);
      };
      double cpu_tot = 0.0;
      double gpu_tot = use_bw_pf_balance ? (0.10 + 0.03 * static_cast<double>(hot_groups.size()))
                                         : (0.10 + 0.015 * static_cast<double>(hot_groups.size()));
      for (Group* gp : active_cold) {
        const int idx = key_to_idx(layer_id, gp->expert);
        cpu_tot += est_cpu(idx, gp->size());
      }
      int stolen = 0;
      for (Group* gp : active_cold) {
        const int nt = gp->size();
        const int idx = key_to_idx(layer_id, gp->expert);
        const bool forced_gpu = (force_gpu_cold_expert >= 0 && gp->expert == force_gpu_cold_expert) ||
                                (force_gpu_cold_mask != nullptr && force_gpu_cold_mask[gp->expert] != 0);
        bool to_gpu = false;
        if (can_gpu_stage(idx)) {
          if (forced_gpu) {
            to_gpu = true;
          } else if (use_bw_dec_balance && dec_gpu_steal_max >= 0 && stolen >= dec_gpu_steal_max) {
            to_gpu = false;
          } else {
            const double ci = est_cpu(idx, nt);
            const double gi = est_gpu(idx, nt);
            const double wall_before = std::max(cpu_tot, gpu_tot);
            const double wall_after = std::max(cpu_tot - ci, gpu_tot + gi);
            if (wall_after + 1e-6 < wall_before) {
              to_gpu = true;
              cpu_tot -= ci;
              gpu_tot += gi;
            }
          }
        }
        if (to_gpu) {
          ++stolen;
          stats_.ram_h2d_misses += static_cast<uint64_t>(nt);
          gpu_cold.push_back(gp);
        } else {
          stats_.ram_cpu_misses += static_cast<uint64_t>(nt);
          cpu_cold.push_back(gp);
        }
      }
    } else {
      for (Group* gp : active_cold) {
        const int nt = gp->size();
        const bool forced_gpu = (force_gpu_cold_expert >= 0 && gp->expert == force_gpu_cold_expert) ||
                                (force_gpu_cold_mask != nullptr && force_gpu_cold_mask[gp->expert] != 0);
        if (!forced_gpu && nt <= max_cpu_nt) {
          stats_.ram_cpu_misses += static_cast<uint64_t>(nt);
          cpu_cold.push_back(gp);
        } else {
          stats_.ram_h2d_misses += static_cast<uint64_t>(nt);
          gpu_cold.push_back(gp);
        }
      }
    }
  } else {
    int eff_cpu_nt = max_cpu_nt;
    if (!cpu_nt_explicit && M >= 128) {
      if (pf_cpu_nt_env >= 0) {
        eff_cpu_nt = (max_cpu_nt > 0) ? pf_cpu_nt_env : 0;
      } else if (override_cpu_max_nt >= 0) {
        eff_cpu_nt = (max_cpu_nt > 0) ? override_cpu_max_nt : 0;
      } else {
        const int def_pf = defer_gpu_cold ? ((M >= 2048) ? 44 : ((M >= 512) ? 24 : 10)) : 4;
        eff_cpu_nt = (max_cpu_nt > 0) ? def_pf : 0;
      }
    }
    for (auto& g : all_cold_groups) {
      if (tail_skip_rank > 0 && M <= 16 && cold_min_rank[g.expert] >= tail_skip_rank) {
        continue;
      }
      const int nt = g.size();
      const bool forced_gpu = (force_gpu_cold_expert >= 0 && g.expert == force_gpu_cold_expert) ||
                              (force_gpu_cold_mask != nullptr && force_gpu_cold_mask[g.expert] != 0);
      if (!forced_gpu && eff_cpu_nt > 0 && nt <= eff_cpu_nt) {
        stats_.ram_cpu_misses += static_cast<uint64_t>(nt);
        if (!skip_cpu_cold_dispatch) {
          cpu_cold.push_back(&g);
        }
      } else {
        stats_.ram_h2d_misses += static_cast<uint64_t>(nt);
        gpu_cold.push_back(&g);
      }
    }
  }

  const bool run_cpu_here = (!cpu_cold.empty() && out_deferred_cpu_cold == nullptr);

  if (run_cpu_here && M > max_cpu_m_) {
    cudaStreamSynchronize(compute_stream);
    y_h2d_pending_ = false;
    if (x_host_pin_) { cudaFreeHost(x_host_pin_); x_host_pin_ = nullptr; }
    if (y_cold_pin_) { cudaFreeHost(y_cold_pin_); y_cold_pin_ = nullptr; }
    if (y_cold_dev_) { cudaFree(y_cold_dev_); y_cold_dev_ = nullptr; }
    const int prev_cap = max_cpu_m_;
    max_cpu_m_ = 0;
    const int new_cap = (M >= 512) ? M : std::max(M, std::max(64, prev_cap * 2));
    cudaError_t ce = cudaMallocHost(&x_host_pin_, static_cast<size_t>(new_cap) * Config::kDim * sizeof(uint16_t));
    if (ce == cudaSuccess && x_host_pin_) {
      ce = cudaMallocHost(&y_cold_pin_, static_cast<size_t>(new_cap) * Config::kDim * sizeof(float));
    }
    if (ce == cudaSuccess && y_cold_pin_) {
      ce = cudaMalloc(&y_cold_dev_, static_cast<size_t>(new_cap) * Config::kDim * sizeof(float));
    }
    if (ce != cudaSuccess || !x_host_pin_ || !y_cold_pin_ || !y_cold_dev_) {
      if (x_host_pin_) { cudaFreeHost(x_host_pin_); x_host_pin_ = nullptr; }
      if (y_cold_pin_) { cudaFreeHost(y_cold_pin_); y_cold_pin_ = nullptr; }
      if (y_cold_dev_) { cudaFree(y_cold_dev_); y_cold_dev_ = nullptr; }
      last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
      last_err_msg_ = std::string("GpuExpertPool: CPU-cold buffer realloc failed on GPU ") + std::to_string(dev_) +
                      ": " + cudaGetErrorString(last_err_);
      std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
      return;
    }
    max_cpu_m_ = new_cap;
  }

  const bool need_x_d2h = (run_cpu_here && x_host_opt == nullptr);
  if (need_x_d2h) {
    cudaMemcpyAsync(x_host_pin_, x_dev, static_cast<size_t>(M) * Config::kDim * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, h2d_stream_);
    cudaEventRecord(x_d2h_done_, h2d_stream_);
  }

  int total_pairs = 0;
  int max_ntok = 0;
  for (const auto& g : hot_groups) {
    const int nt = g.size();
    total_pairs += nt;
    if (nt > max_ntok) max_ntok = nt;
  }
  for (const Group* gp : gpu_cold) {
    const int nt = gp->size();
    total_pairs += nt;
    if (nt > max_ntok) max_ntok = nt;
  }
  // Grow tiny 12 B/pair token index/slot/weight buffers independently of 9.2 KB/row intermediate scratch!
  const int need_pairs = std::max(total_pairs, max_ntok);
  if (need_pairs > max_tok_pairs_) {
    cudaStreamSynchronize(compute_stream);
    if (tok_ids_dev_) { cudaFree(tok_ids_dev_); tok_ids_dev_ = nullptr; }
    if (tok_slots_dev_) { cudaFree(tok_slots_dev_); tok_slots_dev_ = nullptr; }
    if (tok_weights_dev_) { cudaFree(tok_weights_dev_); tok_weights_dev_ = nullptr; }
    if (tok_ids_pin_) { cudaFreeHost(tok_ids_pin_); tok_ids_pin_ = nullptr; }
    if (tok_slots_pin_) { cudaFreeHost(tok_slots_pin_); tok_slots_pin_ = nullptr; }
    if (tok_weights_pin_) { cudaFreeHost(tok_weights_pin_); tok_weights_pin_ = nullptr; }
    const int prev_pairs = max_tok_pairs_;
    max_tok_pairs_ = 0;
    const int new_pairs = (need_pairs >= 1024) ? (need_pairs + 256) : std::max(need_pairs, std::max(256, prev_pairs * 2));
    cudaError_t ce = cudaMalloc(&tok_ids_dev_, static_cast<size_t>(new_pairs) * sizeof(int32_t));
    if (ce == cudaSuccess && tok_ids_dev_) {
      ce = cudaMalloc(&tok_slots_dev_, static_cast<size_t>(new_pairs) * sizeof(int32_t));
    }
    if (ce == cudaSuccess && tok_slots_dev_) {
      ce = cudaMalloc(&tok_weights_dev_, static_cast<size_t>(new_pairs) * sizeof(float));
    }
    if (ce == cudaSuccess && tok_weights_dev_) {
      ce = cudaMallocHost(&tok_ids_pin_, static_cast<size_t>(new_pairs) * sizeof(int32_t));
    }
    if (ce == cudaSuccess && tok_ids_pin_) {
      ce = cudaMallocHost(&tok_slots_pin_, static_cast<size_t>(new_pairs) * sizeof(int32_t));
    }
    if (ce == cudaSuccess && tok_slots_pin_) {
      ce = cudaMallocHost(&tok_weights_pin_, static_cast<size_t>(new_pairs) * sizeof(float));
    }
    if (ce != cudaSuccess || !tok_ids_dev_ || !tok_slots_dev_ || !tok_weights_dev_ ||
        !tok_ids_pin_ || !tok_slots_pin_ || !tok_weights_pin_) {
      if (tok_ids_dev_) { cudaFree(tok_ids_dev_); tok_ids_dev_ = nullptr; }
      if (tok_slots_dev_) { cudaFree(tok_slots_dev_); tok_slots_dev_ = nullptr; }
      if (tok_weights_dev_) { cudaFree(tok_weights_dev_); tok_weights_dev_ = nullptr; }
      if (tok_ids_pin_) { cudaFreeHost(tok_ids_pin_); tok_ids_pin_ = nullptr; }
      if (tok_slots_pin_) { cudaFreeHost(tok_slots_pin_); tok_slots_pin_ = nullptr; }
      if (tok_weights_pin_) { cudaFreeHost(tok_weights_pin_); tok_weights_pin_ = nullptr; }
      last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
      last_err_msg_ = std::string("GpuExpertPool: tok_ids/weights realloc failed on GPU ") + std::to_string(dev_) +
                      ": " + cudaGetErrorString(last_err_);
      std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
      return;
    }
    max_tok_pairs_ = new_pairs;
  }

  // Wave D Zero-OOM Bounded Intermediate Scratch: soft-cap scratch_inter_dev_ at 2048 rows (~18 MiB) on
  // small/medium GPUs so super-chunk prefill NEVER OOMs at 100% VRAM; on Hopper sm_90a with native VTQ
  // WGMMA active (80-141 GiB), raise soft-cap to 8192 rows (~64 MiB, with automatic halving fallback on OOM)
  // so 16K prefill launches large 132-SM-saturating batched WGMMA grids instead of fragmenting sub-batches.
  const bool hop_wgmma_vtq_active =
#if defined(CX_ARCH_PACK_HOPPER)
      !strict_lossless_ && vx::arch::hopper::hopper_ds41_wgmma_moe_active(dev_);
#else
      false;
#endif
  const int kScratchInterSoftCap = hop_wgmma_vtq_active ? 8192 : 2048;
  const int want_scratch = std::max(max_ntok, std::min(need_pairs, kScratchInterSoftCap));
  if (want_scratch > max_scratch_toks_) {
    cudaStreamSynchronize(compute_stream);
    const int min_req = std::max(1, max_ntok);
    int try_cap = (want_scratch >= 1024) ? want_scratch : std::max(want_scratch, std::max(256, max_scratch_toks_ * 2));
    if (try_cap > kScratchInterSoftCap && min_req <= kScratchInterSoftCap) try_cap = kScratchInterSoftCap;
    float* new_scr = nullptr;
    cudaError_t ce = cudaErrorMemoryAllocation;
    // Try growing without freeing the working buffer first; if VRAM is very tight, try after freeing old buffer!
    for (int attempt = 0; attempt < 2 && !new_scr; ++attempt) {
      if (attempt == 1 && scratch_inter_dev_ != nullptr) {
        if (max_scratch_toks_ >= min_req) {
          // Existing scratch already covers max_ntok; keep it and sub-batch with zero OOM!
          (void)cudaGetLastError();
          ce = cudaSuccess;
          break;
        }
        cudaFree(scratch_inter_dev_);
        scratch_inter_dev_ = nullptr;
        max_scratch_toks_ = 0;
      }
      int c = try_cap;
      while (c >= min_req) {
        ce = cudaMalloc(&new_scr, static_cast<size_t>(c) * Config::kMoeInterDim * sizeof(float));
        if (ce == cudaSuccess && new_scr != nullptr) {
          try_cap = c;
          break;
        }
        (void)cudaGetLastError();
        new_scr = nullptr;
        if (c == min_req) break;
        c = std::max(min_req, c / 2);
      }
    }
    if (new_scr != nullptr) {
      if (scratch_inter_dev_) cudaFree(scratch_inter_dev_);
      scratch_inter_dev_ = new_scr;
      max_scratch_toks_ = try_cap;
    } else if (max_scratch_toks_ < min_req || scratch_inter_dev_ == nullptr) {
      last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
      last_err_msg_ = std::string("GpuExpertPool: scratch buffer realloc failed on GPU ") + std::to_string(dev_) +
                      ": " + cudaGetErrorString(last_err_);
      std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
      return;
    }
  }

  // Wave 6A P0-2 + Wave 6B P1-2: Zero-memset compacted indexed canonical `k = 0..topk-1` FP32 MoE down-projection
  // reduction during prefill (4x smaller VRAM on TP=4, 2x smaller on TP=2, 0 B cudaMemset, direct non-atomic STG.E!).
  static const int det_prefill_env = []() -> int {
    if (const char* e = std::getenv("VXDS_DET_PREFILL"); e && *e) return std::atoi(e);
    return -1;
  }();
  const bool want_det_slots =
      (total_pairs > 0) &&
      ((det_prefill_env > 0 && M > 1) ||
       (det_prefill_env != 0 && strict_lossless_ && M > Config::kMaxSpecWindow));
  bool use_det_slots = false;
  const size_t total_slots = static_cast<size_t>(M) * static_cast<size_t>(topk);
  if (want_det_slots) {
    const size_t need_rows = static_cast<size_t>(total_pairs);
    if (need_rows > det_y_slots_cap_) {
      size_t f_now = 0, t_now = 0;
      // Wave 6C Fix 1C-3: Allocate +25% + 128 rows headroom on initial growth so router imbalance across
      // micro-batches never triggers mid-prefill cudaStreamSynchronize + realloc churn!
      const size_t try_rows = std::min<size_t>(total_slots, need_rows + (need_rows >> 2) + size_t{128});
      const size_t try_bytes = try_rows * static_cast<size_t>(Config::kDim) * sizeof(float);
      const size_t min_bytes = need_rows * static_cast<size_t>(Config::kDim) * sizeof(float);
      const size_t cur_bytes = det_y_slots_cap_ * static_cast<size_t>(Config::kDim) * sizeof(float);
      if (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess &&
          (f_now + cur_bytes) >= min_bytes + (24ULL << 20)) {
        const cudaError_t sce = cudaStreamSynchronize(compute_stream);
        if (sce != cudaSuccess) {
          last_err_ = sce;
          last_err_msg_ = std::string("GpuExpertPool: pre-realloc det_y_slots sync failed on GPU ") +
                          std::to_string(dev_) + ": " + cudaGetErrorString(sce);
          std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
          return;
        }
        if (det_y_slots_dev_) {
          cudaFree(det_y_slots_dev_);
          det_y_slots_dev_ = nullptr;
          det_y_slots_cap_ = 0;
        }
        size_t alloc_rows = ((f_now + cur_bytes) >= try_bytes + (24ULL << 20)) ? try_rows : need_rows;
        size_t alloc_bytes = alloc_rows * static_cast<size_t>(Config::kDim) * sizeof(float);
        if (cudaMalloc(&det_y_slots_dev_, alloc_bytes) == cudaSuccess && det_y_slots_dev_ != nullptr) {
          det_y_slots_cap_ = alloc_rows;
        } else {
          (void)cudaGetLastError();
          det_y_slots_dev_ = nullptr;
          if (alloc_rows > need_rows &&
              cudaMalloc(&det_y_slots_dev_, min_bytes) == cudaSuccess && det_y_slots_dev_ != nullptr) {
            det_y_slots_cap_ = need_rows;
          } else {
            (void)cudaGetLastError();
            det_y_slots_dev_ = nullptr;
            det_y_slots_cap_ = 0;
          }
        }
      }
    }
    if (det_y_slots_dev_ != nullptr && det_y_slots_cap_ >= need_rows && total_slots > det_slot_to_row_cap_) {
      const cudaError_t sce = cudaStreamSynchronize(compute_stream);
      if (sce != cudaSuccess) {
        last_err_ = sce;
        last_err_msg_ = std::string("GpuExpertPool: pre-realloc det_slot_to_row sync failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(sce);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      if (det_slot_to_row_dev_) { cudaFree(det_slot_to_row_dev_); det_slot_to_row_dev_ = nullptr; }
      if (det_slot_to_row_pin_) { cudaFreeHost(det_slot_to_row_pin_); det_slot_to_row_pin_ = nullptr; }
      det_slot_to_row_cap_ = 0;
      const size_t new_cap = std::max(total_slots, static_cast<size_t>(512 * Config::kNumExpertsPerTok));
      if (cudaMalloc(&det_slot_to_row_dev_, new_cap * sizeof(int32_t)) == cudaSuccess && det_slot_to_row_dev_ &&
          cudaMallocHost(&det_slot_to_row_pin_, new_cap * sizeof(int32_t)) == cudaSuccess && det_slot_to_row_pin_) {
        det_slot_to_row_cap_ = new_cap;
      } else {
        (void)cudaGetLastError();
        if (det_slot_to_row_dev_) { cudaFree(det_slot_to_row_dev_); det_slot_to_row_dev_ = nullptr; }
        if (det_slot_to_row_pin_) { cudaFreeHost(det_slot_to_row_pin_); det_slot_to_row_pin_ = nullptr; }
        det_slot_to_row_cap_ = 0;
      }
    }
    if (det_y_slots_dev_ != nullptr && det_y_slots_cap_ >= need_rows &&
        det_slot_to_row_dev_ != nullptr && det_slot_to_row_pin_ != nullptr && det_slot_to_row_cap_ >= total_slots) {
      std::fill(det_slot_to_row_pin_, det_slot_to_row_pin_ + total_slots, -1);
      use_det_slots = true;
    }
  }
  float* const gpu_y_target = use_det_slots ? det_y_slots_dev_ : y_accum_dev;
  const int32_t* const gpu_dn_ids = use_det_slots ? tok_slots_dev_ : nullptr;

  thread_local std::vector<int> hot_off, cold_off;
  hot_off.resize(hot_groups.size());
  cold_off.resize(gpu_cold.size());
  int cursor = 0;
  for (size_t i = 0; i < hot_groups.size(); ++i) {
    hot_off[i] = cursor;
    const int nt = hot_groups[i].size();
    std::memcpy(tok_ids_pin_ + cursor, hot_groups[i].tok_data(), static_cast<size_t>(nt) * sizeof(int32_t));
    if (use_det_slots) {
      const int32_t* sdata = hot_groups[i].slot_data();
      for (int j = 0; j < nt; ++j) {
        const int row_id = cursor + j;
        tok_slots_pin_[row_id] = row_id;
        const int32_t s = sdata[j];
        if (s >= 0 && static_cast<size_t>(s) < total_slots) det_slot_to_row_pin_[s] = row_id;
      }
    }
    std::memcpy(tok_weights_pin_ + cursor, hot_groups[i].wt_data(), static_cast<size_t>(nt) * sizeof(float));
    cursor += nt;
  }
  for (size_t i = 0; i < gpu_cold.size(); ++i) {
    cold_off[i] = cursor;
    const int nt = gpu_cold[i]->size();
    std::memcpy(tok_ids_pin_ + cursor, gpu_cold[i]->tok_data(), static_cast<size_t>(nt) * sizeof(int32_t));
    if (use_det_slots) {
      const int32_t* sdata = gpu_cold[i]->slot_data();
      for (int j = 0; j < nt; ++j) {
        const int row_id = cursor + j;
        tok_slots_pin_[row_id] = row_id;
        const int32_t s = sdata[j];
        if (s >= 0 && static_cast<size_t>(s) < total_slots) det_slot_to_row_pin_[s] = row_id;
      }
    }
    std::memcpy(tok_weights_pin_ + cursor, gpu_cold[i]->wt_data(), static_cast<size_t>(nt) * sizeof(float));
    cursor += nt;
  }
  if (total_pairs > 0) {
    cudaMemcpyAsync(tok_ids_dev_, tok_ids_pin_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, compute_stream);
    if (use_det_slots) {
      cudaMemcpyAsync(tok_slots_dev_, tok_slots_pin_, static_cast<size_t>(total_pairs) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, compute_stream);
      cudaMemcpyAsync(det_slot_to_row_dev_, det_slot_to_row_pin_, total_slots * sizeof(int32_t),
                      cudaMemcpyHostToDevice, compute_stream);
    }
    cudaMemcpyAsync(tok_weights_dev_, tok_weights_pin_, static_cast<size_t>(total_pairs) * sizeof(float),
                    cudaMemcpyHostToDevice, compute_stream);
  }

  // Partition GPU work across all 8 supported expert dtypes (`MXFP4`, `NVFP3`, `VTQ_T2..T5`)
  thread_local std::vector<int> hot_by_dt[kNumExpertBuckets], gcold_by_dt[kNumExpertBuckets];
  for (int di = 0; di < kNumExpertBuckets; ++di) {
    hot_by_dt[di].clear();
    gcold_by_dt[di].clear();
  }
  for (int i = 0; i < static_cast<int>(hot_groups.size()); ++i) {
    const int idx = key_to_idx(layer_id, hot_groups[static_cast<size_t>(i)].expert);
    hot_by_dt[expert_dtype_bucket(expert_dtypes_[static_cast<size_t>(idx)])].push_back(i);
  }
  for (int i = 0; i < static_cast<int>(gpu_cold.size()); ++i) {
    const int idx = key_to_idx(layer_id, gpu_cold[static_cast<size_t>(i)]->expert);
    gcold_by_dt[expert_dtype_bucket(expert_dtypes_[static_cast<size_t>(idx)])].push_back(i);
  }

  const int n_hot_all = static_cast<int>(hot_groups.size());
  if (n_hot_all > max_hot_tasks_) {
    cudaStreamSynchronize(compute_stream);
    if (hot_tasks_dev_) { cudaFree(hot_tasks_dev_); hot_tasks_dev_ = nullptr; }
    if (hot_tasks_pin_) { cudaFreeHost(hot_tasks_pin_); hot_tasks_pin_ = nullptr; }
    const int prev_cap = max_hot_tasks_;
    max_hot_tasks_ = 0;
    const int new_cap = std::max(n_hot_all, std::max(384, prev_cap * 2));
    cudaError_t ce = cudaMalloc(&hot_tasks_dev_, static_cast<size_t>(new_cap) * sizeof(kern::HotExpertTask));
    if (ce == cudaSuccess && hot_tasks_dev_) {
      ce = cudaMallocHost(&hot_tasks_pin_, static_cast<size_t>(new_cap) * sizeof(kern::HotExpertTask));
    }
    if (ce != cudaSuccess || !hot_tasks_dev_ || !hot_tasks_pin_) {
      if (hot_tasks_dev_) { cudaFree(hot_tasks_dev_); hot_tasks_dev_ = nullptr; }
      if (hot_tasks_pin_) { cudaFreeHost(hot_tasks_pin_); hot_tasks_pin_ = nullptr; }
      last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
      last_err_msg_ = std::string("GpuExpertPool: hot_tasks buffer realloc failed on GPU ") + std::to_string(dev_) +
                      ": " + cudaGetErrorString(last_err_);
      std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
      return;
    }
    max_hot_tasks_ = new_cap;
  }

  static const int merge_hot_max_m = []() {
    if (const char* e = std::getenv("VXDS_MERGE_HOT_MAX_M")) return std::atoi(e);
    return 4;
  }();
  // Wave C.2 + D: Bucket VTQ hot tasks into nt in {1, 2..8, 9..16, 17+} AND automatically sub-batch
  // whenever cumulative intermediate rows exceed `max_scratch_toks_` (zero OOM at 100% VRAM!).
  static constexpr int kNtBuckets = 4;
  auto* tasks_h = static_cast<kern::HotExpertTask*>(hot_tasks_pin_);
  struct HotSubBatch {
    int off = 0;
    int cnt = 0;
    int inter = 0;
    int max_m = 0;
  };
  thread_local std::vector<HotSubBatch> dt_batches[kNumExpertBuckets];
  thread_local std::vector<int> hot_vtq_cublas[kNumExpertBuckets];
  for (int di = 0; di < kNumExpertBuckets; ++di) {
    dt_batches[di].clear();
    hot_vtq_cublas[di].clear();
  }
  static const bool vtq_cublas_min_explicit = []() {
    const char* e = std::getenv("VXDS_VTQ_CUBLAS_MIN_NT");
    return (e != nullptr && *e != '\0');
  }();
  // On Hopper sm_90a with native INT8 WGMMA active, keep nt >= 17 hot VTQ experts INSIDE dt_batches so
  // hopper_ds41_try_vtq_moe_batched launches 132-SM-saturating batched grids instead of 10,000+ single-expert
  // 32-CTA launches (still respects explicit VXDS_VTQ_CUBLAS_MIN_NT override for A/B).
  const int vtq_cublas_min =
      (hop_wgmma_vtq_active && !vtq_cublas_min_explicit) ? 0 : kern::vtq_cublas_min_nt();
  const int scr_cap = std::max(1, max_scratch_toks_);
  int write_i = 0;
  for (int di = 0; di < kNumExpertBuckets; ++di) {
    if (hot_by_dt[di].empty()) continue;
    auto& out_b = dt_batches[di];
    const bool is_vtq_dt = is_vtq_dtype(kExpertBucketDtypes[di]);
    int max_nt_dt = 0;
    for (int hi : hot_by_dt[di]) {
      const int nt = hot_groups[static_cast<size_t>(hi)].size();
      if (is_vtq_dt && vtq_cublas_min > 0 && nt >= vtq_cublas_min) {
        hot_vtq_cublas[di].push_back(hi);
        continue;
      }
      if (nt > max_nt_dt) max_nt_dt = nt;
    }
    auto emit_sub_batches = [&](auto&& pred) {
      HotSubBatch cur {write_i, 0, 0, 0};
      for (int hi : hot_by_dt[di]) {
        const int nt = hot_groups[static_cast<size_t>(hi)].size();
        if (is_vtq_dt && vtq_cublas_min > 0 && nt >= vtq_cublas_min) continue;
        if (!pred(nt)) continue;
        if (cur.cnt > 0 && cur.inter + nt > scr_cap) {
          out_b.push_back(cur);
          cur = {write_i, 0, 0, 0};
        }
        const int idx = key_to_idx(layer_id, hot_groups[static_cast<size_t>(hi)].expert);
        tasks_h[write_i++] = {vram_ptrs_[static_cast<size_t>(idx)], hot_off[static_cast<size_t>(hi)], nt, cur.inter};
        cur.inter += nt;
        if (nt > cur.max_m) cur.max_m = nt;
        ++cur.cnt;
      }
      if (cur.cnt > 0) out_b.push_back(cur);
    };
    // Note: VTQ uses DirectRegBook dp4a for max_m<=2 and 0x6000 HMMA.884 for max_m>=3, so keep nt==1 split for VTQ when max_nt_dt>=3!
    const int merge_cap = is_vtq_dt ? std::min(2, merge_hot_max_m) : merge_hot_max_m;
    if (max_nt_dt >= 2 && max_nt_dt <= merge_cap) {
      emit_sub_batches([](int) { return true; });
    } else if (is_vtq_dt) {
      auto nt_bucket = [hop_wgmma_vtq_active](int nt) -> int {
        if (hop_wgmma_vtq_active) {
          if (nt <= 1) return 0;
          if (nt <= 7) return 1;
          if (nt <= 32) return 2;  // BN=32 Hopper INT8 WGMMA batched
          return 3;                // BN=64 Hopper INT8 WGMMA batched
        }
        if (nt <= 1) return 0;
        if (nt <= 8) return 1;
        if (nt <= 16) return 2;
        return 3;
      };
      for (int bk = 0; bk < kNtBuckets; ++bk) {
        emit_sub_batches([&](int nt) { return nt_bucket(nt) == bk; });
      }
    } else {
      emit_sub_batches([](int nt) { return nt == 1; });
      emit_sub_batches([](int nt) { return nt != 1; });
    }
  }
  if (write_i > 0) {
    cudaMemcpyAsync(hot_tasks_dev_, hot_tasks_pin_, static_cast<size_t>(write_i) * sizeof(kern::HotExpertTask),
                    cudaMemcpyHostToDevice, compute_stream);
  }
  const auto* tasks_d = static_cast<const kern::HotExpertTask*>(hot_tasks_dev_);

  // Codex R7 P1-2: Compute exact GPU-wide VTQ FP16 rotated-activation requirement across ALL scheduled
  // batched, large-nt cuBLAS, eager-cold, AND deferred-cold VTQ experts so prequant NEVER allocates or
  // strictly aborts on unused `x_rot_f16` when every scheduled VTQ expert uses `VtqAct128`!
  int vtq_max_batched_m = 0;
  int vtq_max_single_or_cold_nt = 0;
  for (int di = 0; di < kNumExpertBuckets; ++di) {
    if (!is_vtq_dtype(kExpertBucketDtypes[di])) continue;
    for (const auto& sb : dt_batches[di]) {
      if (sb.cnt > 0) vtq_max_batched_m = std::max(vtq_max_batched_m, std::max(1, sb.max_m));
    }
    for (int hi : hot_vtq_cublas[di]) {
      vtq_max_single_or_cold_nt = std::max(vtq_max_single_or_cold_nt, hot_groups[static_cast<size_t>(hi)].size());
    }
    for (int ci : gcold_by_dt[di]) {
      vtq_max_single_or_cold_nt = std::max(vtq_max_single_or_cold_nt, gpu_cold[static_cast<size_t>(ci)]->size());
    }
  }
  const bool vtq_need_f16 = ds41_vtq_plan_requires_f16_scratch(
      kern::vtq_prefill_f16_enabled(), M, vtq_max_batched_m, vtq_max_single_or_cold_nt);

  bool vtq_prequant_done = false;
  for (int di = 0; di < kNumExpertBuckets; ++di) {
    if (hot_by_dt[di].empty() && gcold_by_dt[di].empty()) continue;
    const DType dt = kExpertBucketDtypes[di];
    const auto& gc_list = gcold_by_dt[di];

    const int inline_s0 = stage_next_slot_;
    if (!gc_list.empty() && !defer_gpu_cold) {
      const int idx0 = key_to_idx(layer_id, gpu_cold[static_cast<size_t>(gc_list[0])]->expert);
      const size_t sb0 = expert_slabs_[static_cast<size_t>(idx0)];
      const uint8_t* zc0 = pinned_zc_cold_ptr(idx0);
      const uint8_t* h2d_src0 = zc0;
      if (h2d_src0 == nullptr) {
        if (stage_h2d_inflight_[inline_s0]) {
          cudaEventSynchronize(stage_h2d_done_[inline_s0]);
          stage_h2d_inflight_[inline_s0] = false;
        }
        copy_cold_expert_to_buf(idx0, stage_host_[inline_s0]);
        h2d_src0 = stage_host_[inline_s0];
      }
      if (stage_dev_inflight_[inline_s0]) {
        cudaStreamWaitEvent(h2d_stream_, stage_done_[inline_s0], 0);
        stage_dev_inflight_[inline_s0] = false;
      }
      if (is_vtq_dtype(dt) && stage_dev_raw_[inline_s0] != nullptr) {
        cudaMemcpyAsync(stage_dev_raw_[inline_s0], h2d_src0, sb0, cudaMemcpyHostToDevice, h2d_stream_);
        cudaEventRecord(stage_h2d_done_[inline_s0], h2d_stream_);
      } else {
        cudaMemcpyAsync(stage_dev_[inline_s0], h2d_src0, sb0, cudaMemcpyHostToDevice, h2d_stream_);
        cudaEventRecord(stage_ready_[inline_s0], h2d_stream_);
        if (zc0 == nullptr) {
          cudaEventRecord(stage_h2d_done_[inline_s0], h2d_stream_);
        }
      }
      if (zc0 == nullptr) {
        stage_h2d_inflight_[inline_s0] = true;
      }
      stats_.h2d_bytes += sb0;
    }

    // Pre-quantize `[M, dim]` activation once (all VTQ tiers share the exact same `VtqAct128` rotated scratch!).
    // Codex R4 P0-1: Skip wasted eager non-VTQ prequant when all experts of `dt` are deferred (run_deferred_gpu_cold
    // re-prequants per non-VTQ dtype transition so MXFP4 [0,1,2,3] & NVFP3 [0,2,4,6] can never collide in x_q8!).
    const bool need_eager_prequant = is_vtq_dtype(dt)
                                         ? (!vtq_prequant_done)
                                         : (!hot_by_dt[di].empty() || (!gc_list.empty() && !defer_gpu_cold));
    if (need_eager_prequant) {
      if (!kern::launch_moe_prequant_x_sm70(x_dev, M, Config::kDim, dt, compute_stream, -1, strict_lossless_,
                                            is_vtq_dtype(dt) ? vtq_need_f16 : false,
                                            strict_lossless_ || use_det_slots)) {
        const cudaError_t ce = cudaGetLastError();
        if (!gc_list.empty() && !defer_gpu_cold) (void)cudaStreamSynchronize(h2d_stream_);
        last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
        last_err_msg_ = std::string("GpuExpertPool: MoE activation scratch alloc failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      if (is_vtq_dtype(dt)) vtq_prequant_done = true;
    }

    for (const auto& sb : dt_batches[di]) {
      if (sb.cnt <= 0) continue;
      if (!kern::launch_moe_experts_batched_sm70(
              x_dev, tok_ids_dev_, tok_weights_dev_,
              tasks_d + sb.off, sb.cnt, std::max(1, sb.max_m), dt,
              gpu_y_target, scratch_inter_dev_, Config::kDim, Config::kMoeInterDim,
              Config::kSwigluLimit, compute_stream, sb.inter, 0, -1, M, -1, strict_lossless_,
              gpu_dn_ids)) {
        const cudaError_t ce = cudaGetLastError();
        if (!gc_list.empty() && !defer_gpu_cold) (void)cudaStreamSynchronize(h2d_stream_);
        last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
        last_err_msg_ = std::string("GpuExpertPool: batched MoE scratch alloc failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      if (d_imp_mid_dev != nullptr) {
        kern::launch_accum_sq_f32(scratch_inter_dev_, d_imp_mid_dev, sb.inter, Config::kMoeInterDim, compute_stream);
      }
    }

    for (int hi : hot_vtq_cublas[di]) {
      const int idx = key_to_idx(layer_id, hot_groups[static_cast<size_t>(hi)].expert);
      const int nt = hot_groups[static_cast<size_t>(hi)].size();
      if (!kern::launch_moe_expert_prequant_vtq_sm70(
              tok_ids_dev_ + hot_off[static_cast<size_t>(hi)],
              tok_weights_dev_ + hot_off[static_cast<size_t>(hi)], nt,
              vram_ptrs_[static_cast<size_t>(idx)], dt, gpu_y_target, scratch_inter_dev_,
              Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, compute_stream, M, -1, -1, strict_lossless_,
              gpu_dn_ids ? (gpu_dn_ids + hot_off[static_cast<size_t>(hi)]) : nullptr)) {
        const cudaError_t ce = cudaGetLastError();
        if (!gc_list.empty() && !defer_gpu_cold) (void)cudaStreamSynchronize(h2d_stream_);
        last_err_ = (ce != cudaSuccess) ? ce : cudaErrorLaunchFailure;
        last_err_msg_ = std::string("GpuExpertPool: large-nt VTQ cuBLAS/scratch MoE failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      if (d_imp_mid_dev != nullptr) {
        kern::launch_accum_sq_f32(scratch_inter_dev_, d_imp_mid_dev, nt, Config::kMoeInterDim, compute_stream);
      }
    }

    if (!gc_list.empty() && defer_gpu_cold) {
      deferred_x_dev_ = x_dev;
      deferred_y_accum_dev_ = y_accum_dev;
      deferred_d_imp_mid_dev_ = d_imp_mid_dev;
      deferred_compute_stream_ = compute_stream;
      deferred_layer_M_ = M;
      deferred_topk_ = topk;
      deferred_use_det_slots_ = use_det_slots;
      for (int ci : gc_list) {
        const Group* gp = gpu_cold[static_cast<size_t>(ci)];
        deferred_gpu_cold_.push_back({key_to_idx(layer_id, gp->expert), cold_off[static_cast<size_t>(ci)], gp->size(), dt});
      }
      continue;
    }

    for (size_t k = 0; k < gc_list.size(); ++k) {
      const int cur = (inline_s0 + static_cast<int>(k)) & 1;
      const int nxt = cur ^ 1;
      const bool vtq_raw_cur = is_vtq_dtype(dt) && stage_dev_raw_[cur] != nullptr;
      if (k + 1 < gc_list.size()) {
        const int idx_n = key_to_idx(layer_id, gpu_cold[static_cast<size_t>(gc_list[k + 1])]->expert);
        const size_t sbn = expert_slabs_[static_cast<size_t>(idx_n)];
        const uint8_t* zc_n = pinned_zc_cold_ptr(idx_n);
        const uint8_t* h2d_src_n = zc_n;
        if (h2d_src_n == nullptr) {
          if (stage_h2d_inflight_[nxt]) {
            cudaEventSynchronize(stage_h2d_done_[nxt]);
            stage_h2d_inflight_[nxt] = false;
          }
          copy_cold_expert_to_buf(idx_n, stage_host_[nxt]);
          h2d_src_n = stage_host_[nxt];
        }
        if (stage_dev_inflight_[nxt]) {
          cudaStreamWaitEvent(h2d_stream_, stage_done_[nxt], 0);
          stage_dev_inflight_[nxt] = false;
        }
        if (is_vtq_dtype(dt) && stage_dev_raw_[nxt] != nullptr) {
          // Pack #DS4: h2d_stream_ ONLY does DMA; swizzle runs on compute_stream so stage_done_[nxt]
          // releases stage_dev_raw_[nxt] right after 18us swizzle instead of blocking behind compute!
          cudaMemcpyAsync(stage_dev_raw_[nxt], h2d_src_n, sbn, cudaMemcpyHostToDevice, h2d_stream_);
          cudaEventRecord(stage_h2d_done_[nxt], h2d_stream_);
        } else {
          cudaMemcpyAsync(stage_dev_[nxt], h2d_src_n, sbn, cudaMemcpyHostToDevice, h2d_stream_);
          cudaEventRecord(stage_ready_[nxt], h2d_stream_);
          if (zc_n == nullptr) {
            cudaEventRecord(stage_h2d_done_[nxt], h2d_stream_);
          }
        }
        if (zc_n == nullptr) {
          stage_h2d_inflight_[nxt] = true;
        }
        stats_.h2d_bytes += sbn;
      }
      if (vtq_raw_cur) {
        cudaStreamWaitEvent(compute_stream, stage_h2d_done_[cur], 0);
        kern::launch_vtq_canon_to_qp_expert_sm70(dt, stage_dev_raw_[cur], stage_dev_[cur],
                                                 Config::kDim, Config::kMoeInterDim, compute_stream);
        cudaEventRecord(stage_done_[cur], compute_stream);
        stage_dev_inflight_[cur] = true;
      } else {
        cudaStreamWaitEvent(compute_stream, stage_ready_[cur], 0);
      }
      const int ci = gc_list[k];
      const int nt = gpu_cold[static_cast<size_t>(ci)]->size();
      if (!kern::launch_moe_expert_prequant_sm70(tok_ids_dev_ + cold_off[static_cast<size_t>(ci)],
                                                 tok_weights_dev_ + cold_off[static_cast<size_t>(ci)], nt,
                                                 stage_dev_[cur], dt, gpu_y_target, scratch_inter_dev_,
                                                 Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, compute_stream, M, strict_lossless_,
                                                 gpu_dn_ids ? (gpu_dn_ids + cold_off[static_cast<size_t>(ci)]) : nullptr)) {
        const cudaError_t ce = cudaGetLastError();
        (void)cudaStreamSynchronize(h2d_stream_);
        last_err_ = (ce != cudaSuccess) ? ce : cudaErrorLaunchFailure;
        last_err_msg_ = std::string("GpuExpertPool: cold MoE kernel/scratch failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      if (d_imp_mid_dev != nullptr) {
        kern::launch_accum_sq_f32(scratch_inter_dev_, d_imp_mid_dev, nt, Config::kMoeInterDim, compute_stream);
      }
      if (!vtq_raw_cur) {
        cudaEventRecord(stage_done_[cur], compute_stream);
        stage_dev_inflight_[cur] = true;
      }
    }
    if (!gc_list.empty()) {
      stage_next_slot_ = (inline_s0 + static_cast<int>(gc_list.size())) & 1;
    }
  }
  if (use_det_slots && deferred_gpu_cold_.empty()) {
    kern::launch_reduce_moe_slots_indexed_f32(det_y_slots_dev_, det_slot_to_row_dev_, y_accum_dev, M, topk, Config::kDim, compute_stream);
  }

  // Enqueue at most one non-blocking S3-FIFO dynamic VRAM promotion onto the background promo_thread_!
  // Enforces per-pool cooldown (`VXDS_S3_COOLDOWN=4`) so PCIe H2D never thrashes on broad prose workloads.
  // Runs 100% asynchronously after `promo_compute_ev_` (zero stall on critical path!).
  if (track_s3) {
    if (s3_cooldown_rem_ > 0) {
      --s3_cooldown_rem_;
    } else if (!promo_inflight_ && best_promo_cand >= 0) {
      int vic_slot = -1;
      bool evict_to_ghost = false;
      if (select_s3_victim(layer_id, active_hot_e, &vic_slot, &evict_to_ghost) && vic_slot >= vram_pinned_cnt_) {
        const int old_idx = slot_owner_[static_cast<size_t>(vic_slot)];
        if (old_idx < 0 || has_host_copy(old_idx)) {
          cudaEventRecord(promo_compute_ev_, compute_stream);
          evict_one(vic_slot, evict_to_ghost, compute_stream);
          if (s3_queue_[static_cast<size_t>(best_promo_cand)] == 3) {
            s3_queue_[static_cast<size_t>(best_promo_cand)] = 0;
          }
          promo_inflight_ = true;
          promo_to_main_ = (best_promo_ghost != 0);
          promo_cand_idx_ = best_promo_cand;
          promo_vic_slot_ = vic_slot;
          promo_gpu_recorded_.store(false, std::memory_order_relaxed);
          {
            std::lock_guard<std::mutex> lk(promo_mu_);
            promo_q_.push_back({best_promo_cand, vic_slot});
          }
          promo_cv_.notify_one();
          s3_cooldown_rem_ = s3_cooldown_cfg_;
        }
      }
    }
  }

  // Execute light cold experts directly on EPYC AVX2+FMA CPU while V100 runs shared + hot + gpu_cold!
  if (!cpu_cold.empty()) {
    if (out_deferred_cpu_cold != nullptr) {
      for (Group* gp : cpu_cold) {
        const int idx = key_to_idx(layer_id, gp->expert);
        const NumaStripedSlab* stp = (striped_slabs_[static_cast<size_t>(idx)].n_shards > 0)
                                         ? &striped_slabs_[static_cast<size_t>(idx)]
                                         : nullptr;
        DeferredColdGroup dcg {};
        dcg.expert = gp->expert;
        dcg.slab = host_ptrs_[static_cast<size_t>(idx)];
        dcg.striped = stp;
        dcg.dtype = expert_dtypes_[static_cast<size_t>(idx)];
        if (gp->toks.empty()) {
          dcg.n_inline = gp->n_inline;
          std::memcpy(dcg.s_toks, gp->s_toks, static_cast<size_t>(gp->n_inline) * sizeof(int32_t));
          std::memcpy(dcg.s_wts, gp->s_wts, static_cast<size_t>(gp->n_inline) * sizeof(float));
        } else {
          dcg.toks = std::move(gp->toks);
          dcg.wts = std::move(gp->wts);
        }
        out_deferred_cpu_cold->push_back(std::move(dcg));
      }
      return;
    }
    if (y_h2d_pending_) {
      cudaEventSynchronize(y_h2d_done_);
      y_h2d_pending_ = false;
    }
    const uint16_t* x_host_src = x_host_opt;
    if (need_x_d2h) {
      cudaEventSynchronize(x_d2h_done_);
      x_host_src = x_host_pin_;
    }
    std::sort(cpu_cold.begin(), cpu_cold.end(), [](const Group* a, const Group* b) { return a->expert < b->expert; });
    thread_local std::vector<CpuColdExpertJob> jobs_by_dt[kNumExpertBuckets];
    for (int di = 0; di < kNumExpertBuckets; ++di) jobs_by_dt[di].clear();
    for (size_t i = 0; i < cpu_cold.size(); ++i) {
      const int idx = key_to_idx(layer_id, cpu_cold[i]->expert);
      const NumaStripedSlab* stp = (striped_slabs_[static_cast<size_t>(idx)].n_shards > 0)
                                       ? &striped_slabs_[static_cast<size_t>(idx)]
                                       : nullptr;
      const DType dt_e = expert_dtypes_[static_cast<size_t>(idx)];
      CpuColdExpertJob jb {host_ptrs_[static_cast<size_t>(idx)], cpu_cold[i]->tok_data(),
                           cpu_cold[i]->wt_data(), cpu_cold[i]->size(), stp, dt_e};
      jobs_by_dt[expert_dtype_bucket(dt_e)].push_back(jb);
    }
    bool acc = false;
    for (int di = 0; di < 2; ++di) {
      if (jobs_by_dt[di].empty()) continue;
      const DType dt_b = kExpertBucketDtypes[di];
      run_cold_experts_cpu_avx2(x_host_src, M, jobs_by_dt[di].data(), static_cast<int>(jobs_by_dt[di].size()),
                                dt_b, Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
                                y_cold_pin_, acc, h_imp_mid_host, false);
      acc = true;
    }
    int vtq_buckets_used = 0;
    int single_vtq_di = -1;
    size_t total_vtq_jobs = 0;
    for (int di = 2; di < kNumExpertBuckets; ++di) {
      if (!jobs_by_dt[di].empty()) {
        ++vtq_buckets_used;
        single_vtq_di = di;
        total_vtq_jobs += jobs_by_dt[di].size();
      }
    }
    if (vtq_buckets_used == 1) {
      const DType dt_b = kExpertBucketDtypes[single_vtq_di];
      run_cold_experts_cpu_avx2(x_host_src, M, jobs_by_dt[single_vtq_di].data(),
                                static_cast<int>(jobs_by_dt[single_vtq_di].size()),
                                dt_b, Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
                                y_cold_pin_, acc, h_imp_mid_host, false);
    } else if (vtq_buckets_used > 1) {
      thread_local std::vector<CpuColdExpertJob> mixed_vtq_jobs;
      mixed_vtq_jobs.clear();
      mixed_vtq_jobs.reserve(total_vtq_jobs);
      for (int di = 2; di < kNumExpertBuckets; ++di) {
        if (!jobs_by_dt[di].empty()) {
          mixed_vtq_jobs.insert(mixed_vtq_jobs.end(), jobs_by_dt[di].begin(), jobs_by_dt[di].end());
        }
      }
      run_cold_experts_mixed_vtq_cpu_avx2(x_host_src, M, mixed_vtq_jobs.data(),
                                          static_cast<int>(mixed_vtq_jobs.size()),
                                          Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit,
                                          y_cold_pin_, acc, h_imp_mid_host, false);
    }
    const size_t y_bytes = static_cast<size_t>(M) * Config::kDim * sizeof(float);
    cudaMemcpyAsync(y_cold_dev_, y_cold_pin_, y_bytes, cudaMemcpyHostToDevice, compute_stream);
    cudaEventRecord(y_h2d_done_, compute_stream);
    y_h2d_pending_ = true;
    kern::launch_vec_add_f32(y_accum_dev, y_cold_dev_, M * Config::kDim, compute_stream);
  }
}

void GpuExpertPool::run_deferred_gpu_cold() {
  if (deferred_gpu_cold_.empty()) return;
  cudaSetDevice(dev_);
  cudaStream_t compute_stream = deferred_compute_stream_;
  float* y_accum_dev = deferred_y_accum_dev_;
  double* d_imp_mid_dev = deferred_d_imp_mid_dev_;

  static const bool prof_gc =
      (std::getenv("VXDS_DEC_PROFILE") != nullptr && std::atoi(std::getenv("VXDS_DEC_PROFILE")) != 0) ||
      (std::getenv("VXDS_PF_PROFILE") != nullptr && std::atoi(std::getenv("VXDS_PF_PROFILE")) != 0);
  auto gc_now = []() { return std::chrono::steady_clock::now(); };
  auto gc_ms = [](auto a, auto b) -> double { return std::chrono::duration<double, std::milli>(b - a).count(); };
  const auto t_all0 = prof_gc ? gc_now() : std::chrono::steady_clock::time_point{};
  double t_copy = 0.0, t_evwait = 0.0, t_tailsync = 0.0;
  size_t bytes_tot = 0;
  size_t zc_exps = 0;

  // Pack #DS5 + Lever #1: Zero-tail-sync cross-layer double-buffered H2D staging with direct zero-copy
  // pinned cold-arena DMA (`zc_ptr != nullptr` skips `ColdCopyPool::copy3` and host `stage_h2d_done_` sync
  // while preserving exact device-buffer `stage_dev_inflight_` hazard tracking and mixed zc/non-zc safety).
  const int s0 = stage_next_slot_;
  {
    const auto& it0 = deferred_gpu_cold_[0];
    const size_t sb0 = expert_slabs_[static_cast<size_t>(it0.idx)];
    bytes_tot += sb0;
    const uint8_t* zc0 = pinned_zc_cold_ptr(it0.idx);
    const uint8_t* h2d_src0 = zc0;
    if (h2d_src0 == nullptr) {
      if (stage_h2d_inflight_[s0]) {
        const auto tw0 = prof_gc ? gc_now() : t_all0;
        cudaEventSynchronize(stage_h2d_done_[s0]);
        if (prof_gc) t_evwait += gc_ms(tw0, gc_now());
        stage_h2d_inflight_[s0] = false;
      }
      const auto tc0 = prof_gc ? gc_now() : t_all0;
      copy_cold_expert_to_buf(it0.idx, stage_host_[s0]);
      if (prof_gc) t_copy += gc_ms(tc0, gc_now());
      h2d_src0 = stage_host_[s0];
    } else if (prof_gc) {
      ++zc_exps;
    }
    if (stage_dev_inflight_[s0]) {
      cudaStreamWaitEvent(h2d_stream_, stage_done_[s0], 0);
      stage_dev_inflight_[s0] = false;
    }
    if (is_vtq_dtype(it0.dt) && stage_dev_raw_[s0] != nullptr) {
      cudaMemcpyAsync(stage_dev_raw_[s0], h2d_src0, sb0, cudaMemcpyHostToDevice, h2d_stream_);
      cudaEventRecord(stage_h2d_done_[s0], h2d_stream_);
    } else {
      cudaMemcpyAsync(stage_dev_[s0], h2d_src0, sb0, cudaMemcpyHostToDevice, h2d_stream_);
      cudaEventRecord(stage_ready_[s0], h2d_stream_);
      if (zc0 == nullptr) {
        cudaEventRecord(stage_h2d_done_[s0], h2d_stream_);
      }
    }
    if (zc0 == nullptr) {
      stage_h2d_inflight_[s0] = true;
    }
    stats_.h2d_bytes += sb0;
  }

  // Codex R4 P0-1: Track active non-VTQ Q8 packing layout inside DevQ8Scratch::x_q8/x_sc.
  // Because `deferred_gpu_cold_` is pushed in bucket order (MXFP4, then NVFP3, then VTQ_T2..T5),
  // re-prequantizing on each non-VTQ dtype transition runs at most once per non-VTQ dtype (~4 us)
  // and guarantees MXFP4 ([0,1,2,3]) and NVFP3 ([0,2,4,6]) NEVER read each other's packed Q8 scratch!
  DType active_non_vtq_q8_dt = DType::F16;
  const size_t n = deferred_gpu_cold_.size();
  for (size_t k = 0; k < n; ++k) {
    const int cur = (s0 + static_cast<int>(k)) & 1;
    const int nxt = cur ^ 1;
    const auto& itc = deferred_gpu_cold_[k];
    const bool vtq_raw_cur = is_vtq_dtype(itc.dt) && stage_dev_raw_[cur] != nullptr;
    if (k + 1 < n) {
      const auto& itn = deferred_gpu_cold_[k + 1];
      const size_t sbn = expert_slabs_[static_cast<size_t>(itn.idx)];
      bytes_tot += sbn;
      const uint8_t* zc_n = pinned_zc_cold_ptr(itn.idx);
      const uint8_t* h2d_src_n = zc_n;
      if (h2d_src_n == nullptr) {
        if (stage_h2d_inflight_[nxt]) {
          const auto tw0 = prof_gc ? gc_now() : t_all0;
          cudaEventSynchronize(stage_h2d_done_[nxt]);
          if (prof_gc) t_evwait += gc_ms(tw0, gc_now());
          stage_h2d_inflight_[nxt] = false;
        }
        const auto tc0 = prof_gc ? gc_now() : t_all0;
        copy_cold_expert_to_buf(itn.idx, stage_host_[nxt]);
        if (prof_gc) t_copy += gc_ms(tc0, gc_now());
        h2d_src_n = stage_host_[nxt];
      } else if (prof_gc) {
        ++zc_exps;
      }
      if (stage_dev_inflight_[nxt]) {
        cudaStreamWaitEvent(h2d_stream_, stage_done_[nxt], 0);
        stage_dev_inflight_[nxt] = false;
      }
      if (is_vtq_dtype(itn.dt) && stage_dev_raw_[nxt] != nullptr) {
        // Pack #DS4: Decouple h2d_stream_ completely from compute_stream! Swizzle runs on compute_stream
        // right before compute and immediately records stage_done_[cur] to free stage_dev_raw_[cur].
        cudaMemcpyAsync(stage_dev_raw_[nxt], h2d_src_n, sbn, cudaMemcpyHostToDevice, h2d_stream_);
        cudaEventRecord(stage_h2d_done_[nxt], h2d_stream_);
      } else {
        cudaMemcpyAsync(stage_dev_[nxt], h2d_src_n, sbn, cudaMemcpyHostToDevice, h2d_stream_);
        cudaEventRecord(stage_ready_[nxt], h2d_stream_);
        if (zc_n == nullptr) {
          cudaEventRecord(stage_h2d_done_[nxt], h2d_stream_);
        }
      }
      if (zc_n == nullptr) {
        stage_h2d_inflight_[nxt] = true;
      }
      stats_.h2d_bytes += sbn;
    }
    if (vtq_raw_cur) {
      cudaStreamWaitEvent(compute_stream, stage_h2d_done_[cur], 0);
      kern::launch_vtq_canon_to_qp_expert_sm70(itc.dt, stage_dev_raw_[cur], stage_dev_[cur],
                                               Config::kDim, Config::kMoeInterDim, compute_stream);
      cudaEventRecord(stage_done_[cur], compute_stream);
      stage_dev_inflight_[cur] = true;
    } else {
      cudaStreamWaitEvent(compute_stream, stage_ready_[cur], 0);
    }
    if (ds41_deferred_cold_needs_q8_reprequant(active_non_vtq_q8_dt, itc.dt)) {
      if (deferred_x_dev_ == nullptr || deferred_layer_M_ <= 0 ||
          !kern::launch_moe_prequant_x_sm70(deferred_x_dev_, deferred_layer_M_, Config::kDim, itc.dt,
                                            compute_stream, -1, strict_lossless_, /*need_f16_scratch=*/false,
                                            strict_lossless_ || deferred_use_det_slots_)) {
        const cudaError_t ce = cudaGetLastError();
        (void)cudaStreamSynchronize(h2d_stream_);
        deferred_gpu_cold_.clear();
        deferred_x_dev_ = nullptr;
        deferred_use_det_slots_ = false;
        last_err_ = (ce != cudaSuccess) ? ce : cudaErrorMemoryAllocation;
        last_err_msg_ = std::string("GpuExpertPool: deferred cold Q8 prequant failed on GPU ") +
                        std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
        std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
        return;
      }
      active_non_vtq_q8_dt = itc.dt;
    }
    float* const def_y_target = deferred_use_det_slots_ ? det_y_slots_dev_ : y_accum_dev;
    const int32_t* const def_dn_ids = deferred_use_det_slots_ ? (tok_slots_dev_ + itc.tok_off) : nullptr;
    if (!kern::launch_moe_expert_prequant_sm70(tok_ids_dev_ + itc.tok_off,
                                               tok_weights_dev_ + itc.tok_off, itc.nt,
                                               stage_dev_[cur], itc.dt, def_y_target, scratch_inter_dev_,
                                               Config::kDim, Config::kMoeInterDim, Config::kSwigluLimit, compute_stream, deferred_layer_M_, strict_lossless_,
                                               def_dn_ids)) {
      const cudaError_t ce = cudaGetLastError();
      (void)cudaStreamSynchronize(h2d_stream_);
      deferred_gpu_cold_.clear();
      deferred_x_dev_ = nullptr;
      deferred_use_det_slots_ = false;
      last_err_ = (ce != cudaSuccess) ? ce : cudaErrorLaunchFailure;
      last_err_msg_ = std::string("GpuExpertPool: deferred cold MoE kernel/scratch failed on GPU ") +
                      std::to_string(dev_) + ": " + cudaGetErrorString(last_err_);
      std::fprintf(stderr, "[ds41] ERROR: %s\n", last_err_msg_.c_str());
      return;
    }
    if (d_imp_mid_dev != nullptr) {
      kern::launch_accum_sq_f32(scratch_inter_dev_, d_imp_mid_dev, itc.nt, Config::kMoeInterDim, compute_stream);
    }
    if (!vtq_raw_cur) {
      cudaEventRecord(stage_done_[cur], compute_stream);
      stage_dev_inflight_[cur] = true;
    }
  }
  stage_next_slot_ = (s0 + static_cast<int>(n)) & 1;
  if (prof_gc) {
    t_tailsync = 0.0;
    const double t_tot = gc_ms(t_all0, gc_now());
    static thread_local struct {
      int calls = 0;
      size_t exps = 0, zc = 0, bytes = 0;
      double tot = 0, copy = 0, evw = 0, tail = 0;
    } gc_acc;
    ++gc_acc.calls;
    gc_acc.exps += n;
    gc_acc.zc += zc_exps;
    gc_acc.bytes += bytes_tot;
    gc_acc.tot += t_tot;
    gc_acc.copy += t_copy;
    gc_acc.evw += t_evwait;
    gc_acc.tail += t_tailsync;
    if (gc_acc.calls >= 40) {
      const double gbs = (gc_acc.tot > 0.0) ? (static_cast<double>(gc_acc.bytes) / (gc_acc.tot * 1e6)) : 0.0;
      std::fprintf(stderr,
                   "[gpu-cold-prof] 40L: exps=%zu zc=%zu tot=%.1fms (%.2fms/e, %.1f GB/s) | copy=%.1fms ev_wait=%.1fms tail_sync=%.1fms\n",
                   gc_acc.exps, gc_acc.zc, gc_acc.tot, gc_acc.tot / std::max<size_t>(1, gc_acc.exps), gbs,
                   gc_acc.copy, gc_acc.evw, gc_acc.tail);
      gc_acc = {};
    }
  }
  if (deferred_use_det_slots_ && det_y_slots_dev_ != nullptr && det_slot_to_row_dev_ != nullptr) {
    kern::launch_reduce_moe_slots_indexed_f32(det_y_slots_dev_, det_slot_to_row_dev_, y_accum_dev, deferred_layer_M_, deferred_topk_, Config::kDim, compute_stream);
  }
  deferred_gpu_cold_.clear();
  deferred_x_dev_ = nullptr;
  deferred_use_det_slots_ = false;
}

void run_expert_cpu_f32(const float* x_row, float route_weight, const uint8_t* packed_slab,
                        DType dtype, float* y_accum_row, int dim, int inter_dim, float swiglu_limit) {
  if (is_vtq_dtype(dtype)) {
    const size_t blk_bytes = vtq_block_bytes_for(dtype);
    const int dim_blks = dim / 128;
    const int inter_blks = inter_dim / 128;
    const size_t sz_w1 = static_cast<size_t>(inter_dim) * dim_blks * blk_bytes;
    const uint8_t* w1 = packed_slab;
    const uint8_t* w3 = packed_slab + sz_w1;
    const uint8_t* w2 = packed_slab + 2 * sz_w1;

    auto deq_vtq = [dtype](const uint8_t* blk, float* out128) {
      using namespace vx::quant::vtq;
      switch (dtype) {
        case DType::VTQ_T2:  dequant_block_vtq_t2(blk, out128); break;
        case DType::VTQ_T25: dequant_block_vtq_t2p5(blk, out128); break;
        case DType::VTQ_T3:  dequant_block_vtq_t3(blk, out128); break;
        case DType::VTQ_T35: dequant_block_vtq_t3p5(blk, out128); break;
        case DType::VTQ_T4:  dequant_block_vtq_t4(blk, out128); break;
        case DType::VTQ_T5:  dequant_block_vtq_t5(blk, out128); break;
        default: std::memset(out128, 0, 128 * sizeof(float)); break;
      }
    };

    std::vector<float> mid(static_cast<size_t>(inter_dim));
    float dq[128];
    for (int r = 0; r < inter_dim; ++r) {
      const uint8_t* r1 = w1 + static_cast<size_t>(r) * dim_blks * blk_bytes;
      const uint8_t* r3 = w3 + static_cast<size_t>(r) * dim_blks * blk_bytes;
      float g = 0.0f, u = 0.0f;
      for (int b = 0; b < dim_blks; ++b) {
        const float* xb = x_row + b * 128;
        deq_vtq(r1 + b * blk_bytes, dq);
        for (int i = 0; i < 128; ++i) g += xb[i] * dq[i];
        deq_vtq(r3 + b * blk_bytes, dq);
        for (int i = 0; i < 128; ++i) u += xb[i] * dq[i];
      }
      if (swiglu_limit > 0.0f) {
        u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
        g = std::min(g, swiglu_limit);
      }
      const float silu = g / (1.0f + std::exp(-g));
      mid[static_cast<size_t>(r)] = silu * u * route_weight;
    }
    for (int d = 0; d < dim; ++d) {
      const uint8_t* r2 = w2 + static_cast<size_t>(d) * inter_blks * blk_bytes;
      float acc = 0.0f;
      for (int b = 0; b < inter_blks; ++b) {
        const float* mb = mid.data() + b * 128;
        deq_vtq(r2 + b * blk_bytes, dq);
        for (int i = 0; i < 128; ++i) acc += mb[i] * dq[i];
      }
      y_accum_row[d] += acc;
    }
    return;
  }

  const size_t blk_bytes = (dtype == DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                         : vx::quant::nvfp::kNvfp3BlockBytes;
  const int dim_blks = dim / 32;
  const int inter_blks = inter_dim / 32;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * dim_blks * blk_bytes;
  const uint8_t* w1 = packed_slab;
  const uint8_t* w3 = packed_slab + sz_w1;
  const uint8_t* w2 = packed_slab + 2 * sz_w1;

  std::vector<float> mid(static_cast<size_t>(inter_dim));
  float dq[32];

  for (int r = 0; r < inter_dim; ++r) {
    const uint8_t* r1 = w1 + static_cast<size_t>(r) * dim_blks * blk_bytes;
    const uint8_t* r3 = w3 + static_cast<size_t>(r) * dim_blks * blk_bytes;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < dim_blks; ++b) {
      if (dtype == DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r1 + b * blk_bytes, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r1 + b * blk_bytes, dq);
      const float* xb = x_row + b * 32;
      for (int i = 0; i < 32; ++i) g += xb[i] * dq[i];

      if (dtype == DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r3 + b * blk_bytes, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r3 + b * blk_bytes, dq);
      for (int i = 0; i < 32; ++i) u += xb[i] * dq[i];
    }
    if (swiglu_limit > 0.0f) {
      u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
      g = std::min(g, swiglu_limit);
    }
    const float silu = g / (1.0f + std::exp(-g));
    mid[static_cast<size_t>(r)] = silu * u * route_weight;
  }

  for (int d = 0; d < dim; ++d) {
    const uint8_t* r2 = w2 + static_cast<size_t>(d) * inter_blks * blk_bytes;
    float acc = 0.0f;
    for (int b = 0; b < inter_blks; ++b) {
      if (dtype == DType::MXFP4_BLK32) vx::quant::nvfp::dequant_block_mxfp4(r2 + b * blk_bytes, dq);
      else vx::quant::nvfp::dequant_block_nvfp3(r2 + b * blk_bytes, dq);
      const float* mb = mid.data() + b * 32;
      for (int i = 0; i < 32; ++i) acc += mb[i] * dq[i];
    }
    y_accum_row[d] += acc;
  }
}

}  // namespace vx::ds41
