#include "ds41/ds41_remote_aux.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "ds41/ds41_cpu_moe.h"
#include "ds41/ds41_expert_pool.h"
#include "ds41/ds41_kernels.cuh"
#include "ds41/ds41_qsfp.h"
#include "quant/nvfp4.h"

namespace vx::ds41 {

namespace {

constexpr int kNumAuxBuckets = 8;
constexpr DType kAuxBucketDtypes[kNumAuxBuckets] = {
    DType::MXFP4_BLK32, DType::NVFP3_BLK32,
    DType::VTQ_T2,      DType::VTQ_T25,
    DType::VTQ_T3,      DType::VTQ_T35,
    DType::VTQ_T4,      DType::VTQ_T5,
};

inline int aux_dtype_bucket(DType dt) {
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

inline void cpu_pause_hint() {
#if defined(__x86_64__) && !defined(_MSC_VER)
  asm volatile("pause" ::: "memory");
#endif
}

inline void advise_willneed_range(const uint8_t* ptr, size_t len) {
#if defined(__linux__)
  if (!ptr || len == 0) return;
  static const size_t kPage = []() {
    const long p = ::sysconf(_SC_PAGESIZE);
    return (p > 0) ? static_cast<size_t>(p) : static_cast<size_t>(4096);
  }();
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t aligned = addr & ~(static_cast<uintptr_t>(kPage) - 1u);
  const size_t adj_len = static_cast<size_t>(addr - aligned) + len;
  (void)::madvise(reinterpret_cast<void*>(aligned), adj_len, MADV_WILLNEED);
#else
  (void)ptr;
  (void)len;
#endif
}

inline void pack_raw_fp4_blocks_to_mxfp4_aux(const uint8_t* w_fp4x2, const uint8_t* s_ue8m0,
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

int compute_worker_gpu_slots(size_t free_b, DType dt, int dim, int inter_dim, int max_chunk,
                             bool has_vtq_model = false) {
  const uint64_t sb = static_cast<uint64_t>(GpuExpertPool::slab_bytes_for_dtype(dt));
  const uint64_t sb_al = (sb + 255ULL) & ~255ULL;
  if (sb_al == 0) return 0;
  const uint64_t reserve_b = remote_aux_gpu_reserve_bytes(dt, dim, inter_dim, max_chunk, sb, has_vtq_model);
  const uint64_t usable = (free_b > reserve_b) ? (free_b - reserve_b) : 0ULL;
  return static_cast<int>(usable / sb_al);
}

// =================================================================================================
// Remote Worker Session State (runs on `epyc2`, zero disk needed!)
// =================================================================================================

struct WorkerGpuCtx {
  int dev = 0;
  int sm_arch = 70;
  int assigned_cap = 0;
  int next_slot = 0;
  size_t slab_stride = 0;
  size_t arena_bytes = 0;
  size_t next_byte_off = 0;

  uint8_t* vram_arena = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t done_ev = nullptr;
  cudaEvent_t preload_ev = nullptr;  // P1-2: Tracks AuxPreloadX H2D DMA independently of compute participation
  bool preload_dma_pending = false;
  bool preload_ev_recorded = false;
  bool stream_work_pending = false;
  cudaEvent_t prof_start_ev = nullptr;
  cudaEvent_t prof_end_ev = nullptr;

  // Temporary double-buffered load staging (freed cleanly on AuxLoadEnd!)
  cudaStream_t load_stream = nullptr;
  uint8_t* h_load_stage[2] = {nullptr, nullptr};
  uint8_t* d_load_raw[2] = {nullptr, nullptr};
  cudaEvent_t load_ev[2] = {nullptr, nullptr};
  bool load_ev_pending[2] = {false, false};
  int load_buf = 0;

  // Per-GPU MoE execution scratch
  __half* d_x = nullptr;
  float* d_y = nullptr;
  float* h_y_pin = nullptr;
  int max_m = 0;

  float* d_scratch_inter = nullptr;
  int32_t* d_tok_ids = nullptr;
  float* d_tok_wts = nullptr;
  int32_t* h_tok_ids_pin = nullptr;
  float* h_tok_wts_pin = nullptr;
  int max_tok_pairs = 0;
  int max_scratch_toks = 0;

  kern::HotExpertTask* d_tasks = nullptr;
  kern::HotExpertTask* h_tasks_pin = nullptr;
  int max_tasks = 0;

  cudaError_t free_load_staging() {
    cudaError_t worst = cudaSuccess;
    auto merge_ce = [&](cudaError_t ce) {
      worst = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(worst), static_cast<int>(ce)));
    };
    const bool has_any = (load_stream != nullptr) ||
                         (load_ev[0] != nullptr) || (load_ev[1] != nullptr) ||
                         (h_load_stage[0] != nullptr) || (h_load_stage[1] != nullptr) ||
                         (d_load_raw[0] != nullptr) || (d_load_raw[1] != nullptr);
    if (has_any) {
      merge_ce(cudaSetDevice(dev));
    }
    if (load_stream) {
      merge_ce(cudaStreamSynchronize(load_stream));
      merge_ce(cudaStreamDestroy(load_stream));
      load_stream = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
      if (load_ev[i]) { merge_ce(cudaEventDestroy(load_ev[i])); load_ev[i] = nullptr; }
      if (h_load_stage[i]) { merge_ce(cudaFreeHost(h_load_stage[i])); h_load_stage[i] = nullptr; }
      if (d_load_raw[i]) { merge_ce(cudaFree(d_load_raw[i])); d_load_raw[i] = nullptr; }
      load_ev_pending[i] = false;
    }
    load_buf = 0;
    if (has_any) merge_ce(cudaGetLastError());
    return worst;
  }

  cudaError_t shutdown() {
    cudaError_t worst = free_load_staging();
    auto merge_ce = [&](cudaError_t ce) {
      worst = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(worst), static_cast<int>(ce)));
    };
    const bool has_res = (vram_arena != nullptr) || (d_x != nullptr) || (d_y != nullptr) ||
                         (stream != nullptr) || (done_ev != nullptr) || (preload_ev != nullptr) ||
                         (prof_start_ev != nullptr) || (prof_end_ev != nullptr) ||
                         (h_y_pin != nullptr) || (d_scratch_inter != nullptr) ||
                         (d_tok_ids != nullptr) || (d_tok_wts != nullptr) ||
                         (h_tok_ids_pin != nullptr) || (h_tok_wts_pin != nullptr) ||
                         (d_tasks != nullptr) || (h_tasks_pin != nullptr);
    if (has_res) merge_ce(cudaSetDevice(dev));
    if (stream) {
      merge_ce(cudaStreamSynchronize(stream));
      merge_ce(cudaStreamDestroy(stream));
      stream = nullptr;
    }
    if (done_ev) { merge_ce(cudaEventDestroy(done_ev)); done_ev = nullptr; }
    if (preload_ev) { merge_ce(cudaEventDestroy(preload_ev)); preload_ev = nullptr; }
    preload_dma_pending = false;
    preload_ev_recorded = false;
    stream_work_pending = false;
    if (prof_start_ev) { merge_ce(cudaEventDestroy(prof_start_ev)); prof_start_ev = nullptr; }
    if (prof_end_ev) { merge_ce(cudaEventDestroy(prof_end_ev)); prof_end_ev = nullptr; }
    if (vram_arena) { merge_ce(cudaFree(vram_arena)); vram_arena = nullptr; }
    if (d_x) { merge_ce(cudaFree(d_x)); d_x = nullptr; }
    if (d_y) { merge_ce(cudaFree(d_y)); d_y = nullptr; }
    if (h_y_pin) { merge_ce(cudaFreeHost(h_y_pin)); h_y_pin = nullptr; }
    if (d_scratch_inter) { merge_ce(cudaFree(d_scratch_inter)); d_scratch_inter = nullptr; }
    if (d_tok_ids) { merge_ce(cudaFree(d_tok_ids)); d_tok_ids = nullptr; }
    if (d_tok_wts) { merge_ce(cudaFree(d_tok_wts)); d_tok_wts = nullptr; }
    if (h_tok_ids_pin) { merge_ce(cudaFreeHost(h_tok_ids_pin)); h_tok_ids_pin = nullptr; }
    if (h_tok_wts_pin) { merge_ce(cudaFreeHost(h_tok_wts_pin)); h_tok_wts_pin = nullptr; }
    if (d_tasks) { merge_ce(cudaFree(d_tasks)); d_tasks = nullptr; }
    if (h_tasks_pin) { merge_ce(cudaFreeHost(h_tasks_pin)); h_tasks_pin = nullptr; }
    assigned_cap = next_slot = 0;
    arena_bytes = next_byte_off = 0;
    max_m = max_tok_pairs = max_scratch_toks = max_tasks = 0;
    if (has_res) merge_ce(cudaGetLastError());
    return worst;
  }

  bool ensure_exec_caps(int need_m, int need_toks, int need_tasks, int dim, int inter_dim, int min_scratch_nt = 1) {
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (need_m > max_m) {
      const int new_m = (need_m >= 512) ? need_m : std::max(need_m, std::max(64, max_m * 2));
      const size_t x_b = static_cast<size_t>(new_m) * static_cast<size_t>(dim) * sizeof(__half);
      const size_t y_b = static_cast<size_t>(new_m) * static_cast<size_t>(dim) * sizeof(float);
      __half* new_d_x = nullptr;
      float* new_d_y = nullptr;
      float* new_h_y_pin = nullptr;
      auto try_alloc_xy = [&]() -> bool {
        if (cudaMalloc(&new_d_x, x_b) == cudaSuccess && new_d_x &&
            cudaMalloc(&new_d_y, y_b) == cudaSuccess && new_d_y &&
            cudaMallocHost(&new_h_y_pin, y_b) == cudaSuccess && new_h_y_pin) {
          return true;
        }
        (void)cudaGetLastError();
        if (new_d_x) { cudaFree(new_d_x); new_d_x = nullptr; }
        if (new_d_y) { cudaFree(new_d_y); new_d_y = nullptr; }
        if (new_h_y_pin) { cudaFreeHost(new_h_y_pin); new_h_y_pin = nullptr; }
        return false;
      };
      bool xy_ok = try_alloc_xy();
      if (!xy_ok && (d_x != nullptr || d_y != nullptr || h_y_pin != nullptr)) {
        // Retry after releasing previous x/y buffers so tight-VRAM growth never fails due to double-allocation.
        if (stream) (void)cudaStreamSynchronize(stream);
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_y) { cudaFree(d_y); d_y = nullptr; }
        if (h_y_pin) { cudaFreeHost(h_y_pin); h_y_pin = nullptr; }
        max_m = 0;
        xy_ok = try_alloc_xy();
      }
      if (!xy_ok) return false;
      if (d_x || d_y || h_y_pin) {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        if (h_y_pin) cudaFreeHost(h_y_pin);
      }
      d_x = new_d_x;
      d_y = new_d_y;
      h_y_pin = new_h_y_pin;
      max_m = new_m;
    }
    if (need_toks > max_tok_pairs) {
      const int new_pairs = (need_toks >= 1024) ? (need_toks + 256) : std::max(need_toks, std::max(256, max_tok_pairs * 2));
      int32_t* new_d_tok_ids = nullptr;
      float* new_d_tok_wts = nullptr;
      int32_t* new_h_tok_ids_pin = nullptr;
      float* new_h_tok_wts_pin = nullptr;
      if (cudaMalloc(&new_d_tok_ids, static_cast<size_t>(new_pairs) * sizeof(int32_t)) != cudaSuccess ||
          cudaMalloc(&new_d_tok_wts, static_cast<size_t>(new_pairs) * sizeof(float)) != cudaSuccess ||
          cudaMallocHost(&new_h_tok_ids_pin, static_cast<size_t>(new_pairs) * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&new_h_tok_wts_pin, static_cast<size_t>(new_pairs) * sizeof(float)) != cudaSuccess ||
          !new_d_tok_ids || !new_d_tok_wts || !new_h_tok_ids_pin || !new_h_tok_wts_pin) {
        cudaGetLastError();
        if (new_d_tok_ids) cudaFree(new_d_tok_ids);
        if (new_d_tok_wts) cudaFree(new_d_tok_wts);
        if (new_h_tok_ids_pin) cudaFreeHost(new_h_tok_ids_pin);
        if (new_h_tok_wts_pin) cudaFreeHost(new_h_tok_wts_pin);
        return false;
      }
      if (stream) (void)cudaStreamSynchronize(stream);
      if (d_tok_ids) cudaFree(d_tok_ids);
      if (d_tok_wts) cudaFree(d_tok_wts);
      if (h_tok_ids_pin) cudaFreeHost(h_tok_ids_pin);
      if (h_tok_wts_pin) cudaFreeHost(h_tok_wts_pin);
      d_tok_ids = new_d_tok_ids;
      d_tok_wts = new_d_tok_wts;
      h_tok_ids_pin = new_h_tok_ids_pin;
      h_tok_wts_pin = new_h_tok_wts_pin;
      max_tok_pairs = new_pairs;
    }
    constexpr int kRemoteScratchSoftCap = 2048;
    const int min_req = std::max(1, min_scratch_nt);
    const int want_scr = std::max(min_req, std::min(need_toks, kRemoteScratchSoftCap));
    if (want_scr > max_scratch_toks) {
      int try_cap = (want_scr >= 1024) ? want_scr : std::max(want_scr, std::max(256, max_scratch_toks * 2));
      if (try_cap > kRemoteScratchSoftCap && min_req <= kRemoteScratchSoftCap) try_cap = kRemoteScratchSoftCap;
      float* new_d_scratch_inter = nullptr;
      for (int attempt = 0; attempt < 2 && !new_d_scratch_inter; ++attempt) {
        if (attempt == 1 && d_scratch_inter != nullptr) {
          if (max_scratch_toks >= min_req) {
            (void)cudaGetLastError();
            break;
          }
          if (stream) (void)cudaStreamSynchronize(stream);
          cudaFree(d_scratch_inter);
          d_scratch_inter = nullptr;
          max_scratch_toks = 0;
        }
        int c = try_cap;
        while (c >= min_req) {
          if (cudaMalloc(&new_d_scratch_inter, static_cast<size_t>(c) * static_cast<size_t>(inter_dim) * sizeof(float)) == cudaSuccess &&
              new_d_scratch_inter != nullptr) {
            try_cap = c;
            break;
          }
          (void)cudaGetLastError();
          new_d_scratch_inter = nullptr;
          if (c == min_req) break;
          c = std::max(min_req, c / 2);
        }
      }
      if (new_d_scratch_inter != nullptr) {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (d_scratch_inter) cudaFree(d_scratch_inter);
        d_scratch_inter = new_d_scratch_inter;
        max_scratch_toks = try_cap;
      } else if (max_scratch_toks < min_req || d_scratch_inter == nullptr) {
        return false;
      }
    }
    if (need_tasks > max_tasks) {
      const int new_tasks = std::max(need_tasks, std::max(384, max_tasks * 2));
      kern::HotExpertTask* new_d_tasks = nullptr;
      kern::HotExpertTask* new_h_tasks_pin = nullptr;
      if (cudaMalloc(&new_d_tasks, static_cast<size_t>(new_tasks) * sizeof(kern::HotExpertTask)) != cudaSuccess ||
          cudaMallocHost(&new_h_tasks_pin, static_cast<size_t>(new_tasks) * sizeof(kern::HotExpertTask)) != cudaSuccess ||
          !new_d_tasks || !new_h_tasks_pin) {
        cudaGetLastError();
        if (new_d_tasks) cudaFree(new_d_tasks);
        if (new_h_tasks_pin) cudaFreeHost(new_h_tasks_pin);
        return false;
      }
      if (stream) (void)cudaStreamSynchronize(stream);
      if (d_tasks) cudaFree(d_tasks);
      if (h_tasks_pin) cudaFreeHost(h_tasks_pin);
      d_tasks = new_d_tasks;
      h_tasks_pin = new_h_tasks_pin;
      max_tasks = new_tasks;
    }
    return true;
  }
};

struct WorkerSession {
  std::vector<int> devs;
  std::vector<WorkerGpuCtx> gpus;
  DType expert_dtype = DType::VTQ_T3;
  int dim = Config::kDim;
  int inter_dim = Config::kMoeInterDim;
  int n_layers = Config::kNumLayers;
  int n_experts = Config::kNumRoutedExperts;
  size_t max_slab_bytes = 0;
  size_t slab_stride = 0;
  int loaded_count = 0;
  bool strict_lossless = false;
  int vtq_cublas_min_nt = kDs41DefaultVtqCublasMinNt;
  bool vtq_prefill_f16 = true;
  bool session_poisoned = false;
  bool sticky_cuda_fault = false;

  // Flat [n_layers * n_experts] maps populated during AuxLoadSlab
  std::vector<int8_t> slot_gpu;
  std::vector<const uint8_t*> slot_ptr;
  std::vector<DType> slot_dt;

  // Reusable pinned RX buffer for x_fp16 (shared across all worker GPUs with zero memcpy!)
  uint16_t* h_rx_x_pin = nullptr;
  int h_rx_x_cap_m = 0;
  AuxPreloadTracker preload_tracker{};

  // Coalesced 512 KiB pinned RX buffer for M <= 16 fast decode (single recv_payload, zero extra copies!)
  static constexpr size_t kFastDecodeRxBytes = 512ULL * 1024ULL;
  uint8_t* h_rx_fast_pin = nullptr;

  // Reusable host buffers for AuxExecReq / AuxExecResp
  std::vector<AuxAssignDesc> rx_descs;
  std::vector<int32_t> rx_tok_ids;
  std::vector<float> rx_tok_wts;
  std::vector<float> tx_y_f32;
  std::vector<uint16_t> tx_y_f16;

  ~WorkerSession() { clear_vram(); }

  // P1-B + Codex R8 P1-1: Preload completion and compute/stream completion are strictly independent!
  // `drain_all_preload_dmas()` NEVER clears `stream_work_pending`, preserves the MOST SEVERE cudaError_t
  // encountered across all GPUs (preferring sticky device faults 700/714/715/717/719/999 over recoverable
  // errors), and propagates any sticky fault directly into `sticky_cuda_fault` + `session_poisoned`.
  bool drain_all_preload_dmas(cudaError_t* out_worst_err = nullptr) {
    bool ok = true;
    cudaError_t worst = cudaSuccess;
    auto merge_err = [&](cudaError_t ce) {
      worst = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(worst), static_cast<int>(ce)));
    };
    for (auto& g : gpus) {
      if (!g.preload_dma_pending) continue;
      cudaError_t ce = cudaSetDevice(g.dev);
      if (ce == cudaSuccess) {
        if (g.preload_ev_recorded && g.preload_ev != nullptr) {
          ce = cudaEventSynchronize(g.preload_ev);
          if (ce != cudaSuccess) {
            merge_err(ce);
            if (g.stream != nullptr) {
              const cudaError_t sce = cudaStreamSynchronize(g.stream);
              merge_err(sce);
              if (sce == cudaSuccess) {
                // Keep non-success `ok = false` if event sync failed, unless only event failed? Never clear on error!
              }
            }
          }
        } else if (g.stream != nullptr) {
          ce = cudaStreamSynchronize(g.stream);
          if (ce != cudaSuccess) merge_err(ce);
        }
        merge_err(cudaGetLastError());
      } else {
        merge_err(ce);
      }
      if (ce == cudaSuccess) {
        g.preload_dma_pending = false;
        g.preload_ev_recorded = false;
      } else {
        ok = false;
      }
    }
    if (out_worst_err) *out_worst_err = worst;
    if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(worst))) {
      sticky_cuda_fault = true;
      session_poisoned = true;
      ok = false;
    }
    return ok;
  }

  bool drain_all_pending_streams(cudaError_t* out_worst_err = nullptr) {
    bool ok = true;
    cudaError_t worst = cudaSuccess;
    auto merge_err = [&](cudaError_t ce) {
      worst = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(worst), static_cast<int>(ce)));
    };
    for (auto& g : gpus) {
      if (!g.stream_work_pending && !g.preload_dma_pending) continue;
      cudaError_t ce = cudaSetDevice(g.dev);
      if (ce == cudaSuccess && g.stream != nullptr) {
        ce = cudaStreamSynchronize(g.stream);
      }
      if (ce != cudaSuccess) merge_err(ce);
      const cudaError_t sde_d = cudaSetDevice(g.dev);
      merge_err(sde_d);
      if (sde_d == cudaSuccess) merge_err(cudaGetLastError());
      if (ce == cudaSuccess) {
        g.stream_work_pending = false;
        g.preload_dma_pending = false;
        g.preload_ev_recorded = false;
      } else {
        ok = false;
      }
    }
    if (out_worst_err) *out_worst_err = worst;
    if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(worst))) {
      sticky_cuda_fault = true;
      session_poisoned = true;
      ok = false;
    }
    return ok;
  }

  // Codex R7 P1-1 + Codex R8 P1-1: Drain ALL pending GPU streams AND clear per-thread CUDA last errors across
  // all worker GPUs after any Pass 1 / Pass 2 / sync / preload failure, propagating worst error severity.
  // Returns true iff the session MUST be poisoned & closed (drain failed OR any sticky device fault).
  bool recover_or_poison_after_error(cudaError_t* io_fail_ce) {
    cudaError_t worst = io_fail_ce ? *io_fail_ce : cudaSuccess;
    auto merge_err = [&](cudaError_t ce) {
      worst = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(worst), static_cast<int>(ce)));
    };
    cudaError_t drain_ce = cudaSuccess;
    const bool drained = drain_all_pending_streams(&drain_ce);
    merge_err(drain_ce);
    for (auto& g : gpus) {
      const cudaError_t sde = cudaSetDevice(g.dev);
      merge_err(sde);
      if (sde == cudaSuccess) {
        merge_err(cudaGetLastError());
      }
    }
    merge_err(cudaGetLastError());
    if (io_fail_ce) *io_fail_ce = worst;
    if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(worst))) {
      sticky_cuda_fault = true;
    }
    const bool poison = ds41_aux_worker_err_poisons_session(static_cast<int>(worst), drained);
    if (poison) session_poisoned = true;
    return poison;
  }

  // Codex R9 P1-2: Capture & merge EVERY direct CUDA return code (cudaSetDevice, drain, shutdown,
  // free_load_staging, AND the final cudaFreeHost calls) BEFORE updating `sticky_cuda_fault`!
  void clear_vram() {
    cudaError_t clean_ce = cudaSuccess;
    auto merge_clean = [&](cudaError_t ce) {
      clean_ce = static_cast<cudaError_t>(
          ds41_merge_most_severe_cuda_err(static_cast<int>(clean_ce), static_cast<int>(ce)));
    };
    cudaError_t drain_ce = cudaSuccess;
    (void)drain_all_pending_streams(&drain_ce);
    merge_clean(drain_ce);
    for (auto& g : gpus) {
      const cudaError_t sde0 = cudaSetDevice(g.dev);
      merge_clean(sde0);
      if (sde0 == cudaSuccess) merge_clean(cudaGetLastError());
      merge_clean(g.shutdown());
      const cudaError_t sde1 = cudaSetDevice(g.dev);
      merge_clean(sde1);
      if (sde1 == cudaSuccess) merge_clean(cudaGetLastError());
    }
    gpus.clear();
    if (h_rx_x_pin) {
      merge_clean(cudaFreeHost(h_rx_x_pin));
      h_rx_x_pin = nullptr;
    }
    if (h_rx_fast_pin) {
      merge_clean(cudaFreeHost(h_rx_fast_pin));
      h_rx_fast_pin = nullptr;
    }
    merge_clean(cudaGetLastError());
    if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(clean_ce))) {
      sticky_cuda_fault = true;
    }
    h_rx_x_cap_m = 0;
    preload_tracker.reset();
    slot_gpu.clear();
    slot_ptr.clear();
    slot_dt.clear();
    loaded_count = 0;
    session_poisoned = false;
  }

  bool ensure_rx_x(int M) {
    if (!h_rx_fast_pin) {
      if (cudaMallocHost(&h_rx_fast_pin, kFastDecodeRxBytes) != cudaSuccess) {
        h_rx_fast_pin = nullptr;
        return false;
      }
    }
    if (M <= h_rx_x_cap_m && h_rx_x_pin != nullptr) return true;
    cudaError_t pce = cudaSuccess;
    if (!drain_all_preload_dmas(&pce)) {
      (void)recover_or_poison_after_error(&pce);
      return false;
    }
    if (h_rx_x_pin) {
      cudaFreeHost(h_rx_x_pin);
      h_rx_x_pin = nullptr;
      h_rx_x_cap_m = 0;
    }
    const int new_cap = std::max(M, std::max(64, h_rx_x_cap_m * 2));
    if (cudaMallocHost(&h_rx_x_pin, static_cast<size_t>(new_cap) * static_cast<size_t>(dim) * sizeof(uint16_t)) != cudaSuccess ||
        !h_rx_x_pin) {
      h_rx_x_pin = nullptr;
      h_rx_x_cap_m = 0;
      return false;
    }
    h_rx_x_cap_m = new_cap;
    return true;
  }
};

}  // namespace

bool parse_aux_peer_spec(const std::string& spec, std::string* out_host, uint16_t* out_port) {
  if (spec.empty()) return false;
  std::string s = spec;
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
  if (s.empty()) return false;
  const size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    if (out_host) *out_host = s;
    if (out_port) *out_port = 29410;
    return true;
  }
  const std::string host = s.substr(0, colon);
  const std::string port_s = s.substr(colon + 1);
  if (host.empty() || port_s.empty()) return false;
  const int p = std::atoi(port_s.c_str());
  if (p <= 0 || p > 65535) return false;
  if (out_host) *out_host = host;
  if (out_port) *out_port = static_cast<uint16_t>(p);
  return true;
}

bool run_remote_aux_worker(const RemoteAuxWorkerConfig& cfg, std::string* err) {
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
    if (err) *err = "ds41-aux-worker: no CUDA GPUs available";
    return false;
  }
  std::vector<int> devs = cfg.gpu_ids;
  if (devs.empty()) {
    for (int d = 0; d < n_dev; ++d) {
      cudaDeviceProp prop {};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.major >= 7) {
        devs.push_back(d);
      }
    }
  } else {
    for (int d : devs) {
      if (d < 0 || d >= n_dev) {
        if (err) *err = "ds41-aux-worker: invalid GPU id " + std::to_string(d);
        return false;
      }
    }
  }
  if (devs.empty()) {
    if (err) *err = "ds41-aux-worker: no sm_70+ GPUs found";
    return false;
  }
  if (static_cast<int>(devs.size()) > kMaxRemoteAuxGpus) {
    devs.resize(static_cast<size_t>(kMaxRemoteAuxGpus));
  }

  // Warm up CUDA contexts and print startup probe banner
  std::fprintf(stderr, "[ds41-aux-worker] Probing %zu GPU(s) on %s:%u:\n",
               devs.size(), cfg.bind_ip.c_str(), static_cast<unsigned>(cfg.port));
  int est_vtq3_total = 0;
  for (size_t i = 0; i < devs.size(); ++i) {
    const int d = devs[i];
    cudaSetDevice(d);
    cudaDeviceProp prop {};
    cudaGetDeviceProperties(&prop, d);
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    const int est_s = compute_worker_gpu_slots(fb, DType::VTQ_T3, Config::kDim, Config::kMoeInterDim, 512);
    est_vtq3_total += est_s;
    std::fprintf(stderr, "  GPU %d (%s, sm_%d%d): %.2f / %.2f GiB free (~%d VTQ_T3 slots)\n",
                 d, prop.name, prop.major, prop.minor,
                 static_cast<double>(fb) / static_cast<double>(1ULL << 30),
                 static_cast<double>(tb) / static_cast<double>(1ULL << 30), est_s);
  }
  std::fprintf(stderr, "[ds41-aux-worker] Total estimated capacity: ~%d VTQ_T3 experts | listening on %s:%u ...\n",
               est_vtq3_total, cfg.bind_ip.c_str(), static_cast<unsigned>(cfg.port));
  std::fflush(stderr);

  QsfpLink link;
  if (!link.bind_and_listen(cfg.bind_ip, cfg.port, err)) {
    return false;
  }

  bool shutdown_requested = false;
  while (!shutdown_requested) {
    std::string peer_ip;
    std::string aerr;
    if (!link.accept_next(&aerr, &peer_ip)) {
      if (err) *err = aerr;
      return false;
    }
    std::fprintf(stderr, "[ds41-aux-worker] Master connected from %s\n", peer_ip.empty() ? "peer" : peer_ip.c_str());
    std::fflush(stderr);

    WorkerSession sess;
    sess.devs = devs;
    uint64_t sess_execs = 0;
    const bool worker_force_fp32 = remote_aux_force_fp32_env();
    const int worker_rpc_tmo_ms = remote_aux_timeout_ms_env();
    const int aux_prof_cfg = []() -> int {
      if (const char* e = std::getenv("VXDS_AUX_PROFILE"); e && *e) return std::atoi(e);
      return 0;
    }();
    double prof_tot_rx_ms = 0.0;
    double prof_tot_gpu_ms[kMaxRemoteAuxGpus] = {};
    double prof_tot_sum_ms = 0.0;
    double prof_tot_tx_ms = 0.0;
    double prof_tot_wall_ms = 0.0;
    int prof_tot_layers = 0;
    std::vector<uint8_t> scratch_payload;

    while (true) {
      FrameHeader hdr {};
      std::string rerr;
      // Idle wait between requests has no timeout (interruptible & wakes on disconnect),
      // while mid-frame payload reads and replies are bounded by worker_rpc_tmo_ms.
      link.set_io_timeout_ms(-1);
      if (!link.recv_header(&hdr, &rerr)) {
        std::fprintf(stderr, "[ds41-aux-worker] Master disconnected (%s) after %llu execs; releasing VRAM\n",
                     rerr.c_str(), static_cast<unsigned long long>(sess_execs));
        std::fflush(stderr);
        break;
      }
      link.set_io_timeout_ms(worker_rpc_tmo_ms);
      const MsgType mt = static_cast<MsgType>(hdr.type);

      if (mt == MsgType::AuxPing || mt == MsgType::Ping) {
        scratch_payload.resize(static_cast<size_t>(hdr.payload_bytes));
        if (hdr.payload_bytes > 0 && !link.recv_payload(scratch_payload.data(), hdr.payload_bytes, &rerr)) break;
        const MsgType reply = (mt == MsgType::AuxPing) ? MsgType::AuxPong : MsgType::Pong;
        if (!link.send_frame(reply, scratch_payload.data(), hdr.payload_bytes, &rerr)) break;
        continue;
      }

      if (mt == MsgType::AuxShutdown || mt == MsgType::Shutdown) {
        if (hdr.payload_bytes > 0) {
          scratch_payload.resize(static_cast<size_t>(hdr.payload_bytes));
          (void)link.recv_payload(scratch_payload.data(), hdr.payload_bytes, &rerr);
        }
        (void)link.send_frame(MsgType::AuxPong, nullptr, 0, &rerr);
        shutdown_requested = true;
        std::fprintf(stderr, "[ds41-aux-worker] Shutdown requested by master\n");
        std::fflush(stderr);
        break;
      }

      if (mt == MsgType::AuxHello) {
        if (hdr.payload_bytes != sizeof(AuxHelloReq)) {
          std::fprintf(stderr, "[ds41-aux-worker] Invalid AuxHello size %llu\n",
                       static_cast<unsigned long long>(hdr.payload_bytes));
          break;
        }
        AuxHelloReq hreq {};
        if (!link.recv_payload(&hreq, sizeof(hreq), &rerr)) break;
        sess.clear_vram();
        if (sess.sticky_cuda_fault) break;
        sess.strict_lossless = ((hreq.session_flags & kAuxHelloFlagStrictLossless) != 0u);
        const bool has_vtq_model = ((hreq.session_flags & kAuxHelloFlagHasVtqModel) != 0u);
        sess.vtq_cublas_min_nt = ((hreq.session_flags & kAuxHelloFlagHasVtqCublasMin) != 0u)
                                     ? ds41_aux_hello_decode_vtq_cublas_min(hreq.session_flags)
                                     : kern::vtq_cublas_min_nt();
        const int req_vtq_pf16 = ds41_aux_hello_decode_vtq_prefill_f16(hreq.session_flags);
        sess.vtq_prefill_f16 = (req_vtq_pf16 >= 0) ? (req_vtq_pf16 != 0) : kern::vtq_prefill_f16_enabled();
        const DType req_dt = static_cast<DType>(hreq.expert_dtype);
        AuxCapsRespMsg resp {};
        resp.status = (hreq.protocol_ver == kAuxProtocolVer) ? 0 : -1;
        resp.n_gpus = static_cast<int32_t>(devs.size());
        for (size_t i = 0; i < devs.size(); ++i) {
          cudaSetDevice(devs[i]);
          cudaDeviceProp prop {};
          cudaGetDeviceProperties(&prop, devs[i]);
          size_t fb = 0, tb = 0;
          cudaMemGetInfo(&fb, &tb);
          resp.sm_arch[i] = prop.major * 10 + prop.minor;
          resp.free_bytes[i] = static_cast<uint64_t>(fb);
          resp.total_bytes[i] = static_cast<uint64_t>(tb);
          resp.max_slots[i] = compute_worker_gpu_slots(fb, req_dt, hreq.dim, hreq.inter_dim, hreq.max_chunk, has_vtq_model);
        }
        // P0-2 + Codex R2 P0-C + Codex R4 P0-2/P0-3 + Codex R5 P0-2: Bidirectional capability, vtq_cublas_min_nt, & vtq_prefill_f16 negotiation.
        if ((hreq.session_flags & kAuxHelloFlagQueryCaps) != 0u) {
          AuxCapsRespMsgExt ext {};
          ext.base = resp;
          ext.cap_flags = kAuxWorkerCapMask;
          ext.reserved0 = static_cast<uint32_t>(std::max(0, sess.vtq_cublas_min_nt) & 0xFFFF) |
                          (sess.vtq_prefill_f16 ? kAuxCapsEchoVtqPrefillF16On : 0u);
          if (!link.send_frame(MsgType::AuxCapsResp, &ext, sizeof(ext), &rerr)) break;
        } else {
          if (!link.send_frame(MsgType::AuxCapsResp, &resp, sizeof(resp), &rerr)) break;
        }
        if (resp.status == 0 && resp.n_gpus > 0 && !link.is_rdma()) {
          std::string rdma_detail;
          (void)link.try_upgrade_rdma(/*is_server=*/true, &rdma_detail);
          std::fprintf(stderr, "[ds41-aux-worker] Active transport: %s\n", link.transport_detail().c_str());
          std::fflush(stderr);
        }
        continue;
      }

      if (mt == MsgType::AuxLoadBegin) {
        if (hdr.payload_bytes != sizeof(AuxLoadBeginMsg)) break;
        AuxLoadBeginMsg lbm {};
        if (!link.recv_payload(&lbm, sizeof(lbm), &rerr)) break;

        sess.clear_vram();
        if (sess.sticky_cuda_fault) break;
        if (lbm.dim <= 0 || lbm.inter_dim <= 0 || lbm.n_layers <= 0 || lbm.n_experts <= 0) {
          AuxLoadBeginAckMsg ack {-1, 0};
          (void)link.send_frame(MsgType::AuxLoadBeginAck, &ack, sizeof(ack), &rerr);
          continue;
        }
        sess.expert_dtype = static_cast<DType>(lbm.expert_dtype);
        sess.dim = lbm.dim;
        sess.inter_dim = lbm.inter_dim;
        sess.n_layers = lbm.n_layers;
        sess.n_experts = lbm.n_experts;
        const size_t sess_expect_sb = ds41_expected_expert_slab_bytes(sess.expert_dtype, sess.dim, sess.inter_dim);
        sess.max_slab_bytes = std::max<size_t>(sess_expect_sb, static_cast<size_t>(lbm.max_slab_bytes));
        if (sess.max_slab_bytes == 0) {
          sess.max_slab_bytes = GpuExpertPool::slab_bytes_for_dtype(sess.expert_dtype);
        }
        sess.slab_stride = (sess.max_slab_bytes + 255ULL) & ~255ULL;
        const size_t total_keys = static_cast<size_t>(sess.n_layers) * static_cast<size_t>(sess.n_experts);
        sess.slot_gpu.assign(total_keys, -1);
        sess.slot_ptr.assign(total_keys, nullptr);
        sess.slot_dt.assign(total_keys, sess.expert_dtype);

        const int ng = static_cast<int>(devs.size());
        sess.gpus.resize(static_cast<size_t>(ng));
        // Codex R4 P0-2: Allocate VTQ canonical->QP staging buffers whenever session expert_dtype is VTQ
        // OR the client's actual assigned expert set contains >=1 VTQ expert (`kAuxLoadFlagHasVtq`)!
        const bool need_vtq_raw =
            ds41_aux_load_needs_vtq_staging(sess.expert_dtype, static_cast<uint32_t>(lbm.reserved0));

        std::atomic<bool> alloc_ok{true};
        std::vector<std::thread> init_ths;
        init_ths.reserve(static_cast<size_t>(ng));
        for (int g = 0; g < ng; ++g) {
          init_ths.emplace_back([&, g]() {
            auto& w = sess.gpus[static_cast<size_t>(g)];
            w.dev = devs[static_cast<size_t>(g)];
            w.assigned_cap = std::max(0, lbm.assigned_per_gpu[g]);
            w.next_slot = 0;
            w.slab_stride = sess.slab_stride;
            w.arena_bytes = 0;
            w.next_byte_off = 0;
            if (cudaSetDevice(w.dev) != cudaSuccess) {
              alloc_ok.store(false, std::memory_order_relaxed);
              return;
            }
            if (cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&w.done_ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&w.preload_ev, cudaEventDisableTiming) != cudaSuccess) {
              alloc_ok.store(false, std::memory_order_relaxed);
              return;
            }
            if (aux_prof_cfg > 0) {
              (void)cudaEventCreate(&w.prof_start_ev);
              (void)cudaEventCreate(&w.prof_end_ev);
            }
            if (w.assigned_cap > 0) {
              // Wave B.6: Variable per-expert byte-stride arena (+47% VTQ_T2 capacity on mixed-tier checkpoints!)
              const size_t arena_b = (lbm.arena_bytes_per_gpu[g] > 0ULL)
                                         ? static_cast<size_t>(lbm.arena_bytes_per_gpu[g])
                                         : (static_cast<size_t>(w.assigned_cap) * sess.slab_stride);
              w.arena_bytes = arena_b;
              if (cudaMalloc(&w.vram_arena, arena_b) != cudaSuccess) {
                alloc_ok.store(false, std::memory_order_relaxed);
                return;
              }
              if (cudaStreamCreateWithFlags(&w.load_stream, cudaStreamNonBlocking) != cudaSuccess) {
                alloc_ok.store(false, std::memory_order_relaxed);
                return;
              }
              for (int b = 0; b < 2; ++b) {
                if (cudaMallocHost(&w.h_load_stage[b], sess.max_slab_bytes) != cudaSuccess ||
                    (need_vtq_raw && cudaMalloc(&w.d_load_raw[b], sess.max_slab_bytes) != cudaSuccess) ||
                    cudaEventCreateWithFlags(&w.load_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                  alloc_ok.store(false, std::memory_order_relaxed);
                  return;
                }
              }
              if (!w.ensure_exec_caps(std::max(lbm.max_chunk, 64), 256, 384, sess.dim, sess.inter_dim)) {
                alloc_ok.store(false, std::memory_order_relaxed);
                return;
              }
            }
          });
        }
        for (auto& th : init_ths) th.join();
        if (alloc_ok.load() && !sess.ensure_rx_x(std::max(lbm.max_chunk, 64))) {
          alloc_ok.store(false);
        }

        AuxLoadBeginAckMsg ack {alloc_ok.load() ? 0 : -1, 0};
        if (!link.send_frame(MsgType::AuxLoadBeginAck, &ack, sizeof(ack), &rerr)) break;
        if (!alloc_ok.load()) {
          std::fprintf(stderr, "[ds41-aux-worker] Failed to allocate VRAM arenas for %d assigned experts\n",
                       lbm.total_assigned);
          sess.clear_vram();
        }
        continue;
      }

      if (mt == MsgType::AuxLoadSlab) {
        if (hdr.payload_bytes < sizeof(AuxLoadSlabMeta)) break;
        AuxLoadSlabMeta sm {};
        if (!link.recv_payload(&sm, sizeof(sm), &rerr)) break;
        if (hdr.payload_bytes != sizeof(AuxLoadSlabMeta) + sm.slab_bytes) {
          std::fprintf(stderr, "[ds41-aux-worker] Slab frame length mismatch\n");
          break;
        }
        if (sm.gpu_idx < 0 || sm.gpu_idx >= static_cast<int>(sess.gpus.size()) ||
            sm.layer < 0 || sm.layer >= sess.n_layers ||
            sm.expert < 0 || sm.expert >= sess.n_experts) {
          std::fprintf(stderr, "[ds41-aux-worker] Out-of-bounds AuxLoadSlab (gpu=%d L%d E%d bytes=%llu)\n",
                       sm.gpu_idx, sm.layer, sm.expert, static_cast<unsigned long long>(sm.slab_bytes));
          break;
        }
        auto& w = sess.gpus[static_cast<size_t>(sm.gpu_idx)];
        const int b = w.load_buf;
        const DType sdt = static_cast<DType>(sm.slab_dtype);
        const size_t sb_al = (static_cast<size_t>(sm.slab_bytes) + 255ULL) & ~255ULL;
        const size_t expect_sb = ds41_expected_expert_slab_bytes(sdt, sess.dim, sess.inter_dim);
        // Codex R5 P0-1: Validate exact slab byte size, VTQ staging allocation, and arena capacity BEFORE recv_payload or conversion!
        if (w.next_slot >= w.assigned_cap || w.vram_arena == nullptr ||
            !ds41_aux_load_slab_is_valid(sdt, sm.slab_bytes, sess.dim, sess.inter_dim,
                                         static_cast<uint64_t>(sess.max_slab_bytes),
                                         w.d_load_raw[b] != nullptr,
                                         static_cast<uint64_t>(w.next_byte_off),
                                         static_cast<uint64_t>(w.arena_bytes))) {
          std::fprintf(stderr,
                       "[ds41-aux-worker] ERROR: invalid AuxLoadSlab (gpu=%d L%d E%d dt=%u bytes=%llu expect=%zu max=%zu vtq_stage=%d off=%zu+%zu/%zu)\n",
                       w.dev, sm.layer, sm.expert, static_cast<unsigned>(sdt),
                       static_cast<unsigned long long>(sm.slab_bytes), expect_sb, sess.max_slab_bytes,
                       (w.d_load_raw[b] != nullptr) ? 1 : 0, w.next_byte_off, sb_al, w.arena_bytes);
          break;
        }
        const cudaError_t load_sde = cudaSetDevice(w.dev);
        if (load_sde != cudaSuccess) {
          if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(load_sde))) sess.sticky_cuda_fault = true;
          std::fprintf(stderr, "[ds41-aux-worker] cudaSetDevice(%d) failed during AuxLoadSlab: %s\n",
                       w.dev, cudaGetErrorString(load_sde));
          break;
        }
        if (w.load_ev_pending[b]) {
          cudaError_t qce = cudaEventQuery(w.load_ev[b]);
          if (qce == cudaErrorNotReady) qce = cudaEventSynchronize(w.load_ev[b]);
          w.load_ev_pending[b] = false;
          if (qce != cudaSuccess) {
            if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(qce))) sess.sticky_cuda_fault = true;
            std::fprintf(stderr, "[ds41-aux-worker] CUDA load sync failed on GPU %d: %s\n", w.dev, cudaGetErrorString(qce));
            break;
          }
        }
        // Zero-copy direct recv straight into 2-slot double-buffered pinned host staging!
        if (!link.recv_payload(w.h_load_stage[b], sm.slab_bytes, &rerr)) break;

        uint8_t* dst = w.vram_arena + w.next_byte_off;
        cudaError_t lce = cudaSuccess;
        if (is_vtq_dtype(sdt)) {
          lce = cudaMemcpyAsync(w.d_load_raw[b], w.h_load_stage[b], static_cast<size_t>(sm.slab_bytes),
                                cudaMemcpyHostToDevice, w.load_stream);
          if (lce == cudaSuccess) lce = cudaEventRecord(w.load_ev[b], w.load_stream);
          if (lce == cudaSuccess) {
            kern::launch_vtq_canon_to_qp_expert_sm70(sdt, w.d_load_raw[b], dst,
                                                     sess.dim, sess.inter_dim, w.load_stream);
            lce = cudaGetLastError();
          }
        } else {
          lce = cudaMemcpyAsync(dst, w.h_load_stage[b], static_cast<size_t>(sm.slab_bytes),
                                cudaMemcpyHostToDevice, w.load_stream);
          if (lce == cudaSuccess) lce = cudaEventRecord(w.load_ev[b], w.load_stream);
        }
        if (lce != cudaSuccess) {
          if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(lce))) sess.sticky_cuda_fault = true;
          std::fprintf(stderr, "[ds41-aux-worker] CUDA upload failed on GPU %d (L%d E%d): %s\n",
                       w.dev, sm.layer, sm.expert, cudaGetErrorString(lce));
          break;
        }
        w.next_byte_off += sb_al;
        ++w.next_slot;
        w.load_ev_pending[b] = true;
        w.load_buf ^= 1;

        const size_t key = static_cast<size_t>(sm.layer) * static_cast<size_t>(sess.n_experts) +
                           static_cast<size_t>(sm.expert);
        sess.slot_gpu[key] = static_cast<int8_t>(sm.gpu_idx);
        sess.slot_ptr[key] = dst;
        sess.slot_dt[key] = sdt;
        ++sess.loaded_count;
        continue;
      }

      if (mt == MsgType::AuxLoadEnd) {
        if (hdr.payload_bytes > 0) {
          scratch_payload.resize(static_cast<size_t>(hdr.payload_bytes));
          if (!link.recv_payload(scratch_payload.data(), hdr.payload_bytes, &rerr)) break;
        }
        bool load_sync_ok = true;
        cudaError_t load_worst_ce = cudaSuccess;
        for (auto& w : sess.gpus) {
          if (w.load_stream) {
            cudaError_t lce = cudaSetDevice(w.dev);
            if (lce == cudaSuccess) lce = cudaStreamSynchronize(w.load_stream);
            const cudaError_t gce = cudaGetLastError();
            load_worst_ce = static_cast<cudaError_t>(
                ds41_merge_most_severe_cuda_err(static_cast<int>(load_worst_ce), static_cast<int>(lce)));
            load_worst_ce = static_cast<cudaError_t>(
                ds41_merge_most_severe_cuda_err(static_cast<int>(load_worst_ce), static_cast<int>(gce)));
            if (lce != cudaSuccess || gce != cudaSuccess) {
              load_sync_ok = false;
            }
          }
          const cudaError_t fs_ce = w.free_load_staging();
          load_worst_ce = static_cast<cudaError_t>(
              ds41_merge_most_severe_cuda_err(static_cast<int>(load_worst_ce), static_cast<int>(fs_ce)));
          if (fs_ce != cudaSuccess) load_sync_ok = false;
        }
        if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(load_worst_ce))) {
          sess.sticky_cuda_fault = true;
          sess.session_poisoned = true;
        }
        std::fprintf(stderr, "[ds41-aux-worker] Loaded %d experts across %zu GPU(s) via %s (sync=%s):",
                     sess.loaded_count, sess.gpus.size(), link.transport_name(), load_sync_ok ? "OK" : "FAIL");
        for (const auto& w : sess.gpus) {
          std::fprintf(stderr, " GPU%d=%d", w.dev, w.next_slot);
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
        AuxLoadAckMsg ack {load_sync_ok ? 0 : -1, sess.loaded_count, static_cast<int32_t>(sess.gpus.size()), 0};
        if (!link.send_frame(MsgType::AuxLoadAck, &ack, sizeof(ack), &rerr)) break;
        if (!load_sync_ok) break;
        continue;
      }

      if (mt == MsgType::AuxPreloadX) {
        if (sess.session_poisoned) {
          std::fprintf(stderr, "[ds41-aux-worker] Rejecting AuxPreloadX on poisoned session; closing\n");
          break;
        }
        if (hdr.payload_bytes < sizeof(AuxPreloadXMeta)) break;
        AuxPreloadXMeta pm {};
        if (!link.recv_payload(&pm, sizeof(pm), &rerr)) break;
        if (pm.layer < 0 || pm.layer >= sess.n_layers || pm.row_off < 0 || pm.n_rows <= 0 ||
            pm.total_M <= 0 || pm.row_off > pm.total_M - pm.n_rows) {
          std::fprintf(stderr, "[ds41-aux-worker] Invalid AuxPreloadX metadata (L%d off=%d n=%d M=%d)\n",
                       pm.layer, pm.row_off, pm.n_rows, pm.total_M);
          break;
        }
        const uint64_t expected_pb = ds41_aux_preload_x_payload_bytes(pm.n_rows, sess.dim);
        if (hdr.payload_bytes != expected_pb) {
          std::fprintf(stderr, "[ds41-aux-worker] AuxPreloadX payload size mismatch\n");
          break;
        }
        const uint64_t slice_b64 = expected_pb - sizeof(AuxPreloadXMeta);
        // Codex R2 P1-A: Validate row-range contiguity BEFORE receiving payload into pinned DMA source `h_rx_x_pin`!
        // If invalid/overlapping, discard the wire payload into a separate scratch buffer without touching `h_rx_x_pin`.
        if (!sess.preload_tracker.can_accept_slice(pm.layer, pm.row_off, pm.n_rows, pm.total_M)) {
          std::vector<uint8_t> discard_buf(static_cast<size_t>(std::min<uint64_t>(slice_b64, 65536ULL)));
          uint64_t rem = slice_b64;
          bool discard_ok = true;
          while (rem > 0) {
            const uint64_t chunk = std::min<uint64_t>(rem, discard_buf.size());
            if (!link.recv_payload(discard_buf.data(), chunk, &rerr)) {
              discard_ok = false;
              break;
            }
            rem -= chunk;
          }
          sess.preload_tracker.reset();
          cudaError_t pce = cudaSuccess;
          const bool drained = sess.drain_all_preload_dmas(&pce);
          if (!drained) (void)sess.recover_or_poison_after_error(&pce);
          std::fprintf(stderr, "[ds41-aux-worker] Out-of-order/overlapping AuxPreloadX rejected before DMA overwrite (L%d off=%d n=%d M=%d)\n",
                       pm.layer, pm.row_off, pm.n_rows, pm.total_M);
          if (!discard_ok || !drained || sess.session_poisoned) break;
          continue;
        }
        // P1-2 + Codex R8 P1-1: Wait for any prior layer's preload H2D DMAs (including inactive GPUs!) before overwriting h_rx_x_pin!
        if (pm.row_off == 0) {
          cudaError_t pce = cudaSuccess;
          if (!sess.drain_all_preload_dmas(&pce)) {
            (void)sess.recover_or_poison_after_error(&pce);
            std::fprintf(stderr, "[ds41-aux-worker] Fatal preload DMA drain failure before row_off=0 (%s); closing session\n",
                         cudaGetErrorString(pce));
            break;
          }
        }
        if (!sess.ensure_rx_x(pm.total_M)) break;
        uint16_t* dst_host = sess.h_rx_x_pin + static_cast<size_t>(pm.row_off) * static_cast<size_t>(sess.dim);
        if (!link.recv_payload(dst_host, slice_b64, &rerr)) break;
        (void)sess.preload_tracker.accept_slice(pm.layer, pm.row_off, pm.n_rows, pm.total_M);

        bool preload_ok = true;
        bool preload_fatal = false;
        cudaError_t preload_fail_ce = cudaSuccess;
        const int ng = static_cast<int>(sess.gpus.size());
        for (int g = 0; g < ng; ++g) {
          auto& w = sess.gpus[static_cast<size_t>(g)];
          if (w.assigned_cap <= 0) continue;
          if (pm.total_M > w.max_m) {
            if (!w.ensure_exec_caps(pm.total_M, std::max(256, w.max_tok_pairs),
                                    std::max(384, w.max_tasks), sess.dim, sess.inter_dim)) {
              const cudaError_t cce = cudaGetLastError();
              preload_fail_ce = (cce != cudaSuccess) ? cce : cudaErrorMemoryAllocation;
              preload_ok = false;
              break;
            }
          }
          cudaError_t ce = cudaSetDevice(w.dev);
          if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(w.d_x + static_cast<size_t>(pm.row_off) * static_cast<size_t>(sess.dim),
                                 dst_host, static_cast<size_t>(slice_b64), cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess) {
              // Codex R2 P1-B: Record pending IMMEDIATELY upon cudaMemcpyAsync success (BEFORE cudaEventRecord)!
              w.preload_dma_pending = true;
              w.preload_ev_recorded = false;
              w.stream_work_pending = true;
              const cudaError_t ev_ce = cudaEventRecord(w.preload_ev, w.stream);
              if (ev_ce == cudaSuccess) {
                w.preload_ev_recorded = true;
              } else {
                const cudaError_t sync_ce = cudaStreamSynchronize(w.stream);
                if (sync_ce == cudaSuccess) {
                  w.preload_dma_pending = false;
                  w.stream_work_pending = false;
                } else {
                  preload_fatal = true;
                  if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(sync_ce))) {
                    preload_fail_ce = sync_ce;
                  }
                }
                ce = ev_ce;
              }
            }
          }
          if (ce != cudaSuccess) {
            if (preload_fail_ce == cudaSuccess ||
                ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(ce))) {
              preload_fail_ce = ce;
            }
            preload_ok = false;
            break;
          }
        }
        if (!preload_ok) {
          sess.preload_tracker.reset();
          const bool fatal_session = sess.recover_or_poison_after_error(&preload_fail_ce);
          if (preload_fatal || fatal_session) {
            sess.session_poisoned = true;
            std::fprintf(stderr, "[ds41-aux-worker] Fatal preload DMA/CUDA failure (%s); closing session to prevent buffer reuse\n",
                         cudaGetErrorString(preload_fail_ce));
            break;
          }
        }
        continue;
      }

      if (mt == MsgType::AuxExecReq) {
        if (sess.session_poisoned) {
          std::fprintf(stderr, "[ds41-aux-worker] Rejecting AuxExecReq on poisoned session; closing\n");
          AuxExecRespMeta err_m {-1, 0, 0u, 0u};
          (void)link.send_frame(MsgType::AuxExecResp, &err_m, sizeof(err_m), &rerr);
          break;
        }
        if (hdr.payload_bytes < sizeof(AuxExecReqMeta)) break;
        const bool do_aux_prof = (aux_prof_cfg > 0);
        const auto t_exec_wall0 = std::chrono::steady_clock::now();
        const auto t_req0 = t_exec_wall0;
        AuxExecReqMeta rm {};
        const uint16_t* x_pin_ptr = nullptr;
        const AuxAssignDesc* descs_ptr = nullptr;
        const int32_t* tok_ids_ptr = nullptr;
        const float* tok_wts_ptr = nullptr;
        size_t x_bytes = 0;
        bool use_preloaded_x = false;

        // Fast M <= 16 decode path AND preloaded-X prefill path (only ~50 KiB routing metadata on wire!):
        // coalesce entire AuxExecReq into 1 single recv_payload directly into pinned cudaMallocHost staging.
        if (hdr.payload_bytes <= WorkerSession::kFastDecodeRxBytes && sess.h_rx_fast_pin != nullptr) {
          if (!link.recv_payload(sess.h_rx_fast_pin, hdr.payload_bytes, &rerr)) break;
          std::memcpy(&rm, sess.h_rx_fast_pin, sizeof(rm));
          if (rm.layer < 0 || rm.layer >= sess.n_layers || rm.M < 0 || rm.n_assigns < 0 || rm.total_pairs < 0) {
            std::fprintf(stderr, "[ds41-aux-worker] Invalid AuxExecReq metadata\n");
            break;
          }
          use_preloaded_x = ((rm.flags & kAuxExecFlagUsePreloadedX) != 0u);
          const uint64_t xb64 = use_preloaded_x
                                    ? 0ULL
                                    : (static_cast<uint64_t>(rm.M) * static_cast<uint64_t>(sess.dim) * sizeof(uint16_t));
          const uint64_t db64 = static_cast<uint64_t>(rm.n_assigns) * sizeof(AuxAssignDesc);
          const uint64_t tidb64 = static_cast<uint64_t>(rm.total_pairs) * sizeof(int32_t);
          const uint64_t twb64 = static_cast<uint64_t>(rm.total_pairs) * sizeof(float);
          if (hdr.payload_bytes != sizeof(AuxExecReqMeta) + xb64 + db64 + tidb64 + twb64) {
            std::fprintf(stderr, "[ds41-aux-worker] AuxExecReq payload size mismatch\n");
            break;
          }
          x_bytes = static_cast<size_t>(xb64);
          const uint8_t* p_x = sess.h_rx_fast_pin + sizeof(AuxExecReqMeta);
          const uint8_t* p_d = p_x + xb64;
          const uint8_t* p_tid = p_d + db64;
          const uint8_t* p_tw = p_tid + tidb64;
          x_pin_ptr = use_preloaded_x ? sess.h_rx_x_pin : reinterpret_cast<const uint16_t*>(p_x);
          if ((xb64 & 7u) == 0u) {
            descs_ptr = reinterpret_cast<const AuxAssignDesc*>(p_d);
            tok_ids_ptr = reinterpret_cast<const int32_t*>(p_tid);
            tok_wts_ptr = reinterpret_cast<const float*>(p_tw);
          } else {
            sess.rx_descs.resize(static_cast<size_t>(rm.n_assigns));
            sess.rx_tok_ids.resize(static_cast<size_t>(rm.total_pairs));
            sess.rx_tok_wts.resize(static_cast<size_t>(rm.total_pairs));
            if (db64 > 0) std::memcpy(sess.rx_descs.data(), p_d, static_cast<size_t>(db64));
            if (tidb64 > 0) std::memcpy(sess.rx_tok_ids.data(), p_tid, static_cast<size_t>(tidb64));
            if (twb64 > 0) std::memcpy(sess.rx_tok_wts.data(), p_tw, static_cast<size_t>(twb64));
            descs_ptr = sess.rx_descs.data();
            tok_ids_ptr = sess.rx_tok_ids.data();
            tok_wts_ptr = sess.rx_tok_wts.data();
          }
        } else {
          if (!link.recv_payload(&rm, sizeof(rm), &rerr)) break;
          if (rm.layer < 0 || rm.layer >= sess.n_layers || rm.M < 0 || rm.n_assigns < 0 || rm.total_pairs < 0) {
            std::fprintf(stderr, "[ds41-aux-worker] Invalid AuxExecReq metadata\n");
            break;
          }
          use_preloaded_x = ((rm.flags & kAuxExecFlagUsePreloadedX) != 0u);
          const uint64_t xb64 = use_preloaded_x
                                    ? 0ULL
                                    : (static_cast<uint64_t>(rm.M) * static_cast<uint64_t>(sess.dim) * sizeof(uint16_t));
          const uint64_t db64 = static_cast<uint64_t>(rm.n_assigns) * sizeof(AuxAssignDesc);
          const uint64_t tidb64 = static_cast<uint64_t>(rm.total_pairs) * sizeof(int32_t);
          const uint64_t twb64 = static_cast<uint64_t>(rm.total_pairs) * sizeof(float);
          if (hdr.payload_bytes != sizeof(AuxExecReqMeta) + xb64 + db64 + tidb64 + twb64) {
            std::fprintf(stderr, "[ds41-aux-worker] AuxExecReq payload size mismatch\n");
            break;
          }
          x_bytes = static_cast<size_t>(xb64);
          if (!use_preloaded_x) {
            cudaError_t pce = cudaSuccess;
            if (!sess.drain_all_preload_dmas(&pce)) {
              (void)sess.recover_or_poison_after_error(&pce);
              break;
            }
          }
          if (!sess.ensure_rx_x(rm.M)) break;
          if (xb64 > 0 && !link.recv_payload(sess.h_rx_x_pin, xb64, &rerr)) break;
          sess.rx_descs.resize(static_cast<size_t>(rm.n_assigns));
          sess.rx_tok_ids.resize(static_cast<size_t>(rm.total_pairs));
          sess.rx_tok_wts.resize(static_cast<size_t>(rm.total_pairs));
          if (db64 > 0 && !link.recv_payload(sess.rx_descs.data(), db64, &rerr)) break;
          if (tidb64 > 0 && !link.recv_payload(sess.rx_tok_ids.data(), tidb64, &rerr)) break;
          if (twb64 > 0 && !link.recv_payload(sess.rx_tok_wts.data(), twb64, &rerr)) break;
          x_pin_ptr = sess.h_rx_x_pin;
          descs_ptr = sess.rx_descs.data();
          tok_ids_ptr = sess.rx_tok_ids.data();
          tok_wts_ptr = sess.rx_tok_wts.data();
        }
        const bool preload_matched = use_preloaded_x && sess.preload_tracker.is_complete_for(rm.layer, rm.M);
        sess.preload_tracker.reset();
        const auto t_rx_done = do_aux_prof ? std::chrono::steady_clock::now() : t_req0;
        const double rx_ms = do_aux_prof
                                 ? std::chrono::duration<double, std::milli>(t_rx_done - t_req0).count()
                                 : 0.0;

        const int ng = static_cast<int>(sess.gpus.size());
        struct GpuJobBucket {
          std::vector<int> by_dt[kNumAuxBuckets];
          int pair_cnt = 0;
          int task_cnt = 0;
        };
        thread_local std::vector<GpuJobBucket> gpu_jobs;
        gpu_jobs.resize(static_cast<size_t>(ng));
        for (int g = 0; g < ng; ++g) {
          gpu_jobs[static_cast<size_t>(g)].pair_cnt = 0;
          gpu_jobs[static_cast<size_t>(g)].task_cnt = 0;
          for (int di = 0; di < kNumAuxBuckets; ++di) gpu_jobs[static_cast<size_t>(g)].by_dt[di].clear();
        }
        const size_t loff = static_cast<size_t>(rm.layer) * static_cast<size_t>(sess.n_experts);
        for (int i = 0; i < rm.n_assigns; ++i) {
          const auto& desc = descs_ptr[i];
          if (desc.expert < 0 || desc.expert >= sess.n_experts || desc.n_tok <= 0 ||
              desc.tok_off < 0 || desc.tok_off + desc.n_tok > rm.total_pairs) continue;
          const size_t key = loff + static_cast<size_t>(desc.expert);
          const int g = static_cast<int>(sess.slot_gpu[key]);
          if (g < 0 || g >= ng || sess.slot_ptr[key] == nullptr) continue;
          auto& gj = gpu_jobs[static_cast<size_t>(g)];
          gj.by_dt[aux_dtype_bucket(sess.slot_dt[key])].push_back(i);
          gj.pair_cnt += desc.n_tok;
          ++gj.task_cnt;
        }

        const size_t y_elems = static_cast<size_t>(rm.M) * static_cast<size_t>(sess.dim);
        const size_t y_bytes = y_elems * sizeof(float);
        int active_gpus[kMaxRemoteAuxGpus] = {};
        int n_active = 0;
        bool exec_ok = true;
        std::string exec_err;

        // Enforce primary precision policy strictly: strict/lossless session forbids FP16 return and W2 Q8!
        if (sess.strict_lossless &&
            ((rm.flags & (kAuxExecFlagReturnFp16 | kAuxExecFlagAllowW2Q8)) != 0u)) {
          exec_ok = false;
          exec_err = "AuxExecReq flags conflict with strict_lossless session policy";
        }
        if (exec_ok && use_preloaded_x && !preload_matched) {
          exec_ok = false;
          exec_err = "AuxExecReq requested UsePreloadedX without complete preloaded rows on L" + std::to_string(rm.layer);
        }
        const bool eff_w2_q8 = remote_aux_worker_effective_w2_q8(
            sess.strict_lossless, rm.flags, get_runtime_w2_q8());

        // Extreme Squeeze: 2-pass descending-load fan-out across all active GPUs!
        // Sort active GPUs by descending pair_cnt so the heaviest GPU (e.g. 32GB V100) starts H2D + compute FIRST,
        // and overlap H2D/memset/prequant across all GPUs before launching expert kernels + D2H!
        int dispatch_order[kMaxRemoteAuxGpus] = {};
        int n_disp = 0;
        for (int g = 0; g < ng; ++g) {
          if (gpu_jobs[static_cast<size_t>(g)].task_cnt > 0) dispatch_order[n_disp++] = g;
        }
        std::sort(dispatch_order, dispatch_order + n_disp, [&](int ga, int gb) {
          const auto& ja = gpu_jobs[static_cast<size_t>(ga)];
          const auto& jb = gpu_jobs[static_cast<size_t>(gb)];
          if (ja.pair_cnt != jb.pair_cnt) return ja.pair_cnt > jb.pair_cnt;
          if (ja.task_cnt != jb.task_cnt) return ja.task_cnt > jb.task_cnt;
          return ga < gb;
        });

        struct AuxSubBatch { int off = 0, cnt = 0, inter = 0, max_m = 1; };
        struct AuxCublasItem { const uint8_t* slab = nullptr; int pair_off = 0; int n_tok = 0; };
        struct GpuPlan {
          std::vector<AuxSubBatch> dt_batches[kNumAuxBuckets];
          std::vector<AuxCublasItem> cublas_vtq[kNumAuxBuckets];
        };
        std::vector<GpuPlan> gpu_plans(static_cast<size_t>(ng));
        const int vtq_cublas_min = sess.vtq_cublas_min_nt;
        cudaError_t fail_ce = cudaSuccess;

        // Pass 1: Prepare & enqueue H2D (skip d_x H2D when preloaded!) + memset + task copies + prequant on all GPUs.
        for (int di_ord = 0; exec_ok && di_ord < n_disp; ++di_ord) {
          const int g = dispatch_order[di_ord];
          const auto& gj = gpu_jobs[static_cast<size_t>(g)];
          auto& w = sess.gpus[static_cast<size_t>(g)];
          int max_single_nt = 1;
          for (int di = 0; di < kNumAuxBuckets; ++di) {
            for (int ai : gj.by_dt[di]) {
              if (descs_ptr[ai].n_tok > max_single_nt) max_single_nt = descs_ptr[ai].n_tok;
            }
          }
          if (!w.ensure_exec_caps(rm.M, gj.pair_cnt, gj.task_cnt, sess.dim, sess.inter_dim, max_single_nt)) {
            const cudaError_t cap_ce = cudaGetLastError();
            fail_ce = (cap_ce != cudaSuccess) ? cap_ce : cudaErrorMemoryAllocation;
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " ensure_exec_caps OOM (M=" + std::to_string(rm.M) +
                       " pairs=" + std::to_string(gj.pair_cnt) + " tasks=" + std::to_string(gj.task_cnt) +
                       "): " + cudaGetErrorString(fail_ce);
            break;
          }

          cudaError_t ce = cudaSetDevice(w.dev);
          if (ce == cudaSuccess) w.stream_work_pending = true;
          if (ce == cudaSuccess && do_aux_prof && w.prof_start_ev) {
            (void)cudaEventRecord(w.prof_start_ev, w.stream);
          }
          if (ce == cudaSuccess && !use_preloaded_x) {
            ce = cudaMemcpyAsync(w.d_x, x_pin_ptr, x_bytes, cudaMemcpyHostToDevice, w.stream);
          }
          if (ce == cudaSuccess) ce = cudaMemsetAsync(w.d_y, 0, y_bytes, w.stream);
          if (ce != cudaSuccess) {
            fail_ce = ce;
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " input H2D/memset failed: " + cudaGetErrorString(ce);
            break;
          }

          auto& plan = gpu_plans[static_cast<size_t>(g)];
          const int scr_cap = std::max(1, w.max_scratch_toks);
          int pair_cur = 0;
          int task_cur = 0;

          for (int di = 0; di < kNumAuxBuckets; ++di) {
            const auto& lst = gj.by_dt[di];
            if (lst.empty()) continue;
            auto& out_b = plan.dt_batches[di];
            const bool is_vtq_dt = is_vtq_dtype(kAuxBucketDtypes[di]);
            int max_nt_dt = 0;
            for (int ai : lst) {
              const auto& d = descs_ptr[ai];
              if (is_vtq_dt && vtq_cublas_min > 0 && d.n_tok >= vtq_cublas_min) {
                const uint8_t* slab = sess.slot_ptr[loff + static_cast<size_t>(d.expert)];
                std::memcpy(w.h_tok_ids_pin + pair_cur, tok_ids_ptr + d.tok_off,
                            static_cast<size_t>(d.n_tok) * sizeof(int32_t));
                std::memcpy(w.h_tok_wts_pin + pair_cur, tok_wts_ptr + d.tok_off,
                            static_cast<size_t>(d.n_tok) * sizeof(float));
                plan.cublas_vtq[di].push_back({slab, pair_cur, d.n_tok});
                pair_cur += d.n_tok;
                continue;
              }
              if (d.n_tok > max_nt_dt) max_nt_dt = d.n_tok;
            }
            const int merge_cap = is_vtq_dt ? 2 : 4;
            auto emit_sub = [&](auto&& pred) {
              AuxSubBatch cur {task_cur, 0, 0, 1};
              for (int ai : lst) {
                const auto& d = descs_ptr[ai];
                if (is_vtq_dt && vtq_cublas_min > 0 && d.n_tok >= vtq_cublas_min) continue;
                if (!pred(d.n_tok)) continue;
                if (cur.cnt > 0 && cur.inter + d.n_tok > scr_cap) {
                  out_b.push_back(cur);
                  cur = {task_cur, 0, 0, 1};
                }
                const uint8_t* slab = sess.slot_ptr[loff + static_cast<size_t>(d.expert)];
                std::memcpy(w.h_tok_ids_pin + pair_cur, tok_ids_ptr + d.tok_off,
                            static_cast<size_t>(d.n_tok) * sizeof(int32_t));
                std::memcpy(w.h_tok_wts_pin + pair_cur, tok_wts_ptr + d.tok_off,
                            static_cast<size_t>(d.n_tok) * sizeof(float));
                w.h_tasks_pin[task_cur++] = {slab, pair_cur, d.n_tok, cur.inter};
                pair_cur += d.n_tok;
                cur.inter += d.n_tok;
                if (d.n_tok > cur.max_m) cur.max_m = d.n_tok;
                ++cur.cnt;
              }
              if (cur.cnt > 0) out_b.push_back(cur);
            };
            if (max_nt_dt >= 2 && max_nt_dt <= merge_cap) {
              emit_sub([](int) { return true; });
            } else if (is_vtq_dt) {
              auto nt_bucket = [](int nt) -> int {
                if (nt <= 1) return 0;
                if (nt <= 8) return 1;
                if (nt <= 16) return 2;
                return 3;
              };
              for (int bk = 0; bk < 4; ++bk) {
                emit_sub([&](int nt) { return nt_bucket(nt) == bk; });
              }
            } else {
              emit_sub([](int nt) { return nt == 1; });
              emit_sub([](int nt) { return nt != 1; });
            }
          }

          if (pair_cur > 0) {
            ce = cudaMemcpyAsync(w.d_tok_ids, w.h_tok_ids_pin, static_cast<size_t>(pair_cur) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, w.stream);
            if (ce == cudaSuccess) {
              ce = cudaMemcpyAsync(w.d_tok_wts, w.h_tok_wts_pin, static_cast<size_t>(pair_cur) * sizeof(float),
                                   cudaMemcpyHostToDevice, w.stream);
            }
          }
          if (ce == cudaSuccess && task_cur > 0) {
            ce = cudaMemcpyAsync(w.d_tasks, w.h_tasks_pin, static_cast<size_t>(task_cur) * sizeof(kern::HotExpertTask),
                                 cudaMemcpyHostToDevice, w.stream);
          }
          if (ce != cudaSuccess) {
            fail_ce = ce;
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " task H2D failed: " + cudaGetErrorString(ce);
            break;
          }
          // Codex R7 P1-2: Compute exact per-GPU VTQ FP16 rotated-activation requirement across ALL scheduled
          // batched + cuBLAS VTQ experts so prequant NEVER allocates or strictly aborts on unused `x_rot_f16`!
          int vtq_max_batched_m = 0;
          int vtq_max_single_nt = 0;
          for (int di = 0; di < kNumAuxBuckets; ++di) {
            if (!is_vtq_dtype(kAuxBucketDtypes[di])) continue;
            for (const auto& sb : plan.dt_batches[di]) {
              if (sb.cnt > 0) vtq_max_batched_m = std::max(vtq_max_batched_m, std::max(1, sb.max_m));
            }
            for (const auto& ci : plan.cublas_vtq[di]) {
              vtq_max_single_nt = std::max(vtq_max_single_nt, ci.n_tok);
            }
          }
          const bool vtq_need_f16 = ds41_vtq_plan_requires_f16_scratch(
              sess.vtq_prefill_f16, rm.M, vtq_max_batched_m, vtq_max_single_nt);

          // P0-1 + Codex R5 P0-2 + Codex R6 P0-2 + Codex R7 P1-1/P1-2: In Pass 1, prequant ONLY VTQ using
          // the negotiated session vtq_prefill_f16 policy, exact vtq_need_f16 predicate, & strict_lossless guard.
          // Non-VTQ formats (MXFP4_BLK32 [0,1,2,3] vs NVFP3_BLK32 [0,2,4,6]) share DevQ8Scratch::x_q8/x_sc
          // with incompatible packing layouts and are prequantized right before their own bucket in Pass 2!
          const int vtq_pf16_ov = sess.vtq_prefill_f16 ? 1 : 0;
          const bool req_strict_p1 = sess.strict_lossless || ((rm.flags & kAuxExecFlagStrictLossless) != 0u);
          bool vtq_prequant_done = false;
          for (int di = 0; di < kNumAuxBuckets && exec_ok; ++di) {
            if (gj.by_dt[di].empty()) continue;
            const DType dt = kAuxBucketDtypes[di];
            if (ds41_remote_aux_pass1_should_prequant(dt) && !vtq_prequant_done) {
              if (!kern::launch_moe_prequant_x_sm70(w.d_x, rm.M, sess.dim, dt, w.stream,
                                                    vtq_pf16_ov, req_strict_p1, vtq_need_f16)) {
                const cudaError_t pre_ce = cudaGetLastError();
                fail_ce = (pre_ce != cudaSuccess) ? pre_ce : cudaErrorMemoryAllocation;
                exec_ok = false;
                exec_err = "GPU " + std::to_string(w.dev) + " VTQ prequant failed: " + cudaGetErrorString(fail_ce);
                break;
              }
              vtq_prequant_done = true;
            }
          }
        }

        // Pass 2: Launch batched + Tensor-Core cuBLAS expert compute + D2H + done_ev across all GPUs in descending load order!
        const int vtq_pf16_ov_p2 = sess.vtq_prefill_f16 ? 1 : 0;
        const bool req_strict_p2 = sess.strict_lossless || ((rm.flags & kAuxExecFlagStrictLossless) != 0u);
        for (int di_ord = 0; exec_ok && di_ord < n_disp; ++di_ord) {
          const int g = dispatch_order[di_ord];
          const auto& gj = gpu_jobs[static_cast<size_t>(g)];
          const auto& plan = gpu_plans[static_cast<size_t>(g)];
          auto& w = sess.gpus[static_cast<size_t>(g)];
          cudaError_t ce = cudaSetDevice(w.dev);
          bool launch_ok = (ce == cudaSuccess);
          for (int di = 0; di < kNumAuxBuckets && launch_ok; ++di) {
            if (gj.by_dt[di].empty()) continue;
            const DType dt = kAuxBucketDtypes[di];
            if (ds41_remote_aux_pass2_should_prequant(dt)) {
              if (!kern::launch_moe_prequant_x_sm70(w.d_x, rm.M, sess.dim, dt, w.stream,
                                                    vtq_pf16_ov_p2, req_strict_p2, /*need_f16_scratch=*/false)) {
                launch_ok = false;
                break;
              }
            }
            for (const auto& sb : plan.dt_batches[di]) {
              if (sb.cnt <= 0) continue;
              if (!kern::launch_moe_experts_batched_sm70(
                      w.d_x, w.d_tok_ids, w.d_tok_wts,
                      w.d_tasks + sb.off, sb.cnt, sb.max_m, dt,
                      w.d_y, w.d_scratch_inter, sess.dim, sess.inter_dim,
                      Config::kSwigluLimit, w.stream, sb.inter, 0,
                      eff_w2_q8 ? 1 : 0, rm.M, vtq_pf16_ov_p2, req_strict_p2)) {
                launch_ok = false;
                break;
              }
            }
            for (const auto& ci : plan.cublas_vtq[di]) {
              if (!kern::launch_moe_expert_prequant_vtq_sm70(
                      w.d_tok_ids + ci.pair_off, w.d_tok_wts + ci.pair_off, ci.n_tok,
                      ci.slab, dt, w.d_y, w.d_scratch_inter,
                      sess.dim, sess.inter_dim, Config::kSwigluLimit, w.stream, rm.M,
                      vtq_cublas_min, vtq_pf16_ov_p2, req_strict_p2)) {
                launch_ok = false;
                break;
              }
            }
          }
          ce = cudaGetLastError();
          if (!launch_ok && ce == cudaSuccess) ce = cudaErrorMemoryAllocation;
          if (ce == cudaSuccess) ce = cudaMemcpyAsync(w.h_y_pin, w.d_y, y_bytes, cudaMemcpyDeviceToHost, w.stream);
          if (ce == cudaSuccess && do_aux_prof && w.prof_end_ev) {
            (void)cudaEventRecord(w.prof_end_ev, w.stream);
          }
          if (ce == cudaSuccess) ce = cudaEventRecord(w.done_ev, w.stream);
          if (ce != cudaSuccess) {
            fail_ce = ce;
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w.dev) + " kernel/scratch/D2H/event failed: " + cudaGetErrorString(ce);
            const cudaError_t sync_ce = cudaStreamSynchronize(w.stream);
            if (sync_ce == cudaSuccess) {
              w.stream_work_pending = false;
              w.preload_dma_pending = false;
              w.preload_ev_recorded = false;
            } else if (ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(sync_ce))) {
              fail_ce = sync_ce;
            }
            break;
          }
          active_gpus[n_active++] = g;
        }

        // Wait & deterministically AVX2-sum partial outputs from all active GPUs.
        // For M <= 16 decode, spin-poll cudaEventQuery (up to 2 ms) to avoid ~15-30 us CUDA driver wake latency.
        const bool fast_decode = (rm.M <= 16);
        auto wait_gpu_ev = [&](WorkerGpuCtx& wg, cudaError_t* out_ce) -> bool {
          cudaError_t ce = cudaSetDevice(wg.dev);
          if (ce != cudaSuccess) {
            if (out_ce) *out_ce = ce;
            return false;
          }
          if (fast_decode) {
            const auto wt0 = std::chrono::steady_clock::now();
            int iter = 0;
            while (true) {
              ce = cudaEventQuery(wg.done_ev);
              if (ce == cudaSuccess) {
                if (out_ce) *out_ce = cudaSuccess;
                return true;
              }
              if (ce != cudaErrorNotReady) {
                if (out_ce) *out_ce = ce;
                return false;
              }
              cpu_pause_hint();
              if ((++iter & 255) == 0) {
                if (std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - wt0)
                        .count() > 2000) {
                  ce = cudaEventSynchronize(wg.done_ev);
                  if (out_ce) *out_ce = ce;
                  return ce == cudaSuccess;
                }
              }
            }
          }
          ce = cudaEventSynchronize(wg.done_ev);
          if (out_ce) *out_ce = ce;
          return ce == cudaSuccess;
        };

        if (!exec_ok) {
          // P1-2 + Codex R2 P1-B + Codex R7 P1-1: Drain ALL GPUs that received preload or Pass-1/Pass-2 async work
          // AND clear recoverable per-thread cudaGetLastError() so subsequent smaller RPCs (e.g. M=1) succeed!
          // If stream drain fails OR any sticky CUDA fault (700/714/715/717/719/...) occurred, poison & close session.
          const bool fatal_session = sess.recover_or_poison_after_error(&fail_ce);
          std::fprintf(stderr, "[ds41-aux-worker] AuxExecReq failed on L%d (cuda_err=%d fatal=%d): %s\n",
                       rm.layer, static_cast<int>(fail_ce), fatal_session ? 1 : 0, exec_err.c_str());
          std::fflush(stderr);
          AuxExecRespMeta err_m {-1, rm.M, 0u, 0u};
          if (!link.send_frame(MsgType::AuxExecResp, &err_m, sizeof(err_m), &rerr) || fatal_session) break;
          continue;
        }

        const float* send_f32_ptr = nullptr;
        double sum_ms = 0.0;
        float gpu_ev_ms[kMaxRemoteAuxGpus] = {};
        if (n_active == 0) {
          sess.tx_y_f32.assign(y_elems, 0.0f);
          send_f32_ptr = sess.tx_y_f32.data();
        } else if (n_active == 1) {
          auto& w0 = sess.gpus[static_cast<size_t>(active_gpus[0])];
          cudaError_t wce = cudaSuccess;
          if (!wait_gpu_ev(w0, &wce)) {
            fail_ce = wce;
            exec_ok = false;
            exec_err = "GPU " + std::to_string(w0.dev) + " event sync failed: " + cudaGetErrorString(wce);
          } else {
            w0.preload_dma_pending = false;
            w0.preload_ev_recorded = false;
            w0.stream_work_pending = false;
            if (do_aux_prof && w0.prof_start_ev && w0.prof_end_ev) {
              (void)cudaEventElapsedTime(&gpu_ev_ms[active_gpus[0]], w0.prof_start_ev, w0.prof_end_ev);
            }
            send_f32_ptr = w0.h_y_pin;
          }
        } else {
          // Wave G + G.2: Sort active GPUs by ascending pair_cnt (tie-break task_cnt) so lighter 16GB V100s
          // are waited & accumulated FIRST while heavier 32GB V100 finishes computing.
          // Accumulate in-place directly into the lightest GPU's pinned `h_y_pin` (zero 40 MiB memcpy!)
          // using multi-threaded AVX2 (`vec_add_f32_avx2_mt`) for large prefill payloads!
          std::sort(active_gpus, active_gpus + n_active, [&](int ga, int gb) {
            const auto& ja = gpu_jobs[static_cast<size_t>(ga)];
            const auto& jb = gpu_jobs[static_cast<size_t>(gb)];
            if (ja.pair_cnt != jb.pair_cnt) return ja.pair_cnt < jb.pair_cnt;
            if (ja.task_cnt != jb.task_cnt) return ja.task_cnt < jb.task_cnt;
            return ga < gb;
          });
          float* acc_ptr = nullptr;
          for (int ai = 0; ai < n_active; ++ai) {
            const int gidx = active_gpus[ai];
            auto& wg = sess.gpus[static_cast<size_t>(gidx)];
            cudaError_t wce = cudaSuccess;
            if (!wait_gpu_ev(wg, &wce)) {
              if (fail_ce == cudaSuccess || ds41_reset_kv_preexisting_err_is_fatal(static_cast<int>(wce))) {
                fail_ce = wce;
              }
              exec_ok = false;
              if (exec_err.empty()) {
                exec_err = "GPU " + std::to_string(wg.dev) + " event sync failed: " + cudaGetErrorString(wce);
              }
              continue;
            }
            wg.preload_dma_pending = false;
            wg.preload_ev_recorded = false;
            wg.stream_work_pending = false;
            if (!exec_ok) continue;
            if (do_aux_prof && wg.prof_start_ev && wg.prof_end_ev) {
              (void)cudaEventElapsedTime(&gpu_ev_ms[gidx], wg.prof_start_ev, wg.prof_end_ev);
            }
            if (ai == 0) {
              acc_ptr = wg.h_y_pin;
            } else {
              const auto ts0 = do_aux_prof ? std::chrono::steady_clock::now() : t_req0;
              vec_add_f32_avx2_mt(acc_ptr, wg.h_y_pin, y_elems);
              if (do_aux_prof) {
                sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
              }
            }
          }
          send_f32_ptr = acc_ptr;
        }
        // P1-2 + Codex R2 P1-B + Codex R8 P1-1: Drain preload H2D DMAs on any INACTIVE GPU (never clearing stream_work_pending!).
        bool sync_fatal = false;
        {
          cudaError_t pce = cudaSuccess;
          if (!sess.drain_all_preload_dmas(&pce)) {
            fail_ce = static_cast<cudaError_t>(
                ds41_merge_most_severe_cuda_err(static_cast<int>(fail_ce), static_cast<int>(pce)));
            exec_ok = false;
            sync_fatal = true;
            if (exec_err.empty()) {
              exec_err = std::string("Inactive GPU preload DMA sync failed: ") + cudaGetErrorString(pce);
            }
          }
        }

        if (!exec_ok) {
          const bool fatal_session = sess.recover_or_poison_after_error(&fail_ce) || sync_fatal;
          if (fatal_session) sess.session_poisoned = true;
          std::fprintf(stderr, "[ds41-aux-worker] AuxExecReq sync failed on L%d (cuda_err=%d fatal=%d): %s\n",
                       rm.layer, static_cast<int>(fail_ce), fatal_session ? 1 : 0, exec_err.c_str());
          std::fflush(stderr);
          AuxExecRespMeta err_m {-1, rm.M, 0u, 0u};
          if (!link.send_frame(MsgType::AuxExecResp, &err_m, sizeof(err_m), &rerr) || fatal_session) break;
          continue;
        }

        // Overflow-proof FP16 return guard (+ VXDS_REMOTE_AUX_FP32=1 override):
        // Transparently return exact FP32 if any element has !isfinite(v) || |v| > 32768.0f!
        const auto t_tx0 = std::chrono::steady_clock::now();
        const int64_t worker_us_i64 = std::chrono::duration_cast<std::chrono::microseconds>(t_tx0 - t_exec_wall0).count();
        const uint32_t worker_us_u32 = static_cast<uint32_t>(std::clamp<int64_t>(worker_us_i64, 0LL, 0xFFFFFFFFLL));
        const bool req_fp16 = ((rm.flags & kAuxExecFlagReturnFp16) != 0u);
        const bool req_strict = sess.strict_lossless || ((rm.flags & kAuxExecFlagStrictLossless) != 0u);
        const bool want_fp16 = req_fp16 && !req_strict && !worker_force_fp32 && fp32_safe_for_fp16(send_f32_ptr, y_elems);
        AuxExecRespMeta resp_m {0, rm.M, want_fp16 ? 1u : 0u, worker_us_u32};
        if (want_fp16) {
          sess.tx_y_f16.resize(y_elems);
          vec_f32_to_f16_avx2(send_f32_ptr, sess.tx_y_f16.data(), y_elems);
          const void* ptrs[2] = {&resp_m, sess.tx_y_f16.data()};
          const uint64_t lens[2] = {sizeof(resp_m), y_elems * sizeof(uint16_t)};
          if (!link.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &rerr)) break;
        } else {
          const void* ptrs[2] = {&resp_m, send_f32_ptr};
          const uint64_t lens[2] = {sizeof(resp_m), y_bytes};
          if (!link.send_frame_iov(MsgType::AuxExecResp, ptrs, lens, 2, &rerr)) break;
        }
        if (do_aux_prof) {
          const auto t_tx1 = std::chrono::steady_clock::now();
          const double tx_ms = std::chrono::duration<double, std::milli>(t_tx1 - t_tx0).count();
          const double tot_ms = std::chrono::duration<double, std::milli>(t_tx1 - t_req0).count();
          if (rm.layer == 0) {
            prof_tot_rx_ms = 0.0;
            for (int g = 0; g < ng; ++g) prof_tot_gpu_ms[g] = 0.0;
            prof_tot_sum_ms = 0.0;
            prof_tot_tx_ms = 0.0;
            prof_tot_wall_ms = 0.0;
            prof_tot_layers = 0;
          }
          prof_tot_rx_ms += rx_ms;
          for (int g = 0; g < ng; ++g) prof_tot_gpu_ms[g] += static_cast<double>(gpu_ev_ms[g]);
          prof_tot_sum_ms += sum_ms;
          prof_tot_tx_ms += tx_ms;
          prof_tot_wall_ms += tot_ms;
          ++prof_tot_layers;

          const bool print_layer =
              (aux_prof_cfg > 1)
                  ? ((sess_execs % static_cast<uint64_t>(aux_prof_cfg)) == 0ULL)
                  : ((rm.M >= 64)
                         ? (rm.layer == 0 || rm.layer == 1 || rm.layer == 10 || rm.layer == 20 ||
                            rm.layer == 30 || rm.layer == sess.n_layers - 1)
                         : ((sess_execs % 40ULL) == 0ULL));
          if (print_layer) {
            std::fprintf(stderr, "[aux-prof] L%02d (M=%d pairs=%d fp16=%d): rx=%.2fms gpu=[",
                         rm.layer, rm.M, rm.total_pairs, want_fp16 ? 1 : 0, rx_ms);
            for (int g = 0; g < ng; ++g) {
              std::fprintf(stderr, "%s%.2f", (g > 0) ? "," : "", static_cast<double>(gpu_ev_ms[g]));
            }
            std::fprintf(stderr, "]ms sum=%.2fms tx=%.2fms | tot=%.2fms\n", sum_ms, tx_ms, tot_ms);
          }
          if (rm.M >= 64 && rm.layer == sess.n_layers - 1 && prof_tot_layers > 0) {
            std::fprintf(stderr, "[aux-prof] TOTAL (%d layers M=%d): rx=%.1fms gpu=[",
                         prof_tot_layers, rm.M, prof_tot_rx_ms);
            for (int g = 0; g < ng; ++g) {
              std::fprintf(stderr, "%s%.1f", (g > 0) ? "," : "", prof_tot_gpu_ms[g]);
            }
            std::fprintf(stderr, "]ms sum=%.1fms tx=%.1fms | wall=%.1fms\n",
                         prof_tot_sum_ms, prof_tot_tx_ms, prof_tot_wall_ms);
            std::fflush(stderr);
          }
        }
        ++sess_execs;
        continue;
      }

      std::fprintf(stderr, "[ds41-aux-worker] Unexpected message type %u; closing session\n", hdr.type);
      break;
    }

    // Codex R8 P1-1: Run clear_vram() FIRST so any sticky fault surfaced during teardown stream drain
    // is captured into `sess.sticky_cuda_fault` before deciding whether the daemon may serve another client!
    sess.clear_vram();
    const bool sticky_fault_seen = sess.sticky_cuda_fault;
    link.close_client();
    if (sticky_fault_seen) {
      if (err) *err = "ds41-aux-worker: unrecoverable sticky CUDA context fault; exiting to prevent reuse";
      std::fprintf(stderr, "[ds41-aux-worker] FATAL: sticky CUDA device fault poisoned context; exiting worker\n");
      std::fflush(stderr);
      link.close();
      return false;
    }
    if (cfg.once) break;
  }

  link.close();
  return true;
}

// =================================================================================================
// Master RemoteAuxClient (persistent low-latency I/O thread!)
// =================================================================================================

struct RemoteAuxClient::Impl {
  QsfpLink link;
  RemoteAuxCaps caps{};
  RemoteAuxStats stats{};
  std::string peer_label;
  DType expert_dtype = DType::VTQ_T3;
  int dim = Config::kDim;
  int inter_dim = Config::kMoeInterDim;
  int max_chunk = 512;
  int loaded_experts = 0;
  bool ready = false;
  bool strict_lossless = false;
  bool allow_w2_q8 = false;
  bool force_fp32 = remote_aux_force_fp32_env();
  bool has_vtq_model = false;
  int vtq_cublas_min_override = -1;
  int vtq_prefill_f16_override = -1;
  RemoteAuxSessionPolicy session_policy{};
  uint64_t policy_gen = 0;
  uint64_t inflight_policy_gen = 0;
  bool inflight_strict_lossless = false;
  bool inflight_req_return_fp16 = false;
  int rpc_timeout_ms = remote_aux_timeout_ms_env();
  bool pending_error = false;
  std::string pending_err_msg;

  // Persistent I/O worker thread state (mirrors CpuDispatchThread's ~1 us spin-wake!)
  std::thread io_thread;
  std::mutex io_join_mu;
  mutable std::mutex mu;
  std::condition_variable cv;
  mutable std::mutex done_mu;
  std::condition_variable done_cv;
  std::atomic<int> sleeping{0};
  std::atomic<bool> stop{false};
  std::atomic<bool> io_thread_exited{true};
  alignas(64) std::atomic<uint64_t> epoch{0};
  alignas(64) std::atomic<uint64_t> done_ep{0};
  uint64_t launched_ep = 0;
  int spin_us = 50000;
  bool inflight = false;

  // FIFO command queue supporting pipelined AuxPreloadX slices followed by AuxExecReq on the single QsfpLink!
  enum class IoCmdKind : uint8_t { PreloadX = 0, Exec = 1 };
  struct IoCmd {
    IoCmdKind kind = IoCmdKind::Exec;
    int layer = 0;
    int row_off = 0;
    int n_rows = 0;
    int M = 0;
    int preloaded_rows = 0;
    bool has_split2 = false;
    const uint16_t* x_fp16 = nullptr;
    // Codex R9 P1-1: Immutable per-command policy snapshot captured under `mu` at enqueue time!
    uint64_t policy_gen = 0;
    bool snap_strict_lossless = false;
    bool snap_force_fp32 = false;
    bool snap_allow_w2_q8 = false;
  };
  std::deque<IoCmd> cmd_q;
  uint64_t preload_enqueued_ep = 0;
  RemoteAuxIoSessionState io_sess{};

  // Per-expert placement & dtype metadata (populated in load_experts for Codex R2 P0-C legacy Q8 split!)
  int loaded_n_layers = 0;
  int loaded_n_experts = 0;
  std::vector<int8_t> loaded_expert_gpu;
  std::vector<DType> loaded_expert_dt;

  // Current Exec request/response buffers owned by client
  bool req_return_fp16 = false;
  std::vector<AuxAssignDesc> tx_descs;
  std::vector<int32_t> tx_tok_ids;
  std::vector<float> tx_tok_wts;
  std::vector<AuxAssignDesc> tx_descs_split2;
  std::vector<int32_t> tx_tok_ids_split2;
  std::vector<float> tx_tok_wts_split2;

  AuxExecRespMeta rx_meta{};
  std::vector<uint8_t> rx_y_buf;
  std::vector<uint8_t> rx_y_buf_split2;

  void start_io_thread() {
    std::lock_guard<std::mutex> jlk(io_join_mu);
    if (io_thread.joinable()) return;
    stop.store(false, std::memory_order_relaxed);
    io_thread_exited.store(false, std::memory_order_release);
    epoch.store(0, std::memory_order_relaxed);
    done_ep.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(mu);
      launched_ep = 0;
      preload_enqueued_ep = 0;
      cmd_q.clear();
      inflight = false;
      pending_error = false;
      pending_err_msg.clear();
    }
    // P1-3: Reset session-scoped I/O error & timing state cleanly on new session start after prior thread joined!
    {
      std::lock_guard<std::mutex> dlk(done_mu);
      io_sess.reset_for_new_session();
    }
    rx_meta = AuxExecRespMeta{};
    if (const char* e = std::getenv("VXDS_CPU_SPIN_MS")) {
      const int ms = std::atoi(e);
      if (ms >= 0 && ms <= 500) spin_us = ms * 1000;
    }
    io_thread = std::thread([this]() { io_loop(); });
  }

  void stop_io_thread(const std::string& cancel_reason = {}) {
    std::lock_guard<std::mutex> jlk(io_join_mu);
    if (!io_thread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (inflight && !cancel_reason.empty()) {
          pending_error = true;
          pending_err_msg = cancel_reason;
        }
        inflight = false;
      }
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        io_thread_exited.store(true, std::memory_order_release);
      }
      done_cv.notify_all();
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      stop.store(true, std::memory_order_release);
      epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    // Interrupt any blocked TCP/RDMA send or recv BEFORE joining io_thread to prevent shutdown deadlock.
    link.interrupt();
    cv.notify_one();
    io_thread.join();
    uint64_t final_ep = 0;
    {
      std::lock_guard<std::mutex> lk(mu);
      final_ep = std::max(launched_ep, preload_enqueued_ep);
      preload_enqueued_ep = 0;
      cmd_q.clear();
      // Codex R13 P1-2: If an Exec RPC was inflight/queued when stop_io_thread() cancelled it (e.g., from
      // flush_preloads() drain timeout), record sticky pending_error BEFORE clearing inflight so a subsequent
      // wait_and_accumulate() NEVER sees `!inflight` and silently returns true with stale output!
      if (inflight && !cancel_reason.empty()) {
        pending_error = true;
        pending_err_msg = cancel_reason;
      }
      inflight = false;
    }
    {
      std::lock_guard<std::mutex> dlk(done_mu);
      io_thread_exited.store(true, std::memory_order_release);
      done_ep.store(final_ep, std::memory_order_release);
    }
    done_cv.notify_all();
  }

  // Codex R10 P1-2 + R11 P1-3/P1-4: Unconditionally wait for queued AuxPreloadX commands to finish in io_loop()
  // (or until io_thread has ACTUALLY EXITED — NEVER waking early on `stop == true` alone before io_thread.join()!),
  // guaranteeing caller `x_fp16` buffers are NEVER read after error return or buffer teardown.
  void wait_preloads_drained(uint64_t explicit_target = 0ULL) {
    uint64_t target = explicit_target;
    if (target == 0ULL) {
      std::lock_guard<std::mutex> lk(mu);
      target = preload_enqueued_ep;
    }
    if (!ds41_remote_aux_needs_preload_drain(
            target, done_ep.load(std::memory_order_acquire), io_thread_exited.load(std::memory_order_acquire))) {
      if (target > 0ULL && explicit_target == 0ULL) {
        std::lock_guard<std::mutex> lk(mu);
        if (preload_enqueued_ep == target) preload_enqueued_ep = 0ULL;
      }
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool safety_timed_out = false;
    int it = 0;
    while (done_ep.load(std::memory_order_acquire) < target &&
           !io_thread_exited.load(std::memory_order_acquire)) {
      cpu_pause_hint();
      if ((++it & 255) == 0) {
        if (std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count() > 2000) {
          std::unique_lock<std::mutex> lk(done_mu);
          auto done_pred = [&]() {
            return done_ep.load(std::memory_order_acquire) >= target ||
                   io_thread_exited.load(std::memory_order_acquire);
          };
          if (rpc_timeout_ms > 0) {
            const auto guard_dl = t0 + std::chrono::milliseconds(static_cast<int64_t>(rpc_timeout_ms) + 2000LL);
            if (!done_cv.wait_until(lk, guard_dl, done_pred)) {
              safety_timed_out = true;
              lk.unlock();
              link.interrupt();
              lk.lock();
              done_cv.wait_for(lk, std::chrono::milliseconds(1000), done_pred);
            }
          } else {
            done_cv.wait(lk, done_pred);
          }
          break;
        }
      }
    }
    if (safety_timed_out) {
      const std::string to_msg = "RemoteAux(" + peer_label + ") preload drain timed out after " +
                                 std::to_string(rpc_timeout_ms) + " ms";
      stop_io_thread(to_msg);
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        io_sess.fail(to_msg);
      }
      std::lock_guard<std::mutex> lk(mu);
      ready = false;
    }
    if (target > 0ULL && explicit_target == 0ULL) {
      std::lock_guard<std::mutex> lk(mu);
      if (preload_enqueued_ep == target) preload_enqueued_ep = 0ULL;
    }
  }

  void io_loop() {
    struct IoExitGuard {
      Impl* self;
      ~IoExitGuard() {
        {
          std::lock_guard<std::mutex> dlk(self->done_mu);
          self->io_thread_exited.store(true, std::memory_order_release);
        }
        self->done_cv.notify_all();
      }
    } exit_guard{this};
    uint64_t completed_ep = 0;
    while (true) {
      uint64_t cur = epoch.load(std::memory_order_acquire);
      if (cur == completed_ep && !stop.load(std::memory_order_acquire)) {
        if (spin_us > 0) {
          const auto t0 = std::chrono::steady_clock::now();
          int it = 0;
          while ((cur = epoch.load(std::memory_order_acquire)) == completed_ep && !stop.load(std::memory_order_acquire)) {
            cpu_pause_hint();
            if ((++it & 255) == 0) {
              if (std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0).count() >= spin_us) {
                break;
              }
            }
          }
        }
        if (cur == completed_ep && !stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu);
          sleeping.fetch_add(1, std::memory_order_seq_cst);
          cv.wait(lk, [&]() {
            return stop.load(std::memory_order_seq_cst) || epoch.load(std::memory_order_seq_cst) != completed_ep;
          });
          sleeping.fetch_sub(1, std::memory_order_seq_cst);
        }
      }
      if (stop.load(std::memory_order_acquire)) return;

      IoCmd cmd {};
      bool have_cmd = false;
      bool cmd_policy_ok = false;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!cmd_q.empty()) {
          cmd = cmd_q.front();
          cmd_q.pop_front();
          have_cmd = true;
          cmd_policy_ok = ds41_remote_aux_cmd_gen_valid(session_policy.is_valid(), policy_gen, cmd.policy_gen);
        }
      }
      if (!have_cmd) continue;

      if (cmd.kind == IoCmdKind::PreloadX) {
        bool cur_io_ok = true;
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          cur_io_ok = io_sess.io_ok;
        }
        if (!cmd_policy_ok) {
          std::lock_guard<std::mutex> dlk(done_mu);
          io_sess.fail("RemoteAux session precision policy invalidated while preload was queued");
        } else if (cur_io_ok) {
          const auto ps0 = std::chrono::steady_clock::now();
          AuxPreloadXMeta pm {cmd.layer, cmd.row_off, cmd.n_rows, cmd.M};
          const uint64_t sb = static_cast<uint64_t>(cmd.n_rows) * static_cast<uint64_t>(dim) * sizeof(uint16_t);
          const void* ptrs[2] = {&pm, cmd.x_fp16};
          const uint64_t lens[2] = {sizeof(pm), sb};
          link.set_io_timeout_ms(rpc_timeout_ms);
          std::string send_err;
          if (!link.send_frame_iov(MsgType::AuxPreloadX, ptrs, lens, 2, &send_err)) {
            std::lock_guard<std::mutex> dlk(done_mu);
            io_sess.fail(send_err);
          } else {
            stats.tx_bytes += sizeof(FrameHeader) + sizeof(pm) + sb;
            const double ps_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - ps0).count();
            std::lock_guard<std::mutex> dlk(done_mu);
            io_sess.pending_preload_send_us += ps_us;
          }
        }
        ++completed_ep;
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          done_ep.store(completed_ep, std::memory_order_release);
        }
        done_cv.notify_all();
        continue;
      }

      // IoCmdKind::Exec
      bool exec_io_ok = true;
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        exec_io_ok = io_sess.io_ok;
      }
      if (!cmd_policy_ok) {
        std::lock_guard<std::mutex> dlk(done_mu);
        io_sess.fail("RemoteAux session precision policy invalidated while exec RPC was queued");
      } else if (exec_io_ok) {
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          io_sess.io_err.clear();
        }
        const int tmo = rpc_timeout_ms;
        const auto rpc_t0 = std::chrono::steady_clock::now();
        auto rem_tmo_ms = [&]() -> int {
          if (tmo < 0) return -1;
          const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - rpc_t0)
                                   .count();
          return static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(tmo) - elapsed));
        };
        auto fail_io_locked = [&](const std::string& msg) {
          std::lock_guard<std::mutex> dlk(done_mu);
          io_sess.fail(msg);
        };
        auto run_exec_rpc = [&](const std::vector<AuxAssignDesc>& descs,
                                const std::vector<int32_t>& tids,
                                const std::vector<float>& twts,
                                bool use_preloaded,
                                bool force_exact_fp32,
                                std::vector<uint8_t>* out_buf,
                                AuxExecRespMeta* out_meta,
                                double* accum_send_us) -> bool {
          AuxExecReqMeta rm {};
          rm.layer = cmd.layer;
          rm.M = cmd.M;
          rm.n_assigns = static_cast<int32_t>(descs.size());
          rm.total_pairs = static_cast<int32_t>(tids.size());
          // Codex R9 P1-1: Use immutable per-command policy snapshot captured under `mu` (zero data race!).
          rm.flags = remote_aux_build_exec_flags(
              cmd.snap_strict_lossless,
              cmd.snap_strict_lossless || cmd.snap_force_fp32 || force_exact_fp32,
              (!cmd.snap_strict_lossless) && cmd.snap_allow_w2_q8,
              cmd.M);
          if (use_preloaded) rm.flags |= kAuxExecFlagUsePreloadedX;

          const uint64_t x_bytes = use_preloaded
                                       ? 0ULL
                                       : (static_cast<uint64_t>(cmd.M) * static_cast<uint64_t>(dim) * sizeof(uint16_t));
          const uint64_t d_bytes = static_cast<uint64_t>(descs.size()) * sizeof(AuxAssignDesc);
          const uint64_t tid_bytes = static_cast<uint64_t>(tids.size()) * sizeof(int32_t);
          const uint64_t tw_bytes = static_cast<uint64_t>(twts.size()) * sizeof(float);
          const void* ptrs[5] = {&rm, cmd.x_fp16, descs.data(), tids.data(), twts.data()};
          const uint64_t lens[5] = {sizeof(rm), x_bytes, d_bytes, tid_bytes, tw_bytes};

          const auto s_t0 = std::chrono::steady_clock::now();
          link.set_io_timeout_ms(rem_tmo_ms());
          std::string rpc_err;
          if (!link.send_frame_iov(MsgType::AuxExecReq, ptrs, lens, 5, &rpc_err)) {
            fail_io_locked(rpc_err);
            return false;
          }
          *accum_send_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s_t0).count();
          stats.tx_bytes += sizeof(FrameHeader) + sizeof(rm) + x_bytes + d_bytes + tid_bytes + tw_bytes;
          FrameHeader hdr {};
          link.set_io_timeout_ms(rem_tmo_ms());
          if (!link.recv_header(&hdr, &rpc_err)) {
            fail_io_locked(rpc_err);
            return false;
          }
          if (static_cast<MsgType>(hdr.type) != MsgType::AuxExecResp || hdr.payload_bytes < sizeof(AuxExecRespMeta)) {
            fail_io_locked("Unexpected response from remote aux worker");
            return false;
          }
          out_buf->resize(static_cast<size_t>(hdr.payload_bytes));
          link.set_io_timeout_ms(rem_tmo_ms());
          if (!link.recv_payload(out_buf->data(), hdr.payload_bytes, &rpc_err)) {
            fail_io_locked(rpc_err);
            return false;
          }
          std::memcpy(out_meta, out_buf->data(), sizeof(AuxExecRespMeta));
          stats.rx_bytes += sizeof(FrameHeader) + hdr.payload_bytes;
          return true;
        };

        const bool use_preloaded = ((caps.cap_flags & kAuxCapPreloadX) != 0u) &&
                                   (!cmd.has_split2) &&
                                   (cmd.preloaded_rows == cmd.M && cmd.M > 0);
        double send_us = 0.0;
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          send_us = io_sess.pending_preload_send_us;
          io_sess.pending_preload_send_us = 0.0;
        }
        if (run_exec_rpc(tx_descs, tx_tok_ids, tx_tok_wts, use_preloaded, cmd.has_split2,
                         &rx_y_buf, &rx_meta, &send_us)) {
          double worker_us = static_cast<double>(rx_meta.reserved0);
          if (cmd.has_split2 && rx_meta.status == 0) {
            AuxExecRespMeta rx_meta2 {};
            if (run_exec_rpc(tx_descs_split2, tx_tok_ids_split2, tx_tok_wts_split2,
                             /*use_preloaded=*/false, /*force_exact_fp32=*/true,
                             &rx_y_buf_split2, &rx_meta2, &send_us)) {
              worker_us += static_cast<double>(rx_meta2.reserved0);
              if (rx_meta2.status != 0) {
                rx_meta.status = rx_meta2.status;
              } else {
                const size_t n_el = static_cast<size_t>(cmd.M) * static_cast<size_t>(dim);
                const size_t exact_b = static_cast<size_t>(ds41_aux_exec_resp_payload_bytes(cmd.M, dim, false));
                const bool f16_1 = ((rx_meta.flags & 1u) != 0u);
                const bool f16_2 = ((rx_meta2.flags & 1u) != 0u);
                if (f16_1 || f16_2 || rx_meta.M != cmd.M || rx_meta2.M != cmd.M ||
                    rx_y_buf.size() != exact_b || rx_y_buf_split2.size() != exact_b) {
                  fail_io_locked("Legacy Q8-split RemoteAux response M/format/size mismatch");
                } else {
                  auto* dst_y = reinterpret_cast<float*>(rx_y_buf.data() + sizeof(AuxExecRespMeta));
                  const auto* src_y = reinterpret_cast<const float*>(rx_y_buf_split2.data() + sizeof(AuxExecRespMeta));
                  vec_add_f32_avx2_mt(dst_y, src_y, n_el);
                }
              }
            }
          }
          std::lock_guard<std::mutex> dlk(done_mu);
          io_sess.last_timing.send_us = send_us;
          io_sess.last_timing.worker_us = worker_us;
        }
      }
      ++completed_ep;
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        done_ep.store(completed_ep, std::memory_order_release);
      }
      done_cv.notify_all();
    }
  }
};

RemoteAuxClient::RemoteAuxClient() : impl_(std::make_unique<Impl>()) {}
RemoteAuxClient::~RemoteAuxClient() { shutdown(); }

void RemoteAuxClient::shutdown() {
  if (!impl_) return;
  impl_->stop_io_thread();
  impl_->link.close();
  impl_->loaded_experts = 0;
  impl_->loaded_n_layers = 0;
  impl_->loaded_n_experts = 0;
  impl_->loaded_expert_gpu.clear();
  impl_->loaded_expert_dt.clear();
  {
    std::lock_guard<std::mutex> dlk(impl_->done_mu);
    impl_->io_sess.reset_for_new_session();
  }
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pending_error = false;
    impl_->pending_err_msg.clear();
    impl_->inflight = false;
    impl_->ready = false;
    ++impl_->policy_gen;
    impl_->session_policy.reset();
  }
  impl_->rx_meta = AuxExecRespMeta{};
  impl_->caps = RemoteAuxCaps{};
  impl_->stats.transport_name = "TCP";
}

void RemoteAuxClient::set_rpc_timeout_ms(int timeout_ms) {
  if (!impl_) return;
  impl_->rpc_timeout_ms = timeout_ms;
  impl_->link.set_io_timeout_ms(timeout_ms);
}

int RemoteAuxClient::rpc_timeout_ms() const {
  return impl_ ? impl_->rpc_timeout_ms : 30000;
}

void RemoteAuxClient::set_strict_lossless(bool strict) {
  if (!impl_) return;
  bool invalidated = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const bool new_allow_w2 = strict ? false : impl_->allow_w2_q8;
    const bool new_force_fp32 = strict || remote_aux_force_fp32_env();
    const bool changed = (impl_->strict_lossless != strict) ||
                         (impl_->allow_w2_q8 != new_allow_w2) ||
                         (impl_->force_fp32 != new_force_fp32);
    impl_->strict_lossless = strict;
    impl_->allow_w2_q8 = new_allow_w2;
    impl_->force_fp32 = new_force_fp32;
    // Codex R10 P1-1: ALWAYS bump policy_gen on field mutation even when !locked (e.g. mid-AuxHello)!
    if (changed) ++impl_->policy_gen;
    // Codex R8 P0-2 + R9 P1-1: Mutating precision policy after HELLO invalidates the live session!
    if (impl_->link.is_connected() && impl_->session_policy.invalidate_if_strict_changed(strict)) {
      if (!changed) ++impl_->policy_gen;
      impl_->ready = false;
      invalidated = true;
    }
  }
  if (invalidated) {
    std::fprintf(stderr, "[ds41] RemoteAux(%s): strict_lossless changed after HELLO — session invalidated (reconnect required)\n",
                 impl_->peer_label.c_str());
    std::fflush(stderr);
  }
}

bool RemoteAuxClient::strict_lossless() const {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->strict_lossless;
}

void RemoteAuxClient::set_allow_w2_q8(bool allow) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lk(impl_->mu);
  const bool new_val = (!impl_->strict_lossless) && allow;
  if (impl_->allow_w2_q8 != new_val) {
    impl_->allow_w2_q8 = new_val;
    ++impl_->policy_gen;
  }
}

bool RemoteAuxClient::allow_w2_q8() const {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->allow_w2_q8;
}

void RemoteAuxClient::set_has_vtq_model(bool has_vtq) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->has_vtq_model != has_vtq) {
    impl_->has_vtq_model = has_vtq;
    ++impl_->policy_gen;
  }
}

void RemoteAuxClient::set_vtq_cublas_min_nt(int min_nt) {
  if (!impl_) return;
  bool invalidated = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    // Codex R11 P1-2: Normalize & clamp BOTH previous and new effective values BEFORE bumping policy_gen!
    const int def_min = kern::vtq_cublas_min_nt();
    const int old_eff = ds41_remote_aux_effective_vtq_min_nt(impl_->vtq_cublas_min_override, def_min);
    const int new_ov = (min_nt < 0) ? -1 : min_nt;
    impl_->vtq_cublas_min_override = new_ov;
    const int new_eff = ds41_remote_aux_effective_vtq_min_nt(impl_->vtq_cublas_min_override, def_min);
    const bool changed = (old_eff != new_eff);
    if (changed) ++impl_->policy_gen;
    if (impl_->link.is_connected() && impl_->session_policy.invalidate_if_vtq_min_changed(new_eff)) {
      if (!changed) ++impl_->policy_gen;
      impl_->ready = false;
      invalidated = true;
    }
  }
  if (invalidated) {
    std::fprintf(stderr, "[ds41] RemoteAux(%s): vtq_cublas_min_nt changed after HELLO — session invalidated (reconnect required)\n",
                 impl_->peer_label.c_str());
    std::fflush(stderr);
  }
}

void RemoteAuxClient::set_vtq_prefill_f16(bool enabled) {
  if (!impl_) return;
  bool invalidated = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    // Codex R11 P1-2: Normalize effective boolean BEFORE bumping policy_gen (idempotent default -> no-op!).
    const bool def_pf16 = kern::vtq_prefill_f16_enabled();
    const bool old_eff = ds41_remote_aux_effective_vtq_prefill_f16(impl_->vtq_prefill_f16_override, def_pf16);
    impl_->vtq_prefill_f16_override = enabled ? 1 : 0;
    const bool new_eff = ds41_remote_aux_effective_vtq_prefill_f16(impl_->vtq_prefill_f16_override, def_pf16);
    const bool changed = (old_eff != new_eff);
    // Codex R10 P1-1: ALWAYS bump policy_gen on effective mutation even while !locked (mid-AuxHello)!
    if (changed) ++impl_->policy_gen;
    // Codex R8 P0-2 + R9 P1-1: Lock negotiated vtq_prefill_f16 onto the connected session — post-connect mutation
    // invalidates the session & bumps policy_gen so queued/in-flight RPCs and load_experts() are cleanly rejected!
    if (impl_->link.is_connected() && impl_->session_policy.invalidate_if_vtq_pf16_changed(new_eff)) {
      if (!changed) ++impl_->policy_gen;
      impl_->ready = false;
      invalidated = true;
    }
  }
  if (invalidated) {
    std::fprintf(stderr, "[ds41] RemoteAux(%s): vtq_prefill_f16 changed after HELLO — session invalidated (reconnect required)\n",
                 impl_->peer_label.c_str());
    std::fflush(stderr);
  }
}

bool RemoteAuxClient::is_connected() const { return impl_ && impl_->link.is_connected(); }
bool RemoteAuxClient::is_ready() const {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->ready;
}
bool RemoteAuxClient::is_rdma() const { return impl_ && impl_->link.is_rdma(); }
bool RemoteAuxClient::supports_preload_x() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapPreloadX) != 0u);
}
bool RemoteAuxClient::supports_safe_mixed_q8() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapSafeMixedQ8) != 0u);
}
bool RemoteAuxClient::supports_mixed_vtq_staging() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapMixedVtqStaging) != 0u);
}
bool RemoteAuxClient::supports_vtq_layer_m_split_k() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapVtqLayerMSplitK) != 0u);
}
bool RemoteAuxClient::supports_vtq_prefill_f16_policy() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapVtqPrefillF16Policy) != 0u);
}
bool RemoteAuxClient::supports_strict_vtq_f16_oom() const {
  return impl_ && ((impl_->caps.cap_flags & kAuxCapStrictVtqF16OOM) != 0u);
}
const char* RemoteAuxClient::transport_name() const { return impl_ ? impl_->link.transport_name() : "TCP"; }
const RemoteAuxCaps& RemoteAuxClient::caps() const { return impl_->caps; }
int RemoteAuxClient::loaded_experts() const { return impl_ ? impl_->loaded_experts : 0; }
const std::string& RemoteAuxClient::peer_label() const { return impl_->peer_label; }
const RemoteAuxStats& RemoteAuxClient::stats() const { return impl_->stats; }

bool RemoteAuxClient::connect_and_probe(const std::string& host, uint16_t port,
                                        DType expert_dtype, int dim, int inter_dim, int max_chunk,
                                        std::string* err) {
  shutdown();
  impl_->peer_label = host + ":" + std::to_string(port);
  impl_->expert_dtype = expert_dtype;
  impl_->dim = dim;
  impl_->inter_dim = inter_dim;
  impl_->max_chunk = max_chunk;

  const int conn_tmo = (impl_->rpc_timeout_ms > 0) ? std::min(15000, impl_->rpc_timeout_ms) : 15000;
  if (!impl_->link.connect_to(host, port, conn_tmo, err)) return false;
  impl_->link.set_io_timeout_ms(impl_->rpc_timeout_ms);

  // Codex R10 P1-1: Snapshot policy_gen and all policy fields atomically under `mu` BEFORE AuxHello!
  uint64_t connect_policy_gen = 0;
  bool snap_strict = false;
  bool snap_has_vtq_model = false;
  int snap_vtq_min_ov = -1;
  int snap_vtq_pf16_ov = -1;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    connect_policy_gen = impl_->policy_gen;
    snap_strict = impl_->strict_lossless;
    snap_has_vtq_model = impl_->has_vtq_model;
    snap_vtq_min_ov = impl_->vtq_cublas_min_override;
    snap_vtq_pf16_ov = impl_->vtq_prefill_f16_override;
  }

  const int eff_vtq_min = ds41_remote_aux_effective_vtq_min_nt(snap_vtq_min_ov, kern::vtq_cublas_min_nt());
  const bool eff_vtq_pf16 = ds41_remote_aux_effective_vtq_prefill_f16(snap_vtq_pf16_ov, kern::vtq_prefill_f16_enabled());
  const uint32_t hello_flags =
      (snap_strict ? kAuxHelloFlagStrictLossless : 0u) |
      kAuxHelloFlagQueryCaps |
      ((snap_has_vtq_model || is_vtq_dtype(expert_dtype)) ? kAuxHelloFlagHasVtqModel : 0u) |
      ds41_aux_hello_encode_vtq_cublas_min(eff_vtq_min) |
      ds41_aux_hello_encode_vtq_prefill_f16(eff_vtq_pf16);
  AuxHelloReq req {kAuxProtocolVer, static_cast<uint32_t>(expert_dtype), dim, inter_dim, max_chunk, hello_flags};
  if (!impl_->link.send_frame(MsgType::AuxHello, &req, sizeof(req), err)) {
    shutdown();
    return false;
  }
  MsgType mt {};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&mt, &payload, err) || mt != MsgType::AuxCapsResp) {
    if (err && err->empty()) *err = "Invalid AuxCapsResp from remote worker " + impl_->peer_label;
    shutdown();
    return false;
  }
  int32_t resp_status = 0;
  if (!ds41_parse_aux_caps_resp(payload.data(), payload.size(), &impl_->caps, &resp_status)) {
    if (err) {
      *err = (payload.size() != sizeof(AuxCapsRespMsg) && payload.size() != sizeof(AuxCapsRespMsgExt))
                 ? ("Invalid AuxCapsResp size from remote worker " + impl_->peer_label)
                 : ("Remote worker " + impl_->peer_label + " reported invalid GPU capabilities (status=" +
                    std::to_string(resp_status) + ")");
    }
    shutdown();
    return false;
  }
  // Codex R4 P0-3 + Codex R5 P0-2: Verify worker echoed BOTH exact vtq_cublas_min_nt AND exact vtq_prefill_f16!
  const int expected_vtq_min_clamped = std::clamp(eff_vtq_min, 0, 65535);
  if (((impl_->caps.cap_flags & kAuxCapVtqLayerMSplitK) != 0u) &&
      impl_->caps.negotiated_vtq_cublas_min != expected_vtq_min_clamped) {
    impl_->caps.cap_flags &= ~kAuxCapVtqLayerMSplitK;
  }
  const int expected_vtq_pf16 = eff_vtq_pf16 ? 1 : 0;
  if (((impl_->caps.cap_flags & kAuxCapVtqPrefillF16Policy) != 0u) &&
      impl_->caps.negotiated_vtq_prefill_f16 != expected_vtq_pf16) {
    impl_->caps.cap_flags &= ~kAuxCapVtqPrefillF16Policy;
  }
  // Codex R8 P0-2 + R9 P1-1 + R10 P1-1: Verify NO setter mutated policy mid-AuxHello before locking session!
  bool policy_mutated_mid_hello = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!ds41_remote_aux_connect_gen_valid(impl_->policy_gen, connect_policy_gen)) {
      impl_->session_policy.stale = true;
      impl_->ready = false;
      policy_mutated_mid_hello = true;
    } else {
      ++impl_->policy_gen;
      impl_->session_policy.lock_on_hello(
          snap_strict, eff_vtq_pf16, expected_vtq_min_clamped, impl_->caps.negotiated_vtq_prefill_f16);
      impl_->force_fp32 = snap_strict || remote_aux_force_fp32_env();
    }
  }
  if (policy_mutated_mid_hello) {
    if (err) {
      *err = "RemoteAux(" + impl_->peer_label + ") precision policy changed during AuxHello handshake; reconnect required";
    }
    shutdown();
    return false;
  }
  if ((impl_->caps.cap_flags & kAuxWorkerCapMask) != kAuxWorkerCapMask) {
    std::fprintf(stderr,
                 "[ds41] RemoteAux(%s): legacy v2 worker detected (preload_x=%d, safe_mixed_q8=%d, mixed_vtq=%d, vtq_splitk=%d, vtq_pf16=%d, strict_f16_oom=%d) — using safe fallback\n",
                 impl_->peer_label.c_str(), supports_preload_x() ? 1 : 0, supports_safe_mixed_q8() ? 1 : 0,
                 supports_mixed_vtq_staging() ? 1 : 0, supports_vtq_layer_m_split_k() ? 1 : 0,
                 supports_vtq_prefill_f16_policy() ? 1 : 0, supports_strict_vtq_f16_oom() ? 1 : 0);
    std::fflush(stderr);
  }
  std::string rdma_detail;
  (void)impl_->link.try_upgrade_rdma(/*is_server=*/false, &rdma_detail);
  impl_->stats.transport_name = impl_->link.transport_name();
  impl_->tx_descs.reserve(384);
  impl_->tx_tok_ids.reserve(16384);
  impl_->tx_tok_wts.reserve(16384);
  const size_t rx_reserve_m = static_cast<size_t>(std::max(max_chunk, 64));
  impl_->rx_y_buf.reserve(sizeof(AuxExecRespMeta) + rx_reserve_m * static_cast<size_t>(dim) * sizeof(float));
  return true;
}

bool RemoteAuxClient::load_experts(const VxdsShard& shard, int l_begin, int l_end,
                                   DType expert_dtype, const std::vector<int8_t>& remote_gpu_of_expert,
                                   std::string* err) {
  if (!is_connected()) {
    if (err) *err = "RemoteAuxClient not connected";
    return false;
  }
  RemoteAuxSessionPolicy load_pol {};
  uint64_t load_policy_gen = 0;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    load_pol = impl_->session_policy;
    load_policy_gen = impl_->policy_gen;
  }
  if (!load_pol.is_valid()) {
    if (err) {
      *err = "RemoteAux(" + impl_->peer_label +
             ") precision policy changed after HELLO; reconnect via connect_and_probe() before load_experts()";
    }
    return false;
  }
  impl_->link.set_io_timeout_ms(impl_->rpc_timeout_ms);
  const int n_layers = l_end - l_begin;
  const int n_experts = Config::kNumRoutedExperts;
  if (remote_gpu_of_expert.size() != static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts)) {
    if (err) *err = "remote_gpu_of_expert size mismatch";
    return false;
  }

  struct SendItem {
    int gpu_idx = 0;
    int layer = 0;
    int expert = 0;
    DType dt = DType::VTQ_T3;
    int kind = 0;  // 0=PackedVxds, 1=VtqCanonical, 2=RawSafetensorsFp4
    const uint8_t* w1 = nullptr;
    const uint8_t* w3 = nullptr;
    const uint8_t* w2 = nullptr;
    const uint8_t* s1 = nullptr;
    const uint8_t* s3 = nullptr;
    const uint8_t* s2 = nullptr;
    size_t slab_bytes = 0;
  };

  AuxLoadBeginMsg lbm {};
  lbm.expert_dtype = static_cast<uint32_t>(expert_dtype);
  lbm.dim = impl_->dim;
  lbm.inter_dim = impl_->inter_dim;
  lbm.n_layers = n_layers;
  lbm.n_experts = n_experts;
  lbm.max_chunk = impl_->max_chunk;

  std::vector<SendItem> items;
  items.reserve(5000);
  const size_t sz_mx4 = ds41_expected_expert_slab_bytes(DType::MXFP4_BLK32, impl_->dim, impl_->inter_dim);

  for (int l = l_begin; l < l_end; ++l) {
    const std::string prefix = "layers." + std::to_string(l) + ".ffn.experts.";
    const size_t loff = static_cast<size_t>(l - l_begin) * static_cast<size_t>(n_experts);
    for (int e = 0; e < n_experts; ++e) {
      const int rg = static_cast<int>(remote_gpu_of_expert[loff + static_cast<size_t>(e)]);
      if (rg < 0) continue;
      if (rg >= impl_->caps.n_gpus) {
        if (err) *err = "Remote GPU index out of range in waterfill";
        return false;
      }
      const std::string base = prefix + std::to_string(e);
      SendItem it {};
      it.gpu_idx = rg;
      it.layer = l - l_begin;
      it.expert = e;
      if (const TensorView* tv_p = shard.find(base + ".packed")) {
        // Codex R5 P0-1: Match local GpuExpertPool loader (`ds41_expert_pool.cu`): `.packed` is valid ONLY
        // for MXFP4_BLK32 / NVFP3_BLK32 with exact expected byte size (canonical VTQ MUST use `.w1/.w3/.w2.weight`).
        if (!ds41_is_valid_packed_expert_dtype(tv_p->dtype)) {
          if (err) {
            *err = "Unsupported .packed expert dtype " + std::string(VxdsShard::dtype_name(tv_p->dtype)) +
                   " for remote aux " + base + " (VTQ experts must be canonical .w1/.w3/.w2.weight tensors)";
          }
          return false;
        }
        const size_t expect_p = ds41_expected_expert_slab_bytes(tv_p->dtype, impl_->dim, impl_->inter_dim);
        if (expect_p == 0 || tv_p->nbytes != expect_p) {
          if (err) {
            *err = "Packed expert byte-size mismatch for remote aux " + base +
                   " (got " + std::to_string(tv_p->nbytes) + ", expected " + std::to_string(expect_p) + ")";
          }
          return false;
        }
        it.kind = 0;
        it.dt = tv_p->dtype;
        it.w1 = tv_p->ptr;
        it.slab_bytes = tv_p->nbytes;
      } else {
        const TensorView* tv_w1 = shard.find(base + ".w1.weight");
        const TensorView* tv_w3 = shard.find(base + ".w3.weight");
        const TensorView* tv_w2 = shard.find(base + ".w2.weight");
        if (!tv_w1 || !tv_w3 || !tv_w2) {
          if (err) *err = "Missing expert tensors for remote aux " + base;
          return false;
        }
        if (is_vtq_dtype(tv_w1->dtype)) {
          if (tv_w3->dtype != tv_w1->dtype || tv_w2->dtype != tv_w1->dtype) {
            if (err) {
              *err = "Mismatched VTQ tier across w1/w2/w3 for remote aux " + base + " (" +
                     VxdsShard::dtype_name(tv_w1->dtype) + "/" +
                     VxdsShard::dtype_name(tv_w2->dtype) + "/" +
                     VxdsShard::dtype_name(tv_w3->dtype) + ")";
            }
            return false;
          }
          const size_t expect_tot = ds41_expected_expert_slab_bytes(tv_w1->dtype, impl_->dim, impl_->inter_dim);
          const size_t sz_one = expect_tot / 3ULL;
          if (expect_tot == 0 || (expect_tot % 3ULL) != 0ULL ||
              tv_w1->nbytes != sz_one || tv_w3->nbytes != sz_one || tv_w2->nbytes != sz_one) {
            if (err) *err = "VTQ expert tensor byte mismatch for remote aux " + base;
            return false;
          }
          it.kind = 1;
          it.dt = tv_w1->dtype;
          it.w1 = tv_w1->ptr;
          it.w3 = tv_w3->ptr;
          it.w2 = tv_w2->ptr;
          it.slab_bytes = expect_tot;
        } else if (tv_w1->dtype == DType::FP4_E2M1_X2) {
          if (tv_w3->dtype != DType::FP4_E2M1_X2 || tv_w2->dtype != DType::FP4_E2M1_X2) {
            if (err) {
              *err = "Mismatched FP4 dtype across w1/w2/w3 for remote aux " + base + " (" +
                     VxdsShard::dtype_name(tv_w1->dtype) + "/" +
                     VxdsShard::dtype_name(tv_w2->dtype) + "/" +
                     VxdsShard::dtype_name(tv_w3->dtype) + ")";
            }
            return false;
          }
          const TensorView* tv_s1 = shard.find(base + ".w1.scale");
          const TensorView* tv_s3 = shard.find(base + ".w3.scale");
          const TensorView* tv_s2 = shard.find(base + ".w2.scale");
          if (!tv_s1 || !tv_s3 || !tv_s2) {
            if (err) *err = "Missing scale tensors for remote aux " + base;
            return false;
          }
          const size_t n_blks_one = (sz_mx4 > 0)
                                        ? (static_cast<size_t>(impl_->inter_dim) * static_cast<size_t>(impl_->dim >> 5))
                                        : 0ULL;
          if (sz_mx4 == 0 || n_blks_one == 0 ||
              tv_w1->nbytes != n_blks_one * 16 || tv_w3->nbytes != n_blks_one * 16 || tv_w2->nbytes != n_blks_one * 16 ||
              tv_s1->nbytes != n_blks_one || tv_s3->nbytes != n_blks_one || tv_s2->nbytes != n_blks_one) {
            if (err) *err = "Raw FP4/UE8M0 expert byte mismatch for remote aux " + base;
            return false;
          }
          it.kind = 2;
          it.dt = DType::MXFP4_BLK32;
          it.w1 = tv_w1->ptr;
          it.w3 = tv_w3->ptr;
          it.w2 = tv_w2->ptr;
          it.s1 = tv_s1->ptr;
          it.s3 = tv_s3->ptr;
          it.s2 = tv_s2->ptr;
          it.slab_bytes = sz_mx4;
        } else {
          if (err) *err = "Unsupported expert dtype for remote aux " + base;
          return false;
        }
      }
      ++lbm.assigned_per_gpu[rg];
      ++lbm.total_assigned;
      const uint64_t sb_al = (static_cast<uint64_t>(it.slab_bytes) + 255ULL) & ~255ULL;
      lbm.arena_bytes_per_gpu[rg] += sb_al;
      if (it.slab_bytes > lbm.max_slab_bytes) lbm.max_slab_bytes = static_cast<uint64_t>(it.slab_bytes);
      items.push_back(it);
    }
  }

  // Codex R4 P0-2 & P0-3: Scan actual assigned experts for VTQ presence, propagate kAuxLoadFlagHasVtq,
  // and fail fast against legacy workers that lack mixed-VTQ canonical->QP staging or layer_M Split-K parity!
  bool any_vtq_assigned = false;
  for (const auto& it : items) {
    if (is_vtq_dtype(it.dt)) {
      any_vtq_assigned = true;
      break;
    }
  }
  if (any_vtq_assigned) {
    lbm.reserved0 = static_cast<int32_t>(static_cast<uint32_t>(lbm.reserved0) | kAuxLoadFlagHasVtq);
    if (!is_vtq_dtype(expert_dtype) && !supports_mixed_vtq_staging()) {
      if (err) {
        *err = "RemoteAux legacy worker lacks kAuxCapMixedVtqStaging and cannot convert canonical VTQ slabs "
               "when session expert_dtype is non-VTQ";
      }
      return false;
    }
    // Codex R8 P0-2: Validate VTQ capability against the IMMUTABLE session policy negotiated in HELLO!
    const bool sess_strict = load_pol.strict_lossless;
    const bool sess_vtq_pf16 = load_pol.vtq_prefill_f16;
    if (sess_strict &&
        (!supports_vtq_layer_m_split_k() || !supports_vtq_prefill_f16_policy() ||
         (sess_vtq_pf16 && !supports_strict_vtq_f16_oom()))) {
      if (err) {
        *err = "RemoteAux strict_lossless forbids loading VTQ experts onto legacy worker lacking "
               "kAuxCapVtqLayerMSplitK | kAuxCapVtqPrefillF16Policy" +
               std::string(sess_vtq_pf16 ? " | kAuxCapStrictVtqF16OOM" : "") +
               " (Split-K4 / vtq_cublas_min_nt / vtq_prefill_f16 / strict FP16 OOM parity)";
      }
      return false;
    }
  }

  // Codex R3 P0-4: In strict_lossless mode against a legacy worker lacking `kAuxCapSafeMixedQ8`,
  // forbid placing BOTH MXFP4_BLK32 and NVFP3_BLK32 onto the same (layer, remote_gpu) — splitting into
  // two RPCs would alter FP32 summation order `(A+B)+C` vs `A+(B+C)`.
  if (load_pol.strict_lossless && !supports_safe_mixed_q8()) {
    std::vector<DType> chk_dt(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts), expert_dtype);
    for (const auto& it : items) {
      chk_dt[static_cast<size_t>(it.layer) * static_cast<size_t>(n_experts) + static_cast<size_t>(it.expert)] = it.dt;
    }
    int bad_l = -1, bad_g = -1;
    if (ds41_remote_aux_has_mixed_q8_conflict(n_layers, n_experts, remote_gpu_of_expert, chk_dt, &bad_l, &bad_g)) {
      if (err) {
        *err = "RemoteAux strict_lossless forbids loading mixed MXFP4_BLK32+NVFP3_BLK32 on legacy worker GPU " +
               std::to_string(bad_g) + " layer " + std::to_string(l_begin + bad_l) +
               " (preserves exact FP32 summation order; upgrade worker or keep conflicting format local)";
      }
      return false;
    }
  }

  // Sort by file offset so NVMe/SSD reads stream 100% sequentially over 40GbE!
  std::sort(items.begin(), items.end(), [](const SendItem& a, const SendItem& b) { return a.w1 < b.w1; });

  if (!impl_->link.send_frame(MsgType::AuxLoadBegin, &lbm, sizeof(lbm), err)) return false;
  MsgType mt {};
  std::vector<uint8_t> ack_pay;
  if (!impl_->link.recv_frame(&mt, &ack_pay, err) || mt != MsgType::AuxLoadBeginAck ||
      ack_pay.size() != sizeof(AuxLoadBeginAckMsg)) {
    if (err && err->empty()) *err = "Invalid AuxLoadBeginAck from remote worker";
    return false;
  }
  AuxLoadBeginAckMsg lba {};
  std::memcpy(&lba, ack_pay.data(), sizeof(lba));
  if (lba.status != 0) {
    if (err) *err = "Remote worker failed to allocate VRAM arenas for " + std::to_string(lbm.total_assigned) + " experts";
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  uint64_t total_wire_bytes = 0;
  std::vector<uint8_t> pack_buf;

  const size_t n_blks_w1 = static_cast<size_t>(impl_->inter_dim) * static_cast<size_t>(impl_->dim >> 5);
  const size_t n_blks_w2 = static_cast<size_t>(impl_->dim) * static_cast<size_t>(impl_->inter_dim >> 5);
  auto prefetch_item = [&](const SendItem& it) {
    if (it.kind == 0) {
      advise_willneed_range(it.w1, it.slab_bytes);
    } else if (it.kind == 1) {
      const size_t sz_one = it.slab_bytes / 3;
      advise_willneed_range(it.w1, sz_one);
      advise_willneed_range(it.w3, sz_one);
      advise_willneed_range(it.w2, sz_one);
    } else {
      advise_willneed_range(it.w1, n_blks_w1 * 16);
      advise_willneed_range(it.w3, n_blks_w1 * 16);
      advise_willneed_range(it.w2, n_blks_w2 * 16);
      advise_willneed_range(it.s1, n_blks_w1);
      advise_willneed_range(it.s3, n_blks_w1);
      advise_willneed_range(it.s2, n_blks_w2);
    }
  };

  // Prefetch next 8 experts via madvise(MADV_WILLNEED) so NVMe reads never stall the 40GbE wire!
  constexpr size_t kPrefetchAhead = 8;
  for (size_t p = 0; p < std::min(kPrefetchAhead, items.size()); ++p) {
    prefetch_item(items[p]);
  }

  for (size_t idx = 0; idx < items.size(); ++idx) {
    if (idx + kPrefetchAhead < items.size()) {
      prefetch_item(items[idx + kPrefetchAhead]);
    }
    const auto& it = items[idx];
    AuxLoadSlabMeta sm {it.gpu_idx, it.layer, it.expert, static_cast<uint32_t>(it.dt), static_cast<uint64_t>(it.slab_bytes)};
    if (it.kind == 0) {
      const void* ptrs[2] = {&sm, it.w1};
      const uint64_t lens[2] = {sizeof(sm), static_cast<uint64_t>(it.slab_bytes)};
      if (!impl_->link.send_frame_iov(MsgType::AuxLoadSlab, ptrs, lens, 2, err)) return false;
    } else if (it.kind == 1) {
      const uint64_t sz_one = static_cast<uint64_t>(it.slab_bytes / 3);
      const void* ptrs[4] = {&sm, it.w1, it.w3, it.w2};
      const uint64_t lens[4] = {sizeof(sm), sz_one, sz_one, sz_one};
      if (!impl_->link.send_frame_iov(MsgType::AuxLoadSlab, ptrs, lens, 4, err)) return false;
    } else {
      pack_buf.resize(it.slab_bytes);
      const size_t sz_w1 = it.slab_bytes / 3;
      pack_raw_fp4_blocks_to_mxfp4_aux(it.w1, it.s1, pack_buf.data(), n_blks_w1);
      pack_raw_fp4_blocks_to_mxfp4_aux(it.w3, it.s3, pack_buf.data() + sz_w1, n_blks_w1);
      pack_raw_fp4_blocks_to_mxfp4_aux(it.w2, it.s2, pack_buf.data() + 2 * sz_w1, n_blks_w2);
      const void* ptrs[2] = {&sm, pack_buf.data()};
      const uint64_t lens[2] = {sizeof(sm), static_cast<uint64_t>(it.slab_bytes)};
      if (!impl_->link.send_frame_iov(MsgType::AuxLoadSlab, ptrs, lens, 2, err)) return false;
    }
    total_wire_bytes += static_cast<uint64_t>(it.slab_bytes);
  }

  if (!impl_->link.send_frame(MsgType::AuxLoadEnd, nullptr, 0, err)) return false;
  if (!impl_->link.recv_frame(&mt, &ack_pay, err) || mt != MsgType::AuxLoadAck ||
      ack_pay.size() != sizeof(AuxLoadAckMsg)) {
    if (err && err->empty()) *err = "Invalid AuxLoadAck from remote worker";
    return false;
  }
  AuxLoadAckMsg ack {};
  std::memcpy(&ack, ack_pay.data(), sizeof(ack));
  if (ack.status != 0 || ack.loaded_experts != lbm.total_assigned) {
    if (err) {
      *err = "Remote worker load mismatch: expected " + std::to_string(lbm.total_assigned) +
             ", got " + std::to_string(ack.loaded_experts);
    }
    return false;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double gbps = (sec > 1e-6) ? (static_cast<double>(total_wire_bytes) * 8.0 / (sec * 1e9)) : 0.0;
  std::fprintf(stderr, "[ds41] Streamed %d experts (%.2f GiB) to RemoteAux(%s, %s) in %.2fs (%.1f Gbps)\n",
               ack.loaded_experts, static_cast<double>(total_wire_bytes) / static_cast<double>(1ULL << 30),
               impl_->peer_label.c_str(), impl_->link.transport_name(), sec, gbps);
  std::fflush(stderr);

  impl_->loaded_n_layers = n_layers;
  impl_->loaded_n_experts = n_experts;
  impl_->loaded_expert_gpu = remote_gpu_of_expert;
  impl_->loaded_expert_dt.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts), expert_dtype);
  for (const auto& it : items) {
    impl_->loaded_expert_dt[static_cast<size_t>(it.layer) * static_cast<size_t>(n_experts) +
                            static_cast<size_t>(it.expert)] = it.dt;
  }
  impl_->loaded_experts = ack.loaded_experts;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!ds41_remote_aux_cmd_gen_valid(impl_->session_policy.is_valid(), impl_->policy_gen, load_policy_gen)) {
      impl_->ready = false;
      if (err) {
        *err = "RemoteAux(" + impl_->peer_label +
               ") precision policy changed during load_experts(); reconnect required";
      }
      return false;
    }
    impl_->ready = true;
  }
  impl_->start_io_thread();
  return true;
}

void RemoteAuxClient::preload_x_slice_async(int layer, int row_off, int n_rows, int total_M,
                                            const uint16_t* x_slice_fp16) {
  if (!impl_ || n_rows <= 0 || total_M <= 0 || !x_slice_fp16) return;
  if (!supports_preload_x()) return;
  if (!impl_->link.is_connected() || impl_->io_thread_exited.load(std::memory_order_acquire)) return;
  Impl::IoCmd cmd {};
  cmd.kind = Impl::IoCmdKind::PreloadX;
  cmd.layer = layer;
  cmd.row_off = row_off;
  cmd.n_rows = n_rows;
  cmd.M = total_M;
  cmd.x_fp16 = x_slice_fp16;
  uint64_t next_ep = 0;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->ready || !impl_->session_policy.is_valid()) return;
    cmd.policy_gen = impl_->policy_gen;
    impl_->cmd_q.push_back(cmd);
    next_ep = impl_->epoch.load(std::memory_order_relaxed) + 1;
    impl_->preload_enqueued_ep = next_ep;
    impl_->epoch.store(next_ep, std::memory_order_seq_cst);
  }
  if (impl_->sleeping.load(std::memory_order_seq_cst) > 0) {
    impl_->cv.notify_one();
  }
}

bool RemoteAuxClient::flush_preloads(std::string* err) {
  if (!impl_) return true;
  uint64_t target = 0;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    target = impl_->preload_enqueued_ep;
  }
  // Codex R11 P1-4: Zero-preload fast no-op return WITHOUT touching `io_sess` while an unrelated
  // Exec RPC may be actively running on io_thread!
  if (target == 0ULL) return true;
  // Codex R10 P1-2 + R11 P1-3: Unconditionally wait until done_ep >= target OR io_thread_exited == true
  // (EVEN IF ready==false or session_policy is stale; NEVER wake early on stop==true before thread exit!).
  // Codex R12 P0-2: Keep `preload_enqueued_ep` intact until `flush_preloads()` drains it OR
  // `wait_and_accumulate()` completes a later FIFO Exec RPC (NEVER clear before preload send finishes!).
  impl_->wait_preloads_drained(target);
  bool has_following_exec = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->preload_enqueued_ep == target) impl_->preload_enqueued_ep = 0ULL;
    has_following_exec = (impl_->launched_ep > target);
  }
  bool ok_snap = true;
  std::string err_snap;
  {
    std::lock_guard<std::mutex> dlk(impl_->done_mu);
    if (!has_following_exec) impl_->io_sess.pending_preload_send_us = 0.0;
    ok_snap = impl_->io_sess.io_ok;
    if (!ok_snap) err_snap = impl_->io_sess.io_err;
  }
  if (!ok_snap) {
    if (err) *err = "RemoteAux(" + impl_->peer_label + ") preload failed: " + err_snap;
    {
      std::lock_guard<std::mutex> lk(impl_->mu);
      impl_->ready = false;
    }
    return false;
  }
  return true;
}

void RemoteAuxClient::dispatch_async(int layer, int M, const uint16_t* x_fp16,
                                     const std::vector<RemoteExpertAssign>& assigns,
                                     int preloaded_rows) {
  if (!impl_) return;
  auto set_dispatch_err = [&](const std::string& msg) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inflight = false;
    impl_->pending_error = true;
    impl_->pending_err_msg = msg;
  };
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pending_error = false;
    impl_->pending_err_msg.clear();
  }
  if (assigns.empty() || M <= 0) {
    impl_->wait_preloads_drained();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inflight = false;
    return;
  }
  bool has_any_tok = false;
  for (const auto& a : assigns) {
    if (a.n_tok() > 0) {
      has_any_tok = true;
      break;
    }
  }
  if (!has_any_tok) {
    impl_->wait_preloads_drained();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inflight = false;
    return;
  }
  bool snap_ready = false;
  RemoteAuxSessionPolicy snap_pol {};
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    snap_ready = impl_->ready;
    snap_pol = impl_->session_policy;
  }
  if (!snap_ready || !impl_->link.is_connected() || impl_->io_thread_exited.load(std::memory_order_acquire) ||
      !snap_pol.is_valid()) {
    impl_->wait_preloads_drained();
    std::string io_err_snap;
    {
      std::lock_guard<std::mutex> dlk(impl_->done_mu);
      io_err_snap = impl_->io_sess.io_err;
    }
    set_dispatch_err(
        !snap_pol.is_valid()
            ? ("RemoteAux(" + impl_->peer_label + ") precision policy changed after HELLO (reconnect required)")
            : (io_err_snap.empty()
                   ? ("RemoteAux(" + impl_->peer_label + ") unavailable (not ready / disconnected)")
                   : ("RemoteAux(" + impl_->peer_label + ") unavailable: " + io_err_snap)));
    return;
  }
  impl_->tx_descs.clear();
  impl_->tx_tok_ids.clear();
  impl_->tx_tok_wts.clear();
  impl_->tx_descs_split2.clear();
  impl_->tx_tok_ids_split2.clear();
  impl_->tx_tok_wts_split2.clear();
  impl_->tx_descs.reserve(assigns.size());

  // Codex R2 P0-C + Codex R3 P0-4: When talking to a legacy worker lacking `kAuxCapSafeMixedQ8`:
  // - In `strict_lossless` mode, mixed MXFP4+NVFP3 on the same remote GPU is forbidden (splitting changes FP32 order).
  // - In non-strict mode, split NVFP3_BLK32 into a second dtype-pure exact-FP32 RPC to prevent Q8 scratch corruption.
  const bool sess_strict = snap_pol.strict_lossless;
  const bool need_q8_split = ds41_remote_aux_needs_legacy_q8_split(
      layer, impl_->loaded_n_experts, assigns, impl_->loaded_expert_gpu,
      impl_->loaded_expert_dt, supports_safe_mixed_q8());
  if (need_q8_split && sess_strict) {
    impl_->wait_preloads_drained();
    set_dispatch_err("RemoteAux(" + impl_->peer_label +
                     "): strict_lossless forbids 2-RPC mixed MXFP4+NVFP3 split on legacy worker");
    return;
  }
  const size_t loff = (layer >= 0 && impl_->loaded_n_experts > 0)
                          ? (static_cast<size_t>(layer) * static_cast<size_t>(impl_->loaded_n_experts))
                          : 0ULL;
  if (sess_strict) {
    for (const auto& a : assigns) {
      if (a.n_tok() <= 0 || a.expert < 0 || a.expert >= impl_->loaded_n_experts) continue;
      if (loff + static_cast<size_t>(a.expert) < impl_->loaded_expert_dt.size() &&
          is_vtq_dtype(impl_->loaded_expert_dt[loff + static_cast<size_t>(a.expert)]) &&
          !ds41_remote_worker_allows_vtq(impl_->expert_dtype, impl_->caps.cap_flags, true,
                                         snap_pol.vtq_prefill_f16)) {
        impl_->wait_preloads_drained();
        set_dispatch_err("RemoteAux(" + impl_->peer_label +
                         "): strict_lossless VTQ dispatch blocked by negotiated session policy/capabilities");
        return;
      }
    }
  }

  int cursor = 0;
  int cursor2 = 0;
  for (const auto& a : assigns) {
    const int nt = a.n_tok();
    if (nt <= 0) continue;
    const int32_t* td = a.tok_data();
    const float* wd = a.wt_data();
    const bool to_split2 = need_q8_split && a.expert >= 0 && a.expert < impl_->loaded_n_experts &&
                           (loff + static_cast<size_t>(a.expert) < impl_->loaded_expert_dt.size()) &&
                           (impl_->loaded_expert_dt[loff + static_cast<size_t>(a.expert)] == DType::NVFP3_BLK32);
    if (to_split2) {
      impl_->tx_descs_split2.push_back({a.expert, cursor2, nt, 0});
      impl_->tx_tok_ids_split2.insert(impl_->tx_tok_ids_split2.end(), td, td + nt);
      impl_->tx_tok_wts_split2.insert(impl_->tx_tok_wts_split2.end(), wd, wd + nt);
      cursor2 += nt;
    } else {
      impl_->tx_descs.push_back({a.expert, cursor, nt, 0});
      impl_->tx_tok_ids.insert(impl_->tx_tok_ids.end(), td, td + nt);
      impl_->tx_tok_wts.insert(impl_->tx_tok_wts.end(), wd, wd + nt);
      cursor += nt;
    }
    impl_->stats.lookups += static_cast<uint64_t>(nt);
  }
  if (impl_->tx_descs.empty() && !impl_->tx_descs_split2.empty()) {
    impl_->tx_descs.swap(impl_->tx_descs_split2);
    impl_->tx_tok_ids.swap(impl_->tx_tok_ids_split2);
    impl_->tx_tok_wts.swap(impl_->tx_tok_wts_split2);
  }
  if (impl_->tx_descs.empty()) {
    impl_->wait_preloads_drained();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inflight = false;
    return;
  }

  const bool has_split2 = !impl_->tx_descs_split2.empty();
  Impl::IoCmd cmd {};
  cmd.kind = Impl::IoCmdKind::Exec;
  cmd.layer = layer;
  cmd.M = M;
  cmd.preloaded_rows = (supports_preload_x() && !has_split2) ? preloaded_rows : 0;
  cmd.has_split2 = has_split2;
  cmd.x_fp16 = x_fp16;
  bool enqueue_rejected = false;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->ready || !impl_->session_policy.is_valid()) {
      impl_->inflight = false;
      impl_->pending_error = true;
      impl_->pending_err_msg = "RemoteAux(" + impl_->peer_label + ") precision policy changed after HELLO (reconnect required)";
      enqueue_rejected = true;
    } else {
      cmd.policy_gen = impl_->policy_gen;
      cmd.snap_strict_lossless = impl_->session_policy.strict_lossless;
      cmd.snap_force_fp32 = impl_->session_policy.strict_lossless || impl_->force_fp32;
      cmd.snap_allow_w2_q8 = (!impl_->session_policy.strict_lossless) && impl_->allow_w2_q8;
      const bool req_f16 = (!has_split2) && remote_aux_should_return_fp16(cmd.snap_strict_lossless, cmd.snap_force_fp32, M);
      impl_->req_return_fp16 = req_f16;
      impl_->inflight_policy_gen = cmd.policy_gen;
      impl_->inflight_strict_lossless = cmd.snap_strict_lossless;
      impl_->inflight_req_return_fp16 = req_f16;
      impl_->inflight = true;
      ++impl_->stats.exec_calls;
      impl_->cmd_q.push_back(cmd);
      const uint64_t next_ep = impl_->epoch.load(std::memory_order_relaxed) + 1;
      impl_->launched_ep = next_ep;
      // Codex R12 P0-2: Do NOT clear `preload_enqueued_ep` here — the preceding FIFO AuxPreloadX
      // may still be reading caller `bufA` in `io_loop()`! It is cleared only after `done_ep >= target`
      // in `flush_preloads()` or `wait_and_accumulate()`.
      impl_->epoch.store(next_ep, std::memory_order_seq_cst);
    }
  }
  if (enqueue_rejected) {
    impl_->wait_preloads_drained();
    return;
  }
  if (impl_->sleeping.load(std::memory_order_seq_cst) > 0) {
    impl_->cv.notify_one();
  }
}

RemoteAuxRpcTiming RemoteAuxClient::last_rpc_timing() const {
  if (!impl_) return RemoteAuxRpcTiming{};
  std::lock_guard<std::mutex> dlk(impl_->done_mu);
  return impl_->io_sess.last_timing;
}

bool RemoteAuxClient::wait_and_accumulate(float* dst_f32, size_t n_elems, bool accumulate, std::string* err) {
  if (!impl_) return true;
  bool has_pending_err = false;
  std::string pending_msg;
  bool was_inflight = false;
  uint64_t target = 0;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->pending_error) {
      has_pending_err = true;
      pending_msg = impl_->pending_err_msg;
      impl_->pending_error = false;
      impl_->pending_err_msg.clear();
    } else {
      was_inflight = impl_->inflight;
      target = impl_->launched_ep;
    }
  }
  if (has_pending_err) {
    impl_->wait_preloads_drained();
    if (err) *err = pending_msg;
    return false;
  }
  if (!was_inflight) {
    impl_->wait_preloads_drained();
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool safety_timed_out = false;
  if (impl_->done_ep.load(std::memory_order_acquire) < target) {
    int it = 0;
    while (impl_->done_ep.load(std::memory_order_acquire) < target &&
           !impl_->io_thread_exited.load(std::memory_order_acquire)) {
      cpu_pause_hint();
      if ((++it & 255) == 0) {
        if (std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count() > 2000) {
          std::unique_lock<std::mutex> lk(impl_->done_mu);
          auto done_pred = [&]() {
            return impl_->done_ep.load(std::memory_order_acquire) >= target ||
                   impl_->io_thread_exited.load(std::memory_order_acquire);
          };
          if (impl_->rpc_timeout_ms > 0) {
            const auto guard_dl = t0 + std::chrono::milliseconds(static_cast<int64_t>(impl_->rpc_timeout_ms) + 2000LL);
            if (!impl_->done_cv.wait_until(lk, guard_dl, done_pred)) {
              safety_timed_out = true;
              lk.unlock();
              impl_->link.interrupt();
              lk.lock();
              impl_->done_cv.wait_for(lk, std::chrono::milliseconds(1000), done_pred);
            }
          } else {
            impl_->done_cv.wait(lk, done_pred);
          }
          break;
        }
      }
    }
  }
  bool cancelled_err = false;
  std::string cancel_msg;
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->inflight = false;
    if (impl_->pending_error) {
      cancelled_err = true;
      cancel_msg = impl_->pending_err_msg;
      impl_->pending_error = false;
      impl_->pending_err_msg.clear();
    }
    // Codex R12 P0-2: All FIFO preloads enqueued prior to `target` (`preload_enqueued_ep <= target`) have now
    // finished sending (or `io_thread` has exited), so clear `preload_enqueued_ep` for subsequent fast no-ops!
    if (!safety_timed_out && impl_->preload_enqueued_ep > 0ULL && impl_->preload_enqueued_ep <= target) {
      impl_->preload_enqueued_ep = 0ULL;
    }
  }
  const double wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  {
    std::lock_guard<std::mutex> dlk(impl_->done_mu);
    impl_->io_sess.last_timing.wait_us = wait_us;
  }
  impl_->stats.total_wait_ms += wait_us * 1e-3;

  auto mark_not_ready = [&]() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->ready = false;
  };
  if (safety_timed_out) {
    // Guarantee io_thread has exited before caller releases `req_x_fp16` (e.g. SuperScratch::h_x_cpu).
    impl_->stop_io_thread();
    if (err) {
      *err = "RemoteAux(" + impl_->peer_label + ") RPC timed out after " +
             std::to_string(impl_->rpc_timeout_ms) + " ms";
    }
    {
      std::lock_guard<std::mutex> dlk(impl_->done_mu);
      impl_->io_sess.fail(err ? *err : "RPC timeout");
    }
    mark_not_ready();
    return false;
  }
  if (cancelled_err) {
    if (err) *err = cancel_msg;
    mark_not_ready();
    return false;
  }
  if (impl_->stop.load(std::memory_order_acquire)) {
    if (err) *err = "RemoteAux(" + impl_->peer_label + ") RPC interrupted during shutdown";
    mark_not_ready();
    return false;
  }
  bool io_ok_snap = true;
  std::string io_err_snap;
  {
    std::lock_guard<std::mutex> dlk(impl_->done_mu);
    io_ok_snap = impl_->io_sess.io_ok;
    if (!io_ok_snap) io_err_snap = impl_->io_sess.io_err;
  }
  if (!io_ok_snap) {
    if (err) *err = "RemoteAux(" + impl_->peer_label + ") RPC failed: " + io_err_snap;
    mark_not_ready();
    impl_->link.interrupt();
    return false;
  }
  // Codex R9 P1-1: Verify session policy & generation were NOT invalidated while this RPC was in flight!
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!ds41_remote_aux_cmd_gen_valid(impl_->session_policy.is_valid(), impl_->policy_gen, impl_->inflight_policy_gen)) {
      if (err) *err = "RemoteAux(" + impl_->peer_label + ") precision policy changed during in-flight RPC; discarding response";
      impl_->ready = false;
      return false;
    }
  }
  if (impl_->rx_meta.status != 0) {
    if (err) *err = "RemoteAux(" + impl_->peer_label + ") returned status " + std::to_string(impl_->rx_meta.status);
    return false;
  }

  const bool is_f16 = ((impl_->rx_meta.flags & 1u) != 0u);
  if (is_f16 && (impl_->inflight_strict_lossless || !impl_->inflight_req_return_fp16)) {
    if (err) *err = "RemoteAux(" + impl_->peer_label + ") returned FP16 payload when exact FP32 was required";
    mark_not_ready();
    return false;
  }
  if (impl_->inflight_req_return_fp16 && !is_f16) {
    ++impl_->stats.fp16_overflow_fallbacks;
  }
  if (impl_->rx_y_buf.size() < sizeof(AuxExecRespMeta)) {
    if (err) *err = "RemoteAux short response header";
    mark_not_ready();
    return false;
  }
  const size_t body_bytes = impl_->rx_y_buf.size() - sizeof(AuxExecRespMeta);
  const uint8_t* body_ptr = impl_->rx_y_buf.data() + sizeof(AuxExecRespMeta);
  if (is_f16) {
    if (body_bytes < n_elems * sizeof(uint16_t)) {
      if (err) *err = "RemoteAux short FP16 response";
      mark_not_ready();
      return false;
    }
    const auto* src = reinterpret_cast<const uint16_t*>(body_ptr);
    if (accumulate) vec_add_f16_to_f32_avx2(dst_f32, src, n_elems);
    else vec_f16_to_f32_avx2(src, dst_f32, n_elems);
  } else {
    if (body_bytes < n_elems * sizeof(float)) {
      if (err) *err = "RemoteAux short FP32 response";
      mark_not_ready();
      return false;
    }
    const auto* src = reinterpret_cast<const float*>(body_ptr);
    if (accumulate) vec_add_f32_avx2_mt(dst_f32, src, n_elems);
    else std::memcpy(dst_f32, src, n_elems * sizeof(float));
  }
  return true;
}

}  // namespace vx::ds41
