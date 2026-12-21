#pragma once
// Dynamic dlopen("libcublas.so.12") V100 FP16 Tensor-Core dense GEMM helper for TP+EP S4 prefill.
// Included ONLY by tpep_pf_ops.cu and engine_pf_gemm.cu (never by engine.cu -> fast ~30s compiles).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/cublas_loader.h"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"
#include "prefill/tpep_cublas_policy.h"

namespace vx::gpu {

struct TpCublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_16F = 2;
  static constexpr int R_32F = 0;
  static constexpr int COMPUTE_32F = 68;           // CUBLAS_COMPUTE_32F
  static constexpr int COMPUTE_32F_FAST_TF32 = 77; // CUBLAS_COMPUTE_32F_FAST_TF32
  static constexpr int GEMM_DEFAULT = -1;          // CUBLAS_GEMM_DEFAULT
  static constexpr int GEMM_DEFAULT_TC = 99;       // CUBLAS_GEMM_DEFAULT_TENSOR_OP
  static constexpr int MATH_TC = 1;                // CUBLAS_TENSOR_OP_MATH

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  Status (*gemm_batched_ex_fn)(Handle, int, int, int, int, int, const void*,
                               const void* const*, int, int,
                               const void* const*, int, int,
                               const void*, void* const*, int, int,
                               int, int, int) = nullptr;
  Status (*gemm_grouped_batched_ex_fn)(Handle, const int*, const int*, const int*, const int*, const int*,
                                       const void*, const void* const*, int, const int*,
                                       const void* const*, int, const int*,
                                       const void*, void* const*, int, const int*,
                                       int, const int*, int) = nullptr;
  std::mutex load_mu;
  std::atomic<int> state{0};  // 0 = uninit, 1 = ok, -1 = failed

  bool load() {
    int st = state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    std::lock_guard<std::mutex> lk(load_mu);
    st = state.load(std::memory_order_relaxed);
    if (st != 0) return st > 0;
    lib = dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) {
#if defined(_WIN32)
      std::fprintf(stderr, "vx: note: cublas64_12/13.dll not found; using built-in CUDA Tensor Core prefill kernels (install CUDA Toolkit or set VX_CUBLAS_LIB for faster TP+EP prefill)\n");
#else
      std::fprintf(stderr, "vx: note: libcublas.so.12/13 not found; using built-in CUDA Tensor Core prefill kernels (install CUDA runtime libcublas or set VX_CUBLAS_LIB=/path/to/libcublas.so.12 for faster TP+EP prefill)\n");
#endif
      state.store(-1, std::memory_order_release);
      return false;
    }
    auto sym = [&](const char* name) -> void* { return dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    gemm_batched_ex_fn = reinterpret_cast<decltype(gemm_batched_ex_fn)>(sym("cublasGemmBatchedEx"));
    gemm_grouped_batched_ex_fn = reinterpret_cast<decltype(gemm_grouped_batched_ex_fn)>(sym("cublasGemmGroupedBatchedEx"));
    const bool ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    if (!ok) {
      dlclose_cublas(lib);
      lib = nullptr;
      create_fn = nullptr;
      destroy_fn = nullptr;
      set_stream_fn = nullptr;
      set_math_fn = nullptr;
      set_ws_fn = nullptr;
      gemm_ex_fn = nullptr;
      gemm_batched_ex_fn = nullptr;
      gemm_grouped_batched_ex_fn = nullptr;
    }
    state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
  }
};

struct TpCublasWCacheKey {
  const void* w = nullptr;
  int64_t row_bytes = 0;
  int M = 0;
  int K = 0;
  int tag = 0;
  bool operator==(const TpCublasWCacheKey& o) const noexcept {
    return w == o.w && row_bytes == o.row_bytes && M == o.M && K == o.K && tag == o.tag;
  }
};

struct TpCublasWCacheHash {
  size_t operator()(const TpCublasWCacheKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.w)) >> 4;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.M)) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.K)) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.tag)) * 0x94d049bb133111ebULL;
    return static_cast<size_t>(h);
  }
};

struct TpCublasDev {
  static constexpr int kMaxGemmStreams = 4;
  std::mutex init_mu;
  std::mutex op_mu;
  std::atomic<bool> init_done{false};
  bool usable = false;
  void* handle = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  cudaStream_t ws_stream = nullptr;
  bool ws_bound = false;
  // Shared multi-stream concurrent cuBLAS lanes (slot 0 = caller stream s + handle; slots 1..3 = aux lanes).
  cudaStream_t gemm_st[kMaxGemmStreams] = {};
  TpCublasApi::Handle gemm_h[kMaxGemmStreams] = {};
  cudaEvent_t gemm_ev[kMaxGemmStreams] = {};
  cudaEvent_t ev_gemm_start = nullptr;
  void* gemm_ws = nullptr;
  int n_gemm_streams = 1;
  bool gemm_init_done = false;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;  // elements of __half
  __half* x_hi = nullptr;
  __half* x_lo = nullptr;
  size_t x_cap = 0;  // elements of __half
  size_t xlo_cap = 0;
  // Idle-VRAM FP16 dequantized dense/HC weight cache backed by 256 MiB contiguous slabs (only populated when >4 GiB VRAM remains free; cleared on close)
  std::unordered_map<TpCublasWCacheKey, std::pair<__half*, size_t>, TpCublasWCacheHash> w_cache;
  std::vector<std::pair<uint8_t*, size_t>> w_slabs;
  uint8_t* w_slab_cur = nullptr;
  size_t w_slab_rem = 0;
  size_t w_cache_bytes = 0;
  cudaStream_t w_cache_stream = nullptr;
  cudaEvent_t w_cache_ev = nullptr;
  bool w_cache_ev_valid = false;
  // Single-stream X conversion cache (invalidated on any barrier / plan / tile / shape / ptr change)
  const float* last_raw_x = nullptr;
  __half* x_hi_ext = nullptr;  // optional external FP16 X pointer (e.g. normed_f16) avoiding duplicate x_hi buffer writes
  int64_t last_ldx = 0;
  int last_K = 0;
  int last_n = 0;
  bool last_hilo = false;
  cudaStream_t last_stream = nullptr;
};

struct PfTpEpPrewarmParams;

// Exported from tpep_pf_ops.cu (single shared instance across both TUs)
TpCublasApi& pf_tpep_cublas_api();
TpCublasDev& pf_tpep_cublas_dev(int dev);
bool pf_tpep_cublas_api_ok();
bool pf_tpep_cublas_enabled(bool hilo);
void pf_tpep_cublas_invalidate_x(int dev);
void pf_tpep_cublas_mark_tpep_active(int dev);
void pf_tpep_cublas_set_active(int dev, bool active);
bool pf_tpep_cublas_is_tpep_active(int dev);
void pf_tpep_clear_moe_ntiles(int dev);
void pf_tpep_shared_device_enter(int dev);
void pf_tpep_shared_device_leave(int dev);
void pf_tpep_live_prefiller_enter(int dev);
void pf_tpep_live_prefiller_leave(int dev);
bool pf_tpep_device_shared(int dev);
void pf_tpep_cublas_prewarm(const PfTpEpPrewarmParams& params);
bool pf_tpep_cublas_bind_stream_locked(TpCublasDev& D, cudaStream_t s);
bool pf_tpep_cublas_ensure_ready(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s);
bool pf_tpep_cublas_ensure_ready_locked(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s);
void pf_tpep_cublas_prepare_x_and_gemm(TpCublasDev& D, const kern::PfGemmArgs& a, const __half* w_f16,
                                       bool hilo, cudaStream_t s, float alpha = 1.0f, bool out_f16 = false);
void pf_tpep_cublas_prepare_x_and_gemm_locked(TpCublasDev& D, const kern::PfGemmArgs& a, const __half* w_f16,
                                              bool hilo, cudaStream_t s, float alpha = 1.0f, bool out_f16 = false);
bool pf_tpep_cublas_try_f32_dense(const kern::PfGemmArgs& a, cudaStream_t s);
__half* pf_tpep_cublas_lookup_wcache_locked(int dev, TpCublasDev& D, const void* w, int64_t row_bytes,
                                            int M, int K, int tag, cudaStream_t s, bool& out_hit, size_t& out_aligned);
void pf_tpep_cublas_commit_wcache_locked(TpCublasDev& D, const void* w, int64_t row_bytes,
                                         int M, int K, int tag, __half* buf, size_t w_aligned, cudaStream_t s);
void pf_tpep_cublas_clear_wcache(int dev, cudaStream_t dying_stream);

}  // namespace vx::gpu
