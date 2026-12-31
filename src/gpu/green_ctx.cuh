#pragma once
// SPDX-License-Identifier: MIT
// src/gpu/green_ctx.cuh
// Clean-room zero-`libcuda.so` / zero-`<cuda.h>` CUDA 12.5+ Green Contexts SM partitioning RAII wrapper.
//
// Resolves official NVIDIA CUDA 12.5+ Green Context Driver API entry points (`cuGreenCtxStreamCreate`
// was introduced in CUDA 12.5 / 12050) dynamically at runtime via `cudaGetDriverEntryPointByVersion`
// (with dynamic fallback to `nvcuda.dll` / `libcuda.so.1`), working identically on portable glibc 2.35
// Linux and Windows MSVC without linking `libcuda.so` or `cuda.lib`.
//
// Architecture SM partition guidelines (official NVIDIA CUDA 12.5+ Driver API documentation):
//   - sm_6x (Pascal):          min 1 SM, alignment 1
//   - sm_7x (Volta / Turing):  min 2 SMs, alignment 2
//   - sm_8x (Ampere / Ada):    min 4 SMs, alignment 2
//   - sm_90+ (Hopper / BW):    min 8 SMs, alignment 8
//
// Always fails safe with zero CUDA errors to standard `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`
// whenever `VX_GREEN_CTX=0`, driver < 12.5, SM count is too small, or any Driver API call returns non-zero.
// Zero global static CUDA handles or destructors (strictly compliant with `vx-no-global-cuda-static`).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace vx::gpu {

// =================================================================================================
// 1. Environment Policy & Architecture-Aware SM Partition Planner (Host-Portable, Zero CUDA Req.)
// =================================================================================================

enum class GreenCtxMode : uint8_t {
  Off = 0,
  On = 1,
  Auto = 2,
};

inline GreenCtxMode parse_green_ctx_mode(const char* raw,
                                         GreenCtxMode default_mode = GreenCtxMode::Off) noexcept {
  if (!raw || !*raw) return default_mode;
  std::string s;
  for (const char* p = raw; *p != '\0'; ++p) {
    const unsigned char ch = static_cast<unsigned char>(*p);
    if (!std::isspace(ch)) s.push_back(static_cast<char>(std::tolower(ch)));
  }
  if (s.empty()) return default_mode;
  if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "force") return GreenCtxMode::On;
  if (s == "auto") return GreenCtxMode::Auto;
  if (s == "0" || s == "off" || s == "false" || s == "no") return GreenCtxMode::Off;
  return default_mode;
}

inline std::string read_green_ctx_env(const char* name) {
  if (!name || !*name) return {};
#if defined(_MSC_VER)
  char* buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
  std::string out(buf);
  std::free(buf);
  return out;
#else
  const char* raw = std::getenv(name);
  return raw ? std::string(raw) : std::string{};
#endif
}

inline GreenCtxMode env_green_ctx_mode(GreenCtxMode default_mode = GreenCtxMode::Off) noexcept {
  try {
    const std::string val = read_green_ctx_env("VX_GREEN_CTX");
    return parse_green_ctx_mode(val.empty() ? nullptr : val.c_str(), default_mode);
  } catch (...) {
    return default_mode;
  }
}

inline int parse_green_ctx_aux_sms(const char* raw) noexcept {
  if (!raw || !*raw) return 0;
  char* end = nullptr;
  const long v = std::strtol(raw, &end, 10);
  if (end == raw || v <= 0L) return 0;
  return (v > 1024L) ? 1024 : static_cast<int>(v);
}

inline int env_green_ctx_aux_sms() noexcept {
  try {
    const std::string val = read_green_ctx_env("VX_GREEN_CTX_AUX_SMS");
    return parse_green_ctx_aux_sms(val.empty() ? nullptr : val.c_str());
  } catch (...) {
    return 0;
  }
}

struct GreenCtxSmGranularity {
  int min_sms = 0;
  int align = 0;
  bool supported = false;
};

inline constexpr GreenCtxSmGranularity green_ctx_sm_granularity(int cc_major, int cc_minor) noexcept {
  (void)cc_minor;
  if (cc_major >= 9) return {8, 8, true};  // Hopper sm_90+, Blackwell sm_100/103/120+
  if (cc_major == 8) return {4, 2, true};  // Ampere sm_80/86/87, Ada sm_89
  if (cc_major == 7) return {2, 2, true};  // Volta sm_70, Turing sm_75
  if (cc_major == 6) return {1, 1, true};  // Pascal sm_6x
  return {0, 0, false};
}

struct GreenCtxPlan {
  bool valid = false;
  int total_sms = 0;
  int min_sms = 0;
  int align = 0;
  int aux_sms = 0;
  int compute_sms = 0;
};

inline constexpr int green_ctx_round_up(int v, int align) noexcept {
  if (align <= 1) return v;
  const int rem = v % align;
  return (rem == 0) ? v : (v + align - rem);
}

inline constexpr GreenCtxPlan plan_green_ctx_sm_split(int total_sms, int cc_major, int cc_minor,
                                                      int requested_aux_sms = 0) noexcept {
  GreenCtxPlan p{};
  p.total_sms = total_sms;
  const GreenCtxSmGranularity g = green_ctx_sm_granularity(cc_major, cc_minor);
  if (!g.supported || total_sms < 2 * g.min_sms) return p;

  p.min_sms = g.min_sms;
  p.align = g.align;

  int aux = (requested_aux_sms > 0) ? requested_aux_sms : g.min_sms;
  if (aux < g.min_sms) aux = g.min_sms;
  aux = green_ctx_round_up(aux, g.align);

  const int max_aux_raw = total_sms - g.min_sms;
  const int max_aux = (max_aux_raw / g.align) * g.align;
  if (max_aux < g.min_sms) return p;
  if (aux > max_aux) aux = max_aux;

  const int comp = total_sms - aux;
  if (comp < g.min_sms || aux < g.min_sms) return p;

  p.aux_sms = aux;
  p.compute_sms = comp;
  p.valid = true;
  return p;
}

// =================================================================================================
// 2. Exact CUDA 12.5+ Driver API ABI Mirror (Zero `<cuda.h>` & Zero `libcuda.so` Dependency)
// =================================================================================================

using CuResult = int;
using CuDevice = int;
struct CuGreenCtxOpaque;
using CuGreenCtx = CuGreenCtxOpaque*;
struct CuDevResourceDescOpaque;
using CuDevResourceDesc = CuDevResourceDescOpaque*;

inline constexpr CuResult kCuSuccess = 0;
inline constexpr unsigned int kCuGreenCtxDefaultStream = 0x1u;
inline constexpr unsigned int kCuStreamNonBlocking = 0x1u;
inline constexpr unsigned int kCuDevSmResourceSplitIgnoreCoscheduling = 0x1u;
inline constexpr unsigned int kCuDevSmResourceSplitMaxPotentialCluster = 0x2u;

enum CuDevResourceType : int {
  kCuDevResourceTypeInvalid = 0,
  kCuDevResourceTypeSm = 1,
};

struct CuDevSmResource {
  unsigned int smCount;
};

// Matches CUdevResource_v1 in NVIDIA CUDA 12.4..12.9 <cuda.h>:
//   CUdevResourceType type;               // offset 0  (4 bytes)
//   unsigned char _internal_padding[92];  // offset 4  (92 bytes)
//   union { CUdevSmResource sm; unsigned char _oversize[48]; }; // offset 96 (48 bytes)
struct CuDevResource {
  CuDevResourceType type;
  unsigned char _internal_padding[92];
  union {
    CuDevSmResource sm;
    unsigned char _oversize[48];
  };
};
static_assert(sizeof(CuDevResource) == 144, "CuDevResource must be 144 bytes (CUdevResource_v1 ABI)");
static_assert(offsetof(CuDevResource, sm) == 96, "CuDevResource::sm must reside at byte offset 96 (CUdevResource_v1 ABI)");

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

namespace detail {

#if defined(_WIN32)
#define VX_GREEN_CUDAAPI __stdcall
#else
#define VX_GREEN_CUDAAPI
#endif

using CuInitFn = CuResult(VX_GREEN_CUDAAPI*)(unsigned int flags);
using CuDeviceGetFn = CuResult(VX_GREEN_CUDAAPI*)(CuDevice* device, int ordinal);
using CuDeviceGetDevResourceFn = CuResult(VX_GREEN_CUDAAPI*)(
    CuDevice device, CuDevResource* resource, CuDevResourceType type);
using CuDevSmResourceSplitByCountFn = CuResult(VX_GREEN_CUDAAPI*)(
    CuDevResource* result, unsigned int* nbGroups, const CuDevResource* input,
    CuDevResource* remaining, unsigned int useFlags, unsigned int minCount);
using CuDevResourceGenerateDescFn = CuResult(VX_GREEN_CUDAAPI*)(
    CuDevResourceDesc* phDesc, CuDevResource* resources, unsigned int nbResources);
using CuGreenCtxCreateFn = CuResult(VX_GREEN_CUDAAPI*)(
    CuGreenCtx* phCtx, CuDevResourceDesc desc, CuDevice dev, unsigned int flags);
using CuGreenCtxGetDevResourceFn = CuResult(VX_GREEN_CUDAAPI*)(
    CuGreenCtx hCtx, CuDevResource* resource, CuDevResourceType type);
using CuGreenCtxStreamCreateFn = CuResult(VX_GREEN_CUDAAPI*)(
    cudaStream_t* phStream, CuGreenCtx greenCtx, unsigned int flags, int priority);
using CuGreenCtxDestroyFn = CuResult(VX_GREEN_CUDAAPI*)(CuGreenCtx hCtx);
using CuStreamDestroyFn = CuResult(VX_GREEN_CUDAAPI*)(cudaStream_t hStream);
using CuStreamGetGreenCtxFn = CuResult(VX_GREEN_CUDAAPI*)(cudaStream_t hStream, CuGreenCtx* phCtx);

#undef VX_GREEN_CUDAAPI

struct GreenCtxDriverApi {
  CuInitFn cuInit = nullptr;
  CuDeviceGetFn cuDeviceGet = nullptr;
  CuDeviceGetDevResourceFn cuDeviceGetDevResource = nullptr;
  CuDevSmResourceSplitByCountFn cuDevSmResourceSplitByCount = nullptr;
  CuDevResourceGenerateDescFn cuDevResourceGenerateDesc = nullptr;
  CuGreenCtxCreateFn cuGreenCtxCreate = nullptr;
  CuGreenCtxGetDevResourceFn cuGreenCtxGetDevResource = nullptr;
  CuGreenCtxStreamCreateFn cuGreenCtxStreamCreate = nullptr;
  CuGreenCtxDestroyFn cuGreenCtxDestroy = nullptr;
  CuStreamDestroyFn cuStreamDestroy = nullptr;
  CuStreamGetGreenCtxFn cuStreamGetGreenCtx = nullptr;  // optional verification helper

  bool core_available() const noexcept {
    return cuInit != nullptr &&
           cuDeviceGet != nullptr &&
           cuDeviceGetDevResource != nullptr &&
           cuDevSmResourceSplitByCount != nullptr &&
           cuDevResourceGenerateDesc != nullptr &&
           cuGreenCtxCreate != nullptr &&
           cuGreenCtxGetDevResource != nullptr &&
           cuGreenCtxStreamCreate != nullptr &&
           cuGreenCtxDestroy != nullptr &&
           cuStreamDestroy != nullptr;
  }
};

inline void* open_cuda_driver_lib() noexcept {
#if defined(_WIN32)
  HMODULE h = GetModuleHandleA("nvcuda.dll");
  if (!h) h = LoadLibraryA("nvcuda.dll");
  return reinterpret_cast<void*>(h);
#else
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
  return h;
#endif
}

inline void* dlsym_cuda_driver(void* lib, const char* name) noexcept {
  if (!lib || !name) return nullptr;
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

inline void* lookup_driver_symbol(void*& lazy_lib, const char* api_name,
                                  const char* lib_export_name = nullptr) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
  {
    void* raw = nullptr;
    cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
    // `cuGreenCtxStreamCreate` was introduced in CUDA 12.5 (12050); request 12.5 ABI via runtime shim.
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        api_name, &raw, 12050u, cudaEnableDefault, &st);
    if (err == cudaSuccess && st == cudaDriverEntryPointSuccess && raw != nullptr) {
      return raw;
    }
    (void)cudaGetLastError();
  }
#endif
  if (!lazy_lib) lazy_lib = open_cuda_driver_lib();
  if (!lazy_lib) return nullptr;
  if (lib_export_name) {
    if (void* sym = dlsym_cuda_driver(lazy_lib, lib_export_name)) return sym;
  }
  return dlsym_cuda_driver(lazy_lib, api_name);
}

// Process-wide immutable driver function pointer table resolved once.
// Holds zero CUDA handles and registers zero destructors (device-independent & multi-GPU safe).
inline const GreenCtxDriverApi& green_ctx_api() noexcept {
  static std::once_flag once_flag;
  static GreenCtxDriverApi api{};
  std::call_once(once_flag, []() {
    void* lib = nullptr;
    api.cuInit = reinterpret_cast<CuInitFn>(lookup_driver_symbol(lib, "cuInit"));
    api.cuDeviceGet = reinterpret_cast<CuDeviceGetFn>(lookup_driver_symbol(lib, "cuDeviceGet"));
    api.cuDeviceGetDevResource = reinterpret_cast<CuDeviceGetDevResourceFn>(
        lookup_driver_symbol(lib, "cuDeviceGetDevResource"));
    api.cuDevSmResourceSplitByCount = reinterpret_cast<CuDevSmResourceSplitByCountFn>(
        lookup_driver_symbol(lib, "cuDevSmResourceSplitByCount"));
    api.cuDevResourceGenerateDesc = reinterpret_cast<CuDevResourceGenerateDescFn>(
        lookup_driver_symbol(lib, "cuDevResourceGenerateDesc"));
    api.cuGreenCtxCreate = reinterpret_cast<CuGreenCtxCreateFn>(
        lookup_driver_symbol(lib, "cuGreenCtxCreate"));
    api.cuGreenCtxGetDevResource = reinterpret_cast<CuGreenCtxGetDevResourceFn>(
        lookup_driver_symbol(lib, "cuGreenCtxGetDevResource"));
    api.cuGreenCtxStreamCreate = reinterpret_cast<CuGreenCtxStreamCreateFn>(
        lookup_driver_symbol(lib, "cuGreenCtxStreamCreate"));
    api.cuGreenCtxDestroy = reinterpret_cast<CuGreenCtxDestroyFn>(
        lookup_driver_symbol(lib, "cuGreenCtxDestroy"));
    api.cuStreamDestroy = reinterpret_cast<CuStreamDestroyFn>(
        lookup_driver_symbol(lib, "cuStreamDestroy", "cuStreamDestroy_v2"));
    api.cuStreamGetGreenCtx = reinterpret_cast<CuStreamGetGreenCtxFn>(
        lookup_driver_symbol(lib, "cuStreamGetGreenCtx"));
  });
  return api;
}

}  // namespace detail

inline bool green_ctx_driver_available() noexcept {
  return detail::green_ctx_api().core_available();
}

// =================================================================================================
// 3. RAII Green Context SM Partition Manager (`GreenCtxPartition` / alias `GreenCtxPair`)
// =================================================================================================

class GreenCtxPartition {
 public:
  GreenCtxPartition() = default;
  ~GreenCtxPartition() { destroy(); }

  GreenCtxPartition(const GreenCtxPartition&) = delete;
  GreenCtxPartition& operator=(const GreenCtxPartition&) = delete;

  GreenCtxPartition(GreenCtxPartition&& other) noexcept { move_from(other); }
  GreenCtxPartition& operator=(GreenCtxPartition&& other) noexcept {
    if (this != &other) {
      destroy();
      move_from(other);
    }
    return *this;
  }

  // Initializes a primary compute stream + auxiliary stream on `device_id`.
  // When `mode == GreenCtxMode::On` or `GreenCtxMode::Auto`, partitions the device's SMs into
  // disjoint `(compute_sms, aux_sms)` Green Contexts; on any failure or unsupported driver/GPU,
  // clears CUDA error state and falls back to standard `cudaStreamNonBlocking` streams.
  // Returns true whenever usable streams exist (Green Context or fallback); returns false only if
  // even standard `cudaStreamCreateWithFlags` fails.
  bool init(int device_id,
            GreenCtxMode mode = env_green_ctx_mode(GreenCtxMode::Off),
            int requested_aux_sms = env_green_ctx_aux_sms(),
            bool aux_high_priority = false,
            unsigned int split_flags = 0u) noexcept {
    destroy();

    device_ = device_id;
    fallback_reason_ = "uninitialized";
    last_cu_rc_ = kCuSuccess;

    if (cudaSetDevice(device_id) != cudaSuccess) {
      (void)cudaGetLastError();
      fallback_reason_ = "cudaSetDevice_failed";
      return false;
    }

    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    int driver_ver = 0;
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id);
    (void)cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_id);
    (void)cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device_id);
    (void)cudaDriverGetVersion(&driver_ver);
    (void)cudaGetLastError();
    total_sms_ = sm_count;

    int aux_prio = 0;
    if (aux_high_priority) {
      int least_prio = 0;
      int greatest_prio = 0;
      if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
        aux_prio = greatest_prio;
      } else {
        (void)cudaGetLastError();
      }
    }

    if (mode != GreenCtxMode::Off) {
      if (driver_ver < 12050) {
        fallback_reason_ = "driver_below_12_5";
      } else if (!green_ctx_driver_available()) {
        fallback_reason_ = "driver_symbols_missing";
      } else if (try_init_green_contexts(device_id, cc_major, cc_minor, requested_aux_sms,
                                         aux_prio, split_flags)) {
        fallback_reason_ = "none";
        return true;
      }
    } else {
      fallback_reason_ = "disabled_by_config";
    }

    // Fail-safe fallback: standard non-blocking CUDA runtime streams.
    (void)cudaGetLastError();
    if (cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      compute_stream_ = nullptr;
      return false;
    }
    cudaError_t aux_err = cudaSuccess;
    if (aux_prio != 0) {
      aux_err = cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio);
    } else {
      aux_err = cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking);
    }
    if (aux_err != cudaSuccess) {
      (void)cudaGetLastError();
      (void)cudaStreamDestroy(compute_stream_);
      compute_stream_ = nullptr;
      aux_stream_ = nullptr;
      return false;
    }
    active_ = false;
    compute_sms_ = total_sms_;
    aux_sms_ = 0;
    return true;
  }

  // Creates an additional non-blocking stream attached to the auxiliary Green Context (when active)
  // or a standard `cudaStreamNonBlocking` runtime stream (when inactive).
  // Caller MUST destroy any stream returned here via `destroy_aux_stream()` BEFORE calling `destroy()`.
  bool create_aux_stream(cudaStream_t* out_stream, bool* out_is_green = nullptr,
                         int priority = 0) const noexcept {
    if (!out_stream) return false;
    *out_stream = nullptr;
    if (out_is_green) *out_is_green = false;

    if (active_ && aux_ctx_ != nullptr) {
      const auto& api = detail::green_ctx_api();
      if (api.cuGreenCtxStreamCreate != nullptr) {
        cudaStream_t s = nullptr;
        const CuResult rc = api.cuGreenCtxStreamCreate(&s, aux_ctx_, kCuStreamNonBlocking, priority);
        if (rc == kCuSuccess && s != nullptr) {
          *out_stream = s;
          if (out_is_green) *out_is_green = true;
          return true;
        }
      }
    }

    cudaStream_t s = nullptr;
    const cudaError_t err = (priority != 0)
                                ? cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, priority)
                                : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess || s == nullptr) {
      (void)cudaGetLastError();
      return false;
    }
    *out_stream = s;
    if (out_is_green) *out_is_green = false;
    return true;
  }

  void destroy_aux_stream(cudaStream_t stream, bool is_green) const noexcept {
    if (!stream) return;
    (void)cudaStreamSynchronize(stream);
    if (is_green) {
      const auto& api = detail::green_ctx_api();
      if (api.cuStreamDestroy != nullptr) {
        (void)api.cuStreamDestroy(stream);
        (void)cudaGetLastError();
        return;
      }
    }
    (void)cudaStreamDestroy(stream);
    (void)cudaGetLastError();
  }

  // Explicit teardown (safe to invoke repeatedly; never leaves global static CUDA state).
  void destroy() noexcept {
    if (!compute_stream_ && !aux_stream_ && !compute_ctx_ && !aux_ctx_) {
      active_ = false;
      compute_sms_ = 0;
      aux_sms_ = 0;
      return;
    }

    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (device_ >= 0 && (!have_prev || prev_dev != device_)) {
      (void)cudaSetDevice(device_);
    }

    const auto& api = detail::green_ctx_api();
    if (aux_stream_) {
      (void)cudaStreamSynchronize(aux_stream_);
      if (active_ && api.cuStreamDestroy != nullptr) {
        (void)api.cuStreamDestroy(aux_stream_);
      } else {
        (void)cudaStreamDestroy(aux_stream_);
      }
      aux_stream_ = nullptr;
    }
    if (compute_stream_) {
      (void)cudaStreamSynchronize(compute_stream_);
      if (active_ && api.cuStreamDestroy != nullptr) {
        (void)api.cuStreamDestroy(compute_stream_);
      } else {
        (void)cudaStreamDestroy(compute_stream_);
      }
      compute_stream_ = nullptr;
    }
    if (aux_ctx_) {
      if (api.cuGreenCtxDestroy != nullptr) (void)api.cuGreenCtxDestroy(aux_ctx_);
      aux_ctx_ = nullptr;
    }
    if (compute_ctx_) {
      if (api.cuGreenCtxDestroy != nullptr) (void)api.cuGreenCtxDestroy(compute_ctx_);
      compute_ctx_ = nullptr;
    }

    if (have_prev && prev_dev >= 0 && prev_dev != device_) {
      (void)cudaSetDevice(prev_dev);
    }
    (void)cudaGetLastError();

    active_ = false;
    compute_sms_ = 0;
    aux_sms_ = 0;
  }

  // Diagnostic: queries the driver via `cuStreamGetGreenCtx` to verify stream-to-GreenCtx binding.
  bool verify_stream_bindings() const noexcept {
    if (!active_ || !compute_stream_ || !aux_stream_ || !compute_ctx_ || !aux_ctx_) return false;
    const auto& api = detail::green_ctx_api();
    if (!api.cuStreamGetGreenCtx) return false;
    CuGreenCtx q_comp = nullptr;
    CuGreenCtx q_aux = nullptr;
    if (api.cuStreamGetGreenCtx(compute_stream_, &q_comp) != kCuSuccess) return false;
    if (api.cuStreamGetGreenCtx(aux_stream_, &q_aux) != kCuSuccess) return false;
    return q_comp == compute_ctx_ && q_aux == aux_ctx_ && q_comp != q_aux;
  }

  bool verify_stream_is_aux(cudaStream_t stream) const noexcept {
    if (!active_ || !stream || !aux_ctx_) return false;
    const auto& api = detail::green_ctx_api();
    if (!api.cuStreamGetGreenCtx) return false;
    CuGreenCtx q = nullptr;
    if (api.cuStreamGetGreenCtx(stream, &q) != kCuSuccess) return false;
    return q == aux_ctx_;
  }

  cudaStream_t compute_stream() const noexcept { return compute_stream_; }
  cudaStream_t aux_stream() const noexcept { return aux_stream_; }
  bool active() const noexcept { return active_; }
  bool initialized() const noexcept { return compute_stream_ != nullptr && aux_stream_ != nullptr; }
  int device() const noexcept { return device_; }
  int total_sm_count() const noexcept { return total_sms_; }
  int compute_sm_count() const noexcept { return compute_sms_; }
  int aux_sm_count() const noexcept { return aux_sms_; }
  const char* fallback_reason() const noexcept { return fallback_reason_; }
  CuResult last_driver_rc() const noexcept { return last_cu_rc_; }

 private:
  void move_from(GreenCtxPartition& o) noexcept {
    device_ = o.device_;
    total_sms_ = o.total_sms_;
    compute_sms_ = o.compute_sms_;
    aux_sms_ = o.aux_sms_;
    active_ = o.active_;
    compute_ctx_ = o.compute_ctx_;
    aux_ctx_ = o.aux_ctx_;
    compute_stream_ = o.compute_stream_;
    aux_stream_ = o.aux_stream_;
    fallback_reason_ = o.fallback_reason_;
    last_cu_rc_ = o.last_cu_rc_;

    o.device_ = -1;
    o.total_sms_ = 0;
    o.compute_sms_ = 0;
    o.aux_sms_ = 0;
    o.active_ = false;
    o.compute_ctx_ = nullptr;
    o.aux_ctx_ = nullptr;
    o.compute_stream_ = nullptr;
    o.aux_stream_ = nullptr;
    o.fallback_reason_ = "moved_from";
    o.last_cu_rc_ = kCuSuccess;
  }

  bool try_build_from_resources(const detail::GreenCtxDriverApi& api, CuDevice cu_dev,
                                CuDevResource& comp_res, CuDevResource& aux_res,
                                int aux_prio) noexcept {
    if (comp_res.type != kCuDevResourceTypeSm || aux_res.type != kCuDevResourceTypeSm ||
        comp_res.sm.smCount == 0u || aux_res.sm.smCount == 0u) {
      return false;
    }

    CuDevResourceDesc comp_desc = nullptr;
    CuDevResourceDesc aux_desc = nullptr;
    CuResult rc = api.cuDevResourceGenerateDesc(&comp_desc, &comp_res, 1u);
    if (rc != kCuSuccess || !comp_desc) {
      last_cu_rc_ = rc;
      return false;
    }
    rc = api.cuDevResourceGenerateDesc(&aux_desc, &aux_res, 1u);
    if (rc != kCuSuccess || !aux_desc) {
      last_cu_rc_ = rc;
      return false;
    }

    CuGreenCtx c_ctx = nullptr;
    CuGreenCtx a_ctx = nullptr;
    cudaStream_t c_stream = nullptr;
    cudaStream_t a_stream = nullptr;

    auto cleanup = [&]() noexcept {
      if (a_stream) (void)api.cuStreamDestroy(a_stream);
      if (c_stream) (void)api.cuStreamDestroy(c_stream);
      if (a_ctx) (void)api.cuGreenCtxDestroy(a_ctx);
      if (c_ctx) (void)api.cuGreenCtxDestroy(c_ctx);
    };

    rc = api.cuGreenCtxCreate(&c_ctx, comp_desc, cu_dev, kCuGreenCtxDefaultStream);
    if (rc != kCuSuccess || !c_ctx) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }
    rc = api.cuGreenCtxCreate(&a_ctx, aux_desc, cu_dev, kCuGreenCtxDefaultStream);
    if (rc != kCuSuccess || !a_ctx) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }

    CuDevResource actual_comp{};
    CuDevResource actual_aux{};
    rc = api.cuGreenCtxGetDevResource(c_ctx, &actual_comp, kCuDevResourceTypeSm);
    if (rc != kCuSuccess || actual_comp.type != kCuDevResourceTypeSm || actual_comp.sm.smCount == 0u) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }
    rc = api.cuGreenCtxGetDevResource(a_ctx, &actual_aux, kCuDevResourceTypeSm);
    if (rc != kCuSuccess || actual_aux.type != kCuDevResourceTypeSm || actual_aux.sm.smCount == 0u) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }

    rc = api.cuGreenCtxStreamCreate(&c_stream, c_ctx, kCuStreamNonBlocking, 0);
    if (rc != kCuSuccess || !c_stream) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }
    rc = api.cuGreenCtxStreamCreate(&a_stream, a_ctx, kCuStreamNonBlocking, aux_prio);
    if (rc != kCuSuccess || !a_stream) {
      last_cu_rc_ = rc;
      cleanup();
      return false;
    }

    compute_ctx_ = c_ctx;
    aux_ctx_ = a_ctx;
    compute_stream_ = c_stream;
    aux_stream_ = a_stream;
    compute_sms_ = static_cast<int>(actual_comp.sm.smCount);
    aux_sms_ = static_cast<int>(actual_aux.sm.smCount);
    active_ = true;
    last_cu_rc_ = kCuSuccess;
    return true;
  }

  bool try_init_green_contexts(int device_id, int cc_major, int cc_minor,
                               int requested_aux_sms, int aux_prio,
                               unsigned int split_flags) noexcept {
    const auto& api = detail::green_ctx_api();
    // Ensure primary context is active before cuGreenCtxCreate (recommended by NVIDIA Driver API docs).
    (void)cudaFree(0);
    (void)cudaGetLastError();

    CuResult rc = api.cuInit(0u);
    if (rc != kCuSuccess) {
      last_cu_rc_ = rc;
      fallback_reason_ = "cuInit_failed";
      return false;
    }

    CuDevice cu_dev = 0;
    rc = api.cuDeviceGet(&cu_dev, device_id);
    if (rc != kCuSuccess) {
      last_cu_rc_ = rc;
      fallback_reason_ = "cuDeviceGet_failed";
      return false;
    }

    CuDevResource full_res{};
    rc = api.cuDeviceGetDevResource(cu_dev, &full_res, kCuDevResourceTypeSm);
    if (rc != kCuSuccess || full_res.type != kCuDevResourceTypeSm || full_res.sm.smCount == 0u) {
      last_cu_rc_ = rc;
      fallback_reason_ = "cuDeviceGetDevResource_failed";
      return false;
    }

    const int avail_sms = static_cast<int>(full_res.sm.smCount);
    total_sms_ = avail_sms;
    const GreenCtxPlan plan = plan_green_ctx_sm_split(avail_sms, cc_major, cc_minor, requested_aux_sms);
    if (!plan.valid) {
      fallback_reason_ = "sm_count_too_small_or_unsupported_arch";
      return false;
    }

    // Strategy A (primary when compute_sms is arch-aligned):
    //   Split out `compute_sms` as the guaranteed symmetrical `result[0]` group and assign `remaining` to aux.
    // Strategy B (primary when compute_sms is not arch-aligned, e.g. 132-SM Hopper -> 124+8, or fallback):
    //   Split out `aux_sms` as `result[0]` and assign `remaining` to compute, preserving maximum compute SMs.
    auto try_compute_first = [&](int target_comp_sms) noexcept -> bool {
      if (target_comp_sms < plan.min_sms || target_comp_sms >= avail_sms) return false;
      CuDevResource grp{};
      CuDevResource rem{};
      unsigned int nb = 1u;
      const CuResult s_rc = api.cuDevSmResourceSplitByCount(
          &grp, &nb, &full_res, &rem, split_flags, static_cast<unsigned int>(target_comp_sms));
      if (s_rc != kCuSuccess || nb != 1u) {
        last_cu_rc_ = s_rc;
        return false;
      }
      return try_build_from_resources(api, cu_dev, grp, rem, aux_prio);
    };

    auto try_aux_first = [&](int target_aux_sms) noexcept -> bool {
      if (target_aux_sms < plan.min_sms || target_aux_sms >= avail_sms) return false;
      CuDevResource grp{};
      CuDevResource rem{};
      unsigned int nb = 1u;
      const CuResult s_rc = api.cuDevSmResourceSplitByCount(
          &grp, &nb, &full_res, &rem, split_flags, static_cast<unsigned int>(target_aux_sms));
      if (s_rc != kCuSuccess || nb != 1u) {
        last_cu_rc_ = s_rc;
        return false;
      }
      return try_build_from_resources(api, cu_dev, rem, grp, aux_prio);
    };

    if ((plan.compute_sms % plan.align) == 0) {
      if (try_compute_first(plan.compute_sms)) return true;
      if (try_aux_first(plan.aux_sms)) return true;
    } else {
      if (try_aux_first(plan.aux_sms)) return true;
      const int aligned_comp = (plan.compute_sms / plan.align) * plan.align;
      if (try_compute_first(aligned_comp)) return true;
    }

    fallback_reason_ = "sm_split_or_green_ctx_create_failed";
    return false;
  }

  int device_ = -1;
  int total_sms_ = 0;
  int compute_sms_ = 0;
  int aux_sms_ = 0;
  bool active_ = false;
  CuGreenCtx compute_ctx_ = nullptr;
  CuGreenCtx aux_ctx_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t aux_stream_ = nullptr;
  const char* fallback_reason_ = "uninitialized";
  CuResult last_cu_rc_ = kCuSuccess;
};

using GreenCtxPair = GreenCtxPartition;

#endif  // defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

}  // namespace vx::gpu
