#pragma once
// src/gpu/device_ctx.cuh
// Lock-free per-device CUDA execution context and per-device one-time attribute guards.
//
// Eliminates process-global `static bool attr_set` / `static int cached_cc` single-GPU traps
// so heterogeneous multi-GPU processes (mixing different SM architectures, SM counts, or
// shared-memory limits) configure and dispatch every device independently and safely.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace vx::gpu {

inline constexpr int kMaxDeviceContexts = 64;

struct DeviceExecInfo {
  int device = 0;
  int cc_major = 7;
  int cc_minor = 0;
  int cc = 70;
  int sm_count = 28;
  int max_optin_smem = 49152;
  bool can_map_host = false;
  bool integrated = false;
};

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)

// Returns the currently active CUDA device ordinal clamped to [0, kMaxDeviceContexts - 1].
inline int current_device_ordinal() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDeviceContexts) {
    (void)cudaGetLastError();
    return 0;
  }
  return dev;
}

// Optional per-slot virtual CC / route override used by Tier 2 virtual heterogeneous tests
// (`VX_ENABLE_TEST_HOOKS` or explicit synthetic harness). Zero overhead when unused.
struct VirtualDeviceOverride {
  std::atomic<int> cc_override{0};  // 0 = use physical hardware CC; else major*10 + minor (e.g. 70, 75, 86, 120)
  std::atomic<int> sm_override{0};  // 0 = use physical hardware SM count
};

inline VirtualDeviceOverride& virtual_device_override_slot(int dev) {
  static VirtualDeviceOverride slots[kMaxDeviceContexts]{};
  const int idx = (dev >= 0 && dev < kMaxDeviceContexts) ? dev : 0;
  return slots[idx];
}

inline void set_virtual_device_override(int dev, int cc_major_minor, int sm_count = 0) {
  auto& s = virtual_device_override_slot(dev);
  s.cc_override.store(cc_major_minor, std::memory_order_release);
  s.sm_override.store(sm_count, std::memory_order_release);
}

inline void clear_virtual_device_override(int dev) {
  set_virtual_device_override(dev, 0, 0);
}

// Lock-free per-device hardware attribute cache indexed by physical CUDA device ordinal.
inline DeviceExecInfo query_device_exec_info(int dev = -1) {
  if (dev < 0) dev = current_device_ordinal();
  if (dev < 0 || dev >= kMaxDeviceContexts) dev = 0;

  struct CacheEntry {
    std::atomic<bool> ready{false};
    DeviceExecInfo info{};
  };
  static CacheEntry cache[kMaxDeviceContexts]{};
  auto& entry = cache[dev];

  if (!entry.ready.load(std::memory_order_acquire)) {
    DeviceExecInfo d{};
    d.device = dev;
    int maj = 7, minr = 0, sms = 28, optin = 49152, map_host = 0, integ = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
    if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 28;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0) {
      optin = 49152;
    }
    if (cudaDeviceGetAttribute(&map_host, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess) map_host = 0;
    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) != cudaSuccess) integ = 0;
    (void)cudaGetLastError();
    d.cc_major = maj;
    d.cc_minor = minr;
    d.cc = maj * 10 + minr;
    d.sm_count = sms;
    d.max_optin_smem = optin;
    d.can_map_host = (map_host != 0);
    d.integrated = (integ != 0);
    entry.info = d;
    entry.ready.store(true, std::memory_order_release);
  }

  DeviceExecInfo out = entry.info;
  const auto& ov = virtual_device_override_slot(dev);
  const int cc_ov = ov.cc_override.load(std::memory_order_acquire);
  if (cc_ov > 0) {
    out.cc = cc_ov;
    out.cc_major = cc_ov / 10;
    out.cc_minor = cc_ov % 10;
  }
  const int sm_ov = ov.sm_override.load(std::memory_order_acquire);
  if (sm_ov > 0) {
    out.sm_count = sm_ov;
  }
  return out;
}

// Thread-safe, CUDA-Graph-capture-safe per-device one-time guard (64 devices in a single atomic word).
// Replaces single-GPU `static bool attr_set = false;` across all CUDA kernel launchers.
struct PerDeviceOnce {
  std::atomic<uint64_t> mask{0};

  bool is_done(int dev) const {
    if (dev < 0 || dev >= kMaxDeviceContexts) return true;
    return (mask.load(std::memory_order_acquire) & (uint64_t{1} << static_cast<unsigned>(dev))) != 0;
  }

  bool needs_init(int dev, cudaStream_t stream = nullptr) const {
    if (is_done(dev)) return false;
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess ||
          cap_st != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
      }
    }
    return true;
  }

  void mark_done(int dev) {
    if (dev >= 0 && dev < kMaxDeviceContexts) {
      mask.fetch_or(uint64_t{1} << static_cast<unsigned>(dev), std::memory_order_release);
    }
  }
};

// Thread-safe per-device integer cache (e.g. occupancy blocks-per-SM keyed by device ordinal).
struct PerDeviceIntCache {
  std::atomic<int> vals[kMaxDeviceContexts]{};

  int load(int dev) const {
    if (dev < 0 || dev >= kMaxDeviceContexts) return 0;
    return vals[dev].load(std::memory_order_acquire);
  }

  void store(int dev, int v) {
    if (dev >= 0 && dev < kMaxDeviceContexts) {
      vals[dev].store(v, std::memory_order_release);
    }
  }
};

// RAII guard for CUDA Graph stream capture: guarantees `cudaStreamEndCapture` runs and any
// partial graph is destroyed even if an exception unwinds before explicit `end(&graph)`.
struct ScopedStreamCapture {
  cudaStream_t stream = nullptr;
  bool active = false;

  explicit ScopedStreamCapture(
      cudaStream_t s,
      cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal) noexcept
      : stream(s) {
    active = (cudaStreamBeginCapture(stream, mode) == cudaSuccess);
  }

  cudaError_t end(cudaGraph_t* graph) noexcept {
    if (!active) return cudaErrorInvalidValue;
    active = false;
    return cudaStreamEndCapture(stream, graph);
  }

  ~ScopedStreamCapture() {
    if (active) {
      cudaGraph_t abandoned = nullptr;
      (void)cudaStreamEndCapture(stream, &abandoned);
      if (abandoned != nullptr) (void)cudaGraphDestroy(abandoned);
      (void)cudaGetLastError();
    }
  }

  ScopedStreamCapture(const ScopedStreamCapture&) = delete;
  ScopedStreamCapture& operator=(const ScopedStreamCapture&) = delete;
};

#endif  // __CUDACC__ || VX_HAVE_CUDA || AXD_HAVE_CUDA

}  // namespace vx::gpu
