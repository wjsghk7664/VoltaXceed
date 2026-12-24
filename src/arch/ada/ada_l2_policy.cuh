#pragma once
// src/arch/ada/ada_l2_policy.cuh
// Per-device dynamic CUDA telemetry probe, 1-shot micro-benchmark for FP8 f32-vs-f16 accumulate rate,
// and CUDA-Graph-safe / WDDM-safe L2 Persistence RAII Guard for Ada Lovelace (sm_89+).
//
// Strictly heterogeneous multi-GPU safe: uses per-device `[64]` atomic caches & `vx::gpu::PerDeviceOnce`
// (zero single-GPU mutable global statics).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "arch/ada/ada_policy.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace vx::arch::ada {

#if defined(__CUDACC__)

// Lightweight 4-warp (128-thread, saturates all 4 SM sub-partitions) micro-probe measuring actual FP8
// `f32`-acc vs `f16`-acc throughput ratio on the live GPU (takes < 30 us, runs at most once per device
// outside CUDA Graph capture). Avoids any card-name hardcoding: automatically distinguishes GeForce Ada
// (ratio ~2.0 -> use f16-acc) from datacenter Ada L40S (ratio ~1.0 -> full-rate f32-acc).
static __global__ void k_probe_fp8_mma_rate_sm89(uint64_t* __restrict__ out_cycles, int* __restrict__ out_has_fp8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const int tid = static_cast<int>(threadIdx.x);
  const uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
  const uint32_t b0 = 0x38383838u, b1 = 0x38383838u;

  // Warmup + measure 64 iterations x 4 independent f16-acc FP8 MMAs across all 4 SM sub-partitions.
  uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
  uint32_t h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
  vx::gpu::mma_m16n8k32_f16_e4m3(h0, h1, a0, a1, a2, a3, b0, b1);
  vx::gpu::mma_m16n8k32_f16_e4m3(h2, h3, a0, a1, a2, a3, b0, b1);
  __syncthreads();
  const uint64_t t0 = clock64();
#pragma unroll 1
  for (int i = 0; i < 64; ++i) {
    vx::gpu::mma_m16n8k32_f16_e4m3(h0, h1, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f16_e4m3(h2, h3, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f16_e4m3(h4, h5, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f16_e4m3(h6, h7, a0, a1, a2, a3, b0, b1);
  }
  __syncthreads();
  const uint64_t t1 = clock64();

  // Warmup + measure 64 iterations x 4 independent f32-acc FP8 MMAs across all 4 SM sub-partitions.
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
  float f8 = 0.0f, f9 = 0.0f, f10 = 0.0f, f11 = 0.0f;
  float f12 = 0.0f, f13 = 0.0f, f14 = 0.0f, f15 = 0.0f;
  vx::gpu::mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
  vx::gpu::mma_m16n8k32_f32_e4m3(f4, f5, f6, f7, a0, a1, a2, a3, b0, b1);
  __syncthreads();
  const uint64_t t2 = clock64();
#pragma unroll 1
  for (int i = 0; i < 64; ++i) {
    vx::gpu::mma_m16n8k32_f32_e4m3(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f32_e4m3(f4, f5, f6, f7, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f32_e4m3(f8, f9, f10, f11, a0, a1, a2, a3, b0, b1);
    vx::gpu::mma_m16n8k32_f32_e4m3(f12, f13, f14, f15, a0, a1, a2, a3, b0, b1);
  }
  __syncthreads();
  const uint64_t t3 = clock64();

  if (tid == 0) {
    // Sink accumulators so ptxas never DCEs the timed MMA loops.
    const uint64_t sink =
        static_cast<uint64_t>((h0 ^ h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7) == 0xFFFFFFFFu) +
        static_cast<uint64_t>((f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 +
                               f8 + f9 + f10 + f11 + f12 + f13 + f14 + f15) < -1e30f);
    out_cycles[0] = (t1 - t0) + sink;
    out_cycles[1] = (t3 - t2) + sink;
    *out_has_fp8 = 1;
  }
#else
  if (threadIdx.x == 0) {
    out_cycles[0] = 0;
    out_cycles[1] = 0;
    *out_has_fp8 = 0;
  }
#endif
}

inline AdaDeviceTelemetry query_ada_telemetry(int dev = -1, cudaStream_t stream = nullptr) {
  if (dev < 0) dev = vx::gpu::current_device_ordinal();
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts) dev = 0;

  struct TelemetrySlot {
    std::mutex mu;
    std::atomic<bool> ready{false};
    std::atomic<bool> fp8_probed{false};
    AdaDeviceTelemetry tel{};
  };
  static TelemetrySlot slots[vx::gpu::kMaxDeviceContexts]{};
  auto& slot = slots[dev];

  if (!slot.ready.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(slot.mu);
    if (!slot.ready.load(std::memory_order_relaxed)) {
      AdaDeviceTelemetry t{};
      t.device = dev;
      const auto base = vx::gpu::query_device_exec_info(dev);
      t.cc_major = base.cc_major;
      t.cc_minor = base.cc_minor;
      t.sm_count = base.sm_count;
      t.optin_smem_bytes = base.max_optin_smem;

      int l2 = 0, max_persist = 0, clk = 0, mclk = 0, bus = 0, tcc = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
        t.l2_bytes = static_cast<size_t>(l2);
      }
      if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess && max_persist > 0) {
        t.max_persisting_l2_bytes = static_cast<size_t>(max_persist);
      }
      if (cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev) == cudaSuccess && clk > 0) {
        t.sm_clock_khz = clk;
      }
      if (cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev) == cudaSuccess && mclk > 0) {
        t.mem_clock_khz = mclk;
      }
      if (cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess && bus > 0) {
        t.mem_bus_width_bits = bus;
      }
      if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev) == cudaSuccess) {
        t.is_tcc = (tcc != 0);
      }
#if defined(_WIN32)
      t.is_wddm = !t.is_tcc;
#else
      t.is_wddm = false;
#endif
      (void)cudaGetLastError();
      slot.tel = t;
      slot.ready.store(true, std::memory_order_release);
    }
  }

  // Run one-time FP8 MMA rate micro-probe on sm_89+ when not inside CUDA Graph capture.
  if (slot.tel.cc() >= 89 && !slot.fp8_probed.load(std::memory_order_acquire)) {
    cudaStreamCaptureStatus cap_s = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus cap_0 = cudaStreamCaptureStatusNone;
    const bool capturing =
        (stream != nullptr && cudaStreamIsCapturing(stream, &cap_s) == cudaSuccess && cap_s != cudaStreamCaptureStatusNone) ||
        (cudaStreamIsCapturing(nullptr, &cap_0) == cudaSuccess && cap_0 != cudaStreamCaptureStatusNone);
    if (!capturing) {
      std::lock_guard<std::mutex> lk(slot.mu);
      if (!slot.fp8_probed.load(std::memory_order_relaxed)) {
        const int prev_dev = vx::gpu::current_device_ordinal();
        const bool switched = (prev_dev != dev) && (cudaSetDevice(dev) == cudaSuccess);
        if (prev_dev == dev || switched) {
          uint64_t* d_cyc = nullptr;
          int* d_has = nullptr;
          if (cudaMalloc(&d_cyc, 2 * sizeof(uint64_t)) == cudaSuccess &&
              cudaMalloc(&d_has, sizeof(int)) == cudaSuccess) {
            cudaStream_t probe_s = switched ? nullptr : stream;
            k_probe_fp8_mma_rate_sm89<<<1, 128, 0, probe_s>>>(d_cyc, d_has);
            uint64_t h_cyc[2] = {0, 0};
            int h_has = 0;
            if (cudaGetLastError() == cudaSuccess &&
                cudaMemcpyAsync(h_cyc, d_cyc, sizeof(h_cyc), cudaMemcpyDeviceToHost, probe_s) == cudaSuccess &&
                cudaMemcpyAsync(&h_has, d_has, sizeof(h_has), cudaMemcpyDeviceToHost, probe_s) == cudaSuccess &&
                cudaStreamSynchronize(probe_s) == cudaSuccess) {
              slot.tel.compiled_has_fp8 = (h_has != 0);
              if (h_has != 0 && h_cyc[0] > 0 && h_cyc[1] > 0) {
                slot.tel.fp8_f32_vs_f16_ratio = static_cast<double>(h_cyc[1]) / static_cast<double>(h_cyc[0]);
              }
            } else {
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }
          if (d_cyc) (void)cudaFree(d_cyc);
          if (d_has) (void)cudaFree(d_has);
          if (switched) (void)cudaSetDevice(prev_dev);
        }
        slot.fp8_probed.store(true, std::memory_order_release);
      }
    }
  }

  // Apply any active virtual test overrides from vx::gpu::query_device_exec_info.
  AdaDeviceTelemetry out{};
  {
    std::lock_guard<std::mutex> lk(slot.mu);
    out = slot.tel;
  }
  const auto cur = vx::gpu::query_device_exec_info(dev);
  out.cc_major = cur.cc_major;
  out.cc_minor = cur.cc_minor;
  out.sm_count = cur.sm_count;
  return out;
}

inline const AdaEnvConfig& cached_ada_env_config() {
  static const AdaEnvConfig kCfg = read_ada_env_config();
  return kCfg;
}

// Single source of truth for whether the active GPU uses Ada Engine B (`NVFP4`/`MXFP8` -> Block-128 FP8 GEMM).
// Strictly per-device so heterogeneous multi-GPU rigs never misroute across sm_86 / sm_89 / sm_120!
inline bool device_uses_ada_fp8_gemm(int dev = -1, cudaStream_t stream = nullptr) {
#if defined(CX_ARCH_PACK_ADA)
  const auto tel = query_ada_telemetry(dev, stream);
  const auto& env = cached_ada_env_config();
  return ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                             tel.is_ada_exact() && tel.compiled_has_fp8);
#else
  (void)dev; (void)stream;
  return false;
#endif
}

// Single source of truth for whether `NVFP4` at batch `M` routes to Ada FP8 GEMM (vs direct fused `k_nvfp4_sp_tc`).
// Shared by `hybrid_engine.cu`, `dflash_drafter.cu`, and `gpu_fitq_sm86.cuh` so activation casting never diverges!
inline bool device_uses_ada_nvfp4_fp8_for_m(int M, int dev = -1, cudaStream_t stream = nullptr) {
#if defined(CX_ARCH_PACK_ADA)
  const auto tel = query_ada_telemetry(dev, stream);
  const auto& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.is_ada_exact() && tel.compiled_has_fp8)) {
    return false;
  }
  return M >= plan_nvfp4_fp8_min_m(tel, env);
#else
  (void)M; (void)dev; (void)stream;
  return false;
#endif
}

// Per-device L2 persisting cache limit setup (runs at most once per device, never inside CUDA Graph capture).
inline bool ensure_l2_persist_limit(int dev, size_t limit_bytes, cudaStream_t stream) {
  if (dev < 0 || dev >= vx::gpu::kMaxDeviceContexts || limit_bytes == 0) return false;
  static vx::gpu::PerDeviceIntCache applied_kib;
  const int req_kib = static_cast<int>((limit_bytes + 1023ull) >> 10);
  if (applied_kib.load(dev) >= req_kib) return true;
  if (stream != nullptr) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return false;
    }
  }
  const int cur_dev = vx::gpu::current_device_ordinal();
  if (cur_dev != dev) return false;
  if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes) == cudaSuccess) {
    applied_kib.store(dev, req_kib);
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

// Scoped L2 Persistence Access Policy Window guard (automatically resets window to 0 on scope exit).
class AdaL2PersistGuard {
 public:
  AdaL2PersistGuard(cudaStream_t stream,
                    const AdaDeviceTelemetry& tel,
                    const AdaEnvConfig& env,
                    AdaWorkloadKind workload,
                    void* base_ptr,
                    size_t working_set_bytes)
      : stream_(stream) {
    if (!base_ptr || working_set_bytes == 0 || tel.cc() < 80) return;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return;
    }
    const AdaL2Plan plan = plan_l2_persistence(tel, env, workload, working_set_bytes);
    if (!plan.enable || plan.window_bytes == 0) return;
    if (!ensure_l2_persist_limit(tel.device, plan.limit_bytes, stream)) return;

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = plan.window_bytes;
    attr.accessPolicyWindow.hitRatio = plan.hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    if (cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
      active_ = true;
    } else {
      (void)cudaGetLastError();
    }
  }

  ~AdaL2PersistGuard() {
    if (!active_) return;
    // Never call cudaGetLastError() here so a pending kernel launch error from the guarded scope
    // is preserved for the caller to observe and propagate.
    if (cudaPeekAtLastError() != cudaSuccess) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  AdaL2PersistGuard(const AdaL2PersistGuard&) = delete;
  AdaL2PersistGuard& operator=(const AdaL2PersistGuard&) = delete;

  bool active() const { return active_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::ada
