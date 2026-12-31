// SPDX-License-Identifier: MIT
// tests/green_ctx_fixture.cu
// Live GPU verification & A/B aux-kernel tail-latency isolation fixture for `src/gpu/green_ctx.cuh`.
// Compiles and links with zero `libcuda.so` / `cuda.lib` dependency and zero `<cuda.h>` include.

#include "gpu/green_ctx.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                        \
  do {                                                                                          \
    const cudaError_t _e = (expr);                                                              \
    if (_e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA FAIL at line %d: %s -> %s (%d)\n", __LINE__, #expr,            \
                   cudaGetErrorString(_e), static_cast<int>(_e));                               \
      return 1;                                                                                 \
    }                                                                                           \
  } while (0)

__device__ __forceinline__ unsigned int read_smid() {
  unsigned int smid = 0u;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  return smid;
}

// Records a 256-bit mask of physical SM IDs visited by CTAs launched on a stream.
__global__ void k_probe_sm_mask(unsigned long long* mask4, unsigned int spin_iters,
                                volatile int* gate_flag) {
  if (threadIdx.x == 0) {
    const unsigned int sm = read_smid();
    if (sm < 256u) {
      atomicOr(&mask4[sm >> 6], 1ULL << (sm & 63u));
    }
  }
  // Brief compute work so all blocks overlap and spread across all provisioned SMs.
  float acc = static_cast<float>(blockIdx.x * blockDim.x + threadIdx.x) * 1e-4f + 1.0f;
  for (unsigned int i = 0; i < spin_iters; ++i) {
    acc = fmaf(acc, 0.999987f, 0.000013f);
  }
  if (gate_flag && threadIdx.x == 0 && blockIdx.x == 0 && acc < -1e9f) {
    *gate_flag = 1;
  }
}

// Saturating primary compute workload (fills all SMs in its context for ~duration_ms).
// Signals `*started_flag = 1` as soon as the first CTA begins executing on the GPU so the host
// launches the concurrent aux probe while the compute wave is genuinely resident on SMs.
__global__ void k_heavy_compute(float* sink, int* started_flag, unsigned long long min_cycles) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && started_flag != nullptr) {
    atomicExch(started_flag, 1);
  }
  const unsigned long long t0 = clock64();
  float a = static_cast<float>(threadIdx.x + 1) * 0.001f;
  float b = static_cast<float>(blockIdx.x + 1) * 0.0003f;
  while ((clock64() - t0) < min_cycles) {
    #pragma unroll 8
    for (int i = 0; i < 64; ++i) {
      a = fmaf(a, 1.0000001f, b);
      b = fmaf(b, 0.9999999f, 0.000001f);
    }
  }
  if (sink && threadIdx.x == 0) {
    sink[blockIdx.x] = a + b;
  }
}

// Short latency-sensitive auxiliary kernel (models S3 promo swizzle / aux routing / H2D prep).
__global__ void k_aux_micro(const float* src, float* dst, int n) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < n) {
    const float v = src[idx];
    dst[idx] = fmaf(v, 1.001f, 0.25f);
  }
}

int popcount_u64(unsigned long long x) {
  int c = 0;
  while (x != 0ULL) {
    x &= (x - 1ULL);
    ++c;
  }
  return c;
}

struct LatencyStats {
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double max_ms = 0.0;
  double mean_ms = 0.0;
};

int run_isolation_ab(cudaStream_t comp_stream, cudaStream_t aux_stream, int total_sms,
                     int aux_blocks, unsigned long long heavy_cycles, int trials,
                     float* d_sink, int* d_started, const float* d_aux_src, float* d_aux_dst,
                     int aux_n, LatencyStats* out_stats) {
  const int heavy_blocks = total_sms * 4;
  cudaEvent_t aux_start = nullptr;
  cudaEvent_t aux_stop = nullptr;
  CHECK_CUDA(cudaEventCreate(&aux_start));
  CHECK_CUDA(cudaEventCreate(&aux_stop));

  // Warmup both streams once.
  CHECK_CUDA(cudaMemsetAsync(d_started, 0, sizeof(int), comp_stream));
  k_heavy_compute<<<heavy_blocks, 256, 0, comp_stream>>>(d_sink, d_started, heavy_cycles / 4ULL);
  k_aux_micro<<<aux_blocks, 128, 0, aux_stream>>>(d_aux_src, d_aux_dst, aux_n);
  CHECK_CUDA(cudaDeviceSynchronize());

  // Host-mapped flag for zero-latency start observation without blocking streams.
  int* h_started_mapped = nullptr;
  int* d_started_mapped = nullptr;
  CHECK_CUDA(cudaHostAlloc(&h_started_mapped, sizeof(int), cudaHostAllocMapped));
  CHECK_CUDA(cudaHostGetDevicePointer(&d_started_mapped, h_started_mapped, 0));

  std::vector<double> wall_ms;
  wall_ms.reserve(static_cast<size_t>(trials));

  for (int t = 0; t < trials; ++t) {
    *h_started_mapped = 0;
    k_heavy_compute<<<heavy_blocks, 256, 0, comp_stream>>>(d_sink, d_started_mapped, heavy_cycles);

    // Wait until the heavy compute kernel has actually started occupying SMs on the GPU.
    const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (*static_cast<volatile int*>(h_started_mapped) == 0 &&
           std::chrono::steady_clock::now() < spin_deadline) {
    }

    const auto t_launch = std::chrono::steady_clock::now();
    CHECK_CUDA(cudaEventRecord(aux_start, aux_stream));
    k_aux_micro<<<aux_blocks, 128, 0, aux_stream>>>(d_aux_src, d_aux_dst, aux_n);
    CHECK_CUDA(cudaEventRecord(aux_stop, aux_stream));
    CHECK_CUDA(cudaEventSynchronize(aux_stop));
    const auto t_done = std::chrono::steady_clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t_done - t_launch).count();
    wall_ms.push_back(elapsed_ms);

    // Drain compute stream before next independent trial.
    CHECK_CUDA(cudaStreamSynchronize(comp_stream));
  }

  CHECK_CUDA(cudaFreeHost(h_started_mapped));
  CHECK_CUDA(cudaEventDestroy(aux_start));
  CHECK_CUDA(cudaEventDestroy(aux_stop));

  std::sort(wall_ms.begin(), wall_ms.end());
  double sum = 0.0;
  for (double v : wall_ms) sum += v;
  out_stats->mean_ms = sum / static_cast<double>(wall_ms.size());
  out_stats->p50_ms = wall_ms[wall_ms.size() / 2];
  const size_t p95_idx = std::min(wall_ms.size() - 1, (wall_ms.size() * 95) / 100);
  out_stats->p95_ms = wall_ms[p95_idx];
  out_stats->max_ms = wall_ms.back();
  return 0;
}

int test_host_planner() {
  using namespace vx::gpu;

  if (parse_green_ctx_mode(nullptr) != GreenCtxMode::Off) return 1;
  if (parse_green_ctx_mode("") != GreenCtxMode::Off) return 1;
  if (parse_green_ctx_mode("0") != GreenCtxMode::Off) return 1;
  if (parse_green_ctx_mode("off") != GreenCtxMode::Off) return 1;
  if (parse_green_ctx_mode("1") != GreenCtxMode::On) return 1;
  if (parse_green_ctx_mode("ON") != GreenCtxMode::On) return 1;
  if (parse_green_ctx_mode("auto") != GreenCtxMode::Auto) return 1;
  if (parse_green_ctx_aux_sms("6") != 6 || parse_green_ctx_aux_sms("0") != 0 ||
      parse_green_ctx_aux_sms("-4") != 0) {
    return 1;
  }

  // sm_86 RTX 3060 (28 SMs): min=4, align=2
  const auto p3060_auto = plan_green_ctx_sm_split(28, 8, 6, 0);
  if (!p3060_auto.valid || p3060_auto.compute_sms != 24 || p3060_auto.aux_sms != 4) return 2;
  const auto p3060_req5 = plan_green_ctx_sm_split(28, 8, 6, 5);
  if (!p3060_req5.valid || p3060_req5.compute_sms != 22 || p3060_req5.aux_sms != 6) return 3;

  // sm_70 V100 (80 SMs): min=2, align=2
  const auto pv100 = plan_green_ctx_sm_split(80, 7, 0, 0);
  if (!pv100.valid || pv100.compute_sms != 78 || pv100.aux_sms != 2) return 4;

  // sm_90 H100 (132 SMs): min=8, align=8
  const auto ph100 = plan_green_ctx_sm_split(132, 9, 0, 0);
  if (!ph100.valid || ph100.compute_sms != 124 || ph100.aux_sms != 8) return 5;
  const auto ph100_req12 = plan_green_ctx_sm_split(132, 9, 0, 12);
  if (!ph100_req12.valid || ph100_req12.compute_sms != 116 || ph100_req12.aux_sms != 16) return 6;

  // sm_120 RTX 5090 (170 SMs): min=8, align=8
  const auto p5090 = plan_green_ctx_sm_split(170, 12, 0, 0);
  if (!p5090.valid || p5090.compute_sms != 162 || p5090.aux_sms != 8) return 7;

  // Too few SMs must cleanly fail planning
  if (plan_green_ctx_sm_split(6, 8, 6, 0).valid) return 8;
  if (plan_green_ctx_sm_split(12, 9, 0, 0).valid) return 9;
  if (plan_green_ctx_sm_split(28, 5, 2, 0).valid) return 10;

  return 0;
}

}  // namespace

int main() {
  if (const int rc = test_host_planner(); rc != 0) {
    std::fprintf(stderr, "FAIL: host planner unit check %d\n", rc);
    return 1;
  }
  std::puts("[1/4] Host SM planner & env parser checks: PASS");

  int dev_count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&dev_count);
  if (cnt_err != cudaSuccess || dev_count <= 0) {
    (void)cudaGetLastError();
    const char* req_gpu = std::getenv("VX_REQUIRE_GPU");
    if (req_gpu != nullptr && req_gpu[0] != '\0' && std::atoi(req_gpu) != 0) {
      std::fprintf(stderr,
                   "FAIL: green_ctx_fixture requires a CUDA device (VX_REQUIRE_GPU=1, err=%d, dev_count=%d)\n",
                   static_cast<int>(cnt_err), dev_count);
      return 1;
    }
    std::puts("green_ctx_fixture: no CUDA device detected; host checks passed (SKIP GPU checks)");
    return 0;
  }

  const int dev = 0;
  CHECK_CUDA(cudaSetDevice(dev));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
  int driver_ver = 0;
  int runtime_ver = 0;
  int clock_khz = 0;
  CHECK_CUDA(cudaDriverGetVersion(&driver_ver));
  CHECK_CUDA(cudaRuntimeGetVersion(&runtime_ver));
  (void)cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
  (void)cudaGetLastError();

  std::printf("[info] GPU 0: %s | sm_%d%d | %d SMs | clock %.0f MHz | driver %d.%d | runtime %d.%d | green_api=%s\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              static_cast<double>(clock_khz) / 1000.0,
              driver_ver / 1000, (driver_ver % 1000) / 10,
              runtime_ver / 1000, (runtime_ver % 1000) / 10,
              vx::gpu::green_ctx_driver_available() ? "available" : "unavailable");

  // Test 2: Off mode must fall back cleanly with zero errors.
  {
    vx::gpu::GreenCtxPartition off_part;
    if (!off_part.init(dev, vx::gpu::GreenCtxMode::Off, 4)) {
      std::fprintf(stderr, "FAIL: Off-mode fallback init returned false\n");
      return 1;
    }
    if (off_part.active() || !off_part.initialized() || off_part.aux_sm_count() != 0) {
      std::fprintf(stderr, "FAIL: Off-mode unexpectedly active (%d) or bad counts\n",
                   off_part.active() ? 1 : 0);
      return 1;
    }
    off_part.destroy();
    CHECK_CUDA(cudaGetLastError());
  }
  std::puts("[2/4] Fail-safe Off-mode fallback & teardown: PASS");

  if (driver_ver < 12050) {
    vx::gpu::GreenCtxPartition fb_part;
    if (!fb_part.init(dev, vx::gpu::GreenCtxMode::On, 4) || fb_part.active() || !fb_part.initialized()) {
      std::fprintf(stderr, "FAIL: expected fail-safe standard stream fallback on driver %d.%d\n",
                   driver_ver / 1000, (driver_ver % 1000) / 10);
      return 1;
    }
    fb_part.destroy();
    CHECK_CUDA(cudaGetLastError());
    std::puts("green_ctx_fixture: CUDA driver < 12.5; verified fail-safe fallback and skipping live Green Context split checks");
    return 0;
  }

  // Test 3: Live Green Context SM splitting + cuGreenCtxGetDevResource + physical %smid disjointness proof.
  const int req_list[] = {0, 6, 8};
  for (int req_aux : req_list) {
    vx::gpu::GreenCtxPartition part;
    if (!part.init(dev, vx::gpu::GreenCtxMode::On, req_aux)) {
      std::fprintf(stderr, "FAIL: GreenCtxPartition::init(req_aux=%d) returned false\n", req_aux);
      return 1;
    }
    if (!part.active()) {
      std::fprintf(stderr, "FAIL: GreenCtxPartition inactive on CUDA %d.%d driver (reason=%s, cu_rc=%d)\n",
                   driver_ver / 1000, (driver_ver % 1000) / 10,
                   part.fallback_reason(), part.last_driver_rc());
      return 1;
    }
    if (!part.verify_stream_bindings()) {
      std::fprintf(stderr, "FAIL: cuStreamGetGreenCtx binding check failed (req_aux=%d)\n", req_aux);
      return 1;
    }

    // Verify secondary create_aux_stream() attaches to aux Green Context cleanly.
    cudaStream_t extra_aux = nullptr;
    bool extra_is_green = false;
    if (!part.create_aux_stream(&extra_aux, &extra_is_green) || !extra_is_green ||
        !part.verify_stream_is_aux(extra_aux)) {
      std::fprintf(stderr, "FAIL: create_aux_stream() did not attach to aux Green Context\n");
      part.destroy_aux_stream(extra_aux, extra_is_green);
      part.destroy();
      return 1;
    }
    part.destroy_aux_stream(extra_aux, extra_is_green);

    // Hardware %smid disjointness verification across both Green Contexts.
    unsigned long long* d_comp_mask = nullptr;
    unsigned long long* d_aux_mask = nullptr;
    CHECK_CUDA(cudaMalloc(&d_comp_mask, 4 * sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_aux_mask, 4 * sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_comp_mask, 0, 4 * sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_aux_mask, 0, 4 * sizeof(unsigned long long)));

    const int probe_blocks = std::max(64, prop.multiProcessorCount * 8);
    k_probe_sm_mask<<<probe_blocks, 128, 0, part.compute_stream()>>>(d_comp_mask, 20000u, nullptr);
    k_probe_sm_mask<<<probe_blocks, 128, 0, part.aux_stream()>>>(d_aux_mask, 20000u, nullptr);
    CHECK_CUDA(cudaStreamSynchronize(part.compute_stream()));
    CHECK_CUDA(cudaStreamSynchronize(part.aux_stream()));

    unsigned long long h_comp[4] = {};
    unsigned long long h_aux[4] = {};
    CHECK_CUDA(cudaMemcpy(h_comp, d_comp_mask, sizeof(h_comp), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_aux, d_aux_mask, sizeof(h_aux), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_comp_mask));
    CHECK_CUDA(cudaFree(d_aux_mask));

    int comp_obs = 0;
    int aux_obs = 0;
    int overlap_obs = 0;
    for (int w = 0; w < 4; ++w) {
      comp_obs += popcount_u64(h_comp[w]);
      aux_obs += popcount_u64(h_aux[w]);
      overlap_obs += popcount_u64(h_comp[w] & h_aux[w]);
    }
    std::printf("[3/4] Split req_aux=%d -> provisioned compute=%d SMs + aux=%d SMs (total=%d) | "
                "hw %%smid observed: comp=%d aux=%d overlap=%d | comp_mask=0x%llx aux_mask=0x%llx\n",
                req_aux, part.compute_sm_count(), part.aux_sm_count(), part.total_sm_count(),
                comp_obs, aux_obs, overlap_obs, h_comp[0], h_aux[0]);

    if (overlap_obs != 0 || comp_obs == 0 || aux_obs == 0 ||
        comp_obs > part.compute_sm_count() || aux_obs > part.aux_sm_count()) {
      std::fprintf(stderr, "FAIL: hardware %%smid partition violation (overlap=%d comp_obs=%d/%d aux_obs=%d/%d)\n",
                   overlap_obs, comp_obs, part.compute_sm_count(), aux_obs, part.aux_sm_count());
      part.destroy();
      return 1;
    }

    part.destroy();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());
  }

  // Test 4: A/B Concurrent Aux-Kernel Tail Latency Isolation (Regular streams vs Green Contexts).
  {
    const int total_sms = prop.multiProcessorCount;
    const int aux_n = 16384;
    const int aux_blocks = (aux_n + 127) / 128;
    // Target ~12 ms per heavy CTA wave using GPU clockRate attribute (kHz -> cycles/ms = clock_khz; CUDA 12/13 safe).
    const unsigned long long heavy_cycles =
        static_cast<unsigned long long>(std::max(clock_khz, 1000000)) * 12ULL;

    float* d_sink = nullptr;
    int* d_started = nullptr;
    float* d_aux_src = nullptr;
    float* d_aux_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sink, static_cast<size_t>(total_sms * 4) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_started, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_aux_src, static_cast<size_t>(aux_n) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_aux_dst, static_cast<size_t>(aux_n) * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_aux_src, 0, static_cast<size_t>(aux_n) * sizeof(float)));

    constexpr int kTrials = 15;

    // Baseline A: Regular cudaStreamNonBlocking streams (shared SM pool).
    vx::gpu::GreenCtxPartition reg_pair;
    if (!reg_pair.init(dev, vx::gpu::GreenCtxMode::Off, 0)) {
      std::fprintf(stderr, "FAIL: baseline stream init failed\n");
      return 1;
    }
    LatencyStats reg_stats{};
    if (run_isolation_ab(reg_pair.compute_stream(), reg_pair.aux_stream(), total_sms,
                         aux_blocks, heavy_cycles, kTrials, d_sink, d_started,
                         d_aux_src, d_aux_dst, aux_n, &reg_stats) != 0) {
      return 1;
    }
    reg_pair.destroy();

    // Treatment B: Green Context Partition (24 compute SMs + 4 aux SMs on RTX 3060).
    vx::gpu::GreenCtxPartition green_pair;
    if (!green_pair.init(dev, vx::gpu::GreenCtxMode::On, 0)) {
      std::fprintf(stderr, "FAIL: green context init failed\n");
      return 1;
    }
    LatencyStats green_stats{};
    if (run_isolation_ab(green_pair.compute_stream(), green_pair.aux_stream(), total_sms,
                         aux_blocks, heavy_cycles, kTrials, d_sink, d_started,
                         d_aux_src, d_aux_dst, aux_n, &green_stats) != 0) {
      return 1;
    }

    std::printf("[4/4] A/B Aux-Kernel Latency Under Saturating Compute (%d trials, %d+%d SMs):\n"
                "  Regular NonBlocking : p50=%.3f ms | p95=%.3f ms | max=%.3f ms | mean=%.3f ms\n"
                "  Green Context Split : p50=%.3f ms | p95=%.3f ms | max=%.3f ms | mean=%.3f ms\n"
                "  Tail Improvement    : p50=%.1fx | p95=%.1fx | max=%.1fx\n",
                kTrials, green_pair.compute_sm_count(), green_pair.aux_sm_count(),
                reg_stats.p50_ms, reg_stats.p95_ms, reg_stats.max_ms, reg_stats.mean_ms,
                green_stats.p50_ms, green_stats.p95_ms, green_stats.max_ms, green_stats.mean_ms,
                reg_stats.p50_ms / std::max(green_stats.p50_ms, 1e-6),
                reg_stats.p95_ms / std::max(green_stats.p95_ms, 1e-6),
                reg_stats.max_ms / std::max(green_stats.max_ms, 1e-6));

    green_pair.destroy();
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_started));
    CHECK_CUDA(cudaFree(d_aux_src));
    CHECK_CUDA(cudaFree(d_aux_dst));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    // Sanity check: Green Context p95 latency must be strictly lower than saturated baseline p95.
    if (!(green_stats.p95_ms < reg_stats.p95_ms)) {
      std::fprintf(stderr, "FAIL: expected Green Context p95 (%.3f ms) < Regular p95 (%.3f ms)\n",
                   green_stats.p95_ms, reg_stats.p95_ms);
      return 1;
    }
  }

  std::puts("green_ctx_fixture: PASS");
  return 0;
}
