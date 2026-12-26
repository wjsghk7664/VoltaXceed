#pragma once
// Host CPU AVX2/FMA/F16C + scalar fallback FITQ 1.0 MoE execution engine and low-latency async worker pool.
// Designed for hybrid GPU + CPU execution of offloaded FITQ 1.0 (.fitq) routed experts on low-VRAM GPUs:
//   - Zero-copy reads directly from pinned host slabs OR mmap'd FitqFile parts (zero bounce-buffer memcpy!)
//   - All 7 FITQ 1.0 packed trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) on 16x16 tiles
//   - Exact zero-saturation AVX2 INT8 dot kernels (maddubs_epi16 for t3p5/t4, cvtepu8+madd_epi16 for t2/t2p5/t3/t5/t6)
//   - Register-blocked T=1 / T=4 / T=8 microkernels + AVX2 FWHT (128/1024/generic) + Padé tanh clamped ReLU^2 + A8 quant
//   - Non-blocking submit/wait spin-hybrid worker pool with 2-phase sub-expert sharding (decode) & dynamic work-stealing (prefill)
#include <cstdint>
#include <memory>

namespace vx::mistral5::fitq1_cpu {

enum class CpuIsa : uint8_t {
  Scalar = 0,
  Avx2 = 1,
  AvxVnni = 2,
  Avx512Vnni = 3,
};

// Runtime ISA selection (honors VX_CPU_ISA=auto|vnni|avx512vnni|avxvnni|avx2|scalar and platform::isa_flags()).
CpuIsa select_cpu_isa();
const char* cpu_isa_name(CpuIsa isa);

// Recommended physical-core worker count (honors VX_M5_CPU_THREADS; leaves 1 core for GPU driver on >= 6-core CPUs).
int default_cpu_threads(bool include_e_cores = false);

// Zero-copy host descriptor for one FITQ 1.0 routed MoE expert (Up [exp_ff, D_lat] + Down [D_lat, exp_ff]).
struct HostExpertDesc {
  // Up projection [exp_ff, D_lat]
  const uint32_t* up_streams = nullptr;
  const uint16_t* up_s_row = nullptr;
  const uint32_t* up_out_signs = nullptr;  // nullptr if up_rot_out <= 1
  float up_unit = 0.0f;
  int32_t up_c256 = 0;
  uint8_t up_code = 0;  // 1..7 matching fitq1::CodeId
  uint16_t up_rot_out = 1;

  // Down projection [D_lat, exp_ff]
  const uint32_t* dn_streams = nullptr;
  const uint16_t* dn_s_row = nullptr;
  const uint32_t* dn_out_signs = nullptr;  // nullptr if dn_rot_out <= 1
  const uint32_t* dn_sign_in = nullptr;    // nullptr if dn_rot_in <= 1
  float dn_unit = 0.0f;
  int32_t dn_c256 = 0;
  uint8_t dn_code = 0;  // 1..7 matching fitq1::CodeId
  uint16_t dn_rot_in = 1;
  uint16_t dn_rot_out = 1;
};

// One layer's CPU offloaded expert batch job. Caller keeps all pointed buffers alive until wait() returns.
struct BatchJob {
  const HostExpertDesc* experts = nullptr;
  int n_experts = 0;
  const int32_t* starts = nullptr;    // [n_experts + 1], starts[0] == 0, starts[n_experts] == n_cells
  const int32_t* cell_row = nullptr;  // [n_cells], each in [0, R)
  const float* cell_w = nullptr;      // [n_cells]
  int n_cells = 0;

  // Pre-rotated A8 latent activations [R, D_lat] produced by GPU fitq1_rot_a8 (exact parity with GPU resident hits!)
  const int8_t* z_i8 = nullptr;
  const float* z_scale = nullptr;  // [R]
  const int32_t* z_sum = nullptr;  // [R]

  int R = 0;
  int D_lat = 0;
  int exp_ff = 0;
  float clamp_c = 0.0f;

  // Destination [R, D_lat] FP32 buffer; zeroed and accumulated by the CPU pool when cell_out == nullptr.
  float* z_out = nullptr;
  // Optional per-cell weighted output [n_cells, D_lat] FP32: when non-null, writes cell_w[c] * y_c directly
  // per cell (lock-free, zero z_local reduction) for bit-exact ascending-le GPU+CPU reduction!
  float* cell_out = nullptr;
};

// Persistent non-blocking spin-then-sleep CPU worker pool for FITQ 1.0 MoE batches.
class Fitq1CpuPool {
 public:
  Fitq1CpuPool(int n_threads, CpuIsa isa);
  ~Fitq1CpuPool();
  Fitq1CpuPool(const Fitq1CpuPool&) = delete;
  Fitq1CpuPool& operator=(const Fitq1CpuPool&) = delete;

  int num_threads() const;
  CpuIsa isa() const;

  // Submit a batch job asynchronously; returns immediately so the caller can drive GPU DMA/compute concurrently.
  // Must not be called while a previous job is still in flight.
  void submit(const BatchJob& job);

  // Block until the submitted job completes and return its measured wall time in milliseconds.
  double wait();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Synchronous convenience helper for unit tests and conformance fixtures.
void run_batch_sync(const BatchJob& job, CpuIsa isa, int n_threads = 1);

// Single packed matrix A8 linear helper for unit tests (Y [R, M] = R_out^-1(W~ * X_a8)).
void packed_linear_a8_cpu(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                          int R, int M, int K, float* y_out, CpuIsa isa);

}  // namespace vx::mistral5::fitq1_cpu
