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
#include <vector>

namespace vx::dense_fitq1_cpu {

enum class CpuIsa : uint8_t {
  Scalar = 0,
  Avx2 = 1,
};

// Runtime ISA selection (honors VX_CPU_ISA=auto|avx2|scalar and platform::cpu_info().isa).
CpuIsa select_cpu_isa();
const char* cpu_isa_name(CpuIsa isa);

// Recommended physical-core worker count (honors VX_M5_CPU_THREADS; leaves 1 core for GPU driver on >= 6-core CPUs).
int default_cpu_threads();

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

// One NUMA-local stripe of pre-unpacked row-major uint8_t weights for a Dense FITQ 1.0 CPU FFN slice.
struct DenseFfnNumaStripe {
  int numa_node = -1;
  int p1_r0 = 0;  // Gate/Up row begin in [0, n_cpu), multiple of 16
  int p1_r1 = 0;  // Gate/Up row end in [0, n_cpu), multiple of 16
  int p2_r0 = 0;  // Down row begin in [0, n_embd), multiple of max(128, dn_rot_out)
  int p2_r1 = 0;  // Down row end in [0, n_embd), multiple of max(128, dn_rot_out)
  const uint8_t* gate_u8 = nullptr;  // [p1_r1 - p1_r0, n_embd]
  const uint8_t* up_u8 = nullptr;    // [p1_r1 - p1_r0, n_embd]
  const uint8_t* dn_u8 = nullptr;    // [p2_r1 - p2_r0, n_cpu]
};

// Zero-copy host descriptor for one Dense FITQ 1.0 horizontal FFN CPU slice:
//   gate_slice [n_cpu, n_embd], up_slice [n_cpu, n_embd], down_slice [n_embd, n_cpu]
// where `n_cpu` is a multiple of `lcm(gate.rot_out, up.rot_out, down.rot_in)` (bit-exact slicing!).
struct DenseFfnJob {
  // Gate projection [n_cpu, n_embd] (sliced rows [0..n_cpu))
  const uint32_t* gate_streams = nullptr;
  const uint16_t* gate_s_row = nullptr;
  const uint32_t* gate_out_signs = nullptr;
  float gate_unit = 0.0f;
  int32_t gate_c256 = 0;
  uint8_t gate_code = 0;
  uint16_t gate_rot_out = 1;

  // Up projection [n_cpu, n_embd] (sliced rows [0..n_cpu))
  const uint32_t* up_streams = nullptr;
  const uint16_t* up_s_row = nullptr;
  const uint32_t* up_out_signs = nullptr;
  float up_unit = 0.0f;
  int32_t up_c256 = 0;
  uint8_t up_code = 0;
  uint16_t up_rot_out = 1;

  // Down projection [n_embd, n_cpu] (sliced columns [0..n_cpu), packed as contiguous [n_embd/16, n_cpu/16] tiles)
  const uint32_t* dn_streams = nullptr;
  const uint16_t* dn_s_row = nullptr;
  const uint32_t* dn_out_signs = nullptr;
  const uint32_t* dn_sign_in = nullptr;
  float dn_unit = 0.0f;
  int32_t dn_c256 = 0;
  uint8_t dn_code = 0;
  uint16_t dn_rot_in = 1;
  uint16_t dn_rot_out = 1;

  // Pre-rotated A8 input activations [R, n_embd] (produced on GPU via launch_m5_fitq1_rot_a8 -> zero-copy pinned host!)
  const int8_t* x_i8 = nullptr;
  const float* x_scale = nullptr;   // [R]
  const int32_t* x_sum = nullptr;   // [R]

  // Optional pre-unpacked row-major uint8_t weights [M, K] (zero runtime trellis decode when non-null!):
  const uint8_t* gate_u8 = nullptr;  // [n_cpu, n_embd]
  const uint8_t* up_u8 = nullptr;    // [n_cpu, n_embd]
  const uint8_t* dn_u8 = nullptr;    // [n_embd, n_cpu]
  // Optional NUMA-local striped uint8_t weights (takes precedence over monolithic gate_u8/up_u8/dn_u8 when non-empty):
  const DenseFfnNumaStripe* u8_stripes = nullptr;
  int num_u8_stripes = 0;

  int R = 0;
  int n_embd = 0;
  int n_cpu = 0;
  bool is_geglu = false;            // false = SwiGLU (SiLU), true = GeGLU (GELU_tanh)
  float* y_out = nullptr;           // [R, ld_y] FP32 output (zero-copy mapped host buffer!)
  int ld_y = 0;
};

// Fast AVX2 unpack of a FITQ 1.0 16x16-tiled packed matrix [M, K] into contiguous row-major uint8_t [M, K]
// (eliminates 100% of runtime SyAv/split-trellis decoding on CPU-offloaded FFN slices!).
void unpack_packed_to_u8_mt(uint8_t code, const uint32_t* streams, int M, int K,
                            uint8_t* dst_u8, CpuIsa isa, int n_threads = 0);

// Unpack a contiguous row slice [row0, row0 + n_rows) (both multiples of 16) directly into a stripe-local buffer
// `dst_u8` of shape `[n_rows, K]` for zero-copy NUMA-local striping.
void unpack_packed_rows_to_u8_mt(uint8_t code, const uint32_t* streams, int row0, int n_rows, int K,
                                 uint8_t* dst_u8, CpuIsa isa, int n_threads = 0);

// Persistent NUMA-aware 1:1 physical-core-pinned AVX2 worker pool for Dense FITQ 1.0 horizontal FFN slices:
// Uses DRAM-local physical cores (`active_numa_nodes`, e.g. 12P on Threadripper `{0,2}`) for `R <= 2`,
// and scales dynamically to ALL physical cores (24P across `{0,1,2,3}`) for Wide SpecTree `R >= 3`!
class Fitq1DenseFfnCpuPool {
 public:
  Fitq1DenseFfnCpuPool(int requested_threads, const std::vector<int>& active_numa_nodes, CpuIsa isa);
  ~Fitq1DenseFfnCpuPool();
  Fitq1DenseFfnCpuPool(const Fitq1DenseFfnCpuPool&) = delete;
  Fitq1DenseFfnCpuPool& operator=(const Fitq1DenseFfnCpuPool&) = delete;

  int num_threads() const;
  int num_dram_threads() const;
  CpuIsa isa() const;

  void submit(const DenseFfnJob& job);
  double wait();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::dense_fitq1_cpu
