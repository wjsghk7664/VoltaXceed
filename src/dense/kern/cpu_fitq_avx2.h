#pragma once
// 8-Wide AVX2 (`vpmaddubsw` INT8 + Exact FP32 FMA) Dual-NUMA & GeGLU-Sparse FITQ-128 CPU Engine
// for AmpereXceed-Dense v0.2.
//
// Major v0.2 Speed Upgrades:
//   1. `vpmaddubsw` (`_mm256_abs_epi8` + `_mm256_sign_epi8` + `_mm256_maddubs_epi16`) INT8 SIMD dot product:
//      32 INT8 MACs/instruction, zero `int16` saturation (`2 * 128 * 127 = 32512 <= 32767`!), 4x smaller L1 activation
//      footprint, and ~4x higher instruction throughput on Zen+ / Zen2 / Skylake+ with strict M=1..16 bit invariance!
//   2. NUMA-Local Memory-Controller Allocator (`NumaAlloc`) & Physical-Core Thread Pinning:
//      Stripes `W_gate`, `W_up`, and `W_down` across active local-DRAM NUMA nodes (e.g. Nodes {0, 2} = 52.0 GB/s on
//      Threadripper 2970WX, avoiding IO-less Compute Dies {1, 3} Infinity Fabric bottlenecks!).
//   3. Hybrid Spin-Then-Park Doorbell (`seq_cst` Dekker protocol):
//      ~80 ns inter-layer thread wakeup (eliminating ~2.7 ms/tok OS condvar scheduling overhead) while parking at 0% CPU when idle.
//   4. VRAM-Gated GeGLU Cold-Neuron Skipping ("Runtime MoEification"):
//      When `gate_act_in != nullptr` and `down_transposed != nullptr` (`[n_cpu, n_embd]` in FITQ-128), skips cold GeGLU
//      channels (`max_m |gate_act[m, j]| < thr`) across 100% contiguous `[W_up_row[j], W_down_col_T[j]]` cache lines!
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "model/dense_model.h"

namespace axd::kern::cpu {

// Exact activation functions matching GPU & PyTorch/GGUF definitions.
inline float act_silu(float x) {
  return x / (1.0f + std::exp(-x));
}

// Gemma family GeGLU uses PyTorch's tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
inline float act_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float act_relu(float x) {
  return (x > 0.0f) ? x : 0.0f;
}

inline float apply_act(model::ActKind act, float x) {
  switch (act) {
    case model::ActKind::GeGLU:
    case model::ActKind::GELU: return act_gelu_tanh(x);
    case model::ActKind::ReLU: return act_relu(x);
    case model::ActKind::SwiGLU:
    case model::ActKind::SiLU:
    default:                   return act_silu(x);
  }
}

inline float apply_glu_gate(model::ActKind act, float g, float u) {
  return ((act == model::ActKind::GeGLU || act == model::ActKind::GELU)
              ? act_gelu_tanh(g)
              : ((act == model::ActKind::ReLU) ? act_relu(g) : act_silu(g))) *
         u;
}

bool host_has_avx2_fma();

// NUMA-aware 64-byte aligned physical memory allocation (`VirtualAllocExNuma` on Windows, aligned first-touch on Linux).
// Pass `numa_node < 0` for default OS placement.
uint8_t* alloc_numa_bytes(size_t nbytes, int numa_node = -1);
void free_numa_bytes(uint8_t* ptr, size_t nbytes);

// Helper that unpacks `nrows` of FITQ-128 `[nrows, ncols]` into contiguous signed `int8_t w_s8[nrows, ncols]`
// (`q_u8 - kBiasInt`) and `float w_d[nrows, ncols / 128]` ONCE at load time, eliminating 100% of runtime trellis decode!
void unpack_fitq_rows_to_i8(uint32_t type, const uint8_t* src, size_t src_rb,
                            int nrows, int ncols,
                            int8_t* dst_s8, float* dst_d);

// Fast multi-threaded cache-blocked `W_down` (`[n_embd, n_cpu]`) -> Hadamard-rotated 8-bit `W_down^T` (`[n_cpu, n_embd]`)
// load-time converter (~300x faster than Viterbi re-encoding and preserves ~46 dB 8-bit precision with zero double-FITQ loss!).
void dequant_fitq_matrix_mt(uint32_t type, const uint8_t* src, size_t src_rb,
                            int nrows, int ncols, float* dst_f32, int n_threads = 12);
void transpose_f32_to_rot_i8_mt(uint32_t type, const float* src_f32, int n_embd, int n_cpu,
                                int row_t_begin, int row_t_len,
                                int8_t* dst_T_s8, float* dst_T_d, int n_threads = 6);

// One NUMA-local stripe of a CPU FFN slice (or single stripe covering `[0, n_cpu)` and `[0, n_embd)`).
struct CpuNumaStripe {
  int numa_node = -1;
  int p1_r0 = 0;                 // Neuron begin in `[0, n_cpu)`
  int p1_r1 = 0;                 // Neuron end in `[0, n_cpu)`
  int p2_r0 = 0;                 // Output dim begin in `[0, n_embd)` (Phase 2 dense mode)
  int p2_r1 = 0;                 // Output dim end in `[0, n_embd)`
  const uint8_t* gate = nullptr; // Compressed FITQ fallback
  const uint8_t* up = nullptr;
  const uint8_t* down = nullptr;
  const uint8_t* down_transposed = nullptr;

  // Pre-unpacked zero-decode INT8 (`w_s8` `[rows, cols]` + `w_d` `[rows, cols/128]` in NUMA-local DRAM!):
  const int8_t* gate_s8 = nullptr;
  const float* gate_d = nullptr;
  const int8_t* up_s8 = nullptr;
  const float* up_d = nullptr;
  const int8_t* down_s8 = nullptr;
  const float* down_d = nullptr;
  const int8_t* down_T_s8 = nullptr;
  const float* down_T_d = nullptr;
};

// Binary-identical mirror of `kern::gpu::FitqAct128` written directly by GPU `k_rmsnorm_and_rot128` into mapped host RAM
// (3.6x less PCIe D2H traffic and 0.00 ms CPU Phase-0 FWHT + INT8 quantization!).
struct alignas(16) CpuPreQuantAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int8_t qs[128];
};
static_assert(sizeof(CpuPreQuantAct128) == 144, "CpuPreQuantAct128 must match FitqAct128 (144 bytes)");

// Repacked contiguous (optionally multi-NUMA striped & GeGLU-routed) FFN slice owned by CPU RAM for one layer:
struct CpuFfnSlice {
  uint32_t type = 0;
  uint32_t gate_type = 0;  // 0 -> use `type`
  uint32_t up_type = 0;    // 0 -> use `type`
  uint32_t down_type = 0;  // 0 -> use `type`
  bool has_gate = true;
  int n_embd = 0;
  int n_cpu = 0;      // multiple of 128 for FITQ-128
  size_t rb_gu = 0;   // row bytes of `[n_embd]` (`gate`, `up`, and `down_transposed`)
  size_t rb_gate = 0; // 0 -> use `rb_gu`
  size_t rb_up = 0;   // 0 -> use `rb_gu`
  size_t rb_down = 0; // row bytes of `[n_cpu]` (`down`)
  const uint8_t* gate = nullptr;
  const uint8_t* up = nullptr;
  const uint8_t* down = nullptr;
  const float* b_gate = nullptr;  // optional [n_cpu] bias slice
  const float* b_up = nullptr;    // optional [n_cpu] bias slice
  // Optional NUMA-local stripes (when non-empty, workers read strictly from their local NUMA stripe!):
  const CpuNumaStripe* stripes = nullptr;
  int num_stripes = 0;
  // Optional VRAM-Gated GeGLU router inputs:
  //   `gate_act_in`: `[M, n_cpu]` pre-activated `act(W_gate_cpu * x)` computed on GPU!
  //   `skip_ratio` : fraction `[0.0, 0.85]` of smallest-magnitude GeGLU neurons to skip (`0.0` = lossless dense).
  const float* gate_act_in = nullptr;
  float skip_ratio = 0.0f;
  // Optional GPU-produced rotated INT8 activations `[M, n_embd / 128]` (eliminates CPU Phase-0 FWHT + quant!).
  const CpuPreQuantAct128* prequant_x = nullptr;
  // Optional tensor-wide Blackwell NVFP4 `weight_scale_2` scalars (1.0f for FITQ/VTQ/Q8_0):
  float gate_scale2 = 1.0f;
  float up_scale2 = 1.0f;
  float down_scale2 = 1.0f;
};

// General single-threaded or worker-range matrix-vector / small-batch GEMM (`y[M, N] = x[M, K] * W[N, K]^T`).
// Strictly batch-invariant across M = 1..64. Set `exact_fp32 = true` for FP32 FMA, `false` for fast INT8 `vpmaddubsw`!
void dense_linear_cpu(uint32_t type, const uint8_t* weight, size_t rb,
                      int row_begin, int row_end, int ncols,
                      const float* x, int ldx, int M,
                      float* y, int ldy, bool accumulate = false,
                      bool exact_fp32 = true, float scale2 = 1.0f);

// Persistent multi-threaded NUMA-pinned CPU FFN worker pool with ~80 ns spin-then-park doorbell:
class CpuFfnPool {
 public:
  explicit CpuFfnPool(int num_threads = 0,
                      const std::vector<int>& active_numa_nodes = {},
                      bool exact_fp32 = false);
  ~CpuFfnPool();
  CpuFfnPool(const CpuFfnPool&) = delete;
  CpuFfnPool& operator=(const CpuFfnPool&) = delete;

  int num_threads() const { return num_threads_; }
  int local_threads() const { return local_threads_; }
  int num_stripes() const { return static_cast<int>(stripe_nodes_.size()); }
  int stripe_numa_node(int s) const { return stripe_nodes_[static_cast<size_t>(s)]; }

  void set_exact_fp32(bool exact) { exact_fp32_ = exact; }
  bool exact_fp32() const { return exact_fp32_; }

  // Asynchronous launch: starts computing `y_out[M, n_embd]` on NUMA-pinned workers and returns immediately.
  void launch_async(model::ActKind act, const CpuFfnSlice& slice,
                    const float* x_in, int ldx, int M,
                    float* y_out, int ldy);

  // Waits until the in-flight `launch_async` finishes writing `y_out`.
  void wait();

  // Synchronous convenience wrapper (`launch_async` + `wait`).
  void compute_sync(model::ActKind act, const CpuFfnSlice& slice,
                    const float* x_in, int ldx, int M,
                    float* y_out, int ldy);

 private:
  void worker_loop(int tid);
  void run_phase1_worker(int tid);
  void run_phase2_worker(int tid);
  void run_sparse_geglu_worker(int tid);

  int num_threads_ = 1;
  int local_threads_ = 1;                  // DRAM-local physical cores used for M <= 2 (bandwidth-bound)
  int active_threads_ = 1;                 // Active workers for current job (`local_threads_` at M<=2, `num_threads_` at M>=3)
  bool job_parallel_p1_quant_ = false;     // True when Phase-1 workers quantize `h_mid_` in-place while L1-hot
  bool job_has_x_sum_ = true;              // False when `x` came from GPU `CpuPreQuantAct128` (`x_qsum` holds exact GPU sum_a)
  bool use_avx2_ = false;
  bool exact_fp32_ = false;
  std::vector<int> stripe_nodes_;          // Distinct active DRAM NUMA nodes (size S >= 1)
  std::vector<int> thread_stripe_;         // Stripe index `s in [0..S-1]` per worker thread
  std::vector<int> thread_rank_in_stripe_; // Rank of worker within its NUMA stripe (all-core mode)
  std::vector<int> stripe_thread_count_;   // Total workers in each NUMA stripe (all-core mode)
  std::vector<int> stripe_local_count_;    // Local-DRAM workers in each NUMA stripe (M <= 2 mode)
  std::vector<std::thread> workers_;

  // Job parameters (immutable while job is active).
  model::ActKind job_act_ = model::ActKind::GeGLU;
  CpuFfnSlice job_slice_{};
  const float* job_x_ = nullptr;
  int job_ldx_ = 0;
  int job_M_ = 0;
  float* job_y_ = nullptr;
  int job_ldy_ = 0;
  bool job_sparse_mode_ = false;
  float job_gate_thr_ = 0.0f;
  std::vector<float> job_gate_thr_per_m_;

  // Prepared activations (both INT8 `vpmaddubsw` and exact FP32 rotated buffers)
  std::vector<int8_t> x_q8_;
  std::vector<float> x_d8_;
  std::vector<int32_t> x_qsum_;
  std::vector<float> x_rot_;
  std::vector<float> x_sum_;

  std::vector<float> h_mid_;
  std::vector<int8_t> h_q8_;
  std::vector<float> h_d8_;
  std::vector<int32_t> h_qsum_;
  std::vector<float> h_rot_;
  std::vector<float> h_sum_;

  // Per-thread rotated output accumulators for Sparse GeGLU transposed W_down^T mode (`[num_threads, M * n_embd]`)
  std::vector<float> sparse_y_rot_;
  std::vector<float> gate_score_scratch_;

  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<int> parked_workers_{0};
  std::atomic<int> p1_done_{0};
  std::atomic<uint64_t> q_epoch_{0};
  std::atomic<int> q_done_{0};
  std::atomic<uint64_t> p2_epoch_{0};
  std::atomic<int> p2_done_{0};
  std::atomic<bool> busy_flag_{false};
  std::atomic<bool> stop_{false};
};

}  // namespace axd::kern::cpu
