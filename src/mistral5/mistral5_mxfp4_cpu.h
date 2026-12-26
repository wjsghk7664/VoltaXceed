#pragma once
// Host CPU AVX-512 VNNI+VL / AVX-512F / AVX2+FMA + scalar fallback zero-copy GGUF MoE execution engine
// and persistent async worker pool for Mistral 5 Nano-95B & Flash-422B (uniform & ragged ffn_exp_ff).
//
// Supports all 3 BlackwellXceed Pack #5C/#5H/#5J cold CPU execution modes through one unified pool:
//   1. GGUF MXFP4 Row-Major (`Mxfp4Row`): 17 B / 32 elems (exact FP32 FMA AVX2/AVX-512F)
//   2. Pack #5J-A Neuron-Major `W_dn` (`Mxfp4Nm`): `[eff_ff, D_lat]` contiguous per-neuron MXFP4 with
//      exact FP32 `h[j]` scaling, L1-resident `y_acc[D_lat]` (zero horizontal reductions!), and exact-zero
//      (`h[j] == 0`) or energy-threshold (`h[j] <= tau * max_h`) ReLU^2 skipping (cuts W_dn DDR reads 2x-4x!).
//   3. Pack #5J-B Canonical VTQ 1.0 (`VtqT2..VtqT5`, 34..82 B / 128) with 0-ULP AVX-512 VNNI+VL (`vpdpbusd`)
//      + AVX2 (`vpmaddubsw`) + optional unrotated `Q2opt_g128` (`{-10,-3,+3,+10}`, 34 B / 128) active-neuron
//      `dW_up` residual refinement!
#include <cstdint>
#include <memory>

#include "mistral5/mistral5_fitq1_cpu.h"

namespace vx::mistral5::mxfp4_cpu {

using CpuIsa = fitq1_cpu::CpuIsa;

enum class CpuWeightFmt : uint8_t {
  Mxfp4Row = 0,   // GGUF MXFP4 row-major [M, K] (17 B / 32 elems)
  Mxfp4Nm  = 1,   // Neuron-Major MXFP4 [eff_ff, D_lat] for W_dn ReLU^2 zero/active-skip (17 B / 32 along D_lat)
  VtqT2    = 64,  // Canonical VTQ_T2   (34 B / 128 elems)
  VtqT2P5  = 65,  // Canonical VTQ_T2P5 (42 B / 128 elems)
  VtqT3    = 66,  // Canonical VTQ_T3   (50 B / 128 elems)
  VtqT3P5  = 67,  // Canonical VTQ_T3P5 (58 B / 128 elems)
  VtqT4    = 68,  // Canonical VTQ_T4   (66 B / 128 elems)
  VtqT5    = 69,  // Canonical VTQ_T5   (82 B / 128 elems)
};

inline constexpr bool is_vtq_fmt(CpuWeightFmt f) {
  const uint8_t v = static_cast<uint8_t>(f);
  return v >= 64u && v <= 69u;
}

// Zero-copy host descriptor for one GGUF routed MoE expert (Up [eff_ff, D_lat] + Down [D_lat, eff_ff] or [eff_ff, D_lat]).
struct HostMxfp4ExpertDesc {
  const uint8_t* up_ptr = nullptr;         // Base Up weights ([eff_ff, D_lat] in up_fmt)
  const uint8_t* dn_ptr = nullptr;         // Down weights ([D_lat, eff_ff] or [eff_ff, D_lat] when Mxfp4Nm)
  int32_t eff_ff = 0;                      // Per-expert active intermediate width (multiple of 32; 128 for VTQ)
  CpuWeightFmt up_fmt = CpuWeightFmt::Mxfp4Row;
  CpuWeightFmt dn_fmt = CpuWeightFmt::Mxfp4Row;
  // Optional Pack #5J-B unrotated Q2opt_g128 residual for W_up ([eff_ff, (D_lat / 128) * 34], 34 B / 128 elems).
  const uint8_t* up_res_q2_ptr = nullptr;
  // Optional per-neuron ||W_dn[:, j]||_2 ([eff_ff]) for output-weighted active-neuron ranking.
  const float* dn_norm_ptr = nullptr;
};

// Live ReLU^2 sparsity telemetry counters (collected when BatchJob::collect_sparsity == true).
struct SparsityStats {
  uint64_t total_neurons = 0;       // sum over (cell * eff_ff)
  uint64_t exact_zero_neurons = 0;  // neurons with clamped_relu2(z) == 0.0f
  uint64_t skipped_dn_neurons = 0;  // neurons skipped during Mxfp4Nm Down pass (zero + below threshold)
  uint64_t refined_up_neurons = 0;  // active neurons refined via up_res_q2_ptr
};

// One layer's CPU offloaded expert batch job. Caller keeps all pointed buffers alive until wait() returns.
struct BatchJob {
  const HostMxfp4ExpertDesc* experts = nullptr;
  int n_experts = 0;
  const int32_t* starts = nullptr;    // [n_experts + 1], starts[0] == 0, starts[n_experts] == n_cells
  const int32_t* cell_row = nullptr;  // [n_cells], each in [0, R)
  const float* cell_w = nullptr;      // [n_cells]
  int n_cells = 0;

  // FP32 latent activations [R, D_lat] copied asynchronously from GPU d_z_in
  const float* z_in = nullptr;
  int R = 0;
  int D_lat = 0;
  float clamp_c = 0.0f;

  // Destination [R, D_lat] FP32 buffer; zeroed and accumulated by the CPU pool.
  float* z_out = nullptr;

  // Optional Pack #5J sparse controls (defaults preserve 100% exact behavior):
  int up_res_topk_pct = 15;      // % of active neurons per cell refined by up_res_q2_ptr (0 = off, 100 = all > 0)
  float dn_skip_tau = 0.0f;      // For Mxfp4Nm: skip neuron j if h[j] <= dn_skip_tau * max_h (0.0 = exact h>0 skip)
  int dn_topk_pct = 0;           // Optional explicit top-k% cap for Mxfp4Nm active neurons (0 = use dn_skip_tau)
  bool collect_sparsity = false; // Record live ReLU^2 exact-zero & skip counters in pool
  bool fast_q8_up = false;       // Clean-room Q8-activation AVX-VNNI/AVX2 MXFP4 W_up (off by default for exact fixtures)
};

// Persistent non-blocking spin-then-sleep CPU worker pool for GGUF MXFP4 / VTQ / AsymT2Q2 MoE batches.
class Mxfp4CpuPool {
 public:
  Mxfp4CpuPool(int n_threads, CpuIsa isa);
  ~Mxfp4CpuPool();
  Mxfp4CpuPool(const Mxfp4CpuPool&) = delete;
  Mxfp4CpuPool& operator=(const Mxfp4CpuPool&) = delete;

  int num_threads() const;
  CpuIsa isa() const;
  const char* detail_isa_name() const;

  // Submit a batch job asynchronously; returns immediately so the caller drives GPU DMA/compute concurrently.
  void submit(const BatchJob& job);

  // Block until the submitted job completes and return its measured wall time in milliseconds.
  double wait();

  SparsityStats sparsity_stats() const;
  void reset_sparsity_stats();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Synchronous convenience helper for unit tests and conformance fixtures.
void run_batch_sync(const BatchJob& job, CpuIsa isa, int n_threads = 1, SparsityStats* out_stats = nullptr);

// Pack #5J format codecs & layout converters (host-side, deterministic, zero CUDA dependency):
//   - Q2opt_g128: 34 B / 128 elems ([2B fp16 d][4x8B byte-planar 2-bit codes -> {-10,-3,+3,+10}])
void encode_q2opt_g128_row(const float* src, int K, uint8_t* dst);
void dequant_q2opt_g128_row(const uint8_t* src, int K, float* dst);

//   - Transpose standard GGUF MXFP4 W_dn [D_lat, eff_ff] -> Neuron-Major MXFP4_NM [eff_ff, D_lat]
//     (17 B / 32 along D_lat; optionally computes exact per-neuron L2 norm ||W_dn[:, j]||_2 in out_col_norms[eff_ff]).
void transpose_mxfp4_row_to_nm(const uint8_t* w_dn_row, int D_lat, int eff_ff,
                               uint8_t* w_dn_nm, float* out_col_norms = nullptr);

}  // namespace vx::mistral5::mxfp4_cpu
