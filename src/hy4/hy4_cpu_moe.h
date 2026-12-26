// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash (`hy_v4_flash`) Host CPU Cold-Expert MoE Runtime (2-Tier `GpuExpertPool` offload).
// Supports:
//   - VTQ 1.0 (`VTQ_T2..T5`): delegates to the NUMA-aware persistent AVX2+FMA+F16C `ds41` Vtq3Fast/Vtq2Fast
//     worker pool when `CX_ENABLE_DS41=1`, with standalone portable AVX2 fallback when disabled.
//   - Standard GGUF (`Q4_K`, `Q8_0`, `BF16`, `F16`, `F32`) and FITQ 1.0 (`FITQ_T2..T5`):
//     multi-threaded AVX2+FMA host execution via `vx::quant::dequant_row()` with exact Hy4.1-flash
//     clamped SwiGLU (`min(g, 10.0f)` and `clamp(u, -10.0f, 10.0f)`).
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/ggml_types.h"

namespace vx::hy4 {

struct Hy4CpuExpertJob {
  // Either a single contiguous packed [W1, W3, W2] slab (VTQ canonical/fast), OR three independent matrix pointers.
  const uint8_t* w_gate = nullptr;
  const uint8_t* w_up = nullptr;
  const uint8_t* w_down = nullptr;
  uint32_t gate_type = 0;
  uint32_t up_type = 0;
  uint32_t down_type = 0;
  const int32_t* toks = nullptr;  // [n_tok] row indices in [0, M)
  const float* wts = nullptr;     // [n_tok] routing weights (already scaled by routed_scaling_factor)
  int n_tok = 0;
  // Optional pre-packed NUMA/slab handle (for VTQ fast path)
  const uint8_t* packed_vtq_slab = nullptr;
  const void* ds41_striped_ptr = nullptr;
};

// Execute `n_jobs` cold experts on host CPU for latent input `x_f32 [M, dim]` (and optional `x_f16 [M, dim]`
// for VTQ AVX2 fast path), accumulating weighted outputs into `y_f32 [M, dim]`.
// Applies exact Hy4.1-flash clamped SwiGLU when `swiglu_limit > 0`:
//   g = min(g, swiglu_limit); u = clamp(u, -swiglu_limit, swiglu_limit); mid = silu(g) * u.
void run_hy4_cold_experts_cpu(const float* x_f32,
                              const uint16_t* x_f16,
                              int M,
                              const Hy4CpuExpertJob* jobs,
                              int n_jobs,
                              int dim,
                              int inter_dim,
                              float swiglu_limit,
                              float* y_f32_out,
                              bool accumulate = true,
                              int num_threads = 0);

// Reference single-expert CPU FP32 evaluation (used by `hy4_model_engram_fixture` & synthetic checks).
void run_hy4_single_expert_ref_f32(const float* x_row,
                                   float route_weight,
                                   const uint8_t* w_gate, uint32_t gate_type,
                                   const uint8_t* w_up, uint32_t up_type,
                                   const uint8_t* w_down, uint32_t down_type,
                                   int dim, int inter_dim, float swiglu_limit,
                                   float* y_accum_row);

}  // namespace vx::hy4
