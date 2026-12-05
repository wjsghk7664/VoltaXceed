#pragma once
// Load-time format acceptance checks for S3 MoE execution paths: every S3 path that may read a routed expert's
// gate / up / down tensor at run time declares whether it can decode that format. Unlike precision-grade filtering in
// the kernel registry (checked at graph capture or prefill initialization), S3 runtime paths dispatch decoders by
// format dynamically, so an unsupported format would otherwise fail only during the first window (worker exception on
// the CPU lane, or NaN fallback output on the GPU). Specifically guards custom layouts such as NL3 (51-53) and
// lane-interleaved L4 formats (48-50) unless a row decoder is wired into that path.
#include <cstdint>

#include "kern/expert_lane_layout.h"
#include "offload/cpu_lane.h"
#include "quant/dequant.h"

namespace vx::offload::accept {

// CPU lane: delegates to CpuLane::accepts - fast SIMD kernel or scalar fallback (quant::dequant_row) for standard
// formats, NL3 gate / up via dequant_row_l4, and lane-interleaved L4 formats refused (rows not gathered on host).
inline bool cpu_gate_up(uint32_t t) { return CpuLane::accepts(t, CpuLane::Role::GateUp); }
inline bool cpu_down(uint32_t t) { return CpuLane::accepts(t, CpuLane::Role::Down); }
// GPU fallback (offload/moe_stage_gpu.cuh): deq32_rt covers dequant_supported formats (kern/ops.cuh); lane-interleaved
// L4 gate / up rows are staged back to canonical row layout first; NL3 gate / up decodes via nl3::deq32 on staged
// L4 rows.
inline bool gpu_fallback_gate_up(uint32_t t) {
  const int ty = static_cast<int>(t);
  return quant::dequant_supported(t) || kern::lane::is_lane(ty) || kern::lane::is_nl3(ty) || kern::lane::is_nl4(ty);
}
inline bool gpu_fallback_down(uint32_t t) { return quant::dequant_supported(t); }

}  // namespace vx::offload::accept
