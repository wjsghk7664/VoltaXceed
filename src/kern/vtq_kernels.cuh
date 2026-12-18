#pragma once
// Lightweight VTQ common helpers header (zero __global__ kernels).
// Heavy VTQ kernel families live in separate No-RDC translation units:
//   - vtq_dense_gemv.cuh  -> src/gpu/engine_dense_gemv_{store,inject*,combine}.cu
//   - vtq_expert_f32.cuh  -> src/gpu/engine_dense_expert.cu
//   - vtq_hc3.cuh         -> src/gpu/engine_hc3_expert.cu
#include "kern/vtq_common.cuh"
