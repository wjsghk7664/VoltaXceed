#pragma once
namespace axd::cli {
// Runs the full sm_86 CUDA + 8-wide AVX2 + 3-Way Hybrid + B=16 Tree Speculative verification suite.
// Returns 0 on 100% PASS, non-zero on any failure.
int run_gpu_kcheck(int device);
}  // namespace axd::cli
