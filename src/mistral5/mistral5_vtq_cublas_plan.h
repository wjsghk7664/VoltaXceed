#pragma once
// Pure C++20 policy & tile-execution helpers for Mistral 5 Volta Tensor Core cuBLAS VTQ prefill.
// Host-safe (zero CUDA runtime dependency) so both mistral5_kernels.cu and host unit tests
// exercise the exact same allocation sizing and partial-tile failure logic.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vx::mistral5 {

// Compute the sequence of FP16 weight-scratch allocation sizes (in __half elements) to try
// for a requested `want_elems` expert weight slab.
//
// Invariant (P1-01):
// - Always attempts `target = min(want_elems, max_elems)` first whenever `want_elems > 0`,
//   even when `target < shrink_floor` (e.g. D_lat=768, ff_e=4096 => 3,145,728 elems or
//   D_lat=1536, ff_e=2048 => 3,145,728 elems).
// - Only applies `shrink_floor` as the lower bound when shrinking a failed larger request.
inline std::vector<size_t> m5_vtq_cublas_w_alloc_try_sizes(
    size_t want_elems,
    size_t max_elems = 32ULL * 1024ULL * 1024ULL,
    size_t shrink_floor = 4ULL * 1024ULL * 1024ULL) {
  std::vector<size_t> sizes;
  if (want_elems == 0 || max_elems == 0) return sizes;
  const size_t target = std::min(want_elems, max_elems);
  const size_t floor_elems = std::max<size_t>(1, shrink_floor);
  sizes.push_back(target);
  if (target <= floor_elems) return sizes;
  size_t next = target >> 1;
  while (next >= floor_elems) {
    if (next < sizes.back()) sizes.push_back(next);
    next >>= 1;
  }
  if (sizes.back() > floor_elems) {
    sizes.push_back(floor_elems);
  }
  return sizes;
}

// Execute tiled cuBLAS VTQ Down-projection GEMM + weighted scatter-add across `[0, nc)`.
//
// Invariant (P0-01):
// - For each tile `[c0, c0 + cb_n)`, `run_tile_gemm(c0, cb_n)` MUST succeed before
//   `scatter_tile(c0, cb_n)` is invoked.
// - `*out_done_cells` (if non-null) is always updated to the exact count of cells already
//   scattered into `d_z_out`. On a mid-expert GEMM failure at tile `c0 > 0`, returns `false`
//   with `*out_done_cells == c0` so callers fallback-execute ONLY `[c0, nc)` and NEVER
//   double-accumulate `[0, c0)`.
template <typename RunTileGemmFn, typename ScatterTileFn>
inline bool m5_vtq_cublas_down_exec_tiles(int nc, int nc_tile,
                                          RunTileGemmFn&& run_tile_gemm,
                                          ScatterTileFn&& scatter_tile,
                                          int* out_done_cells = nullptr) {
  if (out_done_cells) *out_done_cells = 0;
  if (nc <= 0 || nc_tile <= 0) return false;
  int done = 0;
  for (int c0 = 0; c0 < nc; c0 += nc_tile) {
    const int cb_n = std::min(nc_tile, nc - c0);
    if (!run_tile_gemm(c0, cb_n)) {
      if (out_done_cells) *out_done_cells = done;
      return false;
    }
    scatter_tile(c0, cb_n);
    done = c0 + cb_n;
    if (out_done_cells) *out_done_cells = done;
  }
  return true;
}

}  // namespace vx::mistral5
