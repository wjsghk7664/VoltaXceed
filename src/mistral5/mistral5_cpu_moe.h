#pragma once
// High-performance AVX2 CPU MoE expert execution module for VoltaXceed's Mistral 5
// (NemoChonk-Nano-95B) S3 offload engine.
//
// Host-only header (no CUDA includes). Supports all 6 canonical VTQ 1.0 formats
// (GGUF types 64..69: VTQ_T2..VTQ_T5), ungated 2-matrix latent-space experts
// (up [exp_ff, D_lat] -> clamped_relu2 -> down [D_lat, exp_ff]), sub-expert
// fine-grained 2-phase work-stealing parallelism, exact ReLU^2 zero-block skipping,
// and NUMA-interleaved THP memory allocation on Linux.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace vx::mistral5 {

struct CpuMoeTask {
  const uint8_t* up_raw = nullptr;    // [exp_ff, D_lat] canonical VTQ
  const uint8_t* down_raw = nullptr;  // [D_lat, exp_ff] or [exp_ff, D_lat] (when w_dn_neuron_major) canonical VTQ
  int vtype_up = 0;
  int vtype_down = 0;
  int cell_start = 0;                 // slice into cell_rows / cell_w: [cell_start, cell_end)
  int cell_end = 0;
  int exp_ff = 0;                     // 0 = use execute()'s exp_ff; >0 = per-expert ragged ff (multiple of 128)
  bool w_dn_neuron_major = false;     // true => down_raw is Neuron-Major VTQ_NM [exp_ff, D_lat/128]
  int numa_node = -1;                 // preferred OS NUMA node owning up_raw/down_raw (-1 = interleaved/any)
};

// RAII thread affinity guard pinning the calling thread to a specific Linux NUMA node so first-touch
// page faults allocate physical pages on that node even when Docker seccomp blocks SYS_mbind (EPERM).
class M5ScopedNumaPin {
 public:
  explicit M5ScopedNumaPin(int node_id) noexcept;
  ~M5ScopedNumaPin() noexcept;
  M5ScopedNumaPin(const M5ScopedNumaPin&) = delete;
  M5ScopedNumaPin& operator=(const M5ScopedNumaPin&) = delete;
 private:
  uint64_t saved_mask_[16] = {};
  bool active_ = false;
};

class M5CpuMoePool {
 public:
  // gpu_numa_node: preferred NUMA node (-1 = auto); n_threads: 0 = auto (physical cores across sockets, up to 64; override via VX_M5_CPU_THREADS)
  // reserve_copy_cores: true for prefill_only (reserves GPU-local cores for S3CopyPool); false for decode/MTP (uses all physical cores!).
  explicit M5CpuMoePool(int gpu_numa_node = -1, int n_threads = 0, bool reserve_copy_cores = true);
  ~M5CpuMoePool();

  M5CpuMoePool(const M5CpuMoePool&) = delete;
  M5CpuMoePool& operator=(const M5CpuMoePool&) = delete;

  int num_threads() const;
  const std::vector<int>& numa_nodes() const;     // socket NUMA nodes used (for MPOL_INTERLEAVE allocation!)
  const std::vector<std::vector<int>>& package_numa_groups() const;  // NUMA nodes grouped per physical CPU socket
  const std::vector<int>& reserved_cpus() const;  // GPU-local physical CPU IDs reserved for CUDA/main/copy threads

  // Execute all offloaded experts in `tasks[0..n_tasks)` over `z_in [R, D_lat]` and accumulate
  // weighted outputs into `z_out [R, D_lat]` (z_out is zeroed first by this call!).
  // - `use_i8`: true in default mode (AVX2 INT8 VPSIGNB+VPMADDUBSW+VPMADDWD matching GPU VtqAct128);
  //             false in exact/reproducible mode (exact AVX2 FP32 FMA + deterministic task-order reduction!).
  // - `det_order`: when true, accumulate expert outputs in strict task index order (0..n_tasks-1) for reproducibility.
  void execute(const CpuMoeTask* tasks, int n_tasks,
               const int32_t* cell_rows, const float* cell_w,
               const float* z_in, int R, int D_lat, int exp_ff,
               float clamp_c, bool use_i8, bool det_order,
               float* z_out);

  // Utility: allocate 64B-aligned RAM interleaved across socket NUMA nodes (optional MADV_HUGEPAGE via VX_M5_THP=1 on Linux)
  static uint8_t* alloc_numa_interleaved(size_t bytes, const std::vector<int>& nodes);
  static void bind_numa_range(void* base, size_t offset, size_t bytes, int numa_node);
  static void bind_numa_interleaved_range(void* base, size_t offset, size_t bytes, const std::vector<int>& nodes);
  static void free_numa_interleaved(uint8_t* ptr, size_t bytes);
  // Runtime-dispatched AVX2 non-temporal stream memcpy (for S3CopyPool inside .cu units).
  static void nt_memcpy(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::mistral5
