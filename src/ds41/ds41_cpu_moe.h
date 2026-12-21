#pragma once
// Persistent EPYC AVX2+FMA+F16C multi-threaded cold-expert MoE accelerator for VoltaXceed DeepSeek-V4.1.
// Supports ALL 6 VTQ 1.0 tiers (VTQ_T2..T5, 128-element E8-trellis superblocks via 32-MAC/inst _mm256_maddubs_epi16),
// 0-conversion Raw Safetensors MXFP4_BLK32, and legacy NVFP3_BLK32 across up to 8 NUMA nodes (MPOL_BIND).
#include <cstddef>
#include <cstdint>

#include "ds41/vxds_format.h"

namespace vx::ds41 {

static constexpr int kMaxNumaShards = 8;

// Pre-decoded 0-ULP bit-exact VTQ_T3 CPU cold-expert block metadata (8 B per 128-weight block).
// Each row stores [uint8_t nib[n_vtq * 64]] (64B-aligned packed 4-bit idx4 for st0/1 and st2/3)
// followed by [Vtq3FastMeta meta[n_vtq]], padded to a 64B multiple.
struct Vtq3FastMeta {
  float d_half;
  uint16_t sb1;
  uint16_t sgn;
};
static_assert(sizeof(Vtq3FastMeta) == 8);

inline constexpr size_t vtq3_fast_row_bytes(int k_dim) {
  const size_t n_vtq = static_cast<size_t>(k_dim / 128);
  return ((n_vtq * 64ULL + n_vtq * sizeof(Vtq3FastMeta) + 63ULL) & ~63ULL);
}

// Optional row-striped NUMA-local cold expert layout (each shard s lives strictly on OS NUMA node s via MPOL_BIND).
// Eliminates cross-socket Infinity Fabric traffic and Linux MPOL_INTERLEAVE single-node collapse when page cache is full.
struct NumaStripedSlab {
  int n_shards = 0;       // 0 = contiguous `slab` fallback; 1..kMaxNumaShards = row-striped per NUMA node
  bool vtq3_fast = false; // true => w1/w3/w2 hold 0-ULP pre-decoded Vtq3Fast rows
  const uint8_t* w1[kMaxNumaShards] = {};
  const uint8_t* w3[kMaxNumaShards] = {};
  const uint8_t* w2[kMaxNumaShards] = {};
};

// Returns true when this build has AVX2 Vtq3Fast kernels enabled.
bool cpu_moe_supports_vtq3_fast();

// Returns true when compact 50 B canonical VTQ_T3 rows with in-register AVX2 decode are used (DEFAULT ON;
// saves 30.6% DDR4 bandwidth, ~87 GiB host RAM, and eliminates evicted-mmap cold page faults).
// Set VXDS_CPU_VTQ3_COMPACT=0 to force 72 B pre-decoded Vtq3Fast rows.
bool cpu_moe_use_vtq3_compact();

// Convert `n_rows` canonical VTQ_T3 rows (`(k_dim / 128) * 50 B` each) into 0-ULP pre-decoded Vtq3Fast rows.
void pack_vtq3_canon_rows_to_fast(const uint8_t* src_canon, uint8_t* dst_fast, int n_rows, int k_dim);

struct CpuColdExpertJob {
  const uint8_t* slab = nullptr;  // packed [W1, W3, W2] in host DDR4 (VTQ_T2..T5, MXFP4_BLK32, or NVFP3_BLK32)
  const int32_t* toks = nullptr;  // token indices in [0, M)
  const float* wts = nullptr;     // routing weights (already includes routed_scaling_factor)
  int n_tok = 0;                  // number of tokens routed to this expert
  const NumaStripedSlab* striped = nullptr;  // optional NUMA-striped slices (100% local DDR4 reads)
};

// Persistent physical-core pinned worker pool (zero per-layer thread creation, 0% idle CPU).
// Default thread count = physical cores across allowed NUMA nodes (reserving 1-2 cores/node for GPU/HTTP workers),
// overridable via VXDS_CPU_THREADS.
int cpu_moe_num_threads();

// Active NUMA shard topology detected by CpuMoePool (1..kMaxNumaShards) and strict MPOL_BIND arena allocator.
int cpu_moe_num_numa_nodes();
int cpu_moe_numa_node_id(int shard_idx);
void* cpu_moe_alloc_numa(size_t bytes, int numa_node_id);
void cpu_moe_enable_thp_deferred(void* ptr, size_t bytes);
void cpu_moe_free_numa(void* ptr, size_t bytes);

// Max token-multiplicity per cold expert routed to CPU AVX2 (default 24, overridable via VXDS_CPU_COLD_MAX_NT).
// Set VXDS_CPU_COLD_MAX_NT=0 to force 100% GPU PCIe H2D path.
int cpu_moe_max_nt();

// Execute a batch of `n_jobs` cold experts on host CPU using AVX2+FMA+F16C:
//   x_f16_host:       [M, dim] IEEE FP16 activations on host
//   y_f32_out:        [M, dim] FP32 output buffer on host
//   reuse_x_prequant: when true and called back-to-back on the exact same VTQ x_f16_host buffer
//                     (e.g. mixed-tier VTQ_T3 + VTQ_T2 cold buckets), skips redundant Phase-0 R64 pre-quant.
void run_cold_experts_cpu_avx2(const uint16_t* x_f16_host, int M,
                               const CpuColdExpertJob* jobs, int n_jobs,
                               DType dtype, int dim, int inter_dim, float swiglu_limit,
                               float* y_f32_out, bool accumulate = false,
                               double* imp_mid_accum = nullptr,
                               bool reuse_x_prequant = false);

// Runtime-controllable W2 INT8 activation quantization flag (0 = 0-ULP lossless FP32/Q14, 1 = fast Q8 decode).
void set_runtime_w2_q8(int enabled);
bool get_runtime_w2_q8();

// Fast AVX2+F16C host vector helpers for Local/Remote EP-Aux FP32/FP16 accumulation (compiled with -mavx2 -mf16c).
void vec_add_f32_avx2(float* dst, const float* src, size_t n);
void vec_f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n);
void vec_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n);
void vec_add_f16_to_f32_avx2(float* dst, const uint16_t* src, size_t n);

}  // namespace vx::ds41
