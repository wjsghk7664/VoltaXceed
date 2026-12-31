#pragma once
// Persistent EPYC AVX2+FMA+F16C multi-threaded cold-expert MoE accelerator for VoltaXceed DeepSeek-V4.1.
// Supports ALL 6 VTQ 1.0 tiers (VTQ_T2..T5, 128-element E8-trellis superblocks via 32-MAC/inst _mm256_maddubs_epi16),
// 0-conversion Raw Safetensors MXFP4_BLK32, and legacy NVFP3_BLK32 across up to 8 NUMA nodes (MPOL_BIND).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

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

// Pre-decoded 0-ULP bit-exact VTQ_T2 CPU cold-expert block metadata (8 B per 128-weight block -> 40 B total / 128 weights).
// Each row stores [uint8_t codes[n_vtq * 32]] (32B-aligned packed 4x2-bit parity-resolved u[ST=0..3])
// followed by [Vtq2FastMeta meta[n_vtq]], padded to a 64B multiple.
struct Vtq2FastMeta {
  uint16_t d_f16;
  uint16_t s0_bits;
  uint16_t s1_bits;
  uint16_t sgn_bits;
};
static_assert(sizeof(Vtq2FastMeta) == 8);

inline constexpr size_t vtq2_fast_row_bytes(int k_dim) {
  const size_t n_vtq = static_cast<size_t>(k_dim / 128);
  return ((n_vtq * 32ULL + n_vtq * sizeof(Vtq2FastMeta) + 63ULL) & ~63ULL);
}

// Optional row-striped NUMA-local cold expert layout (each shard s lives strictly on OS NUMA node s via MPOL_BIND).
// Eliminates cross-socket Infinity Fabric traffic and Linux MPOL_INTERLEAVE single-node collapse when page cache is full.
struct NumaStripedSlab {
  int n_shards = 0;       // 0 = contiguous `slab` fallback; 1..kMaxNumaShards = row-striped per NUMA node
  bool vtq3_fast = false; // true => w1/w3/w2 hold 0-ULP pre-decoded Vtq3Fast rows
  bool vtq2_fast = false; // true => w1/w3/w2 hold 0-ULP pre-decoded Vtq2Fast40 rows
  const uint8_t* w1[kMaxNumaShards] = {};
  const uint8_t* w3[kMaxNumaShards] = {};
  const uint8_t* w2[kMaxNumaShards] = {};
};

// Returns true when this build has AVX2 Vtq3Fast kernels enabled.
bool cpu_moe_supports_vtq3_fast();

// Returns true when this build has AVX2 Vtq2Fast40 kernels enabled.
bool cpu_moe_supports_vtq2_fast();

// Returns true when 512-bit ZMM AVX-512 VNNI kernels are active on this CPU
// (auto-enabled on zero-downclock AVX512_BF16 CPUs such as Sapphire Rapids / Zen 4+,
// overridable via VXDS_CPU_ZMM=0|1 and disabled by VXDS_CPU_VNNI=0).
bool cpu_moe_supports_avx512_zmm_fast();

// Returns true when compact 50 B canonical VTQ_T3 rows with in-register AVX2 decode are explicitly forced
// via VXDS_CPU_VTQ3_COMPACT=1 (or when auto RAM-aware Vtq3Fast falls back on tight-RAM hosts).
// Set VXDS_CPU_VTQ3_COMPACT=1 to force 50 B canonical rows, or VXDS_CPU_VTQ3_COMPACT=0 to force 72 B Vtq3Fast.
bool cpu_moe_use_vtq3_compact();

// Convert `n_rows` canonical VTQ_T3 rows (`(k_dim / 128) * 50 B` each) into 0-ULP pre-decoded Vtq3Fast rows.
void pack_vtq3_canon_rows_to_fast(const uint8_t* src_canon, uint8_t* dst_fast, int n_rows, int k_dim);

// Convert `n_rows` canonical VTQ_T2 rows (`(k_dim / 128) * 34 B` each) into 0-ULP pre-decoded Vtq2Fast40 rows.
void pack_vtq2_canon_rows_to_fast(const uint8_t* src_canon, uint8_t* dst_fast, int n_rows, int k_dim);

struct CpuColdExpertJob {
  const uint8_t* slab = nullptr;  // packed [W1, W3, W2] in host DDR4 (VTQ_T2..T5, MXFP4_BLK32, or NVFP3_BLK32)
  const int32_t* toks = nullptr;  // token indices in [0, M)
  const float* wts = nullptr;     // routing weights (already includes routed_scaling_factor)
  int n_tok = 0;                  // number of tokens routed to this expert
  const NumaStripedSlab* striped = nullptr;  // optional NUMA-striped slices (100% local DDR4 reads)
  DType dtype = DType::MXFP4_BLK32;          // per-job dtype used by run_cold_experts_mixed_vtq_cpu_avx2
};

// Persistent physical-core pinned worker pool (zero per-layer thread creation, 0% idle CPU).
// Default thread count = physical cores across allowed NUMA nodes (reserving 1-2 cores/node for GPU/HTTP workers),
// overridable via VXDS_CPU_THREADS.
int cpu_moe_num_threads();

// Active NUMA shard topology detected by CpuMoePool (1..kMaxNumaShards) and strict MPOL_BIND arena allocator.
int cpu_moe_num_numa_nodes();
int cpu_moe_numa_node_id(int shard_idx);
int cpu_moe_detect_pci_numa_node(const char* pci_bus_id);
int cpu_moe_socket_numa_nodes(int base_numa_node, int* out_nodes, int max_nodes);
bool cpu_moe_pin_current_thread_to_numa(int numa_node_id);
bool cpu_moe_pin_current_thread_to_numa_smt_or_any(int numa_node_id);
void cpu_moe_memcpy_nt(void* dst, const void* src, size_t n);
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

// Execute a mixed-tier VTQ batch (`VTQ_T2..T5`, fast or canonical, striped or contiguous) in ONE single
// CpuMoePool dispatch: shares ONE Phase-0 R_64 activation prequant, ONE Phase-1 W1/W3 pass, ONE Phase-3
// mid R_64 quant pass, and ONE Phase-2 W2 pass across all VTQ tiers (eliminates 2x 64-thread barriers/layer!).
// Every job in `jobs[0..n_jobs-1]` MUST carry its VTQ tier in `job.dtype`.
void run_cold_experts_mixed_vtq_cpu_avx2(const uint16_t* x_f16_host, int M,
                                         const CpuColdExpertJob* jobs, int n_jobs,
                                         int dim, int inter_dim, float swiglu_limit,
                                         float* y_f32_out, bool accumulate = false,
                                         double* imp_mid_accum = nullptr,
                                         bool reuse_x_prequant = false);

// Runtime-controllable W2 INT8 activation quantization flag (0 = 0-ULP lossless FP32/Q14, 1 = fast Q8 decode).
void set_runtime_w2_q8(int enabled);
bool get_runtime_w2_q8();

// Fast AVX2+F16C host vector helpers for Local/Remote EP-Aux FP32/FP16 accumulation (compiled with -mavx2 -mf16c).
void vec_add_f32_avx2(float* dst, const float* src, size_t n);
// Multi-threaded AVX2 FP32 accumulation for large prefill buffers (n >= 1M floats = 4 MiB; falls back inline below).
void vec_add_f32_avx2_mt(float* dst, const float* src, size_t n);
void vec_f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n);
void vec_f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n);
void vec_add_f16_to_f32_avx2(float* dst, const uint16_t* src, size_t n);

// Deferred host CPU cold-expert work unit collected per rank/stage and executed uniformly across PP/TP/super-chunk.
struct DeferredColdGroup {
  int expert = 0;
  const uint8_t* slab = nullptr;
  const NumaStripedSlab* striped = nullptr;
  DType dtype = DType::MXFP4_BLK32;
  int n_inline = 0;
  int32_t s_toks[16] = {};
  float s_wts[16] = {};
  std::vector<int32_t> toks;
  std::vector<float> wts;

  int n_tok() const { return toks.empty() ? n_inline : static_cast<int>(toks.size()); }
  const int32_t* tok_data() const { return toks.empty() ? s_toks : toks.data(); }
  const float* wt_data() const { return wts.empty() ? s_wts : wts.data(); }
};

inline constexpr int kNumCpuColdBuckets = 8;
inline constexpr DType kCpuColdBucketDtypes[kNumCpuColdBuckets] = {
    DType::MXFP4_BLK32, DType::NVFP3_BLK32,
    DType::VTQ_T2,      DType::VTQ_T25,
    DType::VTQ_T3,      DType::VTQ_T35,
    DType::VTQ_T4,      DType::VTQ_T5,
};

inline int cpu_cold_dtype_bucket(DType dt) {
  switch (dt) {
    case DType::MXFP4_BLK32: return 0;
    case DType::NVFP3_BLK32: return 1;
    case DType::VTQ_T2:      return 2;
    case DType::VTQ_T25:     return 3;
    case DType::VTQ_T3:      return 4;
    case DType::VTQ_T35:     return 5;
    case DType::VTQ_T4:      return 6;
    case DType::VTQ_T5:      return 7;
    default:                 return 0;
  }
}

// Sort, bucket by expert dtype, and execute all deferred CPU cold groups into `y_f32_out`.
// Returns the exact number of executed groups (0 iff `groups` is empty or has no positive-token jobs).
// Caller MUST check the return count > 0 before uploading/accumulating `y_f32_out` onto GPU.
inline size_t run_deferred_cpu_cold_groups(const uint16_t* x_f16_host, int M,
                                           std::vector<DeferredColdGroup>& groups,
                                           int dim, int inter_dim, float swiglu_limit,
                                           float* y_f32_out, bool initial_accumulate = false,
                                           double* imp_mid_accum = nullptr) {
  if (groups.empty() || !x_f16_host || !y_f32_out || M <= 0) return 0;
  std::sort(groups.begin(), groups.end(),
            [](const DeferredColdGroup& a, const DeferredColdGroup& b) { return a.expert < b.expert; });
  thread_local std::vector<CpuColdExpertJob> jobs_by_dt[kNumCpuColdBuckets];
  for (int di = 0; di < kNumCpuColdBuckets; ++di) jobs_by_dt[di].clear();
  size_t total_jobs = 0;
  for (size_t i = 0; i < groups.size(); ++i) {
    const int nt = groups[i].n_tok();
    if (nt <= 0) continue;
    CpuColdExpertJob jb{groups[i].slab, groups[i].tok_data(), groups[i].wt_data(), nt,
                        groups[i].striped, groups[i].dtype};
    jobs_by_dt[cpu_cold_dtype_bucket(groups[i].dtype)].push_back(jb);
    ++total_jobs;
  }
  if (total_jobs == 0) return 0;
  bool acc = initial_accumulate;
  // Non-VTQ buckets (MXFP4_BLK32 = 0, NVFP3_BLK32 = 1) run separately.
  for (int di = 0; di < 2; ++di) {
    if (jobs_by_dt[di].empty()) continue;
    const DType dt_b = kCpuColdBucketDtypes[di];
    run_cold_experts_cpu_avx2(x_f16_host, M, jobs_by_dt[di].data(), static_cast<int>(jobs_by_dt[di].size()),
                              dt_b, dim, inter_dim, swiglu_limit,
                              y_f32_out, acc, imp_mid_accum, false);
    acc = true;
  }
  // Wave G.2 Single-Dispatch Mixed-Tier VTQ: execute ALL VTQ tiers (VTQ_T2..T5, fast or canonical) in ONE
  // single CpuMoePool dispatch, ordered by (bucket, expert) for 0-ULP bit-exact parity with separate calls!
  int vtq_buckets_used = 0;
  int single_vtq_di = -1;
  size_t total_vtq_jobs = 0;
  for (int di = 2; di < kNumCpuColdBuckets; ++di) {
    if (!jobs_by_dt[di].empty()) {
      ++vtq_buckets_used;
      single_vtq_di = di;
      total_vtq_jobs += jobs_by_dt[di].size();
    }
  }
  if (vtq_buckets_used == 1) {
    const DType dt_b = kCpuColdBucketDtypes[single_vtq_di];
    run_cold_experts_cpu_avx2(x_f16_host, M, jobs_by_dt[single_vtq_di].data(),
                              static_cast<int>(jobs_by_dt[single_vtq_di].size()),
                              dt_b, dim, inter_dim, swiglu_limit,
                              y_f32_out, acc, imp_mid_accum, false);
  } else if (vtq_buckets_used > 1) {
    thread_local std::vector<CpuColdExpertJob> mixed_vtq_jobs;
    mixed_vtq_jobs.clear();
    mixed_vtq_jobs.reserve(total_vtq_jobs);
    for (int di = 2; di < kNumCpuColdBuckets; ++di) {
      if (!jobs_by_dt[di].empty()) {
        mixed_vtq_jobs.insert(mixed_vtq_jobs.end(), jobs_by_dt[di].begin(), jobs_by_dt[di].end());
      }
    }
    run_cold_experts_mixed_vtq_cpu_avx2(x_f16_host, M, mixed_vtq_jobs.data(),
                                        static_cast<int>(mixed_vtq_jobs.size()),
                                        dim, inter_dim, swiglu_limit,
                                        y_f32_out, acc, imp_mid_accum, false);
  }
  return total_jobs;
}

}  // namespace vx::ds41
