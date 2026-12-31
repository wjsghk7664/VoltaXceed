#pragma once
// Unified Cross-Architecture Dense/VLM Split Planner & Multi-GPU Topology Selector
// (Volta sm_70 / Ampere sm_80-86 / Ada sm_89 / Blackwell sm_100-121a).
//
// Combines:
//   1. Heterogeneous Multi-GPU Pipeline Parallelism (`RankRoute` + 2-Pass Capacity x BW DP)
//   2. Tensor Parallelism (`TP=2` & `TP=4` Full-VRAM per-GPU sharding + asymmetric TP=2 KV/split planning)
//   3. Auto Multi-GPU Topology Selection (`select_optimal_gpu_topology`, `build_serving_topology_plan`)
//   4. 3-Way + VRAM-Gated GeGLU Sparse Hybrid Offload + WDDM physical VRAM / commit guards
//   5. Dynamic Paged KV + Auto Context Length Recommendation (`resolve_auto_context_and_paged_pool`)
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arch/rank_route.h"
#include "core/error.h"
#include "core/kv_mode.h"
#include "dense/model/dense_model.h"
#include "probe/probe.h"

namespace axd::plan {

enum class ParallelPref : uint8_t {
  Auto = 0,
  TensorParallel = 1,
  Pipeline = 2,
};

enum class TpLinkMode : uint8_t {
  Auto = 0,
  P2P = 1,
  PcieP2P = 2,
  Host = 3,
};

inline ParallelPref parse_parallel_pref(std::string_view s) {
  if (s == "auto" || s.empty()) return ParallelPref::Auto;
  if (s == "tp" || s == "tp2" || s == "tp4" || s == "tensor") return ParallelPref::TensorParallel;
  if (s == "pp" || s == "pipeline" || s == "split") return ParallelPref::Pipeline;
  vx::fail("Unknown --parallel '{}' (expected auto, tp, pp, or split)", s);
}

inline TpLinkMode parse_tp_link_mode(std::string_view s) {
  if (s == "auto" || s.empty()) return TpLinkMode::Auto;
  if (s == "p2p" || s == "nvlink") return TpLinkMode::P2P;
  if (s == "pcie" || s == "pcie-p2p") return TpLinkMode::PcieP2P;
  if (s == "host" || s == "ring") return TpLinkMode::Host;
  vx::fail("Unknown --tp-link '{}' (expected auto, p2p, pcie, or host)", s);
}

inline void validate_parallel_devices(ParallelPref parallel_pref,
                                      std::span<const int> devices,
                                      std::string_view context) {
  if (parallel_pref == ParallelPref::TensorParallel) {
    const size_t n = devices.size();
    bool distinct = (n == 2 || n == 4);
    for (size_t i = 0; distinct && i < n; ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (devices[i] == devices[j]) distinct = false;
      }
    }
    if (!distinct) {
      vx::fail("{}: --parallel tp requires 2 or 4 distinct GPUs (e.g. --devices 0,1 or 0,1,2,3), got {} device(s)",
               context, n);
    }
  }
}

inline bool model_heads_tp_compatible(const model::DenseModelSpec& m, int world) noexcept {
  if (m.layers.empty() || (world != 2 && world != 4)) return false;
  for (const auto& ls : m.layers) {
    if (ls.n_head < world || (ls.n_head % world) != 0) return false;
    const int nh_l = ls.n_head / world;
    const int gqa = (ls.n_head_kv > 0) ? (ls.n_head / ls.n_head_kv) : 0;
    const bool kv_even = (ls.n_head_kv >= world) && ((ls.n_head_kv % world) == 0);
    if (ls.n_head_kv < 1 || (ls.n_head % ls.n_head_kv) != 0 ||
        (!kv_even && (nh_l % gqa) != 0 && (gqa % nh_l) != 0)) {
      return false;
    }
  }
  return true;
}

inline bool model_heads_tp2_compatible(const model::DenseModelSpec& m) noexcept {
  return model_heads_tp_compatible(m, 2);
}

struct HardwareEnvelope {
  std::string gpu_name = "NVIDIA GeForce RTX 3060 (sm_86)";
  int cc_major = 8;
  int cc_minor = 6;
  bool is_wddm = true;
  bool is_unified = false;  // Unified-memory GPU (e.g. DGX Spark GB10 sm_121a)
  uint64_t vram_total_bytes = 12ull * 1024 * 1024 * 1024;
  uint64_t vram_free_bytes = 11500ull * 1024 * 1024;
  uint64_t host_ram_avail_bytes = 46ull * 1024 * 1024 * 1024;
  double gddr_bw_gbs = 328.0;
  double pcie_h2d_bw_gbs = 13.0;
  double cpu_avx2_bw_gbs = 50.0;   // Effective Dual-Memory-Die NUMA + vpmaddubsw INT8 AVX2 BW
  int cpu_workers = 12;            // DRAM-local physical cores (e.g. 12 on 2970WX Nodes {0, 2})
  int cpu_total_phys_cores = 12;   // ALL physical cores (e.g. 24 on 2970WX for M >= 3 compute-bound AVX2!)
  std::vector<int> active_numa_nodes;  // Memory-controller NUMA nodes selected for striping (e.g. {0, 2} on 2970WX)
};

struct DeviceHint {
  int device = 0;
  std::string name;
  int cc_major = 8;
  int cc_minor = 6;
  int sm_count = 0;
  bool is_wddm = false;
  uint64_t vram_total_bytes = 0;
  uint64_t vram_free_bytes = 0;
  double gddr_bw_gbs = 0.0;
};

struct DeviceStageBudget {
  int device = 0;
  int layer_begin = 0;
  int layer_end = 0;
  uint64_t usable_vram_bytes = 0;
  uint64_t kv_vram_bytes = 0;
  uint64_t workspace_vram_bytes = 0;
  uint64_t weight_vram_bytes = 0;
  uint64_t overflow_ram_bytes = 0;
  double est_stage_ms = 0.0;
  vx::arch::RankRoute route;
};

struct PlanOptions {
  int max_context = 8192;
  int max_slots = 1;                     // Number of concurrent KV cache slots (1..32; >1 enables Continuous Batching)
  int paged_kv_pool_tokens = 0;          // 0 = auto dynamic paged KV pool when max_slots > 1; >0 = explicit total pool tokens
  int kv_pool_tokens = 0;                // Alias for dynamic paged KV pool tokens (honored when paged_kv_pool_tokens == 0)
  int spec_window_m = 16;
  bool kv_fp8_or_q8 = true;              // Default ON: INT8 KV (+fp16 head scale) rescues ~650+ MiB VRAM!
  bool kv_fp4 = false;                   // NVFP4-E2M1 + FWHT-32 4-bit KV cache (-44.6% VRAM vs INT8, -72% vs FP16!)
  bool kv_q4_fwht = false;               // 4-bit FWHT-128 KV (`--kv-q4`)
  int kv_xq_bits = 0;                    // XQ-KV v2 online mean-centered spherical Lloyd-Max + QJL (`0`=off, `2|3|4`)
  bool unified_global_kv = true;
  std::vector<int> devices;              // Multi-GPU CUDA ordinals (empty/1 = single GPU, 2/4 = TP or PP, >2 = PP)
  std::vector<uint64_t> device_vram_free_bytes; // Optional per-device usable VRAM for multi-GPU planning
  std::vector<DeviceHint> device_hints;  // Optional heterogeneous per-device specs (CC, SM, VRAM, BW, WDDM)
  std::vector<double> gpu_share;         // Optional explicit --gpu-share relative workload weights per device
  ParallelPref parallel_pref = ParallelPref::Auto;
  TpLinkMode tp_link_mode = TpLinkMode::Auto;
  int tp_world = 1;                      // Explicit Tensor-Parallel world size (`1`, `2`, or `4`)
  bool tp_p2p = false;                   // True when verified direct P2P (NVLink or PCIe P2P) is active
  bool tp_nvlink = false;                // True when verified direct NVLink full-mesh is active
  bool tp_keep_full_head_on_rank0 = false; // Retain full [0, n_vocab) LM head on Rank 0 for TP=1 DFlash sharing
  bool drafter_loaded = false;           // True when a file drafter is loaded (decouples drafter reserve from spec_window_m)
  uint64_t drafter_vram_bytes = 160ull * 1024 * 1024;  // Compact 1-2L DFlash2/MTP head or 0 for Suffix/Self-Spec
  uint64_t lora_vram_bytes = 0;                        // Optional VRAM reserve for runtime LoRA adapters
  uint64_t vision_vram_bytes = 0;                      // Optional VRAM reserve for VisionEncoder (--mmproj)
  uint64_t mmproj_vram_bytes = 0;                      // Alias for VisionEncoder VRAM reserve
  uint64_t wddm_margin_bytes = 640ull * 1024 * 1024;   // Single physical GDDR6 guard above NVML free VRAM (no double-count!)
  bool vram_margin_explicit = false;                   // True when user explicitly passed --vram-margin-mb / --wddm-margin-mib
  bool enable_pcie_dma_overlap = true;
  bool enable_cpu_avx2_overlap = true;
  bool enforce_host_ram_preflight = false;  // When true, throw actionable error if host offload exceeds hw.host_ram_avail_bytes
  double dma_share_override = -1.0;
  double cpu_geglu_skip_ratio = 0.0;
};

struct LayerSlicePlan {
  int layer_idx = 0;
  bool attn_in_vram = true;
  bool cpu_gate_in_vram = false;
  int total_ffn_blocks128 = 0;
  int vram_ffn_blocks128 = 0;
  int dma_ffn_blocks128 = 0;
  int cpu_ffn_blocks128 = 0;
  int vram_neurons_override = -1;
  int dma_neurons_override = -1;
  int cpu_neurons_override = -1;

  int vram_neurons() const { return (vram_neurons_override >= 0) ? vram_neurons_override : (vram_ffn_blocks128 * 128); }
  int dma_neurons() const { return (dma_neurons_override >= 0) ? dma_neurons_override : (dma_ffn_blocks128 * 128); }
  int cpu_neurons() const { return (cpu_neurons_override >= 0) ? cpu_neurons_override : (cpu_ffn_blocks128 * 128); }
};

struct SplitPlan {
  HardwareEnvelope hw;
  PlanOptions opts;

  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  std::string tp_link_label = "single-gpu";

  uint64_t usable_vram_budget = 0;
  uint64_t kv_cache_vram_bytes = 0;
  uint64_t naive_kv_cache_bytes = 0;
  uint64_t workspace_vram_bytes = 0;
  uint64_t dma_pingpong_vram_bytes = 0;
  uint64_t drafter_vram_bytes = 0;
  uint64_t mmproj_vram_bytes = 0;

  uint64_t pinned_attn_vram_bytes = 0;
  uint64_t pinned_head_vram_bytes = 0;
  uint64_t static_ffn_vram_bytes = 0;
  uint64_t vram_cpu_gate_router_bytes = 0;
  uint64_t total_vram_used_bytes = 0;

  uint64_t host_pinned_dma_bytes = 0;
  uint64_t host_avx2_ram_bytes = 0;
  uint64_t host_avx2_active_bytes = 0;
  uint64_t host_embd_ple_bytes = 0;

  int attn_layers_in_vram = 0;
  double ffn_vram_ratio = 0.0;
  double ffn_dma_ratio = 0.0;
  double ffn_cpu_ratio = 0.0;

  double est_gpu_compute_ms = 0.0;
  double est_pcie_dma_ms = 0.0;
  double est_cpu_avx2_ms = 0.0;
  double est_draft_ms = 0.0;
  double est_ar_step_ms = 0.0;
  double est_verify_step_ms = 0.0;
  double est_ar_tok_s = 0.0;
  double est_spec_prose_tok_s = 0.0;
  double est_spec_code_tok_s = 0.0;
  double est_prefill_tok_s = 0.0;

  std::vector<LayerSlicePlan> layers;
  std::vector<int> layer_device;
  std::vector<DeviceStageBudget> per_device_budgets;
  vx::arch::ClusterRouteSummary route_summary;
  int paged_kv_global_blocks = 0;
  int paged_kv_swa_blocks = 0;
  int kv_pool_tokens = 0;
};

struct GpuCandidate {
  int device_id = 0;
  std::string name;
  int cc_major = 8;
  int cc_minor = 6;
  int sm_count = 0;
  uint64_t vram_total_bytes = 0;
  uint64_t vram_free_bytes = 0;
  double hbm_bw_gbs = 0.0;
  double pcie_h2d_bw_gbs = 12.0;
  bool is_wddm = false;
};

struct GpuPairLink {
  int dev_a = 0;
  int dev_b = 1;
  bool p2p_supported = false;
  bool p2p_atomic = false;
  bool nvlink_active = false;
  int nvlink_lanes = 0;
  double p2p_bi_gbs = 0.0;
  vx::probe::PairTopo topo = vx::probe::PairTopo::Sys;
};

struct TopologySelection {
  std::vector<int> devices;
  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  std::string link_label = "single-gpu";
  std::string reason;
};

struct ServingTopologyPlan {
  int tp_world = 1;
  bool tp_p2p = false;
  bool tp_nvlink = false;
  int max_slots = 1;
  int dflash_slots = 0;
  int batch_spec_m_cap = 32;
  bool use_batched_spec = true;
  bool prefer_q4_kv_hint = false;
  std::string summary;
};

enum class DrafterTopologyKind {
  AutoLegacy = 0,  // Infers TP=2/TP=4 shardable DFlash when 0 < drafter_vram_tpW < drafter_vram_tp1
  None = 1,
  Companion = 2,   // Rank-0 AR Companion drafter (never shards, never needs full Rank-0 target head)
  DFlashTp1 = 3,   // Unshardable or DFLASH_TP1=1 DFlash (needs Rank-0 full head in TP=2/TP=4)
  DFlashTp2 = 4,   // Shardable at TP=2 only (shards at TP=2 with P2P; needs Rank-0 full DFlash + full head at TP=4)
  DFlashTp4 = 5,   // Shardable at TP=2 and TP=4 (shards iff effective P2P is active; else Rank-0 full DFlash + full head)
};

inline constexpr DrafterTopologyKind classify_dflash_topology_kind(bool can_shard_tp2,
                                                                   bool can_shard_tp4) noexcept {
  if (can_shard_tp2 && can_shard_tp4) return DrafterTopologyKind::DFlashTp4;
  if (can_shard_tp2) return DrafterTopologyKind::DFlashTp2;
  return DrafterTopologyKind::DFlashTp1;
}

inline constexpr uint64_t kCompanionDrafterWorkspaceReserveBytes = 256ull * 1024 * 1024;
uint64_t estimate_companion_drafter_vram_bytes(const model::DenseModelSpec& drafter_spec);

TopologySelection select_optimal_gpu_topology(const model::DenseModelSpec& model,
                                              const std::vector<GpuCandidate>& gpus,
                                              const std::vector<GpuPairLink>& links,
                                              const PlanOptions& base_opts,
                                              uint64_t drafter_vram_tp1 = 0,
                                              uint64_t drafter_vram_tp2 = 0,
                                              bool allow_tp2 = true,
                                              uint64_t lora_vram_tp2 = 0,
                                              DrafterTopologyKind drafter_kind = DrafterTopologyKind::AutoLegacy,
                                              bool tp_link_force_p2p = false,
                                              uint64_t drafter_vram_tp4 = 0,
                                              uint64_t lora_vram_tp4 = 0);

ServingTopologyPlan build_serving_topology_plan(const model::DenseModelSpec& model,
                                                const HardwareEnvelope& hw,
                                                const PlanOptions& base_opts,
                                                int requested_max_slots,
                                                int requested_dflash_slots,
                                                bool has_dflash,
                                                uint64_t dflash_base_vram_bytes,
                                                uint64_t dflash_kv_per_slot_bytes,
                                                bool tp_p2p_active);

int choose_batch_spec_window(int active_batch_size,
                             const ServingTopologyPlan& topo,
                             int drafter_block_size,
                             bool slot_has_dflash,
                             bool slot_has_suffix_hit);

HardwareEnvelope remaining_vram_envelope_for_companion(const HardwareEnvelope& base_hw,
                                                       const SplitPlan& target_plan);

struct Tp2KvLayout {
  bool use_paged_kv = false;
  int max_swa_win = 0;
  int uniform_swa_ring_cap = 0;
  int swa_snap_cap = 0;
  int num_swa_snaps = 0;
  int swa_snap_base = 0;
  int swa_scratch_base = 0;
  int total_kv_pages = 0;
  int max_pages_per_slot = 0;
  int glob_scratch_base = 0;
  int swa_kv_cap_tokens = 0;
  int glob_kv_cap_tokens = 0;
};

Tp2KvLayout compute_tp2_kv_layout(const model::DenseModelSpec& model,
                                  int max_context,
                                  int parallel_slots,
                                  bool force_paged_kv = false,
                                  int max_batch = 512,
                                  int spec_scratch_pad = 40);

struct Tp2SplitDecision {
  float ratio0 = 0.5f;
  uint64_t est_gpu0_bytes = 0;
  uint64_t est_gpu1_bytes = 0;
  bool fits_both_gpus = true;
};

Tp2SplitDecision resolve_tp2_asymmetric_split(const model::DenseModelSpec& model,
                                              int max_context,
                                              vx::KvMode kv_mode,
                                              int parallel_slots,
                                              uint64_t gpu0_free_bytes,
                                              double gpu0_bw_gbs,
                                              uint64_t gpu1_free_bytes,
                                              double gpu1_bw_gbs,
                                              const std::vector<float>& user_split = {},
                                              uint64_t gpu0_extra_reserve = 0,
                                              uint64_t gpu1_extra_reserve = 0,
                                              bool force_paged_kv = false);

struct AutoContextRecommendation {
  int recommended_context = 4096;
  int max_model_context = 0;
  uint64_t kv_vram_bytes = 0;
  double ffn_vram_ratio = 0.0;
  std::string reason;
};

struct AutoContextAndPoolResult {
  int context = 4096;
  int paged_kv_pool_tokens = 0;
  AutoContextRecommendation rec;
};

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx = 0);
uint64_t query_physical_free_vram_bytes(int gpu_idx = 0, std::string_view pci_bus_id = {});
HardwareEnvelope make_preset_card(std::string_view card_slug);
void validate_xq_kv_options(const model::DenseModelSpec& model,
                            const PlanOptions& opts,
                            bool is_tp = false,
                            std::string_view context_label = "dense_planner");
SplitPlan build_split_plan(const model::DenseModelSpec& model, const HardwareEnvelope& hw, const PlanOptions& opts);
AutoContextRecommendation recommend_auto_context_length(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    const std::function<bool(int)>& extra_fit_check = {},
    const std::function<void(int, PlanOptions&)>& customize_opts = {});
int compute_auto_paged_kv_pool_tokens(int user_slots,
                                      int ctx,
                                      bool has_explicit_pool = false,
                                      int explicit_pool_tokens = 0);
AutoContextAndPoolResult resolve_auto_context_and_paged_pool(
    const model::DenseModelSpec& model,
    const HardwareEnvelope& hw,
    const PlanOptions& base_opts,
    int user_slots,
    bool ctx_is_auto,
    int explicit_ctx,
    bool has_explicit_pool,
    int explicit_pool_tokens,
    const std::function<bool(int)>& extra_fit_check = {},
    const std::function<void(int, PlanOptions&)>& customize_opts = {});
std::string format_split_plan(const model::DenseModelSpec& model, const SplitPlan& plan);

}  // namespace axd::plan
