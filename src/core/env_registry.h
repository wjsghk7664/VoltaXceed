#pragma once
// Central registry of supported public VX_* environment variables.
// Cross-checked against docs/CLI_AND_ENV.md by vx-plan-fixture and exposed via `vx env [--json]`.
#include <array>
#include <string_view>

namespace vx {

struct PublicEnvVar {
  std::string_view name;
  std::string_view default_val;
  std::string_view category;
  std::string_view summary;
  bool secret = false;
};

inline constexpr std::array<PublicEnvVar, 50> kPublicEnvVars = {{
    {"VX_DEFAULT_RELAX", "1", "precision", "Enable default-on greedy relaxed acceptance (0 disables, equivalent to --no-relax)."},
    {"VX_LANG_GUARD", "off", "generation", "Prompt-aware script guard mode (off|auto|force) applied across target and drafter heads."},
    {"VX_BAN_MASK", "", "generation", "Path to custom token ban-mask file applied across target and drafter heads."},
    {"VX_KV_DTYPE", "f16", "memory", "Runtime KV cache precision (f16|k32|f32|i8|auto; exact mode enforces f32)."},
    {"VX_API_KEY", "", "serve", "Bearer/x-api-key authentication token for vx serve HTTP endpoints.", true},
    {"VX_AUTO_TP_EP", "1", "parallel", "Enable automatic TP+EP, Dual TP+EP, and Hybrid selection under --stages auto."},
    {"VX_PARALLEL_MODE", "auto", "parallel", "Default multi-GPU parallel mode override (auto|pp|tp_ep|hybrid)."},
    {"VX_PP_LANES", "1", "parallel", "Async 2-lane pipeline-parallel concurrent serving (0 disables; OFF in exact/reproducible)."},
    {"VX_L1_PW", "auto", "parallel", "Multi-GPU L1 pipeline wavefront overlap (0 serialized, 1 overlapped)."},
    {"VX_TP_LL16", "1", "parallel", "NVLink LL16 low-latency allreduce for TP+EP decode windows (0 falls back to legacy path)."},
    {"VX_TP_HOST_FP16", "0", "parallel", "Pure-PCIe Host-L3 AllReduce wire precision (0=FP32, 2=FP16 D2H/FP32 H2D, 1=FP16)."},
    {"VX_DENSE_Q8S", "1", "volta", "Volta sm_70 global dense Q8S lane-repacked GEMV weights (0 keeps raw Q8_0)."},
    {"VX_FITQ_SP", "1", "volta", "Volta sm_70 FITQ-SP split-plane zero-SMEM MoE routed-expert kernels (0 falls back to canonical)."},
    {"VX_P15_L1X_Q8", "1", "volta", "Coalesced Q8_0 22-bit Volta Tensor Core decode GEMV for R in [min_r, 16] (default mode only)."},
    {"VX_P15_L1X_Q8_MIN_R", "9", "volta", "Minimum row count R for coalesced Q8_0 Volta Tensor Core decode GEMV."},
    {"VX_P15_RTBF16", "1", "volta", "BF16 22-bit Volta Tensor Core decode GEMV for K=2048, 512<=M0<=640 (default mode only)."},
    {"VX_P15_RTBF16_MIN_R", "9", "volta", "Minimum row count R for BF16 Volta Tensor Core decode GEMV."},
    {"VX_P15_RTBF16_ALL", "0", "volta", "Lift the M0>=512 lower bound on BF16 Volta Tensor Core decode GEMV (keeps K=2048, M0<=640)."},
    {"VX_CUBLAS_LIB", "", "runtime", "Explicit path to libcublas.so.12 for dense prefill GEMM (optional runtime dlopen)."},
    {"VX_DRAFTER", "", "spec", "Override path to .vxd or @embedded MTP drafter."},
    {"VX_POPULARITY", "", "offload", "Override path to expert popularity profile file."},
    {"VX_ASSETS_DIR", "", "runtime", "Override path to relocated assets/ directory."},
    {"VX_DFLASH2_MODEL", "", "dmtp", "Auxiliary DFlash2/DMTP model directory or .safetensors path."},
    {"VX_DFLASH2_VOCAB", "", "dmtp", "64K-128K compact vocab token-ID list for auxiliary DFlash2/DMTP drafter (128K auto-discovered)."},
    {"VX_DFLASH2_DEVICE", "", "dmtp", "Auxiliary GPU device index for 4+1 or 4+0 co-resident DFlash2/DMTP drafting."},
    {"VX_DFLASH2_S4_PREFILL", "1", "dmtp", "Capture 5-layer DFlash2/DMTP hidden taps directly inside S4 chunked prefill."},
    {"VX_DFLASH2_TAP_MODE", "auto", "dmtp", "Override 5-layer tap extraction mode (attn_mix|mixed|1 vs hc4_mean|hc4|0)."},
    {"VX_DFLASH2_TAP_LAYERS", "auto", "dmtp", "Override 5 strictly ascending 0-based target body tap layer indices."},
    {"VX_DFLASH2_ZFULL", "0", "dmtp", "Opt-in exact 64K-128K partition logsumexp normalization in DFlash2/DMTP top-k (0 keeps top-16)."},
    {"VX_DMTP_BATCH_MIN_CAP", "4", "dmtp", "Per-request draft budget below which batched DMTP falls back to Native MTP (3 on Qwen4)."},
    {"VX_DMTP_MIN_T1_P", "0.55", "dmtp", "Strict-mode Native MTP T1 confidence gate for DMTP (0.45 on Qwen4)."},
    {"VX_DMTP_MIN_T1_P_RELAX", "0.40", "dmtp", "Relaxed-mode Native MTP T1 confidence gate for DMTP."},
    {"VX_DMTP_TREE", "1", "dmtp", "Free-Slot Top-2 sibling branching inside unused verify-bucket slots (0=off, 1=all, 2=strict)."},
    {"VX_DMTP_EWMA", "1", "dmtp", "Online spike-winsorized verify-bucket latency EWMA tracker for R=2/3/4/8/12/16."},
    {"VX_DMTP_D2D", "1", "dmtp", "Direct HBM2 D2D tap staging for 4+0 co-resident DMTP (0 forces pinned host staging)."},
    {"VX_CPU_ISA", "auto", "offload", "Host CPU expert kernel ISA (auto|avx2|scalar|avxvnni|avx512vnni|avx512)."},
    {"VX_S3", "", "offload", "3-tier offloading track options string (e.g. policy, worker CPUs)."},
    {"VX_S3_CROSS_NUMA", "0", "offload", "Allow cross-NUMA CPU offload workers (0 pins to primary local NUMA node)."},
    {"VX_PF_SHORT_MAX", "auto", "prefill", "Prompt length threshold switching CertainChain decode-graph prefill to S4 chunked prefill."},
    {"VX_PAGED_KV", "1", "memory", "Enable 64-token physical KV cache paging (0 disables)."},
    {"VX_RADIX_CACHE", "1", "memory", "Enable Copy-on-Write radix prefix caching across requests (0 disables)."},
    {"VX_PREFILL_INTERLEAVE", "1", "serve", "Interleave long-prompt prefill chunks with active decode requests (0 disables)."},
    {"VX_AUTO_KV_BUDGET", "1", "memory", "Automatically size default serving slots and context from live VRAM budget."},
    {"VX_STARTUP_TRIAL", "auto", "offload", "Cached startup micro-trials for offload tuning (OFF in reproducible/exact)."},
    {"VX_ONLINE_REPLAN", "1", "offload", "Online 20% EWMA drift replanning during serving (OFF in reproducible/exact)."},
    {"VX_FAST_LOAD", "1", "runtime", "Parallel NUMA shard prefetching and weight upload on startup (0 disables)."},
    {"VX_MMAP_PREFETCH", "1", "runtime", "Asynchronous mmap page prefetching during model load (0 disables)."},
    {"VX_PROBE_CACHE_DIR", "~/.cache/voltaxceed", "runtime", "Directory storing hardware probe and autotune caches."},
    {"VX_SIM_VRAM_GB", "", "sim", "Simulated per-card VRAM override in GB for planner testing."},
    {"VX_SIM_LINK_GBS", "", "sim", "Simulated PCIe link speed override in GB/s for planner testing."},
}};

}  // namespace vx
