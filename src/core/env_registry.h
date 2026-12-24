#pragma once
// Central registry of supported public VX_* environment variables.
// Cross-checked against docs/CLI_AND_ENV.md by vx-plan-fixture and exposed via `vx env [--json]`.
#include <array>
#include <cstdlib>
#include <string_view>

namespace vx {

// Canonical parser for VX_TP_HOST_FP16:
//   unset / "" / "auto" (case-insensitive) -> 1 in default non-invariant/non-verify mode, else 0
//   "0" -> 0 (FP32 D2H + FP32 host sum + FP32 H2D)
//   "1" -> 1 (FP16 D2H + F16C FP32 host sum + FP16 H2D)
//   "2" -> 2 (FP16 D2H + F16C FP32 host sum + FP32 H2D)
inline int resolve_tp_host_fp16_mode(const char* env_val, bool allow_auto_fp16) noexcept {
  if (!env_val) return allow_auto_fp16 ? 1 : 0;
  while (*env_val == ' ' || *env_val == '\t') ++env_val;
  if (*env_val == '\0') return allow_auto_fp16 ? 1 : 0;
  const char* p = env_val;
  if ((p[0] == 'a' || p[0] == 'A') && (p[1] == 'u' || p[1] == 'U') &&
      (p[2] == 't' || p[2] == 'T') && (p[3] == 'o' || p[3] == 'O')) {
    const char* tail = p + 4;
    while (*tail == ' ' || *tail == '\t') ++tail;
    if (*tail == '\0') return allow_auto_fp16 ? 1 : 0;
  }
  const int v = std::atoi(env_val);
  if (v == 2) return 2;
  return v != 0 ? 1 : 0;
}

struct PublicEnvVar {
  std::string_view name;
  std::string_view default_val;
  std::string_view category;
  std::string_view summary;
  bool secret = false;
};

inline constexpr auto kPublicEnvVars = std::to_array<PublicEnvVar>({
    {"VX_MODE", "default", "precision", "Default runtime precision/acceleration mode preset (default|exact|lossless|reproducible|fast) when --mode is omitted."},
    {"VX_DEFAULT_RELAX", "1", "precision", "Enable default-on greedy relaxed acceptance (0 disables, equivalent to --no-relax)."},
    {"VX_ADAPTIVE_RELAX", "1", "precision", "Enable per-request adaptive variable relaxed acceptance (auto-bypass on high exact hit, tighten/backoff on drift, 8-window probe; 0 keeps static base R)."},
    {"VX_ROUTE_TAU", "0", "precision", "Dynamic MoE routing gate weight threshold w_k < tau * sum(w) (0 disables; top-1 preserved; rejected in exact/lossless/reproducible)."},
    {"VX_PF_FAR_TOPK", "", "prefill", "Override far-context prefill MoE top-k when pf_far is active (0 disables far pruning; empty uses default 4 or CLI --pf-far-topk)."},
    {"VX_PF_FAR_KEEP", "", "prefill", "Override protected near-tail token count for far-context prefill MoE pruning (empty uses default 4096 or CLI --pf-far-near)."},
    {"VX_PF_LASTDEAD", "1", "prefill", "Skip unused non-logit rows on the terminal layer during prefill (1 enables by default in Default/fast mode; 0 disables)."},
    {"VX_PF_HILO", "0", "prefill", "Force exact 2-pass FP16 hi+lo S4 prefill activations (0 default uses fast 1-pass pf_hi in Default mode; 1 forces 2-pass HiLo; exact/lossless/reproducible always enforce HiLo)."},
    {"VX_PF_FA2_SPARSE", "0", "prefill", "Opt-in block-coherent multi-row (Br=16) lossless sparse QSA FA2 Volta prefill kernel (0 default keeps pf_qsa_attn_tc_gn_kernel on sm_70; 1 enables; OFF in exact/reproducible)."},
    {"VX_PF_MOE_ZEROSYNC", "0", "prefill", "Opt-in zero-host-sync device-scheduled fused HMMA.884 grouped MoE prefill for VTQ/FITQ (0 default keeps faster cuBLAS MoE prefill on sm_70; 1 enables; OFF in exact/reproducible)."},
    {"VX_PF_GDN_WY2_CH64", "0", "prefill", "Opt-in CH=64 chunked Volta GDN WY2 recurrence tile path with fused state backup prologue (0 default keeps CH=32 on sm_70; 1 enables; OFF in exact/reproducible)."},
    {"VX_LANG_GUARD", "off", "generation", "Prompt-aware script guard mode (off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin) applied across target and drafter heads."},
    {"VX_LANG_PROFILE", "ko-en", "generation", "Script guard & draft-vocab language profile (ko-en|ko|en|latin) used with --lang-guard / --lang-profile."},
    {"VX_BAN_MASK", "", "generation", "Path to custom token ban-mask file applied across target and drafter heads."},
    {"VX_KO_EN_PENALTY", "0", "generation", "Soft English prose logit penalty during Korean conversations (0|off, auto|on [default 1.5], or numeric penalty in [0, 10]; overridden by --ko-en-penalty)."},
    {"VX_KV_DTYPE", "f16", "memory", "Runtime KV cache precision (f16|k32|f32|k16v8|i8|k8v4|q4|auto; exact mode enforces f32)."},
    {"VX_KV_QJL", "1", "memory", "Enable TurboQuant 1-bit QJL K-cache sidecar for KvMode::Q4 (default 1; 0 disables)."},
    {"VX_KV_RAM", "1", "memory", "Allow lossless active KvTier::Ram overflow when pinned --ctx exceeds VRAM budget (default 1; 0 disables)."},
    {"VX_KV_RAM_PAGES", "0", "memory", "Explicit pinned host RAM KV page count for active KvTier::Ram pool (0=auto when overflow enabled)."},
    {"VX_API_KEY", "", "serve", "Bearer/x-api-key authentication token for vx serve HTTP endpoints.", true},
    {"VX_AUTO_TP_EP", "1", "parallel", "Enable automatic TP+EP, Dual TP+EP, and Hybrid selection under --stages auto."},
    {"VX_PARALLEL_MODE", "auto", "parallel", "Default multi-GPU parallel mode override (auto|pp|tp_ep|hybrid)."},
    {"VX_PP_LANES", "1", "parallel", "Async 2-lane pipeline-parallel concurrent serving (0 disables; OFF in exact/reproducible)."},
    {"VX_L1_PW", "auto", "parallel", "Multi-GPU L1 pipeline wavefront overlap (0 serialized, 1 overlapped)."},
    {"VX_TP_LL16", "1", "parallel", "NVLink LL16 low-latency allreduce for TP+EP decode windows (0 falls back to legacy path)."},
    {"VX_TP_LL16_F16", "1", "parallel", "Symmetric 6xFP16+seq (2.67 B/elem) LL16 allreduce for R=1..60 in default/lossless modes (0 keeps 3xFP32; always FP32 under exact/reproducible/verify)."},
    {"VX_TP_DIRECT_PUSH", "0", "parallel", "Opt-in EpDirectPushLL16 zero-ybuf GEMV epilogue into disjoint DirectPush ring (0 default on sm_70 avoids R=1 latency regression; 1 enables; OFF in lossless/exact/reproducible/verify)."},
    {"VX_TP_W2_ACCUM", "auto", "parallel", "MoE W2 direct-accumulate into [R,H] ybuf (auto=0 at R==1 to avoid single-row atomicAdd overhead, 1 at R>=2 for multi-row Prose/Spec throughput; 0/1 force off/on; OFF in lossless/exact/reproducible/verify)."},
    {"VX_VTQ_LL16_EAGER", "1", "parallel", "Eager peer-read NVLink2 LL16 SS4 allreduce on verified 4-GPU TP+EP cliques (0 falls back to baseline LL16)."},
    {"VX_VTQ_LL16_3PEER", "1", "parallel", "Dedicated 3-peer warp NVLink2 LL16 SS4 allreduce on verified 4-GPU full-mesh TP+EP cliques when VX_VTQ_LL16_EAGER=1 (0 falls back to 256-thread eager LL16)."},
    {"VX_LL16_RSAG", "1", "parallel", "Fence-free 2-phase FP16 Reduce-Scatter + AllGather NVLink2 LL16 SS4 allreduce for R>=64 on 4-GPU TP+EP cliques (0 falls back to 3-peer LL16)."},
    {"VX_LL16_RSAG_CTAS", "128", "parallel", "Maximum CTA count for 2-phase RSAG NVLink2 LL16 allreduce at high row counts (R=64..512)."},
    {"VX_TP_HOST_FP16", "auto", "parallel", "Pure-PCIe Host-L3 AllReduce wire precision (auto=1 in default mode, 0 in exact/reproducible/batch-invariant/verify; 0=FP32, 1=FP16 wire+FP32 sum, 2=FP16 D2H/FP32 H2D)."},
    {"VX_DECODE_DCP", "auto", "parallel", "Topology-adaptive Decode Context Parallelism across fast P2P/NVLink world in {2,3,4} at ctx>=8192 or uneven kv_heads%world!=0 (auto|1|0; OFF on 1x/HostMailbox/PP/exact/reproducible/verify)."},
    {"VX_DENSE_Q8S", "1", "volta", "Volta sm_70 global dense Q8S lane-repacked GEMV weights (0 keeps raw Q8_0)."},
    {"VX_FITQ_SP", "1", "volta", "Volta sm_70 FITQ-SP split-plane zero-SMEM MoE routed-expert kernels (0 falls back to canonical)."},
    {"VX_VTQ_DIRECT_GU", "2", "volta", "Volta sm_70 direct VTQ_T2..T5 MoE gate/up kernel across R=1..512 (2=reg LUT, 1=SMEM LUT, 0=off)."},
    {"VX_VTQ_DIRECT_DN", "2", "volta", "Volta sm_70 direct VTQ_T2..T5 MoE down kernel across R=1..512 (2=reg LUT, 1=SMEM LUT, 0=off)."},
    {"VX_VTQ_FUSED_GU_SWIGLU", "0", "volta", "Opt-in small-M (M=1..16) fused VTQ MoE Gate+Up+SwiGLU -> VtqAct128 epilogue with SM-scaled Split-K and down grid (0 default keeps faster unfused gate/up + full dn_gy on sm_70; 1 enables; OFF in exact/reproducible/verify)."},
    {"VX_PAGED_SPLITK_FUSED", "0", "volta", "Opt-in SM-adaptive multi-row (S=min(R,4)) Split-K PagedAttn with last-CTA atomic in-place reduction (0 default keeps faster 2-pass combine on sm_70; 1 enables; OFF in exact/reproducible/verify)."},
    {"VX_VTQ_PREP_ONCE", "1", "volta", "Single-pass float4 HiLo activation packing for Volta Q8_0/Q8S L1X decode GEMV (0 disables)."},
    {"VX_VTQ_HC_REDUCE", "4", "volta", "Fused non-atomic HC workspace reduction + HiLo packing bitmask for H=2048 (1|2|4 for NP=1,2,4; 0 disables)."},
    {"VX_VTQ_HC_MT", "1", "volta", "Multi-token 8-tokens-per-MMA L2-resident Volta Tensor Core Hyper-Connection kernel for R>16 (0 disables)."},
    {"VX_HC_MT_HI", "1", "volta", "1-pass Hi-only FP16 Tensor Core accumulation inside multi-token HC kernel in default mode (0 uses 2-pass HiLo)."},
    {"VX_PF_HI_DENSE64", "1", "volta", "Auto-enable 1-pass pf_gemm_hi on dense projections with nrows<32768 at high-batch R>=64 in default mode (0 keeps 2-pass HiLo)."},
    {"VX_BUCKETS_POW2", "0", "runtime", "Use power-of-2 CUDA Graph decode window buckets above R=16 to accelerate high-row startup capture (0 uses standard fine buckets)."},
    {"VX_VTQ_LOCAL_SPLIT", "3", "volta", "Intra-CTA 4-warp K-split Volta Tensor Core decode GEMV bitmask (1=Q8S, 2=Q8_0, 3=both, 0=off)."},
    {"VX_VTQ_GDN_STAGE4", "1", "volta", "4-row float4 warp-staged GDN tree recurrence step for single- and multi-request kd=vd=128 windows (0 disables)."},
    {"VX_P15_L1X_Q8", "1", "volta", "Coalesced Q8_0 22-bit Volta Tensor Core decode GEMV for R in [min_r, 16] (default mode only)."},
    {"VX_FUSED_HEAD_ARGMAX", "0", "volta", "Opt-in fused lm_head Volta sm_70 m8n8k4 GEMV with partial argmax across R=1..16 (0 default on sm_70 avoids R=1 overhead; 1 enables; OFF in exact/lossless/reproducible/verify/lang-guard/LoRA)."},
    {"VX_P15_L1X_Q8_MIN_R", "9", "volta", "Minimum row count R for coalesced Q8_0 Volta Tensor Core decode GEMV."},
    {"VX_P15_RTBF16", "1", "volta", "BF16 22-bit Volta Tensor Core decode GEMV for K=2048, 512<=M0<=640 (default mode only)."},
    {"VX_P15_RTBF16_MIN_R", "9", "volta", "Minimum row count R for BF16 Volta Tensor Core decode GEMV."},
    {"VX_P15_RTBF16_ALL", "0", "volta", "Lift the M0>=512 lower bound on BF16 Volta Tensor Core decode GEMV (keeps K=2048, M0<=640)."},
    {"VX_CUBLAS_LIB", "", "runtime", "Explicit path to libcublas.so.12 for dense prefill GEMM (optional runtime dlopen)."},
    {"VX_DRAFTER", "", "spec", "Override path to .vxd or @embedded MTP drafter."},
    {"VX_GRAMMAR_JUMP", "1", "spec", "Enable lossless multi-token DFA grammar/tool-call jump-forward across DFlash2, DMTP, and --no-drafter (0 disables)."},
    {"VX_SUFFIX_DRAFT", "1", "spec", "Enable lossless Suffix Decoding 2.0 history continuation drafting across DFlash2 and --no-drafter (0 disables)."},
    {"VX_SUFFIX_CROSS_REQ", "1", "spec", "Enable 256K O(1) cross-request shared suffix pool for Suffix Decoding 2.0 (0 restricts to per-request history)."},
    {"VX_POPULARITY", "", "offload", "Override path to expert popularity profile file."},
    {"VX_POP_AUTOCACHE", "1", "offload", "Auto-persist observed MoE expert popularity profiles to disk cache (0 disables)."},
    {"VX_ASSETS_DIR", "", "runtime", "Override path to relocated assets/ directory."},
    {"VX_DFLASH2_MODEL", "", "dmtp", "Auxiliary DFlash2/DMTP model directory or .safetensors path."},
    {"VX_DFLASH2_VOCAB", "", "dmtp", "64K-128K compact vocab token-ID list for auxiliary DFlash2/DMTP drafter (prefers co-located 64K vocab next to draft model before bundled 128K assets)."},
    {"VX_DFLASH2_DEVICE", "", "dmtp", "Auxiliary GPU device index (or comma-separated replica pool) for DFlash2/DMTP drafting."},
    {"VX_DFLASH2_DEVICE2", "", "dmtp", "Optional secondary GPU device index for dual-drafter (4+2) async DFlash2 bonus-token lookahead."},
    {"VX_DFLASH2_BLOCK", "16", "dmtp", "Override DFlash2/DMTP speculative draft block size B in [2, 16] (defaults to config.json or 16 for DFlash2)."},
    {"VX_ADAPTIVE_DRAFT_K", "1", "dmtp", "Adaptive per-slot DFlash2 draft window K in {3/(4), 7, 15} (B in {4/(5), 8, 16}) driven by rolling E[tau], prose state, offload residency, and grammar (default 1 in Default/Lossless; OFF when --draft or VX_DFLASH2_BLOCK is pinned or under exact/reproducible/check-invariance)."},
    {"VX_BATCH_COHORT_K", "1", "dmtp", "Heterogeneous per-slot adaptive-K micro-cohort partitioning for continuous batched speculative decoding (0 keeps uniform draft B; OFF in exact/reproducible)."},
    {"VX_DFLASH2_SOLO_LOOKAHEAD", "auto", "dmtp", "Speculative worker0 bonus-token lookahead (auto=1 when VX_DFLASH2_DEVICE2 is set and slots==1; 0 disables)."},
    {"VX_DFLASH2_WORKER_CPU", "", "dmtp", "Optional physical CPU core ID pinning primary DFlash2/DMTP worker0 thread."},
    {"VX_DFLASH2_WORKER2_CPU", "", "dmtp", "Optional physical CPU core ID pinning secondary DFlash2 worker2 thread."},
    {"VX_DFLASH2_S4_PREFILL", "1", "dmtp", "Capture 5-layer DFlash2/DMTP hidden taps directly inside S4 chunked prefill."},
    {"VX_DFLASH2_TAP_MODE", "auto", "dmtp", "Override 5-layer tap extraction mode (attn_mix|mixed|1 vs hc4_mean|hc4|0)."},
    {"VX_DFLASH2_TAP_LAYERS", "auto", "dmtp", "Override 5 strictly ascending 0-based target body tap layer indices."},
    {"VX_DFLASH2_ZFULL", "0", "dmtp", "Opt-in exact 64K-128K partition logsumexp normalization in DFlash2/DMTP top-k (0 keeps top-16)."},
    {"VX_DFLASH2_Q8", "1", "dmtp", "Runtime Q8_0 quantization for DFlash2/DMTP drafter weights (1=on, 0=BF16/FP16)."},
    {"VX_DFLASH2_Q4", "auto", "dmtp", "Runtime Q4_1 compression for DFlash2/DMTP drafter (auto=2 on squeezed Volta+ when VX_DFLASH2_Q8!=0, 0=off, 1=head, 2=all, 3=head+mlp, 4=mlp, 5=mlp+attn+fc)."},
    {"VX_DFLASH2_HOST_EMB", "auto", "dmtp", "Keep DFlash2/DMTP token_embd table in zero-copy mapped host RAM (auto=1 when model+overhead exceeds VRAM, 0=VRAM, 1=host)."},
    {"VX_DFLASH2_HOST_CB", "auto", "dmtp", "Keep DFlash2/DMTP selector codebooks in zero-copy mapped host RAM (auto=1 when model+overhead exceeds VRAM, 0=VRAM, 1=host)."},
    {"VX_DFLASH2_OFFLOAD_ADAPT", "1", "dmtp", "Enable offload-aware DmtpBucketEwma verify-bucket latency scaling when expert coverage < 0.99 (0 disables; always bypassed on All-VRAM)."},
    {"VX_DFLASH2_PRE_SUFFIX", "1", "dmtp", "Pre-DFlash2 lossless Suffix Decoding 2.0 fast bypass (0=off, 1=intra-request history, 2=intra+cross-request shared pool)."},
    {"VX_DMTP_BUCKET_COST", "", "dmtp", "Optional comma-separated manual DMTP verify-bucket latency priors in ms for R=2,3,4,8,12,16 (overrides default priors)."},
    {"VX_DMTP_BATCH_MIN_CAP", "4", "dmtp", "Per-request draft budget below which batched DMTP falls back to Native MTP (3 on Qwen4)."},
    {"VX_DMTP_MIN_T1_P", "0.55", "dmtp", "Strict-mode Native MTP T1 confidence gate for DMTP (0.45 on Qwen4)."},
    {"VX_DMTP_MIN_T1_P_RELAX", "0.40", "dmtp", "Relaxed-mode Native MTP T1 confidence gate for DMTP."},
    {"VX_DMTP_TREE", "1", "dmtp", "Free-Slot Top-2 sibling branching inside unused verify-bucket slots (0=off, 1=all, 2=strict)."},
    {"VX_DMTP_EWMA", "1", "dmtp", "Online spike-winsorized verify-bucket latency EWMA tracker for R=2/3/4/8/12/16."},
    {"VX_DMTP_D2D", "1", "dmtp", "Direct HBM2 D2D tap staging for 4+0 co-resident DMTP (0 forces pinned host staging)."},
    {"VX_CPU_ISA", "auto", "offload", "Host CPU expert kernel ISA (auto|avx2|scalar|avxvnni|avx512vnni|avx512)."},
    {"VX_FITQ_CPU_I8", "0", "offload", "Opt-in AVX2 INT8 (VPSIGNB+VPMADDUBSW+VPMADDWD) CPU expert lane for FITQ/VTQ MoE models in default mode (0 default uses exact FP32 activations; OFF in exact/lossless/reproducible or cpu_act=f32)."},
    {"VX_S3", "", "offload", "3-tier offloading track options string (e.g. policy, worker CPUs)."},
    {"VX_S3_CROSS_NUMA", "0", "offload", "Allow cross-NUMA CPU offload workers (0 pins to primary local NUMA node)."},
    {"VX_S3_EVICT", "s3fifo", "offload", "S3 VRAM L1 expert cache eviction policy (s3fifo|lrfu|lfu|clock)."},
    {"VX_S3_LRFU_LAMBDA", "0.02", "offload", "Exponential decay constant lambda for S3 VRAM L1 LRFU eviction (VX_S3_EVICT=lrfu)."},
    {"VX_S3_PF_REUSE", "1", "offload", "Seed S3 VRAM L1 expert cache from S4 prefill routing frequencies (0 disables)."},
    {"VX_S3_AUTO_GROW", "1", "offload", "Auto-enable dynamic post-capture s3:grow=64 expert cache expansion in default non-reproducible mode (0 disables)."},
    {"VX_S3_SLOT_LEND", "1", "offload", "Lend idle request-slot GDN/Conv state and unused KV page tail to the S3 dynamic expert cache in default mode (0 disables)."},
    {"VX_PF_SHORT_MAX", "auto", "prefill", "Prompt length threshold switching CertainChain decode-graph prefill to S4 chunked prefill."},
    {"VX_PAGED_KV", "1", "memory", "Enable 64-token physical KV cache paging (0 disables)."},
    {"VX_KV_BT_2D", "1", "memory", "Collapse identical per-layer KV block_table mappings into a shared 2D [max_req][max_pages] table (0 keeps 3D [max_req][n_qsa][max_pages])."},
    {"VX_RADIX_CACHE", "1", "memory", "Enable Copy-on-Write radix prefix caching across requests (0 disables)."},
    {"VX_PREFIX_CACHE_DIR", "", "memory", "Directory storing HiCache L3 persistent NVMe radix prefix checkpoints (.vxp files; overridden by --prefix-cache-dir)."},
    {"VX_PREFIX_CACHE_RAM_MB", "auto", "memory", "HiCache L2 Host RAM cap in MB for demoted radix KV checkpoints (auto=min(4 GiB, avail/4), 0=off; overridden by --prefix-cache-ram)."},
    {"VX_HICACHE_RAM_MB", "auto", "memory", "Alias of VX_PREFIX_CACHE_RAM_MB for HiCache L2 Host RAM cap in MB."},
    {"VX_PREFIX_CACHE_MAX_GB", "16", "memory", "Maximum disk budget in GB for HiCache L3 NVMe .vxp prefix files (LRU file eviction; overridden by --prefix-cache-max-gb)."},
    {"VX_PREFILL_INTERLEAVE", "1", "serve", "Interleave long-prompt prefill chunks with active decode requests (0 disables)."},
    {"VX_ASYNC_OVERLAP", "1", "serve", "Overlap CPU detokenization and HTTP/SSE delivery asynchronously on a dedicated worker thread (0 disables; OFF in reproducible)."},
    {"VX_AUTO_KV_BUDGET", "1", "memory", "Automatically size default serving slots and context from live VRAM budget."},
    {"VX_AUTO_VRAM_PLAN", "1", "memory", "Dynamic model-footprint x available-VRAM Pareto budget planner in default mode (1=full Rung 1-5 including Int8/Q4 KV and dense/head RQ when VRAM-squeezed, lossless=lossless levers only without Int8/Q4 KV or RQ, 0=disable; Tier 0 surplus GPUs and exact/lossless/reproducible modes stay untouched)."},
    {"VX_DENSE_RQ", "", "memory", "Manual opt-in load-time dense weight requantization target format (e.g. q4_k, iq4_nl, q5_k; empty=auto via VX_AUTO_VRAM_PLAN when VRAM-squeezed, else off; rejected in exact/lossless/reproducible)."},
    {"VX_HEAD_RQ", "", "memory", "Manual opt-in load-time output lm_head requantization target format (e.g. q6_k, q5_k, q4_k; empty=auto via VX_AUTO_VRAM_PLAN when VRAM-squeezed, else off; rejected in exact/lossless/reproducible)."},
    {"VX_STARTUP_TRIAL", "auto", "offload", "Cached startup micro-trials for offload tuning (OFF in reproducible/exact)."},
    {"VX_ONLINE_REPLAN", "1", "offload", "Online 20% EWMA drift replanning during serving (OFF in reproducible/exact)."},
    {"VX_FAST_LOAD", "1", "runtime", "Parallel NUMA shard prefetching and weight upload on startup (0 disables)."},
    {"VX_MMAP_PREFETCH", "1", "runtime", "Asynchronous mmap page prefetching during model load (0 disables)."},
    {"VX_PROBE_CACHE_DIR", "~/.cache/voltaxceed", "runtime", "Directory storing hardware probe and autotune caches."},
    {"VX_SIM_VRAM_GB", "", "sim", "Simulated per-card VRAM override in GB for planner testing."},
    {"VX_SIM_LINK_GBS", "", "sim", "Simulated PCIe link speed override in GB/s for planner testing."},
    {"VX_M5_EP_AUX", "auto", "mistral5", "Enable Asymmetric TP(N)-NVLink + EP(N+K)-Asym mode on Kx PCIe + Nx NVLink hybrid rigs (e.g. 5x 4+1, 6x 4+2, or 9x 4+2+3 with --remote-aux; auto enables on verified cliques, 1 forces, 0 disables)."},
    {"VX_M5_EP_AUX_EXPS", "auto", "mistral5", "Override total routed expert count placed across PCIe auxiliary co-processor(s) in Mistral 5 ep_aux mode (default 112 on 5x 4+1, 192 on 6x 4+2 for 512E; auto-rebalanced for tighter VRAM)."},
    {"VX_M5_PP_HYBRID", "0", "mistral5", "Opt-in legacy 1+(W-1) Pipeline-Parallel Hybrid mode on 1x PCIe + (W-1)x NVLink rigs (1 enables)."},
    {"VX_M5_P2P", "auto", "mistral5", "Override Mistral 5 PCIe P2P collective transport (auto respects Linux IOMMU detection, 0 disables P2P, 1 forces PCIe P2P)."},
    {"VX_M5_CPU_MOE", "1", "mistral5", "Enable AVX2+FMA CPU MoE execution for VRAM-missed experts during Mistral 5 S3 offloading (0 disables)."},
    {"VX_M5_CPU_THREADS", "auto", "mistral5", "Override worker thread count for Mistral 5 S3 CPU MoE pool (auto uses physical cores across sockets, up to 64)."},
    {"VX_M5_DYN_CACHE", "1", "mistral5", "Enable background async LFU/LRU dynamic VRAM hot-expert cache promotion in Mistral 5 S3 offload (0 disables; OFF in exact/reproducible)."},
    {"VX_M5_PREFILL_CPU_PCT", "auto", "mistral5", "Percentage cap (0..100) of missed experts executed on CPU in parallel during Mistral 5 S3 prefill (auto scales by topology & CPU cores: 74% on 1x / 60% on 2x+ with 60 cores)."},
    {"VX_M5_GRAPH", "1", "mistral5", "Enable CUDA Graph capture for Mistral 5 All-VRAM trunk and VRAM-resident MTP decode passes (0 disables; OFF in exact)."},
    {"VX_M5_FUSED_MTP", "1", "mistral5", "Enable 1-Graph GPU-fused Mistral 5 MTP draft chain + verify pass (0 disables; useful for bit-exact fused vs unfused verification)."},
    {"VX_M5_LL128", "1", "mistral5", "Enable 128-byte coalesced NVLink2 LL128_BF16 AllReduce on verified 4x NVLink Mistral 5 cliques in default mode (0 falls back to LL8_BF16)."},
    {"VX_M5_ROUTER_F32", "0", "mistral5", "Force FP32 MoE router GEMV in Mistral 5 default mode (1 forces FP32; always FP32 in exact/reproducible)."},
    {"VX_M5_THP", "0", "mistral5", "Opt-in Linux MADV_HUGEPAGE on Mistral 5 NUMA-interleaved host expert buffers (0 default avoids synchronous THP compaction stalls)."},
    {"VX_M5_REMOTE_AUX", "", "mistral5", "Remote auxiliary worker endpoint host:port for 2-server Mistral 5 Flash All-VRAM expert distribution (overridden by --remote-aux; none/off/0 disables)."},
    {"VX_M5_REMOTE_AUX_FP32", "0", "mistral5", "Force FP32 wire transport over TCP/RoCEv2 for Mistral 5 RemoteAux activations and outputs (0 uses FP16 wire in default mode; always FP32 in exact/reproducible)."},
    {"VX_M5_REMOTE_AUX_TIMEOUT_MS", "60000", "mistral5", "Per-RPC socket timeout in milliseconds for Mistral 5 RemoteAux links (1..3600000; initial ASSIGN always allows >= 1800000 ms)."},
    {"VX_M5_REMOTE_AUX_SPIN_MS", "25", "mistral5", "Busy-spin wait window in milliseconds on the Mistral 5 RemoteAux client I/O thread before sleeping on CV (0..500)."},
    {"VX_M5_RDMA", "1", "mistral5", "Enable zero-copy RoCEv2 ibverbs RDMA upgrade for Mistral 5 RemoteAux (dlopen libibverbs.so.1 with automatic TCP fallback; 0 forces TCP)."},
    {"VX_M5_PROFILE", "0", "mistral5", "Enable deferred per-step microsecond per-phase profiler for Mistral 5 decode and prefill (1 enables; disables trunk CUDA Graph and syncs streams once at step end, keeping sc_lookahead, ep_aux, and MTP graphs active)."},
    {"VX_M5_VTQ_CUBLAS_MIN_NC", "48", "mistral5", "Minimum active cells per expert to route ragged VTQ prefill through Volta Tensor Core cuBLAS GEMM instead of double-buffered HMMA (0 disables cuBLAS VTQ)."},
    {"VX_M5_SEG_GRAPHS", "1", "mistral5", "Enable per-layer segmented CUDA Graph capture for 2-server All-VRAM Mistral 5 decode and verify passes (R < 16; 0 disables)."},
    {"VX_M5_RA_BALANCE", "1", "mistral5", "Enable NVLink-first post-placement rebalancing to fill spare RemoteAux worker VRAM on 2-server All-VRAM Mistral 5 loads (0 disables)."},
    {"VX_M5_PP_PEER", "", "mistral5", "Remote pipeline-parallel worker endpoint host:port for 2-server 40GbE RoCEv2 Mistral 5 PP (overridden by --pp-peer; none/off/0 disables)."},
    {"VX_M5_PP", "0", "mistral5", "Enable general topology-adaptive multi-stage Hybrid TP x PP mode on Mistral 5 (1=hybrid, pure=1-GPU/stage pure PP-N, 0=off; auto-enabled by --pp-peer or --parallel pp)."},
    {"VX_M5_PP_MB", "512", "mistral5", "Micro-batch size in rows [64..2048] for Mistral 5 multi-stage PP prefill waves (auto-uses 256 on short <=4K prompts when unset)."},
    {"VX_M5_PP_STAGES", "", "mistral5", "Explicit local GPU stage grouping override for Mistral 5 multi-stage PP (e.g. '0,5|1,2,3,4'; empty=auto topology-adaptive grouping)."},
    {"VX_M5_PP_REMOTE_STAGES", "", "mistral5", "Explicit remote worker GPU stage grouping override for Mistral 5 2-node PP (e.g. '0,1|2'; empty=auto topology-adaptive grouping)."},
    {"VX_M5_PP_CUTS", "", "mistral5", "Explicit ascending layer cut boundaries for Mistral 5 multi-stage PP (e.g. '10,30,42'; empty=exact DP bottleneck-optimal cuts)."},
    {"VX_M5_PP_FP32", "0", "mistral5", "Force FP32 wire transport for Mistral 5 multi-stage PP inter-stage & RoCEv2 activation handoffs (0 uses overflow-guarded FP16 in default mode; always FP32 in exact/reproducible)."},
});

}  // namespace vx
