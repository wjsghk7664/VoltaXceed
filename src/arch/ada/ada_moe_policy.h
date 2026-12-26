#pragma once
// src/arch/ada/ada_moe_policy.h
// Phase 3 Foundation: Zero-hardcoding, hardware-telemetry-driven MoE policy for NVIDIA Ada Lovelace (sm_89+).
//
// Targets the 3 consumer-priority MoE model families without GPU-model-name string matching:
//   - P1: Qwen4-35B-A3B            (`qwen4exp`, FITQ-128 / VTQ + DFlash2/DMTP B=16)
//   - P2: Qwen3.8-Flash-Next 125.7B (`qwen4exp`, FITQ-128 / VTQ + DFlash2/DMTP B=16)
//   - P3: Mistral 5 Nano 95B       (`mistral5`, Official FITQ 1.0 `.fitq` Latent MoE + MTP)
//
// Every heuristic is derived purely from live runtime CUDA telemetry (SM count, L2 bytes,
// max persisting L2 bytes, opt-in SMEM, VRAM capacity, WDDM/TCC mode, and probed FP8 MMA ratio)
// and reuses existing non-duplicate HuggingFace quantized formats.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "arch/ada/ada_policy.h"

namespace vx::arch::ada {

enum class AdaMoeTarget : int {
  Qwen4_35B = 0,
  Qwen38_FlashNext_125B = 1,
  Mistral5_Nano_95B = 2,
};

// =================================================================================================
// 1. Adaptive L2 Persistence Budget for MoE Activation / Latent Working Sets (24 MB .. 96 MB L2)
// =================================================================================================
inline AdaL2Plan plan_moe_l2_persist_budget(const AdaDeviceTelemetry& t,
                                            const AdaEnvConfig& env,
                                            size_t working_set_bytes,
                                            bool is_prefill) {
  if (!t.is_ada_or_newer()) return AdaL2Plan{};
  const AdaWorkloadKind wl = is_prefill ? AdaWorkloadKind::Prefill : AdaWorkloadKind::MoeDecode;
  return plan_l2_persistence(t, env, wl, working_set_bytes);
}

// =================================================================================================
// 2. Telemetry-Driven MoE Grid & Split-K Sizing (Replaces Fixed Ampere SM Thresholds)
// =================================================================================================
// Computes dynamic split-N factor (1..4) for Mistral 5 grouped 128x128 / 128x64 FITQ 1.0 MoE IMMA
// kernels from live SM count so 24-SM, 34-SM, 80-SM, 128-SM, and 142-SM Ada GPUs all achieve high
// wave occupancy without over-splitting tiny buckets.
inline int plan_m5_moe_splits(int base_ctas,
                              int ng_max,
                              int cells_max,
                              bool is_128x128,
                              int sm_count) {
  if (base_ctas <= 0 || ng_max <= 0 || cells_max <= 0) return 1;
  const int sms = std::max(1, sm_count);
  const int target_ctas = is_128x128 ? std::max(128, sms * 3) : std::max(64, sms * 2);
  const int min_cells_per_grp = is_128x128 ? 128 : 64;
  if (base_ctas >= target_ctas || cells_max < ng_max * 128) return 1;
  const int by_cells = std::max(1, cells_max / std::max(1, ng_max * min_cells_per_grp));
  const int by_target = (target_ctas + base_ctas - 1) / base_ctas;
  const int raw = is_128x128 ? std::max(2, by_cells) : std::min(by_cells, by_target);
  return std::clamp(raw, 1, 4);
}

// Computes persistent CTA grid size for Qwen4 / Flash-Next grouped FITQ-128 IMMA prefill kernels
// from live SM count and dynamic SMEM footprint (capped cleanly at 1..3 CTAs/SM).
inline int plan_qwen4_moe_persistent_ctas(int sm_count,
                                          int optin_smem_bytes,
                                          size_t kernel_smem_bytes) {
  const int sms = std::max(1, sm_count);
  if (kernel_smem_bytes == 0 || optin_smem_bytes <= 0) return sms * 2;
  const int fit = static_cast<int>(static_cast<size_t>(optin_smem_bytes) / kernel_smem_bytes);
  const int ctas_per_sm = std::clamp(fit, 1, 3);
  return sms * ctas_per_sm;
}

// =================================================================================================
// 3. Phase 3b Ada FP8 E4M3/128 MoE Prefill Readiness Gate
// =================================================================================================
struct AdaMoeFp8PrefillDecision {
  bool eligible = false;
  Fp8AccumMode accum_mode = Fp8AccumMode::F16Block128;
  int min_tokens_per_expert = 64;
  int strip_rows = 0;
};

inline AdaMoeFp8PrefillDecision plan_moe_fp8_prefill_eligibility(const AdaDeviceTelemetry& t,
                                                                 const AdaEnvConfig& env,
                                                                 int active_tokens_per_expert,
                                                                 int N,
                                                                 int K,
                                                                 size_t scratch_bytes) {
  AdaMoeFp8PrefillDecision d{};
  d.accum_mode = resolve_fp8_accum_mode(t, env);
  const int raw_min = static_cast<int>(t.ops_per_byte() * 0.12);
  const int aligned_min = (raw_min + 15) & ~15;
  d.min_tokens_per_expert = std::clamp(aligned_min, 32, 128);

  const bool hw_ok = t.is_ada_or_newer() && t.compiled_has_fp8 &&
                     ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8, true);
  if (!hw_ok || active_tokens_per_expert < d.min_tokens_per_expert || N <= 0 || K <= 0 || (K & 127) != 0) {
    return d;
  }
  d.strip_rows = plan_l2_strip_rows(t, env, N, K, 1, scratch_bytes, 64);
  d.eligible = (d.strip_rows >= 64);
  return d;
}

// =================================================================================================
// 4. Zero-Duplication Consumer Ada MoE Recipe Planner (Pure VRAM / RAM / WDDM Capacity Driven)
// =================================================================================================
enum class AdaMoeExecMode : int {
  FullVram = 0,
  VrHybridOffload = 1,
  DualGpuTpEp = 2,
};

struct AdaMoeConsumerRecipe {
  AdaMoeTarget target = AdaMoeTarget::Qwen4_35B;
  AdaMoeExecMode exec_mode = AdaMoeExecMode::VrHybridOffload;
  const char* quant_format = "";
  const char* hf_pull_or_repo = "";
  const char* drafter_hint = "";
  bool reuses_existing_hf_quant = true;
  bool host_ram_sufficient = true;
  uint64_t recommended_min_ram_gib = 32;
};

inline AdaMoeConsumerRecipe plan_moe_consumer_recipe(AdaMoeTarget target,
                                                     uint64_t phys_vram_bytes,
                                                     bool is_wddm,
                                                     uint64_t host_ram_bytes,
                                                     int num_gpus = 1) {
  AdaMoeConsumerRecipe r{};
  r.target = target;
  r.reuses_existing_hf_quant = true;

  const int gpus = std::max(1, num_gpus);
  const double usable_frac = is_wddm ? 0.84 : 0.94;
  const double per_gpu_gib = (static_cast<double>(phys_vram_bytes) * usable_frac) / static_cast<double>(1ULL << 30);
  const double total_gib = per_gpu_gib * static_cast<double>(gpus);
  const double host_ram_gib = static_cast<double>(host_ram_bytes) / static_cast<double>(1ULL << 30);

  switch (target) {
    case AdaMoeTarget::Qwen4_35B: {
      r.quant_format = "FITQ-128";
      if (gpus >= 2 && total_gib >= 28.0) {
        r.exec_mode = AdaMoeExecMode::DualGpuTpEp;
        r.hf_pull_or_repo = (total_gib >= 36.0) ? "qwen4-5.1bpw" : "qwen4-4.2bpw";
        r.drafter_hint = "qwen4-dflash2-b16";
        r.recommended_min_ram_gib = 32;
      } else if (per_gpu_gib >= 20.0) {
        r.exec_mode = AdaMoeExecMode::FullVram;
        r.hf_pull_or_repo = "qwen4-4.2bpw";
        r.drafter_hint = "qwen4-dflash2-b16";
        r.recommended_min_ram_gib = 32;
      } else if (per_gpu_gib >= 12.5) {
        r.exec_mode = AdaMoeExecMode::VrHybridOffload;
        r.hf_pull_or_repo = "qwen4-3.4bpw";
        r.drafter_hint = "qwen4-dflash2-b16";
        r.recommended_min_ram_gib = 32;
      } else if (per_gpu_gib >= 9.5) {
        r.exec_mode = AdaMoeExecMode::VrHybridOffload;
        r.hf_pull_or_repo = "qwen4-4.2bpw";
        r.drafter_hint = "qwen4-dflash2-b16";
        r.recommended_min_ram_gib = 32;
      } else {
        r.exec_mode = AdaMoeExecMode::VrHybridOffload;
        r.hf_pull_or_repo = "qwen4-2.2bpw";
        r.drafter_hint = "@embedded";
        r.recommended_min_ram_gib = 24;
      }
      break;
    }

    case AdaMoeTarget::Qwen38_FlashNext_125B: {
      r.quant_format = "FITQ-128";
      r.recommended_min_ram_gib = 64;
      if (gpus >= 2 && total_gib >= 62.0) {
        r.exec_mode = AdaMoeExecMode::DualGpuTpEp;
        r.hf_pull_or_repo = (total_gib >= 78.0) ? "flash-4.2bpw" : "flash-3.4bpw";
        r.drafter_hint = "flash-dflash2";
      } else if (per_gpu_gib >= 60.0) {
        r.exec_mode = AdaMoeExecMode::FullVram;
        r.hf_pull_or_repo = "flash-3.4bpw";
        r.drafter_hint = "flash-dflash2";
      } else {
        r.exec_mode = AdaMoeExecMode::VrHybridOffload;
        r.hf_pull_or_repo = "flash-3.4bpw";
        r.drafter_hint = (total_gib >= 20.0) ? "flash-dflash2" : "@embedded";
      }
      break;
    }

    case AdaMoeTarget::Mistral5_Nano_95B: {
      r.quant_format = "FITQ 1.0 (.fitq)";
      r.recommended_min_ram_gib = 64;
      r.hf_pull_or_repo = "NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw";
      r.drafter_hint = "Native MTP";
      if (gpus >= 2 && total_gib >= 44.0) {
        r.exec_mode = AdaMoeExecMode::DualGpuTpEp;
      } else if (per_gpu_gib >= 44.0) {
        r.exec_mode = AdaMoeExecMode::FullVram;
      } else {
        r.exec_mode = AdaMoeExecMode::VrHybridOffload;
      }
      break;
    }
  }

  r.host_ram_sufficient = (r.exec_mode == AdaMoeExecMode::FullVram || r.exec_mode == AdaMoeExecMode::DualGpuTpEp)
                              ? (host_ram_gib >= 16.0)
                              : (host_ram_gib >= static_cast<double>(r.recommended_min_ram_gib));
  return r;
}

}  // namespace vx::arch::ada
