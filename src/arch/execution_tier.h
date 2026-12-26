#pragma once
// src/arch/execution_tier.h
// Canonical Architecture x Model Family support matrix for CUDAXceed and specialized forks.
//
// Every model family in CUDAXceed is guaranteed to execute on every supported CUDA GPU
// (sm_61..sm_121a+) via one of two tiers:
//   - ExecutionTier::NativeSpecialized : Hardware-generation-specific Tensor Core / SASS kernels
//                                        (Volta HMMA.884/VTQ, Ampere IMMA/FITQ1, Blackwell mxf4nvf4/NVFP4).
//   - ExecutionTier::PortableCompat    : Universal CUDA portable fallback kernels (runs out-of-the-box
//                                        while dedicated SM specialization is pending).

#include "arch/arch_hooks.h"

namespace vx::arch {

enum class ExecutionTier {
  NativeSpecialized = 0,
  PortableCompat = 1,
  Unsupported = 2,
};

enum class ModelFamily {
  Dense = 0,        // Universal Dense LLM/VLM (Llama, Qwen2.5/3, Gemma 2/3/4 Dense, Muse-Glimmer, Phi, EXAONE)
  Qwen4Exp = 1,     // Qwen4-35B-A3B & Qwen3.8-Flash-Next MoE
  Mistral5 = 2,     // Mistral 5 / NemoChonk-Nano-95B Latent MoE + GDP/DSA
  Gemma4Moe = 3,    // Gemma 4 26B-A4B MoE + DFlash B=16
  DeepSeekV41 = 4,  // DeepSeek-V4.1-Flash CED MoE + Engram + DSpark
  HyV4Flash = 5,    // Tencent Hy4.1-flash Hybrid Gated-MLA (DSA+SWA) + LatentMoE + Engram + DFly2.1
};

struct SupportStatus {
  ExecutionTier tier = ExecutionTier::PortableCompat;
  const char* tier_slug = "portable_compat";
  const char* summary = "Portable CUDA compatibility execution";
};

inline SupportStatus query_model_support(ModelFamily family, int cc_major, int cc_minor) {
  const int cc = cc_major * 10 + cc_minor;
  const bool is_volta_sm = (cc == 70);
  const bool is_turing_sm = (cc == 75);
  const bool is_ampere_sm = (cc == 80 || cc == 86 || cc == 87);
  const bool is_ada_sm = (cc == 89);
  const bool is_blackwell_sm = (cc == 100 || cc == 120 || cc == 121);
  const bool is_blackwell_sm12x = (cc == 120 || cc == 121);

  const bool has_volta = is_volta_sm && is_pack_compiled("volta");
  const bool has_turing = is_turing_sm && is_pack_compiled("turing");
  const bool has_ampere = is_ampere_sm && is_pack_compiled("ampere");
  const bool has_ada = is_ada_sm && is_pack_compiled("ada");
  const bool has_ada_ampere = is_ada_sm && is_pack_compiled("ada") && is_pack_compiled("ampere");
  const bool has_blackwell = is_blackwell_sm && is_pack_compiled("blackwell");
  const bool has_blackwell_sm12x = is_blackwell_sm12x && is_pack_compiled("blackwell");

  switch (family) {
    case ModelFamily::Dense:
      if (has_volta) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Volta sm_70 native VTQ 1.0 HMMA.884 & TP=2 specialized"};
      }
      if (has_turing) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Turing sm_75 native TuringQ TQ4 IMMA.8832 + IMMA.8816 + HMMA.1688 (64 KiB SMEM) specialized"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native FITQ 1.0 / FITQ-128 IMMA & Batched DFlash-2 specialized"};
      }
      if (has_ada) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native Ada-Dual-8 (AdaPair-S8 IMMA + Full-Rate FP8 E4M3 + Adaptive L2)"};
      }
      if (has_blackwell) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Blackwell sm_100a/120a/121a 5th-gen NVFP4 (mxf4nvf4) & NVFP4+VTQ specialized"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA Dense execution (SM-specific specialization pending)"};

    case ModelFamily::Qwen4Exp:
      if (has_blackwell_sm12x) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Blackwell sm_120a/121a 5th-gen FP4 (mxf4nvf4) & MXFP8/VTQ MoE specialized"};
      }
      if (has_volta) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Volta sm_70 native VTQ 1.0 HMMA.884 specialized"};
      }
      if (has_turing) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Turing sm_75 native IMMA.8816/8832 FITQ-128 & HMMA.1688 GDN/QSA specialized"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native m16n8k16 / IMMA FITQ-128 specialized"};
      }
      if (has_ada_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native Ada-Dual-8 (IMMA FITQ/VTQ + Adaptive L2 Persistence)"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA execution (native specialization available on Volta sm_70, Turing sm_75, Ampere sm_80/86, Ada sm_89 & Blackwell sm_120a/121a)"};

    case ModelFamily::Mistral5:
      if (has_blackwell_sm12x) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Blackwell sm_120a/121a 5th-gen FP4 (mxf4nvf4) & MXFP8 Latent MoE (Nano-95B + Flash-422B ragged)"};
      }
      if (has_volta) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Volta sm_70 native VTQ 1.0 HMMA.884 & Asymmetric TP+EP specialized"};
      }
      if (has_turing) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Turing sm_75 native FITQ 1.0 IMMA.8816 + HMMA.1688 MQA/Linear specialized"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native FITQ 1.0 128x128 IMMA & LL128-F16 specialized"};
      }
      if (has_ada_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native IMMA FITQ 1.0 + Adaptive L2 Persistence specialized"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA fallback execution (native specialization available on Volta sm_70, Turing sm_75, Ampere sm_80/86, Ada sm_89 & Blackwell sm_120a/121a)"};

    case ModelFamily::Gemma4Moe:
      if (has_turing) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Turing sm_75 native Gemma 4 MoE HMMA.1688 + DFlash B=16 specialized"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native Gemma 4 MoE + DFlash B=16 specialized"};
      }
      if (has_ada_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native Gemma 4 MoE + DFlash B=16 + Adaptive L2 specialized"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA fallback execution (native specialization available on Turing sm_75, Ampere sm_80/86 & Ada sm_89)"};

    case ModelFamily::DeepSeekV41:
#if !defined(CX_ENABLE_DS41)
      return {ExecutionTier::Unsupported, "unsupported",
              "DeepSeek-V4.1 backend disabled in this build (CX_ENABLE_DS41=OFF)"};
#else
      if (has_blackwell_sm12x) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Blackwell sm_120a/121a 5th-gen MXFP4/NVFP4 & Full-Rate MXFP8 CED MoE specialized"};
      }
      if (has_ada_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native HMMA.16816 + 72 MiB L2 Persistence + Host-Mapped TP+EP-2 LL128 specialized"};
      }
      if (has_volta) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Volta sm_70 native HMMA.884 Register-FP8/MXFP4 & Zero-Serial specialized"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native mma.m16n8k16/k32 IMMA + cp.async CSA2 + TP2 Graphs + 40MB L2 Persistence specialized"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA fallback execution (native specialization available on Volta sm_70, Ampere sm_80/86, Ada sm_89 & Blackwell sm_120a/121a)"};
#endif

    case ModelFamily::HyV4Flash:
#if !defined(CX_ENABLE_HY4)
      return {ExecutionTier::Unsupported, "unsupported",
              "Hy4.1-flash backend disabled in this build (CX_ENABLE_HY4=OFF)"};
#else
      if (has_blackwell_sm12x || has_blackwell) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Blackwell sm_100a/120a/121a native MXFP8/VTQ/FITQ Hybrid Gated-MLA + LatentMoE + DFly2.1"};
      }
      if (has_ada || has_ada_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ada sm_89 native AdaPair-S8 + FP8 E4M3 prefill + 17.7 MiB SWA L2 Pinning + DFly2.1"};
      }
      if (has_ampere) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Ampere sm_80/86 native IMMA.16832 / HMMA.16816 VTQ+FITQ Gated-MLA + LatentMoE + DFly2.1"};
      }
      if (is_turing_sm) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Turing sm_75 native IMMA.8816 / HMMA.1688 (<=32 KiB/CTA) VTQ+FITQ Gated-MLA + LatentMoE + DFly2.1"};
      }
      if (has_volta) {
        return {ExecutionTier::NativeSpecialized, "native_specialized",
                "Volta sm_70 native HMMA.884 / DirectRegBook VTQ + Asymmetric TP+EP + DFly2.1"};
      }
      return {ExecutionTier::PortableCompat, "portable_compat",
              "Portable CUDA fallback execution (native specialization available on Volta sm_70, Turing sm_75, Ampere sm_80/86, Ada sm_89 & Blackwell sm_120a/121a)"};
#endif
  }
  return {};
}

}  // namespace vx::arch
