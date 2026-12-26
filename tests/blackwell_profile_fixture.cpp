#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "arch/execution_tier.h"
#include "core/ggml_types.h"
#include "gpu/arch_policy.cuh"
#include "kern/registry.h"
#include "plan/hw_profile.h"

namespace {

int g_fails = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    ++g_fails;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  } else {
    std::printf("ok   %s\n", msg);
  }
}

}  // namespace

int main() {
  using namespace vx::arch;

  // 1. BlackwellXceed MoE specialization matrix (sm_120a & sm_121a ONLY; sm_100a & Gemma4 non-priority).
  const bool has_blackwell_pack = is_pack_compiled("blackwell");
  const bool has_volta_pack = is_pack_compiled("volta");
  const ExecutionTier expected_sm12x =
      has_blackwell_pack ? ExecutionTier::NativeSpecialized : ExecutionTier::PortableCompat;
#if defined(CX_ENABLE_DS41)
  const ExecutionTier expected_ds_sm12x = expected_sm12x;
  const ExecutionTier expected_ds_sm70 =
      has_volta_pack ? ExecutionTier::NativeSpecialized : ExecutionTier::PortableCompat;
  const ExecutionTier expected_ds_sm100 = ExecutionTier::PortableCompat;
#else
  (void)has_volta_pack;
  const ExecutionTier expected_ds_sm12x = ExecutionTier::Unsupported;
  const ExecutionTier expected_ds_sm70 = ExecutionTier::Unsupported;
  const ExecutionTier expected_ds_sm100 = ExecutionTier::Unsupported;
#endif
  for (int minor : {0, 1}) {
    const auto q4 = query_model_support(ModelFamily::Qwen4Exp, 12, minor);
    const auto m5 = query_model_support(ModelFamily::Mistral5, 12, minor);
    const auto ds = query_model_support(ModelFamily::DeepSeekV41, 12, minor);
    const auto g4 = query_model_support(ModelFamily::Gemma4Moe, 12, minor);
    expect(q4.tier == expected_sm12x,
           has_blackwell_pack ? "sm_12x Qwen4Exp NativeSpecialized" : "sm_12x Qwen4Exp PortableCompat (no blackwell pack)");
    expect(m5.tier == expected_sm12x,
           has_blackwell_pack ? "sm_12x Mistral5 NativeSpecialized" : "sm_12x Mistral5 PortableCompat (no blackwell pack)");
    expect(ds.tier == expected_ds_sm12x, "sm_12x DeepSeekV41 tier matches CX_ENABLE_DS41 + blackwell pack");
    expect(g4.tier == ExecutionTier::PortableCompat, "sm_12x Gemma4Moe stays PortableCompat (non-priority)");
  }
  {
    const auto q4_b200 = query_model_support(ModelFamily::Qwen4Exp, 10, 0);
    const auto m5_b200 = query_model_support(ModelFamily::Mistral5, 10, 0);
    const auto ds_b200 = query_model_support(ModelFamily::DeepSeekV41, 10, 0);
    const auto ds_v100 = query_model_support(ModelFamily::DeepSeekV41, 7, 0);
    expect(q4_b200.tier == ExecutionTier::PortableCompat, "sm_100 Qwen4Exp stays PortableCompat (dropped)");
    expect(m5_b200.tier == ExecutionTier::PortableCompat, "sm_100 Mistral5 stays PortableCompat (dropped)");
    expect(ds_b200.tier == expected_ds_sm100, "sm_100 DeepSeekV41 tier matches CX_ENABLE_DS41");
    expect(ds_v100.tier == expected_ds_sm70, "sm_70 DeepSeekV41 tier matches CX_ENABLE_DS41 + volta pack");
  }

  // 2. Blackwell hardware bandwidth & UMA profile accuracy (RTX 5090, RTX PRO 6000 96GB, DGX Spark GB10).
  {
    // estimate_unprobed_hbm_gbs applies 0.88 effective efficiency to peak (64 B * 28 Gbps = 1792 GB/s -> 1576.96 GB/s).
    const double bw_5090 = vx::plan::estimate_unprobed_hbm_gbs(12, 0, 32ULL << 30, 14000, false);
    const double bw_pro6000 = vx::plan::estimate_unprobed_hbm_gbs(12, 0, 96ULL << 30, 14000, false);
    const double bw_spark = vx::plan::estimate_unprobed_hbm_gbs(12, 1, 128ULL << 30, 0, true);
    expect(std::fabs(bw_5090 - 1576.96) < 2.0, "RTX 5090 32GB estimated eff VRAM BW ~1577 GB/s (512-bit GDDR7)");
    expect(std::fabs(bw_pro6000 - 1576.96) < 2.0, "RTX PRO 6000 96GB estimated eff VRAM BW ~1577 GB/s (512-bit GDDR7)");
    expect(std::fabs(bw_spark - 227.0) < 1.0, "DGX Spark GB10 sm_121a UMA BW == 227 GB/s");
    expect(vx::plan::is_blackwell_uma(12, 1, true), "is_blackwell_uma true on sm_121");
    expect(!vx::plan::is_blackwell_uma(12, 0, false), "is_blackwell_uma false on discrete sm_120");
  }

  // 3. PCIe Gen5 / UMA pull CTA tuning.
  {
    expect(vx::gpu::recommended_pull_ctas_for_cc(170, 120) == 16, "RTX 5090 (170 SMs, sm_120) pull_ctas == 16");
    expect(vx::gpu::recommended_pull_ctas_for_cc(188, 120) == 16, "RTX PRO 6000 (188 SMs, sm_120) pull_ctas == 16");
    expect(vx::gpu::recommended_pull_ctas_for_cc(84, 120) == 12, "RTX 5080 (84 SMs, sm_120) pull_ctas == 12");
    expect(vx::gpu::recommended_pull_ctas_for_cc(48, 121) == 8, "DGX Spark (48 SMs, sm_121) pull_ctas == 8");
    expect(vx::gpu::recommended_pull_ctas_for_cc(28, 86) == 3, "RTX 3060 (28 SMs, sm_86) pull_ctas == 3");
  }

  // 4. Registry includes Blackwell sm_12x 5th-gen FP4 & VTQ MXFP8 entries when blackwell pack is compiled.
  if (has_blackwell_pack) {
    const auto& reg = vx::kern::validation_registry();
    bool saw_nvfp4 = false, saw_mxfp4 = false, saw_vtq = false;
    for (const auto& e : reg.entries()) {
      if (e.impl == "bw_mxf4nvf4_sm120" && e.format == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) saw_nvfp4 = true;
      if (e.impl == "bw_mxf4nvf4_sm120" && e.format == static_cast<uint32_t>(vx::GgmlType::MXFP4)) saw_mxfp4 = true;
      if (e.impl == "bw_mxfp8_vtq_sm120" && e.format == static_cast<uint32_t>(vx::GgmlType::VTQ_T4)) saw_vtq = true;
    }
    expect(saw_nvfp4, "Registry contains bw_mxf4nvf4_sm120 for GGML_NVFP4");
    expect(saw_mxfp4, "Registry contains bw_mxf4nvf4_sm120 for MXFP4");
    expect(saw_vtq, "Registry contains bw_mxfp8_vtq_sm120 for VTQ_T4");
  }

  std::printf("blackwell_profile_fixture: %d failure(s)\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
