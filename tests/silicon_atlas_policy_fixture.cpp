// Host + optional live-CUDA verification fixture for Wave 1 & Wave 2 Silicon Atlas Engineering Fixes:
//   1. Exact hw_profile::estimate_unprobed_hbm_gbs(bus_width, mem_clock_khz) across Atlas SKUs
//   2. Exact Atlas Law 6 opt-in SMEM caps (99 / 163 / 227 KiB) in arch_policy.cuh
//   3. B300 Ultra (sm_103a) Blackwell tier recognition in execution_tier.h
//   4. Dynamic Blackwell VTQ L2 budget (l2_mb) & L2-aware GEMM group_m across 24..128 MiB
//   5. Ada DC/WS 128x128 FP8 tile unlock (use_f16_acc == false)
//   6. Blackwell sm_120a Law 1 MXFP8 0x7F / 0x7F7F7F7Fu unit scale identity
//   7. FP16 accF32-vs-accF16 fuse probe classification + live CUDA telemetry check (when VX_HAVE_CUDA)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "arch/ada/ada_policy.h"
#include "arch/blackwell/bw_common_sm120.cuh"
#include "arch/execution_tier.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "plan/hw_profile.h"

#if defined(VX_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_fail;
  } else {
    std::printf("[PASS] %s\n", msg);
  }
}

bool near(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

}  // namespace

int main() {
  // 1) Exact bus_width * mem_clock_khz HBM/GDDR bandwidth formula across key Atlas SKUs
  {
    const double bw_3080ti = vx::plan::estimate_unprobed_hbm_gbs(8, 6, 12ULL << 30, 9501, false, 384, 9501000);
    const double bw_pro4000 = vx::plan::estimate_unprobed_hbm_gbs(12, 0, 24ULL << 30, 14001, false, 192, 14001000);
    const double bw_5060ti = vx::plan::estimate_unprobed_hbm_gbs(12, 0, 16ULL << 30, 14001, false, 128, 14001000);
    const double bw_4060ti = vx::plan::estimate_unprobed_hbm_gbs(8, 9, 16ULL << 30, 9001, false, 128, 9001000);
    const double bw_h100 = vx::plan::estimate_unprobed_hbm_gbs(9, 0, 80ULL << 30, 2619, false, 5120, 2619000);
    const double bw_h200 = vx::plan::estimate_unprobed_hbm_gbs(9, 0, 141ULL << 30, 3201, false, 6144, 3201000);

    check(near(bw_3080ti, 912.096, 0.5), "T1.1: RTX 3080 Ti (384-bit @ 9501 MHz) exact BW == 912.1 GB/s");
    check(near(bw_pro4000, 672.048, 0.5), "T1.2: RTX PRO 4000 Blackwell (192-bit @ 14001 MHz) exact BW == 672.0 GB/s");
    check(near(bw_5060ti, 448.032, 0.5), "T1.3: RTX 5060 Ti 16G (128-bit @ 14001 MHz) exact BW == 448.0 GB/s");
    check(near(bw_4060ti, 288.032, 0.5), "T1.4: RTX 4060 Ti 16G (128-bit @ 9001 MHz) exact BW == 288.0 GB/s");
    check(near(bw_h100, 3352.32, 1.0), "T1.5: H100 SXM (5120-bit @ 2619 MHz) exact BW == 3352.3 GB/s");
    check(near(bw_h200, 4916.736, 1.0) && bw_h200 > bw_h100 * 1.4,
          "T1.6: H200 SXM (6144-bit @ 3201 MHz) exact BW == 4916.7 GB/s and cleanly distinguished from H100");
  }

  // 2) Exact Atlas Law 6 opt-in SMEM caps in arch_policy.cuh (99 / 163 / 227 KiB)
  {
    check(vx::gpu::arch_traits_for(860).sm_max_smem_bytes == 101376, "T2.1: sm_86 opt-in SMEM == 101376 B (99 KiB)");
    check(vx::gpu::arch_traits_for(890).sm_max_smem_bytes == 101376, "T2.2: sm_89 opt-in SMEM == 101376 B (99 KiB)");
    check(vx::gpu::arch_traits_for(1200).sm_max_smem_bytes == 101376, "T2.3: sm_120a opt-in SMEM == 101376 B (99 KiB)");
    check(vx::gpu::arch_traits_for(800).sm_max_smem_bytes == 166912, "T2.4: sm_80 opt-in SMEM == 166912 B (163 KiB)");
    check(vx::gpu::arch_traits_for(870).sm_max_smem_bytes == 166912, "T2.5: sm_87 opt-in SMEM == 166912 B (163 KiB)");
    check(vx::gpu::arch_traits_for(900).sm_max_smem_bytes == 232448, "T2.6: sm_90a opt-in SMEM == 232448 B (227 KiB)");
    check(vx::gpu::arch_traits_for(1000).sm_max_smem_bytes == 232448, "T2.7: sm_100a opt-in SMEM == 232448 B (227 KiB)");
    check(vx::gpu::arch_traits_for(1030).sm_max_smem_bytes == 232448, "T2.8: sm_103a opt-in SMEM == 232448 B (227 KiB)");
  }

  // 3) B300 Ultra (sm_103a) Blackwell tier recognition
  {
    const auto st_dense_103 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 10, 3);
    const auto st_dense_100 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 10, 0);
    const auto st_hy4_103 = vx::arch::query_model_support(vx::arch::ModelFamily::HyV4Flash, 10, 3);
    const auto st_hy4_100 = vx::arch::query_model_support(vx::arch::ModelFamily::HyV4Flash, 10, 0);
    check(st_dense_103.tier == st_dense_100.tier,
          "T3.1: B300 Ultra sm_103a matches B200 sm_100a ExecutionTier for Dense");
    check(st_hy4_103.tier == st_hy4_100.tier,
          "T3.2: B300 Ultra sm_103a matches B200 sm_100a ExecutionTier for HyV4Flash");
    if (vx::arch::is_pack_compiled("blackwell")) {
      check(st_dense_103.tier == vx::arch::ExecutionTier::NativeSpecialized &&
                std::string(st_dense_103.summary).find("103a") != std::string::npos,
            "T3.3: B300 Ultra sm_103a reports NativeSpecialized with sm_103a summary when blackwell pack is compiled");
    }
  }

  // 4) Dynamic Blackwell VTQ L2 budget (l2_mb) & SKU L2-aware GEMM group_m across 24/32/48/64/96/128 MiB
  {
    const size_t MiB = 1024ull * 1024ull;
    const int l2_24_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(24 * MiB, 512);
    const int l2_32_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(32 * MiB, 512);
    const int l2_48_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(48 * MiB, 512);
    const int l2_64_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(64 * MiB, 512);
    const int l2_96_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(96 * MiB, 512);
    const int l2_128_hi = vx::arch::blackwell::recommended_vtq_l2_cap_mb(128 * MiB, 512);
    const int l2_96_lo = vx::arch::blackwell::recommended_vtq_l2_cap_mb(96 * MiB, 256);

    check(l2_24_hi < 24 && l2_32_hi < 32 && l2_48_hi < 48,
          "T4.1: Dynamic Blackwell VTQ L2 cap stays strictly below physical L2 on 24/32/48 MiB SKUs (no L2 overflow)");
    check(l2_24_hi <= l2_32_hi && l2_32_hi < l2_48_hi && l2_48_hi < l2_64_hi && l2_64_hi < l2_96_hi && l2_96_hi < l2_128_hi,
          "T4.2: Dynamic Blackwell VTQ L2 cap scales monotonically from 24 MiB Spark to 128 MiB RTX PRO 6000");
    check(l2_96_lo >= 36 && l2_96_lo <= 48 && l2_96_hi >= 64 && l2_96_hi <= 72 && l2_128_hi >= 80 && l2_128_hi <= 96,
          "T4.3: 96 MiB RTX 5090 & 128 MiB RTX PRO 6000 utilize ~45% (E<=256) and ~70% (E>256) of physical L2");

    check(vx::gpu::recommended_gemm_group_m(24 * MiB) == 4 &&
              vx::gpu::recommended_gemm_group_m(32 * MiB) == 4 &&
              vx::gpu::recommended_gemm_group_m(36 * MiB) == 4,
          "T4.4: L2-aware group_m == 4 for <= 36 MiB L2 SKUs (Spark / RTX 5060 / 5060 Ti / 4060 Ti)");
    check(vx::gpu::recommended_gemm_group_m(48 * MiB) == 6 &&
              vx::gpu::recommended_gemm_group_m(64 * MiB) == 6,
          "T4.5: L2-aware group_m == 6 for 48..64 MiB L2 SKUs (L40S / RTX 5070..5080 / 4080)");
    check(vx::gpu::recommended_gemm_group_m(72 * MiB) == 8 &&
              vx::gpu::recommended_gemm_group_m(96 * MiB) == 8 &&
              vx::gpu::recommended_gemm_group_m(128 * MiB) == 8,
          "T4.6: L2-aware group_m == 8 for >= 72 MiB L2 SKUs (RTX 4090 / 5090 / 6000 Ada / PRO 6000)");
  }

  // 5) Ada DC/WS 128x128 FP8 tile unlock (L40S / RTX 6000 Ada / 5000 Ada / L4 where use_f16_acc == false)
  {
    vx::arch::ada::AdaDeviceTelemetry l40s{};
    l40s.cc_major = 8;
    l40s.cc_minor = 9;
    l40s.sm_count = 142;
    l40s.l2_bytes = 48ull * 1024ull * 1024ull;
    l40s.optin_smem_bytes = 101376;
    l40s.compiled_has_fp8 = true;
    l40s.fp8_f32_vs_f16_ratio = 1.02;  // full-rate accF32 datacenter Ada!

    vx::arch::ada::AdaEnvConfig env_auto{};
    const auto tp_big = vx::arch::ada::plan_ada_fp8_tile(4096, 4096, 4096, l40s, env_auto);
    const auto tp_med = vx::arch::ada::plan_ada_fp8_tile(512, 4096, 4096, l40s, env_auto);
    check(!tp_big.use_f16_acc && tp_big.bm == 128 && tp_big.bn == 128,
          "T5.1: Ada DC/WS (L40S, use_f16_acc==false) unlocks 128x128 tile on large prefill (M=4096, N=4096)");
    check(!tp_med.use_f16_acc && tp_med.bm == 128 && tp_med.bn == 64,
          "T5.2: Ada DC/WS retains 128x64 tile on medium prefill (M=512, N=4096)");
  }

  // 6) Blackwell sm_120a Law 1 MXFP8 0x7F / 0x7F7F7F7Fu unit scale identity
  {
    const uint32_t u = vx::gpu::kMxfp8UnitScaleUe8m0;
    const uint8_t b0 = static_cast<uint8_t>(u & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((u >> 8) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((u >> 16) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((u >> 24) & 0xFFu);
    check(u == 0x7F7F7F7Fu && b0 == 0x7Fu && b1 == 0x7Fu && b2 == 0x7Fu && b3 == 0x7Fu,
          "T6.1: kMxfp8UnitScaleUe8m0 packs four 0x7F UE8M0 bytes");
    check(vx::gpu::decode_ue8m0_scale_byte(b0) == 1.0f &&
              vx::gpu::decode_ue8m0_scale_byte(b1) == 1.0f &&
              vx::gpu::decode_ue8m0_scale_byte(b2) == 1.0f &&
              vx::gpu::decode_ue8m0_scale_byte(b3) == 1.0f,
          "T6.2: Each 0x7F UE8M0 scale byte decodes identically to 2^(127-127) == 1.0f");
    check(vx::gpu::decode_ue8m0_scale_byte(0x80u) == 2.0f &&
              vx::gpu::decode_ue8m0_scale_byte(0x7Eu) == 0.5f,
          "T6.3: Adjacent UE8M0 bytes 0x80 -> 2.0f and 0x7E -> 0.5f");
  }

  // 7) FP16 accF32-vs-accF16 micro-probe classification policy across all CC families
  {
    check(!vx::gpu::classify_acc_f32_halved(70, 2.0), "T7.1: sm_70 Volta never probed / always false");
    check(!vx::gpu::classify_acc_f32_halved(80, 2.0), "T7.2: sm_80 A100 never probed / always false");
    check(!vx::gpu::classify_acc_f32_halved(90, 2.0), "T7.3: sm_90a H100/H200 never probed / always false");
    check(!vx::gpu::classify_acc_f32_halved(100, 2.0), "T7.4: sm_100a B200 never probed / always false");
    check(!vx::gpu::classify_acc_f32_halved(103, 2.0), "T7.5: sm_103a B300 Ultra never probed / always false");
    check(vx::gpu::classify_acc_f32_halved(75, 1.92) && !vx::gpu::classify_acc_f32_halved(75, 1.03),
          "T7.6: sm_75 distinguishes RTX 2080 Ti (ratio 1.92 -> true) from T4 (ratio 1.03 -> false)");
    check(vx::gpu::classify_acc_f32_halved(86, 1.95) && !vx::gpu::classify_acc_f32_halved(86, 1.02),
          "T7.7: sm_86 distinguishes GeForce RTX 30xx (true) from RTX A6000 (false)");
    check(vx::gpu::classify_acc_f32_halved(89, 1.98) && !vx::gpu::classify_acc_f32_halved(89, 1.01),
          "T7.8: sm_89 distinguishes GeForce RTX 40xx (true) from L40S / RTX 6000 Ada (false)");
    check(vx::gpu::classify_acc_f32_halved(120, 1.99) && !vx::gpu::classify_acc_f32_halved(120, 1.01),
          "T7.9: sm_120a distinguishes GeForce RTX 50xx (true) from RTX PRO 6000 Blackwell (false)");
    check(vx::gpu::classify_acc_f32_halved(121, 1.85) && !vx::gpu::classify_acc_f32_halved(121, 1.05),
          "T7.10: sm_121a probes ratio cleanly against 1.45 threshold");
  }

#if defined(VX_HAVE_CUDA)
  // 8) Live GPU telemetry + <30 us fuse probe verification when CUDA hardware is present
  {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
      const auto info = vx::gpu::query_device_exec_info(0);
      cudaDeviceProp prop{};
      (void)cudaGetDeviceProperties(&prop, 0);
      std::printf("[INFO] Live GPU 0: %s (cc %d.%d, SMs=%d, L2=%zu B, optin_smem=%d B, bus=%d-bit, mem_clk=%d kHz, acc_f32_halved=%s)\n",
                  prop.name, info.cc_major, info.cc_minor, info.sm_count, info.l2_bytes,
                  info.optin_smem_bytes, info.mem_bus_width_bits, info.mem_clock_khz,
                  info.acc_f32_halved ? "true" : "false");
      check(info.l2_bytes > 0 && info.optin_smem_bytes >= 49152 &&
                info.optin_smem_bytes == info.max_optin_smem,
            "T8.1: Live DeviceExecInfo populates l2_bytes & optin_smem_bytes");
      if (!info.integrated) {
        check(info.mem_bus_width_bits > 0 && info.mem_clock_khz > 0,
              "T8.2: Live discrete DeviceExecInfo populates mem_bus_width_bits & mem_clock_khz");
      }
      if (!vx::gpu::cc_needs_acc_f32_probe(info.cc)) {
        check(!info.acc_f32_halved, "T8.3: Live non-probed CC (e.g. V100 sm_70 / A100 / H100) reports acc_f32_halved == false");
      } else if (std::string(prop.name).find("GeForce") != std::string::npos) {
        check(info.acc_f32_halved,
              "T8.3: Live Consumer GeForce GPU micro-probe detects acc_f32_halved == true");
      }
    } else {
      (void)cudaGetLastError();
      const char* req_gpu = std::getenv("VX_REQUIRE_GPU");
      if (req_gpu != nullptr && req_gpu[0] != '\0' && std::atoi(req_gpu) != 0) {
        check(false, "T8.0: VX_REQUIRE_GPU=1 set but no CUDA device is visible");
      }
    }
  }
#endif

  if (g_fail > 0) {
    std::fprintf(stderr, "silicon_atlas_policy_fixture: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("silicon_atlas_policy_fixture: ALL PASSED\n");
  return 0;
}
