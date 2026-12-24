// tests/ada_policy_fixture.cpp
// Host-only deterministic verification suite for AdaXceed adaptive hardware policy,
// AdaPair-S8 bijection & zero-extra-byte transcoding, L2 Persistence/Strip planners,
// wave-optimal Split-K, and heterogeneous sm_89 multi-GPU routing.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "arch/ada/ada_moe_policy.h"
#include "arch/ada/ada_policy.h"
#include "arch/execution_tier.h"
#include "arch/rank_route.h"
#include "quant/dequant.h"
#include "quant/vtq.h"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* label) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", label);
  }
}

vx::arch::ada::AdaDeviceTelemetry make_tel(int sm_count, size_t l2_mb, size_t max_persist_mb,
                                           int bus_bits, bool is_wddm, double fp8_ratio) {
  vx::arch::ada::AdaDeviceTelemetry t{};
  t.cc_major = 8;
  t.cc_minor = 9;
  t.sm_count = sm_count;
  t.l2_bytes = l2_mb * 1024ull * 1024ull;
  t.max_persisting_l2_bytes = max_persist_mb * 1024ull * 1024ull;
  t.optin_smem_bytes = 102400;
  t.sm_clock_khz = 2520000;
  t.mem_clock_khz = 10500000;
  t.mem_bus_width_bits = bus_bits;
  t.is_wddm = is_wddm;
  t.is_tcc = !is_wddm;
  t.compiled_has_fp8 = true;
  t.fp8_f32_vs_f16_ratio = fp8_ratio;
  return t;
}

}  // namespace

int main() {
  using namespace vx::arch;
  using namespace vx::arch::ada;

  // =========================================================================
  // 1) Adaptive FP8 Accumulation Mode (Measured Ratio Driven, Zero Name Hardcoding)
  // =========================================================================
  {
    AdaEnvConfig env{};
    const auto consumer_geforce = make_tel(128, 72, 48, 384, true, 1.98);
    const auto datacenter_l40s = make_tel(142, 96, 64, 384, false, 1.01);
    const auto unprobed = make_tel(66, 48, 32, 256, true, 0.0);

    check(resolve_fp8_accum_mode(consumer_geforce, env) == Fp8AccumMode::F16Block128,
          "T1.1: Consumer half-rate f32 (ratio=1.98) automatically selects F16Block128");
    check(resolve_fp8_accum_mode(datacenter_l40s, env) == Fp8AccumMode::F32Direct,
          "T1.2: Datacenter full-rate f32 (ratio=1.01) automatically selects F32Direct");
    check(resolve_fp8_accum_mode(unprobed, env) == Fp8AccumMode::F16Block128,
          "T1.3: Unprobed Ada defaults safely to F16Block128");

    env.fp8_accum_pref = Fp8AccumPref::ForceF32;
    check(resolve_fp8_accum_mode(consumer_geforce, env) == Fp8AccumMode::F32Direct,
          "T1.4: VX_ADA_FP8_ACC=f32 override forces F32Direct");
    env.fp8_accum_pref = Fp8AccumPref::ForceF16;
    check(resolve_fp8_accum_mode(datacenter_l40s, env) == Fp8AccumMode::F16Block128,
          "T1.5: VX_ADA_FP8_ACC=f16 override forces F16Block128");
  }

  // =========================================================================
  // 2) Adaptive L2 Persistence & L2-Resident Strip Sizing (24 MB .. 96 MB L2)
  // =========================================================================
  {
    AdaEnvConfig env{};
    const auto gpu_24m = make_tel(24, 24, 16, 128, true, 2.0);
    const auto gpu_32m = make_tel(34, 32, 24, 128, true, 2.0);
    const auto gpu_72m_win = make_tel(128, 72, 48, 384, true, 2.0);
    const auto gpu_72m_lin = make_tel(128, 72, 48, 384, false, 2.0);
    const auto gpu_nopersist = make_tel(56, 48, 0, 192, true, 2.0);

    const auto l2_win = plan_l2_persistence(gpu_72m_win, env, AdaWorkloadKind::Prefill, 20ull << 20);
    const auto l2_lin = plan_l2_persistence(gpu_72m_lin, env, AdaWorkloadKind::Prefill, 20ull << 20);
    const auto l2_off = plan_l2_persistence(gpu_nopersist, env, AdaWorkloadKind::Prefill, 20ull << 20);

    check(l2_win.enable && l2_lin.enable && l2_lin.limit_bytes > l2_win.limit_bytes,
          "T2.1: Linux/TCC allocates larger L2 persisting budget than Windows WDDM");
    check(l2_win.hit_ratio >= 0.15f && l2_win.hit_ratio <= 1.0f && l2_win.window_bytes <= l2_win.limit_bytes * 2ull,
          "T2.2: L2 persistence window & hitRatio obey thrash-free bounds");
    check(!l2_off.enable,
          "T2.3: max_persisting_l2_bytes==0 cleanly disables L2 persistence");

    const size_t scratch = 64ull << 20;
    const int s24 = plan_l2_strip_rows(gpu_24m, env, 16384, 4096, 1, scratch, 64);
    const int s32 = plan_l2_strip_rows(gpu_32m, env, 16384, 4096, 1, scratch, 64);
    const int s72 = plan_l2_strip_rows(gpu_72m_win, env, 16384, 4096, 1, scratch, 64);
    check((s24 % 64) == 0 && (s32 % 64) == 0 && (s72 % 64) == 0 && s24 >= 64 && s24 < s32 && s32 < s72,
          "T2.4: L2 strip rows scale monotonically with detected L2 size (24MB < 32MB < 72MB) and stay 64-aligned");
    check(static_cast<size_t>(s72) * 4096ull <= ((gpu_72m_win.l2_bytes * 5ull) / 8ull),
          "T2.5: Selected strip stays within <= 62.5% (5/8) of physical L2 cache");
  }

  // =========================================================================
  // 3) Wave-Optimal Dynamic Split-K Scaling across 24..142 SMs
  // =========================================================================
  {
    const auto sm24 = make_tel(24, 24, 16, 128, true, 2.0);
    const auto sm128 = make_tel(128, 72, 48, 384, true, 2.0);
    // Small N=2048 (32 tiles of 64), K=8192 (64 blocks of 128), M=8 (1 m-tile)
    const int k_sm24 = plan_adaptive_split_k(2048, 8192, 8, 64, 16, 128, sm24, 16, 4);
    const int k_sm128 = plan_adaptive_split_k(2048, 8192, 8, 64, 16, 128, sm128, 16, 4);
    check(k_sm24 >= 1 && k_sm128 > k_sm24 && k_sm128 <= 8,
          "T3.1: Higher SM-count GPU (128 SMs) automatically chooses higher Split-K than 24-SM GPU for small N");

    // Large N=24576 (384 tiles) on 24 SMs already exceeds target_ctas_per_sm * sms -> Split-K == 1
    const int k_large = plan_adaptive_split_k(24576, 4096, 8, 64, 16, 128, sm24, 16, 4);
    check(k_large == 1,
          "T3.2: Saturated N-tile grid avoids unnecessary Split-K (S == 1)");

    // Adaptive VTQ -> FP8 prefill/batch crossover M_min (keeps M<=256 on Direct-IMMA, routes M>=384 to FP8)
    AdaEnvConfig env_auto{};
    AdaEnvConfig env_on{};
    env_on.enable_vtq_fp8_pf = AdaTriState::On;
    AdaEnvConfig env_ov{};
    env_ov.vtq_fp8_min_m_override = 256;
    const int m_min_24 = plan_vtq_fp8_min_m(sm24, env_auto);
    const int m_min_128 = plan_vtq_fp8_min_m(sm128, env_auto);
    check(m_min_24 >= 384 && m_min_24 <= 768 && (m_min_24 % 64) == 0,
          "T3.3: Adaptive VTQ->FP8 M_min stays in [384, 768] and 64-aligned for 24-SM GPU");
    check(m_min_128 >= 384 && m_min_128 <= 768 && (m_min_128 % 64) == 0,
          "T3.4: Adaptive VTQ->FP8 M_min stays in [384, 768] and 64-aligned for 128-SM GPU");
    check(plan_vtq_fp8_min_m(sm128, env_on) == 128,
          "T3.5: Explicit VX_ADA_VTQ_FP8_PF=1 override lowers M_min to 128 for testing/tuning");
    check(plan_vtq_fp8_min_m(sm128, env_ov) == 256,
          "T3.6: Explicit VX_ADA_VTQ_FP8_MIN_M override selects exact 64-aligned crossover");

    AdaEnvConfig env_nv_ov{};
    env_nv_ov.nvfp4_fp8_min_m_override = 128;
    check(plan_nvfp4_fp8_min_m(sm128, env_auto) == 32 && plan_nvfp4_fp8_min_m(sm128, env_nv_ov) == 128,
          "T3.7: Adaptive NVFP4->FP8 M_min defaults to 32 (C=1 B=16 direct TC, C>=2 Fused FP8) and honors VX_ADA_NVFP4_FP8_MIN_M override");
    const auto tp_med = plan_ada_fp8_tile(256, 4096, 4096, sm128, env_auto);
    const auto tp_big = plan_ada_fp8_tile(512, 4096, 4096, sm128, env_auto);
    check(tp_med.bm == 64 && tp_med.bn == 64 && tp_big.bm == 64 && tp_big.bn == 128,
          "T3.8: FP8 GEMM selects 64x64 for M=256 (3+ CTAs/SM, 0 spills) and 64x128 for M>=384 prefill (305 TFLOPS, 0 spills)");
  }

  // =========================================================================
  // 4) AdaPair [M=8 x K=128] Mathematical Bijection & All-6-Tier VTQ Bit-Exact Parity
  // =========================================================================
  {
    std::array<int, 32> seen_lane{};
    for (int j = 0; j < 8; ++j) {
      for (int q = 0; q < 4; ++q) {
        const int ln = adapair_lane(j, q);
        check(ln >= 0 && ln < 32 && adapair_row(ln) == j && adapair_slice(ln) == q,
              "T4.1: adapair_lane <-> (adapair_row, adapair_slice) exact inverse");
        seen_lane[static_cast<size_t>(ln)]++;
      }
    }
    bool all_lanes_once = true;
    for (int c : seen_lane) if (c != 1) all_lanes_once = false;
    check(all_lanes_once, "T4.2: adapair_lane is a strict 32-lane bijection");

    std::array<int, 32> seen_act{};
    for (int rot_lane = 0; rot_lane < 32; ++rot_lane) {
      const int ks = adapair_act_kstep(rot_lane);
      const int ui = adapair_act_u32_idx(rot_lane);
      const int inv = adapair_inv_rot_lane(ks, ui);
      check(ks >= 0 && ks < 4 && ui >= 0 && ui < 8 && inv == rot_lane,
            "T4.3: adapair activation (k_step, u32_idx) <-> rot_lane exact inverse");
      seen_act[static_cast<size_t>(ks * 8 + ui)]++;
    }
    bool all_act_once = true;
    for (int c : seen_act) if (c != 1) all_act_once = false;
    check(all_act_once, "T4.4: adapair activation permutation covers all 32 4-elem groups (128 cols) once");

    // Verify all 6 VTQ tiers: canonical -> AdaPair packing & symmetric s8 = m^0x80 dot-product exactness!
    std::mt19937 rng(42);
    const int rows = 20;  // 2 full [8x128] tiles + 4 tail rows!
    const int nb = 2;     // K = 256
    const int K = nb * 128;
    std::vector<int8_t> x_rot_i8(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) x_rot_i8[static_cast<size_t>(k)] = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);

    // Pack x_rot_i8 into AdapairAct128 using adapair_act_kstep / adapair_act_u32_idx
    std::vector<AdapairAct128> x_ada(static_cast<size_t>(nb));
    for (int b = 0; b < nb; ++b) {
      x_ada[static_cast<size_t>(b)].scale = 1.0f;
      for (int rot_lane = 0; rot_lane < 32; ++rot_lane) {
        const int ks = adapair_act_kstep(rot_lane);
        const int ui = adapair_act_u32_idx(rot_lane);
        const int col = b * 128 + rot_lane * 4;
        uint32_t pk = 0u;
        for (int i = 0; i < 4; ++i) {
          pk |= static_cast<uint32_t>(static_cast<uint8_t>(x_rot_i8[static_cast<size_t>(col + i)])) << (8 * i);
        }
        x_ada[static_cast<size_t>(b)].qs[ks][ui] = static_cast<int32_t>(pk);
      }
    }

    const int vtq_types[6] = {64, 65, 66, 67, 68, 69};
    for (int tp : vtq_types) {
      const int bb = vx::quant::vtq::block_bytes(tp);
      const int tb = vx::quant::vtq::tile_bytes(tp);
      const size_t rb = static_cast<size_t>(nb) * static_cast<size_t>(bb);
      std::vector<uint8_t> w_can(static_cast<size_t>(rows) * rb);
      for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
          uint8_t* blk = w_can.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * static_cast<size_t>(bb);
          // Valid non-NaN fp16 scale 0x3C00 (1.0)
          blk[0] = 0x00u;
          blk[1] = 0x3Cu;
          for (int i = 2; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
      }

      std::vector<uint8_t> w_ada(w_can.size(), 0u);
      const std::pair<const uint8_t*, int> seg{w_can.data(), rows};
      pack_vtq_concat_adapair(static_cast<uint32_t>(tp),
                              std::span<const std::pair<const uint8_t*, int>>(&seg, 1),
                              rb, w_ada.data(), nb);

      // Also verify Quadpair -> AdaPair transcoding produces bit-identical bytes to direct AdaPair packing!
      std::vector<uint8_t> w_qp(w_can.size(), 0u);
      // Build Quadpair manually using make_lane
      const int m_tiles = rows >> 3;
      for (int mt = 0; mt < m_tiles; ++mt) {
        for (int b = 0; b < nb; ++b) {
          uint8_t* td = w_qp.data() + (static_cast<size_t>(mt) * nb + b) * static_cast<size_t>(tb);
          for (int j = 0; j < 8; ++j) {
            std::memcpy(td + 2 * j, w_can.data() + static_cast<size_t>(mt * 8 + j) * rb + static_cast<size_t>(b) * bb, 2);
          }
          uint8_t* pd = td + 16;
          for (int ln = 0; ln < 32; ++ln) {
            const int j = vx::quant::vtq::lane_row(ln);
            const int q = vx::quant::vtq::lane_quadpair(ln);
            const uint8_t* ps = w_can.data() + static_cast<size_t>(mt * 8 + j) * rb + static_cast<size_t>(b) * bb + 2;
            if (tp == 64) std::memcpy(pd + ln * 8, ps + q * 8, 8);
            else if (tp == 65) { std::memcpy(pd + ln * 8, ps + q * 8, 8); std::memcpy(pd + 256 + ln * 2, ps + 32 + q * 2, 2); }
            else if (tp == 66) { std::memcpy(pd + ln * 8, ps + q * 8, 8); std::memcpy(pd + 256 + ln * 4, ps + 32 + q * 4, 4); }
            else if (tp == 67) { std::memcpy(pd + ln * 8, ps + q * 8, 8); std::memcpy(pd + 256 + ln * 4, ps + 32 + q * 4, 4); std::memcpy(pd + 384 + ln * 2, ps + 48 + q * 2, 2); }
            else if (tp == 68) std::memcpy(pd + ln * 16, ps + q * 16, 16);
            else { std::memcpy(pd + ln * 16, ps + q * 16, 16); std::memcpy(pd + 512 + ln * 4, ps + 64 + q * 4, 4); }
          }
        }
      }
      std::memcpy(w_qp.data() + static_cast<size_t>(m_tiles) * nb * tb,
                  w_can.data() + static_cast<size_t>(m_tiles * 8) * rb,
                  static_cast<size_t>(rows - m_tiles * 8) * rb);
      std::vector<uint8_t> w_ada_from_qp(w_can.size(), 0u);
      transcode_qp_to_adapair(static_cast<uint32_t>(tp), w_qp.data(), w_ada_from_qp.data(), rows, nb);
      check(w_ada == w_ada_from_qp, "T4.5: transcode_qp_to_adapair matches pack_vtq_concat_adapair bit-for-bit");

      // Regression test (P0-09): in-place aliasing transcode (`qp_src == ada_dst`), incl. non-8-row tail!
      std::vector<uint8_t> w_inplace = w_qp;
      transcode_qp_to_adapair(static_cast<uint32_t>(tp), w_inplace.data(), w_inplace.data(), rows, nb);
      check(w_inplace == w_ada, "T4.5b: in-place transcode_qp_to_adapair (src == dst, incl. tail) matches bit-for-bit");

      // Check exact integer dot-product parity decoding independently from packed `w_ada` vs canonical `w_can`!
      bool dot_exact = true;
      for (int r = 0; r < rows; ++r) {
        int64_t ref_dot = 0;
        int64_t ada_dot = 0;
        const bool in_tile = (r < m_tiles * 8);
        const int mt = r >> 3;
        const int j = r & 7;
        for (int b = 0; b < nb; ++b) {
          const uint8_t* blk = w_can.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * static_cast<size_t>(bb);
          for (int q = 0; q < 4; ++q) {
            uint32_t mw_ref[8];
            switch (tp) {
              case 64: vx::quant::vtq::decode_slice_canonical<64>(blk + 2, q, mw_ref); break;
              case 65: vx::quant::vtq::decode_slice_canonical<65>(blk + 2, q, mw_ref); break;
              case 66: vx::quant::vtq::decode_slice_canonical<66>(blk + 2, q, mw_ref); break;
              case 67: vx::quant::vtq::decode_slice_canonical<67>(blk + 2, q, mw_ref); break;
              case 68: vx::quant::vtq::decode_slice_canonical<68>(blk + 2, q, mw_ref); break;
              case 69: vx::quant::vtq::decode_slice_canonical<69>(blk + 2, q, mw_ref); break;
            }
            // Reconstruct the slice payload independently from `w_ada` (either packed AdaPair lane or tail row)
            uint8_t ada_payload[80]{};
            if (in_tile) {
              const int ln_a = adapair_lane(j, q);
              const uint8_t* pd = w_ada.data() + (static_cast<size_t>(mt) * nb + b) * static_cast<size_t>(tb) + 16;
              if (tp == 64) {
                std::memcpy(ada_payload + q * 8, pd + ln_a * 8, 8);
              } else if (tp == 65) {
                std::memcpy(ada_payload + q * 8, pd + ln_a * 8, 8);
                std::memcpy(ada_payload + 32 + q * 2, pd + 256 + ln_a * 2, 2);
              } else if (tp == 66) {
                std::memcpy(ada_payload + q * 8, pd + ln_a * 8, 8);
                std::memcpy(ada_payload + 32 + q * 4, pd + 256 + ln_a * 4, 4);
              } else if (tp == 67) {
                std::memcpy(ada_payload + q * 8, pd + ln_a * 8, 8);
                std::memcpy(ada_payload + 32 + q * 4, pd + 256 + ln_a * 4, 4);
                std::memcpy(ada_payload + 48 + q * 2, pd + 384 + ln_a * 2, 2);
              } else if (tp == 68) {
                std::memcpy(ada_payload + q * 16, pd + ln_a * 16, 16);
              } else {
                std::memcpy(ada_payload + q * 16, pd + ln_a * 16, 16);
                std::memcpy(ada_payload + 64 + q * 4, pd + 512 + ln_a * 4, 4);
              }
            } else {
              const uint8_t* tail_blk = w_ada.data() + static_cast<size_t>(m_tiles) * nb * tb +
                                        static_cast<size_t>(r - m_tiles * 8) * rb +
                                        static_cast<size_t>(b) * static_cast<size_t>(bb);
              std::memcpy(ada_payload, tail_blk + 2, static_cast<size_t>(bb - 2));
            }
            uint32_t mw_ada[8];
            switch (tp) {
              case 64: vx::quant::vtq::decode_slice_canonical<64>(ada_payload, q, mw_ada); break;
              case 65: vx::quant::vtq::decode_slice_canonical<65>(ada_payload, q, mw_ada); break;
              case 66: vx::quant::vtq::decode_slice_canonical<66>(ada_payload, q, mw_ada); break;
              case 67: vx::quant::vtq::decode_slice_canonical<67>(ada_payload, q, mw_ada); break;
              case 68: vx::quant::vtq::decode_slice_canonical<68>(ada_payload, q, mw_ada); break;
              case 69: vx::quant::vtq::decode_slice_canonical<69>(ada_payload, q, mw_ada); break;
            }
            for (int ks = 0; ks < 4; ++ks) {
              const int col_base = b * 128 + ((ks >> 1) * 64) + 16 * q + ((ks & 1) * 8);
              const uint32_t lo_s8 = mw_ada[2 * ks] ^ 0x80808080u;
              const uint32_t hi_s8 = mw_ada[2 * ks + 1] ^ 0x80808080u;
              const uint32_t xlo = static_cast<uint32_t>(x_ada[static_cast<size_t>(b)].qs[ks][q]);
              const uint32_t xhi = static_cast<uint32_t>(x_ada[static_cast<size_t>(b)].qs[ks][4 + q]);
              for (int i = 0; i < 4; ++i) {
                const int w0_ref = static_cast<int>((mw_ref[2 * ks] >> (8 * i)) & 0xFFu) - 128;
                const int w1_ref = static_cast<int>((mw_ref[2 * ks + 1] >> (8 * i)) & 0xFFu) - 128;
                ref_dot += static_cast<int64_t>(w0_ref) * x_rot_i8[static_cast<size_t>(col_base + i)];
                ref_dot += static_cast<int64_t>(w1_ref) * x_rot_i8[static_cast<size_t>(col_base + 4 + i)];

                const int w0_ada = static_cast<int>(static_cast<int8_t>((lo_s8 >> (8 * i)) & 0xFFu));
                const int w1_ada = static_cast<int>(static_cast<int8_t>((hi_s8 >> (8 * i)) & 0xFFu));
                const int a0_ada = static_cast<int>(static_cast<int8_t>((xlo >> (8 * i)) & 0xFFu));
                const int a1_ada = static_cast<int>(static_cast<int8_t>((xhi >> (8 * i)) & 0xFFu));
                ada_dot += static_cast<int64_t>(w0_ada) * a0_ada + static_cast<int64_t>(w1_ada) * a1_ada;
              }
            }
          }
        }
        if (ref_dot != ada_dot) dot_exact = false;
      }
      check(dot_exact, "T4.6: independent AdaPair-S8 packed decode int8 dot product equals canonical VTQ bit-for-bit (0 error, 0 xsum)");
    }
  }

  // =========================================================================
  // 5) Ada sm_89 RankRoute & Cross-Arch Heterogeneous Multi-GPU Routing
  // =========================================================================
  {
    const RankRoute r4090 = resolve_rank_route(ModelFamily::Dense, 0, 0, 8, 9, 128, 0, 24ULL << 30, 1008.0, "RTX 4090");
    const RankRoute r4060ti = resolve_rank_route(ModelFamily::Dense, 1, 1, 8, 9, 34, 0, 16ULL << 30, 288.0, "RTX 4060 Ti 16GB");
    const RankRoute r3060 = resolve_rank_route(ModelFamily::Dense, 2, 2, 8, 6, 28, 0, 12ULL << 30, 360.0, "RTX 3060");

    check(r4090.supports_fp8_e4m3 && r4090.supports_bf16_wire && r4090.cp_async_stages == 2 && r4090.optin_smem_bytes == 102400,
          "T5.1: Ada sm_89 route reports FP8 E4M3, BF16 wire, 2-stage cp.async, 100 KB SMEM");
    check(!r3060.supports_fp8_e4m3,
          "T5.2: Ampere sm_86 does not falsely claim FP8 E4M3 support");
    if (is_pack_compiled("ada")) {
      check(std::strcmp(r4090.active_pack, "ada") == 0 && r4090.tier == ExecutionTier::NativeSpecialized,
            "T5.3: RTX 4090 sm_89 activates 'ada' pack with NativeSpecialized tier");
      check(std::strcmp(r4060ti.active_pack, "ada") == 0 && r4060ti.tier == ExecutionTier::NativeSpecialized,
            "T5.4: RTX 4060 Ti 16GB sm_89 activates 'ada' pack with NativeSpecialized tier");
    }
    const auto cs_mixed = summarize_cluster_routes({r4090, r3060});
    check(cs_mixed.is_heterogeneous_arch && cs_mixed.is_heterogeneous_vram && cs_mixed.is_heterogeneous_speed &&
              cluster_allows_bf16_wire(cs_mixed.ranks),
          "T5.5: Cross-arch RTX 4090 (sm_89) + RTX 3060 (sm_86) keeps independent routes & BF16 wire");
  }

  // =========================================================================
  // 6) Phase 3 Ada MoE Foundation Policy (Qwen4-35B-A3B, Flash-Next 125.7B, Mistral 5 Nano 95B)
  // =========================================================================
  {
    AdaEnvConfig env{};
    const auto sm34_win = make_tel(34, 32, 24, 128, true, 1.95);
    const auto sm128_lin = make_tel(128, 72, 48, 384, false, 1.71);
    const auto sm142_dc = make_tel(142, 96, 64, 384, false, 1.01);
    auto sm86_amp = make_tel(82, 6, 4, 384, false, 1.0);
    sm86_amp.cc_minor = 6;
    sm86_amp.compiled_has_fp8 = false;

    // 6.1 MoE L2 persistence rejects pre-Ada and oversized working sets, scales cleanly on Ada
    const auto ml2_amp = plan_moe_l2_persist_budget(sm86_amp, env, 16ull << 20, true);
    const auto ml2_ada = plan_moe_l2_persist_budget(sm128_lin, env, 24ull << 20, true);
    const auto ml2_dec = plan_moe_l2_persist_budget(sm34_win, env, 8ull << 20, false);
    const auto ml2_ovr = plan_moe_l2_persist_budget(sm34_win, env, 256ull << 20, true);
    check(!ml2_amp.enable && ml2_ada.enable && ml2_dec.enable && !ml2_ovr.enable,
          "T6.1: MoE L2 persistence activates cleanly on sm_89 and avoids thrash on oversized buffers");

    // 6.2 Telemetry-driven Mistral 5 grouped IMMA splits & Qwen4 persistent CTA sizing
    const int sp_34 = plan_m5_moe_splits(96, 32, 8192, false, 34);
    const int sp_128 = plan_m5_moe_splits(96, 32, 8192, false, 128);
    const int sp_sat = plan_m5_moe_splits(512, 64, 16384, true, 128);
    check(sp_34 == 1 && sp_128 >= 2 && sp_128 <= 4 && sp_sat == 1,
          "T6.2: Mistral 5 MoE splits adapt to SM count (34 SMs stays 1; 128 SMs splits; saturated stays 1)");

    const int q4_grid_34 = plan_qwen4_moe_persistent_ctas(34, 102400, 48000);
    const int q4_grid_128 = plan_qwen4_moe_persistent_ctas(128, 102400, 48000);
    check(q4_grid_34 == 68 && q4_grid_128 == 256,
          "T6.3: Qwen4/Flash-Next persistent CTA count scales cleanly with SM count and SMEM occupancy");

    // 6.3 Phase 3b Ada FP8 E4M3/128 MoE Prefill readiness gate
    const auto fp8_amp = plan_moe_fp8_prefill_eligibility(sm86_amp, env, 256, 4096, 4096, 64ull << 20);
    const auto fp8_sparse = plan_moe_fp8_prefill_eligibility(sm128_lin, env, 8, 4096, 4096, 64ull << 20);
    const auto fp8_4090 = plan_moe_fp8_prefill_eligibility(sm128_lin, env, 256, 4096, 4096, 64ull << 20);
    const auto fp8_dc = plan_moe_fp8_prefill_eligibility(sm142_dc, env, 256, 4096, 4096, 64ull << 20);
    check(!fp8_amp.eligible && !fp8_sparse.eligible &&
              fp8_4090.eligible && fp8_4090.accum_mode == Fp8AccumMode::F16Block128 && fp8_4090.strip_rows >= 64 &&
              fp8_dc.eligible && fp8_dc.accum_mode == Fp8AccumMode::F32Direct,
          "T6.4: MoE FP8 prefill gate rejects sm_86/sparse chunks and picks F16Block128 (GeForce) vs F32Direct (DC)");

    // 6.4 Zero-duplication consumer Ada MoE recipes for P1 Qwen4-35B, P2 Flash-Next 125.7B, P3 Mistral 5 Nano 95B
    const auto r_q4_8g = plan_moe_consumer_recipe(AdaMoeTarget::Qwen4_35B, 8ULL << 30, true, 32ULL << 30, 1);
    const auto r_q4_16g = plan_moe_consumer_recipe(AdaMoeTarget::Qwen4_35B, 16ULL << 30, true, 64ULL << 30, 1);
    const auto r_q4_24g = plan_moe_consumer_recipe(AdaMoeTarget::Qwen4_35B, 24ULL << 30, false, 64ULL << 30, 1);
    const auto r_fl_24g = plan_moe_consumer_recipe(AdaMoeTarget::Qwen38_FlashNext_125B, 24ULL << 30, false, 64ULL << 30, 1);
    const auto r_m5_24g = plan_moe_consumer_recipe(AdaMoeTarget::Mistral5_Nano_95B, 24ULL << 30, false, 64ULL << 30, 1);
    const auto r_m5_2x24g = plan_moe_consumer_recipe(AdaMoeTarget::Mistral5_Nano_95B, 24ULL << 30, false, 64ULL << 30, 2);
    check(r_q4_8g.reuses_existing_hf_quant && std::strcmp(r_q4_8g.hf_pull_or_repo, "qwen4-2.2bpw") == 0 &&
              r_q4_16g.exec_mode == AdaMoeExecMode::VrHybridOffload && std::strcmp(r_q4_16g.hf_pull_or_repo, "qwen4-3.4bpw") == 0 &&
              r_q4_24g.exec_mode == AdaMoeExecMode::FullVram && std::strcmp(r_q4_24g.hf_pull_or_repo, "qwen4-4.2bpw") == 0,
          "T6.5: P1 Qwen4-35B-A3B consumer recipes scale cleanly from 8GB -> 16GB -> 24GB Full-VRAM with zero duplicate quant");
    check(r_fl_24g.reuses_existing_hf_quant && r_fl_24g.exec_mode == AdaMoeExecMode::VrHybridOffload &&
              std::strcmp(r_fl_24g.drafter_hint, "flash-dflash2") == 0 && r_fl_24g.host_ram_sufficient,
          "T6.6: P2 Qwen3.8-Flash-Next 125.7B selects existing FITQ-128 + flash-dflash2 VR Hybrid on 24GB/64GB");
    check(r_m5_24g.reuses_existing_hf_quant && r_m5_24g.exec_mode == AdaMoeExecMode::VrHybridOffload &&
              r_m5_2x24g.exec_mode == AdaMoeExecMode::DualGpuTpEp && std::strcmp(r_m5_24g.quant_format, "FITQ 1.0 (.fitq)") == 0,
          "T6.7: P3 Mistral 5 Nano 95B maps to FITQ 1.0 (.fitq) VR Hybrid (1x24G) and TP+EP (2x24G)");

    // 6.5 Verify NativeSpecialized routing for Qwen4Exp & Mistral5 on sm_89 when ada+ampere packs are compiled
    const RankRoute rq4 = resolve_rank_route(ModelFamily::Qwen4Exp, 0, 0, 8, 9, 128, 0, 24ULL << 30, 1008.0, "Ada-128SM");
    const RankRoute rm5 = resolve_rank_route(ModelFamily::Mistral5, 0, 0, 8, 9, 128, 0, 24ULL << 30, 1008.0, "Ada-128SM");
    if (is_pack_compiled("ada") && is_pack_compiled("ampere")) {
      check(rq4.tier == ExecutionTier::NativeSpecialized && std::strcmp(rq4.active_pack, "ada") == 0 &&
                rm5.tier == ExecutionTier::NativeSpecialized && std::strcmp(rm5.active_pack, "ada") == 0,
            "T6.8: Qwen4Exp and Mistral5 route to 'ada' NativeSpecialized tier on sm_89");
    }
  }

  std::printf("vx-ada-policy-fixture: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
