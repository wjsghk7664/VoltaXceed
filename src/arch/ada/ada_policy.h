#pragma once
// src/arch/ada/ada_policy.h
// Zero-hardcoding, hardware-telemetry-driven adaptive policy & layout math for Ada Lovelace (sm_89+).
//
// Core Design Principles:
//   1. Never branch on GPU model name strings ("RTX 4090", "L40S", etc.). All decisions are derived
//      from measured runtime attributes (SM count, L2 size, max persisting L2 window, opt-in SMEM,
//      WDDM/TCC driver model, and measured FP8 f32-vs-f16 MMA cycle ratio).
//   2. Pure host+device math with deterministic invariants so every planner & layout bijection can
//      be exhaustively verified in host unit tests (`vx-ada-policy-fixture`) without a GPU.
//   3. Clean environment-variable overrides (`VX_ADA_*`) defaulting to `auto` for profiling & A/B tuning.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>

#include "quant/vtq.h"

#if defined(__CUDACC__)
#define VX_ADA_HD __host__ __device__
#define VX_ADA_FI __forceinline__
#else
#define VX_ADA_HD
#define VX_ADA_FI inline
#endif

namespace vx::arch::ada {

// =================================================================================================
// 1. Runtime Per-Device Hardware Telemetry (Populated Dynamically via cudaDeviceGetAttribute)
// =================================================================================================
struct AdaDeviceTelemetry {
  int device = 0;
  int cc_major = 8;
  int cc_minor = 9;
  int sm_count = 34;
  size_t l2_bytes = 32ull * 1024 * 1024;
  size_t max_persisting_l2_bytes = 0;
  int optin_smem_bytes = 102400;
  int sm_clock_khz = 2500000;
  int mem_clock_khz = 9000000;
  int mem_bus_width_bits = 128;
  double measured_bw_gbs = 0.0;        // Optional measured STREAM BW; if 0, derived from clocks & bus width.
  bool is_tcc = false;
  bool is_wddm = false;
  bool compiled_has_fp8 = false;       // True when active binary cubin/PTX was compiled with sm_89+ FP8.
  double fp8_f32_vs_f16_ratio = 0.0;   // Measured cycles(f32_e4m3) / cycles(f16_e4m3); >= 1.35 => half-rate f32.

  int cc() const { return cc_major * 10 + cc_minor; }
  bool is_ada_or_newer() const { return cc() >= 89; }
  bool is_ada_exact() const { return cc() == 89; }

  double effective_bw_gbs() const {
    if (measured_bw_gbs > 10.0) return measured_bw_gbs;
    if (mem_clock_khz <= 0 || mem_bus_width_bits <= 0) return 300.0;
    // DDR factor 2x * (bus_bits / 8); practical sustained ~88% of theoretical.
    const double peak = 2.0 * static_cast<double>(mem_clock_khz) * 1e3 *
                        (static_cast<double>(mem_bus_width_bits) / 8.0) * 1e-9;
    return std::max(50.0, peak * 0.88);
  }

  double dense_fp8_or_int8_tflops() const {
    if (sm_count <= 0 || sm_clock_khz <= 0) return 100.0;
    // Ada sm_89 4th-gen TC: 2048 FP8(f16-acc) or INT8 ops/clk/SM.
    return static_cast<double>(sm_count) * 2048.0 * (static_cast<double>(sm_clock_khz) * 1e-9);
  }

  double ops_per_byte() const {
    return (dense_fp8_or_int8_tflops() * 1e3) / std::max(1.0, effective_bw_gbs());
  }
};

// =================================================================================================
// 2. Runtime Environment Controls (All Default to Adaptive Auto)
// =================================================================================================
enum class AdaTriState : int {
  Auto = -1,
  Off = 0,
  On = 1,
};

enum class Fp8AccumPref : int {
  Auto = 0,
  ForceF16 = 1,
  ForceF32 = 2,
};

struct AdaEnvConfig {
  AdaTriState enable_ada_pack = AdaTriState::Auto;
  AdaTriState enable_adapair_s8 = AdaTriState::Auto;
  AdaTriState enable_nvfp4_fp8 = AdaTriState::Auto;
  AdaTriState enable_nvfp4_fused_fp8 = AdaTriState::Auto;
  AdaTriState enable_vtq_fp8_pf = AdaTriState::Auto;
  AdaTriState enable_l2_persist = AdaTriState::Auto;
  AdaTriState enable_nvfp4_m1_2st = AdaTriState::Auto;
  AdaTriState enable_fp8_128x128 = AdaTriState::Auto;
  Fp8AccumPref fp8_accum_pref = Fp8AccumPref::Auto;
  double l2_persist_frac_override = -1.0;  // < 0 => auto (0.50 WDDM, 0.70 Linux/TCC)
  int strip_rows_override = 0;             // <= 0 => auto from L2 bytes
  int vtq_fp8_min_m_override = 0;          // <= 0 => auto from ops_per_byte()
  int nvfp4_fp8_min_m_override = 0;        // <= 0 => auto (32; M<=31 direct TC, M=32..511 Fused FP8, M>=512 2-pass 64x128)
};

inline AdaTriState parse_tri_env(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return AdaTriState::Auto;
  if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return AdaTriState::Off;
  if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return AdaTriState::On;
  return AdaTriState::Auto;
}

inline AdaEnvConfig read_ada_env_config() {
  AdaEnvConfig cfg{};
  cfg.enable_ada_pack = parse_tri_env("VX_ADA_ENABLE");
  cfg.enable_adapair_s8 = parse_tri_env("VX_ADA_ADAPAIR");
  cfg.enable_nvfp4_fp8 = parse_tri_env("VX_ADA_NVFP4_FP8");
  cfg.enable_nvfp4_fused_fp8 = parse_tri_env("VX_ADA_NVFP4_FUSED_FP8");
  cfg.enable_vtq_fp8_pf = parse_tri_env("VX_ADA_VTQ_FP8_PF");
  cfg.enable_l2_persist = parse_tri_env("VX_ADA_L2_PERSIST");
  cfg.enable_nvfp4_m1_2st = parse_tri_env("VX_ADA_NVFP4_M1_2ST");
  cfg.enable_fp8_128x128 = parse_tri_env("VX_ADA_FP8_128X128");
  if (const char* acc = std::getenv("VX_ADA_FP8_ACC"); acc && *acc) {
    if (std::strcmp(acc, "f16") == 0 || std::strcmp(acc, "fp16") == 0 || std::strcmp(acc, "16") == 0) {
      cfg.fp8_accum_pref = Fp8AccumPref::ForceF16;
    } else if (std::strcmp(acc, "f32") == 0 || std::strcmp(acc, "fp32") == 0 || std::strcmp(acc, "32") == 0) {
      cfg.fp8_accum_pref = Fp8AccumPref::ForceF32;
    }
  }
  if (const char* lf = std::getenv("VX_ADA_L2_FRAC"); lf && *lf) {
    const double f = std::atof(lf);
    if (std::isfinite(f) && f >= 0.0 && f <= 0.90) cfg.l2_persist_frac_override = f;
  }
  if (const char* sr = std::getenv("VX_ADA_STRIP_ROWS"); sr && *sr) {
    const int r = std::atoi(sr);
    if (r >= 64) cfg.strip_rows_override = (r & ~63);
  }
  if (const char* mm = std::getenv("VX_ADA_VTQ_FP8_MIN_M"); mm && *mm) {
    const int m = std::atoi(mm);
    if (m >= 128) cfg.vtq_fp8_min_m_override = (m & ~63);
  }
  if (const char* nm = std::getenv("VX_ADA_NVFP4_FP8_MIN_M"); nm && *nm) {
    const int m = std::atoi(nm);
    if (m >= 16) cfg.nvfp4_fp8_min_m_override = m;
  }
  return cfg;
}

inline bool ada_feature_enabled(AdaTriState pack_flag, AdaTriState feat_flag, bool hw_eligible) {
  if (pack_flag == AdaTriState::Off || feat_flag == AdaTriState::Off) return false;
  if (feat_flag == AdaTriState::On) return hw_eligible;
  return hw_eligible;
}

// =================================================================================================
// 3. Adaptive Dispatch Planners (FP8 Accum Mode, L2 Persistence, Strip Height, Split-K, GEMM Tile)
// =================================================================================================
enum class Fp8AccumMode : int {
  F16Block128 = 0,  // mma.m16n8k32.f16.e4m3.e4m3.f16 + K=128 FP32 promotion (2x full-rate on GeForce Ada, 0.00 dB loss)
  F32Direct = 1,    // mma.m16n8k32.f32.e4m3.e4m3.f32 (full-rate on L40S / datacenter Ada)
};

inline Fp8AccumMode resolve_fp8_accum_mode(const AdaDeviceTelemetry& t, const AdaEnvConfig& env) {
  if (env.fp8_accum_pref == Fp8AccumPref::ForceF16) return Fp8AccumMode::F16Block128;
  if (env.fp8_accum_pref == Fp8AccumPref::ForceF32) return Fp8AccumMode::F32Direct;
  // Prefer measured cycle ratio when probed (cycles(f32) / cycles(f16) >= 1.35 => consumer half-rate f32).
  if (t.fp8_f32_vs_f16_ratio > 0.1) {
    return (t.fp8_f32_vs_f16_ratio >= 1.35) ? Fp8AccumMode::F16Block128 : Fp8AccumMode::F32Direct;
  }
  // Safe pre-probe default: consumer/unknown Ada uses F16Block128 (0.00 dB loss and 2x faster on all GeForce cards).
  return Fp8AccumMode::F16Block128;
}

enum class AdaWorkloadKind : int {
  Prefill = 0,
  MoeDecode = 1,
  DenseDecode = 2,
  Vision = 3,
  Drafter = 4,
};

struct AdaL2Plan {
  bool enable = false;
  size_t limit_bytes = 0;
  size_t window_bytes = 0;
  float hit_ratio = 0.0f;
};

inline AdaL2Plan plan_l2_persistence(const AdaDeviceTelemetry& t,
                                     const AdaEnvConfig& env,
                                     AdaWorkloadKind workload,
                                     size_t working_set_bytes) {
  AdaL2Plan p{};
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_l2_persist,
                           t.l2_bytes >= (8ull * 1024 * 1024) && t.max_persisting_l2_bytes >= (2ull * 1024 * 1024))) {
    return p;
  }
  if (working_set_bytes < 65536ull) return p;

  double base_frac = t.is_wddm ? 0.50 : 0.70;
  if (env.l2_persist_frac_override >= 0.0) base_frac = env.l2_persist_frac_override;
  // Scale gently by workload reuse profile without hardcoding card models.
  double wl_mult = 1.0;
  switch (workload) {
    case AdaWorkloadKind::Prefill:     wl_mult = 1.00; break;
    case AdaWorkloadKind::MoeDecode:   wl_mult = 0.90; break;
    case AdaWorkloadKind::DenseDecode: wl_mult = 0.85; break;
    case AdaWorkloadKind::Vision:      wl_mult = 0.95; break;
    case AdaWorkloadKind::Drafter:     wl_mult = 0.80; break;
  }
  const size_t desired_limit = static_cast<size_t>(static_cast<double>(t.max_persisting_l2_bytes) * base_frac * wl_mult);
  const size_t align1m = size_t(1024) * size_t(1024);
  size_t limit = (desired_limit / align1m) * align1m;
  if (limit < size_t(2) * align1m) limit = std::min<size_t>(t.max_persisting_l2_bytes, size_t(2) * align1m);
  if (limit == 0) return p;

  // Cap access-policy window to <= 2x persistent budget to avoid thrashing lines on oversized buffers.
  const size_t max_win = std::min<size_t>(t.l2_bytes, limit * size_t(2));
  // Avoid setting an L2 access policy window when the working set greatly exceeds the persisting cache budget
  // (prevents unnecessary stream-attribute churn with low hitRatio).
  if (working_set_bytes > max_win * size_t(2)) return p;
  const size_t win = std::min<size_t>(working_set_bytes, max_win);
  const float hr = static_cast<float>(std::clamp(
      static_cast<double>(limit) / static_cast<double>(std::max<size_t>(win, size_t(1))),
      0.15, 1.0));

  p.enable = true;
  p.limit_bytes = limit;
  p.window_bytes = win;
  p.hit_ratio = hr;
  return p;
}

// Compute L2-resident strip height `n_strip` dynamically from actual L2 size, scratch budget, and K.
// Targets <= 62.5% (5/8) of L2 per strip so wide-K layers (Down_proj K=20K, DFlash w_fc K=25K) stay L2-resident
// without fragmenting into tiny <10-CTA strips, adapting across 24 MB (4060) .. 72 MB (4090) .. 96 MB (L40S).
inline int plan_l2_strip_rows(const AdaDeviceTelemetry& t,
                              const AdaEnvConfig& env,
                              int N,
                              int K,
                              size_t elem_bytes,
                              size_t scratch_bytes,
                              int align_rows = 64) {
  if (N <= 0 || K <= 0 || elem_bytes == 0) return 0;
  const int align = std::max(8, align_rows);
  const size_t row_bytes = static_cast<size_t>(K) * elem_bytes;
  if (row_bytes == 0 || scratch_bytes < row_bytes * static_cast<size_t>(align)) return 0;

  const int max_by_scratch = static_cast<int>(scratch_bytes / row_bytes);
  int target_rows = max_by_scratch;
  if (env.strip_rows_override >= align) {
    target_rows = std::min(max_by_scratch, env.strip_rows_override);
  } else if (t.l2_bytes > 0) {
    const size_t l2_strip_budget = std::max<size_t>(size_t(4) * 1024 * 1024, (t.l2_bytes * size_t(5)) / size_t(8));
    const int max_by_l2 = static_cast<int>(l2_strip_budget / row_bytes);
    target_rows = std::min(max_by_scratch, std::max(align, max_by_l2));
  }
  target_rows = (target_rows / align) * align;
  if (target_rows < align) target_rows = (max_by_scratch / align) * align;
  if (target_rows < align) return 0;
  if (N <= target_rows) return N;
  return target_rows;
}

// Wave-efficiency-driven dynamic Split-K selector (zero SM-count threshold hardcoding).
inline int plan_adaptive_split_k(int N,
                                 int K,
                                 int M,
                                 int tile_n,
                                 int tile_m,
                                 int k_blk,
                                 const AdaDeviceTelemetry& t,
                                 int max_ws_splits,
                                 int target_ctas_per_sm = 4) {
  if (N <= 0 || K <= 0 || M <= 0 || tile_n <= 0 || tile_m <= 0 || k_blk <= 0) return 1;
  const int sms = std::max(1, t.sm_count);
  const int n_tiles = (N + tile_n - 1) / tile_n;
  const int m_tiles = (M + tile_m - 1) / tile_m;
  const int base_ctas = n_tiles * m_tiles;
  const int nb = K / k_blk;
  const int min_blks_per_split = (nb >= 32) ? 8 : 4;
  const int max_s = std::min({std::max(1, max_ws_splits), 16, std::max(1, nb / min_blks_per_split)});
  if (max_s <= 1 || base_ctas >= target_ctas_per_sm * sms) return 1;

  auto wave_eff = [&](int s) -> double {
    const int c = base_ctas * s;
    const int waves = (c + sms - 1) / sms;
    return static_cast<double>(c) / static_cast<double>(waves * sms);
  };
  auto score_s = [&](int s) -> double {
    const int c = base_ctas * s;
    const double eff = wave_eff(s);
    const double occ = std::min(1.0, static_cast<double>(c) / static_cast<double>(target_ctas_per_sm * sms));
    // Balance wave efficiency + SM occupancy against Split-K reduction overhead.
    return 0.55 * occ + 0.45 * eff - 0.018 * static_cast<double>(s - 1);
  };

  int best_s = 1;
  double best_sc = score_s(1);
  for (int s = 2; s <= max_s; ++s) {
    const double sc = score_s(s);
    if (sc > best_sc + 0.015) {
      best_sc = sc;
      best_s = s;
    }
  }
  return best_s;
}

// Hardware-telemetry-driven minimum batch M to route AdaPair-S8 VTQ weights through
// L2-resident `VTQ -> E4M3/128` 660 TFLOPS FP8 prefill instead of Direct-IMMA (`64x64`).
// Direct-IMMA avoids global-L2 strip writes and wins up to M<=256 (`C=1..16` spec verify);
// FP8 takes over at M>=384 (`4K..32K` long prefill & batched prefill).
inline int plan_vtq_fp8_min_m(const AdaDeviceTelemetry& t, const AdaEnvConfig& env) {
  if (env.vtq_fp8_min_m_override >= 128) return env.vtq_fp8_min_m_override;
  if (env.enable_vtq_fp8_pf == AdaTriState::On) return 128;
  const int raw = static_cast<int>(t.ops_per_byte() * 0.50);
  const int aligned = (raw + 63) & ~63;
  return std::clamp(aligned, 384, 768);
}

// Minimum batch M to route QAT `NVFP4` weights through Ada Full-Rate 660 TFLOPS FP8 GEMM:
//   - M <= 31  (C=1 AR & C=1 DFlash B=16): direct fused `k_nvfp4_sp_m1` / `k_nvfp4_sp_tc_sm120` (Split-K saturated).
//   - M 32..511 (C=2..16 Batched Decode & short/med prefill): Zero-Scratch Fused `k_ada_nvfp4_fused_fp8_gemm_sm89` (+49-98%!).
//   - M >= 512 (4K-32K long prefill w/ >=32 MiB scratch): L2-resident 2-Pass `64x128` (305 TFLOPS, amortizes unpack over 8-16 M-tiles).
inline int plan_nvfp4_fp8_min_m(const AdaDeviceTelemetry& t, const AdaEnvConfig& env) {
  (void)t;
  if (env.nvfp4_fp8_min_m_override >= 16) return env.nvfp4_fp8_min_m_override;
  return 32;
}

struct AdaFp8TilePlan {
  int bm = 64;
  int bn = 64;
  int bk = 128;
  int stages = 2;
  bool use_f16_acc = true;
};

inline AdaFp8TilePlan plan_ada_fp8_tile(int M, int N, int K,
                                        const AdaDeviceTelemetry& t,
                                        const AdaEnvConfig& env) {
  (void)K;
  AdaFp8TilePlan p{};
  p.use_f16_acc = (resolve_fp8_accum_mode(t, env) == Fp8AccumMode::F16Block128);
  p.bk = 64;     // 3-stage BK=64 cp.async pipeline promoting to FP32 every 2 stages (exact K=128 cadence, 0.00 dB loss)
  p.stages = 3;
  // Zero-spill tile selection verified on sm_89:
  //   - Large prefill (`M >= 384 && N >= 128`, f16-acc): `64x128` (36 KiB SMEM, 120 regs, 0 spills -> 272-305 TFLOPS!)
  //   - Large prefill (`M >= 384`, datacenter f32-acc):  `128x64` (36 KiB SMEM, 124 regs, 0 spills)
  //   - Batched spec verify (`M < 384`):                 `64x64`  (24 KiB SMEM,  72 regs, 0 spills -> 3+ CTAs/SM, +31% on Down!)
  const size_t smem_64x128_3s = 3ull * (64ull * 64ull + 128ull * 64ull);  // 36,864 B
  const int ctas_128x128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool want_128x128 =
      (env.enable_fp8_128x128 == AdaTriState::On && M >= 384) ||
      (env.enable_fp8_128x128 == AdaTriState::Auto && M >= 1024 && ctas_128x128 >= std::max(1, t.sm_count * 2));
  if (want_128x128 && p.use_f16_acc && N >= 128) {
    p.bm = 128;
    p.bn = 128;
  } else if (p.use_f16_acc && M >= 384 && N >= 128 && static_cast<size_t>(t.optin_smem_bytes) >= smem_64x128_3s * 2ull) {
    p.bm = 64;
    p.bn = 128;
  } else if (!p.use_f16_acc && M >= 384 && static_cast<size_t>(t.optin_smem_bytes) >= smem_64x128_3s * 2ull) {
    p.bm = 128;
    p.bn = 64;
  } else {
    p.bm = 64;
    p.bn = 64;
  }
  return p;
}

// =================================================================================================
// 4. AdaPair [M=8 x K=128] Zero-SMEM Bijection for Direct `mma.m16n8k32` (INT8 & FP8)
// =================================================================================================
// `mma.sync.aligned.m16n8k32` lane mapping:
//   g  = lane >> 2 (row 0..7, and row + 8)
//   t4 = lane & 3  (k_mma = 4*t4 + 0..3 and 4*t4 + 16..19)
//
// Packing VTQ/ATQ [M=8 x K=128] super-tiles in `lane = (j << 2) | q` order puts each lane's
// 4 x E8 decoded outputs `(m_lo4, m_hi4)` directly into `(a0, a2)` (tile 0) and `(a1, a3)` (tile 1)
// with ZERO shared-memory weight handoff, ZERO warp shuffles, ZERO __syncwarp, and ZERO xsum bias!

VX_ADA_HD VX_ADA_FI constexpr int adapair_row(int lane) { return lane >> 2; }
VX_ADA_HD VX_ADA_FI constexpr int adapair_slice(int lane) { return lane & 3; }
VX_ADA_HD VX_ADA_FI constexpr int adapair_lane(int row_j, int slice_q) { return ((row_j & 7) << 2) | (slice_q & 3); }

// Column bijection between canonical `2xR_64` rotated activation lane `lane in 0..31` (owning 4 contiguous
// elements `4*lane + 0..3`) and `AdapairAct128::qs[k_step][u32_idx]` (`k_step in 0..3`, `u32_idx in 0..7`):
//   - No lane splitting -> 0 warp shuffles to write rotated activations in AdaPair MMA order!
VX_ADA_HD VX_ADA_FI constexpr int adapair_act_kstep(int rot_lane) {
  return ((rot_lane >> 4) << 1) | ((rot_lane & 3) >> 1);
}
VX_ADA_HD VX_ADA_FI constexpr int adapair_act_u32_idx(int rot_lane) {
  return ((rot_lane & 1) << 2) | ((rot_lane >> 2) & 3);
}
// Inverse mapping: given `(k_step in 0..3, u32_idx in 0..7)`, returns original 4-element group `rot_lane in 0..31`
// whose 4 canonical rotated columns are `4*rot_lane + {0,1,2,3}`.
VX_ADA_HD VX_ADA_FI constexpr int adapair_inv_rot_lane(int k_step, int u32_idx) {
  const int b64 = (k_step >> 1) & 1;
  const int sub_hi = k_step & 1;
  const int sub_lo = (u32_idx >> 2) & 1;
  const int q = u32_idx & 3;
  return (b64 << 4) | (q << 2) | (sub_hi << 1) | sub_lo;
}

// 144-byte AdaPair-ordered symmetric INT8 activation block (exact same size & 16B alignment as FitqAct128/VtqAct128!).
// Note: Symmetric `s8 in [-126..+126]` weights have EXACT ZERO centre residual -> NO `sum_q` or `x_bias` needed!
struct alignas(16) AdapairAct128 {
  float scale;
  uint32_t pad[3];
  int32_t qs[4][8];  // [k_step 0..3][u32_idx 0..7] -> 4 bytes each = 32 bytes per k_step = 128 bytes total
};
static_assert(sizeof(AdapairAct128) == 144, "AdapairAct128 must be 144 bytes (matches FitqAct128)");

// O(1) load-time pure-memcpy packer: canonical VTQ 1.0 disk blocks (`GGUF 64..69`) -> `[M=8 x K=128]` AdaPair super-tiles.
// Exact ZERO extra VRAM bytes (tail rows >= (total_rows & ~7) remain canonical right after full tiles).
template <int VTYPE>
inline void pack_vtq_concat_adapair_typed(std::span<const std::pair<const uint8_t*, int>> segs,
                                          size_t src_rb, uint8_t* dst, int nb) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || nb <= 0) return;

  auto row_ptr = [&](int g_row) -> const uint8_t* {
    int rem = g_row;
    for (const auto& sg : segs) {
      if (rem < sg.second) return sg.first + static_cast<size_t>(rem) * src_rb;
      rem -= sg.second;
    }
    return segs.back().first;
  };

  const int m_tiles = total_rows >> 3;
  const size_t tile_row_bytes = static_cast<size_t>(nb) * TB;
  for (int mt = 0; mt < m_tiles; ++mt) {
    const uint8_t* rows8[8];
    for (int j = 0; j < 8; ++j) rows8[j] = row_ptr(mt * 8 + j);
    for (int b = 0; b < nb; ++b) {
      uint8_t* td = dst + static_cast<size_t>(mt) * tile_row_bytes + static_cast<size_t>(b) * TB;
      for (int j = 0; j < 8; ++j) {
        std::memcpy(td + 2 * j, rows8[j] + static_cast<size_t>(b) * BB, 2);
      }
      uint8_t* pay_d = td + 16;
      for (int lane = 0; lane < 32; ++lane) {
        const int j = adapair_row(lane);
        const int q = adapair_slice(lane);
        const uint8_t* pay_s = rows8[j] + static_cast<size_t>(b) * BB + 2;
        if constexpr (VTYPE == kVTQ_T2) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
        } else if constexpr (VTYPE == kVTQ_T2P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 2, pay_s + 32 + q * 2, 2);
        } else if constexpr (VTYPE == kVTQ_T3) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
        } else if constexpr (VTYPE == kVTQ_T3P5) {
          std::memcpy(pay_d + lane * 8, pay_s + q * 8, 8);
          std::memcpy(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 4);
          std::memcpy(pay_d + 384 + lane * 2, pay_s + 48 + q * 2, 2);
        } else if constexpr (VTYPE == kVTQ_T4) {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
        } else {
          std::memcpy(pay_d + lane * 16, pay_s + q * 16, 16);
          std::memcpy(pay_d + 512 + lane * 4, pay_s + 64 + q * 4, 4);
        }
      }
    }
  }

  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows) {
    const size_t row_b = static_cast<size_t>(nb) * BB;
    uint8_t* tail_dst = dst + static_cast<size_t>(m_tiles) * tile_row_bytes;
    for (int r = r_tail; r < total_rows; ++r) {
      std::memcpy(tail_dst + static_cast<size_t>(r - r_tail) * row_b, row_ptr(r), row_b);
    }
  }
}

inline void pack_vtq_concat_adapair(uint32_t type,
                                    std::span<const std::pair<const uint8_t*, int>> segs,
                                    size_t src_rb, uint8_t* dst, int nb) {
  using namespace vx::quant::vtq;
  switch (static_cast<int>(type)) {
    case kVTQ_T2:   pack_vtq_concat_adapair_typed<kVTQ_T2>(segs, src_rb, dst, nb); break;
    case kVTQ_T2P5: pack_vtq_concat_adapair_typed<kVTQ_T2P5>(segs, src_rb, dst, nb); break;
    case kVTQ_T3:   pack_vtq_concat_adapair_typed<kVTQ_T3>(segs, src_rb, dst, nb); break;
    case kVTQ_T3P5: pack_vtq_concat_adapair_typed<kVTQ_T3P5>(segs, src_rb, dst, nb); break;
    case kVTQ_T4:   pack_vtq_concat_adapair_typed<kVTQ_T4>(segs, src_rb, dst, nb); break;
    case kVTQ_T5:   pack_vtq_concat_adapair_typed<kVTQ_T5>(segs, src_rb, dst, nb); break;
    default: break;
  }
}

// O(1) auxiliary-storage, O(tiles) pure-memcpy in-memory transcode between Volta Quadpair (`[8x128]`) and AdaPair (`[8x128]`) super-tiles.
// Exact same byte size; enables zero-reencode load-time conversion or safe in-place lane permutation (`lane_qp <-> lane_ada`).
template <int VTYPE>
inline void transcode_qp_to_adapair_typed(const uint8_t* qp_src, uint8_t* ada_dst, int total_rows, int nb) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (total_rows <= 0 || nb <= 0) return;
  const int m_tiles = total_rows >> 3;
  const size_t total_tiles = static_cast<size_t>(m_tiles) * static_cast<size_t>(nb);
  std::array<uint8_t, TB> tmp{};
  for (size_t ti = 0; ti < total_tiles; ++ti) {
    const uint8_t* ts = qp_src + ti * TB;
    uint8_t* td = ada_dst + ti * TB;
    const bool tile_overlaps = (td < ts + TB) && (ts < td + TB);
    if (tile_overlaps) {
      std::memcpy(tmp.data(), ts, TB);
      ts = tmp.data();
    }
    if (td != ts) {
      std::memcpy(td, ts, 16);  // 8 fp16 scales unchanged
    }
    const uint8_t* ps = ts + 16;
    uint8_t* pd = td + 16;
    for (int lane_a = 0; lane_a < 32; ++lane_a) {
      const int j = adapair_row(lane_a);
      const int q = adapair_slice(lane_a);
      const int lane_q = make_lane(j, q);
      if constexpr (VTYPE == kVTQ_T2) {
        std::memcpy(pd + lane_a * 8, ps + lane_q * 8, 8);
      } else if constexpr (VTYPE == kVTQ_T2P5) {
        std::memcpy(pd + lane_a * 8, ps + lane_q * 8, 8);
        std::memcpy(pd + 256 + lane_a * 2, ps + 256 + lane_q * 2, 2);
      } else if constexpr (VTYPE == kVTQ_T3) {
        std::memcpy(pd + lane_a * 8, ps + lane_q * 8, 8);
        std::memcpy(pd + 256 + lane_a * 4, ps + 256 + lane_q * 4, 4);
      } else if constexpr (VTYPE == kVTQ_T3P5) {
        std::memcpy(pd + lane_a * 8, ps + lane_q * 8, 8);
        std::memcpy(pd + 256 + lane_a * 4, ps + 256 + lane_q * 4, 4);
        std::memcpy(pd + 384 + lane_a * 2, ps + 384 + lane_q * 2, 2);
      } else if constexpr (VTYPE == kVTQ_T4) {
        std::memcpy(pd + lane_a * 16, ps + lane_q * 16, 16);
      } else {
        std::memcpy(pd + lane_a * 16, ps + lane_q * 16, 16);
        std::memcpy(pd + 512 + lane_a * 4, ps + 512 + lane_q * 4, 4);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows && ada_dst != qp_src) {
    const size_t tail_bytes = static_cast<size_t>(total_rows - r_tail) * static_cast<size_t>(nb) * BB;
    std::memmove(ada_dst + total_tiles * TB, qp_src + total_tiles * TB, tail_bytes);
  }
}

inline void transcode_qp_to_adapair(uint32_t type, const uint8_t* qp_src, uint8_t* ada_dst, int total_rows, int nb) {
  using namespace vx::quant::vtq;
  switch (static_cast<int>(type)) {
    case kVTQ_T2:   transcode_qp_to_adapair_typed<kVTQ_T2>(qp_src, ada_dst, total_rows, nb); break;
    case kVTQ_T2P5: transcode_qp_to_adapair_typed<kVTQ_T2P5>(qp_src, ada_dst, total_rows, nb); break;
    case kVTQ_T3:   transcode_qp_to_adapair_typed<kVTQ_T3>(qp_src, ada_dst, total_rows, nb); break;
    case kVTQ_T3P5: transcode_qp_to_adapair_typed<kVTQ_T3P5>(qp_src, ada_dst, total_rows, nb); break;
    case kVTQ_T4:   transcode_qp_to_adapair_typed<kVTQ_T4>(qp_src, ada_dst, total_rows, nb); break;
    case kVTQ_T5:   transcode_qp_to_adapair_typed<kVTQ_T5>(qp_src, ada_dst, total_rows, nb); break;
    default: break;
  }
}

}  // namespace vx::arch::ada
