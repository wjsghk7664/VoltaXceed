#pragma once
// Wave 2 (Pillar 5C) — Skinny MoE small-M (M = 1..16) fused Gate+Up+SwiGLU -> VtqAct128
// & SM-scaled Split-K / down-projection grid policy + CPU reference parity helper.
// Pure C++20 header with zero CUDA runtime dependency (compiles cleanly under -DVX_CUDA=OFF).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "kern/registry.h"
#include "kern/volta_vtq_policy.h"
#include "quant/fitq.h"
#include "quant/vtq.h"

namespace vx::kern::hc3 {

struct SkinnyMoeVtqPlan {
  bool use_fused_gu_swiglu = false;  // Fuse silu(g)*u + VtqAct128 inside small-M VTQ GU kernel
  int gu_sk = 1;                     // Split-K factor for VTQ GU kernel (1, 2, or 4)
  int dn_gy = 1;                     // SM-scaled Y grid dimension for VTQ down kernel
};

// Compute SM-scaled Split-K factor for small-M VTQ Gate+Up kernels and Y-grid for VTQ Down kernels.
// Scales cleanly across variable SM counts (80 Volta V100 / 108 Ampere A100 / 128+ Ada/Hopper/Blackwell)
// and across 1x / 2x / 3x / 4x EP topologies (extending Split-K across rows = 3..8 on 4x EP).
inline SkinnyMoeVtqPlan plan_skinny_moe_vtq(int sm_count,
                                            int rows,
                                            int cells,
                                            int n_embd,
                                            int n_ff,
                                            int ep_world,
                                            bool vtq_gu_ok,
                                            bool vtq_dn_ok,
                                            bool default_or_lossless,
                                            bool strict_det,
                                            bool env_fused_on) noexcept {
  SkinnyMoeVtqPlan out{};
  const int sms = (sm_count > 0) ? sm_count : 80;
  const int world = std::max(1, ep_world);

  // Down-projection SM-scaled grid Y: each CTA covers 32 output rows -> x_ctas = ceil(n_embd / 32).
  // Scale dn_gy with sm_count so total active CTAs fill full SM waves across 80 / 108 / 128+ SMs.
  const int x_ctas = std::max(1, (n_embd + 31) / 32);
  const int target_dn_ctas = std::max(sms, (rows <= 2 ? sms * 2 : sms * 3));
  const int raw_gy = (target_dn_ctas + x_ctas - 1) / x_ctas;
  const int max_gy = std::max(1, std::min(cells, (rows <= 2) ? 6 : 8));
  out.dn_gy = vtq_dn_ok ? std::clamp(raw_gy, 1, max_gy) : 1;

  // Fused Gate+Up+SwiGLU -> VtqAct128 eligibility (small-M M = 1..16).
  // Requires n_ff % 128 == 0 and n_embd % 128 == 0 so each CTA owns one exact 128-channel VtqAct128 block.
  const bool geom_ok = (rows >= 1 && rows <= 16) && (n_ff > 0 && (n_ff % 128) == 0) &&
                       (n_embd > 0 && (n_embd % 128) == 0);
  if (!vtq_gu_ok || !geom_ok || !env_fused_on || !default_or_lossless || strict_det) {
    out.use_fused_gu_swiglu = false;
    out.gu_sk = 1;
    return out;
  }

  out.use_fused_gu_swiglu = true;

  // Each fused CTA owns 1 b_ff (128 channels) x 1 expert (approx active_experts = ceil(cells / max(1, rows/2))).
  // On 4x EP, per-rank active experts shrink ~4x, so rows = 3..8 are still CTA-starved without Split-K!
  const int nb_ff = n_ff / 128;
  const int est_active_exp = std::max(1, (cells + std::max(1, rows / 2) - 1) / std::max(1, rows / 2));
  const int base_ctas = nb_ff * est_active_exp;
  const int nb_k = n_embd / 128;
  const int wave_target = (world >= 2 && rows <= 8) ? (sms * 3) : (sms * 2);

  if (nb_k >= 8 && base_ctas * 4 <= wave_target && (rows <= 2 || (world >= 2 && rows <= 8))) {
    out.gu_sk = 4;
  } else if (nb_k >= 4 && base_ctas * 2 <= wave_target && (rows <= 4 || (world >= 2 && rows <= 12))) {
    out.gu_sk = 2;
  } else {
    out.gu_sk = 1;
  }
  return out;
}

// Host-side mirrors of VtqAct128 (144 bytes) for CPU reference parity testing of fused SwiGLU -> VtqAct128.
struct alignas(16) HostVtqAct128 {
  float scale = 0.0f;
  int16_t sum_q[4] = {0, 0, 0, 0};
  uint32_t pad = 0u;
  int32_t qs[4][8] = {};
};
static_assert(sizeof(HostVtqAct128) == 144, "HostVtqAct128 must match 144-byte VtqAct128 layout");

// Pure CPU reference matching:
//   h[i] = silu(gate[i]) * up[i]  for i in 0..127
//   rot128_2x64_fwd(h)
//   quantize int8 [-127, 127] into Quadpair-ordered VtqAct128 (identical to quant_vtq_act128_in_reg).
inline HostVtqAct128 skinny_moe_swiglu_vtq_act128_ref(const float gate[128], const float up[128]) {
  float v[128];
  for (int i = 0; i < 128; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    v[i] = silu * up[i];
  }
  vx::quant::vtq::rot128_2x64_fwd(v);

  float mx = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const float a = std::fabs(v[i]);
    if (a > mx) mx = a;
  }
  const float scale = (mx > 0.0f && std::isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && std::isfinite(mx)) ? (127.0f / mx) : 0.0f;

  HostVtqAct128 dst{};
  dst.scale = scale;
  dst.pad = 0u;

  int32_t slice_sum[4] = {0, 0, 0, 0};
  for (int lane = 0; lane < 32; ++lane) {
    const int base = (lane >> 4) * 64 + (lane & 15) * 4;
    int q[4];
    for (int k = 0; k < 4; ++k) {
      const float scaled = v[base + k] * inv_s;
      const int qi = static_cast<int>(std::nearbyint(scaled));
      q[k] = std::clamp(qi, -127, 127);
    }
    const int q_dst = (lane >> 2) & 3;
    const int w_dst = ((lane >> 4) << 2) | (lane & 3);
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[0]))) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[1]))) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[2]))) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[3]))) << 24);
    dst.qs[q_dst][w_dst] = static_cast<int32_t>(u);
    slice_sum[q_dst] += q[0] + q[1] + q[2] + q[3];
  }
  for (int q_dst = 0; q_dst < 4; ++q_dst) {
    dst.sum_q[q_dst] = static_cast<int16_t>(slice_sum[q_dst]);
  }
  return dst;
}

struct SkinnyMoeFitqPlan {
  bool use_fused_gu_swiglu = false;  // Fuse silu(g)*u + FitqAct128 inside small-M FITQ GU kernel
  int gu_sk = 1;                     // Split-K factor for FITQ GU kernel (1, 2, or 4)
  int dn_gy = 1;                     // SM-scaled Y grid dimension for FITQ down kernel
};

// Compute SM-scaled Split-K factor for small-M FITQ Gate+Up kernels and Y-grid for FITQ Down kernels.
inline SkinnyMoeFitqPlan plan_skinny_moe_fitq(int sm_count,
                                              int rows,
                                              int cells,
                                              int n_embd,
                                              int n_ff,
                                              int ep_world,
                                              bool fitq_gu_ok,
                                              bool fitq_dn_ok,
                                              bool default_or_lossless,
                                              bool strict_det,
                                              bool env_fused_on) noexcept {
  const auto vp = plan_skinny_moe_vtq(sm_count, rows, cells, n_embd, n_ff, ep_world,
                                      fitq_gu_ok, fitq_dn_ok, default_or_lossless,
                                      strict_det, env_fused_on);
  return SkinnyMoeFitqPlan{vp.use_fused_gu_swiglu, vp.gu_sk, vp.dn_gy};
}

// Resolve Y-grid cap for Ampere FITQ down projection (A3):
// Restrict skinny sp.dn_gy clamp strictly to single-row decode (rows <= 1) or multi-rank EP (ep_world >= 2, rows <= 16);
// restore full (sms > 48 ? 128 : 64) Y-grid for single-GPU rows >= 2 (fixes RTX 3090 gy_dn=4 grid collapse).
inline int resolve_fitq_ampere_dn_gy_cap(int sms, int rows, int ep_world, int sp_dn_gy) noexcept {
  const bool use_skinny_clamp = (rows <= 1) || (ep_world >= 2 && rows <= 16);
  if (use_skinny_clamp) return std::max(1, sp_dn_gy);
  return (sms > 48) ? 128 : 64;
}

// Resolve whether FITQ small-M fused Gate+Up+SwiGLU+quant kernel (with per-(ec, b128) global atomicAdd)
// is enabled (A3): defaults OFF on cc < 90 (Volta/Turing/Ampere/Ada) to keep the lock-free
// fitq_hc3_gu_swiglu_ampere_kernel; opt-in via VX_FITQ_FUSED_GU_SWIGLU=1 (or VX_FITQ_GU_QUANT=1).
inline bool resolve_fitq_fused_gu_swiglu_default(int cc,
                                                 const char* env_fused = nullptr,
                                                 const char* env_gu_quant = nullptr) noexcept {
  if (env_fused && *env_fused) return std::atoi(env_fused) != 0;
  if (env_gu_quant && *env_gu_quant) return std::atoi(env_gu_quant) != 0;
  return cc >= 90;
}

// Host-side mirror of FitqAct128 (144 bytes == 4 * sizeof(block_q8_1)) for CPU reference parity testing.
struct alignas(16) HostFitqAct128 {
  float scale = 0.0f;
  float sum_a = 0.0f;
  uint32_t pad[2] = {0u, 0u};
  int32_t qs[32] = {};
};
static_assert(sizeof(HostFitqAct128) == 144, "HostFitqAct128 must match 144-byte FitqAct128 layout");

// Pure CPU reference matching:
//   h[i] = silu(gate[i]) * up[i]  for i in 0..127
//   rot128_fwd(h) = fwht128(h * s_128)
//   quantize int8 [-127, 127] into FitqAct128 (identical to fitq_k::quant_act128_in_reg).
inline HostFitqAct128 skinny_moe_swiglu_fitq_act128_ref(const float gate[128], const float up[128]) {
  float v[128];
  for (int i = 0; i < 128; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    v[i] = silu * up[i];
  }
  vx::quant::fitq::rot128_fwd(v);

  float mx = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const float a = std::fabs(v[i]);
    if (a > mx) mx = a;
  }
  const float scale = (mx > 0.0f && std::isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && std::isfinite(mx)) ? (127.0f / mx) : 0.0f;

  HostFitqAct128 dst{};
  dst.scale = scale;
  dst.pad[0] = 0u;
  dst.pad[1] = 0u;

  int32_t total_sum = 0;
  for (int lane = 0; lane < 32; ++lane) {
    int q[4];
    for (int k = 0; k < 4; ++k) {
      const float scaled = v[lane * 4 + k] * inv_s;
      const int qi = static_cast<int>(std::nearbyint(scaled));
      q[k] = std::clamp(qi, -127, 127);
    }
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[0]))) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[1]))) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[2]))) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[3]))) << 24);
    dst.qs[lane] = static_cast<int32_t>(u);
    total_sum += q[0] + q[1] + q[2] + q[3];
  }
  dst.sum_a = static_cast<float>(total_sum);
  return dst;
}

inline bool volta_vtq_hc3_env_on() noexcept {
  return volta_vtq_policy().qp;
}

// Check whether card & runtime selection permit opt-in Volta sm_70 INT8-activation VTQ HC3 execution.
inline bool volta_vtq_hc3_allowed(const CardKey& card, const Selection& sel,
                                  bool env_enabled = volta_vtq_hc3_env_on()) noexcept {
  return env_enabled && card.cc_major == 7 && card.cc_minor == 0 &&
         sel.mode == Mode::Default && !sel.lossless_preset &&
         !sel.verify && !sel.require_batch_invariance;
}

}  // namespace vx::kern::hc3
