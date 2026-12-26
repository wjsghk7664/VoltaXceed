// src/arch/blackwell/bw_moe_kernels_sm120.cu
// Dedicated Blackwell (sm_120a / sm_121a) translation unit for 5th-gen FP4 & MXFP8/VTQ MoE kernels.
// Compiled ONLY for CX_BLACKWELL_CUDA_ARCHS (`120a-real` / `121a-real`) so non-Blackwell builds pay 0 compile cost.

#define BW_DEFINE_HC3_KERNELS 1
#include "arch/blackwell/bw_moe_kernels_sm120.h"

#include "arch/blackwell/bw_fp4_moe_sm120.cuh"
#include "arch/blackwell/bw_mxfp8_vtq_moe_sm120.cuh"

namespace vx::arch::blackwell {

bool bw_hc3_fp4_active() {
  static const int env_on = bw_env_int("VX_BW_FP4_HC3", 1);
  if (env_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  return is_blackwell_sm12x(query_device_traits(dev).cc);
}

void bw_fp4_invalidate_cache_dev(int dev) {
  bw_fp4_invalidate_cache(dev);
}

void bw_mxfp8_bind_ext_ws(int dev, void* base, size_t bytes) {
  if (dev < 0 || dev >= 64) return;
  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  sc.ext_base = base;
  sc.ext_bytes = base ? bytes : 0;
  sc.ext_protected = false;
  sc.clear_x_cache();
}

void bw_mxfp8_set_ext_protected(int dev, bool protect) {
  if (dev < 0 || dev >= 64) return;
  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  sc.ext_protected = protect;
  sc.clear_x_cache();
}

void bw_mxfp8_invalidate_x(int dev) {
  if (dev < 0 || dev >= 64) return;
  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  sc.clear_x_cache();
}

void bw_mxfp8_clear_x_if_aliased(int dev, const void* y_dst) {
  if (dev < 0 || dev >= 64 || !y_dst) return;
  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  if (sc.last_x_ptr == y_dst) sc.clear_x_cache();
}

bool bw_try_launch_pf_ggml(int type, bool hilo, bool l4,
                           const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64) {
  if (l4 || !is_blackwell_sm12x(cc)) return false;
  // Tiny matrices (M < 64, or dense n_tok < 16) are faster and FP32-exact on standard pf_gemm/GEMV.
  if (a.M < 64 || (!a.tiles && a.n_tok < 16)) return false;
  if (type == vx::kern::T_GGML_NVFP4) {
    return hilo ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlNvfp4, true>(a, grid, s, cc, is_t64)
                : launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlNvfp4, false>(a, grid, s, cc, is_t64);
  }
  if (type == vx::kern::T_MXFP4) {
    return hilo ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlMxfp4, true>(a, grid, s, cc, is_t64)
                : launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlMxfp4, false>(a, grid, s, cc, is_t64);
  }
  if (type == vx::kern::T_NVFP4) {
    return hilo ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::VxNvfp4, true>(a, grid, s, cc, is_t64)
                : launch_bw_pf_fp4_gguf<Fp4WeightLayout::VxNvfp4, false>(a, grid, s, cc, is_t64);
  }
  if (type == static_cast<int>(vx::GgmlType::MXFP8) && !a.tiles && a.w && a.raw_x && a.y && a.n_tok > 0) {
    return launch_bw_mxfp8_linear<2, float>(
        a.w, nullptr, a.row_bytes, a.M, a.K, a.raw_x, a.raw_ldx, a.n_tok,
        a.y, a.ldy, /*accumulate=*/false, a.epi, s);
  }
  return false;
}

bool bw_try_launch_pf_dense_mxfp8(int type, const vx::kern::PfGemmArgs& a, const void* ext_f16, cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc) || a.hilo != 0 || a.tiles || a.mode != vx::kern::PF_OUT_STORE) return false;
  if (!a.w || (!a.raw_x && !ext_f16) || !a.y || a.M < 64 || a.n_tok < 64) return false;
  if (type != vx::kern::T_Q8_0 && type != vx::kern::T_BF16 && type != vx::kern::T_F16) return false;
  const uint8_t* w_base = static_cast<const uint8_t*>(a.w) + a.w_off;
  return launch_bw_mxfp8_dense_ggml(
      type, w_base, a.row_bytes, a.M, a.K, a.raw_x, a.raw_ldx,
      static_cast<const __half*>(ext_f16), a.n_tok, a.y, a.ldy, a.epi, s);
}

bool bw_try_launch_pf_hc_q8s_mxfp8(const vx::kern::PfGemmArgs& a, bool is_up, const void* ext_f16, cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc) || a.hilo != 0 || a.tiles || a.mode != vx::kern::PF_OUT_STORE) return false;
  if (!a.w || (!a.raw_x && !ext_f16) || !a.y || a.M < 64 || a.n_tok < 64) return false;
  const uint8_t* w_base = static_cast<const uint8_t*>(a.w) + a.w_off;
  return launch_bw_mxfp8_hc_q8s(
      is_up, w_base, a.row_bytes, a.M, a.K, a.raw_x, a.raw_ldx,
      static_cast<const __half*>(ext_f16), a.n_tok, a.y, a.ldy, a.epi, s);
}

bool bw_try_launch_pf_vtq(int vtype, bool hilo,
                          const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64) {
  if (hilo || !is_blackwell_sm12x(cc)) return false;
  switch (vtype) {
#define XBW_V(V) case V: return launch_bw_pf_vtq_mxfp8<V, false>(a, grid, s, cc, is_t64);
    XBW_V(vx::kern::T_VTQ_T2)
    XBW_V(vx::kern::T_VTQ_T2P5)
    XBW_V(vx::kern::T_VTQ_T3)
    XBW_V(vx::kern::T_VTQ_T3P5)
    XBW_V(vx::kern::T_VTQ_T4)
    XBW_V(vx::kern::T_VTQ_T5)
#undef XBW_V
    default: return false;
  }
}

bool bw_try_run_vtq_moe_prefill(
    int gu_type, int down_type,
    const float* raw_x,
    const vx::kern::PfTile* tiles, const int32_t* n_tiles, const int32_t* order,
    const float* wts,
    void* pg_h_alias, void* pb_h_alias, float* hbuf,
    unsigned long long* yfx, unsigned int* d_flags,
    int64_t slab_gu, int64_t down_row,
    int n_f, int H, int ff, int k_keep, int npos, unsigned max_tiles_gy,
    cudaStream_t s, int cc, int n_experts, bool f32_out) {
  if (!is_blackwell_sm12x(cc)) return false;
  static const int env_on = bw_env_int("VX_BW_VTQ_UNIFIED", 1);
  if (env_on == 0) return false;
  if (!vx::quant::vtq::is_vtq(gu_type) || !vx::quant::vtq::is_vtq(down_type)) return false;
  if (!raw_x || !tiles || !n_tiles || !order || !pg_h_alias || !pb_h_alias || !hbuf || !yfx) return false;
  if (n_f <= 0 || npos <= 0 || H <= 0 || (H & 127) != 0 || ff <= 0 || (ff & 127) != 0 || k_keep <= 0) return false;
  const int64_t gu_rb = slab_gu / ff;
  if (slab_gu != static_cast<int64_t>(ff) * gu_rb) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!dt.has_fp4_tc) return false;

  auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
  const size_t x_codes_b = align256(static_cast<size_t>(n_f) * static_cast<size_t>(H));
  const size_t h_codes_b = align256(static_cast<size_t>(npos) * static_cast<size_t>(ff));
  // Verify aliased scratch fits safely inside PG.h (2 * npos * H B) and PB.h (2 * npos * ff B):
  const size_t x_need_b = x_codes_b + static_cast<size_t>(n_f) * static_cast<size_t>(H >> 5);
  const size_t h_need_b = h_codes_b + static_cast<size_t>(npos) * static_cast<size_t>(ff >> 5);
  if (x_need_b > static_cast<size_t>(npos) * static_cast<size_t>(H) * 2u) return false;
  if (h_need_b > static_cast<size_t>(npos) * static_cast<size_t>(ff) * 2u) return false;

  uint8_t* x_codes = static_cast<uint8_t*>(pg_h_alias);
  uint8_t* x_scales = x_codes + x_codes_b;
  uint8_t* h_codes = static_cast<uint8_t*>(pb_h_alias);
  uint8_t* h_scales = h_codes + h_codes_b;

  // 1) Pre-rotate + quantize X once (`n_f x H` -> ~8-13 MB L2-resident MXFP8!)
  const int64_t x_blks = static_cast<int64_t>(n_f) * (H >> 7);
  const unsigned gx_q = static_cast<unsigned>(std::clamp<int64_t>((x_blks + 7) / 8, 1, 65535));
  k_bw_vtq_rot_quant_mxfp8_f32_sm120<<<gx_q, 256, 0, s>>>(raw_x, H, n_f, H, x_codes, x_scales);

  // Pack #3A + #4B + #6C: L2-Resident Micro-Batched VTQ->MXFP8 Dequant + Pure 2-Stage cp.async Blackwell TC MoE!
  // Gate on avg >= 1 T64 tile/expert (`npos >= 64 * eff_max_exp`) so E=512 Flash-Next (4096*8 = 32768, skewed
  // hot experts have 2-8 tiles!) activates batched L2-cached MXFP8 (-164 ms on 16K!), while short prompts stay fused.
  static const int env_batched = bw_env_int("VX_BW_VTQ_BATCHED_PF", 1);
  const int eff_max_exp = std::min(kBwVtqMaxExp, std::max(1, n_experts));
  const bool enough_reuse = (env_batched >= 2) || (static_cast<int64_t>(npos) >= static_cast<int64_t>(eff_max_exp) * 64);
  const size_t total_pg = static_cast<size_t>(npos) * static_cast<size_t>(H) * 2u;
  const size_t x_used_b = x_codes_b + align256(static_cast<size_t>(n_f) * static_cast<size_t>(H >> 5));
  const size_t plan_b = align256(sizeof(BwVtqBatchPlan) + static_cast<size_t>(max_tiles_gy) * sizeof(BwVtqBatchTile));
  // Pack #7A: Adaptive L2 batch cap (auto: 40 MiB for E<=256 avoids L2 thrashing alongside y_f32/hbuf_h16;
  // 68 MiB for E>256 slashes batch count 43->26 on E=512 Flash-Next for +6.4% prefill!).
  static const int env_l2_mb = bw_env_int("VX_BW_VTQ_L2_CAP_MB", 0);
  const int l2_mb = (env_l2_mb > 0) ? std::clamp(env_l2_mb, 16, 68) : ((eff_max_exp > 256) ? 68 : 40);
  const size_t l2_cap_bytes = static_cast<size_t>(l2_mb) * 1024u * 1024u;
  const size_t free_pg_gu = (total_pg > x_used_b + plan_b) ? (total_pg - x_used_b - plan_b) : 0u;
  const size_t l2_cap_gu = std::min<size_t>(free_pg_gu, l2_cap_bytes);
  const size_t gu_c_b = align256(static_cast<size_t>(ff) * static_cast<size_t>(H));
  const size_t gu_s_b = align256(static_cast<size_t>(ff) * static_cast<size_t>(H >> 5));
  const size_t gu_mat_stride = gu_c_b + gu_s_b;
  const size_t gu_slot_stride = 2u * gu_mat_stride;
  const int B_e_gu = (gu_slot_stride > 0) ? static_cast<int>(std::min<size_t>(32u, l2_cap_gu / gu_slot_stride)) : 0;

  const size_t free_pg_dn = (total_pg > plan_b) ? (total_pg - plan_b) : 0u;
  const size_t l2_cap_dn = std::min<size_t>(free_pg_dn, l2_cap_bytes);
  const size_t dn_c_b = align256(static_cast<size_t>(H) * static_cast<size_t>(ff));
  const size_t dn_s_b = align256(static_cast<size_t>(H) * static_cast<size_t>(ff >> 5));
  const size_t dn_slot_stride = dn_c_b + dn_s_b;
  const int B_e_dn = (dn_slot_stride > 0) ? static_cast<int>(std::min<size_t>(64u, l2_cap_dn / dn_slot_stride)) : 0;

  const bool use_batched_gu = (env_batched != 0) && enough_reuse && (n_f >= 1024) && (B_e_gu >= 8) &&
                              (B_e_gu * kBwVtqMaxBatches >= eff_max_exp) && (max_tiles_gy > 0);
  const bool use_batched_dn = (env_batched != 0) && enough_reuse && (n_f >= 1024) && (B_e_dn >= 8) &&
                              (B_e_dn * kBwVtqMaxBatches >= eff_max_exp) && (max_tiles_gy > 0);

  // Pack #4B: Store SwiGLU intermediate as L2-resident __half inside hbuf (2x smaller -> 32 MB < 96 MB L2!).
  __half* hbuf_h16 = reinterpret_cast<__half*>(hbuf);

  // 2) Fused Gate + Up + SwiGLU directly into L2-resident hbuf_h16
  if (use_batched_gu) {
    auto* plan_gu = reinterpret_cast<BwVtqBatchPlan*>(static_cast<uint8_t*>(pg_h_alias) + x_used_b);
    uint8_t* cache_gu = static_cast<uint8_t*>(pg_h_alias) + x_used_b + plan_b;
    const int n_batches_gu = std::min(kBwVtqMaxBatches, (eff_max_exp + B_e_gu - 1) / B_e_gu);
    k_bw_vtq_plan_batches_sm120<<<1, 256, 0, s>>>(
        tiles, n_tiles, static_cast<int>(max_tiles_gy), B_e_gu, n_batches_gu, plan_gu, d_flags);
    const dim3 g_deq_gu(static_cast<unsigned>((ff + 31) / 32), static_cast<unsigned>(B_e_gu), 2u);
    const unsigned gy_b = static_cast<unsigned>(std::min<int>(static_cast<int>(max_tiles_gy), std::max(64, B_e_gu * 6)));
    const dim3 g_gemm_gu(static_cast<unsigned>((ff + 63) / 64), gy_b);
    for (int b = 0; b < n_batches_gu; ++b) {
      switch (gu_type) {
#define XBW_DQ_GU(V)                                                                                                \
  case V:                                                                                                           \
    k_bw_vtq_dequant_mxfp8_batch_sm120<V, true><<<g_deq_gu, 128, 0, s>>>(                                           \
        plan_gu, b, 0, slab_gu, gu_rb, ff, H, cache_gu, gu_slot_stride, gu_c_b, gu_mat_stride);                     \
    break;
        XBW_DQ_GU(vx::kern::T_VTQ_T2)
        XBW_DQ_GU(vx::kern::T_VTQ_T2P5)
        XBW_DQ_GU(vx::kern::T_VTQ_T3)
        XBW_DQ_GU(vx::kern::T_VTQ_T3P5)
        XBW_DQ_GU(vx::kern::T_VTQ_T4)
        XBW_DQ_GU(vx::kern::T_VTQ_T5)
#undef XBW_DQ_GU
        default: return false;
      }
      k_bw_mxfp8_gu_silu_cached_sm120<<<g_gemm_gu, 256, 0, s>>>(
          plan_gu, b, order, x_codes, x_scales, cache_gu, gu_slot_stride, gu_c_b, gu_mat_stride, ff, H, k_keep, hbuf_h16);
    }
  } else {
    const dim3 g_gu(static_cast<unsigned>((ff + 63) / 64), max_tiles_gy);
    switch (gu_type) {
#define XBW_UGU(V)                                                                                                  \
  case V:                                                                                                           \
    k_bw_vtq_mxfp8_gu_silu_l2_sm120<V><<<g_gu, 256, 0, s>>>(                                                        \
        tiles, n_tiles, order, x_codes, x_scales, slab_gu, gu_rb, ff, H, k_keep, hbuf_h16, d_flags);                \
    break;
      XBW_UGU(vx::kern::T_VTQ_T2)
      XBW_UGU(vx::kern::T_VTQ_T2P5)
      XBW_UGU(vx::kern::T_VTQ_T3)
      XBW_UGU(vx::kern::T_VTQ_T3P5)
      XBW_UGU(vx::kern::T_VTQ_T4)
      XBW_UGU(vx::kern::T_VTQ_T5)
#undef XBW_UGU
      default: return false;
    }
  }

  // 3) Pre-rotate + quantize L2-resident hbuf_h16 once (`npos x ff` -> ~16-36 MB L2-resident MXFP8!)
  const int64_t h_blks = static_cast<int64_t>(npos) * (ff >> 7);
  const unsigned gh_q = static_cast<unsigned>(std::clamp<int64_t>((h_blks + 7) / 8, 1, 65535));
  k_bw_vtq_rot_quant_mxfp8_h16_sm120<<<gh_q, 256, 0, s>>>(hbuf_h16, ff, npos, ff, h_codes, h_scales);

  // 4) Down projection directly from L2-resident h_codes -> weighted fixed-point yfx!
  if (use_batched_dn) {
    // x_codes is dead after Gate+Up, so Down reuses PG.h from byte 0!
    auto* plan_dn = reinterpret_cast<BwVtqBatchPlan*>(pg_h_alias);
    uint8_t* cache_dn = static_cast<uint8_t*>(pg_h_alias) + plan_b;
    const int n_batches_dn = std::min(kBwVtqMaxBatches, (eff_max_exp + B_e_dn - 1) / B_e_dn);
    k_bw_vtq_plan_batches_sm120<<<1, 256, 0, s>>>(
        tiles, n_tiles, static_cast<int>(max_tiles_gy), B_e_dn, n_batches_dn, plan_dn, d_flags);
    const dim3 g_deq_dn(static_cast<unsigned>((H + 31) / 32), static_cast<unsigned>(B_e_dn), 1u);
    const unsigned gy_b = static_cast<unsigned>(std::min<int>(static_cast<int>(max_tiles_gy), std::max(64, B_e_dn * 6)));
    const dim3 g_gemm_dn(static_cast<unsigned>((H + 63) / 64), gy_b);
    for (int b = 0; b < n_batches_dn; ++b) {
      switch (down_type) {
#define XBW_DQ_DN(V)                                                                                                \
  case V:                                                                                                           \
    k_bw_vtq_dequant_mxfp8_batch_sm120<V, false><<<g_deq_dn, 128, 0, s>>>(                                          \
        plan_dn, b, 2 * slab_gu, 0, down_row, H, ff, cache_dn, dn_slot_stride, dn_c_b, 0);                          \
    break;
        XBW_DQ_DN(vx::kern::T_VTQ_T2)
        XBW_DQ_DN(vx::kern::T_VTQ_T2P5)
        XBW_DQ_DN(vx::kern::T_VTQ_T3)
        XBW_DQ_DN(vx::kern::T_VTQ_T3P5)
        XBW_DQ_DN(vx::kern::T_VTQ_T4)
        XBW_DQ_DN(vx::kern::T_VTQ_T5)
#undef XBW_DQ_DN
        default: return false;
      }
      if (f32_out) {
        k_bw_mxfp8_down_cached_sm120<true><<<g_gemm_dn, 256, 0, s>>>(
            plan_dn, b, order, wts, h_codes, h_scales, cache_dn, dn_slot_stride, dn_c_b, H, ff, k_keep, yfx, d_flags);
      } else {
        k_bw_mxfp8_down_cached_sm120<false><<<g_gemm_dn, 256, 0, s>>>(
            plan_dn, b, order, wts, h_codes, h_scales, cache_dn, dn_slot_stride, dn_c_b, H, ff, k_keep, yfx, d_flags);
      }
    }
  } else {
    const dim3 g_dn(static_cast<unsigned>((H + 63) / 64), max_tiles_gy);
    switch (down_type) {
#define XBW_UDN(V)                                                                                                  \
  case V:                                                                                                           \
    if (f32_out) {                                                                                                  \
      k_bw_vtq_mxfp8_down_l2_sm120<V, true><<<g_dn, 256, 0, s>>>(                                                   \
          tiles, n_tiles, order, wts, h_codes, h_scales, 2 * slab_gu, down_row, H, ff, k_keep, yfx, d_flags);       \
    } else {                                                                                                        \
      k_bw_vtq_mxfp8_down_l2_sm120<V, false><<<g_dn, 256, 0, s>>>(                                                  \
          tiles, n_tiles, order, wts, h_codes, h_scales, 2 * slab_gu, down_row, H, ff, k_keep, yfx, d_flags);       \
    }                                                                                                               \
    break;
      XBW_UDN(vx::kern::T_VTQ_T2)
      XBW_UDN(vx::kern::T_VTQ_T2P5)
      XBW_UDN(vx::kern::T_VTQ_T3)
      XBW_UDN(vx::kern::T_VTQ_T3P5)
      XBW_UDN(vx::kern::T_VTQ_T4)
      XBW_UDN(vx::kern::T_VTQ_T5)
#undef XBW_UDN
      default: return false;
    }
  }
  return true;
}

bool bw_try_launch_pf_kcheck_t64(uint32_t type, const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc) {
  if (!is_blackwell_sm12x(cc)) return false;
  const bool hilo = (a.hilo != 0) && (a.xl != nullptr);
  if (type == vx::kern::T_GGML_NVFP4 || type == vx::kern::T_MXFP4 || type == vx::kern::T_NVFP4) {
    return bw_try_launch_pf_ggml(static_cast<int>(type), hilo, false, a, grid, s, cc, true);
  }
  if (vx::quant::vtq::is_vtq(static_cast<int>(type))) {
    return bw_try_launch_pf_vtq(static_cast<int>(type), hilo, a, grid, s, cc, true);
  }
  return false;
}

bool bw_try_launch_hc3_fp4_decode(
    int gu_type, int down_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, int64_t down_row,
    float* hbuf, float* dbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit,
    void* scratch_x_rot, void* scratch_h_rot) {
  if (!is_blackwell_sm12x(cc) || bw_env_int("VX_BW_FP4_HC3", 1) == 0) return false;
  if (!bw_hc3_is_native_type(gu_type) || !bw_hc3_is_native_type(down_type)) return false;
  if (cells <= 0 || d.H <= 0 || d.ff <= 0) return false;

  // Fast path: both FP4
  const bool gu_vtq = vx::quant::vtq::is_vtq(gu_type);
  const bool dn_vtq = vx::quant::vtq::is_vtq(down_type);
  if (!gu_vtq && !dn_vtq) {
    return try_launch_bw_hc3_fp4_decode(gu_type, down_type, G, x, d, slab, down_row, hbuf, dbuf, cells, s, cc, swiglu_limit);
  }
  // Alignment validation before launching either half so we never leave partial execution.
  if (gu_vtq ? ((d.H & 127) != 0) : ((d.H & 63) != 0 || (d.ff & 63) != 0)) return false;
  if (dn_vtq ? ((d.ff & 127) != 0) : ((d.H & 63) != 0 || (d.ff & 63) != 0)) return false;

  // Dispatch Gate+Up+SwiGLU (VTQ or FP4)
  if (!bw_try_launch_hc3_fp4_gu(gu_type, G, x, d, slab, hbuf, cells, s, cc, swiglu_limit, scratch_x_rot)) return false;

  // Dispatch Down (VTQ or FP4)
  if (dn_vtq) {
    return try_launch_bw_hc3_vtq_down(down_type, G, hbuf, d, slab, down_row, dbuf, cells, s, cc, scratch_h_rot);
  }
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_dn(static_cast<unsigned>((d.H + 31) / 32), gy);
  if (down_type == vx::kern::T_GGML_NVFP4) {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::GgmlNvfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
    return true;
  }
  if (down_type == vx::kern::T_MXFP4) {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::GgmlMxfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
    return true;
  }
  if (down_type == vx::kern::T_NVFP4) {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::VxNvfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst, hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
    return true;
  }
  return false;
}

bool bw_try_launch_hc3_fp4_gu(
    int gu_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, float* hbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit,
    void* scratch_x_rot) {
  if (!is_blackwell_sm12x(cc) || bw_env_int("VX_BW_FP4_HC3", 1) == 0) return false;
  if (vx::quant::vtq::is_vtq(gu_type)) {
    return try_launch_bw_hc3_vtq_gu(gu_type, G, x, d, slab, hbuf, cells, s, cc, swiglu_limit, scratch_x_rot);
  }
  if (d.H <= 0 || (d.H & 63) != 0 || d.ff <= 0 || (d.ff & 63) != 0 || cells <= 0) return false;
  const int64_t gu_rb = slab / d.ff;
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_gu(static_cast<unsigned>((d.ff + 7) / 8), gy);
  const bool use_smem_x = (d.H <= 4096) && ((d.H & 3) == 0);
  const size_t gu_smem = use_smem_x ? (4ull * static_cast<size_t>(d.H) * sizeof(__half)) : 0ull;
  auto launch_gu = [&]<Fp4WeightLayout WL>() {
    if (use_smem_x) {
      k_bw_fp4_hc3_gu_swiglu_sm120<WL, true><<<g_gu, 256, gu_smem, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst,
          x, slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
    } else {
      k_bw_fp4_hc3_gu_swiglu_sm120<WL, false><<<g_gu, 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst,
          x, slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
    }
  };
  if (gu_type == vx::kern::T_GGML_NVFP4) {
    launch_gu.template operator()<Fp4WeightLayout::GgmlNvfp4>();
    return true;
  }
  if (gu_type == vx::kern::T_MXFP4) {
    launch_gu.template operator()<Fp4WeightLayout::GgmlMxfp4>();
    return true;
  }
  if (gu_type == vx::kern::T_NVFP4) {
    launch_gu.template operator()<Fp4WeightLayout::VxNvfp4>();
    return true;
  }
  return false;
}

}  // namespace vx::arch::blackwell
