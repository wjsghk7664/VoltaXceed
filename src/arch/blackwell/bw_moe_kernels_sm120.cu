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
    cudaStream_t s, int cc, float swiglu_limit) {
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
  if (!bw_try_launch_hc3_fp4_gu(gu_type, G, x, d, slab, hbuf, cells, s, cc, swiglu_limit)) return false;

  // Dispatch Down (VTQ or FP4)
  if (dn_vtq) {
    return try_launch_bw_hc3_vtq_down(down_type, G, hbuf, d, slab, down_row, dbuf, cells, s, cc);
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
    cudaStream_t s, int cc, float swiglu_limit) {
  if (!is_blackwell_sm12x(cc) || bw_env_int("VX_BW_FP4_HC3", 1) == 0) return false;
  if (vx::quant::vtq::is_vtq(gu_type)) {
    return try_launch_bw_hc3_vtq_gu(gu_type, G, x, d, slab, hbuf, cells, s, cc, swiglu_limit);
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
