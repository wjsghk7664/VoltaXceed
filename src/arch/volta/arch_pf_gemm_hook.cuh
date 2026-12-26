#pragma once
// VoltaXceed sm_70 specialized MoE prefill Tensor-Core kernels (T64 shared-unpack + dynamic-NB).
// Included inside src/gpu/engine_pf_gemm.cu between namespace vx::gpu helpers and pf_launch_h.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include "kern/fitq_smem_dec.cuh"
#include "kern/fitq_sp.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::gpu {
bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
}  // namespace vx::gpu

namespace vx::arch::volta_pf {
using namespace vx::kern;

namespace volta_pf_detail {
inline int pf_env_int(const char* name, int def_val) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : def_val;
}
// =================================================================================================
// Single-Kernel Compile-Time NB-Specialized Volta TC MoE Kernels (NB = 1, 2, 3, 4)
// Branches ONCE outside the K-loop on uniform n_nb = (ntok + 7) >> 3 -> zero runtime branch inside
// MMA loop, zero inter-bucket GPU drains, 4x/2x less MMA + xh load work on tail tiles!
// =================================================================================================
template <int NT, bool HILO, int NB>
__device__ __forceinline__ void pf_nl3_moe_run_nb(
    const PfGemmArgs& a, const uint8_t* mat, int wr0, int ntok,
    const int (&s_x)[kPfTok], const int (&s_o)[kPfTok],
    const float (&s_w)[kPfTok], const float (&s_s)[kPfTok]) {
  constexpr int NSEG = PfNl3<NT>::NSEG, STEPS = 4 / NSEG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32;
  const int rd = rv ? rowA : 0;
#pragma unroll 1
  for (int g = 0; g < G; ++g) {
    uint32_t c[16];
    float sc[NSEG];
    pf_codes_nl3<NT>(mat, rd, g, c, sc);
#pragma unroll
    for (int hh = 0; hh < NSEG; ++hh) {
      const float sv = rv ? sc[hh] : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
      PfAcc sub_acc[NB];
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
      if constexpr (STEPS >= 2) {
#pragma unroll
        for (int st4 = 0; st4 < STEPS / 2; ++st4) {
          const int k0 = 8 * (STEPS * hh + 2 * st4);
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g;
            const uint4 xh0 = __ldg(xgh + k0);
            const uint4 xh1 = __ldg(xgh + k0 + 8);
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g;
              const uint4 xl0 = __ldg(xgl + k0);
              const uint4 xl1 = __ldg(xgl + k0 + 8);
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
            }
          }
        }
      } else {
        const int k0 = 8 * hh;
        PfA8 a8;
        pf_prep_a8(a8, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const uint4* xgh = xh4[nb] + 32 * g;
          const uint4 xh = __ldg(xgh + k0);
          pf_mma2_acc(sub_acc[nb], a8, xh);
          if constexpr (HILO) {
            const uint4* xgl = xl4[nb] + 32 * g;
            const uint4 xl = __ldg(xgl + k0);
            pf_mma2_acc(sub_acc[nb], a8, xl);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
      }
    }
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = __fdiv_rn(acc[nb][i], 127.f) * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int NT, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_nl3_moe_nb_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  const int tid = threadIdx.x, warp = tid >> 5;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const uint8_t* mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < kPfTok) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;
  const int n_nb = (ntok + 7) >> 3;
  if (n_nb == 1) pf_nl3_moe_run_nb<NT, HILO, 1>(a, mat, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 2) pf_nl3_moe_run_nb<NT, HILO, 2>(a, mat, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 3) pf_nl3_moe_run_nb<NT, HILO, 3>(a, mat, wr0, ntok, s_x, s_o, s_w, s_s);
  else pf_nl3_moe_run_nb<NT, HILO, 4>(a, mat, wr0, ntok, s_x, s_o, s_w, s_s);
}

template <int T, bool HILO, int NB>
__device__ __forceinline__ void pf_ggml_moe_run_nb(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* sw, const PfTab& tb, int wr0, int ntok,
    const int (&s_x)[kPfTok], const int (&s_o)[kPfTok],
    const float (&s_w)[kPfTok], const float (&s_s)[kPfTok]) {
  using ST = PfStage<T>;
  constexpr bool S16 = PfFmt<T>::split16;
  constexpr int CG = ST::CG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int my = 8 * q + j;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32, NC = (G + CG - 1) / CG;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0) * a.row_bytes;
  const int nrows = min(32, a.M - wr0);
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);

  for (int ch = 0; ch < NC; ++ch) {
    const int gn = min(CG, G - ch * CG);
    const int cb = gn * 32 / Fmt<T>::BE * Fmt<T>::BB;
    __syncwarp();
    const uint8_t* src0 = wrow0 + static_cast<int64_t>(ch) * ST::CB;
    constexpr int NI = (ST::NW0 + 31) / 32;
    constexpr int RB = kPfStageRows;
#pragma unroll 1
    for (int r0 = 0; r0 < 32; r0 += RB) {
      uint32_t v[RB][NI];
#pragma unroll
      for (int rr = 0; rr < RB; ++rr) {
        const uint8_t* src = src0 + static_cast<int64_t>(r0 + rr) * a.row_bytes;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
        const int nw = r0 + rr < nrows ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2 : 0;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          const int wd = lane + 32 * i;
          v[rr][i] = wd < nw && wd < ST::NW0 ? __ldg(s4 + wd) : 0u;
        }
      }
#pragma unroll
      for (int rr = 0; rr < RB; ++rr)
#pragma unroll
        for (int i = 0; i < NI; ++i)
          if (lane + 32 * i < ST::NW0) sw[(r0 + rr) * ST::NWS + lane + 32 * i] = v[rr][i];
    }
    __syncwarp();
    const uint8_t* mine0 = reinterpret_cast<const uint8_t*>(sw + my * ST::NWS) +
                           ((my_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3);
#pragma unroll 1
    for (int gi = 0; gi < gn; ++gi) {
      const int g = ch * CG + gi;
      uint32_t c[16];
      float s0 = 0.f, s1 = 0.f, mm = 0.f, mm1 = 0.f;
      pf_codes<T, PfMemS>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32, c, s0, s1, mm, mm1, tb);
      if (!rv) s0 = s1 = mm = mm1 = 0.f;
      const float s0a = __shfl_sync(0xffffffffu, s0, srcA), s0b = __shfl_sync(0xffffffffu, s0, srcB);
      const float s1a = S16 ? __shfl_sync(0xffffffffu, s1, srcA) : s0a;
      const float s1b = S16 ? __shfl_sync(0xffffffffu, s1, srcB) : s0b;
#pragma unroll
      for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
        PfAcc sub_acc[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
#pragma unroll
        for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {
          const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g;
            const uint4 xh0 = __ldg(xgh + k0);
            const uint4 xh1 = __ldg(xgh + k0 + 8);
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g;
              const uint4 xl0 = __ldg(xgl + k0);
              const uint4 xl1 = __ldg(xgl + k0 + 8);
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
            }
          }
        }
        const float fa = hh ? s1a : s0a, fb = hh ? s1b : s0b;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub[8];
          pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
    }
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int T, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_moe_nb_kernel(const PfGemmArgs a) {
  static_assert(!PfFmt<T>::has_min && !PfFmt<T>::has_min16, "NB MoE kernel requires no K-quant min");
  using ST = PfStage<T>;
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_w[kPfTok], s_s[kPfTok];
  const int tid = threadIdx.x, warp = tid >> 5;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < kPfTok) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  PfTab tb;
  {
    uint8_t* tab = reinterpret_cast<uint8_t*>(pf_wsm + kPfWarps * 32 * ST::NWS);
    if constexpr (T == T_IQ2_S) {
      for (int i = tid; i < 1024; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2s_grid[i];
      tb.iq2s = reinterpret_cast<const uint64_t*>(tab);
    } else if constexpr (T == T_IQ2_XS) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xs_grid[i];
      if (tid < 128) tab[4096 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 4096;
    } else if constexpr (T == T_IQ2_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xxs_grid[i];
      if (tid < 128) tab[2048 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xxs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 2048;
    } else if constexpr (T == T_IQ3_S) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3s_grid[i];
      tb.iq3s = reinterpret_cast<const uint32_t*>(tab);
    } else if constexpr (T == T_IQ3_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3xxs_grid[i];
      if (tid < 128) tab[1024 + tid] = d_ksigns_iq2xs[tid];
      tb.iq3xxs = reinterpret_cast<const uint32_t*>(tab);
      tb.ksigns = tab + 1024;
    } else if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        tb.kv4[i] = static_cast<uint8_t>(d_kvalues_iq4nl[4 * i]) |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 1])) << 8 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 2])) << 16 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 3])) << 24;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;
  uint32_t* sw = pf_wsm + warp * 32 * ST::NWS;
  const int n_nb = (ntok + 7) >> 3;
  if (n_nb == 1) pf_ggml_moe_run_nb<T, HILO, 1>(a, wbase, sw, tb, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 2) pf_ggml_moe_run_nb<T, HILO, 2>(a, wbase, sw, tb, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 3) pf_ggml_moe_run_nb<T, HILO, 3>(a, wbase, sw, tb, wr0, ntok, s_x, s_o, s_w, s_s);
  else pf_ggml_moe_run_nb<T, HILO, 4>(a, wbase, sw, tb, wr0, ntok, s_x, s_o, s_w, s_s);
}

// =================================================================================================
// 64x64 Shared-Unpack + Split-K=2 Volta TC MoE Kernels (T64)
// 4 warps = 2 row-groups (rg=0,1 -> 64 rows) x 2 sub-warps (subw=0,1):
//   - ntok in 33..64: subw=0 unpacks even g, subw=1 unpacks odd g, exchange via 8 KB bank-free SMEM
//     -> cuts weight loads and dequant ALU in HALF across both token halves!
//   - ntok in 1..32: Split-K=2 across subw=0 (even g) & subw=1 (odd g) with NB=1..4 -> 100% warp util!
// =================================================================================================
template <int NT, bool HILO, int NB>
__device__ __forceinline__ void pf_nl3_t64_run_sk2(
    const PfGemmArgs& a, const uint8_t* mat, int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64],
    float* sm_red) {
  constexpr int NSEG = PfNl3<NT>::NSEG, STEPS = 4 / NSEG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32;
  const int rd = rv ? rowA : 0;
#pragma unroll 1
  for (int g = subw; g < G; g += 2) {
    uint32_t c[16];
    float sc[NSEG];
    pf_codes_nl3<NT>(mat, rd, g, c, sc);
#pragma unroll
    for (int hh = 0; hh < NSEG; ++hh) {
      const float sv = rv ? sc[hh] : 0.f;
      const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
      PfAcc sub_acc[NB];
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
      if constexpr (STEPS >= 2) {
#pragma unroll
        for (int st4 = 0; st4 < STEPS / 2; ++st4) {
          const int k0 = 8 * (STEPS * hh + 2 * st4);
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g;
            const uint4 xh0 = __ldg(xgh + k0), xh1 = __ldg(xgh + k0 + 8);
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g;
              const uint4 xl0 = __ldg(xgl + k0), xl1 = __ldg(xgl + k0 + 8);
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
            }
          }
        }
      } else {
        const int k0 = 8 * hh;
        PfA8 a8;
        pf_prep_a8(a8, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const uint4* xgh = xh4[nb] + 32 * g;
          const uint4 xh = __ldg(xgh + k0);
          pf_mma2_acc(sub_acc[nb], a8, xh);
          if constexpr (HILO) {
            const uint4* xgl = xl4[nb] + 32 * g;
            const uint4 xl = __ldg(xgl + k0);
            pf_mma2_acc(sub_acc[nb], a8, xl);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float sub[8];
        pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
      }
    }
  }

  if (subw == 1) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane] = acc[nb][i];
  }
  __syncthreads();
  if (subw == 0) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum = acc[nb][i] + sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane];
        const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
        const int row = row0 + ((i & 2) ? rDb : rDa);
        if (slot >= ntok || row >= a.M) continue;
        const float v = __fdiv_rn(sum, 127.f) * s_s[slot];
        const int orow = s_o[slot];
        if (a.mode == PF_OUT_STORE) {
          a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
        } else {
          const float t = v * s_w[slot];
          if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
          const long long f = __float2ll_rn(t * 68719476736.f);
          atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
        }
      }
  }
}

template <int NT, bool HILO, int NB>
__device__ __forceinline__ void pf_nl3_t64_run_shared(
    const PfGemmArgs& a, const uint8_t* mat, int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64],
    uint32_t (&sm_c)[2][2][16][32], float (&sm_sc)[2][2][PfNl3<NT>::NSEG][32]) {
  constexpr int NSEG = PfNl3<NT>::NSEG, STEPS = 4 / NSEG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int t_base = subw * (NB * 8);

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32;
  const int rd = rv ? rowA : 0;
  const int peer = 1 - subw;
#pragma unroll 1
  for (int g = 0; g < G; g += 2) {
    if (g + 1 < G) {
      const int g_own = g + subw;
      uint32_t c[16];
      float sc[NSEG];
      pf_codes_nl3<NT>(mat, rd, g_own, c, sc);
#pragma unroll
      for (int k = 0; k < 16; ++k) sm_c[rg][subw][k][lane] = c[k];
#pragma unroll
      for (int hh = 0; hh < NSEG; ++hh) sm_sc[rg][subw][hh][lane] = rv ? sc[hh] : 0.f;
      // MMA on own unpacked group (from registers)
#pragma unroll
      for (int hh = 0; hh < NSEG; ++hh) {
        const float sv = rv ? sc[hh] : 0.f;
        const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
        PfAcc sub_acc[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
        if constexpr (STEPS >= 2) {
#pragma unroll
          for (int st4 = 0; st4 < STEPS / 2; ++st4) {
            const int k0 = 8 * (STEPS * hh + 2 * st4);
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
            pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g_own;
              const uint4 xh0 = __ldg(xgh + k0), xh1 = __ldg(xgh + k0 + 8);
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g_own;
                const uint4 xl0 = __ldg(xgl + k0), xl1 = __ldg(xgl + k0 + 8);
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
              }
            }
          }
        } else {
          const int k0 = 8 * hh;
          PfA8 a8;
          pf_prep_a8(a8, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g_own;
            const uint4 xh = __ldg(xgh + k0);
            pf_mma2_acc(sub_acc[nb], a8, xh);
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g_own;
              const uint4 xl = __ldg(xgl + k0);
              pf_mma2_acc(sub_acc[nb], a8, xl);
            }
          }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub[8];
          pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
      __syncthreads();
      // MMA on peer's unpacked group (read directly from bank-free SMEM)
      const int g_peer = g + peer;
#pragma unroll
      for (int hh = 0; hh < NSEG; ++hh) {
        const float sv = sm_sc[rg][peer][hh][lane];
        const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
        PfAcc sub_acc[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
        if constexpr (STEPS >= 2) {
#pragma unroll
          for (int st4 = 0; st4 < STEPS / 2; ++st4) {
            const int k0 = 8 * (STEPS * hh + 2 * st4);
            const int c0 = k0 / 2;
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, sm_c[rg][peer][c0][lane], sm_c[rg][peer][c0 + 1][lane],
                       sm_c[rg][peer][c0 + 2][lane], sm_c[rg][peer][c0 + 3][lane]);
            pf_prep_a8(a8_1, sm_c[rg][peer][c0 + 4][lane], sm_c[rg][peer][c0 + 5][lane],
                       sm_c[rg][peer][c0 + 6][lane], sm_c[rg][peer][c0 + 7][lane]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g_peer;
              const uint4 xh0 = __ldg(xgh + k0), xh1 = __ldg(xgh + k0 + 8);
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g_peer;
                const uint4 xl0 = __ldg(xgl + k0), xl1 = __ldg(xgl + k0 + 8);
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xl0, xl1);
              }
            }
          }
        } else {
          const int k0 = 8 * hh, c0 = k0 / 2;
          PfA8 a8;
          pf_prep_a8(a8, sm_c[rg][peer][c0][lane], sm_c[rg][peer][c0 + 1][lane],
                     sm_c[rg][peer][c0 + 2][lane], sm_c[rg][peer][c0 + 3][lane]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g_peer;
            const uint4 xh = __ldg(xgh + k0);
            pf_mma2_acc(sub_acc[nb], a8, xh);
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g_peer;
              const uint4 xl = __ldg(xgl + k0);
              pf_mma2_acc(sub_acc[nb], a8, xl);
            }
          }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub[8];
          pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
      if (g + 2 < G) __syncthreads();
    } else {
      uint32_t c[16];
      float sc[NSEG];
      pf_codes_nl3<NT>(mat, rd, g, c, sc);
#pragma unroll
      for (int hh = 0; hh < NSEG; ++hh) {
        const float sv = rv ? sc[hh] : 0.f;
        const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);
        PfAcc sub_acc[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
        if constexpr (STEPS >= 2) {
#pragma unroll
          for (int st4 = 0; st4 < STEPS / 2; ++st4) {
            const int k0 = 8 * (STEPS * hh + 2 * st4);
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
            pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g;
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgh + k0), __ldg(xgh + k0 + 8));
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g;
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgl + k0), __ldg(xgl + k0 + 8));
              }
            }
          }
        } else {
          const int k0 = 8 * hh;
          PfA8 a8;
          pf_prep_a8(a8, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g;
            pf_mma2_acc(sub_acc[nb], a8, __ldg(xgh + k0));
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g;
              pf_mma2_acc(sub_acc[nb], a8, __ldg(xgl + k0));
            }
          }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub[8];
          pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
    }
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = __fdiv_rn(acc[nb][i], 127.f) * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int NT, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_nl3_t64_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  __shared__ uint32_t sm_c[2][2][16][32];
  __shared__ float sm_sc[2][2][PfNl3<NT>::NSEG][32];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 1, subw = warp & 1;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const uint8_t* mat = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  const int n_nb = (ntok + 7) >> 3;
  float* sm_red = reinterpret_cast<float*>(sm_c);
  if (n_nb == 1) pf_nl3_t64_run_sk2<NT, HILO, 1>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 2) pf_nl3_t64_run_sk2<NT, HILO, 2>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 3) pf_nl3_t64_run_sk2<NT, HILO, 3>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 4) pf_nl3_t64_run_sk2<NT, HILO, 4>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb <= 6) pf_nl3_t64_run_shared<NT, HILO, 3>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_c, sm_sc);
  else pf_nl3_t64_run_shared<NT, HILO, 4>(a, mat, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_c, sm_sc);
}

template <int T, bool L4 = false>
__device__ __forceinline__ void pf_ggml_t64_stage_pair(
    const uint8_t* wrow0, int ch, int64_t row_bytes, int nrows, int cb, int subw, int lane, uint32_t* sw) {
  using ST = PfStage<T>;
  const int r_start = subw * 16;
  if constexpr (L4) {
    const int li = lane >> 3, lu = lane & 7, lt = ((ch & 1) << 3) | lu, lj = ((ch >> 1) * 3) % 5;
#pragma unroll
    for (int r0 = r_start; r0 < r_start + 16; r0 += 4) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(sw + (r0 + li) * ST::NWS);
      if (r0 + li < nrows) {
        const uint8_t* gb = wrow0 + static_cast<int64_t>(r0) * row_bytes;
        lane::stage_l4_group_smem<T>(gb, li, lu, lt, lj, dst);
      } else {
        if (lu == 0) *reinterpret_cast<uint16_t*>(dst) = 0;
      }
    }
    return;
  }
  const uint8_t* src0 = wrow0 + static_cast<int64_t>(ch) * ST::CB;
  constexpr int NI = (ST::NW0 + 31) / 32;
  constexpr int RB = kPfStageRows;
#pragma unroll 1
  for (int r0 = r_start; r0 < r_start + 16; r0 += RB) {
    uint32_t v[RB][NI];
#pragma unroll
    for (int rr = 0; rr < RB; ++rr) {
      const uint8_t* src = src0 + static_cast<int64_t>(r0 + rr) * row_bytes;
      const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
      const int nw = (r0 + rr < nrows) ? (static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2 : 0;
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const int wd = lane + 32 * i;
        v[rr][i] = (wd < nw && wd < ST::NW0) ? __ldg(s4 + wd) : 0u;
      }
    }
#pragma unroll
    for (int rr = 0; rr < RB; ++rr)
#pragma unroll
      for (int i = 0; i < NI; ++i)
        if (lane + 32 * i < ST::NW0) sw[(r0 + rr) * ST::NWS + lane + 32 * i] = v[rr][i];
  }
}

template <int T, bool HILO, int NB, bool L4 = false>
__device__ __forceinline__ void pf_ggml_t64_run_sk2(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* sw, const PfTab& tb,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64],
    float* sm_red) {
  using ST = PfStage<T>;
  constexpr bool S16 = PfFmt<T>::split16;
  constexpr int CG = ST::CG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int my = 8 * q + j;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32, NC = (G + CG - 1) / CG;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  const int nrows = wr0 < a.M ? min(32, a.M - wr0) : 0;
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);

  for (int ch = 0; ch < NC; ++ch) {
    const int gn = min(CG, G - ch * CG);
    const int cb = gn * 32 / Fmt<T>::BE * Fmt<T>::BB;
    pf_ggml_t64_stage_pair<T, L4>(wrow0, ch, a.row_bytes, nrows, cb, subw, lane, sw);
    __syncthreads();
    const uint8_t* mine0 = reinterpret_cast<const uint8_t*>(sw + my * ST::NWS) +
                           (L4 ? size_t(0) : ((my_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3));
#pragma unroll 1
    for (int gi = subw; gi < gn; gi += 2) {
      const int g = ch * CG + gi;
      uint32_t c[16];
      float s0 = 0.f, s1 = 0.f, mm = 0.f, mm1 = 0.f;
      pf_codes<T, PfMemS>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32, c, s0, s1, mm, mm1, tb);
      if (!rv) s0 = s1 = mm = mm1 = 0.f;
      const float s0a = __shfl_sync(0xffffffffu, s0, srcA), s0b = __shfl_sync(0xffffffffu, s0, srcB);
      const float s1a = S16 ? __shfl_sync(0xffffffffu, s1, srcA) : s0a;
      const float s1b = S16 ? __shfl_sync(0xffffffffu, s1, srcB) : s0b;
#pragma unroll
      for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
        PfAcc sub_acc[NB];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
#pragma unroll
        for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {
          const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;
          PfA8 a8_0, a8_1;
          pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
          pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xgh = xh4[nb] + 32 * g;
            pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgh + k0), __ldg(xgh + k0 + 8));
            if constexpr (HILO) {
              const uint4* xgl = xl4[nb] + 32 * g;
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgl + k0), __ldg(xgl + k0 + 8));
            }
          }
        }
        const float fa = hh ? s1a : s0a, fb = hh ? s1b : s0b;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub[8];
          pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
        }
      }
    }
    if (ch + 1 < NC) __syncthreads();
  }

  if (subw == 1) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane] = acc[nb][i];
  }
  __syncthreads();
  if (subw == 0) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum = acc[nb][i] + sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane];
        const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
        const int row = row0 + ((i & 2) ? rDb : rDa);
        if (slot >= ntok || row >= a.M) continue;
        const float v = sum * s_s[slot];
        const int orow = s_o[slot];
        if (a.mode == PF_OUT_STORE) {
          a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
        } else {
          const float t = v * s_w[slot];
          if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
          const long long f = __float2ll_rn(t * 68719476736.f);
          atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
        }
      }
  }
}

template <int T, bool HILO, int NB, bool L4 = false>
__device__ __forceinline__ void pf_ggml_t64_run_shared(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* sw, const PfTab& tb,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64],
    uint32_t (&sm_c)[2][2][16][32], float (&sm_sc)[2][2][PfFmt<T>::split16 ? 2 : 1][32]) {
  using ST = PfStage<T>;
  constexpr bool S16 = PfFmt<T>::split16;
  constexpr int CG = ST::CG;
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int my = 8 * q + j;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int t_base = subw * (NB * 8);

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int G = a.K / 32, NC = (G + CG - 1) / CG;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  const int nrows = wr0 < a.M ? min(32, a.M - wr0) : 0;
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);
  const int peer = 1 - subw;

  for (int ch = 0; ch < NC; ++ch) {
    const int gn = min(CG, G - ch * CG);
    const int cb = gn * 32 / Fmt<T>::BE * Fmt<T>::BB;
    pf_ggml_t64_stage_pair<T, L4>(wrow0, ch, a.row_bytes, nrows, cb, subw, lane, sw);
    __syncthreads();
    const uint8_t* mine0 = reinterpret_cast<const uint8_t*>(sw + my * ST::NWS) +
                           (L4 ? size_t(0) : ((my_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3));
#pragma unroll 1
    for (int gi = 0; gi < gn; gi += 2) {
      if (gi + 1 < gn) {
        const int gi_own = gi + subw;
        const int g_own = ch * CG + gi_own;
        uint32_t c[16];
        float s0 = 0.f, s1 = 0.f, mm = 0.f, mm1 = 0.f;
        pf_codes<T, PfMemS>(mine0 + (gi_own * 32 / Fmt<T>::BE) * Fmt<T>::BB,
                            (gi_own * 32 % Fmt<T>::BE) / 32, c, s0, s1, mm, mm1, tb);
        if (!rv) s0 = s1 = mm = mm1 = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) sm_c[rg][subw][k][lane] = c[k];
        sm_sc[rg][subw][0][lane] = s0;
        if constexpr (S16) sm_sc[rg][subw][1][lane] = s1;
        // MMA on own unpacked group
        const float s0a = __shfl_sync(0xffffffffu, s0, srcA), s0b = __shfl_sync(0xffffffffu, s0, srcB);
        const float s1a = S16 ? __shfl_sync(0xffffffffu, s1, srcA) : s0a;
        const float s1b = S16 ? __shfl_sync(0xffffffffu, s1, srcB) : s0b;
#pragma unroll
        for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
          PfAcc sub_acc[NB];
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
#pragma unroll
          for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {
            const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
            pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g_own;
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgh + k0), __ldg(xgh + k0 + 8));
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g_own;
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgl + k0), __ldg(xgl + k0 + 8));
              }
            }
          }
          const float fa = hh ? s1a : s0a, fb = hh ? s1b : s0b;
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            float sub[8];
            pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
          }
        }
        __syncthreads();
        // MMA on peer's unpacked group
        const int g_peer = ch * CG + gi + peer;
        const float ps0 = sm_sc[rg][peer][0][lane];
        const float ps1 = S16 ? sm_sc[rg][peer][1][lane] : ps0;
        const float ps0a = __shfl_sync(0xffffffffu, ps0, srcA), ps0b = __shfl_sync(0xffffffffu, ps0, srcB);
        const float ps1a = S16 ? __shfl_sync(0xffffffffu, ps1, srcA) : ps0a;
        const float ps1b = S16 ? __shfl_sync(0xffffffffu, ps1, srcB) : ps0b;
#pragma unroll
        for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
          PfAcc sub_acc[NB];
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
#pragma unroll
          for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {
            const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;
            const int c0 = k0 / 2;
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, sm_c[rg][peer][c0][lane], sm_c[rg][peer][c0 + 1][lane],
                       sm_c[rg][peer][c0 + 2][lane], sm_c[rg][peer][c0 + 3][lane]);
            pf_prep_a8(a8_1, sm_c[rg][peer][c0 + 4][lane], sm_c[rg][peer][c0 + 5][lane],
                       sm_c[rg][peer][c0 + 6][lane], sm_c[rg][peer][c0 + 7][lane]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g_peer;
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgh + k0), __ldg(xgh + k0 + 8));
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g_peer;
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgl + k0), __ldg(xgl + k0 + 8));
              }
            }
          }
          const float fa = hh ? ps1a : ps0a, fb = hh ? ps1b : ps0b;
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            float sub[8];
            pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
          }
        }
        if (gi + 2 < gn || ch + 1 < NC) __syncthreads();
      } else {
        const int g = ch * CG + gi;
        uint32_t c[16];
        float s0 = 0.f, s1 = 0.f, mm = 0.f, mm1 = 0.f;
        pf_codes<T, PfMemS>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32, c, s0, s1, mm, mm1, tb);
        if (!rv) s0 = s1 = mm = mm1 = 0.f;
        const float s0a = __shfl_sync(0xffffffffu, s0, srcA), s0b = __shfl_sync(0xffffffffu, s0, srcB);
        const float s1a = S16 ? __shfl_sync(0xffffffffu, s1, srcA) : s0a;
        const float s1b = S16 ? __shfl_sync(0xffffffffu, s1, srcB) : s0b;
#pragma unroll
        for (int hh = 0; hh < (S16 ? 2 : 1); ++hh) {
          PfAcc sub_acc[NB];
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);
#pragma unroll
          for (int st4 = 0; st4 < (S16 ? 1 : 2); ++st4) {
            const int k0 = (S16 ? 16 * hh : 0) + 16 * st4;
            PfA8 a8_0, a8_1;
            pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
            pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              const uint4* xgh = xh4[nb] + 32 * g;
              pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgh + k0), __ldg(xgh + k0 + 8));
              if constexpr (HILO) {
                const uint4* xgl = xl4[nb] + 32 * g;
                pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xgl + k0), __ldg(xgl + k0 + 8));
              }
            }
          }
          const float fa = hh ? s1a : s0a, fb = hh ? s1b : s0b;
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            float sub[8];
            pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[nb][i]);
          }
        }
        if (ch + 1 < NC) __syncthreads();
      }
    }
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (fabsf(t) >= kPfFxLimit && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int T>
__host__ __device__ constexpr size_t pf_t64_tab_off_words() {
  return (static_cast<size_t>(2) * 32 * PfStage<T>::NWS + 3) & ~size_t(3);
}

template <int T>
__host__ __device__ constexpr size_t pf_t64_dyn_smem() {
  return pf_t64_tab_off_words<T>() * 4 + PfStage<T>::TAB;
}

template <int T, bool HILO, bool L4 = false>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_ggml_t64_kernel(const PfGemmArgs a) {
  static_assert(!PfFmt<T>::has_min && !PfFmt<T>::has_min16, "T64 MoE kernel requires no K-quant min");
  using ST = PfStage<T>;
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  __shared__ uint32_t sm_c[2][2][16][32];
  __shared__ float sm_sc[2][2][PfFmt<T>::split16 ? 2 : 1][32];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 1, subw = warp & 1;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  PfTab tb;
  {
    uint8_t* tab = reinterpret_cast<uint8_t*>(pf_wsm + pf_t64_tab_off_words<T>());
    if constexpr (T == T_IQ2_S) {
      for (int i = tid; i < 1024; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2s_grid[i];
      tb.iq2s = reinterpret_cast<const uint64_t*>(tab);
    } else if constexpr (T == T_IQ2_XS) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xs_grid[i];
      if (tid < 128) tab[4096 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 4096;
    } else if constexpr (T == T_IQ2_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xxs_grid[i];
      if (tid < 128) tab[2048 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xxs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 2048;
    } else if constexpr (T == T_IQ3_S) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3s_grid[i];
      tb.iq3s = reinterpret_cast<const uint32_t*>(tab);
    } else if constexpr (T == T_IQ3_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3xxs_grid[i];
      if (tid < 128) tab[1024 + tid] = d_ksigns_iq2xs[tid];
      tb.iq3xxs = reinterpret_cast<const uint32_t*>(tab);
      tb.ksigns = tab + 1024;
    } else if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        tb.kv4[i] = static_cast<uint8_t>(d_kvalues_iq4nl[4 * i]) |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 1])) << 8 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 2])) << 16 |
                    static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 3])) << 24;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  uint32_t* sw = pf_wsm + rg * 32 * ST::NWS;
  const int n_nb = (ntok + 7) >> 3;
  float* sm_red = reinterpret_cast<float*>(sm_c);
  if (n_nb == 1) pf_ggml_t64_run_sk2<T, HILO, 1, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 2) pf_ggml_t64_run_sk2<T, HILO, 2, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 3) pf_ggml_t64_run_sk2<T, HILO, 3, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb == 4) pf_ggml_t64_run_sk2<T, HILO, 4, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_red);
  else if (n_nb <= 6) pf_ggml_t64_run_shared<T, HILO, 3, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_c, sm_sc);
  else pf_ggml_t64_run_shared<T, HILO, 4, L4>(a, wbase, sw, tb, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s, sm_c, sm_sc);
}

// =================================================================================================
// 64x64 Coalesced-Stage + Split-K=2 Volta TC MoE Kernels for FITQ-128 (T2..T5, pre-rotated x)
// Eliminates per-CTA redundant block-128 FWHT (pre-rotated once in pf_fitq_gather_x / silu_mul_prep),
// stages 32 rows coalesced in double-buffered SMEM (<= 12 KB -> 3 CTAs/SM), and uses Split-K=2 for
// ntok <= 32 (zero inner __syncthreads) and shared HBM weight load across 64 tokens for ntok 33..64.
// =================================================================================================
template <int FTYPE>
__host__ __device__ constexpr int pf_fitq_sm_words() {
  return (((quant::fitq::Traits<FTYPE>::kBlockBytes + 6) >> 2) + 3) & ~3;
}

template <int FTYPE>
__host__ __device__ constexpr size_t pf_fitq_t64_dyn_smem() {
  const size_t sw_bytes = static_cast<size_t>(2) * 2 * 32 * pf_fitq_sm_words<FTYPE>() * sizeof(uint32_t);
  const size_t red_bytes = static_cast<size_t>(2) * 4 * 8 * 32 * sizeof(float);
  return sw_bytes > red_bytes ? sw_bytes : red_bytes;
}

template <int FTYPE>
__device__ __forceinline__ void pf_fitq_t64_stage_rows(
    const uint8_t* wrow0, int b, int64_t row_bytes, int nrows,
    int r_start, int r_end, int lane, uint32_t* sw) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = pf_fitq_sm_words<FTYPE>();
  static_assert(kSmWords <= 32, "FITQ block staging expects <= 32 words/row");
  const uint8_t* src0 = wrow0 + static_cast<int64_t>(b) * BB;
#pragma unroll 1
  for (int r0 = r_start; r0 < r_end; r0 += 4) {
    uint32_t v[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const uint8_t* src = src0 + static_cast<int64_t>(r0 + rr) * row_bytes;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
      const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
      const int nw = (r0 + rr < nrows) ? ((static_cast<int>(addr & 3) + BB + 3) >> 2) : 0;
      v[rr] = (lane < nw) ? __ldg(s4 + lane) : 0u;
    }
    if (lane < kSmWords) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) sw[(r0 + rr) * kSmWords + lane] = v[rr];
    }
  }
}

template <int FTYPE>
__device__ __forceinline__ void pf_fitq_t64_stage_rows_sp(
    const uint8_t* mat, int M, int B128, int wr0, int b, int nrows,
    int r_start, int r_end, int lane, uint32_t* sw) {
  constexpr int kSmWords = pf_fitq_sm_words<FTYPE>();
  static_assert(kSmWords <= 32, "FITQ block staging expects <= 32 words/row");
#pragma unroll 1
  for (int r0 = r_start; r0 < r_end; r0 += 4) {
    uint32_t v[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r_loc = r0 + rr;
      v[rr] = (r_loc < nrows) ? fitq_k::fitq_sp_fetch_odd_word<FTYPE>(mat, M, B128, wr0 + r_loc, b, lane) : 0u;
    }
    if (lane < kSmWords) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) sw[(r0 + rr) * kSmWords + lane] = v[rr];
    }
  }
}

template <int FTYPE, bool HILO, int NB>
__device__ __forceinline__ void pf_fitq_t64_run_sk2(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = pf_fitq_sm_words<FTYPE>();
  constexpr uint32_t kBiasH2 = (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int my = 8 * q + j;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int B128 = a.K >> 7;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  const int nrows = wr0 < a.M ? min(32, a.M - wr0) : 0;
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);
  uint32_t* sw_own = pf_wsm + (rg * 2 + subw) * 32 * kSmWords;

#pragma unroll 1
  for (int b = subw; b < B128; b += 2) {
    if (a.fitq_sp != 0) {
      pf_fitq_t64_stage_rows_sp<FTYPE>(wbase, a.M, B128, wr0 < a.M ? wr0 : 0, b, nrows, 0, 32, lane, sw_own);
    } else {
      pf_fitq_t64_stage_rows<FTYPE>(wrow0, b, a.row_bytes, nrows, 0, 32, lane, sw_own);
    }
    __syncwarp();
    const uint32_t* row_sm = sw_own + my * kSmWords;
    const bool odd = (a.fitq_sp != 0) ? true : (((my_src0 + static_cast<uintptr_t>(b) * BB) & 2u) != 0u);
    const float d = fitq_k::fitq_smem_d(row_sm, 0, odd);
    const float sv = rv ? (d * 16.0f) : 0.f;
    const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

    PfAcc sub_acc[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);

#pragma unroll
    for (int st4 = 0; st4 < 8; ++st4) {
      uint32_t q[4];
      fitq_k::decode_4steps_smem<FTYPE>(row_sm, 0, odd, st4, q);
      uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
      pf_bytes_h2(q[0], kBiasH2, c0, c1);
      pf_bytes_h2(q[1], kBiasH2, c2, c3);
      pf_bytes_h2(q[2], kBiasH2, c4, c5);
      pf_bytes_h2(q[3], kBiasH2, c6, c7);
      PfA8 a8_0, a8_1;
      pf_prep_a8(a8_0, c0, c1, c2, c3);
      pf_prep_a8(a8_1, c4, c5, c6, c7);
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const uint4* xbh = xh4[nb] + 128 * b;
        pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xbh + 16 * st4), __ldg(xbh + 16 * st4 + 8));
        if constexpr (HILO) {
          const uint4* xbl = xl4[nb] + 128 * b;
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xbl + 16 * st4), __ldg(xbl + 16 * st4 + 8));
        }
      }
    }

#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float sub[8];
      pf_mma_unpack(sub, sub_acc[nb]);
      float xs_v[4] = {0.f, 0.f, 0.f, 0.f};
      if constexpr (Tr::kCentreRem != 0.0f) {
        const int c_base = 8 * nb + (lane & 2);
        const int sl[4] = {c_base, c_base + 1, c_base + 4, c_base + 5};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int xr = sl[k] < ntok ? s_x[sl[k]] : -1;
          xs_v[k] = xr >= 0 ? __ldg(a.xsum + static_cast<int64_t>(xr) * B128 + b) : 0.f;
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s_val = sub[i];
        if constexpr (Tr::kCentreRem != 0.0f) {
          const int k = ((i >> 2) << 1) | (i & 1);
          s_val = fmaf(-Tr::kCentreRem, xs_v[k], s_val);
        }
        acc[nb][i] = fmaf((i & 2) ? fb : fa, s_val, acc[nb][i]);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  float* sm_red = reinterpret_cast<float*>(pf_wsm);
  if (subw == 1) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane] = acc[nb][i];
  }
  __syncthreads();
  if (subw == 0) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum = acc[nb][i] + sm_red[((rg * 4 + nb) * 8 + i) * 32 + lane];
        const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
        const int row = row0 + ((i & 2) ? rDb : rDa);
        if (slot >= ntok || row >= a.M) continue;
        const float v = sum * s_s[slot];
        const int orow = s_o[slot];
        if (a.mode == PF_OUT_STORE) {
          a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
        } else {
          const float t = v * s_w[slot];
          if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
          const long long f = __float2ll_rn(t * 68719476736.f);
          atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
        }
      }
  }
}

template <int FTYPE, bool HILO, int NB>
__device__ __forceinline__ void pf_fitq_t64_run_shared(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWords = pf_fitq_sm_words<FTYPE>();
  constexpr uint32_t kBiasH2 = (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int row0 = wr0 + 8 * q;
  const int my = 8 * q + j;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;
  const int t_base = subw * (NB * 8);

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[NB][8];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int B128 = a.K >> 7;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  const int nrows = wr0 < a.M ? min(32, a.M - wr0) : 0;
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(rv ? my : 0) * a.row_bytes);

#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    uint32_t* sw_cur = pf_wsm + (rg * 2 + (b & 1)) * 32 * kSmWords;
    if (a.fitq_sp != 0) {
      pf_fitq_t64_stage_rows_sp<FTYPE>(wbase, a.M, B128, wr0 < a.M ? wr0 : 0, b, nrows, subw * 16, subw * 16 + 16, lane, sw_cur);
    } else {
      pf_fitq_t64_stage_rows<FTYPE>(wrow0, b, a.row_bytes, nrows, subw * 16, subw * 16 + 16, lane, sw_cur);
    }
    __syncthreads();
    const uint32_t* row_sm = sw_cur + my * kSmWords;
    const bool odd = (a.fitq_sp != 0) ? true : (((my_src0 + static_cast<uintptr_t>(b) * BB) & 2u) != 0u);
    const float d = fitq_k::fitq_smem_d(row_sm, 0, odd);
    const float sv = rv ? (d * 16.0f) : 0.f;
    const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

    PfAcc sub_acc[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);

#pragma unroll
    for (int st4 = 0; st4 < 8; ++st4) {
      uint32_t q[4];
      fitq_k::decode_4steps_smem<FTYPE>(row_sm, 0, odd, st4, q);
      uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
      pf_bytes_h2(q[0], kBiasH2, c0, c1);
      pf_bytes_h2(q[1], kBiasH2, c2, c3);
      pf_bytes_h2(q[2], kBiasH2, c4, c5);
      pf_bytes_h2(q[3], kBiasH2, c6, c7);
      PfA8 a8_0, a8_1;
      pf_prep_a8(a8_0, c0, c1, c2, c3);
      pf_prep_a8(a8_1, c4, c5, c6, c7);
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const uint4* xbh = xh4[nb] + 128 * b;
        pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xbh + 16 * st4), __ldg(xbh + 16 * st4 + 8));
        if constexpr (HILO) {
          const uint4* xbl = xl4[nb] + 128 * b;
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, __ldg(xbl + 16 * st4), __ldg(xbl + 16 * st4 + 8));
        }
      }
    }

#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float sub[8];
      pf_mma_unpack(sub, sub_acc[nb]);
      float xs_v[4] = {0.f, 0.f, 0.f, 0.f};
      if constexpr (Tr::kCentreRem != 0.0f) {
        const int c_base = t_base + 8 * nb + (lane & 2);
        const int sl[4] = {c_base, c_base + 1, c_base + 4, c_base + 5};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int xr = sl[k] < ntok ? s_x[sl[k]] : -1;
          xs_v[k] = xr >= 0 ? __ldg(a.xsum + static_cast<int64_t>(xr) * B128 + b) : 0.f;
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s_val = sub[i];
        if constexpr (Tr::kCentreRem != 0.0f) {
          const int k = ((i >> 2) << 1) | (i & 1);
          s_val = fmaf(-Tr::kCentreRem, xs_v[k], s_val);
        }
        acc[nb][i] = fmaf((i & 2) ? fb : fa, s_val, acc[nb][i]);
      }
    }
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      if (a.mode == PF_OUT_STORE) {
        a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
      } else {
        const float t = v * s_w[slot];
        if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
        const long long f = __float2ll_rn(t * 68719476736.f);
        atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
      }
    }
}

template <int FTYPE, bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3)
pf_gemm_fitq_t64_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 1, subw = warp & 1;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  const int n_nb = (ntok + 7) >> 3;
  if (n_nb == 1) pf_fitq_t64_run_sk2<FTYPE, HILO, 1>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 2) pf_fitq_t64_run_sk2<FTYPE, HILO, 2>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 3) pf_fitq_t64_run_sk2<FTYPE, HILO, 3>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 4) pf_fitq_t64_run_sk2<FTYPE, HILO, 4>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb <= 6) pf_fitq_t64_run_shared<FTYPE, HILO, 3>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else pf_fitq_t64_run_shared<FTYPE, HILO, 4>(a, wbase, pf_wsm, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
}

// =================================================================================================
// 64x64 Zero-Weight-SMEM Direct-Quadpair + Canonical + Split-K=2 Volta TC MoE Kernels for VTQ 1.0 (T2..T5)
//   - Pre-rotated x (pf_vtq_gather_x_kernel / pf_vtq_silu_mul_prep_kernel), ZERO xsum residual loads!
//   - Supports BOTH pre-swizzled QP (IS_QP=true) AND canonical GGUF row-major (IS_QP=false) layouts.
//   - ntok <= 32: Split-K=2 across subw=0 (even b) & subw=1 (odd b) with NB=1..4 (0 inner __syncthreads!)
//   - ntok 33..64: subw=0 handles tokens 0..NB*8-1, subw=1 handles NB*8..2*NB*8-1 sharing L1-hot tiles (0 __syncthreads!)
// =================================================================================================
template <int VTYPE, bool IS_QP, bool STREAM_CS>
__device__ __forceinline__ void pf_vtq_load_decode_lane(
    const PfGemmArgs& a, const uint8_t* wbase, int r0_tile, int b, int B128,
    int lane, int q, int j, const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    float& d_row_j, uint32_t (&mw)[8]) {
  if constexpr (IS_QP) {
    constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
    const uint8_t* tile_ptr = wbase + static_cast<int64_t>((r0_tile >> 3) * B128 + b) * TB;
    quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, STREAM_CS>(tile_ptr, lane, sm_lut, d_row_j, mw);
  } else {
    constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
    const int row_j = r0_tile + j;
    const bool row_ok = (row_j < a.M);
    const uint8_t* blk = wbase + static_cast<int64_t>(row_ok ? row_j : (a.M - 1)) * a.row_bytes +
                         static_cast<int64_t>(b) * BB;
    d_row_j = row_ok ? quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk)) : 0.f;
    quant::vtq::decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
  }
}

template <int VTYPE, bool HILO, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_t64_run_sk2(
    const PfGemmArgs& a, const uint8_t* wbase, float* sm_red, const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const int q0_idx = (lane & 3) + 4 * (lane >> 4);  // 0..7 unique index among q==0 lanes

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int B128 = a.K >> 7;
  constexpr int kSgStep = HILO ? 1 : ((NB <= 2) ? 2 : 1);
  constexpr int kNumSg = 4 / kSgStep;
#pragma unroll 1
  for (int sg = 0; sg < kNumSg; ++sg) {
    float acc[kSgStep][NB][8];
#pragma unroll
    for (int s = 0; s < kSgStep; ++s)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s][nb][i] = 0.f;

#pragma unroll 1
    for (int b = subw; b < B128; b += 2) {
      const int c0_off = 16 * q, c2_off = 64 + 16 * q;
#pragma unroll
      for (int s = 0; s < kSgStep; ++s) {
        const int r0_tile = wr0 + (sg * kSgStep + s) * 8;
        if (r0_tile < a.M) {
          float d_row_j;
          uint32_t mw[8];
          pf_vtq_load_decode_lane<VTYPE, IS_QP, true>(a, wbase, r0_tile, b, B128, lane, q, j, sm_lut, d_row_j, mw);
          const float sv = d_row_j * 16.0f;
          const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

          PfAcc sub_acc[NB];
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);

          uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
          quant::vtq::bytes4_to_half2x2_0x6000(mw[0], a0, a1);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[1], a2, a3);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[2], a4, a5);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[3], a6, a7);
          PfA8 p0, p1;
          pf_prep_a8(p0, a0, a1, a2, a3);
          pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xbh = xh4[nb] + 128 * b;
            pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbh + c0_off), __ldg(xbh + c0_off + 8));
            if constexpr (HILO) {
              const uint4* xbl = xl4[nb] + 128 * b;
              pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbl + c0_off), __ldg(xbl + c0_off + 8));
            }
          }

          quant::vtq::bytes4_to_half2x2_0x6000(mw[4], a0, a1);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[5], a2, a3);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[6], a4, a5);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[7], a6, a7);
          pf_prep_a8(p0, a0, a1, a2, a3);
          pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xbh = xh4[nb] + 128 * b;
            pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbh + c2_off), __ldg(xbh + c2_off + 8));
            if constexpr (HILO) {
              const uint4* xbl = xl4[nb] + 128 * b;
              pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbl + c2_off), __ldg(xbl + c2_off + 8));
            }
          }

#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            float sub[8];
            pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[s][nb][i]);
          }
        }
      }
    }

#pragma unroll
    for (int s = 0; s < kSgStep; ++s) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[s][nb][i] += __shfl_xor_sync(0xffffffffu, acc[s][nb][i], 4);
          acc[s][nb][i] += __shfl_xor_sync(0xffffffffu, acc[s][nb][i], 8);
          if (subw == 1 && q == 0) {
            sm_red[(((rg * kSgStep + s) * 4 + nb) * 8 + i) * 8 + q0_idx] = acc[s][nb][i];
          }
        }
      }
    }
    __syncthreads();
    if (subw == 0 && q == 0) {
#pragma unroll
      for (int s = 0; s < kSgStep; ++s) {
        const int r0_tile = wr0 + (sg * kSgStep + s) * 8;
        if (r0_tile >= a.M) break;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float sum = acc[s][nb][i] + sm_red[(((rg * kSgStep + s) * 4 + nb) * 8 + i) * 8 + q0_idx];
            const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int row = r0_tile + ((i & 2) ? rDb : rDa);
            if (slot >= ntok || row >= a.M) continue;
            const float v = sum * s_s[slot];
            const int orow = s_o[slot];
            if (a.mode == PF_OUT_STORE) {
              a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
            } else {
              const float t = v * s_w[slot];
              if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
              const long long f = __float2ll_rn(t * 68719476736.f);
              atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
            }
          }
        }
      }
    }
    if (sg + 1 < kNumSg) __syncthreads();
  }
}

template <int VTYPE, bool HILO, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_t64_run_shared(
    const PfGemmArgs& a, const uint8_t* wbase, const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const int t_base = subw * (NB * 8);

  const uint4* xh4[NB];
  const uint4* xl4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int B128 = a.K >> 7;
  constexpr int kSgStep = HILO ? 1 : ((NB <= 2) ? 2 : 1);
  constexpr int kNumSg = 4 / kSgStep;
#pragma unroll 1
  for (int sg = 0; sg < kNumSg; ++sg) {
    float acc[kSgStep][NB][8];
#pragma unroll
    for (int s = 0; s < kSgStep; ++s)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[s][nb][i] = 0.f;

#pragma unroll 1
    for (int b = 0; b < B128; ++b) {
      const int c0_off = 16 * q, c2_off = 64 + 16 * q;
#pragma unroll
      for (int s = 0; s < kSgStep; ++s) {
        const int r0_tile = wr0 + (sg * kSgStep + s) * 8;
        if (r0_tile < a.M) {
          float d_row_j;
          uint32_t mw[8];
          pf_vtq_load_decode_lane<VTYPE, IS_QP, false>(a, wbase, r0_tile, b, B128, lane, q, j, sm_lut, d_row_j, mw);
          const float sv = d_row_j * 16.0f;
          const float fa = __shfl_sync(0xffffffffu, sv, srcA), fb = __shfl_sync(0xffffffffu, sv, srcB);

          PfAcc sub_acc[NB];
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) pf_acc_zero(sub_acc[nb]);

          uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
          quant::vtq::bytes4_to_half2x2_0x6000(mw[0], a0, a1);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[1], a2, a3);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[2], a4, a5);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[3], a6, a7);
          PfA8 p0, p1;
          pf_prep_a8(p0, a0, a1, a2, a3); pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xbh = xh4[nb] + 128 * b;
            pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbh + c0_off), __ldg(xbh + c0_off + 8));
            if constexpr (HILO) {
              const uint4* xbl = xl4[nb] + 128 * b;
              pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbl + c0_off), __ldg(xbl + c0_off + 8));
            }
          }
          quant::vtq::bytes4_to_half2x2_0x6000(mw[4], a0, a1);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[5], a2, a3);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[6], a4, a5);
          quant::vtq::bytes4_to_half2x2_0x6000(mw[7], a6, a7);
          pf_prep_a8(p0, a0, a1, a2, a3); pf_prep_a8(p1, a4, a5, a6, a7);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const uint4* xbh = xh4[nb] + 128 * b;
            pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbh + c2_off), __ldg(xbh + c2_off + 8));
            if constexpr (HILO) {
              const uint4* xbl = xl4[nb] + 128 * b;
              pf_mma4_acc(sub_acc[nb], p0, p1, __ldg(xbl + c2_off), __ldg(xbl + c2_off + 8));
            }
          }
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            float sub[8];
            pf_mma_unpack(sub, sub_acc[nb]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][nb][i] = fmaf((i & 2) ? fb : fa, sub[i], acc[s][nb][i]);
          }
        }
      }
    }

#pragma unroll
    for (int s = 0; s < kSgStep; ++s) {
      const int r0_tile = wr0 + (sg * kSgStep + s) * 8;
      if (r0_tile >= a.M) break;
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float sum = acc[s][nb][i];
          sum += __shfl_xor_sync(0xffffffffu, sum, 4);
          sum += __shfl_xor_sync(0xffffffffu, sum, 8);
          if (q == 0) {
            const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int row = r0_tile + ((i & 2) ? rDb : rDa);
            if (slot >= ntok || row >= a.M) continue;
            const float v = sum * s_s[slot];
            const int orow = s_o[slot];
            if (a.mode == PF_OUT_STORE) a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
            else {
              const float t = v * s_w[slot];
              if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
              atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(__float2ll_rn(t * 68719476736.f)));
            }
          }
        }
      }
    }
  }
}

template <int VTYPE, bool HILO, bool IS_QP>
__global__ void __launch_bounds__(kPfThreads, 3)
pf_gemm_vtq_t64_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  extern __shared__ __align__(16) float sm_red[];  // 8 KB dynamic SMEM (2 * 4 * 8 * 32 floats)
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 1, subw = warp & 1;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, kPfThreads);
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  const int n_nb = (ntok + 7) >> 3;
  if (n_nb == 1) pf_vtq_t64_run_sk2<VTYPE, HILO, 1, IS_QP>(a, wbase, sm_red, sm_lut, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 2) pf_vtq_t64_run_sk2<VTYPE, HILO, 2, IS_QP>(a, wbase, sm_red, sm_lut, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 3) pf_vtq_t64_run_sk2<VTYPE, HILO, 3, IS_QP>(a, wbase, sm_red, sm_lut, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb == 4) pf_vtq_t64_run_sk2<VTYPE, HILO, 4, IS_QP>(a, wbase, sm_red, sm_lut, rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else if (n_nb <= 6) pf_vtq_t64_run_shared<VTYPE, HILO, 3, IS_QP>(a, wbase, sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else pf_vtq_t64_run_shared<VTYPE, HILO, 4, IS_QP>(a, wbase, sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
}

// =================================================================================================
// 4-Way Weight-Sharing Volta HMMA.884 Direct-VTQ Prefill MoE Kernel (!HILO / --opt-in pf_hi):
//   - 256 threads = 2 row-groups x 4 sub-warps (64 output rows x up to 64 tokens per CTA).
//   - All 4 sub-warps decode 4 disjoint 8x128 QP weight tiles in parallel into bank-conflict-free
//     SMEM (VtqShA8, 20-23.5 KB total -> 2 CTAs/SM inside default 48 KB SMEM, 0 stack, 0 spills,
//     127 regs), then each sub-warp reuses every activation load across all 4 weight tiles in a
//     single K-pass (4x less VTQ decode ALU/SMEM, 4x less X reloads, ~1.59x faster end-to-end).
// =================================================================================================
struct alignas(16) VtqShA8 {
  uint32_t p[16][32];  // [reg][lane]: 100% zero bank conflicts
  float fa[32];
  float fb[32];
};

template <int VTYPE, bool IS_QP>
__device__ __forceinline__ void pf_vtq_decode_to_smem(
    const PfGemmArgs& a, const uint8_t* wbase, int r0_tile, int b, int B128,
    int lane, int q, int j, int srcA, int srcB,
    const quant::vtq::VtqSmemLut<VTYPE>& sm_lut, VtqShA8& out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 750)
  float d_row_j;
  uint32_t mw[8];
  pf_vtq_load_decode_lane<VTYPE, IS_QP, true>(a, wbase, r0_tile, b, B128, lane, q, j, sm_lut, d_row_j, mw);
  const float sv = d_row_j * 16.0f;
  out.fa[lane] = __shfl_sync(0xffffffffu, sv, srcA);
  out.fb[lane] = __shfl_sync(0xffffffffu, sv, srcB);

  uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
  PfA8 p0, p1;
  quant::vtq::bytes4_to_half2x2_0x6000(mw[0], a0, a1);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[1], a2, a3);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[2], a4, a5);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[3], a6, a7);
  pf_prep_a8(p0, a0, a1, a2, a3);
  pf_prep_a8(p1, a4, a5, a6, a7);
  out.p[0][lane] = p0.c0; out.p[1][lane] = p0.c1; out.p[2][lane] = p0.c2; out.p[3][lane] = p0.c3;
  out.p[4][lane] = p1.c0; out.p[5][lane] = p1.c1; out.p[6][lane] = p1.c2; out.p[7][lane] = p1.c3;

  quant::vtq::bytes4_to_half2x2_0x6000(mw[4], a0, a1);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[5], a2, a3);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[6], a4, a5);
  quant::vtq::bytes4_to_half2x2_0x6000(mw[7], a6, a7);
  pf_prep_a8(p0, a0, a1, a2, a3);
  pf_prep_a8(p1, a4, a5, a6, a7);
  out.p[8][lane]  = p0.c0; out.p[9][lane]  = p0.c1; out.p[10][lane] = p0.c2; out.p[11][lane] = p0.c3;
  out.p[12][lane] = p1.c0; out.p[13][lane] = p1.c1; out.p[14][lane] = p1.c2; out.p[15][lane] = p1.c3;
#else
  (void)a; (void)wbase; (void)r0_tile; (void)b; (void)B128; (void)lane; (void)q; (void)j; (void)srcA; (void)srcB; (void)sm_lut; (void)out;
#endif
}

__device__ __forceinline__ void pf_vtq_mma_from_smem(
    const VtqShA8& wa, int lane,
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3,
    float (&acc)[8]) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 750)
  PfAcc sa;
  pf_acc_zero(sa);
  const PfA8 p0{wa.p[0][lane], wa.p[1][lane], wa.p[2][lane], wa.p[3][lane]};
  const PfA8 p1{wa.p[4][lane], wa.p[5][lane], wa.p[6][lane], wa.p[7][lane]};
  pf_mma4_acc(sa, p0, p1, x0, x1);
  const PfA8 p2{wa.p[8][lane],  wa.p[9][lane],  wa.p[10][lane], wa.p[11][lane]};
  const PfA8 p3{wa.p[12][lane], wa.p[13][lane], wa.p[14][lane], wa.p[15][lane]};
  pf_mma4_acc(sa, p2, p3, x2, x3);
  float sub[8];
  pf_mma_unpack(sub, sa);
  const float fa = wa.fa[lane], fb = wa.fb[lane];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = fmaf((i & 2) ? fb : fa, sub[i], acc[i]);
#else
  (void)wa; (void)lane; (void)x0; (void)x1; (void)x2; (void)x3; (void)acc;
#endif
}

template <int VTYPE, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_t64_4way_body(
    const PfGemmArgs& a, const uint8_t* wbase,
    VtqShA8 (&sm_a)[4], const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const int t_base = subw * (NB * 8);
  const bool active_t = (t_base < ntok);

  const uint4* xh4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + pf_x4(xr >= 0 ? xr : s_x[0], a.K);
  }
  const int B128 = a.K >> 7;
  const int c0_off = 16 * q, c2_off = 64 + 16 * q;

  float acc[4][NB][8];
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[s][nb][i] = 0.f;

  const int my_r0 = wr0 + subw * 8;
#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    if (my_r0 < a.M) {
      pf_vtq_decode_to_smem<VTYPE, IS_QP>(a, wbase, my_r0, b, B128, lane, q, j, srcA, srcB, sm_lut, sm_a[subw]);
    }
    __syncthreads();
    if (active_t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const uint4* xbh = xh4[nb] + 128 * b;
        const uint4 x0 = __ldg(xbh + c0_off), x1 = __ldg(xbh + c0_off + 8);
        const uint4 x2 = __ldg(xbh + c2_off), x3 = __ldg(xbh + c2_off + 8);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (wr0 + s * 8 < a.M) pf_vtq_mma_from_smem(sm_a[s], lane, x0, x1, x2, x3, acc[s][nb]);
        }
      }
    }
    __syncthreads();
  }

  if (!active_t) return;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int r0_tile = wr0 + s * 8;
    if (r0_tile >= a.M) break;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sum = acc[s][nb][i];
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        if (q == 0) {
          const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
          const int row = r0_tile + ((i & 2) ? rDb : rDa);
          if (slot >= ntok || row >= a.M) continue;
          const float v = sum * s_s[slot];
          const int orow = s_o[slot];
          if (a.mode == PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
          } else {
            const float t = v * s_w[slot];
            if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row,
                      static_cast<unsigned long long>(__float2ll_rn(t * 68719476736.f)));
          }
        }
      }
    }
  }
}

template <int VTYPE, bool IS_QP>
__global__ void __launch_bounds__(256, 2)
pf_gemm_vtq_t64_4way_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  __shared__ VtqShA8 sm_a[2][4];
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 2, subw = warp & 3;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_w[tid] = a.wts ? a.wts[cell] : 1.f;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  if (ntok <= 32) pf_vtq_t64_4way_body<VTYPE, 1, IS_QP>(a, wbase, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else pf_vtq_t64_4way_body<VTYPE, 2, IS_QP>(a, wbase, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
}

// =================================================================================================
// Fused Gate+Up+SiLU 4-Way Weight-Sharing Volta HMMA.884 Direct-VTQ Prefill MoE Kernel (!HILO):
//   - Sub-warps 0,2 decode 2 disjoint 8x128 Gate tiles; sub-warps 1,3 decode the matching 2 Up
//     tiles (tl.w + a.w_off, where a.w_off carries slab_gu), covering 16 rows/rg (32 rows/CTA).
//   - Reads PG.h once (instead of twice), reuses every activation load across 2 Gate + 2 Up tiles,
//     stages reduced gate/up through dead sm_a[rg][subw] to keep 0 stack / 0 spills / 127-128 regs,
//     and emits SiLU(gate)*up directly into hbuf (halving intermediate HBM write+read traffic).
// =================================================================================================
template <int VTYPE, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_t64_4way_gu_silu_body(
    const PfGemmArgs& a, const uint8_t* wbase_my,
    VtqShA8 (&sm_a)[4], const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_s)[64]) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2), srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const int t_base = subw * (NB * 8);
  const bool active_t = (t_base < ntok);

  const uint4* xh4[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + j;
    const int xr = idx < 64 ? s_x[idx] : -1;
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + pf_x4(xr >= 0 ? xr : s_x[0], a.K);
  }
  const int B128 = a.K >> 7;
  const int c0_off = 16 * q, c2_off = 64 + 16 * q;

  float acc[4][NB][8];
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[s][nb][i] = 0.f;

  const int my_r0 = wr0 + (subw >> 1) * 8;
#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    if (my_r0 < a.M) {
      pf_vtq_decode_to_smem<VTYPE, IS_QP>(a, wbase_my, my_r0, b, B128, lane, q, j, srcA, srcB, sm_lut, sm_a[subw]);
    }
    __syncthreads();
    if (active_t) {
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const uint4* xbh = xh4[nb] + 128 * b;
        const uint4 x0 = __ldg(xbh + c0_off), x1 = __ldg(xbh + c0_off + 8);
        const uint4 x2 = __ldg(xbh + c2_off), x3 = __ldg(xbh + c2_off + 8);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (wr0 + (s >> 1) * 8 < a.M) pf_vtq_mma_from_smem(sm_a[s], lane, x0, x1, x2, x3, acc[s][nb]);
        }
      }
    }
    __syncthreads();
  }

  if (!active_t) return;
  float (*st)[32] = reinterpret_cast<float (*)[32]>(sm_a[subw].p);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r0_tile = wr0 + p * 8;
    if (r0_tile >= a.M) break;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float gv = acc[p * 2 + 0][nb][i];
        gv += __shfl_xor_sync(0xffffffffu, gv, 4);
        gv += __shfl_xor_sync(0xffffffffu, gv, 8);
        float uv = acc[p * 2 + 1][nb][i];
        uv += __shfl_xor_sync(0xffffffffu, uv, 4);
        uv += __shfl_xor_sync(0xffffffffu, uv, 8);
        if (q == 0) {
          st[i][lane] = gv;
          st[8 + i][lane] = uv;
        }
      }
      if (q == 0) {
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
          const int slot = t_base + 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
          const int row = r0_tile + ((i & 2) ? rDb : rDa);
          if (slot >= ntok || row >= a.M) continue;
          const float sc = s_s[slot];
          const float g = st[i][lane] * sc;
          const float u = st[8 + i][lane] * sc;
          a.y[static_cast<int64_t>(s_o[slot]) * a.ldy + row] = (g / (1.0f + __expf(-g))) * u;
        }
      }
    }
  }
}

template <int VTYPE, bool IS_QP>
__global__ void __launch_bounds__(256, 2)
pf_gemm_vtq_t64_4way_gu_silu_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  __shared__ VtqShA8 sm_a[2][4];
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_s[64];
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rg = warp >> 2, subw = warp & 3;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  const uint8_t* wbase_my = reinterpret_cast<const uint8_t*>(tl.w) + ((subw & 1) ? a.w_off : 0);
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid, cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 32 + rg * 16;
  if (ntok <= 32) pf_vtq_t64_4way_gu_silu_body<VTYPE, 1, IS_QP>(a, wbase_my, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_s);
  else pf_vtq_t64_4way_gu_silu_body<VTYPE, 2, IS_QP>(a, wbase_my, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_s);
}

}  // namespace volta_pf_detail

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  constexpr bool kT64Ok =
      (!L4 && (T == T_IQ2_S || T == T_IQ4_NL || T == T_Q2_0 || T == T_IQ4_XS ||
               T == T_IQ3_XXS || T == T_IQ3_S || T == T_IQ2_XXS || T == T_IQ2_XS ||
               T == T_Q5_0 || T == T_Q6_K || T == T_Q8_0 || T == T_BF16 || T == T_F16 ||
               T == T_MXFP4 || T == T_NVFP4)) ||
      (L4 && (T == T_IQ3_XXS || T == T_IQ3_S || T == T_IQ2_S));
  if constexpr (kT64Ok) {
    if (cc >= 70 && a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
      if constexpr (T == T_IQ2_S || T == T_IQ2_XS) {
        static std::atomic<uint64_t> carve_mask{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
          const uint64_t bit = uint64_t{1} << dev;
          if ((carve_mask.load(std::memory_order_acquire) & bit) == 0) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
              if (cudaFuncSetAttribute(volta_pf_detail::pf_gemm_ggml_t64_kernel<T, HILO, L4>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess) {
                carve_mask.fetch_or(bit, std::memory_order_release);
              }
            }
          }
        }
      }
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
      volta_pf_detail::pf_gemm_ggml_t64_kernel<T, HILO, L4><<<g64, kPfThreads, volta_pf_detail::pf_t64_dyn_smem<T>(), s>>>(a);
      return true;
    }
  }
  static const int env_moe_nb = volta_pf_detail::pf_env_int("VX_PF_TPEP_MOE_NB", 1);
  if constexpr (!L4 && (T == T_IQ2_S || T == T_IQ4_NL || T == T_Q2_0 || T == T_IQ4_XS ||
                        T == T_Q5_0 || T == T_Q6_K || T == T_Q8_0 || T == T_BF16 || T == T_F16 ||
                        T == T_MXFP4 || T == T_NVFP4)) {
    if (env_moe_nb != 0 && cc >= 70 && a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_bucketed_ntiles(a.n_tiles)) {
      volta_pf_detail::pf_gemm_moe_nb_kernel<T, HILO><<<grid, kPfThreads, PfStage<T>::SMEM, s>>>(a);
      return true;
    }
  }
  return false;
}

template <int NT, bool HILO>
inline bool try_launch_pf_nl3(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  if constexpr (NT == lane::kNL3_32 || NT == lane::kNL3_8 || NT == lane::kNL4_32 || NT == lane::kNL4_16) {
    if (cc >= 70 && a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
      volta_pf_detail::pf_gemm_nl3_t64_kernel<NT, HILO><<<g64, kPfThreads, 0, s>>>(a);
      return true;
    }
  }
  static const int env_moe_nb = volta_pf_detail::pf_env_int("VX_PF_TPEP_MOE_NB", 1);
  if constexpr (NT == lane::kNL3_32 || NT == lane::kNL3_8 || NT == lane::kNL4_32 || NT == lane::kNL4_16) {
    if (env_moe_nb != 0 && cc >= 70 && a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_bucketed_ntiles(a.n_tiles)) {
      volta_pf_detail::pf_gemm_nl3_moe_nb_kernel<NT, HILO><<<grid, kPfThreads, 0, s>>>(a);
      return true;
    }
  }
  return false;
}

inline bool pf_fitq_t64_supported(int cc) { return cc >= 70; }

template <int FTYPE, bool HILO>
inline bool try_launch_pf_fitq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  if (cc >= 70 && a.fitq_prerot != 0 && a.tiles && a.n_tiles && a.xsum &&
      (a.row_bytes & 1) == 0 && (a.w_off & 1) == 0 &&
      vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
    const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
    volta_pf_detail::pf_gemm_fitq_t64_kernel<FTYPE, HILO>
        <<<g64, kPfThreads, volta_pf_detail::pf_fitq_t64_dyn_smem<FTYPE>(), s>>>(a);
    return true;
  }
  return false;
}

template <int VTYPE, bool HILO>
inline bool try_launch_pf_vtq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  const bool is_qp = (a.fitq_sp != 0);
  if (cc >= 70 && a.fitq_prerot != 0 && (!is_qp || (a.M % 8) == 0) &&
      a.tiles && a.n_tiles && (a.row_bytes & 1) == 0 && (a.w_off & 1) == 0 &&
      vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
    const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
    if constexpr (!HILO) {
      if (cc == 70 || cc == 700) {
        if (is_qp) volta_pf_detail::pf_gemm_vtq_t64_4way_kernel<VTYPE, true><<<g64, 256, 0, s>>>(a);
        else       volta_pf_detail::pf_gemm_vtq_t64_4way_kernel<VTYPE, false><<<g64, 256, 0, s>>>(a);
        return true;
      }
    }
    constexpr size_t kVtqT64RedSmem = static_cast<size_t>(2) * 4 * 8 * 32 * sizeof(float);
    if (is_qp) volta_pf_detail::pf_gemm_vtq_t64_kernel<VTYPE, HILO, true><<<g64, kPfThreads, kVtqT64RedSmem, s>>>(a);
    else       volta_pf_detail::pf_gemm_vtq_t64_kernel<VTYPE, HILO, false><<<g64, kPfThreads, kVtqT64RedSmem, s>>>(a);
    return true;
  }
  return false;
}

template <int VTYPE>
inline bool try_launch_pf_vtq_gu_silu(const vx::kern::PfGemmArgs& a, int64_t slab_gu, float* hbuf,
                                      dim3 grid, cudaStream_t s, int cc) {
  const bool is_qp = (a.fitq_sp != 0);
  if ((cc == 70 || cc == 700) && !a.hilo && a.fitq_prerot != 0 && (!is_qp || (a.M % 8) == 0) &&
      a.tiles && a.n_tiles && (a.row_bytes & 1) == 0 && (slab_gu & 1) == 0 &&
      a.mode == vx::kern::PF_OUT_STORE && a.epi == vx::kern::EPI_NONE && hbuf != nullptr &&
      vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
    vx::kern::PfGemmArgs af = a;
    af.w_off = slab_gu;
    af.y = hbuf;
    const dim3 g32(static_cast<unsigned>((a.M + 31) / 32), grid.y);
    if (is_qp) volta_pf_detail::pf_gemm_vtq_t64_4way_gu_silu_kernel<VTYPE, true><<<g32, 256, 0, s>>>(af);
    else       volta_pf_detail::pf_gemm_vtq_t64_4way_gu_silu_kernel<VTYPE, false><<<g32, 256, 0, s>>>(af);
    return true;
  }
  return false;
}

inline bool try_launch_pf_kcheck_t64(uint32_t type, vx::kern::PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
  if ((cc != 70 && cc != 700) || !quant::vtq::is_vtq(static_cast<int>(type))) return false;
  const bool is_qp = (a.fitq_sp != 0);
  if (a.fitq_prerot == 0 || (is_qp && (a.M % 8) != 0) || !a.tiles || !a.n_tiles ||
      (a.row_bytes & 1) != 0 || (a.w_off & 1) != 0) {
    return false;
  }
  const bool use_hilo = a.hilo && a.xl;
  const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
  constexpr size_t kVtqT64RedSmem = static_cast<size_t>(2) * 4 * 8 * 32 * sizeof(float);
  switch (type) {
#define XVTK(T)                                                                                                      \
  case T:                                                                                                            \
    if (!use_hilo) {                                                                                                 \
      if (is_qp) volta_pf_detail::pf_gemm_vtq_t64_4way_kernel<T, true><<<g64, 256, 0, s>>>(a);                       \
      else       volta_pf_detail::pf_gemm_vtq_t64_4way_kernel<T, false><<<g64, 256, 0, s>>>(a);                      \
    } else {                                                                                                         \
      if (is_qp) volta_pf_detail::pf_gemm_vtq_t64_kernel<T, true, true><<<g64, kPfThreads, kVtqT64RedSmem, s>>>(a);  \
      else       volta_pf_detail::pf_gemm_vtq_t64_kernel<T, true, false><<<g64, kPfThreads, kVtqT64RedSmem, s>>>(a); \
    }                                                                                                                \
    return true;
    XVTK(T_VTQ_T2) XVTK(T_VTQ_T2P5) XVTK(T_VTQ_T3) XVTK(T_VTQ_T3P5) XVTK(T_VTQ_T4) XVTK(T_VTQ_T5)
#undef XVTK
    default: return false;
  }
}

}  // namespace vx::arch::volta_pf
