#pragma once
// Native Volta (sm_70) Tensor Core (mma.m8n8k4) kernels for Hyper-Connections (Q8_0), F16 Router, and Q8_0 GEMV:
//   Patch 8c (default on sm_70, VX_HC_TC_FP16=1):
//     - hc_norm_fp16_kernel       : 1-pass per-(row, stream) RMSNorm writing rr + pre-scaled g_hc_xnh (__half) + g_hc_xnscl
//                                   (skips 320 KB FP32 xn write -> 3x less write traffic!)
//     - hc_down_tc_fp16_kernel    : NP=1 FP16-scaled Q8_0 [320, 10240] (WARPS=4, S=16, 160+4 CTAs -> 0 wave-2 tail,
//                                   SW-prefetched direct-reg Q8_0 pair decoder: 0 weight SMEM, 0 __syncwarp, 13.80 us cold-HBM)
//                                   + 4 parallel BF16 inject CTAs reading g_hc_xnh * g_hc_xnscl.
//     - hc_up_mix_tc_fp16_kernel  : NP=1 FP16-scaled Q8_0 [10240, 320] (WARPS=8, 160 CTAs, SW-prefetched direct-reg Q8_0,
//                                   11.65 us cold-HBM) + sigmoid * (g_hc_xnh * g_hc_xnscl) mix.
//     - router_tc_f16_kernel      : NP=1 F16 Volta TC (WARPS=4, S=5 or S=10, uint4 direct loads, 0 weight SMEM) for router+shg.
//     - q8_tc_fp16_kernel         : NP=1 SW-prefetched direct-reg Q8_0 Volta TC (WARPS=8, S=4) for MTP m_fc_h (4*R=4,8), m_fc_e, m_q, m_o.
//   Patch 7 fallback (VX_HC_TC_FP16=0): hi+lo fp16 activations (~22-bit, rel_l2 ~2e-7).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_tc2_mma.cuh"
#include "kern/dense_ops.cuh"
#include "l1x_tc2_volta.cuh"

namespace vx::kern::dense::hc_tc {

inline constexpr int kSlots = 6, kWsFloats = 327680, kMaxM = 640, kMaxTiles = 64;
__device__ float g_hc_ws[kSlots][kWsFloats];
__device__ unsigned g_hc_cnt[kSlots][kMaxTiles];
__device__ __half g_hc_xnh[kSlots][8 * 10240];
__device__ float g_hc_xnscl[kSlots][8 * 4];

inline bool hc_tc_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_HC_TC");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

inline bool hc_tc_fp16_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_HC_TC_FP16");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 0;
  }();
  return env != 0 && tc2x::tx_has_tc();
}

inline int hc_tc_min_r() {
  static const int v = [] {
    const char* e = std::getenv("VX_HC_TC_MIN_R");
    return (e && *e) ? std::max(1, std::atoi(e)) : 3;
  }();
  return v;
}

inline bool router_f16_tc_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_ROUTER_F16");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 0;
  }();
  return env != 0 && tc2x::tx_has_tc();
}

inline int router_f16_min_r() {
  static const int v = [] {
    const char* e = std::getenv("VX_ROUTER_F16_MIN_R");
    return (e && *e) ? std::atoi(e) : 3;
  }();
  return v;
}

inline bool q8_tc_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_Q8_TC");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 0;
  }();
  return env != 0 && tc2x::tx_has_tc();
}

// Patch 14B: Opt-in (default 0) 22-bit exact Volta TC BF16 router for R=16 (VX_ROUTER_BF16_TC=1)
inline int router_bf16_tc_mode() {
  static const int env = [] {
    const char* e = std::getenv("VX_ROUTER_BF16_TC");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return tc2x::tx_has_tc() ? env : 0;
}

inline bool hc_tc_supported(int down_type, int up_type, int inj_type, bool has_inject,
                            int ncols_down, int nrows_down, int H, int HC, int R) {
  if (!hc_tc_on() || R <= 0) return false;
  const int min_r = hc_tc_fp16_on() ? std::max(5, hc_tc_min_r()) : std::max(3, hc_tc_min_r());
  if (!((R >= min_r && R <= 8) || R == 16)) return false;
  if (down_type != T_Q8_0 || up_type != T_Q8_0) return false;
  if (has_inject && inj_type != T_BF16) return false;
  if (HC != 4 || (H != 2560 && H != 2048) || ncols_down != HC * H) return false;
  if (nrows_down <= 0 || nrows_down > kMaxM || (nrows_down % 64) != 0) return false;
  return true;
}

// =================================================================================================
// Software-pipelined Direct-Register Q8_0 Pair MMA Helper (0 weight SMEM, 0 __syncwarp!)
// =================================================================================================
__device__ __forceinline__ void q8_pair_load(const uint8_t* p68, int qp,
                                             uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& v0, uint32_t& v1) {
  const uint32_t* u = reinterpret_cast<const uint32_t*>(p68) + 2 * qp;
  const uint32_t* v = reinterpret_cast<const uint32_t*>(p68 + 36) + 2 * qp;
  u0 = __ldg(u);
  u1 = __ldg(u + 1);
  u2 = __ldg(u + 2);
  v0 = __ldg(v);
  v1 = __ldg(v + 1);
}

__device__ __forceinline__ void q8_pair_mma_pf(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t v0, uint32_t v1,
    int qp, int src0_0, int src1_0, int src0_1, int src1_1,
    const __half* xl_col0, float (&acc)[8]) {
  const float d0 = (qp == 0) ? f16f(u0 & 0xffffu) : 0.f;
  const float d1 = (qp == 3) ? f16f(u2 >> 16) : 0.f;
  {
    const float s0 = __shfl_sync(0xffffffffu, d0, src0_0);
    const float s1 = __shfl_sync(0xffffffffu, d0, src1_0);
    const uint32_t q0 = __funnelshift_r(u0, u1, 16) ^ 0x80808080u;
    const uint32_t q1 = __funnelshift_r(u1, u2, 16) ^ 0x80808080u;
    Tc2A8 A;
    tc2_prep_a8(A,
                tc2_code2(q0, 0x4140u, 0x64806480u), tc2_code2(q0, 0x4342u, 0x64806480u),
                tc2_code2(q1, 0x4140u, 0x64806480u), tc2_code2(q1, 0x4342u, 0x64806480u));
    const uint4 bb = *reinterpret_cast<const uint4*>(xl_col0);
    Tc2Acc cs_acc;
    tc2_mma_zero(cs_acc);
    tc2_mma2_acc(cs_acc, A, bb.x, bb.y, bb.z, bb.w);
    float cs[8];
    tc2_mma_unpack(cs, cs_acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[i]);
  }
  {
    const uint32_t q0 = v0 ^ 0x80808080u;
    const uint32_t q1 = v1 ^ 0x80808080u;
    const float s0 = __shfl_sync(0xffffffffu, d1, src0_1);
    const float s1 = __shfl_sync(0xffffffffu, d1, src1_1);
    Tc2A8 A;
    tc2_prep_a8(A,
                tc2_code2(q0, 0x4140u, 0x64806480u), tc2_code2(q0, 0x4342u, 0x64806480u),
                tc2_code2(q1, 0x4140u, 0x64806480u), tc2_code2(q1, 0x4342u, 0x64806480u));
    const uint4 bb = *reinterpret_cast<const uint4*>(xl_col0 + 32);
    Tc2Acc cs_acc;
    tc2_mma_zero(cs_acc);
    tc2_mma2_acc(cs_acc, A, bb.x, bb.y, bb.z, bb.w);
    float cs[8];
    tc2_mma_unpack(cs, cs_acc);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[i]);
  }
}

// =================================================================================================
// 1a. Patch 8c hc_norm_fp16_kernel: writes ONLY rr + pre-scaled g_hc_xnh[slot] + g_hc_xnscl[slot]
//     (eliminates 320 KB FP32 xn HBM/L2 write -> 3x less write traffic!)
// =================================================================================================
template <int T>
__global__ void __launch_bounds__(256, 4) hc_norm_fp16_kernel(
    const WindowHeader* hdr, int rows_fallback, const float* __restrict__ hyper, int ldx,
    const float* __restrict__ nw, float eps, int H, float* __restrict__ rr_out,
    float* __restrict__ xn, int ldn, int slot) {
  const int s = blockIdx.x, t = blockIdx.y;
  const int n = active_rows(hdr, rows_fallback, T);
  if (t >= n) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* xr = hyper + static_cast<int64_t>(t) * ldx + static_cast<int64_t>(s) * H;
  const float* nr = nw + static_cast<int64_t>(s) * H;
  float* xo = xn + static_cast<int64_t>(t) * ldn + static_cast<int64_t>(s) * H;
  __half* xh = g_hc_xnh[slot] + static_cast<int64_t>(t) * (4 * H) + static_cast<int64_t>(s) * H;

  const int n4 = H >> 2;
  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 v2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float ss = 0.f;
  if (tid < n4) {
    v0 = __ldg(reinterpret_cast<const float4*>(xr) + tid);
    ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss))));
  }
  if (tid + 256 < n4) {
    v1 = __ldg(reinterpret_cast<const float4*>(xr) + tid + 256);
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
  }
  if (tid + 512 < n4) {
    v2 = __ldg(reinterpret_cast<const float4*>(xr) + tid + 512);
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
  }
  ss = group_sum<32>(ss);
  __shared__ float wsum[8], wmax[8], r_sh, inv_sh;
  if (lane == 0) wsum[warp] = ss;
  __syncthreads();
  if (tid < 8) {
    float tot = wsum[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffu, tot, o);
    if (tid == 0) {
      const float r = rsqrtf(tot / static_cast<float>(H) + eps);
      r_sh = r;
      if (rr_out) rr_out[t * 4 + s] = r;
    }
  }
  __syncthreads();
  const float r = r_sh;
  float am = 0.f;
  if (tid < n4) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid);
    v0 = make_float4(v0.x * r * w.x, v0.y * r * w.y, v0.z * r * w.z, v0.w * r * w.w);
    *reinterpret_cast<float4*>(xo + 4 * tid) = v0;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
  }
  if (tid + 256 < n4) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid + 256);
    v1 = make_float4(v1.x * r * w.x, v1.y * r * w.y, v1.z * r * w.z, v1.w * r * w.w);
    *reinterpret_cast<float4*>(xo + 4 * (tid + 256)) = v1;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
  }
  if (tid + 512 < n4) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid + 512);
    v2 = make_float4(v2.x * r * w.x, v2.y * r * w.y, v2.z * r * w.z, v2.w * r * w.w);
    *reinterpret_cast<float4*>(xo + 4 * (tid + 512)) = v2;
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
  }
  am = warp_max_pos_f32(am);
  if (lane == 0) wmax[warp] = am;
  __syncthreads();
  if (tid < 8) {
    float m = wmax[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, o));
    if (tid == 0) {
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      g_hc_xnscl[slot][t * 4 + s] = ldexpf(1.f, e - 14);
      inv_sh = ldexpf(1.f, 14 - e);
    }
  }
  __syncthreads();
  const float iv = inv_sh;
  auto st_h4 = [&](int idx4, float4 v) {
    const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
    const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xh + 4 * idx4) = u;
  };
  if (tid < n4) st_h4(tid, v0);
  if (tid + 256 < n4) st_h4(tid + 256, v1);
  if (tid + 512 < n4) st_h4(tid + 512, v2);
}

// =================================================================================================
// 1b. Patch 8c hc_down_tc_fp16_kernel<WARPS=4, S_TPL=16>:
//     160 + 4 CTAs (0 wave-2 tail!), SW-prefetched direct-reg Q8_0, BF16 inject reads g_hc_xnh!
// =================================================================================================
template <int WARPS, int S_TPL>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 8 : 4) hc_down_tc_fp16_kernel(
    const GemvArgs a, const float* __restrict__ xn, int ldn, int slot) {
  constexpr int M_TILE = WARPS * 8, THREADS = WARPS * 32;
  const int n = active_rows(a.hdr, a.rows, 8);
  const int M = a.seg[0].rows;
  const int ntiles = (M + M_TILE - 1) / M_TILE;
  const int dn_blks = ntiles * S_TPL;

  // 4 extra CTAs compute the 4 BF16 inject rows in parallel with down (reading FP32 xn cleanly)
  if (static_cast<int>(blockIdx.x) >= dn_blks) {
    if (a.nseg < 2) return;
    const int irow = static_cast<int>(blockIdx.x) - dn_blks;
    const GemvSeg& sg = a.seg[1];
    if (irow >= sg.rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(sg.w + static_cast<int64_t>(irow) * sg.row_bytes);
    float acc[8] = {};
    const int n4 = a.ncols >> 2;
    for (int c4 = tid; c4 < n4; c4 += THREADS) {
      const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wrow + 4 * c4));
      const float w0 = bf16f(wb.x & 0xffffu), w1 = bf16f(wb.x >> 16);
      const float w2 = bf16f(wb.y & 0xffffu), w3 = bf16f(wb.y >> 16);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < n) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(xn + static_cast<int64_t>(t) * ldn) + c4);
          acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
      }
    }
    __shared__ float ired[WARPS][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float v = group_sum<32>(acc[t]);
      if (lane == 0) ired[warp][t] = v;
    }
    __syncthreads();
    if (tid < 8 && tid < n) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) v += ired[w][tid];
      sg.y[static_cast<int64_t>(tid) * sg.ldy + irow] = epilogue(sg.epi, v);
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int nb = a.ncols / 32;
  const int sb0 = (s * nb) / S_TPL, sb1 = ((s + 1) * nb) / S_TPL, nsb = sb1 - sb0;
  const int KR = nsb * 32, KRP = KR + 8;
  const int stream = (s * 4) / S_TPL;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;

  __half* xsm = reinterpret_cast<__half*>(sm);
  const __half* xs0 = g_hc_xnh[slot] + static_cast<int64_t>(sb0) * 32;
  const int n8 = KR >> 3;
  for (int e = threadIdx.x; e < n * n8; e += THREADS) {
    const int t = e / n8, k8 = e - t * n8;
    *reinterpret_cast<uint4*>(xsm + static_cast<int64_t>(t) * KRP + 8 * k8) =
        __ldg(reinterpret_cast<const uint4*>(xs0 + static_cast<int64_t>(t) * a.ncols) + k8);
  }
  __syncthreads();

  const int row0 = min(tile * M_TILE + warp * 8, M - 8);
  const int64_t rb = a.seg[0].row_bytes;
  const uint8_t* wrow = a.seg[0].w + static_cast<int64_t>(row0 + rr) * rb + static_cast<int64_t>(sb0) * 34;
  const __half* xl = xsm + static_cast<int64_t>(rr < n ? rr : 0) * KRP + 8 * qp;
  const int src0_0 = (lane & 1) + 16 * h, src1_0 = src0_0 + 2;
  const int src0_1 = 12 + (lane & 1) + 16 * h, src1_1 = src0_1 + 2;

  float acc[8] = {};
  const int npairs = nsb >> 1;
  uint32_t c0, c1, c2, c3, c4, n0, n1, n2, n3, n4;
  q8_pair_load(wrow, qp, c0, c1, c2, c3, c4);
#pragma unroll 1
  for (int b2 = 0; b2 < npairs; ++b2) {
    if (b2 + 1 < npairs) q8_pair_load(wrow + (b2 + 1) * 68, qp, n0, n1, n2, n3, n4);
    q8_pair_mma_pf(c0, c1, c2, c3, c4, qp, src0_0, src1_0, src0_1, src1_1, xl + 64 * b2, acc);
    c0 = n0; c1 = n1; c2 = n2; c3 = n3; c4 = n4;
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }

  float* ws = g_hc_ws[slot];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
      const int t = (i & 4) + (lane & 2) + (i & 1);
      if (r < M && t < n) {
        ws[(static_cast<int64_t>(s) * 8 + t) * M + r] = __fmul_rn(acc[i], g_hc_xnscl[slot][t * 4 + stream]);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = atomicAdd(&g_hc_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1);
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      if (r >= M) continue;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * 8 + t) * M + r);
      a.seg[0].y[static_cast<int64_t>(t) * a.seg[0].ldy + r] = epilogue(a.seg[0].epi, v);
    }
    if (threadIdx.x == 0) g_hc_cnt[slot][tile] = 0u;
  }
}

// =================================================================================================
// 1c. Patch 8c hc_up_mix_tc_fp16_kernel<WARPS=8>:
//     160 CTAs, SW-prefetched direct-reg Q8_0 (11.65 us cold-HBM!), mixes directly with g_hc_xnh * g_hc_xnscl!
// =================================================================================================
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 8 : 4) hc_up_mix_tc_fp16_kernel(
    const WindowHeader* hdr, int rows_fallback, const uint8_t* __restrict__ wup, int64_t row_bytes,
    int K, const float* __restrict__ tin, int ldt, const float* __restrict__ xn, int ldn, int H, float* __restrict__ mixed) {
  constexpr int HC = 4, G = WARPS / 4, THREADS = WARPS * 32;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][8], scl[8], inv[8], mw_sm[G][HC][8][8];

  const int n = active_rows(hdr, rows_fallback, 8);
  const int npairs = (K / 32) >> 1;
  const int KRP = K + 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;

  __half* xsm = reinterpret_cast<__half*>(sm);
  {
    float am[8] = {};
    for (int k4 = threadIdx.x; k4 < K / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(tin + static_cast<int64_t>(t) * ldt) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14);
      inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < K / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(tin + static_cast<int64_t>(t) * ldt) + k4);
        const float iv = inv[t];
        const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
        const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
        uint2 uh;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0);
        uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(t) * KRP + 4 * k4) = uh;
      }
    }
    __syncthreads();
  }

  const int wg = warp >> 2, ws_id = warp & 3;
  const int row0 = ws_id * H + static_cast<int>(blockIdx.x) * (G * 8) + wg * 8;
  const uint8_t* wrow = wup + static_cast<int64_t>(row0 + rr) * row_bytes;
  const __half* xl = xsm + static_cast<int64_t>(rr < n ? rr : 0) * KRP + 8 * qp;
  const int src0_0 = (lane & 1) + 16 * h, src1_0 = src0_0 + 2;
  const int src0_1 = 12 + (lane & 1) + 16 * h, src1_1 = src0_1 + 2;

  float acc[8] = {};
  uint32_t c0, c1, c2, c3, c4, n0, n1, n2, n3, n4;
  q8_pair_load(wrow, qp, c0, c1, c2, c3, c4);
#pragma unroll 1
  for (int b2 = 0; b2 < npairs; ++b2) {
    if (b2 + 1 < npairs) q8_pair_load(wrow + (b2 + 1) * 68, qp, n0, n1, n2, n3, n4);
    q8_pair_mma_pf(c0, c1, c2, c3, c4, qp, src0_0, src1_0, src0_1, src1_1, xl + 64 * b2, acc);
    c0 = n0; c1 = n1; c2 = n2; c3 = n3; c4 = n4;
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }

  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (lane & 1) + (i & 2) + 4 * h;
      const int t = (i & 4) + (lane & 2) + (i & 1);
      if (t < n) mw_sm[wg][ws_id][r][t] = __fmul_rn(acc[i], scl[t]);
    }
  }
  __syncthreads();

  constexpr int kStride = G * 8;
  const int total_out = kStride * n;
  if (threadIdx.x < total_out) {
    const int t = threadIdx.x / kStride;
    const int li = threadIdx.x - t * kStride;
    const int g = li >> 3, r = li & 7;
    const int gi = static_cast<int>(blockIdx.x) * kStride + li;
    if (gi < H) {
      float m = 0.f;
      const float* xrow = xn + static_cast<int64_t>(t) * ldn;
#pragma unroll
      for (int s = 0; s < HC; ++s)
        m = fmaf(sigmoid_f(mw_sm[g][s][r][t]), __ldg(xrow + static_cast<int64_t>(s) * H + gi), m);
      mixed[static_cast<int64_t>(t) * H + gi] = m * 0.25f;
    }
  }
}

// =================================================================================================
// 2. Patch 8c F16 Volta TC Kernel (router + shg [512+1, 2560])
// =================================================================================================
template <int WARPS, int S_TPL>
__global__ void __launch_bounds__(WARPS * 32, 6) router_tc_f16_kernel(const GemvArgs a, int slot) {
  constexpr int M_TILE = WARPS * 8, THREADS = WARPS * 32;
  const int n = active_rows(a.hdr, a.rows, 8);
  const int M0 = a.seg[0].rows;
  const int ntiles0 = M0 / M_TILE;
  const bool seg1_tiled = (a.nseg >= 2 && a.seg[1].rows >= M_TILE && (a.seg[1].rows % M_TILE) == 0);
  const bool seg1_shg = (a.nseg >= 2 && a.seg[1].rows == 1);
  const int M1 = seg1_tiled ? a.seg[1].rows : 0;
  const int M_tot = M0 + M1;
  const int ntiles = M_tot / M_TILE;
  const int main_blks = ntiles * S_TPL;

  if (static_cast<int>(blockIdx.x) >= main_blks) {
    if (!seg1_shg) return;
    const GemvSeg& sg = a.seg[1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const __half* wsh = reinterpret_cast<const __half*>(sg.w);
    float acc[8] = {};
    const int n4 = a.ncols >> 2;
    for (int c4 = tid; c4 < n4; c4 += THREADS) {
      const uint2 wh = __ldg(reinterpret_cast<const uint2*>(wsh + 4 * c4));
      const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < n) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx) + c4);
          acc[t] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[t]))));
        }
      }
    }
    __shared__ float sh_red[WARPS][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float v = group_sum<32>(acc[t]);
      if (lane == 0) sh_red[warp][t] = v;
    }
    __syncthreads();
    if (tid < 8 && tid < n) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) v += sh_red[w][tid];
      sg.y[static_cast<int64_t>(tid) * sg.ldy] = epilogue(sg.epi, v);
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][8], scl[8], inv[8];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int k0 = (s * a.ncols) / S_TPL, k1 = ((s + 1) * a.ncols) / S_TPL;
  const int KR = k1 - k0, KRP = KR + 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  __half* xsm = reinterpret_cast<__half*>(sm);

  const float* xs0 = a.x + k0;
  {
    float am[8] = {};
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14);
      inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float iv = inv[t];
        const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
        const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
        uint2 uh;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0);
        uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(t) * KRP + 4 * k4) = uh;
      }
    }
    __syncthreads();
  }

  const bool is_s1 = seg1_tiled && (tile >= ntiles0);
  const GemvSeg& seg = is_s1 ? a.seg[1] : a.seg[0];
  const int ltile = is_s1 ? (tile - ntiles0) : tile;
  const int local_r0 = ltile * M_TILE;
  const int row0 = local_r0 + warp * 8;
  const __half* wrow = reinterpret_cast<const __half*>(seg.w + static_cast<int64_t>(row0 + rr) * seg.row_bytes) + k0 + 8 * qp;
  const __half* xl = xsm + static_cast<int64_t>(rr < n ? rr : 0) * KRP + 8 * qp;

  Tc2Acc acc_mma;
  tc2_mma_zero(acc_mma);
  uint4 wa = __ldg(reinterpret_cast<const uint4*>(wrow));
  for (int col = 0; col < KR; col += 32) {
    uint4 wan;
    if (col + 32 < KR) wan = __ldg(reinterpret_cast<const uint4*>(wrow + col + 32));
    const uint4 wb = *reinterpret_cast<const uint4*>(xl + col);
    Tc2A8 A;
    tc2_prep_a8(A, wa.x, wa.y, wa.z, wa.w);
    tc2_mma2_acc(acc_mma, A, wb.x, wb.y, wb.z, wb.w);
    wa = wan;
  }
  float acc[8];
  tc2_mma_unpack(acc, acc_mma);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }
  float* ws = g_hc_ws[slot];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gr = tile * M_TILE + warp * 8 + (lane & 1) + (i & 2) + 4 * h;
      const int t = (i & 4) + (lane & 2) + (i & 1);
      if (t < n) ws[(static_cast<int64_t>(s) * 8 + t) * M_tot + gr] = __fmul_rn(acc[i], scl[t]);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = atomicAdd(&g_hc_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1);
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, off_r = e - t * M_TILE;
      const int gr = tile * M_TILE + off_r;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * 8 + t) * M_tot + gr);
      seg.y[static_cast<int64_t>(t) * seg.ldy + local_r0 + off_r] = epilogue(seg.epi, v);
    }
    if (threadIdx.x == 0) g_hc_cnt[slot][tile] = 0u;
  }
}

// =================================================================================================
// 3. Patch 8c SW-Prefetched Q8_0 Volta TC Kernel (MTP m_fc_h [2560,2560] at 4*R=4,8, m_fc_e, m_q, m_o)
// =================================================================================================
template <int WARPS, int S_TPL>
__global__ void __launch_bounds__(WARPS * 32, 4) q8_tc_fp16_kernel(const GemvArgs a, int slot) {
  constexpr int M_TILE = WARPS * 8, THREADS = WARPS * 32;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][8], scl[8], inv[8];
  __shared__ int is_last;
  const int n = active_rows(a.hdr, a.rows, 8);
  const int M = a.seg[0].rows;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int nb = a.ncols / 32;
  const int sb0 = (s * nb) / S_TPL, sb1 = ((s + 1) * nb) / S_TPL, nsb = sb1 - sb0;
  const int KR = nsb * 32, KRP = KR + 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  __half* xsm = reinterpret_cast<__half*>(sm);

  const float* xs0 = a.x + static_cast<int64_t>(sb0) * 32;
  {
    float am[8] = {};
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 8) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14);
      inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float iv = inv[t];
        const __half2 h0 = __floats2half2_rn(v.x * iv, v.y * iv);
        const __half2 h1 = __floats2half2_rn(v.z * iv, v.w * iv);
        uint2 uh;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0);
        uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(t) * KRP + 4 * k4) = uh;
      }
    }
    __syncthreads();
  }

  const int row0 = min(tile * M_TILE + warp * 8, M - 8);
  const int64_t rb = a.seg[0].row_bytes;
  const uint8_t* wrow = a.seg[0].w + static_cast<int64_t>(row0 + rr) * rb + static_cast<int64_t>(sb0) * 34;
  const __half* xl = xsm + static_cast<int64_t>(rr < n ? rr : 0) * KRP + 8 * qp;
  const int src0_0 = (lane & 1) + 16 * h, src1_0 = src0_0 + 2;
  const int src0_1 = 12 + (lane & 1) + 16 * h, src1_1 = src0_1 + 2;

  float acc[8] = {};
  const int npairs = nsb >> 1;
  uint32_t c0, c1, c2, c3, c4, n0, n1, n2, n3, n4;
  q8_pair_load(wrow, qp, c0, c1, c2, c3, c4);
#pragma unroll 1
  for (int b2 = 0; b2 < npairs; ++b2) {
    if (b2 + 1 < npairs) q8_pair_load(wrow + (b2 + 1) * 68, qp, n0, n1, n2, n3, n4);
    q8_pair_mma_pf(c0, c1, c2, c3, c4, qp, src0_0, src1_0, src0_1, src1_1, xl + 64 * b2, acc);
    c0 = n0; c1 = n1; c2 = n2; c3 = n3; c4 = n4;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }

  float* ws = g_hc_ws[slot];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
      const int t = (i & 4) + (lane & 2) + (i & 1);
      if (r < M && t < n) ws[(static_cast<int64_t>(s) * 8 + t) * M + r] = __fmul_rn(acc[i], scl[t]);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = atomicAdd(&g_hc_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1);
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      if (r >= M) continue;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * 8 + t) * M + r);
      a.seg[0].y[static_cast<int64_t>(t) * a.seg[0].ldy + r] = epilogue(a.seg[0].epi, v);
    }
    if (threadIdx.x == 0) g_hc_cnt[slot][tile] = 0u;
  }
}

__device__ __forceinline__ uint32_t bf16x2_to_fp16x2(uint32_t b2) {
  const float f0 = __uint_as_float((b2 & 0xffffu) << 16);
  const float f1 = __uint_as_float(b2 & 0xffff0000u);
  const __half2 h = __floats2half2_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int NP, int S_TPL>
__global__ void __launch_bounds__(128, NP <= 2 ? 4 : 2) router_tc_bf16_kernel(const GemvArgs a, int slot) {
  constexpr int WARPS = 4, M_TILE = 32, THREADS = 128;
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const int M = a.seg[0].rows;
  const int ntiles = M / M_TILE;
  const int main_blks = ntiles * S_TPL;
  if (static_cast<int>(blockIdx.x) >= main_blks) {
    if (a.nseg < 2) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.seg[1].w);
    const int n4 = a.ncols >> 2;
    float acc[4 * NP] = {};
    for (int k4 = tid; k4 < n4; k4 += THREADS) {
      const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wrow) + k4);
      const float w0 = __uint_as_float((wb.x & 0xffffu) << 16);
      const float w1 = __uint_as_float(wb.x & 0xffff0000u);
      const float w2 = __uint_as_float((wb.y & 0xffffu) << 16);
      const float w3 = __uint_as_float(wb.y & 0xffff0000u);
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        if (t < n) {
          const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx) + k4);
          acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
      }
    }
    __shared__ float wred[WARPS][4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      float v = acc[t];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) wred[warp][t] = v;
    }
    __syncthreads();
    if (tid < 4 * NP && tid < n) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) v += wred[w][tid];
      a.seg[1].y[static_cast<int64_t>(tid) * a.seg[1].ldy] = epilogue(a.seg[1].epi, v);
    }
    return;
  }
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL, tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int KR = a.ncols / S_TPL, KRP = KR + 4, k0 = s * KR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  __half* xsm = reinterpret_cast<__half*>(sm);
  const float* xs0 = a.x + k0;
  {
    float am[4 * NP] = {};
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14);
      inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
        uint2 ul{*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1)};
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  }
  const int row0 = tile * M_TILE + warp * 8;
  const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.seg[0].w + static_cast<int64_t>(row0 + rr) * a.seg[0].row_bytes) + k0 + 8 * qp;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP + 8 * qp;
  Tc2Acc acc_mma[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) tc2_mma_zero(acc_mma[p]);
  uint4 wa = __ldg(reinterpret_cast<const uint4*>(wrow));
#pragma unroll 1
  for (int col = 0; col < KR; col += 32) {
    uint4 wan;
    if (col + 32 < KR) wan = __ldg(reinterpret_cast<const uint4*>(wrow + col + 32));
    Tc2A8 A;
    tc2_prep_a8(A, bf16x2_to_fp16x2(wa.x), bf16x2_to_fp16x2(wa.y), bf16x2_to_fp16x2(wa.z), bf16x2_to_fp16x2(wa.w));
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const __half* xp = xl + static_cast<int64_t>(8 * p) * KRP + col;
      const uint2 bb0 = *reinterpret_cast<const uint2*>(xp);
      const uint2 bb1 = *reinterpret_cast<const uint2*>(xp + 4);
      tc2_mma2_acc(acc_mma[p], A, bb0.x, bb0.y, bb1.x, bb1.y);
    }
    wa = wan;
  }
  float* ws = g_hc_ws[slot];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    float acc[8];
    tc2_mma_unpack(acc, acc_mma[p]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
      acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i & 4) continue;
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        if (r < M && t < n) ws[(static_cast<int64_t>(s) * (4 * NP) + t) * M + r] = __fmul_rn(acc[i] + acc[i + 4], scl[t]);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_hc_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      if (r >= M) continue;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * M + r);
      a.seg[0].y[static_cast<int64_t>(t) * a.seg[0].ldy + r] = epilogue(a.seg[0].epi, v);
    }
    if (threadIdx.x == 0) g_hc_cnt[slot][tile] = 0u;
  }
}

inline bool try_launch_router_bf16_tc(int t, const GemvArgs& a, int rc, cudaStream_t st) {
  if (t == T_F16 && p15::try_launch_router_f16_hilo(t, a, rc, st)) return true;
  if (t == T_BF16 && p15::try_launch_router_bf16_hilo(t, a, rc, st)) return true;
  const int mode = router_bf16_tc_mode();
  if (mode <= 0 || t != T_BF16 || rc != 16) return false;
  if (a.ncols != 2560 || a.nseg < 1 || a.nseg > 2 || a.seg[0].rows != 512 || a.seg[0].epi != EPI_NONE) return false;
  if ((reinterpret_cast<uintptr_t>(a.seg[0].w) & 15u) != 0) return false;
  if (a.nseg == 2 && (a.seg[1].rows != 1 || a.seg[1].epi != EPI_NONE)) return false;
  constexpr int S = 5;
  const int ntiles = a.seg[0].rows / 32;
  const int slot = tc2_slot(st);
  const size_t smem = static_cast<size_t>(8 * 4) * static_cast<size_t>(a.ncols / S + 4) * sizeof(__half);
  const int grid = ntiles * S + (a.nseg == 2 ? 1 : 0);
  router_tc_bf16_kernel<4, S><<<grid, 128, smem, st>>>(a, slot);
  return true;
}

inline bool try_launch_f16_or_q8_tc(int t, const GemvArgs& a, int rc, cudaStream_t st) {
  if (rc < 1 || rc > 16) return false;
  if (t == T_F16 && rc >= 3 && p15::try_launch_router_f16_hilo(t, a, rc, st)) return true;
  if (t == T_BF16 && rc >= 3 && p15::try_launch_router_bf16_hilo(t, a, rc, st)) return true;
  if (rc > 8) return false;
  // Router + shg only (avoid qsa_fork iq+ik contention with q on main stream; R >= router_f16_min_r)
  if (t == T_F16 && router_f16_tc_on() && rc >= router_f16_min_r() && a.ncols == 2560 &&
      a.nseg >= 1 && a.nseg <= 2 && a.seg[0].rows == 512 && a.seg[0].epi == EPI_NONE &&
      (a.nseg == 1 || (a.seg[1].rows == 1 && a.seg[1].epi == EPI_NONE))) {
    constexpr int S = 10;
    const int ntiles = a.seg[0].rows / 32;
    const int slot = tc2_slot(st);
    const size_t smem = static_cast<size_t>(8) * static_cast<size_t>(a.ncols / S + 8) * sizeof(__half);
    router_tc_f16_kernel<4, S><<<ntiles * S + (a.nseg == 2 ? 1 : 0), 128, smem, st>>>(a, slot);
    return true;
  }
  if (t == T_Q8_0 && q8_tc_on() && rc >= 3 && a.nseg == 1 && a.seg[0].epi == EPI_NONE &&
      a.ncols >= 1536 && (a.ncols % 256) == 0 && (a.seg[0].row_bytes % 4) == 0 &&
      (reinterpret_cast<uintptr_t>(a.seg[0].w) & 3u) == 0 &&
      a.seg[0].rows >= 1536 && a.seg[0].rows <= 4096 && (a.seg[0].rows % 64) == 0) {
    constexpr int S = 4;
    const int ntiles = a.seg[0].rows / 64;
    const size_t smem = static_cast<size_t>(8) * static_cast<size_t>(a.ncols / S + 8) * sizeof(__half);
    if (ntiles > kMaxTiles || S * 8 * a.seg[0].rows > kWsFloats || smem > 49152) return false;
    const int slot = tc2_slot(st);
    q8_tc_fp16_kernel<8, S><<<ntiles * S, 256, smem, st>>>(a, slot);
    return true;
  }
  return false;
}

// =================================================================================================
// Patch 7 hi+lo fallback kernels (VX_HC_TC_FP16=0)
// =================================================================================================
template <int T>
__global__ void __launch_bounds__(256, 4) hc_norm_fast_kernel(
    const WindowHeader* hdr, int rows_fallback, const float* __restrict__ hyper, int ldx,
    const float* __restrict__ nw, float eps, int H, float* __restrict__ rr_out,
    float* __restrict__ xn, int ldn) {
  const int s = blockIdx.x, t = blockIdx.y;
  const int n = active_rows(hdr, rows_fallback, T);
  if (t >= n) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* xr = hyper + static_cast<int64_t>(t) * ldx + static_cast<int64_t>(s) * H;
  const float* nr = nw + static_cast<int64_t>(s) * H;
  float* xo = xn + static_cast<int64_t>(t) * ldn + static_cast<int64_t>(s) * H;
  const int n4 = H >> 2;
  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f), v2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float ss = 0.f;
  if (tid < n4) { v0 = __ldg(reinterpret_cast<const float4*>(xr) + tid); ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss)))); }
  if (tid + 256 < n4) { v1 = __ldg(reinterpret_cast<const float4*>(xr) + tid + 256); ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss)))); }
  if (tid + 512 < n4) { v2 = __ldg(reinterpret_cast<const float4*>(xr) + tid + 512); ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss)))); }
  ss = group_sum<32>(ss);
  __shared__ float wsum[8], r_sh;
  if (lane == 0) wsum[warp] = ss;
  __syncthreads();
  if (tid < 8) {
    float tot = wsum[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffu, tot, o);
    if (tid == 0) { const float r = rsqrtf(tot / static_cast<float>(H) + eps); r_sh = r; if (rr_out) rr_out[t * 4 + s] = r; }
  }
  __syncthreads();
  const float r = r_sh;
  if (tid < n4) { const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid); *reinterpret_cast<float4*>(xo + 4 * tid) = make_float4(v0.x * r * w.x, v0.y * r * w.y, v0.z * r * w.z, v0.w * r * w.w); }
  if (tid + 256 < n4) { const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid + 256); *reinterpret_cast<float4*>(xo + 4 * (tid + 256)) = make_float4(v1.x * r * w.x, v1.y * r * w.y, v1.z * r * w.z, v1.w * r * w.w); }
  if (tid + 512 < n4) { const float4 w = __ldg(reinterpret_cast<const float4*>(nr) + tid + 512); *reinterpret_cast<float4*>(xo + 4 * (tid + 512)) = make_float4(v2.x * r * w.x, v2.y * r * w.y, v2.z * r * w.z, v2.w * r * w.w); }
}

__device__ __forceinline__ void q8_unpack_qp(const uint32_t* srow, uint32_t byte_off, int qp,
                                             float& d_out, uint32_t& q0, uint32_t& q1) {
  const uint32_t sh = byte_off * 8u;
  const uint32_t w0 = __funnelshift_r(srow[0], srow[1], sh);
  d_out = f16f(w0 & 0xffffu);
  const int bi0 = 2 + 8 * qp + static_cast<int>(byte_off);
  const int wi0 = bi0 >> 2;
  const uint32_t sh2 = static_cast<uint32_t>(bi0 & 3) * 8u;
  q0 = __funnelshift_r(srow[wi0], srow[wi0 + 1], sh2);
  q1 = __funnelshift_r(srow[wi0 + 1], srow[wi0 + 2], sh2);
}

template <int NP, int S_TPL>
__global__ void __launch_bounds__(128, NP <= 2 ? 4 : 3) hc_down_tc_q8_kernel(
    const GemvArgs a, const float* __restrict__ xn, int ldn, int slot) {
  constexpr int WARPS = 4, M_TILE = 32, THREADS = 128;
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const int M = a.seg[0].rows;
  const int ntiles = (M + M_TILE - 1) / M_TILE;
  const int dn_blks = ntiles * S_TPL;
  if (static_cast<int>(blockIdx.x) >= dn_blks) {
    if (a.nseg < 2) return;
    const int irow = static_cast<int>(blockIdx.x) - dn_blks;
    const GemvSeg& sg = a.seg[1];
    if (irow >= sg.rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(sg.w + static_cast<int64_t>(irow) * sg.row_bytes);
    float acc[4 * NP] = {};
    const int n4 = a.ncols >> 2;
    for (int c4 = tid; c4 < n4; c4 += THREADS) {
      const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wrow + 4 * c4));
      const float w0 = bf16f(wb.x & 0xffffu), w1 = bf16f(wb.x >> 16), w2 = bf16f(wb.y & 0xffffu), w3 = bf16f(wb.y >> 16);
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xn + static_cast<int64_t>(t) * ldn) + c4);
        acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
      }
    }
    __shared__ float ired[WARPS][4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) { const float v = group_sum<32>(acc[t]); if (lane == 0) ired[warp][t] = v; }
    __syncthreads();
    if (tid < 4 * NP && tid < n) sg.y[static_cast<int64_t>(tid) * sg.ldy + irow] = epilogue(sg.epi, ired[0][tid] + ired[1][tid] + ired[2][tid] + ired[3][tid]);
    return;
  }
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL, tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int nb2 = a.ncols / 64, sb0 = ((s * nb2) / S_TPL) * 2, sb1 = (((s + 1) * nb2) / S_TPL) * 2, nsb = sb1 - sb0;
  const int KR = nsb * 32, KRP = KR + 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm) + warp * 8 * 18;
  __half* xsm = reinterpret_cast<__half*>(sm + WARPS * 8 * 18 * sizeof(uint32_t));
  const float* xs0 = xn + static_cast<int64_t>(sb0) * 32;
  {
    float am[4 * NP] = {};
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * ldn) + k4);
        am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0; if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14); inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * ldn) + k4);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
        uint2 ul{*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1)};
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  }
  const int row0 = min(tile * M_TILE + warp * 8, M - 8);
  const int64_t rb = a.seg[0].row_bytes;
  const uint8_t* wbase = a.seg[0].w + static_cast<int64_t>(row0) * rb + static_cast<int64_t>(sb0) * 34;
  int ld_idx[5], ld_w[5]; const uint8_t* ld_row[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int idx = lane + 32 * j; ld_idx[j] = idx;
    const int r = idx / 18; ld_w[j] = idx - r * 18;
    ld_row[j] = (idx < 144) ? (wbase + static_cast<int64_t>(r) * rb) : wbase;
  }
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP;
  const uint32_t rr_boff0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wbase + static_cast<int64_t>(rr) * rb) & 3u);
  float acc[NP][8] = {};
  uint32_t pf[5];
  auto load_pair = [&](int b2) {
    const int off = b2 * 68;
#pragma unroll
    for (int j = 0; j < 5; ++j) if (ld_idx[j] < 144) {
      const uintptr_t addr = reinterpret_cast<uintptr_t>(ld_row[j] + off);
      pf[j] = wld(reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3)) + ld_w[j]);
    }
  };
  const int npairs = nsb >> 1;
  load_pair(0);
#pragma unroll 1
  for (int b2 = 0; b2 < npairs; ++b2) {
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 5; ++j) if (ld_idx[j] < 144) wsm[ld_idx[j]] = pf[j];
    __syncwarp();
    if (b2 + 1 < npairs) load_pair(b2 + 1);
    const uint32_t* srow = wsm + rr * 18;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int base_b = static_cast<int>(rr_boff0) + sub * 34;
      float d; uint32_t q0, q1;
      q8_unpack_qp(srow + (base_b >> 2), static_cast<uint32_t>(base_b & 3), qp, d, q0, q1);
      const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
      q0 ^= 0x80808080u; q1 ^= 0x80808080u;
      Tc2A8 A;
      tc2_prep_a8(A, tc2_code2(q0, 0x4140u, 0x64806480u), tc2_code2(q0, 0x4342u, 0x64806480u),
                  tc2_code2(q1, 0x4140u, 0x64806480u), tc2_code2(q1, 0x4342u, 0x64806480u));
      const int col = 64 * b2 + 32 * sub + 8 * qp;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        Tc2Acc cs_acc; tc2_mma_zero(cs_acc);
        const uint2 bb0 = *reinterpret_cast<const uint2*>(xl + static_cast<int64_t>(8 * p) * KRP + col);
        const uint2 bb1 = *reinterpret_cast<const uint2*>(xl + static_cast<int64_t>(8 * p) * KRP + col + 4);
        tc2_mma2_acc(cs_acc, A, bb0.x, bb0.y, bb1.x, bb1.y);
        float cs[8]; tc2_mma_unpack(cs, cs_acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
  float* ws = g_hc_ws[slot];
  if (qp == 0) {
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i & 4) continue;
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        if (r < M && t < n) ws[(static_cast<int64_t>(s) * (4 * NP) + t) * M + r] = __fmul_rn(acc[p][i] + acc[p][i + 4], scl[t]);
      }
  }
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); is_last = atomicAdd(&g_hc_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1); }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * 4 * NP; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      if (r >= M || t >= n) continue;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * M + r);
      a.seg[0].y[static_cast<int64_t>(t) * a.seg[0].ldy + r] = epilogue(a.seg[0].epi, v);
    }
    if (threadIdx.x == 0) g_hc_cnt[slot][tile] = 0u;
  }
}

template <int NP>
__global__ void __launch_bounds__(256, 2) hc_up_mix_tc_q8_kernel(
    const WindowHeader* hdr, int rows_fallback, const uint8_t* __restrict__ wup, int64_t row_bytes,
    int K, const float* __restrict__ tin, int ldt, const float* __restrict__ xn, int ldn, int H, float* __restrict__ mixed) {
  constexpr int HC = 4, WARPS = 8, THREADS = 256;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP], mw_sm[2][HC][8][4 * NP];
  const int n = active_rows(hdr, rows_fallback, 4 * NP);
  const int npairs = (K / 32) >> 1, KRP = K + 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm) + warp * 8 * 18;
  __half* xsm = reinterpret_cast<__half*>(sm + WARPS * 8 * 18 * sizeof(uint32_t));
  {
    float am[4 * NP] = {};
    for (int k4 = threadIdx.x; k4 < K / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(tin + static_cast<int64_t>(t) * ldt) + k4);
        am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][threadIdx.x]);
      int e = 0; if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[threadIdx.x] = ldexpf(1.f, e - 14); inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < K / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(tin + static_cast<int64_t>(t) * ldt) + k4);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh{*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
        uint2 ul{*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1)};
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  }
  const int wg = warp >> 2, ws_id = warp & 3;
  const int row0 = ws_id * H + static_cast<int>(blockIdx.x) * 16 + wg * 8;
  const uint8_t* wbase = wup + static_cast<int64_t>(row0) * row_bytes;
  int ld_idx[5], ld_w[5]; const uint8_t* ld_row[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int idx = lane + 32 * j; ld_idx[j] = idx;
    const int r = idx / 18; ld_w[j] = idx - r * 18;
    ld_row[j] = (idx < 144) ? (wbase + static_cast<int64_t>(r) * row_bytes) : wbase;
  }
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP;
  const uint32_t rr_boff0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wbase + static_cast<int64_t>(rr) * row_bytes) & 3u);
  float acc[NP][8] = {};
  uint32_t pf[5];
  auto load_pair = [&](int b2) {
    const int off = b2 * 68;
#pragma unroll
    for (int j = 0; j < 5; ++j) if (ld_idx[j] < 144) {
      const uintptr_t addr = reinterpret_cast<uintptr_t>(ld_row[j] + off);
      pf[j] = wld(reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3)) + ld_w[j]);
    }
  };
  load_pair(0);
#pragma unroll 1
  for (int b2 = 0; b2 < npairs; ++b2) {
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 5; ++j) if (ld_idx[j] < 144) wsm[ld_idx[j]] = pf[j];
    __syncwarp();
    if (b2 + 1 < npairs) load_pair(b2 + 1);
    const uint32_t* srow = wsm + rr * 18;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int base_b = static_cast<int>(rr_boff0) + sub * 34;
      float d; uint32_t q0, q1;
      q8_unpack_qp(srow + (base_b >> 2), static_cast<uint32_t>(base_b & 3), qp, d, q0, q1);
      const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
      q0 ^= 0x80808080u; q1 ^= 0x80808080u;
      Tc2A8 A;
      tc2_prep_a8(A, tc2_code2(q0, 0x4140u, 0x64806480u), tc2_code2(q0, 0x4342u, 0x64806480u),
                  tc2_code2(q1, 0x4140u, 0x64806480u), tc2_code2(q1, 0x4342u, 0x64806480u));
      const int col = 64 * b2 + 32 * sub + 8 * qp;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        Tc2Acc cs_acc; tc2_mma_zero(cs_acc);
        const uint2 bb0 = *reinterpret_cast<const uint2*>(xl + static_cast<int64_t>(8 * p) * KRP + col);
        const uint2 bb1 = *reinterpret_cast<const uint2*>(xl + static_cast<int64_t>(8 * p) * KRP + col + 4);
        tc2_mma2_acc(cs_acc, A, bb0.x, bb0.y, bb1.x, bb1.y);
        float cs[8]; tc2_mma_unpack(cs, cs_acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
  if (qp == 0) {
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i & 4) continue;
        const int r = (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        mw_sm[wg][ws_id][r][t] = __fmul_rn(acc[p][i] + acc[p][i + 4], scl[t]);
      }
  }
  __syncthreads();
  const int total_out = 16 * n;
  for (int idx = threadIdx.x; idx < total_out; idx += THREADS) {
    const int t = idx >> 4, li = idx & 15, g = li >> 3, r = li & 7;
    const int gi = static_cast<int>(blockIdx.x) * 16 + li;
    if (gi < H) {
      float m = 0.f;
      const float* xrow = xn + static_cast<int64_t>(t) * ldn;
#pragma unroll
      for (int s = 0; s < HC; ++s) m += sigmoid_f(mw_sm[g][s][r][t]) * __ldg(xrow + static_cast<int64_t>(s) * H + gi);
      mixed[static_cast<int64_t>(t) * H + gi] = m * 0.25f;
    }
  }
}

inline void launch_hc_tc(const GemvArgs& a_down, const uint8_t* wup, int64_t up_row_bytes,
                         const float* nw, float eps, int H, float* rr_out, float* xn, int ldn,
                         const float* tin, int ldt, float* mixed, int rc, cudaStream_t st,
                         bool pre_normed = false) {
  const int T = rc <= 4 ? rc : (rc <= 8 ? 8 : 16);
  const int K_up = a_down.seg[0].rows;
  const int slot = tc2_slot(st);
  if (hc_tc_fp16_on() && rc > 4 && rc <= 8) {
    if (!pre_normed) {
      const dim3 gn(4, static_cast<unsigned>(T));
      hc_norm_fp16_kernel<8><<<gn, 256, 0, st>>>(a_down.hdr, rc, a_down.x, a_down.ldx, nw, eps, H, rr_out, xn, ldn, slot);
    }
    constexpr int S_DN = 16;
    const int dn_grid = (K_up / 32) * S_DN + (a_down.nseg >= 2 ? 4 : 0);  // 160 + 4 = 164 CTAs (0 wave-2 tail!)
    const size_t dn_smem = static_cast<size_t>(8) * static_cast<size_t>(a_down.ncols / S_DN + 8) * sizeof(__half);
    hc_down_tc_fp16_kernel<4, S_DN><<<dn_grid, 128, dn_smem, st>>>(a_down, xn, ldn, slot);

    const int up_grid = H / 16;  // 160 CTAs, WARPS=8, SW-prefetched (11.65 us cold-HBM!)
    const size_t up_smem = static_cast<size_t>(8) * static_cast<size_t>(K_up + 8) * sizeof(__half);
    hc_up_mix_tc_fp16_kernel<8><<<up_grid, 256, up_smem, st>>>(a_down.hdr, rc, wup, up_row_bytes, K_up, tin, ldt, xn, ldn, H, mixed);
    return;
  }

  // Patch 7/10a 22-bit hi+lo native multi-tile R=3,4,8,16
  const int np = rc <= 4 ? 1 : (rc <= 8 ? 2 : 4);
  const dim3 gn(4, static_cast<unsigned>(T));
  if (T == 3) hc_norm_fast_kernel<3><<<gn, 256, 0, st>>>(a_down.hdr, rc, a_down.x, a_down.ldx, nw, eps, H, rr_out, xn, ldn);
  else if (T == 4) hc_norm_fast_kernel<4><<<gn, 256, 0, st>>>(a_down.hdr, rc, a_down.x, a_down.ldx, nw, eps, H, rr_out, xn, ldn);
  else if (T == 8) hc_norm_fast_kernel<8><<<gn, 256, 0, st>>>(a_down.hdr, rc, a_down.x, a_down.ldx, nw, eps, H, rr_out, xn, ldn);
  else hc_norm_fast_kernel<16><<<gn, 256, 0, st>>>(a_down.hdr, rc, a_down.x, a_down.ldx, nw, eps, H, rr_out, xn, ldn);

  if (np <= 2) {
    constexpr int S_DN = 16;
    const int dn_grid = (K_up / 32) * S_DN + (a_down.nseg >= 2 ? 4 : 0);
    const size_t dn_smem = 4 * 8 * 18 * sizeof(uint32_t) + static_cast<size_t>(8 * np) * (640 + 4) * sizeof(__half);
    if (np == 1) hc_down_tc_q8_kernel<1, S_DN><<<dn_grid, 128, dn_smem, st>>>(a_down, xn, ldn, slot);
    else hc_down_tc_q8_kernel<2, S_DN><<<dn_grid, 128, dn_smem, st>>>(a_down, xn, ldn, slot);
  } else {
    // Patch 10f: S_DN=23 -> max_nsb=14 (KR=448), dn_smem=31232B -> 3 CTAs/SM = 240 slots >= 234 CTAs (0 wave-2 tail!)
    constexpr int S_DN16 = 23;
    const int dn_grid = (K_up / 32) * S_DN16 + (a_down.nseg >= 2 ? 4 : 0);
    const int max_nsb = (((a_down.ncols / 64) + S_DN16 - 1) / S_DN16) * 2;
    const size_t dn_smem = 4 * 8 * 18 * sizeof(uint32_t) + static_cast<size_t>(8 * 4) * static_cast<size_t>(max_nsb * 32 + 4) * sizeof(__half);
    hc_down_tc_q8_kernel<4, S_DN16><<<dn_grid, 128, dn_smem, st>>>(a_down, xn, ldn, slot);
  }

  const int up_grid = H / 16;
  const size_t up_smem = 8 * 8 * 18 * sizeof(uint32_t) + static_cast<size_t>(8 * np) * static_cast<size_t>(K_up + 4) * sizeof(__half);
  auto ensure_up_smem = [&](const void* fn, size_t static_smem) {
    if (up_smem + static_smem <= 49152) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone)
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(up_smem));
  };
  constexpr size_t kUpStaticPerNp = (8 * 4 + 2 * 4 + 2 * 4 * 8 * 4) * sizeof(float);  // 1184 B/NP
  if (np == 1) {
    ensure_up_smem(reinterpret_cast<const void*>(&hc_up_mix_tc_q8_kernel<1>), 1 * kUpStaticPerNp);
    hc_up_mix_tc_q8_kernel<1><<<up_grid, 256, up_smem, st>>>(a_down.hdr, rc, wup, up_row_bytes, K_up, tin, ldt, xn, ldn, H, mixed);
  } else if (np == 2) {
    ensure_up_smem(reinterpret_cast<const void*>(&hc_up_mix_tc_q8_kernel<2>), 2 * kUpStaticPerNp);
    hc_up_mix_tc_q8_kernel<2><<<up_grid, 256, up_smem, st>>>(a_down.hdr, rc, wup, up_row_bytes, K_up, tin, ldt, xn, ldn, H, mixed);
  } else {
    ensure_up_smem(reinterpret_cast<const void*>(&hc_up_mix_tc_q8_kernel<4>), 4 * kUpStaticPerNp);
    hc_up_mix_tc_q8_kernel<4><<<up_grid, 256, up_smem, st>>>(a_down.hdr, rc, wup, up_row_bytes, K_up, tin, ldt, xn, ldn, H, mixed);
  }
}

inline void init_device() {
  if (!tc2x::tx_has_tc()) return;
  static std::mutex mu;
  static std::vector<int> devs;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  std::lock_guard<std::mutex> g(mu);
  for (int d : devs) if (d == dev) return;
  devs.push_back(dev);
  // Pre-opt-in extended dynamic SMEM for hc_up_mix_tc_q8_kernel<4> (45824 B dynamic + 4736 B static = 50560 B > 49152 B at K_up = kMaxM)
  // before any CUDA Graph capture can skip cudaFuncSetAttribute.
  constexpr size_t kMaxUpSmem4 =
      8 * 8 * 18 * sizeof(uint32_t) + static_cast<size_t>(8 * 4) * static_cast<size_t>(kMaxM + 4) * sizeof(__half);
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&hc_up_mix_tc_q8_kernel<4>),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMaxUpSmem4));
}

}  // namespace vx::kern::dense::hc_tc
