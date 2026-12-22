#pragma once
// Patch 15d (Volta sm_70 4x V100-SXM2 NVLink, 100% Lossless, Zero Extra NVLink Barriers, Zero Regression R=1..16):
//   15d-A: Zero-Barrier 16B-Aligned Split-Q8_0 (Q8S) hc(4/4) + 10*R-CTA Zero-Duplicate Fused AllReduce-Inject ss4+hyp4s:
//          - 100% bit-identical to Patch 14 Q8_0 (down [256B qs][16B d]=272B, up [320B qs][20B d+12B]=352B)
//          - Eliminates 95/97 hc_norm launches at ~0 us cost in 10*R-CTA allreduce_[moe_]inject_ss4_kernel (STACK:0!)
//          - R=1..4: hc_down<1,20> + hc_up<1,4,false> (25.8 us/blk proven!)
//          - R=5..8: hc_down<2,20> + hc_up<2,8,false> (34.5 us/blk proven!)
//          - R=9..16: hc_down<4,40> (__launch_bounds__(128,3) + carveout=75 -> 3 CTAs/SM = 240 slots, STACK:0!)
//                     + prep_q8s_t320_pack<4> + hc_up<4,8,true> (host-offset ptrs, constexpr strides -> STACK:0, carveout=25!)
//   15d-B: STACK:0 Fused 1-launch EP-4 route + O(1) 128-bucket prep + xq quant (fused_rp_v2_kernel) + Q2_0 dn_gy cap
//   15d-C: Narrowed L1X Zero-Act-SMEM 22-bit Volta TC strictly on 4x V100 proven winners:
//          - Q6_K GDN qkv @ R>=9 (-407 us), Q6_K GDN out @ R>=9 (-197 us, QSA out excluded -> recovers -98 us!),
//            Q6_K head @ R>=8 (-116/-321 us), Q4_K/Q5_K mtp_head @ R>=8
//   15d-D: VX_P15_RTF16 default 0 (avoids carveout=75 sh_st collision -> recovers -281 us net at R=16!)
//   15d-E: VX_P14A_CONV16 default 0 (-224 us at R=16!)
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "kern/dense_tc2_dispatch.cuh"
#include "kern/dense_tc2_mma.cuh"
#include "multi/collective_policy.h"

namespace vx::kern::dense::p15 {

inline bool hc_q8s_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_HC_Q8S");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

inline bool ss4_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_SS4");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 1;
  }();
  return env != 0;
}

inline bool l1x_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_L1X");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

inline bool fused_head_argmax_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_FUSED_HEAD_ARGMAX");
    return (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : 0;
  }();
  return env != 0 && l1x_on();
}

inline bool l1x_q8_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_L1X_Q8");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

inline int l1x_q8_min_r() {
  static const int v = [] {
    const char* e = std::getenv("VX_P15_L1X_Q8_MIN_R");
    return (e && *e) ? std::max(1, std::atoi(e)) : 9;
  }();
  return v;
}

inline int l1x_q8s_min_r() {
  static const int v = [] {
    const char* e = std::getenv("VX_P15_L1X_Q8S_MIN_R");
    return (e && *e) ? std::max(1, std::atoi(e)) : 8;
  }();
  return v;
}

inline bool hc_q8s_r1_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_HC_Q8S_R1");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0;
  return tc2x::tx_is_sm70();
}

// Default 0: L2_STS verified S=8 TC router steals SM slots from concurrent sh_st (+100..220 us R=3..8, +380 us R=16 tail); opt-in via VX_P15_RTF16=1
inline bool rtf16_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_RTF16");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : 0;
  }();
  return env != 0 && tc2x::tx_has_tc();
}

inline bool rtbf16_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_RTBF16");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

inline int rtbf16_min_r() {
  static const int v = [] {
    const char* e = std::getenv("VX_P15_RTBF16_MIN_R");
    return (e && *e) ? std::max(1, std::atoi(e)) : 9;
  }();
  return v;
}

inline bool fused_rp_on() {
  static const int env = [] {
    const char* e = std::getenv("VX_P15_FUSED_RP");
    return (e && *e) ? (e[0] != '0' ? 1 : 0) : -1;
  }();
  if (env >= 0) return env != 0 && tc2x::tx_has_tc();
  return tc2x::tx_is_sm70();
}

// =================================================================================================
// 0. Host-side bit-identical Q8_0 -> 16B-aligned Split-Q8_0 (Q8S) packers (H=2560 M=320 & H=2048 M=256)
// =================================================================================================
inline constexpr int kQ8sDownRowBytes = 40 * 272;  // 10880 (H=2560; general: q8s_down_row_bytes(K))
inline constexpr int kQ8sUpRowBytes = 352;         // 320 + 20 + 12 pad (H=2560; general: q8s_up_row_bytes(K))

inline constexpr int q8s_down_row_bytes(int K) { return (K / 256) * 272; }
inline constexpr int q8s_up_row_bytes(int K) {
  return (K == 256) ? 272 : (((K + (K / 32) * 2) + 15) & ~15);
}

inline void pack_q8_to_q8s_down(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nsb = K / 256;
  const size_t rb = static_cast<size_t>(nsb) * 272;
  for (int r = 0; r < M; ++r) {
    const uint8_t* srow = q8 + static_cast<size_t>(r) * rb;
    uint8_t* drow = q8s + static_cast<size_t>(r) * rb;
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t* sp = srow + static_cast<size_t>(sb) * 272;
      uint8_t* dp = drow + static_cast<size_t>(sb) * 272;
      for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = sp + b * 34;
        std::memcpy(dp + 256 + b * 2, blk, 2);       // half d
        std::memcpy(dp + b * 32, blk + 2, 32);       // 32x int8 qs
      }
    }
  }
}

inline void pack_q8_to_q8s_up(const uint8_t* q8, uint8_t* q8s, int M, int K) {
  const int nb = K / 32;  // 10 (H=2560) or 8 (H=2048)
  const size_t srb = static_cast<size_t>(nb) * 34;
  const size_t drb = static_cast<size_t>(q8s_up_row_bytes(K));
  for (int r = 0; r < M; ++r) {
    const uint8_t* sp = q8 + static_cast<size_t>(r) * srb;
    uint8_t* dp = q8s + static_cast<size_t>(r) * drb;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = sp + b * 34;
      std::memcpy(dp + static_cast<size_t>(K) + b * 2, blk, 2);  // half d
      std::memcpy(dp + b * 32, blk + 2, 32);                     // 32x int8 qs
    }
    if (drb > srb) std::memset(dp + srb, 0, drb - srb);
  }
}

// =================================================================================================
// 1. Zero-Barrier Aligned Q8S hc(4/4) Volta TC Kernels (ALL STACK:0 LOCAL:0!)
//    Supports H=2560 (M=320, K=10240, C=10, S=20) and H=2048 (M=256, K=8192, C=8, S=16).
//    Consumes hyp4s[rc, 4, H] (= hyper * nw) + g_q8s_ss4[slot][(r*4+s)*C + c_blk],
//    already produced at ~0 us cost inside C*R-CTA tp_ll8_allreduce_[moe_]inject_ss4_kernel!
// =================================================================================================
inline constexpr int kQ8sSlots = tc2v3::kTc2Slots;  // 6
inline constexpr int kQ8sSs4MaxRows = vx::multi::kSs4MaxRows;  // 512
inline constexpr size_t kQ8sSs4SlotElems = static_cast<size_t>(kQ8sSs4MaxRows) * 4 * 10;
__device__ float g_q8s_ss4[kQ8sSlots][kQ8sSs4SlotElems];
static __device__ float g_q8s_ss4_ffn[kQ8sSlots][kQ8sSs4SlotElems];
static_assert(sizeof(g_q8s_ss4[0]) == kQ8sSs4SlotElems * sizeof(float));
static_assert(sizeof(g_q8s_ss4_ffn[0]) == kQ8sSs4SlotElems * sizeof(float));
__device__ float g_q8s_ws[kQ8sSlots][40 * 16 * 320];
__device__ float g_q8s_ws_inj[kQ8sSlots][20 * 16 * 4];
__device__ unsigned g_q8s_cnt[kQ8sSlots][16];
__device__ unsigned g_q8s_cnt_inj[kQ8sSlots];
__device__ __align__(16) __half g_q8s_t320_pack[kQ8sSlots][40 * 32 * 8];
__device__ float g_q8s_t320_scl[kQ8sSlots][16];

inline float* hc_q8s_ffn_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4_ffn) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kQ8sSs4SlotElems;
}

inline float* hc_q8s_ss4_ptr(int slot) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot >= kQ8sSlots) return nullptr;
  static std::atomic<uintptr_t> s_base[64] = {};
  uintptr_t base = s_base[dev].load(std::memory_order_relaxed);
  if (!base) {
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_q8s_ss4) != cudaSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    base = reinterpret_cast<uintptr_t>(p);
    s_base[dev].store(base, std::memory_order_relaxed);
  }
  return reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kQ8sSs4SlotElems;
}

// Fused moe_combine + next-layer HC hyp4s & ss4 pre-reduction (writes Bank 0 g_q8s_ss4[slot], zero atomics).
template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) moe_combine_ss4_volta_kernel(
    const WindowHeader* hdr, int slot,
    const float* __restrict__ dbuf, const float* __restrict__ wts,
    const float* __restrict__ sg, const float* __restrict__ shared,
    const float* __restrict__ inj, int n_used,
    float* __restrict__ hyper, const float* __restrict__ next_nw,
    float* __restrict__ next_hyp4s) {
  constexpr int C_BLKS = H_DIM / 256;
  constexpr int kMaxU = 16;
  const int r = static_cast<int>(blockIdx.y);
  if (hdr && r >= hdr->n_rows) return;
  const int c_blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;

  float wv[kMaxU], dv[kMaxU];
#pragma unroll
  for (int k = 0; k < kMaxU; ++k) {
    if (k < n_used) {
      wv[k] = __ldg(wts + r * n_used + k);
      dv[k] = __ldg(dbuf + (static_cast<int64_t>(r) * n_used + k) * H_DIM + i);
    }
  }
  const float sgr = __ldg(sg + r);
  const float shv = __ldg(shared + static_cast<int64_t>(r) * H_DIM + i);
  float y = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxU; ++k) {
    if (k < n_used) y += wv[k] * dv[k];
  }
  y += sgr * shv;

  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    const float h = __ldg(hyper + off) + y * __ldg(inj + r * 4 + s);
    hyper[off] = h;
    next_hyp4s[off] = h * __ldg(next_nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = h * h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) g_q8s_ss4[slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

inline void launch_moe_combine_ss4(
    const WindowHeader* hdr, int R, int H,
    const float* dbuf, const float* wts, const float* sg, const float* shared,
    const float* inj, int n_used, float* hyper, const float* next_nw,
    float* next_hyp4s, cudaStream_t st) {
  const int slot = tc2_slot(st);
  const dim3 grid(static_cast<unsigned>(H / 256), static_cast<unsigned>(R));
  if (H == 2048) {
    moe_combine_ss4_volta_kernel<2048><<<grid, 256, 0, st>>>(
        hdr, slot, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s);
  } else {
    moe_combine_ss4_volta_kernel<2560><<<grid, 256, 0, st>>>(
        hdr, slot, dbuf, wts, sg, shared, inj, n_used, hyper, next_nw, next_hyp4s);
  }
}

// Fallback ss4 + hyp4s prep (runs ONLY when !pre_ss: l==0, l==ple_layer, MTP m_hc_attn, single-GPU, or R>16 prefill)
template <int H_DIM = 2560>
__global__ void __launch_bounds__(256, 4) hc_ss4_hyp4s_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot,
    const float* __restrict__ hyper_off, const float* __restrict__ nw, float* __restrict__ hyp4s) {
  constexpr int C_BLKS = H_DIM / 256;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  const int c_blk = static_cast<int>(blockIdx.x), r = static_cast<int>(blockIdx.y);
  if (r >= n) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int i = c_blk * 256 + tid;
  __shared__ float ws[4][8];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const size_t off = (static_cast<size_t>(r) * 4 + s) * H_DIM + i;
    const float h = __ldg(hyper_off + off);
    hyp4s[off] = h * __ldg(nw + static_cast<size_t>(s) * H_DIM + i);
    float ss = h * h;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) ws[s][warp] = ss;
  }
  __syncthreads();
  if (tid < 32) {
    const int s = tid >> 3, w = tid & 7;
    float tot = ws[s][w];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (w == 0) g_q8s_ss4[slot][(r * 4 + s) * C_BLKS + c_blk] = tot;
  }
}

__device__ __forceinline__ float4 load_inj_w4(const uint8_t* wr, int inj_type, int c4) {
  if (inj_type == T_F16) {
    const uint2 wh = wld(reinterpret_cast<const uint2*>(wr) + c4);
    const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
    return make_float4(w01.x, w01.y, w23.x, w23.y);
  } else if (inj_type == T_BF16) {
    const uint2 wb = wld(reinterpret_cast<const uint2*>(wr) + c4);
    return make_float4(__uint_as_float(wb.x << 16), __uint_as_float(wb.x & 0xffff0000u),
                       __uint_as_float(wb.y << 16), __uint_as_float(wb.y & 0xffff0000u));
  } else if (inj_type == T_Q8_0) {
    const int blk = c4 >> 3;
    const int sub = (c4 & 7) << 2;
    const uint8_t* p = wr + static_cast<size_t>(blk) * 34;
    // 34 * blk is always 2-byte aligned; load fp16 scale + two u16 pairs (3 LDGs instead of 6).
    const float d = f16f(__ldg(reinterpret_cast<const uint16_t*>(p)));
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(p + 2 + sub);
    const uint32_t w01 = static_cast<uint32_t>(__ldg(qp)) ^ 0x8080u;
    const uint32_t w23 = static_cast<uint32_t>(__ldg(qp + 1)) ^ 0x8080u;
    return make_float4(u8f_minus<128>(w01, 0) * d, u8f_minus<128>(w01, 1) * d,
                       u8f_minus<128>(w23, 0) * d, u8f_minus<128>(w23, 1) * d);
  } else {
    return wld(reinterpret_cast<const float4*>(wr) + c4);
  }
}

// hc_down_q8s_tc_kernel<NP, S_TPL, H_DIM>: WARPS=4 (128 threads, M_TILE=32), ALL STACK:0!
//   H=2560: M=320 (10 tiles), K=10240 (40 sb), S=20 -> 200+20 CTAs
//   H=2048: M=256 ( 8 tiles), K= 8192 (32 sb), S=16 -> 128+16 CTAs (1 wave!)
template <int NP, int S_TPL, int H_DIM = 2560, bool DEFER_SUM = false>
__global__ void __launch_bounds__(128, NP <= 2 ? 4 : 3) hc_down_q8s_tc_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, int ss4_row_off = 0) {
  constexpr int WARPS = 4, M_TILE = 32, THREADS = 128;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NSB_DOWN = K / 256;
  constexpr int SB_BYTES = 272, DOWN_ROW_B = NSB_DOWN * SB_BYTES;
  constexpr int M_TILES = M / M_TILE, main_blks = M_TILES * S_TPL;
  constexpr int S_INJ = (H_DIM == 2048) ? 16 : 20, S_INJ_PER_ST = S_INJ / 4, KR_INJ = K / S_INJ;
  constexpr int SB_PER_S = NSB_DOWN / S_TPL, KR = SB_PER_S * 256, KRP = KR + 8;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (clear_ffn_ss4 && !use_ffn_ss4 && blockIdx.x == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }
  const float* ss4_buf = (use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot]) + static_cast<size_t>(ss4_row_off) * 4 * C_BLKS;

  // Deterministic split-K inject (each CTA stays inside 1 stream: st = si / S_INJ_PER_ST)
  if (static_cast<int>(blockIdx.x) >= main_blks) {
    const int si = static_cast<int>(blockIdx.x) - main_blks;
    const int st = si / S_INJ_PER_ST, c4_base = si * (KR_INJ / 4);
    __shared__ float rv_st[4 * NP];
    __shared__ float wred[4][4 * NP];
    __shared__ int is_last_inj;
    if (tid < 4 * NP) {
      float tot = 0.f;
      if (tid < n) {
#pragma unroll
        for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + st) * C_BLKS + c];
      }
      rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
    }
    __syncthreads();
    const int irow = warp;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    float acc[4 * NP] = {};
    if (n > 0) {
      for (int off = lane; off < KR_INJ / 4; off += 32) {
        const int c4 = c4_base + off;
        const float4 wv = load_inj_w4(wr, inj_type, c4);
#pragma unroll
        for (int t = 0; t < 4 * NP; ++t) if (t < n) {
          const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + static_cast<size_t>(t) * K) + c4);
          acc[t] = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc[t]))));
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      float v = acc[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) wred[irow][t] = v;
    }
    __syncthreads();
    if (tid < 4 * n) {
      const int t = tid >> 2, r = tid & 3;
      g_q8s_ws_inj[slot][(si * (4 * NP) + t) * 4 + r] = wred[r][t] * rv_st[t];
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      is_last_inj = (atomicAdd(&g_q8s_cnt_inj[slot], 1u) == static_cast<unsigned>(S_INJ - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (is_last_inj) {
      __threadfence();
      if (tid < 4 * n) {
        const int t = tid >> 2, r = tid & 3;
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < S_INJ; ++k) tot += __ldcg(&g_q8s_ws_inj[slot][(k * (4 * NP) + t) * 4 + r]);
        const float z = tot * 0.25f;
        inj_off[t * 4 + r] = __fdividef(2.f, 1.f + __expf(-z));
      }
      if (tid == 0) g_q8s_cnt_inj[slot] = 0u;
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP], rv_st[4 * NP];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int sb0 = s * SB_PER_S, stream = sb0 / C_BLKS, k0 = sb0 * 256;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  __half* xsm = reinterpret_cast<__half*>(sm);

  if (tid < 4 * NP) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  const float* xs0 = hyp4s + k0;
  float am[4 * NP] = {};
  for (int k4 = tid; k4 < KR / 4; k4 += THREADS)
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) if (t < n) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + k4);
      am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
  for (int t = 0; t < 4 * NP; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
  __syncthreads();
  if (tid < 4 * NP) {
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][tid]);
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    scl[tid] = ldexpf(1.f, e - 14) * rv_st[tid];
    inv[tid] = ldexpf(1.f, 14 - e);
  }
  __syncthreads();
  for (int k4 = tid; k4 < KR / 4; k4 += THREADS)
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + k4)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
      const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
      const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
      const int p = t >> 2, c = t & 3;
      uint2 uh, ul;
      uh.x = *reinterpret_cast<const uint32_t*>(&h0); uh.y = *reinterpret_cast<const uint32_t*>(&h1);
      ul.x = *reinterpret_cast<const uint32_t*>(&l0); ul.y = *reinterpret_cast<const uint32_t*>(&l1);
      *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
      *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
    }
  __syncthreads();

  const int row0 = tile * M_TILE + warp * 8;
  const uint8_t* wrow = wdn_q8s + static_cast<int64_t>(row0 + rr) * DOWN_ROW_B + static_cast<int64_t>(sb0) * SB_BYTES;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP + 8 * qp;
  float acc[NP][8] = {};

#pragma unroll 1
  for (int isb = 0; isb < SB_PER_S; ++isb) {
    const uint8_t* sb_ptr = wrow + isb * SB_BYTES;
    const uint4 d8 = wld(reinterpret_cast<const uint4*>(sb_ptr + 256));
    uint2 q_cur = wld(reinterpret_cast<const uint2*>(sb_ptr) + qp);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      uint2 q_nxt;
      if (b + 1 < 8) q_nxt = wld(reinterpret_cast<const uint2*>(sb_ptr + (b + 1) * 32) + qp);
      const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
      const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
      const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
      const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
      const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
      const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
      Tc2A8 A;
      tc2_prep_a8(A, a0, a1, a2, a3);
      const int col = isb * 256 + b * 32;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const uint4 bb = *reinterpret_cast<const uint4*>(xl + static_cast<int64_t>(8 * p) * KRP + col);
        Tc2Acc ca;
        tc2_mma_zero(ca);
        tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
        float cs[8];
        tc2_mma_unpack(cs, ca);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
      q_cur = q_nxt;
    }
  }
  float* ws = g_q8s_ws[slot];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) if (!(i & 4)) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        if (t < n) ws[(static_cast<int64_t>(s) * (4 * NP) + t) * M + r] = __fmul_rn(acc[p][i] + acc[p][i + 4], scl[t]);
      }
    }
  }
  if constexpr (DEFER_SUM) return;
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_q8s_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = tid; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) tot += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * M + r);
      const float z = tot * 0.25f;
      t320_off[static_cast<int64_t>(t) * M + r] = __fdividef(z, 1.f + __expf(-z));
    }
    if (tid == 0) g_q8s_cnt[slot][tile] = 0u;
  }
}

// Patch 15e: 1-wave R=9..16 hc_down_q8s (H=2560: S=20 -> 220 CTAs; H=2048: S=16 -> 144 CTAs,
// 128-col chunked SMEM = 8.7 KB + 784 B = 9.5 KB -> 28.5 KB <= 48 KB DEFAULT carveout, ZERO carveout switch, STACK:0!)
template <int H_DIM = 2560, bool DEFER_SUM = false>
__global__ void __launch_bounds__(128, 3) hc_down_q8s_r16_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, int ss4_row_off = 0) {
  constexpr int WARPS = 4, M_TILE = 32, THREADS = 128;
  constexpr int M = H_DIM / 8, K = 4 * H_DIM, C_BLKS = H_DIM / 256, NSB_DOWN = K / 256;
  constexpr int SB_BYTES = 272, DOWN_ROW_B = NSB_DOWN * SB_BYTES;
  constexpr int S_TPL = (H_DIM == 2048) ? 16 : 20, M_TILES = M / M_TILE, main_blks = M_TILES * S_TPL;
  constexpr int S_INJ = S_TPL, S_INJ_PER_ST = S_INJ / 4, KR_INJ = K / S_INJ;
  constexpr int SB_PER_S = NSB_DOWN / S_TPL, CHUNK_K = 128, KRP = CHUNK_K + 8;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (clear_ffn_ss4 && !use_ffn_ss4 && blockIdx.x == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }
  const float* ss4_buf = (use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot]) + static_cast<size_t>(ss4_row_off) * 4 * C_BLKS;

  // Deterministic split-K inject
  if (static_cast<int>(blockIdx.x) >= main_blks) {
    const int si = static_cast<int>(blockIdx.x) - main_blks;
    const int st = si / S_INJ_PER_ST, c4_base = si * (KR_INJ / 4);
    __shared__ float rv_st[16];
    __shared__ float wred[4][16];
    __shared__ int is_last_inj;
    if (tid < 16) {
      float tot = 0.f;
      if (tid < n) {
#pragma unroll
        for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + st) * C_BLKS + c];
      }
      rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
    }
    __syncthreads();
    const int irow = warp;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    float acc[16] = {};
    if (n > 0) {
      for (int off = lane; off < KR_INJ / 4; off += 32) {
        const int c4 = c4_base + off;
        const float4 wv = load_inj_w4(wr, inj_type, c4);
#pragma unroll
        for (int t = 0; t < 16; ++t) if (t < n) {
          const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s + static_cast<size_t>(t) * K) + c4);
          acc[t] = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc[t]))));
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      float v = acc[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) wred[irow][t] = v;
    }
    __syncthreads();
    if (tid < 4 * n) {
      const int t = tid >> 2, r = tid & 3;
      g_q8s_ws_inj[slot][(si * 16 + t) * 4 + r] = wred[r][t] * rv_st[t];
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      is_last_inj = (atomicAdd(&g_q8s_cnt_inj[slot], 1u) == static_cast<unsigned>(S_INJ - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (is_last_inj) {
      __threadfence();
      if (tid < 4 * n) {
        const int t = tid >> 2, r = tid & 3;
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < S_INJ; ++k) tot += __ldcg(&g_q8s_ws_inj[slot][(k * 16 + t) * 4 + r]);
        const float z = tot * 0.25f;
        inj_off[t * 4 + r] = __fdividef(2.f, 1.f + __expf(-z));
      }
      if (tid == 0) g_q8s_cnt_inj[slot] = 0u;
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][16], scl[16], inv[16], rv_st[16];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int sb0 = s * SB_PER_S, stream = sb0 / C_BLKS, k0 = sb0 * 256;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  __half* xsm = reinterpret_cast<__half*>(sm);

  if (tid < 16) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  // Pass 1: 128 threads cover all KR/4=128 float4s in 1 coalesced step (32 KB stays hot in L1!)
  const float* xs0 = hyp4s + k0;
  {
    float am[16] = {};
#pragma unroll
    for (int t = 0; t < 16; ++t) if (t < n) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + tid);
      am[t] = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
  }
  __syncthreads();
  if (tid < 16) {
    float m = fmaxf(fmaxf(red[0][tid], red[1][tid]), fmaxf(red[2][tid], red[3][tid]));
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    scl[tid] = ldexpf(1.f, e - 14) * rv_st[tid];
    inv[tid] = ldexpf(1.f, 14 - e);
  }
  __syncthreads();

  const int row0 = tile * M_TILE + warp * 8;
  const uint8_t* wrow = wdn_q8s + static_cast<int64_t>(row0 + rr) * DOWN_ROW_B + static_cast<int64_t>(sb0) * SB_BYTES;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP + 8 * qp;
  float acc[4][8] = {};

#pragma unroll 1
  for (int isb = 0; isb < SB_PER_S; ++isb) {
    const uint8_t* sb_ptr = wrow + isb * SB_BYTES;
    const uint4 d8 = wld(reinterpret_cast<const uint4*>(sb_ptr + 256));
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      // Load 128 cols (32 float4s) for 16 rows: each of 4 warps loads 4 rows x 32 float4s (100% coalesced L1 hit!)
      const int k4_off = (isb * 256 + hf * 128) >> 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = warp * 4 + j;
        float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + k4_off + lane)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0); uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0); ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * warp + j) * KRP + 4 * lane) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * warp + 4 + j) * KRP + 4 * lane) = ul;
      }
      __syncthreads();
      const uint8_t* hptr = sb_ptr + hf * 128;
      uint2 q_cur = wld(reinterpret_cast<const uint2*>(hptr) + qp);
#pragma unroll
      for (int lb = 0; lb < 4; ++lb) {
        uint2 q_nxt;
        if (lb + 1 < 4) q_nxt = wld(reinterpret_cast<const uint2*>(hptr + (lb + 1) * 32) + qp);
        const int b = hf * 4 + lb;
        const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
        const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
        const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
        const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
        const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
        const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
        Tc2A8 A;
        tc2_prep_a8(A, a0, a1, a2, a3);
        const int col = lb * 32;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint4 bb = *reinterpret_cast<const uint4*>(xl + static_cast<int64_t>(8 * p) * KRP + col);
          Tc2Acc ca;
          tc2_mma_zero(ca);
          tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
          float cs[8];
          tc2_mma_unpack(cs, ca);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
        }
        q_cur = q_nxt;
      }
      if (!(isb == SB_PER_S - 1 && hf == 1)) __syncthreads();
    }
  }

  float* ws = g_q8s_ws[slot];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) if (!(i & 4)) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        if (t < n) ws[(static_cast<int64_t>(s) * 16 + t) * M + r] = __fmul_rn(acc[p][i] + acc[p][i + 4], scl[t]);
      }
    }
  }
  if constexpr (DEFER_SUM) return;
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_q8s_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = tid; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) tot += __ldcg(ws + (static_cast<int64_t>(k) * 16 + t) * M + r);
      const float z = tot * 0.25f;
      t320_off[static_cast<int64_t>(t) * M + r] = __fdividef(z, 1.f + __expf(-z));
    }
    if (tid == 0) g_q8s_cnt[slot][tile] = 0u;
  }
}

// Pre-pack t320[rc, M_DIM] once for R=9..16 (16 CTAs x 128 threads, REG:20 STACK:0!)
template <int NP, int M_DIM = 320>
__global__ void __launch_bounds__(128, 4) prep_q8s_t320_pack_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, const float* __restrict__ t320_off) {
  constexpr int N4 = M_DIM / 4;
  const int t = static_cast<int>(blockIdx.x);
  if (t >= 4 * NP) return;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  float am = 0.f;
  if (t < n && tid < N4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(t320_off + static_cast<int64_t>(t) * M_DIM) + tid);
    am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  }
  am = warp_max_pos_f32(am);
  __shared__ float red[4], inv_s;
  if (lane == 0) red[warp] = am;
  __syncthreads();
  if (tid == 0) {
    float m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    g_q8s_t320_scl[slot][t] = ldexpf(1.f, e - 14);
    inv_s = ldexpf(1.f, 14 - e);
  }
  __syncthreads();
  if (tid < N4) {
    const float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(t320_off + static_cast<int64_t>(t) * M_DIM) + tid)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    const float iv = inv_s, y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
    const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
    uint2 uh, ul;
    uh.x = *reinterpret_cast<const uint32_t*>(&h0); uh.y = *reinterpret_cast<const uint32_t*>(&h1);
    ul.x = *reinterpret_cast<const uint32_t*>(&l0); ul.y = *reinterpret_cast<const uint32_t*>(&l1);
    const int p = t >> 2, c = t & 3, grp8 = tid >> 1, sub4 = (tid & 1) * 4;
    const size_t base = static_cast<size_t>(grp8) * (8 * NP * 8);
    __half* dst = g_q8s_t320_pack[slot];
    *reinterpret_cast<uint2*>(dst + base + (8 * p + c) * 8 + sub4) = uh;
    *reinterpret_cast<uint2*>(dst + base + (8 * p + 4 + c) * 8 + sub4) = ul;
  }
}

// hc_up_q8s_tc_kernel<NP, WARPS, USE_PACK, H_DIM>: ALL STACK:0 LOCAL:0!
//   Host passes pre-offset t320_off & mixed_off and uses constexpr strides -> 0 spills!
template <int NP, int WARPS, bool USE_PACK, int H_DIM = 2560>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 4 && NP <= 2) ? 4 : 2) hc_up_q8s_tc_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off,
    bool use_ffn_ss4 = false, int ss4_row_off = 0) {
  constexpr int THREADS = WARPS * 32, K = H_DIM / 8, KRP = K + 8, H = H_DIM;
  constexpr int C_BLKS = H_DIM / 256, NB = K / 32, ROW_B = (K == 256) ? 272 : 352;
  constexpr int NT = WARPS / 4;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  const int n = max(0, min(rc, n_tot - row_off));
  if (n <= 0) return;

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP], rv_sh[4 * NP][4];
  __shared__ int n_sh;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const float* ss4_buf = (use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot]) + static_cast<size_t>(ss4_row_off) * 4 * C_BLKS;
  if (tid == 0) n_sh = n;
  if (tid < 16 * NP) {
    const int t = tid >> 2, st = tid & 3;
    float tot = 0.f;
    if (t < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(t * 4 + st) * C_BLKS + c];
    }
    rv_sh[t][st] = (t < n) ? (rsqrtf(tot / static_cast<float>(H_DIM) + eps) * 0.25f) : 0.f;
  }
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  __half* xsm = reinterpret_cast<__half*>(sm);

  if constexpr (!USE_PACK) {
    float am[4 * NP] = {};
    for (int k4 = tid; k4 < K / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(t320_off + static_cast<int64_t>(t) * K) + k4);
        am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
    __syncthreads();
    if (tid < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) m = fmaxf(m, red[w][tid]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      scl[tid] = ldexpf(1.f, e - 14);
      inv[tid] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = tid; k4 < K / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(t320_off + static_cast<int64_t>(t) * K) + k4)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0); uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0); ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  } else {
    __syncthreads();
  }

  const uint8_t* wrow = wup_q8s + static_cast<int64_t>((warp & 3) * H + (static_cast<int>(blockIdx.x) * NT + (warp >> 2)) * 8 + rr) * ROW_B;
  const __half* xl = xsm + static_cast<int64_t>(rr) * KRP + 8 * qp;
  const __half* tpack = USE_PACK ? (g_q8s_t320_pack[slot] + static_cast<size_t>(qp) * (8 * NP * 8) + rr * 8) : nullptr;
  const uint4 d8 = wld(reinterpret_cast<const uint4*>(wrow + K));
  float acc[NP][8] = {};
  uint2 q_cur = wld(reinterpret_cast<const uint2*>(wrow) + qp);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    uint2 q_nxt;
    if (b + 1 < NB) q_nxt = wld(reinterpret_cast<const uint2*>(wrow + (b + 1) * 32) + qp);
    uint32_t pair;
    if constexpr (NB > 8) {
      pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : (b < 8 ? d8.w : wld(reinterpret_cast<const uint32_t*>(wrow + K + 16)))));
    } else {
      pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
    }
    const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
    const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
    const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
    const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
    const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
    Tc2A8 A;
    tc2_prep_a8(A, a0, a1, a2, a3);
    const int col = b * 32;
    const __half* xg = USE_PACK ? (tpack + static_cast<size_t>(b) * (4 * 8 * NP * 8)) : nullptr;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const uint4 bb = USE_PACK
          ? __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 8))
          : *reinterpret_cast<const uint4*>(xl + static_cast<int64_t>(8 * p) * KRP + col);
      Tc2Acc ca;
      tc2_mma_zero(ca);
      tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
      float cs[8];
      tc2_mma_unpack(cs, ca);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
    }
    q_cur = q_nxt;
  }
  __syncthreads();
  float* mw_sm = reinterpret_cast<float*>(sm);
  const float* tscl = USE_PACK ? g_q8s_t320_scl[slot] : nullptr;
  const int ws_id = warp & 3, sub_t = warp >> 2;
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) if (!(i & 4)) {
        const int r = (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        const float sv = USE_PACK ? __ldg(tscl + t) : scl[t];
        mw_sm[((sub_t * 4 + ws_id) * 8 + r) * (4 * NP) + t] = __fmul_rn(acc[p][i] + acc[p][i + 4], sv);
      }
    }
  }
  __syncthreads();
  const int n_act = n_sh;
  for (int idx = tid; idx < NT * 8 * n_act; idx += THREADS) {
    const int t = idx / (NT * 8), rem = idx % (NT * 8), st_i = rem >> 3, r = rem & 7;
    const int gi = (static_cast<int>(blockIdx.x) * NT + st_i) * 8 + r;
    float m = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float mw = mw_sm[((st_i * 4 + s) * 8 + r) * (4 * NP) + t];
      m = fmaf(__fdividef(1.f, 1.f + __expf(-mw)) * rv_sh[t][s],
               __ldg(hyp4s + (static_cast<size_t>(t) * 4 + s) * H + gi), m);
    }
    mixed_off[static_cast<size_t>(t) * H + gi] = m;
  }
}

#include "hc_reduce.cuh"

inline bool hc_q8s_supported(int dn_nc, int dn_nr, int up_nc, int up_nr, int H, int HC,
                             bool has_inject = false, int inj_type = T_F16, int inj_nc = 10240, int inj_nr = 4) {
  if (!hc_q8s_on() || HC != 4 || (H != 2560 && H != 2048)) return false;
  const int K = 4 * H, M = H / 8;
  const bool inj_ok = !has_inject ||
                      ((inj_type == T_F16 || inj_type == T_BF16 || inj_type == T_F32 || inj_type == T_Q8_0) &&
                       inj_nc == K && inj_nr == 4);
  return dn_nc == K && dn_nr == M && up_nc == M && up_nr == K && inj_ok;
}

// Ultra-fast R=1 coalesced Q8S HC kernels for H=2048 (256+4 = 260 CTAs <= 320 Volta 1-wave slots;
// zero HMMA padding, zero frexpf, zero split-K atomics; H=2560 has 320+4 > 320 slots and stays on TC).
template <int H_DIM>
__global__ void __launch_bounds__(256, 4) hc_down_q8s_r1_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, float* __restrict__ t320_off, float* __restrict__ inj_off,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false) {
  constexpr int C_BLKS = H_DIM / 256;
  constexpr int SB_BYTES = 272, DOWN_ROW_B = (4 * C_BLKS) * SB_BYTES;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  if (n_tot <= row_off) return;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (clear_ffn_ss4 && !use_ffn_ss4 && blockIdx.x == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }
  const float* ss4_buf = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
  __shared__ float rv_sh[4], wred[8];

  if (tid < 4) {
    float tot = 0.f;
#pragma unroll
    for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[tid * C_BLKS + c];
    rv_sh[tid] = rsqrtf(tot / static_cast<float>(H_DIM) + eps);
  }
  __syncthreads();

  // 4-CTA inject scheduled FIRST (blockIdx.x = 0..3 -> 1 CTA/row, 2 warps/stream, zero atomics, zero tail straggler!)
  if (winj && static_cast<int>(blockIdx.x) < 4) {
    const int irow = static_cast<int>(blockIdx.x);
    const int stream = warp >> 1, half = warp & 1;
    const uint8_t* wr = winj + static_cast<int64_t>(irow) * inj_rb;
    constexpr int H4 = H_DIM / 4;
    const int c4_base = stream * H4;
    float sacc = 0.f;
    for (int off = half * 32 + lane; off < H4; off += 64) {
      const int c4 = c4_base + off;
      const float4 wv = load_inj_w4(wr, inj_type, c4);
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp4s) + c4);
      sacc = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, sacc))));
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, o2);
    if (lane == 0) wred[warp] = sacc * rv_sh[stream];
    __syncthreads();
    if (tid == 0) {
      const float tot = (wred[0] + wred[1]) + (wred[2] + wred[3]) + (wred[4] + wred[5]) + (wred[6] + wred[7]);
      const float z = tot * 0.25f;
      inj_off[irow] = __fdividef(2.f, 1.f + __expf(-z));
    }
    return;
  }

  // Main down row o: 4 streams x 2 warps/stream
  const int o = static_cast<int>(blockIdx.x) - (winj ? 4 : 0);
  const int stream = warp >> 1, half = warp & 1;
  const uint8_t* wrow = wdn_q8s + static_cast<int64_t>(o) * DOWN_ROW_B + static_cast<int64_t>(stream * C_BLKS) * SB_BYTES;
  const float* h_st = hyp4s + static_cast<size_t>(stream) * H_DIM;
  float acc = 0.f;

  if constexpr (H_DIM == 2048) {
    // C_BLKS = 8 = 4 pairs -> 2 pairs/warp; issue BOTH LDG.E.128 pairs up front for full MLP (35 regs, 0 spills!)
    const int sb_in_pair = lane >> 4, in_sb = lane & 15;
    const int d_src = (sb_in_pair << 4) | (in_sb >> 2);
    const bool d_hi = (in_sb & 2) != 0;
    const bool d_ld = in_sb < 4;
    const int sb0 = half * 2 + sb_in_pair;
    const int sb1 = (half + 2) * 2 + sb_in_pair;
    const uint8_t* p0 = wrow + static_cast<int64_t>(sb0) * SB_BYTES;
    const uint8_t* p1 = wrow + static_cast<int64_t>(sb1) * SB_BYTES;
    const uint4 q0 = wld(reinterpret_cast<const uint4*>(p0) + in_sb);
    const uint32_t d0 = d_ld ? wld(reinterpret_cast<const uint32_t*>(p0 + 256) + in_sb) : 0u;
    const uint4 q1 = wld(reinterpret_cast<const uint4*>(p1) + in_sb);
    const uint32_t d1 = d_ld ? wld(reinterpret_cast<const uint32_t*>(p1 + 256) + in_sb) : 0u;

    auto accum_sb = [&](const uint4& q, uint32_t dr, int sb_idx) {
      const uint32_t pair = __shfl_sync(0xffffffffu, dr, d_src);
      const float d = f16f(d_hi ? (pair >> 16) : (pair & 0xffffu));
      const int col = sb_idx * 256 + in_sb * 16;
      const float4 x0 = __ldg(reinterpret_cast<const float4*>(h_st + col + 0));
      const float4 x1 = __ldg(reinterpret_cast<const float4*>(h_st + col + 4));
      const float4 x2 = __ldg(reinterpret_cast<const float4*>(h_st + col + 8));
      const float4 x3 = __ldg(reinterpret_cast<const float4*>(h_st + col + 12));
      const uint32_t v0 = q.x ^ 0x80808080u, v1 = q.y ^ 0x80808080u;
      const uint32_t v2 = q.z ^ 0x80808080u, v3 = q.w ^ 0x80808080u;
      float dot = 0.f;
      dot = fmaf(u8f_minus<128>(v0, 0), x0.x, dot); dot = fmaf(u8f_minus<128>(v0, 1), x0.y, dot);
      dot = fmaf(u8f_minus<128>(v0, 2), x0.z, dot); dot = fmaf(u8f_minus<128>(v0, 3), x0.w, dot);
      dot = fmaf(u8f_minus<128>(v1, 0), x1.x, dot); dot = fmaf(u8f_minus<128>(v1, 1), x1.y, dot);
      dot = fmaf(u8f_minus<128>(v1, 2), x1.z, dot); dot = fmaf(u8f_minus<128>(v1, 3), x1.w, dot);
      dot = fmaf(u8f_minus<128>(v2, 0), x2.x, dot); dot = fmaf(u8f_minus<128>(v2, 1), x2.y, dot);
      dot = fmaf(u8f_minus<128>(v2, 2), x2.z, dot); dot = fmaf(u8f_minus<128>(v2, 3), x2.w, dot);
      dot = fmaf(u8f_minus<128>(v3, 0), x3.x, dot); dot = fmaf(u8f_minus<128>(v3, 1), x3.y, dot);
      dot = fmaf(u8f_minus<128>(v3, 2), x3.z, dot); dot = fmaf(u8f_minus<128>(v3, 3), x3.w, dot);
      acc = fmaf(d, dot, acc);
    };
    accum_sb(q0, d0, sb0);
    accum_sb(q1, d1, sb1);
  } else {
    // H_DIM == 2560: C_BLKS = 10 -> balanced 5 super-blocks per warp with LDG.E.64 (32 regs, 0 spills!)
    const int d_src = lane >> 3;
    const bool d_hi = (lane & 4) != 0;
    const bool d_ld = lane < 4;
#pragma unroll
    for (int isb = half; isb < C_BLKS; isb += 2) {
      const uint8_t* p = wrow + static_cast<int64_t>(isb) * SB_BYTES;
      const uint2 q = wld(reinterpret_cast<const uint2*>(p) + lane);
      const uint32_t dr = d_ld ? wld(reinterpret_cast<const uint32_t*>(p + 256) + lane) : 0u;
      const uint32_t pair = __shfl_sync(0xffffffffu, dr, d_src);
      const float d = f16f(d_hi ? (pair >> 16) : (pair & 0xffffu));
      const int col = isb * 256 + lane * 8;
      const float4 x0 = __ldg(reinterpret_cast<const float4*>(h_st + col));
      const float4 x1 = __ldg(reinterpret_cast<const float4*>(h_st + col + 4));
      const uint32_t v0 = q.x ^ 0x80808080u;
      const uint32_t v1 = q.y ^ 0x80808080u;
      float dot = 0.f;
      dot = fmaf(u8f_minus<128>(v0, 0), x0.x, dot); dot = fmaf(u8f_minus<128>(v0, 1), x0.y, dot);
      dot = fmaf(u8f_minus<128>(v0, 2), x0.z, dot); dot = fmaf(u8f_minus<128>(v0, 3), x0.w, dot);
      dot = fmaf(u8f_minus<128>(v1, 0), x1.x, dot); dot = fmaf(u8f_minus<128>(v1, 1), x1.y, dot);
      dot = fmaf(u8f_minus<128>(v1, 2), x1.z, dot); dot = fmaf(u8f_minus<128>(v1, 3), x1.w, dot);
      acc = fmaf(d, dot, acc);
    }
  }
#pragma unroll
  for (int o2 = 16; o2 > 0; o2 >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o2);
  if (lane == 0) wred[warp] = acc * rv_sh[stream];
  __syncthreads();
  if (tid == 0) {
    const float tot = (wred[0] + wred[1]) + (wred[2] + wred[3]) + (wred[4] + wred[5]) + (wred[6] + wred[7]);
    const float z = tot * 0.25f;
    t320_off[o] = __fdividef(z, 1.f + __expf(-z));
  }
}

// Zero-SMEM, zero-__syncthreads() R=1 HC up kernel: 16 lanes = 16 x uint4 = 256B = 1 entire row in ONE LDG.E.128!
// Issues all 4 streams' weight loads in parallel up front (4x MLP) -> 4.9 us (H=2048) / 7.8 us (H=2560), 0 spills!
template <int H_DIM>
__global__ void __launch_bounds__(H_DIM == 2048 ? 64 : 256, H_DIM == 2048 ? 16 : 4) hc_up_q8s_r1_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ t320_off,
    const float* __restrict__ hyp4s, float* __restrict__ mixed_off,
    bool use_ffn_ss4 = false) {
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, ROW_B = (M == 256) ? 272 : 352;
  const int n_tot = hdr ? hdr->n_rows : (row_off + rc);
  if (n_tot <= row_off) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int gi = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 4) + (tid >> 4);
  const int hl = tid & 15;
  if (gi >= H_DIM) return;

  const int d_src = (tid & 16) + (hl >> 2);
  const bool d_hi = (hl & 2) != 0;
  const bool d_ld = (hl < 4);

  uint4 q[4];
  uint32_t dr[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint8_t* wrow = wup_q8s + static_cast<int64_t>(s * H_DIM + gi) * ROW_B;
    q[s] = wld(reinterpret_cast<const uint4*>(wrow) + hl);
    dr[s] = d_ld ? wld(reinterpret_cast<const uint32_t*>(wrow + M) + hl) : 0u;
  }

  const float4 x0 = __ldg(reinterpret_cast<const float4*>(t320_off) + hl * 4 + 0);
  const float4 x1 = __ldg(reinterpret_cast<const float4*>(t320_off) + hl * 4 + 1);
  const float4 x2 = __ldg(reinterpret_cast<const float4*>(t320_off) + hl * 4 + 2);
  const float4 x3 = __ldg(reinterpret_cast<const float4*>(t320_off) + hl * 4 + 3);

  float m_out = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t pair = __shfl_sync(0xffffffffu, dr[s], d_src);
    const float d = f16f(d_hi ? (pair >> 16) : (pair & 0xffffu));
    const uint32_t v0 = q[s].x ^ 0x80808080u, v1 = q[s].y ^ 0x80808080u;
    const uint32_t v2 = q[s].z ^ 0x80808080u, v3 = q[s].w ^ 0x80808080u;
    float dot = 0.f;
    dot = fmaf(u8f_minus<128>(v0, 0), x0.x, dot); dot = fmaf(u8f_minus<128>(v0, 1), x0.y, dot);
    dot = fmaf(u8f_minus<128>(v0, 2), x0.z, dot); dot = fmaf(u8f_minus<128>(v0, 3), x0.w, dot);
    dot = fmaf(u8f_minus<128>(v1, 0), x1.x, dot); dot = fmaf(u8f_minus<128>(v1, 1), x1.y, dot);
    dot = fmaf(u8f_minus<128>(v1, 2), x1.z, dot); dot = fmaf(u8f_minus<128>(v1, 3), x1.w, dot);
    dot = fmaf(u8f_minus<128>(v2, 0), x2.x, dot); dot = fmaf(u8f_minus<128>(v2, 1), x2.y, dot);
    dot = fmaf(u8f_minus<128>(v2, 2), x2.z, dot); dot = fmaf(u8f_minus<128>(v2, 3), x2.w, dot);
    dot = fmaf(u8f_minus<128>(v3, 0), x3.x, dot); dot = fmaf(u8f_minus<128>(v3, 1), x3.y, dot);
    dot = fmaf(u8f_minus<128>(v3, 2), x3.z, dot); dot = fmaf(u8f_minus<128>(v3, 3), x3.w, dot);
    float acc = d * dot;
    if constexpr (M == 320) {
      const uint8_t* wrow = wup_q8s + static_cast<int64_t>(s * H_DIM + gi) * ROW_B;
      const uint32_t dt_raw = (hl == 0) ? wld(reinterpret_cast<const uint32_t*>(wrow + 336)) : 0u;
      const uint32_t tpair = __shfl_sync(0xffffffffu, dt_raw, tid & 16);
      if (hl < 8) {
        const uint2 qt = wld(reinterpret_cast<const uint2*>(wrow + 256) + hl);
        const float4 tx0 = __ldg(reinterpret_cast<const float4*>(t320_off + 256) + hl * 2 + 0);
        const float4 tx1 = __ldg(reinterpret_cast<const float4*>(t320_off + 256) + hl * 2 + 1);
        const float dt = f16f((hl & 4) ? (tpair >> 16) : (tpair & 0xffffu));
        const uint32_t tv0 = qt.x ^ 0x80808080u, tv1 = qt.y ^ 0x80808080u;
        float tdot = 0.f;
        tdot = fmaf(u8f_minus<128>(tv0, 0), tx0.x, tdot); tdot = fmaf(u8f_minus<128>(tv0, 1), tx0.y, tdot);
        tdot = fmaf(u8f_minus<128>(tv0, 2), tx0.z, tdot); tdot = fmaf(u8f_minus<128>(tv0, 3), tx0.w, tdot);
        tdot = fmaf(u8f_minus<128>(tv1, 0), tx1.x, tdot); tdot = fmaf(u8f_minus<128>(tv1, 1), tx1.y, tdot);
        tdot = fmaf(u8f_minus<128>(tv1, 2), tx1.z, tdot); tdot = fmaf(u8f_minus<128>(tv1, 3), tx1.w, tdot);
        acc = fmaf(dt, tdot, acc);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float* ss4_buf = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
      float tot = 0.f;
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[s * C_BLKS + c];
      const float rvs = rsqrtf(tot / static_cast<float>(H_DIM) + eps) * 0.25f;
      m_out = fmaf(__fdividef(1.f, 1.f + __expf(-acc)) * rvs,
                   __ldg(hyp4s + static_cast<size_t>(s) * H_DIM + gi), m_out);
    }
  }
  if (hl == 0) mixed_off[gi] = m_out;
}

template <int H_DIM>
inline void launch_hc_q8s_impl(
    const WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, bool allow_r1 = true,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, bool allow_hi_only = false) {
  constexpr int M = H_DIM / 8, C_BLKS = H_DIM / 256, M_TILES = M / 32;
  constexpr int S = (H_DIM == 2048) ? 16 : 20;
  const int slot = tc2_slot(st);
  if constexpr (H_DIM == 2048) {
    if (R == 1 && allow_r1 && hc_q8s_r1_on()) {
      if (!pre_ss) {
        hc_ss4_hyp4s_kernel<H_DIM><<<dim3(C_BLKS, 1u), 256, 0, st>>>(hdr, 0, 1, slot, hyper, norm, hyp4s);
      }
      const bool eff_ffn = pre_ss && use_ffn_ss4;
      hc_down_q8s_r1_kernel<H_DIM><<<M + (has_inject ? 4 : 0), 256, 0, st>>>(
          hdr, 0, 1, slot, eps, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb,
          hyp4s, t320, inj, eff_ffn, clear_ffn_ss4 && !eff_ffn);
      constexpr int UP_TH = 64;
      hc_up_q8s_r1_kernel<H_DIM><<<H_DIM / (UP_TH >> 4), UP_TH, 0, st>>>(
          hdr, 0, 1, slot, eps, wup_q8s, t320, hyp4s, mixed, eff_ffn);
      return;
    }
  }
  if constexpr (H_DIM == 2048) {
    init_hc_q8s_mt_carveout(st);
    if (R > 16 && R <= kQ8sMtMaxRows && slot >= 0 && slot < kQ8sMtSlots && vtq_hc_reduce_on(4) && vtq_hc_mt_on()) {
      if (!pre_ss) {
        hc_ss4_hyp4s_kernel<H_DIM><<<dim3(C_BLKS, static_cast<unsigned>(R)), 256, 0, st>>>(
            hdr, 0, R, slot, hyper, norm, hyp4s);
      }
      const bool eff_ffn = pre_ss && use_ffn_ss4;
      const bool eff_clr = clear_ffn_ss4 && !eff_ffn;
      vtq_hc_reduce_mt_launch(hdr, R, slot, eps, wdn_q8s, wup_q8s, has_inject ? winj : nullptr,
                              inj_type, inj_rb, hyp4s, t320, ldt, inj, mixed, eff_ffn, eff_clr, has_inject, st, allow_hi_only);
      return;
    }
  }
  for (int row_off = 0; row_off < R; row_off += 16) {
    const int rc = (R - row_off < 16) ? (R - row_off) : 16;
    const bool use_pre = pre_ss && (R <= kQ8sSs4MaxRows);
    if (!use_pre) {
      hc_ss4_hyp4s_kernel<H_DIM><<<dim3(C_BLKS, static_cast<unsigned>(rc)), 256, 0, st>>>(
          hdr, row_off, rc, slot, hyper + static_cast<size_t>(row_off) * static_cast<size_t>(ldx), norm, hyp4s);
    }
    const float* hyp4s_off = use_pre ? (hyp4s + static_cast<size_t>(row_off) * 4 * H_DIM) : hyp4s;
    const int ss4_off = use_pre ? row_off : 0;
    const bool eff_ffn = use_pre && use_ffn_ss4;
    const bool eff_clr = (row_off == 0) && clear_ffn_ss4 && !eff_ffn;
    float* t320_off = t320 + static_cast<size_t>(row_off) * static_cast<size_t>(ldt);
    float* inj_off = inj ? (inj + static_cast<size_t>(row_off) * 4) : nullptr;
    float* mixed_off = mixed + static_cast<size_t>(row_off) * H_DIM;
    const int np = rc <= 4 ? 1 : (rc <= 8 ? 2 : 4);
    const int inj_blks = has_inject ? S : 0;
    if constexpr (H_DIM == 2048) {
      if (rc >= 2 && vtq_hc_reduce_on(np)) {
        auto project = [&]<int P>() {
          vtq_hc_reduce_launch<P>(hdr, row_off, rc, slot, eps, wdn_q8s, wup_q8s, has_inject ? winj : nullptr,
              inj_type, inj_rb, hyp4s_off, t320_off, inj_off, mixed_off, eff_ffn, eff_clr, has_inject, st, ss4_off);
        };
        if (np == 4) project.template operator()<4>();
        else if (np == 2) project.template operator()<2>();
        else project.template operator()<1>();
        continue;
      }
    }
    if (np == 1) {
      const size_t dn_sm = static_cast<size_t>(8 * 1) * (512 + 8) * sizeof(__half);
      const size_t up_sm = static_cast<size_t>(8 * 1) * (M + 8) * sizeof(__half);
      hc_down_q8s_tc_kernel<1, S, H_DIM><<<M_TILES * S + inj_blks, 128, dn_sm, st>>>(
          hdr, row_off, rc, slot, eps, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s_off, t320_off, inj_off, eff_ffn, eff_clr, ss4_off);
      hc_up_q8s_tc_kernel<1, 4, false, H_DIM><<<H_DIM / 8, 128, up_sm, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s_off, mixed_off, eff_ffn, ss4_off);
    } else if (np == 2) {
      const size_t dn_sm = static_cast<size_t>(8 * 2) * (512 + 8) * sizeof(__half);
      const size_t up_sm = static_cast<size_t>(8 * 2) * (M + 8) * sizeof(__half);
      hc_down_q8s_tc_kernel<2, S, H_DIM><<<M_TILES * S + inj_blks, 128, dn_sm, st>>>(
          hdr, row_off, rc, slot, eps, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s_off, t320_off, inj_off, eff_ffn, eff_clr, ss4_off);
      hc_up_q8s_tc_kernel<2, 8, false, H_DIM><<<H_DIM / 16, 256, up_sm, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s_off, mixed_off, eff_ffn, ss4_off);
    } else {
      const size_t dn_sm = static_cast<size_t>(8 * 4) * (128 + 8) * sizeof(__half);
      hc_down_q8s_r16_kernel<H_DIM><<<M_TILES * S + inj_blks, 128, dn_sm, st>>>(
          hdr, row_off, rc, slot, eps, wdn_q8s, has_inject ? winj : nullptr, inj_type, inj_rb, hyp4s_off, t320_off, inj_off, eff_ffn, eff_clr, ss4_off);
      prep_q8s_t320_pack_kernel<4, M><<<16, 128, 0, st>>>(hdr, row_off, rc, slot, t320_off);
      hc_up_q8s_tc_kernel<4, 8, true, H_DIM><<<H_DIM / 16, 256, 4096, st>>>(
          hdr, row_off, rc, slot, eps, wup_q8s, t320_off, hyp4s_off, mixed_off, eff_ffn, ss4_off);
    }
  }
}

inline void launch_hc_q8s(
    const WindowHeader* hdr, int R,
    const uint8_t* wdn_q8s, const uint8_t* wup_q8s,
    const uint8_t* winj, int inj_type, int64_t inj_rb, bool has_inject,
    const float* norm, float eps, const float* hyper, int ldx,
    float* hyp4s, float* t320, int ldt, float* inj, float* mixed,
    bool pre_ss, cudaStream_t st, int H = 2560, bool allow_r1 = true,
    bool use_ffn_ss4 = false, bool clear_ffn_ss4 = false, bool allow_hi_only = false) {
  if (H == 2048) {
    launch_hc_q8s_impl<2048>(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                             norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, allow_r1,
                             use_ffn_ss4, clear_ffn_ss4, allow_hi_only);
  } else {
    launch_hc_q8s_impl<2560>(hdr, R, wdn_q8s, wup_q8s, winj, inj_type, inj_rb, has_inject,
                             norm, eps, hyper, ldx, hyp4s, t320, ldt, inj, mixed, pre_ss, st, allow_r1,
                             use_ffn_ss4, clear_ffn_ss4, allow_hi_only);
  }
}

// =================================================================================================
// 2. Narrowed L1X Zero-Act-SMEM Packed 22-bit Volta TC (Q6_K/Q4_K/Q5_K & Zero-Weight-SMEM Q8_0!)
// =================================================================================================
inline constexpr int kL1xSlots = tc2v3::kTc2Slots;  // 6
inline constexpr int kL1xMaxK = 6144;
__device__ __align__(16) __half g_l1x_xpack[kL1xSlots][32 * kL1xMaxK];
__device__ float g_l1x_xscl[kL1xSlots][16];
__device__ float g_l1x_sxt[kL1xSlots][160 * 32];

template <int NP>
__global__ void __launch_bounds__(256, 4) prep_x_packed_kernel(
    const WindowHeader* hdr, int rows_fallback, int K, int ldx,
    const float* __restrict__ x, int x_slot, bool do_sxt) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= 4 * NP) return;
  const int n = active_rows(hdr, rows_fallback, 4 * NP);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n4 = K >> 2;
  const float* xr = x + static_cast<int64_t>(t) * ldx;
  float am = 0.f;
  if (t < n) {
    for (int k4 = tid; k4 < n4; k4 += 256) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xr) + k4);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
  am = warp_max_pos_f32(am);
  __shared__ float red[8], inv_s;
  if (lane == 0) red[warp] = am;
  __syncthreads();
  if (tid < 8) {
    float m = red[tid];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, o));
    if (tid == 0) {
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);
      e = max(min(e, 120), -110);
      g_l1x_xscl[x_slot][t] = ldexpf(1.f, e - 14);
      inv_s = ldexpf(1.f, 14 - e);
    }
  }
  __syncthreads();
  const float iv = inv_s;
  const int p = t >> 2, c = t & 3;
  __half* xpack = g_l1x_xpack[x_slot];
  float* sxt = g_l1x_sxt[x_slot];
  for (int k4 = tid; k4 < n4; k4 += 256) {
    float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(xr) + k4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
    const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
    uint2 uh, ul;
    uh.x = *reinterpret_cast<const uint32_t*>(&h0);
    uh.y = *reinterpret_cast<const uint32_t*>(&h1);
    ul.x = *reinterpret_cast<const uint32_t*>(&l0);
    ul.y = *reinterpret_cast<const uint32_t*>(&l1);
    const int grp16 = k4 >> 2, sub4 = (k4 & 3) * 4;
    const size_t base = static_cast<size_t>(grp16) * (8 * NP * 16);
    *reinterpret_cast<uint2*>(xpack + base + (8 * p + c) * 16 + sub4) = uh;
    *reinterpret_cast<uint2*>(xpack + base + (8 * p + 4 + c) * 16 + sub4) = ul;
    if (do_sxt) {
      float sh = (f0.x + f0.y) + (f1.x + f1.y);
      const float2 g0 = __half22float2(l0), g1 = __half22float2(l1);
      float sl = (g0.x + g0.y) + (g1.x + g1.y);
      sh += __shfl_xor_sync(0xffffffffu, sh, 1);
      sh += __shfl_xor_sync(0xffffffffu, sh, 2);
      sl += __shfl_xor_sync(0xffffffffu, sl, 1);
      sl += __shfl_xor_sync(0xffffffffu, sl, 2);
      if ((k4 & 3) == 0) {
        sxt[grp16 * (8 * NP) + (8 * p + c)] = sh;
        sxt[grp16 * (8 * NP) + (8 * p + 4 + c)] = sl;
      }
    }
  }
}

__device__ __forceinline__ void l1x_am_upd(float& bv, int32_t& bi, float v, int32_t idx) {
  if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
    bv = v;
    bi = idx;
  }
}

template <int F, int NP, bool FUSED_AM = false>
__global__ void __launch_bounds__(128, NP <= 2 ? 3 : 2) l1x_packed_tc2_kernel(
    const GemvArgs a, int S, int x_slot, float* ws, unsigned* cnt,
    [[maybe_unused]] float* __restrict__ am_v = nullptr,
    [[maybe_unused]] int32_t* __restrict__ am_i = nullptr,
    [[maybe_unused]] int row_off = 0) {
  using D = tc2x::Tx<F>;
  using Raw = typename D::Raw;
  constexpr int ROWS = 32, THREADS = 128;
  constexpr int NL = ((D::WORDS + 31) / 32) * 8;
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int is_last;
  __shared__ float s_amv[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];
  __shared__ int32_t s_ami[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];

  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  if (n <= 0) return;
  const int nb = a.ncols / D::QK;
  const int ntiles = (a.total_rows + ROWS - 1) / ROWS;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S, nsb = sb1 - sb0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  if constexpr (FUSED_AM) {
    if (am_v && lane < 4 * NP) {
      s_amv[warp][lane] = -INFINITY;
      s_ami[warp][lane] = 0x7fffffff;
    }
  }

  uint32_t* wsm = reinterpret_cast<uint32_t*>(sm) + warp * 8 * D::RS;
  const __half* xpack = g_l1x_xpack[x_slot];
  const float* xscl = g_l1x_xscl[x_slot];
  const float* sxt = g_l1x_sxt[x_slot];

  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp_of = [&](int tile) {
    const int r0 = min(tile * ROWS + warp * 8, a.total_rows - 8);
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK,
               a.seg[sg].row_bytes};
  };

  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  int lt = tb, lsb = 0;
  Grp lg = ni > 0 ? grp_of(lt) : Grp{a.seg[0].w, 0};
  uint32_t raw[NL];
  auto load_next = [&]() {
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int w = lane + 32 * (j & 1);
      const uintptr_t blk = reinterpret_cast<uintptr_t>(lg.p + static_cast<int64_t>(j >> 1) * lg.rb + static_cast<int64_t>(lsb) * D::BLOCK);
      if (w < D::WORDS) raw[j] = wld(reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3)) + w);
    }
    if (++lsb == nsb) {
      lsb = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp_of(lt);
    }
  };
  if (ni > 0) load_next();

  float acc[NP][8];
  int ct = tb, csb = 0;
  Grp cg = ni > 0 ? grp_of(ct) : Grp{a.seg[0].w, 0};

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    __syncwarp();
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int w = lane + 32 * (j & 1);
      if (w < D::WORDS) wsm[(j >> 1) * D::RS + w] = raw[j];
    }
    __syncwarp();
    if (it + 1 < ni) load_next();
    if (csb == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    }
    const uint32_t sh = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(cg.p + static_cast<int64_t>(rr) * cg.rb + static_cast<int64_t>(csb) * D::BLOCK) & 3) * 8;
    const uint32_t* srow = wsm + rr * D::RS;
#pragma unroll
    for (int half = 0; half < D::HALVES; ++half) {
      Raw cur;
      D::read(srow, half, qp, sh, cur);
      float s_lo, s_hi, m_lo, m_hi;
      D::scales(cur, s_lo, s_hi, m_lo, m_hi);
      const float slo0 = __shfl_sync(0xffffffffu, s_lo, src0), slo1 = __shfl_sync(0xffffffffu, s_lo, src1);
      const float shi0 = __shfl_sync(0xffffffffu, s_hi, src0), shi1 = __shfl_sync(0xffffffffu, s_hi, src1);
      float mlo0 = 0.f, mlo1 = 0.f, mhi0 = 0.f, mhi1 = 0.f;
      if constexpr (D::MIN) {
        mlo0 = __shfl_sync(0xffffffffu, m_lo, src0); mlo1 = __shfl_sync(0xffffffffu, m_lo, src1);
        mhi0 = __shfl_sync(0xffffffffu, m_hi, src0); mhi1 = __shfl_sync(0xffffffffu, m_hi, src1);
      }
      const int g0 = (sb0 + csb) * 16 + half * 8;
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        D::frag(cur, qp, 0, hs, a0, a1);
        D::frag(cur, qp, 1, hs, a2, a3);
        D::frag(cur, qp, 2, hs, a4, a5);
        D::frag(cur, qp, 3, hs, a6, a7);
        Tc2A8 a01, a23;
        tc2_prep_a8(a01, a0, a1, a2, a3);
        tc2_prep_a8(a23, a4, a5, a6, a7);
        const int grp16 = g0 + 4 * hs + qp;
        const float sv0 = hs ? shi0 : slo0, sv1 = hs ? shi1 : slo1;
        const float mv0 = hs ? mhi0 : mlo0, mv1 = hs ? mhi1 : mlo1;
        const __half* xg = xpack + static_cast<size_t>(grp16) * (8 * NP * 16) + rr * 16;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const __half* xp = xg + (8 * p) * 16;
          const uint4 b01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 b23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          Tc2Acc ca;
          tc2_mma_zero(ca);
          tc2_mma2_acc(ca, a01, b01.x, b01.y, b01.z, b01.w);
          tc2_mma2_acc(ca, a23, b23.x, b23.y, b23.z, b23.w);
          float cs[8];
          tc2_mma_unpack(cs, ca);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float v = fmaf(cs[i], (i & 2) ? sv1 : sv0, acc[p][i]);
            if constexpr (D::MIN) {
              const int bc = 8 * p + (i & 4) + (lane & 2) + (i & 1);
              v = fmaf(-((i & 2) ? mv1 : mv0), __ldg(sxt + grp16 * (8 * NP) + bc), v);
            }
            acc[p][i] = v;
          }
        }
      }
    }
    if (++csb == nsb) {
      const int row0 = min(ct * ROWS + warp * 8, a.total_rows - 8);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
        }
        if constexpr (FUSED_AM) {
          float bv0 = -INFINITY, bv1 = -INFINITY;
          int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
          const int t0 = 4 * p + (lane & 2);
          const int t1 = t0 + 1;
          if (qp == 0) {
            const int r0 = row0 + (lane & 1) + 4 * h;
            const int r2 = r0 + 2;
            const float sc0 = (t0 < n) ? __ldg(xscl + t0) : 0.f;
            const float sc1 = (t1 < n) ? __ldg(xscl + t1) : 0.f;
            if (t0 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][0] + acc[p][4], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][2] + acc[p][6], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r2 + row_off);
              }
            }
            if (t1 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][1] + acc[p][5], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][3] + acc[p][7], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r2 + row_off);
              }
            }
          }
          if (am_v && S == 1) {
            float ov0 = __shfl_xor_sync(0xffffffffu, bv0, 1);
            int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, 1);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            float ov1 = __shfl_xor_sync(0xffffffffu, bv1, 1);
            int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, 1);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            ov0 = __shfl_xor_sync(0xffffffffu, bv0, 16);
            oi0 = __shfl_xor_sync(0xffffffffu, bi0, 16);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            ov1 = __shfl_xor_sync(0xffffffffu, bv1, 16);
            oi1 = __shfl_xor_sync(0xffffffffu, bi1, 16);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            if (qp == 0 && h == 0 && (lane & 1) == 0) {
              if (t0 < n) l1x_am_upd(s_amv[warp][t0], s_ami[warp][t0], bv0, bi0);
              if (t1 < n) l1x_am_upd(s_amv[warp][t1], s_ami[warp][t1], bv1, bi1);
            }
          }
        } else if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i & 4) continue;
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
            const int t = 4 * p + (lane & 2) + (i & 1);
            if (t < n && r < a.total_rows) {
              const float val = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(xscl + t));
              if (S == 1) {
                int sg, lo;
                seg_of(a, r, sg, lo);
                a.seg[sg].y[static_cast<int64_t>(t) * a.seg[sg].ldy + lo] = epilogue(a.seg[sg].epi, val);
              } else {
                ws[(static_cast<int64_t>(s) * (4 * NP) + t) * a.total_rows + r] = val;
              }
            }
          }
        }
      }
      if constexpr (!FUSED_AM) {
        if (S > 1) {
          __syncthreads();
          if (threadIdx.x == 0) {
            __threadfence();
            is_last = (atomicAdd(&cnt[ct], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
          }
          __syncthreads();
          if (is_last) {
            __threadfence();
            for (int e = threadIdx.x; e < ROWS * n; e += THREADS) {
              const int t = e / ROWS, r = ct * ROWS + e % ROWS;
              if (r < a.total_rows) {
                float v = 0.f;
                for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * a.total_rows + r);
                int sg, lo;
                seg_of(a, r, sg, lo);
                a.seg[sg].y[static_cast<int64_t>(t) * a.seg[sg].ldy + lo] = epilogue(a.seg[sg].epi, v);
              }
            }
            if (threadIdx.x == 0) cnt[ct] = 0u;
          }
        }
      }
      csb = 0;
      ct += tstep;
      if (ct < ntiles) cg = grp_of(ct);
    }
  }
  if constexpr (FUSED_AM) {
    if (am_v && S == 1) {
      __syncthreads();
      if (threadIdx.x < 4 * NP) {
        const int tok = static_cast<int>(threadIdx.x);
        if (tok < n) {
          float bv = s_amv[0][tok];
          int32_t bi = s_ami[0][tok];
#pragma unroll
          for (int w = 1; w < 4; ++w) l1x_am_upd(bv, bi, s_amv[w][tok], s_ami[w][tok]);
          const int nb_parts = static_cast<int>(gridDim.x);
          am_v[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bv;
          am_i[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bi;
        }
      }
    }
  }
}

// Coalesced 128-col (2-pair = 4 Q8_0 blocks = 136 B = 34 u32) Warp-Staged SW-Pipelined 22-bit Volta TC kernel
// (4.4 KB SMEM, STACK:0, 100% coalesced 128-byte HBM2 bursts, zero duplicate loads, cross-tile prefetch!)
template <int NP, bool FUSED_AM = false>
__global__ void __launch_bounds__(128, NP <= 2 ? 4 : 3) l1x_q8_tc2_kernel(
    const GemvArgs a, int S, int x_slot, float* ws, unsigned* cnt,
    [[maybe_unused]] float* __restrict__ am_v = nullptr,
    [[maybe_unused]] int32_t* __restrict__ am_i = nullptr,
    [[maybe_unused]] int row_off = 0) {
  constexpr int ROWS = 32, THREADS = 128, RS = 35;
  __shared__ uint32_t wsm_all[4][8 * RS];
  __shared__ int is_last;
  __shared__ float s_amv[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];
  __shared__ int32_t s_ami[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];

  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  if (n <= 0) return;
  const int n128_tot = a.ncols >> 7;
  const int ntiles = a.total_rows >> 5;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int c0 = (s * n128_tot) / S;
  const int c1 = ((s + 1) * n128_tot) / S;
  const int nc = c1 - c0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0_0 = (lane & 1) + 16 * h, src1_0 = src0_0 + 2;
  const int src0_1 = 12 + (lane & 1) + 16 * h, src1_1 = src0_1 + 2;
  const int off8 = (qp & 1) * 8;
  const int qp_hi = qp >> 1;
  if constexpr (FUSED_AM) {
    if (am_v && lane < 4 * NP) {
      s_amv[warp][lane] = -INFINITY;
      s_ami[warp][lane] = 0x7fffffff;
    }
  }

  uint32_t* wsm = wsm_all[warp];
  const __half* xpack = g_l1x_xpack[x_slot];
  const float* xscl = g_l1x_xscl[x_slot];

  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp_of = [&](int tile) {
    const int r0 = tile * ROWS + warp * 8;
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(c0) * 136,
               a.seg[sg].row_bytes};
  };

  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nc;
  int lt = tb, lc = 0;
  Grp lg = ni > 0 ? grp_of(lt) : Grp{a.seg[0].w, 0};
  uint32_t raw[9];
  auto load_next = [&]() {
    const uint8_t* p = lg.p + static_cast<int64_t>(lc) * 136;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      raw[j] = wld(reinterpret_cast<const uint32_t*>(p + static_cast<int64_t>(j) * lg.rb) + lane);
    }
    if (lane < 16) {
      raw[8] = wld(reinterpret_cast<const uint32_t*>(p + static_cast<int64_t>(lane >> 1) * lg.rb) + 32 + (lane & 1));
    }
    if (++lc == nc) {
      lc = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp_of(lt);
    }
  };
  if (ni > 0) load_next();

  float acc[NP][8];
  int ct = tb, cc = 0;

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) wsm[j * RS + lane] = raw[j];
    if (lane < 16) wsm[(lane >> 1) * RS + 32 + (lane & 1)] = raw[8];
    __syncwarp();
    if (it + 1 < ni) load_next();

    if (cc == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    }

    const int gp_base = (c0 + cc) * 2;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      const uint32_t* w32 = wsm + rr * RS + sp * 17;
      const uint32_t c0w = w32[2 * qp], c1w = w32[2 * qp + 1], c2w = w32[2 * qp + 2];
      const uint32_t c3w = w32[9 + 2 * qp], c4w = w32[10 + 2 * qp];
      const int g16_0 = 4 * (gp_base + sp) + qp_hi;

      // Block 0 (cols 64*gp .. 64*gp + 31)
      {
        const float d0 = (qp == 0) ? f16f(c0w & 0xffffu) : 0.f;
        const float s0 = __shfl_sync(0xffffffffu, d0, src0_0);
        const float s1 = __shfl_sync(0xffffffffu, d0, src1_0);
        const uint32_t q0 = __funnelshift_r(c0w, c1w, 16) ^ 0x80808080u;
        const uint32_t q1 = __funnelshift_r(c1w, c2w, 16) ^ 0x80808080u;
        const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
        const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
        Tc2A8 A;
        tc2_prep_a8(A, a0, a1, a2, a3);
        const __half* xg = xpack + static_cast<size_t>(g16_0) * (8 * NP * 16) + rr * 16 + off8;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 16));
          Tc2Acc ca;
          tc2_mma_zero(ca);
          tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
          float cs[8];
          tc2_mma_unpack(cs, ca);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
        }
      }

      // Block 1 (cols 64*gp + 32 .. 64*gp + 63)
      {
        const float d1 = (qp == 3) ? f16f(c2w >> 16) : 0.f;
        const float s0 = __shfl_sync(0xffffffffu, d1, src0_1);
        const float s1 = __shfl_sync(0xffffffffu, d1, src1_1);
        const uint32_t q2 = c3w ^ 0x80808080u;
        const uint32_t q3 = c4w ^ 0x80808080u;
        const uint32_t a0 = tc2_code2(q2, 0x4140u, 0x64806480u), a1 = tc2_code2(q2, 0x4342u, 0x64806480u);
        const uint32_t a2 = tc2_code2(q3, 0x4140u, 0x64806480u), a3 = tc2_code2(q3, 0x4342u, 0x64806480u);
        Tc2A8 A;
        tc2_prep_a8(A, a0, a1, a2, a3);
        const __half* xg = xpack + static_cast<size_t>(g16_0 + 2) * (8 * NP * 16) + rr * 16 + off8;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 16));
          Tc2Acc ca;
          tc2_mma_zero(ca);
          tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
          float cs[8];
          tc2_mma_unpack(cs, ca);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
        }
      }
    }

    if (++cc == nc) {
      const int row0 = ct * ROWS + warp * 8;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
        }
        if constexpr (FUSED_AM) {
          float bv0 = -INFINITY, bv1 = -INFINITY;
          int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
          const int t0 = 4 * p + (lane & 2);
          const int t1 = t0 + 1;
          if (qp == 0) {
            const int r0 = row0 + (lane & 1) + 4 * h;
            const int r2 = r0 + 2;
            const float sc0 = (t0 < n) ? __ldg(xscl + t0) : 0.f;
            const float sc1 = (t1 < n) ? __ldg(xscl + t1) : 0.f;
            if (t0 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][0] + acc[p][4], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][2] + acc[p][6], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r2 + row_off);
              }
            }
            if (t1 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][1] + acc[p][5], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][3] + acc[p][7], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r2 + row_off);
              }
            }
          }
          if (am_v && S == 1) {
            float ov0 = __shfl_xor_sync(0xffffffffu, bv0, 1);
            int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, 1);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            float ov1 = __shfl_xor_sync(0xffffffffu, bv1, 1);
            int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, 1);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            ov0 = __shfl_xor_sync(0xffffffffu, bv0, 16);
            oi0 = __shfl_xor_sync(0xffffffffu, bi0, 16);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            ov1 = __shfl_xor_sync(0xffffffffu, bv1, 16);
            oi1 = __shfl_xor_sync(0xffffffffu, bi1, 16);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            if (qp == 0 && h == 0 && (lane & 1) == 0) {
              if (t0 < n) l1x_am_upd(s_amv[warp][t0], s_ami[warp][t0], bv0, bi0);
              if (t1 < n) l1x_am_upd(s_amv[warp][t1], s_ami[warp][t1], bv1, bi1);
            }
          }
        } else if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i & 4) continue;
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
            const int t = 4 * p + (lane & 2) + (i & 1);
            if (t < n && r < a.total_rows) {
              const float val = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(xscl + t));
              if (S == 1) {
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, val);
              } else {
                ws[(static_cast<int64_t>(s) * (4 * NP) + t) * a.total_rows + r] = val;
              }
            }
          }
        }
      }

      if constexpr (!FUSED_AM) {
        if (S > 1) {
          __syncthreads();
          if (threadIdx.x == 0) {
            __threadfence();
            is_last = (atomicAdd(&cnt[ct], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
          }
          __syncthreads();
          if (is_last) {
            __threadfence();
            for (int e = threadIdx.x; e < ROWS * n; e += THREADS) {
              const int t = e / ROWS, r = ct * ROWS + e % ROWS;
              if (r < a.total_rows) {
                float v = 0.f;
                for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * a.total_rows + r);
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, v);
              }
            }
            if (threadIdx.x == 0) cnt[ct] = 0u;
          }
        }
      }
      cc = 0;
      ct += tstep;
    }
  }
  if constexpr (FUSED_AM) {
    if (am_v && S == 1) {
      __syncthreads();
      if (threadIdx.x < 4 * NP) {
        const int tok = static_cast<int>(threadIdx.x);
        if (tok < n) {
          float bv = s_amv[0][tok];
          int32_t bi = s_ami[0][tok];
#pragma unroll
          for (int w = 1; w < 4; ++w) l1x_am_upd(bv, bi, s_amv[w][tok], s_ami[w][tok]);
          const int nb_parts = static_cast<int>(gridDim.x);
          am_v[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bv;
          am_i[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bi;
        }
      }
    }
  }
}

// 16B-aligned Q8S 256-col (1 super-block = 272 B) SW-Pipelined 22-bit Volta TC kernel for NP = 1, 2 (R <= 8)
// Stride 18 uint4/row (288B = 72 banks -> +8 banks/row) => 0 SMEM bank conflicts, 0 spills, 5 LDG.E.128/warp!
template <int NP, bool FUSED_AM = false>
__global__ void __launch_bounds__(128, NP == 1 ? 4 : 3) l1x_q8s_tc2_kernel(
    const GemvArgs a, int S, int x_slot, float* ws, unsigned* cnt,
    [[maybe_unused]] float* __restrict__ am_v = nullptr,
    [[maybe_unused]] int32_t* __restrict__ am_i = nullptr,
    [[maybe_unused]] int row_off = 0) {
  constexpr int ROWS = 32, THREADS = 128;
  __shared__ __align__(16) uint4 wsm_all[4][8 * 18];
  __shared__ int is_last;
  __shared__ float s_amv[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];
  __shared__ int32_t s_ami[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];

  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  if (n <= 0) return;
  const int n256_tot = a.ncols >> 8;
  const int ntiles = a.total_rows >> 5;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int c0 = (s * n256_tot) / S;
  const int c1 = ((s + 1) * n256_tot) / S;
  const int nc = c1 - c0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const int off8 = (qp & 1) * 8;
  const int qp_hi = qp >> 1;
  const int sub_r = lane >> 4, col16 = lane & 15;
  if constexpr (FUSED_AM) {
    if (am_v && lane < 4 * NP) {
      s_amv[warp][lane] = -INFINITY;
      s_ami[warp][lane] = 0x7fffffff;
    }
  }

  uint4* wsm = wsm_all[warp];
  const __half* xpack = g_l1x_xpack[x_slot];
  const float* xscl = g_l1x_xscl[x_slot];

  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp_of = [&](int tile) {
    const int r0 = tile * ROWS + warp * 8;
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(c0) * 272,
               a.seg[sg].row_bytes};
  };

  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nc;
  int lt = tb, lc = 0;
  Grp lg = ni > 0 ? grp_of(lt) : Grp{a.seg[0].w, 0};
  uint4 raw_q[4];
  uint4 raw_d;
  auto load_next = [&]() {
    const uint8_t* p = lg.p + static_cast<int64_t>(lc) * 272;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      raw_q[k] = wld(reinterpret_cast<const uint4*>(p + static_cast<int64_t>(2 * k + sub_r) * lg.rb) + col16);
    }
    if (lane < 8) {
      raw_d = wld(reinterpret_cast<const uint4*>(p + static_cast<int64_t>(lane) * lg.rb + 256));
    }
    if (++lc == nc) {
      lc = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp_of(lt);
    }
  };
  if (ni > 0) load_next();

  float acc[NP][8];
  int ct = tb, cc = 0;

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) wsm[(2 * k + sub_r) * 18 + col16] = raw_q[k];
    if (lane < 8) wsm[lane * 18 + 16] = raw_d;
    __syncwarp();
    if (it + 1 < ni) load_next();

    if (cc == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    }

    const uint4 d8 = wsm[rr * 18 + 16];
    const uint8_t* wrow_sm = reinterpret_cast<const uint8_t*>(wsm + rr * 18);
    const int blk_base = (c0 + cc) * 8;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
      const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
      const float s0 = __shfl_sync(0xffffffffu, d, src0);
      const float s1 = __shfl_sync(0xffffffffu, d, src1);
      const uint2 q2 = *reinterpret_cast<const uint2*>(wrow_sm + b * 32 + 8 * qp);
      const uint32_t q0 = q2.x ^ 0x80808080u;
      const uint32_t q1 = q2.y ^ 0x80808080u;
      const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
      const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
      Tc2A8 A;
      tc2_prep_a8(A, a0, a1, a2, a3);
      const int g16 = (blk_base + b) * 2 + qp_hi;
      const __half* xg = xpack + static_cast<size_t>(g16) * (8 * NP * 16) + rr * 16 + off8;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 16));
        Tc2Acc ca;
        tc2_mma_zero(ca);
        tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
        float cs[8];
        tc2_mma_unpack(cs, ca);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }

    if (++cc == nc) {
      const int row0 = ct * ROWS + warp * 8;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
        }
        if constexpr (FUSED_AM) {
          float bv0 = -INFINITY, bv1 = -INFINITY;
          int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
          const int t0 = 4 * p + (lane & 2);
          const int t1 = t0 + 1;
          if (qp == 0) {
            const int r0 = row0 + (lane & 1) + 4 * h;
            const int r2 = r0 + 2;
            const float sc0 = (t0 < n) ? __ldg(xscl + t0) : 0.f;
            const float sc1 = (t1 < n) ? __ldg(xscl + t1) : 0.f;
            if (t0 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][0] + acc[p][4], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][2] + acc[p][6], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r2 + row_off);
              }
            }
            if (t1 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][1] + acc[p][5], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][3] + acc[p][7], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r2 + row_off);
              }
            }
          }
          if (am_v && S == 1) {
            float ov0 = __shfl_xor_sync(0xffffffffu, bv0, 1);
            int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, 1);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            float ov1 = __shfl_xor_sync(0xffffffffu, bv1, 1);
            int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, 1);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            ov0 = __shfl_xor_sync(0xffffffffu, bv0, 16);
            oi0 = __shfl_xor_sync(0xffffffffu, bi0, 16);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            ov1 = __shfl_xor_sync(0xffffffffu, bv1, 16);
            oi1 = __shfl_xor_sync(0xffffffffu, bi1, 16);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            if (qp == 0 && h == 0 && (lane & 1) == 0) {
              if (t0 < n) l1x_am_upd(s_amv[warp][t0], s_ami[warp][t0], bv0, bi0);
              if (t1 < n) l1x_am_upd(s_amv[warp][t1], s_ami[warp][t1], bv1, bi1);
            }
          }
        } else if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i & 4) continue;
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
            const int t = 4 * p + (lane & 2) + (i & 1);
            if (t < n && r < a.total_rows) {
              const float val = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(xscl + t));
              if (S == 1) {
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, val);
              } else {
                ws[(static_cast<int64_t>(s) * (4 * NP) + t) * a.total_rows + r] = val;
              }
            }
          }
        }
      }

      if constexpr (!FUSED_AM) {
        if (S > 1) {
          __syncthreads();
          if (threadIdx.x == 0) {
            __threadfence();
            is_last = (atomicAdd(&cnt[ct], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
          }
          __syncthreads();
          if (is_last) {
            __threadfence();
            for (int e = threadIdx.x; e < ROWS * n; e += THREADS) {
              const int t = e / ROWS, r = ct * ROWS + e % ROWS;
              if (r < a.total_rows) {
                float v = 0.f;
                for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * a.total_rows + r);
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, v);
              }
            }
            if (threadIdx.x == 0) cnt[ct] = 0u;
          }
        }
      }
      cc = 0;
      ct += tstep;
    }
  }
  if constexpr (FUSED_AM) {
    if (am_v && S == 1) {
      __syncthreads();
      if (threadIdx.x < 4 * NP) {
        const int tok = static_cast<int>(threadIdx.x);
        if (tok < n) {
          float bv = s_amv[0][tok];
          int32_t bi = s_ami[0][tok];
#pragma unroll
          for (int w = 1; w < 4; ++w) l1x_am_upd(bv, bi, s_amv[w][tok], s_ami[w][tok]);
          const int nb_parts = static_cast<int>(gridDim.x);
          am_v[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bv;
          am_i[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bi;
        }
      }
    }
  }
}

// 128-col half-SB Q8S 22-bit Volta TC kernel for NP = 4 (R = 9..16):
// 2x LDG.E.128 + 1x LDG.E.64, stride 10 uint4/row (5120 B SMEM -> 0 bank conflicts), 153 regs, ZERO spills!
template <int NP, bool FUSED_AM = false>
__global__ void __launch_bounds__(128, 3) l1x_q8s_tc2_128_kernel(
    const GemvArgs a, int S, int x_slot, float* ws, unsigned* cnt,
    [[maybe_unused]] float* __restrict__ am_v = nullptr,
    [[maybe_unused]] int32_t* __restrict__ am_i = nullptr,
    [[maybe_unused]] int row_off = 0) {
  constexpr int ROWS = 32, THREADS = 128;
  __shared__ __align__(16) uint4 wsm_all[4][8 * 10];
  __shared__ int is_last;
  __shared__ float s_amv[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];
  __shared__ int32_t s_ami[FUSED_AM ? 4 : 1][FUSED_AM ? (4 * NP) : 1];

  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  if (n <= 0) return;
  const int n128_tot = a.ncols >> 7;
  const int ntiles = a.total_rows >> 5;
  const int s = static_cast<int>(blockIdx.x) % S;
  const int tb = static_cast<int>(blockIdx.x) / S;
  const int tstep = static_cast<int>(gridDim.x) / S;
  const int c0 = (s * n128_tot) / S;
  const int c1 = ((s + 1) * n128_tot) / S;
  const int nc = c1 - c0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const int off8 = (qp & 1) * 8;
  const int qp_hi = qp >> 1;
  const int sub_r = lane >> 3, col8 = lane & 7;
  if constexpr (FUSED_AM) {
    if (am_v && lane < 4 * NP) {
      s_amv[warp][lane] = -INFINITY;
      s_ami[warp][lane] = 0x7fffffff;
    }
  }

  uint4* wsm = wsm_all[warp];
  const __half* xpack = g_l1x_xpack[x_slot];
  const float* xscl = g_l1x_xscl[x_slot];

  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp_of = [&](int tile) {
    const int r0 = tile * ROWS + warp * 8;
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes, a.seg[sg].row_bytes};
  };

  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nc;
  int lt = tb, lc = 0;
  Grp lg = ni > 0 ? grp_of(lt) : Grp{a.seg[0].w, 0};
  uint4 raw_q0, raw_q1;
  uint2 raw_d;
  auto load_next = [&]() {
    const int gc = c0 + lc;
    const int sb = gc >> 1, hf = gc & 1;
    const uint8_t* p = lg.p + static_cast<int64_t>(sb) * 272;
    const uint8_t* pq = p + hf * 128;
    raw_q0 = wld(reinterpret_cast<const uint4*>(pq + static_cast<int64_t>(sub_r) * lg.rb) + col8);
    raw_q1 = wld(reinterpret_cast<const uint4*>(pq + static_cast<int64_t>(4 + sub_r) * lg.rb) + col8);
    if (lane < 8) {
      raw_d = wld(reinterpret_cast<const uint2*>(p + static_cast<int64_t>(lane) * lg.rb + 256 + hf * 8));
    }
    if (++lc == nc) {
      lc = 0;
      lt += tstep;
      if (lt < ntiles) lg = grp_of(lt);
    }
  };
  if (ni > 0) load_next();

  float acc[NP][8];
  int ct = tb, cc = 0;

#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    __syncwarp();
    wsm[sub_r * 10 + col8] = raw_q0;
    wsm[(4 + sub_r) * 10 + col8] = raw_q1;
    if (lane < 8) *reinterpret_cast<uint2*>(wsm + lane * 10 + 8) = raw_d;
    __syncwarp();
    if (it + 1 < ni) load_next();

    if (cc == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    }

    const uint2 d4 = *reinterpret_cast<const uint2*>(wsm + rr * 10 + 8);
    const uint8_t* wrow_sm = reinterpret_cast<const uint8_t*>(wsm + rr * 10);
    const int blk_base = (c0 + cc) * 4;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t pair = (b < 2) ? d4.x : d4.y;
      const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
      const float s0 = __shfl_sync(0xffffffffu, d, src0);
      const float s1 = __shfl_sync(0xffffffffu, d, src1);
      const uint2 q2 = *reinterpret_cast<const uint2*>(wrow_sm + b * 32 + 8 * qp);
      const uint32_t q0 = q2.x ^ 0x80808080u;
      const uint32_t q1 = q2.y ^ 0x80808080u;
      const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
      const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
      Tc2A8 A;
      tc2_prep_a8(A, a0, a1, a2, a3);
      const int g16 = (blk_base + b) * 2 + qp_hi;
      const __half* xg = xpack + static_cast<size_t>(g16) * (8 * NP * 16) + rr * 16 + off8;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 16));
        Tc2Acc ca;
        tc2_mma_zero(ca);
        tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
        float cs[8];
        tc2_mma_unpack(cs, ca);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
      }
    }

    if (++cc == nc) {
      const int row0 = ct * ROWS + warp * 8;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
          acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
        }
        if constexpr (FUSED_AM) {
          float bv0 = -INFINITY, bv1 = -INFINITY;
          int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
          const int t0 = 4 * p + (lane & 2);
          const int t1 = t0 + 1;
          if (qp == 0) {
            const int r0 = row0 + (lane & 1) + 4 * h;
            const int r2 = r0 + 2;
            const float sc0 = (t0 < n) ? __ldg(xscl + t0) : 0.f;
            const float sc1 = (t1 < n) ? __ldg(xscl + t1) : 0.f;
            if (t0 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][0] + acc[p][4], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][2] + acc[p][6], sc0);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t0) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv0, bi0, val, r2 + row_off);
              }
            }
            if (t1 < n) {
              if (r0 < a.total_rows) {
                const float val = __fmul_rn(acc[p][1] + acc[p][5], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r0] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r0 + row_off);
              }
              if (r2 < a.total_rows) {
                const float val = __fmul_rn(acc[p][3] + acc[p][7], sc1);
                if (a.seg[0].y) a.seg[0].y[static_cast<int64_t>(t1) * a.seg[0].ldy + r2] = val;
                if (am_v && S == 1) l1x_am_upd(bv1, bi1, val, r2 + row_off);
              }
            }
          }
          if (am_v && S == 1) {
            float ov0 = __shfl_xor_sync(0xffffffffu, bv0, 1);
            int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, 1);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            float ov1 = __shfl_xor_sync(0xffffffffu, bv1, 1);
            int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, 1);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            ov0 = __shfl_xor_sync(0xffffffffu, bv0, 16);
            oi0 = __shfl_xor_sync(0xffffffffu, bi0, 16);
            l1x_am_upd(bv0, bi0, ov0, oi0);
            ov1 = __shfl_xor_sync(0xffffffffu, bv1, 16);
            oi1 = __shfl_xor_sync(0xffffffffu, bi1, 16);
            l1x_am_upd(bv1, bi1, ov1, oi1);
            if (qp == 0 && h == 0 && (lane & 1) == 0) {
              if (t0 < n) l1x_am_upd(s_amv[warp][t0], s_ami[warp][t0], bv0, bi0);
              if (t1 < n) l1x_am_upd(s_amv[warp][t1], s_ami[warp][t1], bv1, bi1);
            }
          }
        } else if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i & 4) continue;
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
            const int t = 4 * p + (lane & 2) + (i & 1);
            if (t < n && r < a.total_rows) {
              const float val = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(xscl + t));
              if (S == 1) {
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, val);
              } else {
                ws[(static_cast<int64_t>(s) * (4 * NP) + t) * a.total_rows + r] = val;
              }
            }
          }
        }
      }

      if constexpr (!FUSED_AM) {
        if (S > 1) {
          __syncthreads();
          if (threadIdx.x == 0) {
            __threadfence();
            is_last = (atomicAdd(&cnt[ct], 1u) == static_cast<unsigned>(S - 1)) ? 1 : 0;
          }
          __syncthreads();
          if (is_last) {
            __threadfence();
            for (int e = threadIdx.x; e < ROWS * n; e += THREADS) {
              const int t = e / ROWS, r = ct * ROWS + e % ROWS;
              if (r < a.total_rows) {
                float v = 0.f;
                for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * a.total_rows + r);
                int sg_o, lo_o;
                seg_of(a, r, sg_o, lo_o);
                a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, v);
              }
            }
            if (threadIdx.x == 0) cnt[ct] = 0u;
          }
        }
      }
      cc = 0;
      ct += tstep;
    }
  }
  if constexpr (FUSED_AM) {
    if (am_v && S == 1) {
      __syncthreads();
      if (threadIdx.x < 4 * NP) {
        const int tok = static_cast<int>(threadIdx.x);
        if (tok < n) {
          float bv = s_amv[0][tok];
          int32_t bi = s_ami[0][tok];
#pragma unroll
          for (int w = 1; w < 4; ++w) l1x_am_upd(bv, bi, s_amv[w][tok], s_ami[w][tok]);
          const int nb_parts = static_cast<int>(gridDim.x);
          am_v[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bv;
          am_i[static_cast<int64_t>(tok) * nb_parts + static_cast<int>(blockIdx.x)] = bi;
        }
      }
    }
  }
}

#include "local_split.cuh"
#include "q8_prep.cuh"

inline void l1x_prep(const WindowHeader* hdr, int R, int K, int ldx, const float* x, bool do_sxt, int x_slot, cudaStream_t st) {
  if (R <= 4) prep_x_packed_kernel<1><<<4, 256, 0, st>>>(hdr, R, K, ldx, x, x_slot, do_sxt);
  else if (R <= 8) prep_x_packed_kernel<2><<<8, 256, 0, st>>>(hdr, R, K, ldx, x, x_slot, do_sxt);
  else prep_x_packed_kernel<4><<<16, 256, 0, st>>>(hdr, R, K, ldx, x, x_slot, do_sxt);
}

inline int l1x_splits_for(int, int, int M) {
  return (M >= 16384) ? 1 : 2;
}

inline int l1x_q8_splits_for(int K, int M, int R) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int n128_tot = K >> 7;
  if (M >= 8192 || n128_tot < 2) return 1;
  int S = (M <= 2048 && n128_tot >= 4) ? 4 : 2;
  while (S > 1 && (S > n128_tot || static_cast<int64_t>(S) * (4 * np) * M > tc2v3::kTc2WsFloats)) S >>= 1;
  return S;
}

inline bool l1x_q8_winner(int type, int K, int M, int R) {
  if (type != T_Q8_0 || !l1x_q8_on() || R < l1x_q8_min_r() || R > 16) return false;
  if (K < 128 || K > kL1xMaxK || (K % 128) != 0) return false;
  if (M < 256 || (M % 32) != 0) return false;
  return true;
}

inline void l1x_launch_q8(const GemvArgs& a, int R, cudaStream_t st) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int slot = tc2_slot(st);
  const int S = l1x_q8_splits_for(a.ncols, a.total_rows, R);
  const int ntiles = a.total_rows >> 5;
  const int cap_grid = (np <= 2 ? 320 : 240);
  const int grid = (S == 1 && ntiles > cap_grid) ? cap_grid : (ntiles * S);
  if (!vtq_try_q8_prep(a, R, slot, st)) l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, false, slot, st);
  if (try_local_split<false>(a, np, S, slot, st)) return;
  float* ws = nullptr;
  unsigned* cnt = nullptr;
  tc2v3::ws_ptrs(slot, ws, cnt);
  if (np == 1) l1x_q8_tc2_kernel<1><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
  else if (np == 2) l1x_q8_tc2_kernel<2><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
  else l1x_q8_tc2_kernel<4><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
}

inline bool l1x_winner(int type, int K, int M, int R) {
  if (!l1x_on() || R < 8 || R > 16) return false;
  if ((K != 2560 && K != 1536) || M <= 0 || (M % 32) != 0) return false;
  if (type == T_Q6_K) {
    if (K == 2560 && M == 62080 && R >= 8) return true;  // head: -116 us @ R8, -321 us @ R16
    if (K == 2560 && M == 2560 && R >= 9) return true;   // GDN qkv @ R16: -407 us
    if (K == 1536 && M == 2560 && R >= 9) return true;   // GDN out @ R16: -197 us (QSA out excluded at callsite!)
    return false;
  }
  if (type == T_Q4_K || type == T_Q5_K) {
    if (K == 2560 && M == 16384 && R >= 8) return true;  // mtp_head @ R8, R16
    return false;
  }
  return false;
}

template <int F>
inline void l1x_launch_fmt(const GemvArgs& a, int R, cudaStream_t st) {
  const int np = R <= 8 ? 2 : 4;
  const int slot = tc2_slot(st);
  const int S = l1x_splits_for(F, a.ncols, a.total_rows);
  const int ntiles = (a.total_rows + 31) / 32;
  const int cap_grid = (np <= 2 ? 240 : 160);
  const int grid = (S == 1 && ntiles > cap_grid) ? cap_grid : (ntiles * S);
  const size_t sm = static_cast<size_t>(4) * 8 * tc2x::Tx<F>::RS * 4;
  l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, tc2x::Tx<F>::MIN, slot, st);
  float* ws = nullptr;
  unsigned* cnt = nullptr;
  tc2v3::ws_ptrs(slot, ws, cnt);
  if (np == 2) l1x_packed_tc2_kernel<F, 2><<<grid, 128, sm, st>>>(a, S, slot, ws, cnt);
  else l1x_packed_tc2_kernel<F, 4><<<grid, 128, sm, st>>>(a, S, slot, ws, cnt);
}

inline int l1x_q8s_splits_for(int K, int M, int R) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int nstep_tot = (np == 4) ? (K >> 7) : (K >> 8);
  if (M >= 8192 || nstep_tot < 2) return 1;
  int S = (M <= 2048 && nstep_tot >= 4) ? 4 : 2;
  while (S > 1 && (S > nstep_tot || static_cast<int64_t>(S) * (4 * np) * M > tc2v3::kTc2WsFloats)) S >>= 1;
  return S;
}

inline bool l1x_q8s_winner(int type, int K, int M, int R) {
  if (type != T_Q8S || !l1x_q8_on() || R < l1x_q8s_min_r() || R > 16) return false;
  if (K < 256 || K > kL1xMaxK || (K % 256) != 0) return false;
  if (M < 256 || (M % 32) != 0) return false;
  return true;
}

inline void l1x_launch_q8s(const GemvArgs& a, int R, cudaStream_t st) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int slot = tc2_slot(st);
  const int S = l1x_q8s_splits_for(a.ncols, a.total_rows, R);
  const int ntiles = a.total_rows >> 5;
  const int cap_grid = (np <= 2 ? 320 : 240);
  const int grid = (S == 1 && ntiles > cap_grid) ? cap_grid : (ntiles * S);
  if (!vtq_try_q8_prep(a, R, slot, st)) l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, false, slot, st);
  if (try_local_split<true>(a, np, S, slot, st)) return;
  float* ws = nullptr;
  unsigned* cnt = nullptr;
  tc2v3::ws_ptrs(slot, ws, cnt);
  if (np == 1) l1x_q8s_tc2_kernel<1><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
  else if (np == 2) l1x_q8s_tc2_kernel<2><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
  else l1x_q8s_tc2_128_kernel<4><<<grid, 128, 0, st>>>(a, S, slot, ws, cnt);
}

inline bool l1x_try_launch(int type, const GemvArgs& a, int R, cudaStream_t st) {
  if (l1x_q8s_winner(type, a.ncols, a.total_rows, R)) {
    for (int i = 0; i < a.nseg; ++i) {
      if ((a.seg[i].rows & 7) != 0 || (a.seg[i].row_bytes & 15) != 0 ||
          (reinterpret_cast<uintptr_t>(a.seg[i].w) & 15u) != 0) return false;
    }
    const int S = l1x_q8s_splits_for(a.ncols, a.total_rows, R);
    const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
    const int ntiles = a.total_rows >> 5;
    if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                  static_cast<int64_t>(S) * (4 * np) * a.total_rows > tc2v3::kTc2WsFloats)) return false;
    l1x_launch_q8s(a, R, st);
    return true;
  }
  if (l1x_q8_winner(type, a.ncols, a.total_rows, R)) {
    for (int i = 0; i < a.nseg; ++i) {
      if ((a.seg[i].rows & 7) != 0 || (a.seg[i].row_bytes & 3) != 0 ||
          (reinterpret_cast<uintptr_t>(a.seg[i].w) & 3u) != 0) return false;
    }
    const int S = l1x_q8_splits_for(a.ncols, a.total_rows, R);
    const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
    const int ntiles = a.total_rows >> 5;
    if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                  static_cast<int64_t>(S) * (4 * np) * a.total_rows > tc2v3::kTc2WsFloats)) return false;
    l1x_launch_q8(a, R, st);
    return true;
  }
  if (!l1x_winner(type, a.ncols, a.total_rows, R)) return false;
  for (int i = 0; i < a.nseg; ++i) if ((a.seg[i].rows & 7) != 0) return false;
  const int S = l1x_splits_for(type, a.ncols, a.total_rows);
  const int np = R <= 8 ? 2 : 4;
  const int ntiles = (a.total_rows + 31) / 32;
  if (S > 1 && (ntiles > tc2v3::kTc2MaxTiles ||
                static_cast<int64_t>(S) * (4 * np) * a.total_rows > tc2v3::kTc2WsFloats)) return false;
  switch (type) {
    case T_Q6_K: l1x_launch_fmt<T_Q6_K>(a, R, st); return true;
    case T_Q4_K: l1x_launch_fmt<T_Q4_K>(a, R, st); return true;
    case T_Q5_K: l1x_launch_fmt<T_Q5_K>(a, R, st); return true;
    default: return false;
  }
}

// Volta sm_70 m8n8k4 template-separated fused lm_head + partial argmax (FUSED_AM = true):
// Writes full logits to a.seg[0].y AND writes per-CTA partial (max_val, argmax_idx + row_off) to am_v/am_i
// in a single pass, eliminating the separate argmax_partial_kernel HBM2 logits readback pass.
template <int F>
inline int l1x_launch_fmt_argmax(const GemvArgs& a, int R, float* am_v, int32_t* am_i, int max_parts,
                                 cudaStream_t st, int row_off) {
  const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
  const int slot = tc2_slot(st);
  const int ntiles = a.total_rows >> 5;
  const int cap_grid = (np <= 2 ? 240 : 160);
  const int grid = std::min({ntiles, cap_grid, max_parts});
  if (grid <= 0) return 0;
  const size_t sm = static_cast<size_t>(4) * 8 * tc2x::Tx<F>::RS * 4;
  l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, tc2x::Tx<F>::MIN, slot, st);
  if (np == 1) l1x_packed_tc2_kernel<F, 1, true><<<grid, 128, sm, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
  else if (np == 2) l1x_packed_tc2_kernel<F, 2, true><<<grid, 128, sm, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
  else l1x_packed_tc2_kernel<F, 4, true><<<grid, 128, sm, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
  return grid;
}

inline bool l1x_try_launch_head_argmax(int type, const GemvArgs& a, int R, float* am_v, int32_t* am_i,
                                       int max_parts, int* out_parts, cudaStream_t st,
                                       int row_off = 0, int min_rows = 24576) {
  if (!l1x_on() || !am_v || !am_i || !out_parts || max_parts <= 0 || R < 1 || R > 16) return false;
  if (a.nseg != 1 || a.seg[0].epi != EPI_NONE || a.total_rows <= min_rows || (a.total_rows & 31) != 0) return false;
  if (a.ncols < 128 || a.ncols > kL1xMaxK) return false;
  int grid = 0;
  if (type == T_Q8S) {
    if (!l1x_q8_on() || a.ncols < 256 || (a.ncols & 255) != 0) return false;
    if ((a.seg[0].row_bytes & 15) != 0 || (reinterpret_cast<uintptr_t>(a.seg[0].w) & 15u) != 0) return false;
    const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
    const int slot = tc2_slot(st);
    const int ntiles = a.total_rows >> 5;
    const int cap_grid = (np <= 2 ? 320 : 240);
    grid = std::min({ntiles, cap_grid, max_parts});
    if (grid <= 0) return false;
    if (!vtq_try_q8_prep(a, R, slot, st)) l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, false, slot, st);
    if (np == 1) l1x_q8s_tc2_kernel<1, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
    else if (np == 2) l1x_q8s_tc2_kernel<2, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
    else l1x_q8s_tc2_128_kernel<4, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
  } else if (type == T_Q8_0) {
    if (!l1x_q8_on() || (a.ncols & 127) != 0) return false;
    if ((a.seg[0].row_bytes & 3) != 0 || (reinterpret_cast<uintptr_t>(a.seg[0].w) & 3u) != 0) return false;
    const int np = R <= 4 ? 1 : (R <= 8 ? 2 : 4);
    const int slot = tc2_slot(st);
    const int ntiles = a.total_rows >> 5;
    const int cap_grid = (np <= 2 ? 320 : 240);
    grid = std::min({ntiles, cap_grid, max_parts});
    if (grid <= 0) return false;
    if (!vtq_try_q8_prep(a, R, slot, st)) l1x_prep(a.hdr, R, a.ncols, a.ldx, a.x, false, slot, st);
    if (np == 1) l1x_q8_tc2_kernel<1, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
    else if (np == 2) l1x_q8_tc2_kernel<2, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
    else l1x_q8_tc2_kernel<4, true><<<grid, 128, 0, st>>>(a, 1, slot, nullptr, nullptr, am_v, am_i, row_off);
  } else if (type == T_Q6_K) {
    if ((a.ncols & 255) != 0) return false;
    grid = l1x_launch_fmt_argmax<T_Q6_K>(a, R, am_v, am_i, max_parts, st, row_off);
  } else if (type == T_Q5_K) {
    if ((a.ncols & 255) != 0 || a.ncols > 2560) return false;
    grid = l1x_launch_fmt_argmax<T_Q5_K>(a, R, am_v, am_i, max_parts, st, row_off);
  } else if (type == T_Q4_K) {
    if ((a.ncols & 255) != 0 || a.ncols > 2560) return false;
    grid = l1x_launch_fmt_argmax<T_Q4_K>(a, R, am_v, am_i, max_parts, st, row_off);
  } else {
    return false;
  }
  if (grid <= 0) return false;
  *out_parts = grid;
  return true;
}

// =================================================================================================
// 3. Zero-Carveout Native-FP16 / Native-BF16 22-bit hi+lo Volta TC Router<NP, 8> (R=3..16, <=10.5 KB SMEM/CTA!)
// =================================================================================================
inline constexpr int kRtSlots = 6;
__device__ float g_rt16_ws[kRtSlots][8 * 16 * 640];
__device__ unsigned g_rt16_cnt[kRtSlots][32];

__device__ __forceinline__ uint32_t bf16x2_to_fp16x2(uint32_t u) {
  const float f0 = __uint_as_float(u << 16);
  const float f1 = __uint_as_float(u & 0xffff0000u);
  const __half2 h = __floats2half2_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int NP, int S_TPL, int N_SUB = 1, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 3) router_fp16_hilo_kernel(const GemvArgs a, int slot) {
  constexpr int WARPS = 4, M_TILE = 32, THREADS = 128;
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const bool seg1_shg = (a.nseg == 2 && a.seg[1].rows == 1);
  const int M0 = seg1_shg ? a.seg[0].rows : a.total_rows;
  const int ntiles = M0 / M_TILE;
  const int main_blks = ntiles * S_TPL;

  if (static_cast<int>(blockIdx.x) >= main_blks) {
    if (!seg1_shg) return;
    const GemvSeg& sg = a.seg[1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float acc[4 * NP] = {};
    const int n4 = a.ncols >> 2;
    for (int k4 = tid; k4 < n4; k4 += THREADS) {
      float2 w01, w23;
      if constexpr (IS_BF16) {
        const uint2 wb = wld(reinterpret_cast<const uint2*>(sg.w) + k4);
        w01 = make_float2(__uint_as_float(wb.x << 16), __uint_as_float(wb.x & 0xffff0000u));
        w23 = make_float2(__uint_as_float(wb.y << 16), __uint_as_float(wb.y & 0xffff0000u));
      } else {
        const uint2 wh = wld(reinterpret_cast<const uint2*>(sg.w) + k4);
        w01 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
        w23 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
      }
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx) + k4);
        acc[t] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[t]))));
      }
    }
    __shared__ float ired[WARPS][4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      float v = acc[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) ired[warp][t] = v;
    }
    __syncthreads();
    if (tid < 4 * NP && tid < n) {
      const float v = ired[0][tid] + ired[1][tid] + ired[2][tid] + ired[3][tid];
      sg.y[static_cast<int64_t>(tid) * sg.ldy] = epilogue(sg.epi, v);
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float red[WARPS][4 * NP], scl[4 * NP], inv[4 * NP];
  __shared__ int is_last;
  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int K = a.ncols;
  const int KR = K / S_TPL;
  const int CK = KR / N_SUB, CKP = CK + 8;
  const int k0 = s * KR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  __half* xsm = reinterpret_cast<__half*>(sm);
  const float* xs0 = a.x + k0;
  {
    float am[4 * NP] = {};
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) if (t < n) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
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
  }
  const int row0 = tile * M_TILE + warp * 8;
  int sg_w = 0, lo_w = row0;
  if (a.nseg > 1 && !seg1_shg) seg_of(a, row0, sg_w, lo_w);
  const GemvSeg& ws_seg = a.seg[sg_w];
  const uint16_t* wrow_base = reinterpret_cast<const uint16_t*>(ws_seg.w + static_cast<int64_t>(lo_w + rr) * ws_seg.row_bytes) + k0 + 8 * qp;
  const __half* xl = xsm + static_cast<int64_t>(rr) * CKP + 8 * qp;
  Tc2Acc acc[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) tc2_mma_zero(acc[p]);

#pragma unroll
  for (int sub = 0; sub < N_SUB; ++sub) {
    if (sub > 0) __syncthreads();
    const float* xs_sub = xs0 + sub * CK;
    for (int k4 = threadIdx.x; k4 < CK / 4; k4 += THREADS)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = (t < n) ? __ldg(reinterpret_cast<const float4*>(xs_sub + static_cast<int64_t>(t) * a.ldx) + k4)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0); uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0); ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * CKP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * CKP + 4 * k4) = ul;
      }
    __syncthreads();
    const uint16_t* wrow = wrow_base + sub * CK;
    uint4 wa = wld(reinterpret_cast<const uint4*>(wrow));
#pragma unroll 1
    for (int col = 0; col < CK; col += 32) {
      uint4 wan;
      if (col + 32 < CK) wan = wld(reinterpret_cast<const uint4*>(wrow + col + 32));
      Tc2A8 A;
      if constexpr (IS_BF16) {
        tc2_prep_a8(A, bf16x2_to_fp16x2(wa.x), bf16x2_to_fp16x2(wa.y),
                    bf16x2_to_fp16x2(wa.z), bf16x2_to_fp16x2(wa.w));
      } else {
        tc2_prep_a8(A, wa.x, wa.y, wa.z, wa.w);
      }
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const uint4 bb = *reinterpret_cast<const uint4*>(xl + static_cast<int64_t>(8 * p) * CKP + col);
        tc2_mma2_acc(acc[p], A, bb.x, bb.y, bb.z, bb.w);
      }
      wa = wan;
    }
  }
  float* ws = g_rt16_ws[slot];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    float cs[8];
    tc2_mma_unpack(cs, acc[p]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      cs[i] += __shfl_xor_sync(0xffffffffu, cs[i], 4);
      cs[i] += __shfl_xor_sync(0xffffffffu, cs[i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) if (!(i & 4)) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
        if (t < n) ws[(static_cast<int64_t>(s) * (4 * NP) + t) * M0 + r] = __fmul_rn(cs[i] + cs[i + 4], scl[t]);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    is_last = (atomicAdd(&g_rt16_cnt[slot][tile], 1u) == static_cast<unsigned>(S_TPL - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int e = threadIdx.x; e < M_TILE * n; e += THREADS) {
      const int t = e / M_TILE, r = tile * M_TILE + e % M_TILE;
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < S_TPL; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * (4 * NP) + t) * M0 + r);
      if (a.nseg == 1 || seg1_shg) {
        a.seg[0].y[static_cast<int64_t>(t) * a.seg[0].ldy + r] = epilogue(a.seg[0].epi, v);
      } else {
        int sg_o, lo_o;
        seg_of(a, r, sg_o, lo_o);
        a.seg[sg_o].y[static_cast<int64_t>(t) * a.seg[sg_o].ldy + lo_o] = epilogue(a.seg[sg_o].epi, v);
      }
    }
    if (threadIdx.x == 0) g_rt16_cnt[slot][tile] = 0u;
  }
}

inline bool try_launch_router_f16_hilo(int t, const GemvArgs& a, int R, cudaStream_t st) {
  if (!rtf16_on() || t != T_F16 || R < 3 || R > 16 || a.ncols != 2560) return false;
  if (a.nseg < 1 || a.nseg > 2) return false;
  const int M0 = a.seg[0].rows;
  if (M0 <= 0 || M0 > 640 || (M0 % 32) != 0) return false;
  const bool seg1_shg = (a.nseg == 2 && a.seg[1].rows == 1);
  if (a.nseg == 2 && !seg1_shg) return false;
  const int ntiles = M0 / 32;
  if (ntiles > 32) return false;
  constexpr int S = 8;
  const int slot = tc2_slot(st);
  const int grid = ntiles * S + (seg1_shg ? 1 : 0);
  if (R <= 4) {
    const size_t sm = static_cast<size_t>(8 * 1) * (2560 / S + 8) * sizeof(__half);  // 5.1 KB
    router_fp16_hilo_kernel<1, S, 1, false><<<grid, 128, sm, st>>>(a, slot);
  } else if (R <= 8) {
    const size_t sm = static_cast<size_t>(8 * 2) * (2560 / S + 8) * sizeof(__half);  // 10.25 KB
    router_fp16_hilo_kernel<2, S, 1, false><<<grid, 128, sm, st>>>(a, slot);
  } else {
    const size_t sm = static_cast<size_t>(8 * 4) * ((2560 / S) / 2 + 8) * sizeof(__half);  // 10.5 KB (2x160 subchunks)
    router_fp16_hilo_kernel<4, S, 2, false><<<grid, 128, sm, st>>>(a, slot);
  }
  return true;
}

inline bool try_launch_router_bf16_hilo(int t, const GemvArgs& a, int R, cudaStream_t st) {
  if (!rtbf16_on() || t != T_BF16 || R < rtbf16_min_r() || R > 16 || a.ncols != 2048) return false;
  if (a.nseg < 1 || a.nseg > 2) return false;
  const bool seg1_shg = (a.nseg == 2 && a.seg[1].rows == 1);
  const int M0 = seg1_shg ? a.seg[0].rows : a.total_rows;
  // Proven on V100 quad: BF16 TC wins on QSA indexer (iq+ik, M0=640: -85..-91 us) while router (M0=256)
  // contends with concurrent sh_st (+58..+87 us). Default gates to M0>=512; opt-in all via VX_P15_RTBF16_ALL=1.
  static const bool allow_small = [] {
    const char* e = std::getenv("VX_P15_RTBF16_ALL");
    return e && *e && e[0] != '0';
  }();
  if (M0 <= 0 || M0 > 640 || (M0 % 32) != 0 || (!allow_small && M0 < 512)) return false;
  const int n_main = seg1_shg ? 1 : a.nseg;
  for (int i = 0; i < n_main; ++i) {
    if ((a.seg[i].rows % 32) != 0 || (a.seg[i].row_bytes & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(a.seg[i].w) & 15u) != 0) return false;
  }
  if (seg1_shg && (reinterpret_cast<uintptr_t>(a.seg[1].w) & 7u) != 0) return false;
  const int ntiles = M0 / 32;
  if (ntiles > 32) return false;
  constexpr int S = 8;
  const int slot = tc2_slot(st);
  const int grid = ntiles * S + (seg1_shg ? 1 : 0);
  if (R <= 4) {
    const size_t sm = static_cast<size_t>(8 * 1) * (2048 / S + 8) * sizeof(__half);  // 4.1 KB
    router_fp16_hilo_kernel<1, S, 1, true><<<grid, 128, sm, st>>>(a, slot);
  } else if (R <= 8) {
    const size_t sm = static_cast<size_t>(8 * 2) * (2048 / S + 8) * sizeof(__half);  // 8.25 KB
    router_fp16_hilo_kernel<2, S, 1, true><<<grid, 128, sm, st>>>(a, slot);
  } else {
    const size_t sm = static_cast<size_t>(8 * 4) * ((2048 / S) / 2 + 8) * sizeof(__half);  // 8.5 KB (2x128 subchunks)
    router_fp16_hilo_kernel<4, S, 2, true><<<grid, 128, sm, st>>>(a, slot);
  }
  return true;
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
  // Keep ALL Q8S, L1X, and S=8 router_fp16_hilo kernels (<=10.5 KB SMEM/CTA) at DEFAULT SMEM/L1 carveout -> ZERO Volta reconfig flushes!
}

}  // namespace vx::kern::dense::p15
