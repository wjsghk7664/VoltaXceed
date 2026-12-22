#pragma once
// Shared-memory weight-transpose TC2 v3 variant, isolated from the parent TC2 implementation.
// Default prototype only: NP1 may use S=1 opt-in for a large head; NP2 large head retains parent TC2.
#include <atomic>
#include <utility>

#include "kern/dense_tc2.cuh"
namespace vx::kern::dense::tc2v3 {
// ---------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------
// split scratch: per stream slot (launches on one stream are ordered; different streams get different slots).
// Counters are zero at module load and reset by the last block of a tile.
__device__ float g_tc2_ws[kTc2Slots][kTc2WsFloats];
__device__ unsigned g_tc2_cnt[kTc2Slots][kTc2MaxTiles];

// Per-device cached symbol base addresses so Volta arch hooks in engine.cu share tc2v3 workspace with zero extra VRAM.
inline std::atomic<float*>& ws_base_slot(int dev) {
  static std::atomic<float*> s_ws[64] = {};
  return s_ws[static_cast<unsigned>(dev) & 63u];
}
inline std::atomic<unsigned*>& cnt_base_slot(int dev) {
  static std::atomic<unsigned*> s_cnt[64] = {};
  return s_cnt[static_cast<unsigned>(dev) & 63u];
}
void ws_ptrs_init_device() {
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 64) dev = 0;
  void* pw = nullptr;
  void* pc = nullptr;
  VX_CK(cudaGetSymbolAddress(&pw, g_tc2_ws));
  VX_CK(cudaGetSymbolAddress(&pc, g_tc2_cnt));
  ws_base_slot(dev).store(static_cast<float*>(pw), std::memory_order_release);
  cnt_base_slot(dev).store(static_cast<unsigned*>(pc), std::memory_order_release);
}
void ws_ptrs(int slot, float*& ws, unsigned*& cnt) {
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 64) dev = 0;
  float* wb = ws_base_slot(dev).load(std::memory_order_acquire);
  unsigned* cb = cnt_base_slot(dev).load(std::memory_order_acquire);
  if (!wb || !cb) {
    ws_ptrs_init_device();
    wb = ws_base_slot(dev).load(std::memory_order_acquire);
    cb = cnt_base_slot(dev).load(std::memory_order_acquire);
  }
  ws = wb + static_cast<size_t>(slot) * kTc2WsFloats;
  cnt = cb + static_cast<size_t>(slot) * kTc2MaxTiles;
}

inline constexpr int kTc2Rows = 64, kTc2Threads = 256, kTc2Warps = 8;
using ::vx::kern::dense::tc2_sms;
using ::vx::kern::dense::tc2_2cta_smem;
// shared memory of a block: the warps' super-block copies (8 rows each) + the staged activation rows of a slice (KR
// + 4 halves per row: B reads conflict-free)
template <int F>
inline size_t tc2_smem(int ncols, int S, int np) {
  using D = Tc2<F>;
  const int nb = ncols / D::QK;
  return static_cast<size_t>(kTc2Warps) * 8 * D::RS * 4 +
         static_cast<size_t>(8 * np) * (((nb + S - 1) / S) * D::QK + 4) * sizeof(__half);
}
// K split: S = 1 with a tile per SM, else about two blocks per SM; a function of the matrix
// shape only (batch invariant). Raised while the T <= 4 block would not fit 48 KiB (two blocks per SM).
template <int F>
inline int tc2_splits(int ncols, int total_rows) {
  const int nb = ncols / Tc2<F>::QK, rct = (total_rows + kTc2Rows - 1) / kTc2Rows, sms = tc2_sms();
  const size_t cap = tc2_2cta_smem();
  int S = rct >= sms ? 1 : std::min(nb, std::max(1, (2 * sms) / rct));
  while (S < nb && (tc2_smem<F>(ncols, S, 1) > cap || tc2_smem<F>(ncols, S, 2) > 2 * cap)) ++S;
  // 48 KiB targets two resident CTAs; it is not a hard block limit. Clamp S to fit split scratch and tile counters.
  while (S > 1 && (rct > kTc2MaxTiles || static_cast<int64_t>(S) * 8 * total_rows > kTc2WsFloats)) --S;
  return S;
}

// ---------------------------------------------------------------------------------------------------------------
// NP passes of 4 tokens (T <= 4: 1, T = 8: 2). Block b: K slice s = b % S, tiles b / S, b / S + gridDim.x / S, ...
// Items = (tile, super-block). Per item a warp loads its 8 rows' super-block words row by row (coalesced 32-bit loads:
// load j = row j / 2, word lane + 32 (j & 1)), one item ahead in registers; they go to the warp's shared copy just
// before use, and each lane reads its fragment words from there.
// PROBE (benches only): 1 = loads / copies / fragment reads without the MMA, 2 = no global loads after the first item
// (outputs garbage)
template <int F, int NP, class EP, int PROBE = 0>
__global__ void __launch_bounds__(kTc2Threads, (F == 14 && NP == 2) ? 1 : 2) tc2_kernel(const GemvArgs a, const EP ep, int S, int slot) {
  using D = Tc2<F>;
  using Raw = typename D::Raw;
  constexpr int NL = (D::WORDS + 31) / 32 * 8;  // loads per lane per item
  extern __shared__ __align__(16) uint8_t tc2_sm[];
  __shared__ float tc2_red[kTc2Warps][4 * NP];
  __shared__ float tc2_scl[4 * NP], tc2_inv[4 * NP];
  __shared__ int tc2_last;
  const int nb = a.ncols / D::QK, ntiles = (a.total_rows + kTc2Rows - 1) / kTc2Rows;
  const int s = static_cast<int>(blockIdx.x) % S, tb = static_cast<int>(blockIdx.x) / S, tstep = static_cast<int>(gridDim.x) / S;
  const int sb0 = (s * nb) / S, sb1 = ((s + 1) * nb) / S, nsb = sb1 - sb0;
  const int KR = nsb * D::QK, KRP = KR + 4;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4;
  const int rr = t4 + 4 * h;  // A row of the lane in its warp's 8
  const int n = active_rows(a.hdr, a.rows, 4 * NP);
  const int nt_b = tb < ntiles ? (ntiles - 1 - tb) / tstep + 1 : 0;
  const int ni = nt_b * nsb;
  uint32_t* wsm = reinterpret_cast<uint32_t*>(tc2_sm) + warp * 8 * D::RS;
  __half* xsm = reinterpret_cast<__half*>(tc2_sm + static_cast<size_t>(kTc2Warps) * 8 * D::RS * 4);
  // the warp's 8-row group of a tile (segments hold multiples of 8 rows; groups past the matrix reuse its last group
  // and are never stored): first row's bytes at the slice start, row stride
  struct Grp { const uint8_t* p; int64_t rb; };
  auto grp = [&](int tile) {
    const int r0 = min(tile * kTc2Rows + warp * 8, a.total_rows - 8);
    int sg, lo;
    seg_of(a, r0, sg, lo);
    return Grp{a.seg[sg].w + static_cast<int64_t>(lo) * a.seg[sg].row_bytes + static_cast<int64_t>(sb0) * D::BLOCK, a.seg[sg].row_bytes};
  };
  int lt = tb, lsb = 0, nload = 0;
  Grp lg = ni > 0 ? grp(lt) : Grp{a.seg[0].w, 0};
  uint32_t raw[NL];
  auto load_next = [&]() {
    if (PROBE != 2 || nload++ == 0) {
#pragma unroll
      for (int j = 0; j < NL; ++j) {
        const int w = lane + 32 * (j & 1);
        const uintptr_t blk = reinterpret_cast<uintptr_t>(lg.p + (j >> 1) * lg.rb + lsb * D::BLOCK);
        if (w < D::WORDS) raw[j] = wld(reinterpret_cast<const uint32_t*>(blk & ~uintptr_t(3)) + w);
      }
    }
    if (++lsb == nsb) {
      lsb = 0, lt += tstep;
      if (lt < ntiles) lg = grp(lt);
    }
  };
  if (ni > 0) load_next();
  // 1. activations of the slice: per-token amax -> power-of-two scale, then hi / lo fp16 rows (once per block)
  const float* xs0 = a.x + static_cast<int64_t>(sb0) * D::QK;
  {
    float am[4 * NP];
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) am[t] = 0.f;
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kTc2Threads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t)
        if (t < n) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
          am[t] = fmaxf(am[t], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
    for (int t = 0; t < 4 * NP; ++t) {
      am[t] = warp_max_pos_f32(am[t]);
      if (lane == 0) tc2_red[warp][t] = am[t];
    }
    __syncthreads();
    if (threadIdx.x < 4 * NP) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < kTc2Warps; ++w) m = fmaxf(m, tc2_red[w][threadIdx.x]);
      int e = 0;
      if (m > 0.f && isfinite(m)) frexpf(m, &e);  // m = f 2^e, f in [0.5, 1): m / 2^(e - 14) in [2^13, 2^14)
      e = max(min(e, 120), -110);
      tc2_scl[threadIdx.x] = ldexpf(1.f, e - 14);
      tc2_inv[threadIdx.x] = ldexpf(1.f, 14 - e);
    }
    __syncthreads();
    for (int k4 = threadIdx.x; k4 < KR / 4; k4 += kTc2Threads)
#pragma unroll
      for (int t = 0; t < 4 * NP; ++t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < n) v = __ldg(reinterpret_cast<const float4*>(xs0 + static_cast<int64_t>(t) * a.ldx) + k4);
        const float inv = tc2_inv[t];
        const float y0 = v.x * inv, y1 = v.y * inv, y2 = v.z * inv, y3 = v.w * inv;  // exact (power of two)
        const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        const int p = t >> 2, c = t & 3;
        uint2 uh, ul;
        uh.x = *reinterpret_cast<const uint32_t*>(&h0), uh.y = *reinterpret_cast<const uint32_t*>(&h1);
        ul.x = *reinterpret_cast<const uint32_t*>(&l0), ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + c) * KRP + 4 * k4) = uh;
        *reinterpret_cast<uint2*>(xsm + static_cast<int64_t>(8 * p + 4 + c) * KRP + 4 * k4) = ul;
      }
    __syncthreads();
  }
  // 2. the items: compute cursor (tile ct, super-block csb)
  const int btok = t4 + 4 * h;                                   // B column of the lane
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;  // A-row lanes of this lane's C rows
  const __half* xl = xsm + static_cast<int64_t>(btok) * KRP;
  float* ws = g_tc2_ws[slot];
  float acc[NP][8];
  int ct = tb, csb = 0;
  Grp cg = ni > 0 ? grp(ct) : Grp{a.seg[0].w, 0};
#pragma unroll 1
  for (int it = 0; it < ni; ++it) {
    // this item's words -> the warp's copy; the next item's loads go out
    __syncwarp();
#pragma unroll
    for (int j = 0; j < NL; ++j) {
      const int w = lane + 32 * (j & 1);
      if (w < D::WORDS) wsm[(j >> 1) * D::RS + w] = raw[j];
    }
    __syncwarp();
    if (it + 1 < ni) load_next();
    if (csb == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p][i] = 0.f;
    const uint32_t sh = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(cg.p + rr * cg.rb + csb * D::BLOCK) & 3) * 8;
    const uint32_t* srow = wsm + rr * D::RS;
#pragma unroll
    for (int half = 0; half < D::HALVES; ++half) {
      Raw cur;
      D::read(srow, half, qp, sh, cur);
      if constexpr (PROBE == 1) {
        uint32_t x = cur.d ^ cur.sh ^ cur.sc[0] ^ cur.sc[1] ^ cur.sc[2];
#pragma unroll
        for (int i = 0; i < 5; ++i) x ^= cur.ql[i] ^ cur.qh[i];
        acc[0][0] = __uint_as_float(__float_as_uint(acc[0][0]) ^ x);
      } else {
        float sa_lo, sa_hi;
        D::scales(cur, qp, sa_lo, sa_hi);
        const float c0_lo = __shfl_sync(0xffffffffu, sa_lo, src0), c1_lo = __shfl_sync(0xffffffffu, sa_lo, src1);
        const float c0_hi = __shfl_sync(0xffffffffu, sa_hi, src0), c1_hi = __shfl_sync(0xffffffffu, sa_hi, src1);
        const __half* xb = xl + (csb * D::HALVES + half) * D::KH;
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
          Tc2Acc cs_acc[NP];
#pragma unroll
          for (int p = 0; p < NP; ++p) tc2_mma_zero(cs_acc[p]);
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
            uint32_t a0, a1, a2, a3;
            D::frag(cur, qp, 2 * m2, hs, a0, a1);
            D::frag(cur, qp, 2 * m2 + 1, hs, a2, a3);
            Tc2A8 a8;
            tc2_prep_a8(a8, a0, a1, a2, a3);
            const int c = D::col(qp, 2 * m2, hs);
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const uint2 bb0 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c);
              const uint2 bb1 = *reinterpret_cast<const uint2*>(xb + static_cast<int64_t>(8 * p) * KRP + c + 4);
              tc2_mma2_acc(cs_acc[p], a8, bb0.x, bb0.y, bb1.x, bb1.y);
            }
          }
          const float s0 = hs ? c0_hi : c0_lo, s1 = hs ? c1_hi : c1_lo;
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            float cs[8];
            tc2_mma_unpack(cs, cs_acc[p]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
          }
        }
      }
    }
    if (++csb < nsb) continue;
    // 3. tile ct done: the quadpairs' tiles (lanes L, L ^ 4, L ^ 8, L ^ 12 hold the same element), hi + lo, scale
    const int row0 = ct * kTc2Rows + warp * 8;
#pragma unroll
    for (int p = 0; p < NP; ++p)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
    // C element i: row (L & 1) + (i & 2) + 4 h, column (i & 4) + (L & 2) + (i & 1); column c < 4 = hi of token c
    if (qp == 0)
#pragma unroll
      for (int p = 0; p < NP; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i & 4) continue;
          const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
          const float v = __fmul_rn(acc[p][i] + acc[p][i + 4], tc2_scl[t]);
          if (r < a.total_rows && t < n) {
            if (S == 1) {
              int sg, lo;
              seg_of(a, r, sg, lo);
              ep_store_compact(ep, a, sg, lo, t, v);
            } else {
              ws[(static_cast<int64_t>(s) * 8 + t) * a.total_rows + r] = v;
            }
          }
        }
    if (S > 1) {
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        tc2_last = atomicAdd(&g_tc2_cnt[slot][ct], 1u) == static_cast<unsigned>(S - 1);
      }
      __syncthreads();
      if (tc2_last) {
        __threadfence();
        for (int e = threadIdx.x; e < kTc2Rows * 4 * NP; e += kTc2Threads) {
          const int t = e / kTc2Rows, r = ct * kTc2Rows + e % kTc2Rows;
          if (r >= a.total_rows || t >= n) continue;
          float v = 0.f;
          for (int k = 0; k < S; ++k) v += __ldcg(ws + (static_cast<int64_t>(k) * 8 + t) * a.total_rows + r);
          int sg, lo;
          seg_of(a, r, sg, lo);
          ep_store_compact(ep, a, sg, lo, t, v);
        }
        if (threadIdx.x == 0) g_tc2_cnt[slot][ct] = 0u;
      }
    }
    csb = 0, ct += tstep;
    if (ct < ntiles) cg = grp(ct);
  }
}


inline bool tc2_supported(int type, const GemvArgs& a, int R = 4) {
  if (type != T_Q6_K || a.ncols % 256 != 0 || a.total_rows < 8 || a.nseg < 1) return false;
  for (int i = 0; i < a.nseg; ++i)
    if (a.seg[i].rows % 8 != 0 || a.seg[i].row_bytes % 2 != 0) return false;
  const int S = tc2_splits<T_Q6_K>(a.ncols, a.total_rows);
  const int np = R > 4 ? 2 : 1;
  if (tc2_smem<T_Q6_K>(a.ncols, S, np) > tc2_max_blk_smem()) return false;
  const int ntiles = (a.total_rows + kTc2Rows - 1) / kTc2Rows;
  // NP2 of a large unsplit head is outside this prototype's shared-memory range; keep the validated parent path.
  if (R > 4 && S == 1 && static_cast<int64_t>(2) * 8 * a.total_rows > kTc2WsFloats) return false;
  return S == 1 || (ntiles <= kTc2MaxTiles && static_cast<int64_t>(S) * 8 * a.total_rows <= kTc2WsFloats);
}

// per kernel instance and device: the dynamic shared-memory opt-in (raised to the largest size asked; the first call
// per shape must come before graph capture) and the resident blocks per SM at that size
template <int F, int NP, class EP, int PROBE = 0>
inline int tc2_prepare(size_t smem) {
  struct Rec { size_t smem; int bps; };
  static std::mutex mu;
  static std::vector<std::pair<int, Rec>> recs;  // (device, last size, its blocks per SM)
  int dev = 0;
  VX_CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> g(mu);
  size_t opt = 0;
  for (auto& e : recs)
    if (e.first == dev) {
      if (e.second.smem == smem) return e.second.bps;
      opt = std::max(opt, e.second.smem);
    }
  if (smem > 48 * 1024 && smem > opt)
    VX_CK(cudaFuncSetAttribute(tc2v3::tc2_kernel<F, NP, EP, PROBE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  int bps = 0;
  VX_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, tc2v3::tc2_kernel<F, NP, EP, PROBE>, kTc2Threads, smem));
  bps = std::max(bps, 1);
  recs.push_back({dev, {smem, bps}});
  return bps;
}
template <int F, class EP = EpStore, int PROBE = 0>
inline void tc2_launch_f(const GemvArgs& a, int T, cudaStream_t st, const EP& ep = EP{}) {
  if constexpr (Tc2Ok<F>::value) {
    using D = Tc2<F>;
    const int S = tc2_splits<F>(a.ncols, a.total_rows);
    const int ntiles = (a.total_rows + kTc2Rows - 1) / kTc2Rows;
    const int slot = S > 1 ? tc2_slot(st) : 0;
    if (S > 1 && (ntiles > kTc2MaxTiles || static_cast<int64_t>(S) * 8 * a.total_rows > kTc2WsFloats))
      ::vx::fail("tc2: split scratch too small ({} tiles, S {}, rows {})", ntiles, S, a.total_rows);
    const int np = T > 4 ? 2 : 1;
    const size_t smem = tc2_smem<F>(a.ncols, S, np);
    const int bps = np == 1 ? tc2_prepare<F, 1, EP, PROBE>(smem) : tc2_prepare<F, 2, EP, PROBE>(smem);
    const int bps_run = tc2_bps_cap_tls() > 0 && tc2_bps_cap_tls() < bps ? tc2_bps_cap_tls() : bps;  // optional side-stream occupancy cap
    const int per_s = std::min(ntiles, std::max(1, bps_run * tc2_sms() / S));  // resident blocks of each K slice
    const int grid = per_s * S;
    if (np == 1) tc2v3::tc2_kernel<F, 1, EP, PROBE><<<grid, kTc2Threads, smem, st>>>(a, ep, S, slot);
    else tc2v3::tc2_kernel<F, 2, EP, PROBE><<<grid, kTc2Threads, smem, st>>>(a, ep, S, slot);
  }
}
inline void launch_tc2(int type, const GemvArgs& a, int T, cudaStream_t st) {
  if (!tc2v3::tc2_supported(type, a, T)) return ::vx::kern::dense::launch_tc2(type, a, T, st);
  if (type == T_Q6_K) tc2v3::tc2_launch_f<T_Q6_K>(a, T, st);
}
template <class EP>
inline void launch_tc2_ep(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  if (!tc2v3::tc2_supported(type, a, T)) return ::vx::kern::dense::launch_tc2_ep(type, a, T, ep, st);
  if (type == T_Q6_K) tc2v3::tc2_launch_f<T_Q6_K, EP>(a, T, st, ep);
}


}  // namespace vx::kern::dense::tc2v3
