#pragma once
// device sampler, CUDA side: the block execution policy for src/spec/dsampler.h and the three kernels that run
// after the Head step - build (one block per row: target rows of a verify window, or drafter rows), draw (sampled
// drafts from q'), walk (one block per request: the acceptance walk, writing exec::VerifyOut). Compiled inside the
// engine TU (engine_track.cuh).
//
// Determinism: every reduction has one fixed order for a given block size - warp w owns the contiguous segment w
// of [0, n), its lanes stride through it, lane sums meet in a fixed shuffle tree, warp sums in warp order - so the
// result does not depend on the batch, the grid or timing. "First index" queries (nth, first_cum, compact) find the
// warp by its segment total, then scan that warp's segment in index order with ballots.
#include <cstdint>

#include "exec/sampling.h"
#include "spec/dsampler.h"

namespace vx::spec::ds {

template <int NT>
struct DevExec {
  static_assert(NT % 32 == 0 && NT >= 64 && NT <= 1024, "block of whole warps");
  static constexpr int NW = NT / 32;
  struct Smem {
    uint64_t k[kMaxList];
    uint32_t h[kHist];
    double wd[NW];
    float wf[NW];
    int32_t wi[NW];
    uint32_t wu[NW];
    uint32_t wo[NW];
    uint64_t bc;
    double bd;
    int32_t bi;
  };
  Smem& s;
  __device__ explicit DevExec(Smem& sm) : s(sm) {}

  __device__ static int lane() { return threadIdx.x & 31; }
  __device__ static int warp() { return threadIdx.x >> 5; }
  __device__ static void seg(int n, int w, int* lo, int* hi) {
    const int per = (n + NW - 1) / NW;
    *lo = min(w * per, n);
    *hi = min(*lo + per, n);
  }
  __device__ void sync() { __syncthreads(); }

  template <class F> __device__ void for_each(int n, const F& f) {
    for (int i = threadIdx.x; i < n; i += NT) f(i);
  }
  template <class F> __device__ float max_f(int n, const F& f) {
    float m = neg_inf();
    for (int i = threadIdx.x; i < n; i += NT) m = fmaxf(m, f(i));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane() == 0) s.wf[warp()] = m;
    __syncthreads();
    float r = s.wf[0];
    for (int w = 1; w < NW; ++w) r = fmaxf(r, s.wf[w]);
    __syncthreads();
    return r;
  }
  template <class F> __device__ int min_i(int n, const F& f) {
    int m = kIntMax;
    for (int i = threadIdx.x; i < n; i += NT) m = min(m, f(i));
    for (int o = 16; o; o >>= 1) m = min(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane() == 0) s.wi[warp()] = m;
    __syncthreads();
    int r = s.wi[0];
    for (int w = 1; w < NW; ++w) r = min(r, s.wi[w]);
    __syncthreads();
    return r;
  }
  template <class F> __device__ uint32_t count(int n, const F& f) {
    uint32_t c = 0;
    for (int i = threadIdx.x; i < n; i += NT) c += f(i) ? 1u : 0u;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane() == 0) s.wu[warp()] = c;
    __syncthreads();
    uint32_t r = 0;
    for (int w = 0; w < NW; ++w) r += s.wu[w];
    __syncthreads();
    return r;
  }
  // segment sum of warp w (lanes stride, fixed shuffle tree; the total in every lane)
  template <class F> __device__ double seg_sum(int lo, int hi, const F& f) {
    double a = 0;
    for (int i = lo + lane(); i < hi; i += 32) a += f(i);
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
  }
  template <class F> __device__ __noinline__ double sum_d(int n, const F& f) {
    int lo, hi;
    seg(n, warp(), &lo, &hi);
    const double a = seg_sum(lo, hi, f);
    if (lane() == 0) s.wd[warp()] = a;
    __syncthreads();
    double r = 0;
    for (int w = 0; w < NW; ++w) r += s.wd[w];
    __syncthreads();
    return r;
  }
  template <class F> __device__ int nth(int n, const F& f, uint32_t kth) {
    int lo, hi;
    seg(n, warp(), &lo, &hi);
    uint32_t c = 0;
    for (int i = lo + lane(); i < hi; i += 32) c += f(i) ? 1u : 0u;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane() == 0) s.wu[warp()] = c;
    if (threadIdx.x == 0) s.bi = kIntMax;
    __syncthreads();
    uint32_t acc = 0, need = 0;
    int W = -1;
    for (int w = 0; w < NW; ++w) {
      if (acc + s.wu[w] >= kth) {
        W = w, need = kth - acc;
        break;
      }
      acc += s.wu[w];
    }
    if (warp() == W) {
      for (int base = lo; base < hi; base += 32) {
        const int i = base + lane();
        uint32_t bal = __ballot_sync(0xffffffffu, i < hi && f(i));
        const uint32_t cnt = __popc(bal);
        if (need <= cnt) {
          for (uint32_t q = 1; q < need; ++q) bal &= bal - 1;
          if (lane() == 0) s.bi = base + __ffs(bal) - 1;
          break;
        }
        need -= cnt;
      }
    }
    __syncthreads();
    const int r = s.bi;
    __syncthreads();
    return r;
  }
  template <class F> __device__ __noinline__ int first_cum(int n, const F& f, double target, double* before, bool ge = false) {
    int lo, hi;
    seg(n, warp(), &lo, &hi);
    const double a = seg_sum(lo, hi, f);
    if (lane() == 0) s.wd[warp()] = a;
    if (threadIdx.x == 0) s.bi = kIntMax;
    __syncthreads();
    double acc = 0;
    int W = -1;
    for (int w = 0; w < NW; ++w) {
      if (s.wd[w] > 0 && (ge ? target <= acc + s.wd[w] : target < acc + s.wd[w])) {
        W = w;
        break;
      }
      acc += s.wd[w];
    }
    if (W < 0 && threadIdx.x == 0) s.bd = acc;
    if (warp() == W) {
      double run = acc;
      int last = -1;
      double last_before = acc;
      bool done = false;
      for (int base = lo; base < hi && !done; base += 32) {
        const int i = base + lane();
        const double v = i < hi ? f(i) : 0.0;
        double incl = v;  // inclusive scan in lane order (fixed)
        for (int o = 1; o < 32; o <<= 1) {
          const double u = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane() >= o) incl += u;
        }
        const uint32_t bal = __ballot_sync(0xffffffffu, v > 0 && (ge ? target <= run + incl : target < run + incl));
        const uint32_t pos = __ballot_sync(0xffffffffu, v > 0);
        if (bal) {
          const int L = __ffs(bal) - 1;
          const double bef = __shfl_sync(0xffffffffu, run + incl - v, L);
          if (lane() == 0) s.bi = base + L, s.bd = bef;
          done = true;
        } else {
          if (pos) {
            const int L = 31 - __clz(pos);
            last = base + L;
            last_before = __shfl_sync(0xffffffffu, run + incl - v, L);
          }
          run += __shfl_sync(0xffffffffu, incl, 31);
        }
      }
      if (!done && lane() == 0) s.bi = last >= 0 ? last : kIntMax, s.bd = last_before;  // rounding: the warp's last item
    }
    __syncthreads();
    const int r = s.bi;
    *before = s.bd;
    __syncthreads();
    return r;
  }
  // Fused single-pass sum_d + first_cum(u * total): bit-exact to calling sum_d then first_cum, halving vocab passes.
  template <class F> __device__ __noinline__ int pick_cum(int n, const F& f, double u) {
    int lo, hi;
    seg(n, warp(), &lo, &hi);
    const double a = seg_sum(lo, hi, f);
    if (lane() == 0) s.wd[warp()] = a;
    if (threadIdx.x == 0) s.bi = kIntMax;
    __syncthreads();
    double total = 0;
    for (int w = 0; w < NW; ++w) total += s.wd[w];
    const double target = u * total;
    double acc = 0;
    int W = -1;
    for (int w = 0; w < NW; ++w) {
      if (s.wd[w] > 0 && target < acc + s.wd[w]) {
        W = w;
        break;
      }
      acc += s.wd[w];
    }
    if (warp() == W) {
      double run = acc;
      int last = -1;
      bool done = false;
      for (int base = lo; base < hi && !done; base += 32) {
        const int i = base + lane();
        const double v = i < hi ? f(i) : 0.0;
        double incl = v;
        for (int o = 1; o < 32; o <<= 1) {
          const double up = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane() >= o) incl += up;
        }
        const uint32_t bal = __ballot_sync(0xffffffffu, v > 0 && target < run + incl);
        const uint32_t pos = __ballot_sync(0xffffffffu, v > 0);
        if (bal) {
          const int L = __ffs(bal) - 1;
          if (lane() == 0) s.bi = base + L;
          done = true;
        } else {
          if (pos) last = base + (31 - __clz(pos));
          run += __shfl_sync(0xffffffffu, incl, 31);
        }
      }
      if (!done && lane() == 0) s.bi = last >= 0 ? last : kIntMax;
    }
    __syncthreads();
    const int r = s.bi;
    __syncthreads();
    return r;
  }
  template <class P, class O> __device__ void compact(int n, const P& pred, const O& out) {
    int lo, hi;
    seg(n, warp(), &lo, &hi);
    uint32_t c = 0;
    for (int i = lo + lane(); i < hi; i += 32) c += pred(i) ? 1u : 0u;
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane() == 0) s.wu[warp()] = c;
    __syncthreads();
    uint32_t off = 0;
    for (int w = 0; w < warp(); ++w) off += s.wu[w];
    for (int base = lo; base < hi; base += 32) {
      const int i = base + lane();
      const bool p = i < hi && pred(i);
      const uint32_t bal = __ballot_sync(0xffffffffu, p);
      if (p) out(i, static_cast<int>(off + __popc(bal & ((1u << lane()) - 1u))));
      off += __popc(bal);
    }
    __syncthreads();
  }
  __device__ void hist_clear() {
    for (int i = threadIdx.x; i < kHist; i += NT) s.h[i] = 0;
  }
  // plain shared atomics: a warp-aggregated version (__match_any_sync) measured slower on sm_70 (build R=1
  // 536 -> 593 us), the passes themselves are the cost
  __device__ void hist_add(uint32_t b) { atomicAdd(&s.h[b], 1u); }
  __device__ uint32_t hist(uint32_t b) const { return s.h[b]; }
  __device__ uint64_t* keys() { return s.k; }
  // bitonic sort of keys()[0..n) descending (n <= kMaxList; padding keys 0 sort last)
  __device__ void sort_desc(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    for (int i = n + threadIdx.x; i < m; i += NT) s.k[i] = 0;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1)
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int i = threadIdx.x; i < (m >> 1); i += NT) {
          const int lo = 2 * stride * (i / stride) + (i % stride), hi = lo + stride;
          const bool desc = (lo & size) == 0;
          const uint64_t a = s.k[lo], b = s.k[hi];
          if ((a < b) == desc) s.k[lo] = b, s.k[hi] = a;
        }
        __syncthreads();
      }
  }
  template <class F> __device__ uint64_t serial_u(const F& f) {
    if (threadIdx.x == 0) s.bc = f();
    __syncthreads();
    const uint64_t r = s.bc;
    __syncthreads();
    return r;
  }
};

inline constexpr int kBuildBlock = 1024;  // one block per row: a single SM streams the row, so the widest block
inline constexpr int kBlock = 512;        // walk / draw: list work (1,024 measured slower there: 18 vs 11 us; faster only for wide rows)

// ---- kernels -------------------------------------------------------------------------------------------------------------
struct BuildJob {
  int32_t row;      // row of `rows` (transformed in place)
  int32_t mask;     // index into the mask table (V/32 words each), -1 = none
  int32_t pen_off, pen_n;
  int32_t param;    // Params index (request)
  int32_t drafter;  // 1: q' (q-only pruning applies)
  int32_t out;      // RowDist / list slot
  int32_t reserved;
};
#ifndef VX_DSAMPLER_DEV_NO_GLOBALS
__global__ void __launch_bounds__(kBuildBlock) ds_build(const BuildJob* jobs, const Params* params, float* rows, int V, const uint32_t* masks,
                                                   const int32_t* pen_tok, const int32_t* pen_cnt, RowDist* dists, int32_t* list_ids, double* list_e,
                                                   int cap) {
  __shared__ DevExec<kBuildBlock>::Smem sm;
  DevExec<kBuildBlock> x(sm);
  const BuildJob j = jobs[blockIdx.x];
  Params p = params[j.param];
  p.cap = min(p.cap, cap);
  RowDist d;
  build(x, rows + static_cast<size_t>(j.row) * V, V, j.mask >= 0 ? masks + static_cast<size_t>(j.mask) * ((V + 31) / 32) : nullptr,
        pen_tok + j.pen_off, pen_cnt + j.pen_off, j.pen_n, p, j.drafter != 0, list_ids + static_cast<size_t>(j.out) * cap,
        list_e + static_cast<size_t>(j.out) * cap, d);
  if (threadIdx.x == 0) dists[j.out] = d;
}

struct RowSet {  // where built rows live: RowDist and list of slot r, transformed row row_of[r] (null: r)
  const RowDist* dists;
  const float* rows;
  const int32_t* ids;
  const double* e;
  const int32_t* row_of;
  int32_t cap, V;
  __device__ View view(int r) const {
    View v;
    v.d = dists[r];
    v.w = rows + static_cast<size_t>(row_of ? row_of[r] : r) * V;
    v.ids = ids + static_cast<size_t>(r) * cap;
    v.e = e + static_cast<size_t>(r) * cap;
    return v;
  }
};

struct DrawJob {
  int32_t q;      // slot of q' in the drafter RowSet
  int32_t k, pos, node, param, out;
  int32_t reserved[2];
};
__global__ void __launch_bounds__(kBlock) ds_draw(const DrawJob* jobs, const Params* params, RowSet qs, int32_t* out_tok, double* out_q) {
  __shared__ DevExec<kBlock>::Smem sm;
  DevExec<kBlock> x(sm);
  const DrawJob j = jobs[blockIdx.x];
  const PhiloxRng rng{params[j.param].seed};
  __shared__ int32_t tk[kMaxCand];
  __shared__ double qp[kMaxCand];
  const int k = min(j.k, kMaxCand);
  // draw_drafts writes from every thread with the same values; keep the shared copies and write out once
  int32_t t_loc[kMaxCand];
  double q_loc[kMaxCand];
  draw_drafts(x, qs.V, qs.view(j.q), k, j.pos, j.node, rng, t_loc, q_loc);
  if (threadIdx.x == 0)
    for (int d = 0; d < k; ++d) tk[d] = t_loc[d], qp[d] = q_loc[d];
  __syncthreads();
  for (int d = threadIdx.x; d < k; d += kBlock) out_tok[j.out + d] = tk[d], out_q[j.out + d] = qp[d];
}

struct WalkJob {
  int32_t req;       // request slot (VerifyOut.req)
  int32_t node0;     // first WNode of this request
  int32_t cand0;     // first candidate entry
  int32_t root_pos;
  int32_t param;
  int32_t reserved[3];
};
// S2-owned result envelope; the shared exec::VerifyOut ABI stays unchanged.
struct DeviceWalkOut {
  exec::VerifyOut verify;
  int32_t relaxed;
};
// Separate __noinline__ entry points for relaxed vs probabilistic walk so CUDA 12.8 ptxas on Blackwell
// (sm_120a/sm_121a) never merges the two unbounded for(;;) barrier CFGs inside ds_walk (which otherwise
// triggers a ptxas -O1..-O3 miscompilation causing wrong bonus tokens and infinite CTA hangs).
__device__ __noinline__ void ds_walk_relaxed_body(DevExec<kBlock>& x, const WNode* nd, const int32_t* cand,
                                                  const Params& p, const RowSet& tgt, WalkOut& w) {
  walk_relaxed(x, tgt.V, nd, cand, [&](int r) { return tgt.view(r); }, p.relax_r, w,
               p.mtp3_runner_up != 0, p.special_start);
}
__device__ __noinline__ void ds_walk_plain_body(DevExec<kBlock>& x, const WNode* nd, const int32_t* cand,
                                                const RowSet& tgt, const RowSet& qs, int32_t root_pos,
                                                const PhiloxRng& rng, Cur& cur, WalkOut& w) {
  walk(x, tgt.V, nd, cand, [&](int r) { return tgt.view(r); }, [&](int r) { return qs.view(r); },
       root_pos, rng, cur, w);
}

// WNode.row = target RowSet slot (= window row), WNode.qrow = drafter RowSet slot.
__global__ void __launch_bounds__(kBlock) ds_walk(const WalkJob* jobs, const WNode* nodes, const int32_t* cand, const Params* params, RowSet tgt,
                                                  RowSet qs, DeviceWalkOut* out) {
  __shared__ DevExec<kBlock>::Smem sm;
  DevExec<kBlock> x(sm);
  const WalkJob j = jobs[blockIdx.x];
  const Params p = params[j.param];
  const PhiloxRng rng{p.seed};
  const WNode* nd = nodes + j.node0;
  Cur cur;
  WalkOut w;
  if (p.relax_r >= 0.f)
    ds_walk_relaxed_body(x, nd, cand + j.cand0, p, tgt, w);
  else
    ds_walk_plain_body(x, nd, cand + j.cand0, tgt, qs, j.root_pos, rng, cur, w);
  if (threadIdx.x == 0) {
    exec::VerifyOut o{};
    o.req = j.req;
    o.n_accept = w.n_accept;
    for (int k = 0; k < w.n_accept && k < exec::kVerifyMaxPath; ++k) o.path[k] = nd[w.path[k]].row;
    o.bonus = w.bonus;
    o.flags = (w.flags & kWalkError) ? exec::kVerifyHost : 0u;
    out[blockIdx.x] = DeviceWalkOut{o, params[j.param].relax_r >= 0.f ? w.rejections : 0};
  }
}

#endif  // !VX_DSAMPLER_DEV_NO_GLOBALS
}  // namespace vx::spec::ds
