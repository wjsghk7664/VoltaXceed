#pragma once
// S5 SSD gate (device side of the expert tier, tier/expert_tier.h).
// Runs in the Moe step of every layer after the routing and before S3's plan kernel, 1 CTA:
//  1. per-conversation use bits (the RAM market's conversation weight): cell (row, rank) -> conv = rows[row].req
//  2. conservatively prepare every valid raw routed expert without Ready VRAM/RAM. No liveSSD bitmap,
//     tail/Q2/P3 rank or pruning filter in v1 conservative mode: the offload stage owns loss policy.
//  3. post one request per such expert in the pinned ring, publishing head after __threadfence_system
//  4. wait for each ack (ld.acquire.sys), zero the stale entry it names (a transient slot taken over), write the RAM
//     entry of the expert in the device table. S3's plan then handles it as an ordinary RAM miss (CPU lane or pull).
// Unavoidable SSD misses block until satisfied (lossless). The wait is summed into the ring's wait_ns (exposure).
// Include from the engine's translation unit only (CUDA).
#include <cuda_runtime.h>

#include <cstdint>

#include "exec/window.h"
#include "offload/fixed_loss_policy.h"
#include "offload/loss_policy.h"
#include "tier/conservative_gate_contract.h"
#include "tier/expert_tier.h"

namespace vx::tier {

struct GateDev {
  const uint64_t* vram_ptr = nullptr;   // S3 market device table [NL * E] (0 = not in VRAM)
  uint64_t* host_ptr = nullptr;         // tier device table [NL * E] (0 = not in RAM)
  uint32_t* conv_bits = nullptr;        // [kMaxConv][NL][E / 32]
  uint32_t* seq = nullptr;              // device counter of posted requests
  GateRegion* ring = nullptr;           // device-mapped address of the pinned ring
  const exec::Row* rows = nullptr;      // actual window rows; missing mapping is an error
  int NL = 0, E = 0, NU = 0;
  int rows_cap = 0, requests = 0;
  // EffectiveCells (s3:gate_elide): fixed static cell policy (P3 top-k, Q2 rank 8, static tail rank 7 - the
  // only ones a tier admits), decided here exactly as k_plan decides it (loss::decide_static, rows never pruned here:
  // a pruned row is read as before). An expert all of whose cells are skipped is neither read nor counted as used.
  // elide = 0: every raw routed expert (the conservative gate v1).
  int elide = 0;
  const uint8_t* topk = nullptr;        // [NL] P3 per-layer top-k or null
  int q2_rank = -1, tail_rank = -1, tail_depth = -1, tail_depth_rank = -1, global_layer_begin = 0;
  offload::loss::Q2View q2{};
  offload::loss::ProtectedView protected_set{};
  // Q2 live set (s3:q2_live; -1 off, requires elide): cells of rank >= q2_live of an unread SSD expert are
  // held back; an expert with no computed cell below that rank is not read and goes into this layer's row (k_plan skips
  // its cells), the others' held-back cells count as used after the loop. Row [NL][16] words + the window epoch per layer.
  int q2_live = -1;
  int q2_live_spec = -1;
  const uint32_t* ssd_bits = nullptr;
  uint32_t* q2_live_words = nullptr;
  uint32_t* q2_live_epoch = nullptr;
};

struct alignas(64) GatePendingLayer {
  uint32_t epoch;
  int32_t layer;
  int32_t n;
  uint32_t first;
  int32_t n_err;
  int32_t sync_fallback;
  uint32_t need[16];
  int16_t list[512];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__device__ __forceinline__ void __nanosleep(unsigned int) {
  asm volatile("" ::: "memory");
}
#endif
namespace gate_dev {
inline constexpr unsigned long long kGateTimeoutNs = 30'000'000'000ull;  // 30 s bounded ACK spin guard
__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  asm volatile("ld.volatile.global.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(p) : "memory");
#endif
  return v;
}
__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("membar.sys;\n\tst.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
}  // namespace gate_dev

__global__ void __launch_bounds__(512) k_ssd_gate(GateDev G, const exec::WindowHeader* hdr, int l, const int32_t* chosen) {
  __shared__ uint32_t need[16];        // 512-bit set of this layer's experts to read (E <= 512)
  __shared__ uint32_t raw[16];         // the same set without the cell policy (the elided count)
  __shared__ uint32_t lo[16];          // diagnostic: of raw, experts with a cell of rank < 7 (the rest = rank >= 7 only)
  __shared__ uint32_t hiq[16];         // q2_live: of raw, experts with a computed cell of rank >= q2_live (held back)
  __shared__ uint32_t n_lc;            // q2_live: held-back cells of the experts left unread
  __shared__ int16_t list[512];
  __shared__ uint32_t first;
  __shared__ int n, n_err;
  const int t = threadIdx.x;
  const int R = hdr->n_rows, NU = G.NU, E = G.E;
  const int W = E / 32;
  if (t < 16) need[t] = 0u, raw[t] = 0u, lo[t] = 0u, hiq[t] = 0u;
  if (t == 0) n_lc = 0u;
  if (t == 0) n_err = (R < 0 || R > G.rows_cap || !G.rows || l < 0 || l >= G.NL ||
                       E <= 0 || E > 512 || E % 32 != 0 || NU <= 0 || NU > E || G.requests <= 0);
  __syncthreads();
  if (n_err) {
    if (t == 0) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
    return;  // S3 readiness guard must refuse dispatch; not a successful empty layer
  }
  const int C = R * NU;
  auto eff_q2_live = [&](int c, int ex) -> int {
    const int r = c / NU;
    if (R > 1 && r > 0 && G.rows && !(G.rows[r].flags & exec::kRowCommit) && G.rows[r].parent >= 0 && G.q2_live_spec >= 0) {
      const bool true_ssd = !G.ssd_bits || (((G.ssd_bits[l * W + ex / 32] >> (ex % 32)) & 1u) != 0u);
      if (true_ssd) return G.q2_live_spec;
    }
    return G.q2_live;
  };
  for (int c = t; c < C; c += blockDim.x) {
    const int ex = chosen[c];
    const int conv = G.rows[c / NU].req;
    if (conservative_gate::classify(true, conv, G.requests, ex, E) != conservative_gate::Cell::Valid) {
      atomicAdd(&n_err, 1);
      continue;  // invalid active expert is not padding
    }
    const int64_t ix = static_cast<int64_t>(l) * E + ex;
    const bool read = conservative_gate::needs_read(G.vram_ptr[ix], G.host_ptr[ix]);
    if (read) {
      atomicOr(&raw[ex / 32], 1u << (ex % 32));
    }
    if (G.elide) {
      if (offload::loss::decide_static(true, false, G.global_layer_begin + l, ex, c % NU, E, G.topk ? G.topk[l] : -1, G.q2_rank,
                                       G.tail_rank, G.q2, G.protected_set) != offload::loss::Reason::Compute)
        continue;  // k_plan skips this cell: it needs no source and is no use
      if (G.tail_depth >= 0 && G.tail_depth_rank > 0 &&
          offload::loss_policy::depth_drop(G.rows, R, NU, chosen, nullptr, c, false, G.tail_depth, G.tail_depth_rank))
        continue;  // deep draft-tree tail cells skipped by k_plan/k_route_plan need no SSD demand read
    }
    if (read && c % NU < 7) atomicOr(&lo[ex / 32], 1u << (ex % 32));
    if (G.q2_live >= 0 && read && c % NU >= eff_q2_live(c, ex)) {  // Q2 live set: decided once every cell of the expert is seen
      atomicOr(&hiq[ex / 32], 1u << (ex % 32));
      continue;
    }
    if (G.conv_bits) {
      if (conv >= 0 && conv < kMaxConv) atomicOr(&G.conv_bits[(static_cast<int64_t>(conv) * G.NL + l) * W + ex / 32], 1u << (ex % 32));
    }
    if (!read) continue;
    atomicOr(&need[ex / 32], 1u << (ex % 32));
  }
  __syncthreads();
  if (t == 0) {
    int dropped = 0, r7only = 0, live = 0;
    for (int w = 0; w < 16; ++w)
      dropped += __popc(raw[w] & ~need[w] & ~hiq[w]), r7only += __popc(need[w] & ~lo[w]), live += __popc(hiq[w] & ~need[w]);
    volatile GateWords* gw = &G.ring->w;  // one gate kernel at a time on the stream
    if (G.elide && dropped) gw->n_elided = gw->n_elided + static_cast<uint32_t>(dropped);
    if (r7only) gw->n_r7only = gw->n_r7only + static_cast<uint32_t>(r7only);
    if (live) gw->n_live = gw->n_live + static_cast<uint32_t>(live);
  }
  if (n_err) {
    if (t == 0) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
    return;  // publish no requests for a malformed layer
  }
  if (G.q2_live >= 0) {
    // Q2 live set: an expert to read with no computed cell below q2_live stays unread (need never got it); its cells go to
    // k_plan through this layer's row. A kept expert's held-back cells count as used now (the conversation use bits)
    for (int c = t; c < C; c += blockDim.x) {
      const int ex = chosen[c];
      if (c % NU < eff_q2_live(c, ex) || !((raw[ex / 32] >> (ex % 32)) & 1u))
        continue;  // not a held-back cell
      if (G.elide) {
        if (offload::loss::decide_static(true, false, G.global_layer_begin + l, ex, c % NU, E, G.topk ? G.topk[l] : -1, G.q2_rank,
                                         G.tail_rank, G.q2, G.protected_set) != offload::loss::Reason::Compute)
          continue;
        if (G.tail_depth >= 0 && G.tail_depth_rank > 0 &&
            offload::loss_policy::depth_drop(G.rows, R, NU, chosen, nullptr, c, false, G.tail_depth, G.tail_depth_rank))
          continue;
      }
      if (((hiq[ex / 32] & ~need[ex / 32]) >> (ex % 32)) & 1u) {
        atomicAdd(&n_lc, 1u);
      } else if (((need[ex / 32] >> (ex % 32)) & 1u) && G.conv_bits) {
        const int conv = G.rows[c / NU].req;
        if (conv >= 0 && conv < kMaxConv) atomicOr(&G.conv_bits[(static_cast<int64_t>(conv) * G.NL + l) * W + ex / 32], 1u << (ex % 32));
      }
    }
    if (t < W) G.q2_live_words[l * W + t] = hiq[t] & ~need[t];
    __syncthreads();
    if (t == 0) {
      G.q2_live_epoch[l] = hdr->epoch;  // k_plan of this window reads the row (same stream, next kernel)
      volatile GateWords* gw = &G.ring->w;
      if (n_lc) gw->n_live_cells = gw->n_live_cells + n_lc;
    }
  }
  if (t == 0) {
    int k = 0;
    for (int w = 0; w < W; ++w)
      for (uint32_t m = need[w]; m; m &= m - 1) list[k++] = static_cast<int16_t>(w * 32 + __ffs(m) - 1);
    n = k;
    if (k) {
      const uint32_t s0 = *G.seq;
      first = s0 + 1;
      for (int i = 0; i < k; ++i) {
        const uint32_t s = s0 + 1 + static_cast<uint32_t>(i);
        GateReq* r = &G.ring->req[s % kGateRing];
        r->layer = l;
        r->expert = list[i];
        r->epoch = hdr->epoch;
        __threadfence_system();
        gate_dev::st_rel_sys(&r->seq, s);
      }
      *G.seq = s0 + static_cast<uint32_t>(k);
      __threadfence_system();
      gate_dev::st_rel_sys(&G.ring->w.head, s0 + static_cast<uint32_t>(k));
    }
  }
  __syncthreads();
  if (n == 0) return;
  const unsigned long long t0 = gate_dev::gtime();
  for (int i = t; i < n; i += blockDim.x) {
    const uint32_t s = first + static_cast<uint32_t>(i);
    GateAck* a = &G.ring->ack[s % kGateRing];
    bool timed_out = false;
    while (gate_dev::ld_acq_sys(&a->seq) != s) {
      if (gate_dev::gtime() - t0 > gate_dev::kGateTimeoutNs) {
        timed_out = true;
        break;
      }
      __nanosleep(256);
    }
    if (timed_out) {
      atomicAdd(&n_err, 1);
      continue;
    }
    const volatile GateAck* va = a;
    const uint64_t ptr = va->ptr;
    const int32_t clear = va->clear;
    if (!conservative_gate::ack_payload_valid(va->flags, ptr, clear, G.NL * E, l * E + list[i])) {
      atomicAdd(&n_err, 1);  // do not publish a null/failed address
      continue;
    }
    if (clear >= 0) G.host_ptr[clear] = 0ull;
    G.host_ptr[static_cast<int64_t>(l) * E + list[i]] = ptr;
  }
  __syncthreads();
  if (t == 0) {
    const unsigned long long t1 = gate_dev::gtime();
    volatile GateWords* w = &G.ring->w;
    w->wait_ns = w->wait_ns + (t1 - t0);
    w->n_wait = w->n_wait + 1u;
    __threadfence_system();
    if (n_err) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
  }
}

inline void ssd_gate(const GateDev& G, const exec::WindowHeader* hdr, int l, const int32_t* chosen, cudaStream_t st) {
  k_ssd_gate<<<1, 512, 0, st>>>(G, hdr, l, chosen);
}

// Intra-layer async S5 gate (enabled by default in non-reproducible Default mode when pull_async is active;
// VX_S5_ASYNC_GATE=0 disables, lossless): k_ssd_gate_post posts layer l's unread SSD requests on `st` and returns
// without spinning so k_plan immediately dispatches L1-RAM misses to CpuLane workers and k_pull while NVMe reads are
// in flight; k_ssd_gate_wait / k_pull_ssd_pipe then reaps ACKs on `pull_st` before copying SSD-landed blobs.
__global__ void __launch_bounds__(512) k_ssd_gate_post(GateDev G, const exec::WindowHeader* hdr, int l,
                                                       const int32_t* chosen, GatePendingLayer* pend) {
  __shared__ uint32_t need[16];
  __shared__ uint32_t raw[16];
  __shared__ uint32_t lo[16];
  __shared__ uint32_t hiq[16];
  __shared__ uint32_t n_lc;
  __shared__ int16_t list[512];
  __shared__ uint32_t first;
  __shared__ int n, n_err;
  const int t = threadIdx.x;
  const int R = hdr->n_rows, NU = G.NU, E = G.E;
  const int W = E / 32;
  if (t < 16) need[t] = 0u, raw[t] = 0u, lo[t] = 0u, hiq[t] = 0u;
  if (t == 0) n_lc = 0u, first = 0u, n = 0;
  if (t == 0) n_err = (R < 0 || R > G.rows_cap || !G.rows || l < 0 || l >= G.NL ||
                       E <= 0 || E > 512 || E % 32 != 0 || NU <= 0 || NU > E || G.requests <= 0);
  __syncthreads();
  if (n_err) {
    if (t == 0) {
      if (pend) pend->epoch = hdr->epoch, pend->layer = l, pend->n = 0, pend->n_err = n_err;
      gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
    }
    return;
  }
  const int C = R * NU;
  auto eff_q2_live = [&](int c, int ex) -> int {
    const int r = c / NU;
    if (R > 1 && r > 0 && G.rows && !(G.rows[r].flags & exec::kRowCommit) && G.rows[r].parent >= 0 && G.q2_live_spec >= 0) {
      const bool true_ssd = !G.ssd_bits || (((G.ssd_bits[l * W + ex / 32] >> (ex % 32)) & 1u) != 0u);
      if (true_ssd) return G.q2_live_spec;
    }
    return G.q2_live;
  };
  for (int c = t; c < C; c += blockDim.x) {
    const int ex = chosen[c];
    const int conv = G.rows[c / NU].req;
    if (conservative_gate::classify(true, conv, G.requests, ex, E) != conservative_gate::Cell::Valid) {
      atomicAdd(&n_err, 1);
      continue;
    }
    const int64_t ix = static_cast<int64_t>(l) * E + ex;
    const bool read = conservative_gate::needs_read(G.vram_ptr[ix], G.host_ptr[ix]);
    if (read) atomicOr(&raw[ex / 32], 1u << (ex % 32));
    if (G.elide) {
      if (offload::loss::decide_static(true, false, G.global_layer_begin + l, ex, c % NU, E, G.topk ? G.topk[l] : -1, G.q2_rank,
                                       G.tail_rank, G.q2, G.protected_set) != offload::loss::Reason::Compute)
        continue;
      if (G.tail_depth >= 0 && G.tail_depth_rank > 0 &&
          offload::loss_policy::depth_drop(G.rows, R, NU, chosen, nullptr, c, false, G.tail_depth, G.tail_depth_rank))
        continue;
    }
    if (read && c % NU < 7) atomicOr(&lo[ex / 32], 1u << (ex % 32));
    if (G.q2_live >= 0 && read && c % NU >= eff_q2_live(c, ex)) {
      atomicOr(&hiq[ex / 32], 1u << (ex % 32));
      continue;
    }
    if (G.conv_bits) {
      if (conv >= 0 && conv < kMaxConv) atomicOr(&G.conv_bits[(static_cast<int64_t>(conv) * G.NL + l) * W + ex / 32], 1u << (ex % 32));
    }
    if (!read) continue;
    atomicOr(&need[ex / 32], 1u << (ex % 32));
  }
  __syncthreads();
  if (t == 0) {
    int dropped = 0, r7only = 0, live = 0;
    for (int w = 0; w < 16; ++w)
      dropped += __popc(raw[w] & ~need[w] & ~hiq[w]), r7only += __popc(need[w] & ~lo[w]), live += __popc(hiq[w] & ~need[w]);
    volatile GateWords* gw = &G.ring->w;
    if (G.elide && dropped) gw->n_elided = gw->n_elided + static_cast<uint32_t>(dropped);
    if (r7only) gw->n_r7only = gw->n_r7only + static_cast<uint32_t>(r7only);
    if (live) gw->n_live = gw->n_live + static_cast<uint32_t>(live);
  }
  if (n_err) {
    if (t == 0) {
      if (pend) pend->epoch = hdr->epoch, pend->layer = l, pend->n = 0, pend->n_err = n_err;
      gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
    }
    return;
  }
  if (G.q2_live >= 0) {
    for (int c = t; c < C; c += blockDim.x) {
      const int ex = chosen[c];
      if (c % NU < eff_q2_live(c, ex) || !((raw[ex / 32] >> (ex % 32)) & 1u)) continue;
      if (G.elide) {
        if (offload::loss::decide_static(true, false, G.global_layer_begin + l, ex, c % NU, E, G.topk ? G.topk[l] : -1, G.q2_rank,
                                         G.tail_rank, G.q2, G.protected_set) != offload::loss::Reason::Compute)
          continue;
        if (G.tail_depth >= 0 && G.tail_depth_rank > 0 &&
            offload::loss_policy::depth_drop(G.rows, R, NU, chosen, nullptr, c, false, G.tail_depth, G.tail_depth_rank))
          continue;
      }
      if (((hiq[ex / 32] & ~need[ex / 32]) >> (ex % 32)) & 1u) {
        atomicAdd(&n_lc, 1u);
      } else if (((need[ex / 32] >> (ex % 32)) & 1u) && G.conv_bits) {
        const int conv = G.rows[c / NU].req;
        if (conv >= 0 && conv < kMaxConv) atomicOr(&G.conv_bits[(static_cast<int64_t>(conv) * G.NL + l) * W + ex / 32], 1u << (ex % 32));
      }
    }
    if (t < W) G.q2_live_words[l * W + t] = hiq[t] & ~need[t];
    __syncthreads();
    if (t == 0) {
      G.q2_live_epoch[l] = hdr->epoch;
      volatile GateWords* gw = &G.ring->w;
      if (n_lc) gw->n_live_cells = gw->n_live_cells + n_lc;
    }
  }
  if (t == 0) {
    int k = 0;
    for (int w = 0; w < W; ++w)
      for (uint32_t m = need[w]; m; m &= m - 1) list[k++] = static_cast<int16_t>(w * 32 + __ffs(m) - 1);
    n = k;
    if (k) {
      const uint32_t s0 = *G.seq;
      first = s0 + 1;
      for (int i = 0; i < k; ++i) {
        const uint32_t s = s0 + 1 + static_cast<uint32_t>(i);
        GateReq* r = &G.ring->req[s % kGateRing];
        r->layer = l;
        r->expert = list[i];
        r->epoch = hdr->epoch;
        __threadfence_system();
        gate_dev::st_rel_sys(&r->seq, s);
      }
      *G.seq = s0 + static_cast<uint32_t>(k);
      __threadfence_system();
      gate_dev::st_rel_sys(&G.ring->w.head, s0 + static_cast<uint32_t>(k));
    }
  }
  __syncthreads();
  const bool do_async = pend && pend->sync_fallback == 0;
  if (do_async) {
    if (t < 16) pend->need[t] = need[t];
    for (int i = t; i < n; i += blockDim.x) pend->list[i] = list[i];
    if (t == 0) {
      pend->epoch = hdr->epoch;
      pend->layer = l;
      pend->n = n;
      pend->first = first;
      pend->n_err = 0;
    }
    return;
  }
  if (pend && t == 0) {
    pend->epoch = hdr->epoch;
    pend->layer = -1;
    pend->n = 0;
    pend->n_err = 0;
  }
  if (n == 0) return;
  const unsigned long long t0 = gate_dev::gtime();
  for (int i = t; i < n; i += blockDim.x) {
    const uint32_t s = first + static_cast<uint32_t>(i);
    GateAck* a = &G.ring->ack[s % kGateRing];
    bool timed_out = false;
    while (gate_dev::ld_acq_sys(&a->seq) != s) {
      if (gate_dev::gtime() - t0 > gate_dev::kGateTimeoutNs) {
        timed_out = true;
        break;
      }
      __nanosleep(256);
    }
    if (timed_out) {
      atomicAdd(&n_err, 1);
      continue;
    }
    const volatile GateAck* va = a;
    const uint64_t ptr = va->ptr;
    const int32_t clear = va->clear;
    if (!conservative_gate::ack_payload_valid(va->flags, ptr, clear, G.NL * E, l * E + list[i])) {
      atomicAdd(&n_err, 1);
      continue;
    }
    if (clear >= 0) G.host_ptr[clear] = 0ull;
    G.host_ptr[static_cast<int64_t>(l) * E + list[i]] = ptr;
  }
  __syncthreads();
  if (t == 0) {
    const unsigned long long t1 = gate_dev::gtime();
    volatile GateWords* w = &G.ring->w;
    w->wait_ns = w->wait_ns + (t1 - t0);
    w->n_wait = w->n_wait + 1u;
    __threadfence_system();
    if (n_err) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
  }
}

// 1 CTA x 64 threads, 0 B dynamic smem: runs on `pull_st` after RAM k_pull and in parallel with `st`
// VRAM hits + shared_gate_up and all host CpuLane workers; measures only the exposed residual wait_ns.
__global__ void __launch_bounds__(64) k_ssd_gate_wait(GateDev G, GatePendingLayer* pend, int l) {
  if (!pend || pend->layer != l || pend->n <= 0 || pend->n_err != 0) return;
  __shared__ int n_err;
  const int t = threadIdx.x;
  if (t == 0) n_err = 0;
  __syncthreads();
  const int n = pend->n;
  const uint32_t first = pend->first;
  const int E = G.E;
  const unsigned long long t0 = gate_dev::gtime();
  for (int i = t; i < n; i += blockDim.x) {
    const uint32_t s = first + static_cast<uint32_t>(i);
    const int ex = pend->list[i];
    GateAck* a = &G.ring->ack[s % kGateRing];
    bool timed_out = false;
    while (gate_dev::ld_acq_sys(&a->seq) != s) {
      if (gate_dev::gtime() - t0 > gate_dev::kGateTimeoutNs) {
        timed_out = true;
        break;
      }
      __nanosleep(200);
    }
    if (timed_out) {
      atomicAdd(&n_err, 1);
      continue;
    }
    const volatile GateAck* va = a;
    const uint64_t ptr = va->ptr;
    const int32_t clear = va->clear;
    if (!conservative_gate::ack_payload_valid(va->flags, ptr, clear, G.NL * E, l * E + ex)) {
      atomicAdd(&n_err, 1);
      continue;
    }
    if (clear >= 0) G.host_ptr[clear] = 0ull;
    G.host_ptr[static_cast<int64_t>(l) * E + ex] = ptr;
  }
  __syncthreads();
  if (t == 0) {
    const unsigned long long t1 = gate_dev::gtime();
    volatile GateWords* w = &G.ring->w;
    w->wait_ns = w->wait_ns + (t1 - t0);
    w->n_wait = w->n_wait + 1u;
    if (n_err) pend->n_err = n_err;
    __threadfence_system();
    if (n_err) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
  }
}

inline void ssd_gate_post(const GateDev& G, const exec::WindowHeader* hdr, int l, const int32_t* chosen,
                          GatePendingLayer* pend, cudaStream_t st) {
  k_ssd_gate_post<<<1, 512, 0, st>>>(G, hdr, l, chosen, pend);
}

inline void ssd_gate_wait(const GateDev& G, GatePendingLayer* pend, int l, cudaStream_t st) {
  k_ssd_gate_wait<<<1, 64, 0, st>>>(G, pend, l);
}

// Publishes G.host_ptr entries (and transient clear words) on `pull_st` immediately after k_pull_ssd_pipe has already
// waited on all ACKs, copied each ready blob over PCIe, and accumulated wait_ns / n_wait.
__global__ void __launch_bounds__(64) k_ssd_gate_publish(GateDev G, GatePendingLayer* pend, int l) {
  if (!pend || pend->sync_fallback != 0 || pend->layer != l || pend->n <= 0 || pend->n_err != 0) return;
  __shared__ int n_err;
  const int t = threadIdx.x;
  if (t == 0) n_err = 0;
  __syncthreads();
  const int n = pend->n;
  const uint32_t first = pend->first;
  const int E = G.E;
  const unsigned long long t0 = gate_dev::gtime();
  for (int i = t; i < n; i += blockDim.x) {
    const uint32_t s = first + static_cast<uint32_t>(i);
    const int ex = pend->list[i];
    GateAck* a = &G.ring->ack[s % kGateRing];
    bool timed_out = false;
    while (gate_dev::ld_acq_sys(&a->seq) != s) {
      if (gate_dev::gtime() - t0 > gate_dev::kGateTimeoutNs) {
        timed_out = true;
        break;
      }
      __nanosleep(200);
    }
    if (timed_out) {
      atomicAdd(&n_err, 1);
      continue;
    }
    const volatile GateAck* va = a;
    const uint64_t ptr = va->ptr;
    const int32_t clear = va->clear;
    if (!conservative_gate::ack_payload_valid(va->flags, ptr, clear, G.NL * E, l * E + ex)) {
      atomicAdd(&n_err, 1);
      continue;
    }
    if (clear >= 0) G.host_ptr[clear] = 0ull;
    G.host_ptr[static_cast<int64_t>(l) * E + ex] = ptr;
  }
  __syncthreads();
  if (t == 0) {
    if (n_err) pend->n_err = n_err;
    __threadfence_system();
    if (n_err) gate_dev::st_rel_sys(&G.ring->w.err, gate_dev::ld_acq_sys(&G.ring->w.err) + static_cast<uint32_t>(n_err));
  }
}

inline void ssd_gate_publish(const GateDev& G, GatePendingLayer* pend, int l, cudaStream_t st) {
  k_ssd_gate_publish<<<1, 64, 0, st>>>(G, pend, l);
}

}  // namespace vx::tier
