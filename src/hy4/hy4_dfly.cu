// SPDX-License-Identifier: MIT
// Hy4.1-flash DFly2.1 5-Layer Speculative Drafter (Schema v1 + Schema v2) & GPU Kernels.
// Native across ALL 5 architectures; zero register spills (STACK=0, LOCAL=0).
#include "hy4/hy4_dfly.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "hy4/hy4_kernels.cuh"

namespace vx::hy4 {

namespace {

__device__ __forceinline__ float warp_sum_d(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float block_sum_d(float v, float* sm, int n_warps) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum_d(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < n_warps) ? sm[lane] : 0.0f;
    s = warp_sum_d(s);
    if (lane == 0) sm[0] = s;
  }
  __syncthreads();
  return sm[0];
}

// ============================================================================
// DFly2.1 Utility & Attention Kernels
// ============================================================================

__global__ void __launch_bounds__(256)
k_dfly_fuse_input(const __half* __restrict__ emb,
                  const __half* __restrict__ eh_out,
                  const float* __restrict__ g0,
                  const float* __restrict__ g1,
                  const float* __restrict__ g2,
                  __half* __restrict__ out,
                  int B, int D, bool fuse012) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  if (d >= D || s >= B) return;
  float v = __half2float(emb[static_cast<size_t>(s) * D + d]);
  const float eh = __half2float(eh_out[d]);
  if (s == 0 && g0) {
    v += eh * g0[d];
  } else if (fuse012 && s == 1 && g1) {
    v += eh * g1[d];
  } else if (fuse012 && s == 2 && g2) {
    v += eh * g2[d];
  }
  out[static_cast<size_t>(s) * D + d] = __float2half(v);
}

// Build [RMSNorm(a, wa), RMSNorm(b, wb)] into out_2D [2*D]
__global__ void __launch_bounds__(256)
k_dfly_norm_concat2(const __half* __restrict__ a, const __half* __restrict__ b,
                    const float* __restrict__ wa, const float* __restrict__ wb,
                    __half* __restrict__ out_2D, int D, float eps) {
  __shared__ float sm[8];
  float ssa = 0.0f, ssb = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float va = __half2float(a[d]);
    const float vb = __half2float(b[d]);
    ssa += va * va;
    ssb += vb * vb;
  }
  const float ria = rsqrtf(block_sum_d(ssa, sm, 8) / static_cast<float>(D) + eps);
  const float rib = rsqrtf(block_sum_d(ssb, sm, 8) / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    out_2D[d] = __float2half(__half2float(a[d]) * ria * wa[d]);
    out_2D[D + d] = __float2half(__half2float(b[d]) * rib * wb[d]);
  }
}

__global__ void __launch_bounds__(128)
k_dfly_scale_f16(__half* __restrict__ x, float scale, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) x[i] = __float2half(__half2float(x[i]) * scale);
}

__global__ void __launch_bounds__(256)
k_dfly_add_logits_f32(float* __restrict__ dst, const float* __restrict__ base,
                      const float* __restrict__ corr, int V) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < V) dst[i] = base[i] + corr[i];
}

__global__ void __launch_bounds__(256)
k_dfly_confidence(const __half* __restrict__ h_d, const __half* __restrict__ lc_z,
                  const float* __restrict__ cw, const float* __restrict__ cb,
                  float* __restrict__ out_prob, int D, int R) {
  __shared__ float sm[8];
  float acc = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    acc += __half2float(h_d[d]) * cw[d];
  }
  if (lc_z && R > 0) {
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
      acc += __half2float(lc_z[r]) * cw[D + r];
    }
  }
  const float dot = block_sum_d(acc, sm, 8);
  if (threadIdx.x == 0) {
    const float z = dot + (cb ? cb[0] : 0.0f);
    out_prob[0] = 1.0f / (1.0f + expf(-z));
  }
}

__global__ void __launch_bounds__(256)
k_split_q_nope_pe(const __half* __restrict__ q_all, __half* __restrict__ q_nope,
                  __half* __restrict__ q_pe, int W, int H, int nope, int rope) {
  const int qk = nope + rope;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = W * H * qk;
  if (idx >= total) return;
  const int d = idx % qk;
  const int mh = idx / qk;
  if (d < nope) {
    q_nope[static_cast<size_t>(mh) * nope + d] = q_all[idx];
  } else {
    q_pe[static_cast<size_t>(mh) * rope + (d - nope)] = q_all[idx];
  }
}

// Fast uint4-vectorized (64 threads = 2 warps, 8 halves/thread!) DFly2.1 Absorbed Causal MLA Attention!
// Reads target_prev_pos & n_sel directly from device meta_dev -> 100% CUDA-Graph capturable & 3-4x faster!
__global__ void __launch_bounds__(64, 6)
k_dfly_mla_attn(const __half* __restrict__ q_abs,        // [W, H, 512]
                const __half* __restrict__ q_pe,         // [W, H, 64]
                const __half* __restrict__ target_kv,    // [max_ctx, 576] (may be null)
                const int32_t* __restrict__ sel_groups,  // [n_sel]
                const int32_t* __restrict__ meta_dev,    // [0]=target_prev_pos, [1+il]=n_sel
                int layer_idx,
                const __half* __restrict__ k_blk,        // [W, 576]
                const float* __restrict__ attn_sinks,    // [H]
                __half* __restrict__ o_lat,              // [W, H, 512]
                int W, int H, int kv_lora, int rope_dim, float attn_scale, bool causal) {
  const int tid = threadIdx.x;  // 0..63 (2 warps)
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int h = blockIdx.x;
  const int w = blockIdx.y;
  if (h >= H || w >= W) return;

  const int target_prev_pos = meta_dev[0];
  const int n_sel = meta_dev[1 + layer_idx];
  const int kv_dim = kv_lora + rope_dim;
  __shared__ float sm2[2];

  // Each of 64 threads owns 8 halves (1 uint4) of kv_lora=512 AND 1 half of rope_dim=64!
  const __half* qa_src = q_abs + (static_cast<size_t>(w) * H + h) * kv_lora;
  const __half* qp_src = q_pe + (static_cast<size_t>(w) * H + h) * rope_dim;
  const uint4 q8 = reinterpret_cast<const uint4*>(qa_src)[tid];
  const float2 qf0 = __half22float2(*reinterpret_cast<const __half2*>(&q8.x));
  const float2 qf1 = __half22float2(*reinterpret_cast<const __half2*>(&q8.y));
  const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&q8.z));
  const float2 qf3 = __half22float2(*reinterpret_cast<const __half2*>(&q8.w));
  const float qp = __half2float(qp_src[tid]);

  float m_run = -FLT_MAX;
  float l_run = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

  auto attend_row = [&](const __half* kv_row) {
    const uint4 k8 = __ldg(reinterpret_cast<const uint4*>(kv_row) + tid);
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k8.x));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k8.y));
    const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&k8.z));
    const float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&k8.w));
    const float kp = __half2float(__ldg(kv_row + kv_lora + tid));
    float part = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y +
                 qf2.x * kf2.x + qf2.y * kf2.y + qf3.x * kf3.x + qf3.y * kf3.y + qp * kp;
    part = warp_sum_d(part);
    if (lane == 0) sm2[wid] = part;
    __syncthreads();
    const float dot = sm2[0] + sm2[1];
    const float logit = dot * attn_scale;
    const float m_new = fmaxf(m_run, logit);
    const float alpha = (m_run > -1e30f) ? __expf(m_run - m_new) : 0.0f;
    const float beta = __expf(logit - m_new);
    o0 = o0 * alpha + beta * kf0.x;
    o1 = o1 * alpha + beta * kf0.y;
    o2 = o2 * alpha + beta * kf1.x;
    o3 = o3 * alpha + beta * kf1.y;
    o4 = o4 * alpha + beta * kf2.x;
    o5 = o5 * alpha + beta * kf2.y;
    o6 = o6 * alpha + beta * kf3.x;
    o7 = o7 * alpha + beta * kf3.y;
    l_run = l_run * alpha + beta;
    m_run = m_new;
  };

  if (target_kv && target_prev_pos >= 0) {
    if (sel_groups && n_sel > 0) {
      for (int gi = 0; gi < n_sel; ++gi) {
        const int g = sel_groups[gi];
        for (int r = 0; r < 4; ++r) {
          const int t = g * 4 + r;
          if (t <= target_prev_pos) {
            attend_row(target_kv + static_cast<size_t>(t) * kv_dim);
          }
        }
      }
      const int own_base = (target_prev_pos >> 2) << 2;
      for (int t = own_base; t <= target_prev_pos; ++t) {
        attend_row(target_kv + static_cast<size_t>(t) * kv_dim);
      }
    } else {
      const int start_t = max(0, target_prev_pos - 2047);
      for (int t = start_t; t <= target_prev_pos; ++t) {
        attend_row(target_kv + static_cast<size_t>(t) * kv_dim);
      }
    }
  }

  const int blk_end = causal ? (w + 1) : W;
  for (int b = 0; b < blk_end; ++b) {
    attend_row(k_blk + static_cast<size_t>(b) * kv_dim);
  }

  float sc = 0.0f;
  if (attn_sinks) {
    const float sl = attn_sinks[h];
    const float ma = fmaxf(m_run, sl);
    const float alpha = (m_run > -1e30f) ? __expf(m_run - ma) : 0.0f;
    const float sw = __expf(sl - ma);
    sc = alpha / (l_run * alpha + sw + 1e-20f);
  } else {
    sc = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
  }

  const __half2 h0 = __floats2half2_rn(o0 * sc, o1 * sc);
  const __half2 h1 = __floats2half2_rn(o2 * sc, o3 * sc);
  const __half2 h2 = __floats2half2_rn(o4 * sc, o5 * sc);
  const __half2 h3 = __floats2half2_rn(o6 * sc, o7 * sc);
  uint4 out8;
  out8.x = *reinterpret_cast<const uint32_t*>(&h0);
  out8.y = *reinterpret_cast<const uint32_t*>(&h1);
  out8.z = *reinterpret_cast<const uint32_t*>(&h2);
  out8.w = *reinterpret_cast<const uint32_t*>(&h3);
  __half* dst = o_lat + (static_cast<size_t>(w) * H + h) * kv_lora;
  reinterpret_cast<uint4*>(dst)[tid] = out8;
}

__global__ void __launch_bounds__(256, 4)
k_dfly_argmax_p1(const float* __restrict__ a, const float* __restrict__ b,
                 int V, float* __restrict__ blk_v, int32_t* __restrict__ blk_i) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  float bv = -FLT_MAX;
  int32_t bi = 0;
  const int stride = gridDim.x * 256;
  const int tid0 = blockIdx.x * 256 + threadIdx.x;
  const int v4 = V >> 2;
  if (b != nullptr) {
    for (int q = tid0; q < v4; q += stride) {
      const float4 fa = __ldg(reinterpret_cast<const float4*>(a) + q);
      const float4 fb = __ldg(reinterpret_cast<const float4*>(b) + q);
      const int i0 = q << 2;
      const float x0 = fa.x + fb.x, x1 = fa.y + fb.y, x2 = fa.z + fb.z, x3 = fa.w + fb.w;
      if (x0 > bv || (x0 == bv && i0 + 0 < bi)) { bv = x0; bi = i0 + 0; }
      if (x1 > bv || (x1 == bv && i0 + 1 < bi)) { bv = x1; bi = i0 + 1; }
      if (x2 > bv || (x2 == bv && i0 + 2 < bi)) { bv = x2; bi = i0 + 2; }
      if (x3 > bv || (x3 == bv && i0 + 3 < bi)) { bv = x3; bi = i0 + 3; }
    }
    for (int i = (v4 << 2) + tid0; i < V; i += stride) {
      const float x = a[i] + b[i];
      if (x > bv || (x == bv && i < bi)) { bv = x; bi = i; }
    }
  } else {
    for (int q = tid0; q < v4; q += stride) {
      const float4 fa = __ldg(reinterpret_cast<const float4*>(a) + q);
      const int i0 = q << 2;
      if (fa.x > bv || (fa.x == bv && i0 + 0 < bi)) { bv = fa.x; bi = i0 + 0; }
      if (fa.y > bv || (fa.y == bv && i0 + 1 < bi)) { bv = fa.y; bi = i0 + 1; }
      if (fa.z > bv || (fa.z == bv && i0 + 2 < bi)) { bv = fa.z; bi = i0 + 2; }
      if (fa.w > bv || (fa.w == bv && i0 + 3 < bi)) { bv = fa.w; bi = i0 + 3; }
    }
    for (int i = (v4 << 2) + tid0; i < V; i += stride) {
      const float x = a[i];
      if (x > bv || (x == bv && i < bi)) { bv = x; bi = i; }
    }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    float gv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
    int32_t gi = (lane < 8) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
      if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
    }
    if (lane == 0) { blk_v[blockIdx.x] = gv; blk_i[blockIdx.x] = gi; }
  }
}

__global__ void __launch_bounds__(64)
k_dfly_argmax_p2(const float* __restrict__ blk_v, const int32_t* __restrict__ blk_i,
                 int n_blk, int32_t* __restrict__ out_id) {
  const int tid = threadIdx.x;
  float bv = (tid < n_blk) ? blk_v[tid] : -FLT_MAX;
  int32_t bi = (tid < n_blk) ? blk_i[tid] : 0x7fffffff;
  const int lane = tid & 31;
  const int wid = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[2];
  __shared__ int32_t si[2];
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    const bool take1 = (sv[1] > sv[0]) || (sv[1] == sv[0] && si[1] < si[0]);
    out_id[0] = take1 ? si[1] : si[0];
  }
}

__global__ void __launch_bounds__(256)
k_argmax_f32(const float* __restrict__ logits, int V, int32_t* __restrict__ out_id) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  float bv = -FLT_MAX;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = sm_v[0];
    int32_t gi = sm_i[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
    }
    out_id[0] = gi;
  }
}


// Host helper: unpack GGUF Q8_0 / F16 / BF16 / F32 matrix [rows, cols] into planar Q8P_BLK32
float host_f16_to_f32(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t e = (h >> 10) & 31u, m = h & 1023u, f = 0u;
  if (e == 31u) f = s | 0x7F800000u | (m << 13);
  else if (e != 0u) f = s | ((e + 112u) << 23) | (m << 13);
  else if (m == 0u) f = s;
  else { e = 113u; while ((m & 1024u) == 0u) { m <<= 1; --e; } f = s | (e << 23) | ((m & 1023u) << 13); }
  float out = 0.0f;
  std::memcpy(&out, &f, 4);
  return out;
}

uint16_t host_f32_to_f16(float f) {
  __half h = __float2half(f);
  uint16_t u = 0;
  std::memcpy(&u, &h, 2);
  return u;
}

void unpack_to_q8p_host(const uint8_t* raw, uint32_t gtype, int rows, int cols,
                        std::vector<int8_t>& out_i8, std::vector<uint16_t>& out_s16) {
  const int nblk = cols / 32;
  out_i8.resize(static_cast<size_t>(rows) * cols);
  out_s16.resize(static_cast<size_t>(rows) * nblk);
  const auto gt = static_cast<GgmlType>(gtype);
  if (gt == GgmlType::Q8_0) {
    const size_t total_blk = static_cast<size_t>(rows) * nblk;
    for (size_t b = 0; b < total_blk; ++b) {
      const uint8_t* bp = raw + b * 34;
      uint16_t d = 0;
      std::memcpy(&d, bp, 2);
      out_s16[b] = d;
      std::memcpy(out_i8.data() + b * 32, bp + 2, 32);
    }
    return;
  }
  // Convert F32 / F16 / BF16 -> Q8P_BLK32
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nblk; ++b) {
      float vals[32];
      float amax = 0.0f;
      for (int k = 0; k < 32; ++k) {
        const size_t idx = static_cast<size_t>(r) * cols + b * 32 + k;
        float v = 0.0f;
        if (gt == GgmlType::F32) {
          std::memcpy(&v, raw + idx * 4, 4);
        } else if (gt == GgmlType::F16) {
          uint16_t h = 0; std::memcpy(&h, raw + idx * 2, 2);
          v = host_f16_to_f32(h);
        } else if (gt == GgmlType::BF16) {
          uint16_t h = 0; std::memcpy(&h, raw + idx * 2, 2);
          uint32_t u = static_cast<uint32_t>(h) << 16;
          std::memcpy(&v, &u, 4);
        }
        vals[k] = v;
        amax = std::max(amax, std::fabs(v));
      }
      const float sc = amax / 127.0f;
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      out_s16[static_cast<size_t>(r) * nblk + b] = host_f32_to_f16(sc);
      int8_t* dst = out_i8.data() + (static_cast<size_t>(r) * nblk + b) * 32;
      for (int k = 0; k < 32; ++k) {
        int q = static_cast<int>(std::lrintf(vals[k] * inv));
        dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }
  }
}

int32_t sample_logits_host(const float* logits, int V, float temp, float top_p, uint64_t& rng) {
  auto next_u01 = [&]() -> float {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((rng >> 40) & 0xFFFFFFu) / 16777216.0f;
  };
  float mx = -FLT_MAX;
  for (int i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
  const float inv_t = 1.0f / std::max(temp, 1e-5f);
  // Fast top-p / softmax over non-negligible logits (within 20.0 of max -> exp(-20) < 2e-9)
  struct Cand { int32_t id; float p; };
  std::vector<Cand> cands;
  cands.reserve(256);
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    const float z = (logits[i] - mx) * inv_t;
    if (z > -20.0f) {
      const float p = std::exp(z);
      cands.push_back({i, p});
      sum += p;
    }
  }
  if (cands.empty() || sum <= 0.0) return 0;
  if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1) {
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
    double acc = 0.0;
    size_t keep = cands.size();
    for (size_t i = 0; i < cands.size(); ++i) {
      acc += cands[i].p / sum;
      if (acc >= top_p) { keep = i + 1; break; }
    }
    cands.resize(keep);
    sum = 0.0;
    for (const auto& c : cands) sum += c.p;
  }
  const double target = static_cast<double>(next_u01()) * sum;
  double acc = 0.0;
  for (const auto& c : cands) {
    acc += c.p;
    if (acc >= target) return c.id;
  }
  return cands.back().id;
}

}  // namespace

// ============================================================================
// Exported DFly2.1 Kernels (vx::hy4::kern)
// ============================================================================

namespace kern {

void launch_dfly_fuse_input(const __half* h_t_D, const __half* emb_BxD,
                            const float* enorm_D, const float* hnorm_D,
                            const __half* eh_out_D,
                            const float* gate0, const float* gate1, const float* gate2,
                            __half* out_BxD, int B, int D, bool fuse012,
                            float eps, cudaStream_t stream) {
  (void)h_t_D; (void)enorm_D; (void)hnorm_D; (void)eps;
  if (B <= 0 || D <= 0) return;
  dim3 g((D + 255) / 256, B);
  k_dfly_fuse_input<<<g, 256, 0, stream>>>(emb_BxD, eh_out_D, gate0, gate1, gate2, out_BxD, B, D, fuse012);
}

void launch_dfly_corr_concat(const __half* h_d_D, const __half* e_prev_D,
                             const float* hnorm_D, const float* enorm_D,
                             __half* out_2D, int D, float eps, cudaStream_t stream) {
  if (D <= 0) return;
  k_dfly_norm_concat2<<<1, 256, 0, stream>>>(h_d_D, e_prev_D, hnorm_D, enorm_D, out_2D, D, eps);
}

void launch_dfly_scale_f16(__half* lc_z_128, float scale, int rank, cudaStream_t stream) {
  if (rank <= 0) return;
  k_dfly_scale_f16<<<(rank + 127) / 128, 128, 0, stream>>>(lc_z_128, scale, rank);
}

void launch_dfly_add_logits_f32(float* dst_logits, const float* base_logits, const float* corr_logits,
                                int V, cudaStream_t stream) {
  if (V <= 0) return;
  k_dfly_add_logits_f32<<<(V + 255) / 256, 256, 0, stream>>>(dst_logits, base_logits, corr_logits, V);
}

void launch_dfly_confidence(const __half* h_d_D, const __half* lc_z_R,
                            const float* conf_w, const float* conf_b,
                            float* out_prob, int D, int R, cudaStream_t stream) {
  if (D <= 0) return;
  k_dfly_confidence<<<1, 256, 0, stream>>>(h_d_D, lc_z_R, conf_w, conf_b, out_prob, D, R);
}

}  // namespace kern

// ============================================================================
// Hy4DflyDrafter Implementation
// ============================================================================

Hy4DflyDrafter::~Hy4DflyDrafter() {
  unload();
}

void* Hy4DflyDrafter::gpu_alloc(size_t bytes) {
  void* p = nullptr;
  if (bytes == 0) return nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
  owned_allocs_.push_back(p);
  return p;
}

void Hy4DflyDrafter::unload() {
  if (!dfly_graph_cache_.empty()) {
    (void)cudaSetDevice(device_);
    for (auto& kv : dfly_graph_cache_) {
      if (kv.second) (void)cudaGraphExecDestroy(kv.second);
    }
    dfly_graph_cache_.clear();
  }
  if (backbone_graph_exec_) {
    (void)cudaSetDevice(device_);
    (void)cudaGraphExecDestroy(backbone_graph_exec_);
    backbone_graph_exec_ = nullptr;
  }
  graph_state_ = 0;
  graph_ht_key_ = nullptr;
  graph_kv0_key_ = nullptr;
  graph_sel0_key_ = nullptr;
  graph_w_key_ = 0;
  graph_soff_key_ = -1;
  graph_v_key_ = 0;
  if (!owned_allocs_.empty()) {
    (void)cudaSetDevice(device_);
    for (void* p : owned_allocs_) {
      if (p) (void)cudaFree(p);
    }
    owned_allocs_.clear();
  }
  for (void* p : pinned_allocs_) {
    if (p) (void)cudaFreeHost(p);
  }
  pinned_allocs_.clear();
  h_emb_pin_ = nullptr;
  h_pos_pin_ = nullptr;
  h_meta_pin_ = nullptr;
  h_next_tok_pin_ = nullptr;
  h_conf_pin_ = nullptr;
  loaded_ = false;
}

bool Hy4DflyDrafter::load(const std::string& gguf_path, int device, int cc, std::string* err_out) {
  unload();
  device_ = device;
  cc_ = cc;
  if (cudaSetDevice(device_) != cudaSuccess) {
    if (err_out) *err_out = "dfly: cudaSetDevice failed";
    return false;
  }

  vx::gguf::ModelFiles mf;
  try {
    mf = vx::gguf::ModelFiles::open(gguf_path);
  } catch (const std::exception& e) {
    if (err_out) *err_out = std::string("dfly: open failed: ") + e.what();
    return false;
  }

  auto kv_i = [&](const char* k, int def) {
    if (const auto* v = mf.kv(k)) return static_cast<int>(v->as_int());
    return def;
  };
  auto kv_f = [&](const char* k, float def) {
    if (const auto* v = mf.kv(k)) return static_cast<float>(v->as_float());
    return def;
  };
  auto kv_b = [&](const char* k, bool def) {
    if (const auto* v = mf.kv(k)) return v->as_int() != 0;
    return def;
  };
  auto kv_s = [&](const char* k, const char* def) -> std::string {
    if (const auto* v = mf.kv(k)) return v->as_string();
    return def;
  };

  cfg_.schema_version = kv_i("hy_v4_next_dfly.schema_version", 1);
  cfg_.block_size = kv_i("hy_v4_next_dfly.block_size", 8);
  cfg_.n_layer = kv_i("hy_v4_next_dfly.block_count", 5);
  cfg_.hidden_size = kv_i("hy_v4_next_dfly.embedding_length", 3072);
  cfg_.ffn_dim = kv_i("hy_v4_next_dfly.feed_forward_length", 9216);
  cfg_.n_heads = kv_i("hy_v4_next_dfly.attention.head_count", 32);
  cfg_.q_lora_rank = kv_i("hy_v4_next_dfly.attention.q_lora_rank", 1024);
  cfg_.kv_lora_rank = kv_i("hy_v4_next_dfly.attention.kv_lora_rank", 512);
  cfg_.qk_rope = kv_i("hy_v4_next_dfly.rope.dimension_count", 64);
  cfg_.qk_nope = kv_i("hy_v4_next_dfly.attention.key_length_mla", 256) - cfg_.qk_rope;
  cfg_.v_dim = kv_i("hy_v4_next_dfly.attention.value_length_mla", 256);
  cfg_.mask_token_id = kv_i("tokenizer.ggml.mask_token_id", 120009);
  cfg_.rope_theta = kv_f("hy_v4_next_dfly.rope.freq_base", 10000000.0f);
  cfg_.rms_norm_eps = kv_f("hy_v4_next_dfly.attention.layer_norm_rms_epsilon", 1e-5f);
  cfg_.causal = kv_b("hy_v4_next_dfly.attention.causal", true);
  cfg_.has_confidence_head = kv_b("hy_v4_next_dfly.has_confidence_head", true);
  cfg_.confidence_head_with_lc = kv_b("hy_v4_next_dfly.confidence_head_with_lc", cfg_.schema_version >= 2);
  cfg_.enable_logit_correction = kv_b("hy_v4_next_dfly.enable_logit_correction", cfg_.schema_version >= 2);
  cfg_.logit_correction_length = kv_i(
      cfg_.enable_logit_correction ? "hy_v4_next_dfly.logit_correction_length"
                                   : "hy_v4_next_dfly.hidden_correction_length",
      3072);
  cfg_.logit_correction_rank = kv_i("hy_v4_next_dfly.logit_correction_rank", 128);
  cfg_.logit_correction_num_slots = kv_i("hy_v4_next_dfly.logit_correction_num_slots", 7);
  cfg_.sample_from_anchor = kv_b("hy_v4_next_dfly.sample_from_anchor", cfg_.schema_version >= 2);
  cfg_.fuse012 = (kv_s("hy_v4_next_dfly.mtp_fusion", "slot0") == "fuse012");

  if (const auto* tv = mf.kv("hy_v4_next_dfly.target_kv_layers")) {
    for (int i = 0; i < 5 && i < static_cast<int>(tv->ints.size()); ++i) {
      cfg_.target_kv_layers[i] = static_cast<int>(tv->ints[i]);
    }
  }
  if (const auto* iv = mf.kv("hy_v4_next_dfly.target_index_layers")) {
    for (int i = 0; i < 5 && i < static_cast<int>(iv->ints.size()); ++i) {
      cfg_.target_index_layers[i] = static_cast<int>(iv->ints[i]);
    }
  }

  if (cfg_.n_layer != 5 || cfg_.block_size > 8) {
    if (err_out) *err_out = "dfly: unsupported n_layer or block_size > 8";
    return false;
  }

  auto load_f32 = [&](const std::string& name, bool required, std::vector<float>* host_copy = nullptr) -> float* {
    const auto* t = mf.tensor(name);
    if (!t) {
      if (required && err_out) *err_out = "dfly: missing f32 tensor " + name;
      return nullptr;
    }
    const uint8_t* raw = mf.tensor_data(*t);
    const size_t n = static_cast<size_t>(t->n_elems);
    std::vector<float> tmp(n);
    const auto gt = static_cast<GgmlType>(t->type);
    if (gt == GgmlType::F32) {
      std::memcpy(tmp.data(), raw, n * sizeof(float));
    } else if (gt == GgmlType::F16) {
      for (size_t i = 0; i < n; ++i) {
        uint16_t h = 0; std::memcpy(&h, raw + i * 2, 2);
        tmp[i] = host_f16_to_f32(h);
      }
    } else if (gt == GgmlType::BF16) {
      for (size_t i = 0; i < n; ++i) {
        uint16_t h = 0; std::memcpy(&h, raw + i * 2, 2);
        uint32_t u = static_cast<uint32_t>(h) << 16;
        std::memcpy(&tmp[i], &u, 4);
      }
    }
    if (host_copy) *host_copy = tmp;
    auto* dev = static_cast<float*>(gpu_alloc(n * sizeof(float)));
    if (!dev) return nullptr;
    cudaMemcpy(dev, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    return dev;
  };

  auto load_q8p = [&](const std::string& name, Q8PWeight& dst, bool required) -> bool {
    const auto* t = mf.tensor(name);
    if (!t) {
      if (required && err_out) *err_out = "dfly: missing weight tensor " + name;
      return !required;
    }
    const int cols = static_cast<int>(t->shape[0]);
    int rows = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) rows *= static_cast<int>(t->shape[i]);
    std::vector<int8_t> hi8;
    std::vector<uint16_t> hs16;
    unpack_to_q8p_host(mf.tensor_data(*t), t->type, rows, cols, hi8, hs16);
    dst.rows = rows;
    dst.cols = cols;
    dst.i8 = static_cast<int8_t*>(gpu_alloc(hi8.size()));
    dst.scales = static_cast<__half*>(gpu_alloc(hs16.size() * sizeof(__half)));
    if (!dst.i8 || !dst.scales) return false;
    cudaMemcpy(dst.i8, hi8.data(), hi8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dst.scales, hs16.data(), hs16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    return true;
  };

  for (int il = 0; il < 5; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto& L = layers_[il];
    L.attn_norm = load_f32(p + "attn_norm.weight", true);
    L.attn_q_a_norm = load_f32(p + "attn_q_a_norm.weight", true);
    L.attn_kv_a_norm = load_f32(p + "attn_kv_a_norm.weight", true);
    L.attn_sinks = load_f32(p + "attn_sinks.weight", true);
    L.attn_post_norm = load_f32(p + "post_attention_norm.weight", true);
    L.ffn_norm = load_f32(p + "ffn_norm.weight", true);
    if (!L.attn_norm || !L.attn_q_a_norm || !L.attn_kv_a_norm || !L.attn_sinks || !L.attn_post_norm || !L.ffn_norm) {
      unload();
      return false;
    }
    bool ok = true;
    ok &= load_q8p(p + "attn_q_a.weight", L.wq_a, true);
    ok &= load_q8p(p + "attn_q_b.weight", L.wq_b, true);
    ok &= load_q8p(p + "attn_kv_a_mqa.weight", L.wkv_a_mqa, true);
    ok &= load_q8p(p + "attn_k_b.weight", L.wk_b, true);
    ok &= load_q8p(p + "attn_v_b.weight", L.wv_b, true);
    ok &= load_q8p(p + "attn_gate.weight", L.wqkv_gate, true);
    ok &= load_q8p(p + "attn_output.weight", L.wo, true);
    ok &= load_q8p(p + "ffn_gate.weight", L.ffn_gate, true);
    ok &= load_q8p(p + "ffn_up.weight", L.ffn_up, true);
    ok &= load_q8p(p + "ffn_down.weight", L.ffn_down, true);
    if (!ok) {
      unload();
      return false;
    }
  }

  output_norm_ = load_f32("output_norm.weight", true);
  fusion_enorm_ = load_f32("dfly_fusion_enorm.weight", true);
  fusion_hnorm_ = load_f32("dfly_fusion_hnorm.weight", true);
  fusion_gate0_ = load_f32("dfly_fusion_gate.weight", true);
  fusion_gate1_ = load_f32("dfly_fusion_gate1.weight", false);
  fusion_gate2_ = load_f32("dfly_fusion_gate2.weight", false);
  corr_hnorm_ = load_f32("dfly_correction_hnorm.weight", true);
  corr_enorm_ = load_f32("dfly_correction_enorm.weight", true);
  conf_w_ = load_f32("dfly_confidence.weight", false);
  conf_b_ = load_f32("dfly_confidence.bias", false);
  corr_slot_scale_ = load_f32("dfly_correction_slot_scale.weight", false, &h_slot_scale_);
  if (h_slot_scale_.empty()) h_slot_scale_.assign(7, 1.0f);

  bool ok = (output_norm_ && fusion_enorm_ && fusion_hnorm_ && fusion_gate0_ && corr_hnorm_ && corr_enorm_);
  ok &= load_q8p("dfly_fusion_eh.weight", fusion_eh_, true);
  ok &= load_q8p("dfly_correction_gate.weight", corr_gate_, true);
  ok &= load_q8p("dfly_correction_up.weight", corr_up_, true);
  ok &= load_q8p("dfly_correction_down.weight", corr_down_, true);
  if (cfg_.enable_logit_correction) {
    ok &= load_q8p("dfly_correction_out.weight", corr_out_, true);
  }
  if (!ok) {
    unload();
    return false;
  }

  // Allocate reusable scratch buffers (for W <= 8, V = 120832)
  const int Wmax = 8;
  const int D = cfg_.hidden_size;
  const int V = (cfg_.enable_logit_correction && corr_out_.rows > 0) ? corr_out_.rows : Hy4Constants::kVocab;
  sc_emb_ = static_cast<__half*>(gpu_alloc(Wmax * D * sizeof(__half)));
  sc_x_ = static_cast<__half*>(gpu_alloc(Wmax * D * sizeof(__half)));
  sc_u_ = static_cast<__half*>(gpu_alloc(Wmax * D * sizeof(__half)));
  sc_qr_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.q_lora_rank * sizeof(__half)));
  sc_q_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * (cfg_.qk_nope + cfg_.qk_rope) * sizeof(__half)));
  sc_q_nope_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.qk_nope * sizeof(__half)));
  sc_q_pe_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.qk_rope * sizeof(__half)));
  sc_q_abs_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.kv_lora_rank * sizeof(__half)));
  sc_kv_raw_ = static_cast<__half*>(gpu_alloc(Wmax * (cfg_.kv_lora_rank + cfg_.qk_rope) * sizeof(__half)));
  sc_k_blk_ = static_cast<__half*>(gpu_alloc(Wmax * (cfg_.kv_lora_rank + cfg_.qk_rope) * sizeof(__half)));
  sc_o_lat_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.kv_lora_rank * sizeof(__half)));
  sc_o_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.v_dim * sizeof(__half)));
  sc_gate_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.n_heads * cfg_.v_dim * sizeof(__half)));
  sc_attn_ = static_cast<__half*>(gpu_alloc(Wmax * D * sizeof(__half)));
  sc_ffn_g_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.ffn_dim * sizeof(__half)));
  sc_ffn_u_ = static_cast<__half*>(gpu_alloc(Wmax * cfg_.ffn_dim * sizeof(__half)));
  sc_hd_ = static_cast<__half*>(gpu_alloc(Wmax * D * sizeof(__half)));
  sc_fusion_in_ = static_cast<__half*>(gpu_alloc(2 * D * sizeof(__half)));
  sc_eh_out_ = static_cast<__half*>(gpu_alloc(D * sizeof(__half)));
  sc_corr_in_ = static_cast<__half*>(gpu_alloc(2 * D * sizeof(__half)));
  sc_corr_g_ = static_cast<__half*>(gpu_alloc(cfg_.logit_correction_length * sizeof(__half)));
  sc_corr_u_ = static_cast<__half*>(gpu_alloc(cfg_.logit_correction_length * sizeof(__half)));
  sc_corr_z_ = static_cast<__half*>(gpu_alloc(std::max(D, cfg_.logit_correction_rank) * sizeof(__half)));
  sc_e_prev_ = static_cast<__half*>(gpu_alloc(D * sizeof(__half)));
  sc_base_logits_ = static_cast<float*>(gpu_alloc(7ull * V * sizeof(float)));
  sc_corr_logits_ = static_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
  sc_final_logits_ = static_cast<float*>(gpu_alloc(7ull * V * sizeof(float)));
  sc_conf_prob_ = static_cast<float*>(gpu_alloc(sizeof(float)));
  sc_pos_dev_ = static_cast<int32_t*>(gpu_alloc(Wmax * sizeof(int32_t)));
  sc_ids_dev_ = static_cast<int32_t*>(gpu_alloc(Wmax * sizeof(int32_t)));
  sc_argmax_dev_ = static_cast<int32_t*>(gpu_alloc(Wmax * sizeof(int32_t)));
  sc_dfly_meta_ = static_cast<int32_t*>(gpu_alloc(8 * sizeof(int32_t)));
  sc_samp_params_ = gpu_alloc(sizeof(kern::GpuSampleParams));
  sc_argmax_blk_v_ = static_cast<float*>(gpu_alloc(64 * sizeof(float)));
  sc_argmax_blk_i_ = static_cast<int32_t*>(gpu_alloc(64 * sizeof(int32_t)));
  h_emb_stage_.resize(Wmax * D);
  h_logits_stage_.resize(V);
  auto pin_alloc = [&](size_t bytes) -> void* {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) == cudaSuccess && ptr) {
      pinned_allocs_.push_back(ptr);
      return ptr;
    }
    return nullptr;
  };
  h_emb_pin_ = static_cast<__half*>(pin_alloc(static_cast<size_t>(Wmax) * D * sizeof(__half)));
  h_pos_pin_ = static_cast<int32_t*>(pin_alloc(Wmax * sizeof(int32_t)));
  h_meta_pin_ = static_cast<int32_t*>(pin_alloc(8 * sizeof(int32_t)));
  h_next_tok_pin_ = static_cast<int32_t*>(pin_alloc(sizeof(int32_t)));
  h_conf_pin_ = static_cast<float*>(pin_alloc(sizeof(float)));
  {
    const char* ng = std::getenv("VX_HY4_NO_GRAPH");
    dfly_graphs_enabled_ = !(ng && ng[0] == '1');
  }
  kern::warmup_dev_scratch();

  if (!sc_final_logits_ || !sc_argmax_dev_ || !sc_ids_dev_ || !sc_dfly_meta_) {
    if (err_out) *err_out = "dfly: CUDA scratch OOM";
    unload();
    return false;
  }

  loaded_ = true;
  return true;
}

bool Hy4DflyDrafter::propose(int32_t anchor_tok,
                             int32_t anchor_pos,
                             const __half* h_t_dev,
                             const DflyTargetHandles& target,
                             int max_draft_k,
                             float temperature,
                             float top_p,
                             float conf_threshold,
                             uint64_t& rng_state,
                             DflyProposal& out,
                             cudaStream_t stream) {
  out.tokens.clear();
  out.confidences.clear();
  out.draft_logits_dev = nullptr;
  if (!loaded_ || (!target.target_output_bf16 && !target.target_output_f16) || !target.fetch_token_emb_f16) return false;
  cudaSetDevice(device_);

  const int K = std::max(1, std::min(max_draft_k, cfg_.block_size - 1));
  const int W = K + 1;  // [anchor_tok, MASK x K]
  const int D = cfg_.hidden_size;
  const int V = target.vocab_size;

  // Allow empirical override of slot_offset (0 = sample_from_anchor [h_d[0..K-1]], 1 = mask slots [h_d[1..K]])
  static const int env_slot_off = []() {
    const char* s = std::getenv("VX_HY4_DFLY_SLOT_OFFSET");
    return (s && *s) ? std::atoi(s) : -1;
  }();
  const int slot_offset = (env_slot_off >= 0) ? env_slot_off : (cfg_.sample_from_anchor ? 0 : 1);

  // 1) Upload positions, metadata [prev_pos, n_sel[0..4]], and token IDs (or host embeddings via pinned RAM)
  __half* emb_buf = h_emb_pin_ ? h_emb_pin_ : h_emb_stage_.data();
  int32_t h_pos_fb[8];
  int32_t h_meta_fb[8];
  int32_t* pos_buf = h_pos_pin_ ? h_pos_pin_ : h_pos_fb;
  int32_t* meta_buf = h_meta_pin_ ? h_meta_pin_ : h_meta_fb;
  for (int s = 0; s < W; ++s) pos_buf[s] = anchor_pos + s;
  cudaMemcpyAsync(sc_pos_dev_, pos_buf, W * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

  meta_buf[0] = target.target_prev_pos;
  for (int i = 0; i < 5; ++i) meta_buf[1 + i] = target.target_n_sel[i];
  cudaMemcpyAsync(sc_dfly_meta_, meta_buf, 6 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

  const bool gpu_greedy_nosync = (temperature <= 0.0f) && (conf_threshold <= 0.0f) &&
                                 (target.target_tok_emb_f16 != nullptr);
  const bool gpu_temp_nosync = (temperature > 0.0f) && (conf_threshold <= 0.0f) &&
                               (target.target_tok_emb_f16 != nullptr) && (sc_samp_params_ != nullptr);
  const bool gpu_fast_nosync = gpu_greedy_nosync || gpu_temp_nosync;
  if (gpu_temp_nosync) {
    kern::GpuSampleParams sp{};
    sp.inv_temp = 1.0f / std::max(temperature, 1e-6f);
    sp.top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    sp.min_p = 0.0f;
    sp.top_k = 0;
    sp.seed = rng_state;
    sp.anchor_pos = anchor_pos;
    sp.pad = 0;
    cudaMemcpyAsync(sc_samp_params_, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream);
  }

  if (target.target_tok_emb_f16) {
    int32_t h_ids[8];
    h_ids[0] = anchor_tok;
    for (int s = 1; s < W; ++s) h_ids[s] = cfg_.mask_token_id;
    cudaMemcpyAsync(sc_ids_dev_, h_ids, W * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  } else {
    target.fetch_token_emb_f16(target.fetch_ctx, anchor_tok, emb_buf);
    if (W > 1) {
      target.fetch_token_emb_f16(target.fetch_ctx, cfg_.mask_token_id, emb_buf + D);
      for (int s = 2; s < W; ++s) {
        std::memcpy(emb_buf + s * D, emb_buf + D, D * sizeof(__half));
      }
    }
    cudaMemcpyAsync(sc_emb_, emb_buf, static_cast<size_t>(W) * D * sizeof(__half),
                    cudaMemcpyHostToDevice, stream);
  }

  auto emit_dfly_5layers_and_lmhead = [&]() {
    if (target.target_tok_emb_f16) {
      kern::launch_gather_emb_f16(target.target_tok_emb_f16, sc_ids_dev_, sc_emb_, W, D, V, stream);
    }
    k_dfly_norm_concat2<<<1, 256, 0, stream>>>(sc_emb_, h_t_dev, fusion_enorm_, fusion_hnorm_,
                                               sc_fusion_in_, D, cfg_.rms_norm_eps);
    kern::launch_linear_q8p(sc_fusion_in_, fusion_eh_.i8, fusion_eh_.scales,
                            sc_eh_out_, 1, D, 2 * D, cc_, stream);
    kern::launch_dfly_fuse_input(h_t_dev, sc_emb_, fusion_enorm_, fusion_hnorm_, sc_eh_out_,
                                 fusion_gate0_, fusion_gate1_, fusion_gate2_,
                                 sc_x_, W, D, cfg_.fuse012 && fusion_gate1_ != nullptr, cfg_.rms_norm_eps, stream);

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_nope + cfg_.qk_rope));
    const int H = cfg_.n_heads;
    const int qk = cfg_.qk_nope + cfg_.qk_rope;
    for (int il = 0; il < 5; ++il) {
      const auto& L = layers_[il];
      kern::launch_rmsnorm_f16(sc_x_, L.attn_norm, sc_u_, W, D, cfg_.rms_norm_eps, stream);

      // Share ONE sc_u_ quantization across fused wq_a + wkv_a_mqa + wqkv_gate (1 launch!)
      kern::launch_quant_act_q8p(sc_u_, W, D, stream);
      kern::Q8PMultiTarget mt_qkv[3] = {
          {L.wq_a.i8, L.wq_a.scales, sc_qr_, cfg_.q_lora_rank},
          {L.wkv_a_mqa.i8, L.wkv_a_mqa.scales, sc_kv_raw_, cfg_.kv_lora_rank + cfg_.qk_rope},
          {L.wqkv_gate.i8, L.wqkv_gate.scales, sc_gate_, H * cfg_.v_dim},
      };
      kern::launch_linear_q8p_multi(sc_u_, mt_qkv, 3, W, D, cc_, stream);

      kern::launch_rmsnorm_f16_inplace(sc_qr_, L.attn_q_a_norm, W, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream);
      kern::launch_linear_q8p(sc_qr_, L.wq_b.i8, L.wq_b.scales, sc_q_, W, H * qk, cfg_.q_lora_rank, cc_, stream);
      const int tot_q = W * H * qk;
      k_split_q_nope_pe<<<(tot_q + 255) / 256, 256, 0, stream>>>(
          sc_q_, sc_q_nope_, sc_q_pe_, W, H, cfg_.qk_nope, cfg_.qk_rope);
      kern::launch_rope_trailing64_f16(sc_q_pe_, sc_pos_dev_, W, H, cfg_.qk_rope, cfg_.qk_rope, cfg_.rope_theta, stream);
      kern::launch_batched_head_q8p(sc_q_nope_, L.wk_b.i8, L.wk_b.scales,
                                    sc_q_abs_, W, H, cfg_.kv_lora_rank, cfg_.qk_nope, cc_, stream);

      kern::launch_rmsnorm_kv_split(sc_kv_raw_, L.attn_kv_a_norm, sc_k_blk_,
                                    W, cfg_.kv_lora_rank, cfg_.qk_rope, cfg_.rms_norm_eps, stream);
      kern::launch_rope_trailing64_f16(sc_k_blk_, sc_pos_dev_, W, 1,
                                       cfg_.kv_lora_rank + cfg_.qk_rope, cfg_.qk_rope, cfg_.rope_theta, stream);

      dim3 ga(H, W);
      k_dfly_mla_attn<<<ga, 64, 0, stream>>>(
          sc_q_abs_, sc_q_pe_,
          target.target_kv_caches[il],
          target.target_sel_groups[il],
          sc_dfly_meta_, il,
          sc_k_blk_, L.attn_sinks, sc_o_lat_,
          W, H, cfg_.kv_lora_rank, cfg_.qk_rope, kq_scale, cfg_.causal);

      kern::launch_batched_head_q8p(sc_o_lat_, L.wv_b.i8, L.wv_b.scales,
                                    sc_o_, W, H, cfg_.v_dim, cfg_.kv_lora_rank, cc_, stream);
      kern::launch_apply_sigmoid_gate_f16(sc_o_, sc_gate_, W * H * cfg_.v_dim, stream);
      kern::launch_linear_q8p(sc_o_, L.wo.i8, L.wo.scales, sc_attn_, W, D, H * cfg_.v_dim, cc_, stream);
      kern::launch_rmsnorm_f16_inplace(sc_attn_, L.attn_post_norm, W, D, cfg_.rms_norm_eps, stream);
      kern::launch_add_f16(sc_x_, sc_x_, sc_attn_, W * D, stream);

      // Dense SwiGLU FFN (9216, unclamped) + fused ffn_gate + ffn_up!
      kern::launch_rmsnorm_f16(sc_x_, L.ffn_norm, sc_u_, W, D, cfg_.rms_norm_eps, stream);
      if (cc_ == 70) {
        kern::launch_fused_gate_up_swiglu_q8p(sc_u_, L.ffn_gate.i8, L.ffn_gate.scales,
                                              L.ffn_up.i8, L.ffn_up.scales,
                                              sc_ffn_g_, sc_ffn_g_, sc_ffn_u_,
                                              W, cfg_.ffn_dim, D, 0.0f, cc_, stream);
      } else {
        kern::launch_quant_act_q8p(sc_u_, W, D, stream);
        kern::Q8PMultiTarget mt_ffn[2] = {
            {L.ffn_gate.i8, L.ffn_gate.scales, sc_ffn_g_, cfg_.ffn_dim},
            {L.ffn_up.i8, L.ffn_up.scales, sc_ffn_u_, cfg_.ffn_dim},
        };
        kern::launch_linear_q8p_multi(sc_u_, mt_ffn, 2, W, D, cc_, stream);
        kern::launch_swiglu_f16(sc_ffn_g_, sc_ffn_u_, sc_ffn_g_, W * cfg_.ffn_dim, 0.0f, stream);
      }
      kern::launch_linear_q8p(sc_ffn_g_, L.ffn_down.i8, L.ffn_down.scales, sc_attn_, W, D, cfg_.ffn_dim, cc_, stream);
      kern::launch_add_f16(sc_x_, sc_x_, sc_attn_, W * D, stream);
    }

    kern::launch_rmsnorm_f16(sc_x_, output_norm_, sc_hd_, W, D, cfg_.rms_norm_eps, stream);
    if (cfg_.enable_logit_correction) {
      if (target.target_output_f16) {
        kern::launch_linear_f16_to_f32(sc_hd_ + static_cast<size_t>(slot_offset) * D,
                                       target.target_output_f16,
                                       sc_base_logits_, K, V, D, cc_, stream);
      } else {
        kern::launch_linear_bf16_to_f32(sc_hd_ + static_cast<size_t>(slot_offset) * D,
                                        target.target_output_bf16,
                                        sc_base_logits_, K, V, D, stream);
      }
    }
  };

  auto emit_greedy_corr_loop = [&]() {
    for (int j = 0; j < K; ++j) {
      const __half* h_j = sc_hd_ + static_cast<size_t>(slot_offset + j) * D;
      const __half* e_prev_ptr = sc_emb_;
      if (j > 0) {
        kern::launch_gather_emb_f16(target.target_tok_emb_f16, sc_argmax_dev_ + (j - 1), sc_e_prev_, 1, D, V, stream);
        e_prev_ptr = sc_e_prev_;
      }
      kern::launch_dfly_corr_concat(h_j, e_prev_ptr, corr_hnorm_, corr_enorm_,
                                    sc_corr_in_, D, cfg_.rms_norm_eps, stream);
      kern::launch_quant_act_q8p(sc_corr_in_, 1, 2 * D, stream);
      kern::launch_linear_q8p_prequant(sc_corr_in_, corr_gate_.i8, corr_gate_.scales,
                                       sc_corr_g_, 1, cfg_.logit_correction_length, 2 * D, cc_, stream);
      kern::launch_linear_q8p_prequant(sc_corr_in_, corr_up_.i8, corr_up_.scales,
                                       sc_corr_u_, 1, cfg_.logit_correction_length, 2 * D, cc_, stream);
      kern::launch_swiglu_f16(sc_corr_g_, sc_corr_u_, sc_corr_g_, cfg_.logit_correction_length, 0.0f, stream);

      float* slot_logits_dev = sc_final_logits_ + static_cast<size_t>(j) * V;
      if (cfg_.enable_logit_correction) {
        const int R = cfg_.logit_correction_rank;
        kern::launch_linear_q8p(sc_corr_g_, corr_down_.i8, corr_down_.scales,
                                sc_corr_z_, 1, R, cfg_.logit_correction_length, cc_, stream);
        const float s_scale = (j < static_cast<int>(h_slot_scale_.size())) ? h_slot_scale_[j] : 1.0f;
        if (std::fabs(s_scale - 1.0f) > 1e-6f) {
          kern::launch_dfly_scale_f16(sc_corr_z_, s_scale, R, stream);
        }
        kern::launch_linear_q8p_add_f32(sc_corr_z_, corr_out_.i8, corr_out_.scales,
                                        sc_base_logits_ + static_cast<size_t>(j) * V,
                                        slot_logits_dev, V, R, cc_, stream);
      } else {
        kern::launch_linear_q8p(sc_corr_g_, corr_down_.i8, corr_down_.scales,
                                sc_corr_z_, 1, D, cfg_.logit_correction_length, cc_, stream);
        kern::launch_add_f16(sc_corr_z_, h_j, sc_corr_z_, D, stream);
        if (target.target_output_f16) {
          kern::launch_linear_f16_to_f32(sc_corr_z_, target.target_output_f16,
                                         slot_logits_dev, 1, V, D, cc_, stream);
        } else {
          kern::launch_linear_bf16_to_f32(sc_corr_z_, target.target_output_bf16,
                                          slot_logits_dev, 1, V, D, stream);
        }
      }
      if (gpu_temp_nosync) {
        kern::launch_sample_row_f32_gpu(slot_logits_dev,
                                        static_cast<const kern::GpuSampleParams*>(sc_samp_params_),
                                        j, sc_argmax_dev_ + j, V, stream);
      } else {
        kern::launch_argmax_rows_f32(slot_logits_dev, sc_argmax_dev_ + j, 1, V, stream);
      }
    }
  };

  // Full DFly2.1 CUDA Graph fast path (1 graph replay replaces ~170 eager launches for BOTH T==0 & T>0!)
  if (gpu_fast_nosync && dfly_graphs_enabled_) {
    const DflyGraphKey gkey{K, gpu_temp_nosync, h_t_dev, target.target_kv_caches[0], target.target_sel_groups[0]};
    auto it = dfly_graph_cache_.find(gkey);
    cudaGraphExec_t exec = (it != dfly_graph_cache_.end()) ? it->second : nullptr;
    if (!exec) {
      cudaStreamSynchronize(stream);
      cudaError_t cerr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
      if (cerr == cudaSuccess) {
        emit_dfly_5layers_and_lmhead();
        emit_greedy_corr_loop();
        cudaGraph_t g = nullptr;
        cerr = cudaStreamEndCapture(stream, &g);
        if (cerr == cudaSuccess && g != nullptr) {
          cerr = cudaGraphInstantiate(&exec, g, 0);
          (void)cudaGraphDestroy(g);
          if (cerr == cudaSuccess && exec != nullptr) {
            dfly_graph_cache_[gkey] = exec;
          } else {
            exec = nullptr;
          }
        }
      }
      if (!exec) {
        (void)cudaGetLastError();
        dfly_graphs_enabled_ = false;
        emit_dfly_5layers_and_lmhead();
        emit_greedy_corr_loop();
      }
    }
    if (exec) {
      cudaGraphLaunch(exec, stream);
    }
    int32_t h_draft_ids[8] = {};
    cudaMemcpyAsync(h_draft_ids, sc_argmax_dev_, static_cast<size_t>(K) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    out.tokens.assign(h_draft_ids, h_draft_ids + K);
    out.confidences.assign(static_cast<size_t>(K), 1.0f);
    out.draft_logits_dev = sc_final_logits_;
    return !out.tokens.empty();
  }

  if (gpu_fast_nosync) {
    emit_dfly_5layers_and_lmhead();
    emit_greedy_corr_loop();
    int32_t h_draft_ids[8] = {};
    cudaMemcpyAsync(h_draft_ids, sc_argmax_dev_, static_cast<size_t>(K) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    out.tokens.assign(h_draft_ids, h_draft_ids + K);
    out.confidences.assign(static_cast<size_t>(K), 1.0f);
    out.draft_logits_dev = sc_final_logits_;
    return !out.tokens.empty();
  }

  // Backbone CUDA Graph fast path (used on V100 / host-emb / confidence-gated paths!)
  static const bool disable_dfly_graph = (std::getenv("VX_HY4_DISABLE_DFLY_GRAPH") != nullptr &&
                                          std::atoi(std::getenv("VX_HY4_DISABLE_DFLY_GRAPH")) != 0);
  const bool allow_bb_graph = !disable_dfly_graph && dfly_graphs_enabled_ && (sc_dfly_meta_ != nullptr);
  const bool key_match = (h_t_dev == graph_ht_key_ &&
                          target.target_kv_caches[0] == graph_kv0_key_ &&
                          target.target_sel_groups[0] == graph_sel0_key_ &&
                          W == graph_w_key_ && slot_offset == graph_soff_key_ && V == graph_v_key_);
  if (allow_bb_graph && graph_state_ == 2 && key_match && backbone_graph_exec_) {
    cudaGraphLaunch(backbone_graph_exec_, stream);
  } else if (allow_bb_graph && graph_state_ >= 0) {
    if (graph_state_ == 2 && !key_match) {
      if (backbone_graph_exec_) { cudaGraphExecDestroy(backbone_graph_exec_); backbone_graph_exec_ = nullptr; }
      graph_state_ = 1;
    }
    if (graph_state_ == 0) {
      emit_dfly_5layers_and_lmhead();
      graph_state_ = 1;
    } else {
      cudaStreamSynchronize(stream);
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_dfly_5layers_and_lmhead();
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr) {
          cudaGraphExec_t ex = nullptr;
          if (cudaGraphInstantiate(&ex, gr, 0) == cudaSuccess && ex) {
            backbone_graph_exec_ = ex;
            graph_ht_key_ = h_t_dev;
            graph_kv0_key_ = target.target_kv_caches[0];
            graph_sel0_key_ = target.target_sel_groups[0];
            graph_w_key_ = W;
            graph_soff_key_ = slot_offset;
            graph_v_key_ = V;
            graph_state_ = 2;
            cudaGraphLaunch(backbone_graph_exec_, stream);
          } else {
            graph_state_ = -1;
            emit_dfly_5layers_and_lmhead();
          }
          cudaGraphDestroy(gr);
        } else {
          graph_state_ = -1;
          (void)cudaGetLastError();
          emit_dfly_5layers_and_lmhead();
        }
      } else {
        graph_state_ = -1;
        emit_dfly_5layers_and_lmhead();
      }
    }
  } else {
    emit_dfly_5layers_and_lmhead();
  }

  // 6) Serial autoregressive correction head for host-emb (V100) / non-greedy / confidence-gated sampling
  int32_t prev_tok = anchor_tok;
  for (int j = 0; j < K; ++j) {
    const __half* h_j = sc_hd_ + static_cast<size_t>(slot_offset + j) * D;
    const __half* e_prev_ptr = sc_emb_;
    if (j > 0) {
      if (target.target_tok_emb_f16) {
        cudaMemcpyAsync(sc_ids_dev_, &prev_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        kern::launch_gather_emb_f16(target.target_tok_emb_f16, sc_ids_dev_, sc_e_prev_, 1, D, V, stream);
      } else {
        target.fetch_token_emb_f16(target.fetch_ctx, prev_tok, emb_buf);
        cudaMemcpyAsync(sc_e_prev_, emb_buf, D * sizeof(__half), cudaMemcpyHostToDevice, stream);
      }
      e_prev_ptr = sc_e_prev_;
    }

    kern::launch_dfly_corr_concat(h_j, e_prev_ptr, corr_hnorm_, corr_enorm_,
                                  sc_corr_in_, D, cfg_.rms_norm_eps, stream);
    if (cc_ == 70) {
      kern::launch_fused_gate_up_swiglu_q8p(sc_corr_in_, corr_gate_.i8, corr_gate_.scales,
                                            corr_up_.i8, corr_up_.scales,
                                            sc_corr_g_, sc_corr_g_, sc_corr_u_,
                                            1, cfg_.logit_correction_length, 2 * D, 0.0f, cc_, stream);
    } else {
      kern::launch_quant_act_q8p(sc_corr_in_, 1, 2 * D, stream);
      kern::launch_linear_q8p_prequant(sc_corr_in_, corr_gate_.i8, corr_gate_.scales,
                                       sc_corr_g_, 1, cfg_.logit_correction_length, 2 * D, cc_, stream);
      kern::launch_linear_q8p_prequant(sc_corr_in_, corr_up_.i8, corr_up_.scales,
                                       sc_corr_u_, 1, cfg_.logit_correction_length, 2 * D, cc_, stream);
      kern::launch_swiglu_f16(sc_corr_g_, sc_corr_u_, sc_corr_g_, cfg_.logit_correction_length, 0.0f, stream);
    }

    float* slot_logits_dev = sc_final_logits_ + static_cast<size_t>(j) * V;
    if (cfg_.enable_logit_correction) {
      const int R = cfg_.logit_correction_rank;
      kern::launch_linear_q8p(sc_corr_g_, corr_down_.i8, corr_down_.scales,
                              sc_corr_z_, 1, R, cfg_.logit_correction_length, cc_, stream);
      const float s_scale = (j < static_cast<int>(h_slot_scale_.size())) ? h_slot_scale_[j] : 1.0f;
      if (std::fabs(s_scale - 1.0f) > 1e-6f) {
        kern::launch_dfly_scale_f16(sc_corr_z_, s_scale, R, stream);
      }
      if (cc_ == 70) {
        kern::launch_linear_q8p_to_f32(sc_corr_z_, corr_out_.i8, corr_out_.scales,
                                       sc_corr_logits_, 1, V, R, cc_, stream);
        if (temperature > 0.0f || !sc_argmax_blk_v_ || !sc_argmax_blk_i_) {
          kern::launch_dfly_add_logits_f32(slot_logits_dev,
                                           sc_base_logits_ + static_cast<size_t>(j) * V,
                                           sc_corr_logits_, V, stream);
        }
      } else {
        kern::launch_linear_q8p_add_f32(sc_corr_z_, corr_out_.i8, corr_out_.scales,
                                        sc_base_logits_ + static_cast<size_t>(j) * V,
                                        slot_logits_dev, V, R, cc_, stream);
      }
    } else {
      kern::launch_linear_q8p(sc_corr_g_, corr_down_.i8, corr_down_.scales,
                              sc_corr_z_, 1, D, cfg_.logit_correction_length, cc_, stream);
      kern::launch_add_f16(sc_corr_z_, h_j, sc_corr_z_, D, stream);
      if (target.target_output_f16) {
        kern::launch_linear_f16_to_f32(sc_corr_z_, target.target_output_f16,
                                       slot_logits_dev, 1, V, D, cc_, stream);
      } else {
        kern::launch_linear_bf16_to_f32(sc_corr_z_, target.target_output_bf16,
                                        slot_logits_dev, 1, V, D, stream);
      }
    }

    float conf = 1.0f;
    if (conf_w_ && cfg_.has_confidence_head) {
      const int R_conf = cfg_.confidence_head_with_lc ? cfg_.logit_correction_rank : 0;
      kern::launch_dfly_confidence(h_j, R_conf > 0 ? sc_corr_z_ : nullptr,
                                   conf_w_, conf_b_, sc_conf_prob_, D, R_conf, stream);
    }

    int32_t next_tok = 0;
    if (temperature <= 0.0f) {
      if (cc_ == 70 && sc_argmax_blk_v_ && sc_argmax_blk_i_) {
        const float* a_ptr = cfg_.enable_logit_correction ? (sc_base_logits_ + static_cast<size_t>(j) * V) : slot_logits_dev;
        const float* b_ptr = cfg_.enable_logit_correction ? sc_corr_logits_ : nullptr;
        k_dfly_argmax_p1<<<64, 256, 0, stream>>>(a_ptr, b_ptr, V, sc_argmax_blk_v_, sc_argmax_blk_i_);
        k_dfly_argmax_p2<<<1, 64, 0, stream>>>(sc_argmax_blk_v_, sc_argmax_blk_i_, 64, sc_argmax_dev_);
      } else if (cc_ == 70) {
        k_argmax_f32<<<1, 256, 0, stream>>>(slot_logits_dev, V, sc_argmax_dev_);
      } else {
        kern::launch_argmax_rows_f32(slot_logits_dev, sc_argmax_dev_, 1, V, stream);
      }
      int32_t* nt_dst = h_next_tok_pin_ ? h_next_tok_pin_ : &next_tok;
      float* cf_dst = h_conf_pin_ ? h_conf_pin_ : &conf;
      cudaMemcpyAsync(nt_dst, sc_argmax_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      if (conf_w_ && cfg_.has_confidence_head) {
        cudaMemcpyAsync(cf_dst, sc_conf_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream);
      }
      cudaStreamSynchronize(stream);
      if (h_next_tok_pin_) next_tok = *h_next_tok_pin_;
      if (conf_w_ && cfg_.has_confidence_head && h_conf_pin_) conf = *h_conf_pin_;
    } else {
      cudaMemcpyAsync(h_logits_stage_.data(), slot_logits_dev, static_cast<size_t>(V) * sizeof(float),
                      cudaMemcpyDeviceToHost, stream);
      if (conf_w_ && cfg_.has_confidence_head) {
        cudaMemcpyAsync(&conf, sc_conf_prob_, sizeof(float), cudaMemcpyDeviceToHost, stream);
      }
      cudaStreamSynchronize(stream);
      next_tok = sample_logits_host(h_logits_stage_.data(), V, temperature, top_p, rng_state);
    }

    out.tokens.push_back(next_tok);
    out.confidences.push_back(conf);
    prev_tok = next_tok;

    if (conf_threshold > 0.0f && conf < conf_threshold && j >= 0) {
      break;
    }
  }

  out.draft_logits_dev = sc_final_logits_;
  return !out.tokens.empty();
}

}  // namespace vx::hy4
