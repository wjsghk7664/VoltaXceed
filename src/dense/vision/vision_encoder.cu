#include "vision/vision_encoder.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <vector>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/arch_policy.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/vtq.h"

namespace axd::vision {

namespace {

#define VXD_VIS_CK(expr)                                                                                 \
  do {                                                                                                   \
    cudaError_t _e = (expr);                                                                             \
    if (_e != cudaSuccess) {                                                                             \
      vx::fail("vision_encoder CUDA error ({}) at {}:{}", cudaGetErrorString(_e), __FILE__, __LINE__);   \
    }                                                                                                    \
  } while (0)

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct AttnTile {
  int32_t seg_start;
  int32_t seg_end;
  int32_t q_start;
};

// ---- Vision CUDA Kernels (Volta sm_70+ native, FP32 residual & exact GELU) ---------------------

__global__ void k_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = src[i];
    if (!isfinite(v)) v = 0.0f;
    v = fminf(65504.0f, fmaxf(-65504.0f, v));
    dst[i] = __float2half_rn(v);
  }
}

// Fallback F16 weight * F16 act -> F32 GEMM when cuBLAS is unavailable.
__global__ void k_f16_gemm_tn_f32_fallback(const __half* __restrict__ w, int N, int K,
                                           const __half* __restrict__ x, int M,
                                           float* __restrict__ y, int ldy,
                                           float scale2 = 1.0f) {
  const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int m = static_cast<int>(blockIdx.y);
  if (row >= N || m >= M) return;
  const __half* wr = w + static_cast<size_t>(row) * K;
  const __half* xm = x + static_cast<size_t>(m) * K;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += __half2float(wr[k]) * __half2float(xm[k]);
  y[static_cast<size_t>(m) * ldy + row] = acc * scale2;
}

// Add bilinear 4-tap interpolated position embedding table to patch embeddings in-place.
__global__ void k_vision_add_pos_embed_f32(float* __restrict__ hidden,
                                           const __half* __restrict__ pos_table,
                                           const int32_t* __restrict__ interp_idx,
                                           const float* __restrict__ interp_w,
                                           int N, int D) {
  const int p = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= N || d >= D) return;
  const int32_t* idx = interp_idx + static_cast<size_t>(p) * 4u;
  const float* w = interp_w + static_cast<size_t>(p) * 4u;
  float sum = 0.0f;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    sum += w[t] * __half2float(pos_table[static_cast<size_t>(idx[t]) * D + d]);
  }
  hidden[static_cast<size_t>(p) * D + d] += sum;
}

// Standard LayerNorm (mean + variance, weight + bias, eps) in FP32.
__global__ void k_vision_layernorm_f32(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       const float* __restrict__ b,
                                       float* __restrict__ y,
                                       int N, int D, float eps) {
  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<size_t>(row) * D;
  float* yr = y + static_cast<size_t>(row) * D;

  float sum = 0.0f;
  for (int d = tid; d < D; d += 256) sum += xr[d];
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_sum[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_sum[0];

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float diff = xr[d] - mean;
    sq += diff * diff;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = s_sq[0];

  for (int d = tid; d < D; d += 256) {
    yr[d] = (xr[d] - mean) * inv_std * w[d] + b[d];
  }
}

// Row gather permutation: dst[i, :] = src[perm[i], :]
__global__ void k_vision_gather_rows_f32(const float* __restrict__ src,
                                         const int32_t* __restrict__ perm,
                                         float* __restrict__ dst,
                                         int N, int D) {
  const int row = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= N || d >= D) return;
  const int src_row = perm[row];
  dst[static_cast<size_t>(row) * D + d] = src[static_cast<size_t>(src_row) * D + d];
}

// Split fused QKV[m, 3*D] FP32 -> add bias -> apply 2D Axial NeoX RoPE to Q & K -> write Q/K/V[t0+r, D] FP16.
__global__ void k_vision_qkv_bias_rope_f16(const float* __restrict__ qkv,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ rope_cos,
                                           const float* __restrict__ rope_sin,
                                           __half* __restrict__ q_out,
                                           __half* __restrict__ k_out,
                                           __half* __restrict__ v_out,
                                           int t0, int m, int n_head, int head_dim) {
  const int r = static_cast<int>(blockIdx.y);
  const int D = n_head * head_dim;
  const int half_d = head_dim >> 1;
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= m || idx >= n_head * half_d) return;

  const int h = idx / half_d;
  const int i = idx - h * half_d;
  const int t = t0 + r;
  const int d0 = h * head_dim + i;
  const int d1 = d0 + half_d;

  const float* row = qkv + static_cast<size_t>(r) * (3 * D);
  const float c0 = rope_cos[static_cast<size_t>(t) * head_dim + i];
  const float s0 = rope_sin[static_cast<size_t>(t) * head_dim + i];
  const float c1 = rope_cos[static_cast<size_t>(t) * head_dim + half_d + i];
  const float s1 = rope_sin[static_cast<size_t>(t) * head_dim + half_d + i];

  const float q0 = row[d0] + bias[d0];
  const float q1 = row[d1] + bias[d1];
  q_out[static_cast<size_t>(t) * D + d0] = __float2half_rn(q0 * c0 - q1 * s0);
  q_out[static_cast<size_t>(t) * D + d1] = __float2half_rn(q1 * c1 + q0 * s1);

  const float k0 = row[D + d0] + bias[D + d0];
  const float k1 = row[D + d1] + bias[D + d1];
  k_out[static_cast<size_t>(t) * D + d0] = __float2half_rn(k0 * c0 - k1 * s0);
  k_out[static_cast<size_t>(t) * D + d1] = __float2half_rn(k1 * c1 + k0 * s1);

  const float v0 = row[2 * D + d0] + bias[2 * D + d0];
  const float v1 = row[2 * D + d1] + bias[2 * D + d1];
  v_out[static_cast<size_t>(t) * D + d0] = __float2half_rn(v0);
  v_out[static_cast<size_t>(t) * D + d1] = __float2half_rn(v1);
}

// Sprint C: Native `sm_80..sm_120a` Tensor Core (`mma.m16n8k16`) Bidirectional Variable-Length FlashAttention for `head_dim=96`.
// 4 warps (128 threads) = 64 query tokens / CTA (`16` Q/warp), `kBK = 32`, `13.3 KiB` union SMEM, ZERO SMEM `P` roundtrip!
__global__ void __launch_bounds__(128, 4) k_vision_flash_attn_d96_tc_sm80(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ Out,
    const AttnTile* __restrict__ tiles,
    int n_tiles,
    int n_head,
    float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kBQ = 64;
  constexpr int kBK = 32;
  constexpr int kDim = 96;
  constexpr int kStride = 104;  // 96 + 8 halfs = 208 B (16B aligned, 0 bank conflicts for ldmatrix.x4!)
  union VisionAttnSmem {
    __half q[kBQ][kStride];
    struct {
      __half k[kBK][kStride];
      __half v[kBK][kStride];
    } kv;
  };
  __shared__ __align__(16) VisionAttnSmem sm;

  const int tile_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles || h >= n_head) return;

  const AttnTile tl = tiles[tile_idx];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int D = n_head * kDim;
  const int h_off = h * kDim;

  // 1) Cooperatively load 64 x 96 Q tile (`64 * 12 = 768` uint4 -> 6 uint4/thread) into `sm.q`.
  for (int e = tid; e < kBQ * 12; e += 128) {
    const int qr = e / 12;
    const int d8 = (e - qr * 12) * 8;
    const int q_idx = tl.q_start + qr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (q_idx < tl.seg_end) {
      v = __ldg(reinterpret_cast<const uint4*>(Q + static_cast<size_t>(q_idx) * D + h_off + d8));
    }
    *reinterpret_cast<uint4*>(&sm.q[qr][d8]) = v;
  }
  __syncthreads();

  // 2) Load this warp's 16 x 96 Q tile into `q_frag[6][4]` via `ldmatrix.x4`.
  uint32_t q_frag[6][4];
  const int q_ld_r = warp * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
  const int q_ld_c = ((lane >> 4) & 1) * 8;
#pragma unroll
  for (int d16 = 0; d16 < 6; ++d16) {
    vx::gpu::ldmatrix_m8n8_x4_b16(q_frag[d16], &sm.q[q_ld_r][d16 * 16 + q_ld_c]);
  }
  __syncthreads();

  float m_i[2] = {-1e30f, -1e30f};
  float l_i[2] = {0.0f, 0.0f};
  float o_acc[12][4] = {};

  const int k_ld_r = lane & 7;
  const int k_ld_c = ((lane >> 3) & 1) * 8;
  const int v_ld_r = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int v_ld_c = ((lane >> 4) & 1) * 8;

  for (int k_base = tl.seg_start; k_base < tl.seg_end; k_base += kBK) {
    const int k_cnt = min(kBK, tl.seg_end - k_base);
    // Load K and V tiles (`32 * 12 = 384` uint4 each -> 3 uint4/thread).
    for (int e = tid; e < kBK * 12; e += 128) {
      const int kk = e / 12;
      const int d8 = (e - kk * 12) * 8;
      uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
      uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
      if (kk < k_cnt) {
        const size_t g_off = static_cast<size_t>(k_base + kk) * D + h_off + d8;
        kv_k = __ldg(reinterpret_cast<const uint4*>(K + g_off));
        kv_v = __ldg(reinterpret_cast<const uint4*>(V + g_off));
      }
      *reinterpret_cast<uint4*>(&sm.kv.k[kk][d8]) = kv_k;
      *reinterpret_cast<uint4*>(&sm.kv.v[kk][d8]) = kv_v;
    }
    __syncthreads();

    // 3) QK^T (16 x 32) on FP16 Tensor Cores with FP32 accum (overflow-proof on un-normed ViT sinks; 1-layer cos=0.99999999!).
    float s_acc[4][4] = {};
#pragma unroll
    for (int kn = 0; kn < 4; ++kn) {
#pragma unroll
      for (int d16 = 0; d16 < 6; ++d16) {
        uint32_t kf[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kf, &sm.kv.k[kn * 8 + k_ld_r][d16 * 16 + k_ld_c]);
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[kn][0], s_acc[kn][1], s_acc[kn][2], s_acc[kn][3],
            q_frag[d16][0], q_frag[d16][1], q_frag[d16][2], q_frag[d16][3],
            kf[0], kf[1]);
      }
    }

    // 4) Exact FP32 Online Softmax directly in registers -> pack into `p_frag[2][4]`!
    float rmax[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int kn = 0; kn < 4; ++kn) {
      const int kc0 = kn * 8 + 2 * t4;
      const int kc1 = kc0 + 1;
      s_acc[kn][0] = (kc0 < k_cnt) ? (s_acc[kn][0] * scale) : -1e30f;
      s_acc[kn][1] = (kc1 < k_cnt) ? (s_acc[kn][1] * scale) : -1e30f;
      s_acc[kn][2] = (kc0 < k_cnt) ? (s_acc[kn][2] * scale) : -1e30f;
      s_acc[kn][3] = (kc1 < k_cnt) ? (s_acc[kn][3] * scale) : -1e30f;
      rmax[0] = fmaxf(rmax[0], fmaxf(s_acc[kn][0], s_acc[kn][1]));
      rmax[1] = fmaxf(rmax[1], fmaxf(s_acc[kn][2], s_acc[kn][3]));
    }
    rmax[0] = fmaxf(rmax[0], __shfl_xor_sync(0xFFFFFFFFu, rmax[0], 1));
    rmax[0] = fmaxf(rmax[0], __shfl_xor_sync(0xFFFFFFFFu, rmax[0], 2));
    rmax[1] = fmaxf(rmax[1], __shfl_xor_sync(0xFFFFFFFFu, rmax[1], 1));
    rmax[1] = fmaxf(rmax[1], __shfl_xor_sync(0xFFFFFFFFu, rmax[1], 2));

    const float m_new0 = fmaxf(m_i[0], rmax[0]);
    const float m_new1 = fmaxf(m_i[1], rmax[1]);
    const float alpha0 = (m_i[0] > -1e20f) ? __expf(m_i[0] - m_new0) : 0.0f;
    const float alpha1 = (m_i[1] > -1e20f) ? __expf(m_i[1] - m_new1) : 0.0f;
    m_i[0] = m_new0;
    m_i[1] = m_new1;
    l_i[0] *= alpha0;
    l_i[1] *= alpha1;
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
      o_acc[dn][0] *= alpha0;
      o_acc[dn][1] *= alpha0;
      o_acc[dn][2] *= alpha1;
      o_acc[dn][3] *= alpha1;
    }

    uint32_t p_frag[2][4];
    float l_add0 = 0.0f, l_add1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kn0 = ks * 2;
      const int kn1 = ks * 2 + 1;
      const float p00 = (kn0 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn0][0] - m_new0) : 0.0f;
      const float p01 = (kn0 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn0][1] - m_new0) : 0.0f;
      const float p02 = (kn0 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn0][2] - m_new1) : 0.0f;
      const float p03 = (kn0 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn0][3] - m_new1) : 0.0f;
      const float p10 = (kn1 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn1][0] - m_new0) : 0.0f;
      const float p11 = (kn1 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn1][1] - m_new0) : 0.0f;
      const float p12 = (kn1 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn1][2] - m_new1) : 0.0f;
      const float p13 = (kn1 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn1][3] - m_new1) : 0.0f;
      l_add0 += p00 + p01 + p10 + p11;
      l_add1 += p02 + p03 + p12 + p13;
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 1);
    l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 2);
    l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 1);
    l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 2);
    l_i[0] += l_add0;
    l_i[1] += l_add1;

    // 5) PV (16 x 96) on FP16 Tensor Cores using `ldmatrix.x4.trans` with exact FP32 accum!
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
#pragma unroll
      for (int dp = 0; dp < 6; ++dp) {
        uint32_t vf[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vf, &sm.kv.v[k_off + v_ld_r][dp * 16 + v_ld_c]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dp * 2][0], o_acc[dp * 2][1], o_acc[dp * 2][2], o_acc[dp * 2][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            vf[0], vf[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1], o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            vf[2], vf[3]);
      }
    }
    __syncthreads();
  }

  // 6) Normalize and write FP32 output.
  const int q0 = tl.q_start + warp * 16 + g;
  const int q1 = q0 + 8;
  const float inv_l0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
  const float inv_l1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
  if (q0 < tl.seg_end) {
    float* op0 = Out + static_cast<size_t>(q0) * D + h_off;
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
      op0[dn * 8 + 2 * t4] = o_acc[dn][0] * inv_l0;
      op0[dn * 8 + 2 * t4 + 1] = o_acc[dn][1] * inv_l0;
    }
  }
  if (q1 < tl.seg_end) {
    float* op1 = Out + static_cast<size_t>(q1) * D + h_off;
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
      op1[dn * 8 + 2 * t4] = o_acc[dn][2] * inv_l1;
      op1[dn * 8 + 2 * t4 + 1] = o_acc[dn][3] * inv_l1;
    }
  }
#else
  (void)Q; (void)K; (void)V; (void)Out; (void)tiles; (void)n_tiles; (void)n_head; (void)scale;
#endif
}

// Volta-Optimized Bidirectional Variable-Length FlashAttention for head_dim=96 (O(1) SMEM, exact FP32 softmax).
// 8 warps = 8 query tokens per CTA; each warp maps 32 lanes x 3 dims = 96 head_dim with 0 bank conflicts!
__global__ void __launch_bounds__(256, 3) k_vision_flash_attn_d96_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ Out,
    const AttnTile* __restrict__ tiles,
    int n_tiles,
    int n_head,
    float scale) {
  constexpr int kBK = 32;
  constexpr int kStride = 100;  // padded from 96 halfs (200B) to eliminate 32-bank conflicts
  __shared__ alignas(16) __half sm_k[kBK][kStride];
  __shared__ alignas(16) __half sm_v[kBK][kStride];

  const int tile_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles || h >= n_head) return;

  const AttnTile tl = tiles[tile_idx];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D = n_head * 96;
  const int h_off = h * 96;

  const int q_idx = tl.q_start + warp;
  const bool q_valid = (q_idx < tl.seg_end);

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_valid) {
    const __half* qp = Q + static_cast<size_t>(q_idx) * D + h_off;
    q0 = __half2float(qp[lane]);
    q1 = __half2float(qp[lane + 32]);
    q2 = __half2float(qp[lane + 64]);
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

  for (int k_base = tl.seg_start; k_base < tl.seg_end; k_base += kBK) {
    const int k_cnt = min(kBK, tl.seg_end - k_base);
    // Cooperative load of K and V tiles: 256 threads load 32 * 48 = 1536 half2 elements (6 half2/thread)
    for (int e = tid; e < k_cnt * 48; e += 256) {
      const int kk = e / 48;
      const int d2 = (e - kk * 48) * 2;
      const size_t g_off = static_cast<size_t>(k_base + kk) * D + h_off + d2;
      *reinterpret_cast<__half2*>(&sm_k[kk][d2]) = *reinterpret_cast<const __half2*>(K + g_off);
      *reinterpret_cast<__half2*>(&sm_v[kk][d2]) = *reinterpret_cast<const __half2*>(V + g_off);
    }
    __syncthreads();

    if (q_valid) {
      for (int kk = 0; kk < k_cnt; ++kk) {
        const float k0 = __half2float(sm_k[kk][lane]);
        const float k1 = __half2float(sm_k[kk][lane + 32]);
        const float k2 = __half2float(sm_k[kk][lane + 64]);
        float dot = q0 * k0 + q1 * k1 + q2 * k2;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        const float s = dot * scale;
        const float m_new = fmaxf(m_i, s);
        const float alpha = __expf(m_i - m_new);
        const float p = __expf(s - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * __half2float(sm_v[kk][lane]);
        o1 = o1 * alpha + p * __half2float(sm_v[kk][lane + 32]);
        o2 = o2 * alpha + p * __half2float(sm_v[kk][lane + 64]);
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* op = Out + static_cast<size_t>(q_idx) * D + h_off;
    op[lane] = o0 * inv_l;
    op[lane + 32] = o1 * inv_l;
    op[lane + 64] = o2 * inv_l;
  }
}

// Generic fallback bidirectional FlashAttention for any head_dim != 96.
__global__ void k_vision_flash_attn_generic_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ Out,
    const AttnTile* __restrict__ tiles,
    int n_tiles,
    int n_head,
    int head_dim,
    float scale) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles || h >= n_head) return;
  const AttnTile tl = tiles[tile_idx];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q_idx = tl.q_start + warp;
  if (q_idx >= tl.seg_end) return;

  const int D = n_head * head_dim;
  const int h_off = h * head_dim;
  const __half* qp = Q + static_cast<size_t>(q_idx) * D + h_off;
  float* op = Out + static_cast<size_t>(q_idx) * D + h_off;

  float m_i = -1e30f;
  float l_i = 0.0f;
  for (int d = lane; d < head_dim; d += 32) op[d] = 0.0f;

  for (int k_idx = tl.seg_start; k_idx < tl.seg_end; ++k_idx) {
    const __half* kp = K + static_cast<size_t>(k_idx) * D + h_off;
    const __half* vp = V + static_cast<size_t>(k_idx) * D + h_off;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) dot += __half2float(qp[d]) * __half2float(kp[d]);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    const float s = dot * scale;
    const float m_new = fmaxf(m_i, s);
    const float alpha = __expf(m_i - m_new);
    const float p = __expf(s - m_new);
    l_i = l_i * alpha + p;
    for (int d = lane; d < head_dim; d += 32) op[d] = op[d] * alpha + p * __half2float(vp[d]);
    m_i = m_new;
  }
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  for (int d = lane; d < head_dim; d += 32) op[d] *= inv_l;
}

// Residual add with optional bias: dst[r, d] += src[r, d] + (bias ? bias[d] : 0)
__global__ void k_vision_add_bias_residual_f32(float* __restrict__ dst,
                                               const float* __restrict__ src,
                                               const float* __restrict__ bias,
                                               int M, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= M || d >= D) return;
  const size_t idx = static_cast<size_t>(r) * D + d;
  dst[idx] += src[idx] + (bias ? bias[d] : 0.0f);
}

// In-place exact GELU (matches PyTorch F.gelu(..., approximate='none')) with optional bias add.
__global__ void k_vision_bias_gelu_f32(float* __restrict__ x, const float* __restrict__ bias, int M, int D) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= M || d >= D) return;
  const size_t idx = static_cast<size_t>(r) * D + d;
  const float v = x[idx] + (bias ? bias[d] : 0.0f);
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  x[idx] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
}

// Exact Muse-Glimmer pixel_shuffle:
//   x = x[shuffle_idx].view(N_merged, merge_sq, D).permute(0, 2, 1).reshape(N_merged, D * merge_sq)
__global__ void k_vision_pixel_shuffle_f32(const float* __restrict__ src,
                                           const int32_t* __restrict__ shuffle_idx,
                                           float* __restrict__ dst,
                                           int n_merged, int D, int merge_sq) {
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= n_merged || d >= D) return;
  float* out_row = dst + static_cast<size_t>(m) * (D * merge_sq) + static_cast<size_t>(d) * merge_sq;
  for (int s = 0; s < merge_sq; ++s) {
    const int src_row = shuffle_idx[m * merge_sq + s];
    out_row[s] = src[static_cast<size_t>(src_row) * D + d];
  }
}

// Exact `MuseGlimmerRMSNorm(with_scale=False, eps=1e-5)` / `Gemma4RMSNorm(with_scale=False)`.
__global__ void k_vision_rmsnorm_noscale_f32(float* __restrict__ x, int N, int D, float eps) {
  __shared__ float s_sq[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* xr = x + static_cast<size_t>(row) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = xr[d];
    sq += v * v;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_sq[0];
  for (int d = tid; d < D; d += 256) xr[d] *= inv_rms;
}

// ---- Gemma 4 27L Vision Encoder CUDA Kernels (sm_70+ & sm_80..sm_121a Tensor Core d72) --------

// Exact `Gemma4VisionPatchEmbedder._position_embeddings`:
//   hidden[p, d] += pos_table[0, pos_x[p], d] + pos_table[1, pos_y[p], d]
__global__ void k_gemma4_vision_add_pos_embed_f32(float* __restrict__ hidden,
                                                  const __half* __restrict__ pos_table,
                                                  const int32_t* __restrict__ pos_x,
                                                  const int32_t* __restrict__ pos_y,
                                                  int N, int D, int pos_size) {
  const int p = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= N || d >= D) return;
  const int x = max(0, min(pos_x[p], pos_size - 1));
  const int y = max(0, min(pos_y[p], pos_size - 1));
  const float ex = __half2float(pos_table[static_cast<size_t>(x) * D + d]);
  const float ey = __half2float(pos_table[(static_cast<size_t>(pos_size) + static_cast<size_t>(y)) * D + d]);
  hidden[static_cast<size_t>(p) * D + d] += ex + ey;
}

// Exact `Gemma4RMSNorm(with_scale=True)`: y = x * rsqrt(mean(x^2) + eps) * w (NO +1 offset).
__global__ void k_vision_rmsnorm_scaled_f32(const float* __restrict__ x,
                                            const float* __restrict__ w,
                                            float* __restrict__ y,
                                            int N, int D, float eps) {
  __shared__ float s_sq[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xr = x + static_cast<size_t>(row) * D;
  float* yr = y + static_cast<size_t>(row) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = xr[d];
    sq += v * v;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_sq[0];
  for (int d = tid; d < D; d += 256) {
    yr[d] = xr[d] * inv_rms * w[d];
  }
}

// Fused `dst += Gemma4RMSNorm(src, w, eps)` for Gemma 4 post_attention_layernorm & post_feedforward_layernorm.
__global__ void k_vision_rmsnorm_residual_add_f32(float* __restrict__ dst,
                                                  const float* __restrict__ src,
                                                  const float* __restrict__ w,
                                                  int N, int D, float eps) {
  __shared__ float s_sq[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* sr = src + static_cast<size_t>(row) * D;
  float* dr = dst + static_cast<size_t>(row) * D;

  float sq = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = sr[d];
    sq += v * v;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_sq[0];
  for (int d = tid; d < D; d += 256) {
    dr[d] += sr[d] * inv_rms * w[d];
  }
}

// Zero-SMEM 4-register Gemma 4 Vision Q/K/V RMSNorm + 2D Axial RoPE for exact `head_dim = 72` (`18 lanes * 4 = 72`).
// 4 warps/CTA = 4 heads/CTA; applies `q_norm` + 2D axial RoPE ([0..35] by x, [36..71] by y), `k_norm` + RoPE, weightless `v_norm`.
__global__ void __launch_bounds__(128, 4) k_gemma4_vision_qkv_norm_rope_d72_f16(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int t0, int m, int n_head, float eps) {
  constexpr int kDim = 72;
  constexpr int kQtr = 18;
  const int r = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + warp;
  if (r >= m || h >= n_head) return;

  const int D = n_head * kDim;
  const int h_off = h * kDim;
  const int t = t0 + r;
  const float* row = qkv + static_cast<size_t>(r) * (3 * D);
  const bool active = (lane < kQtr);

  float cx = 1.0f, sx = 0.0f, cy = 1.0f, sy = 0.0f;
  if (active) {
    const float* rc = rope_cos + static_cast<size_t>(t) * kDim;
    const float* rs = rope_sin + static_cast<size_t>(t) * kDim;
    cx = rc[lane];
    sx = rs[lane];
    cy = rc[36 + lane];
    sy = rs[36 + lane];
  }

  // Q: RMSNorm(q_norm_w) + 2D Axial RoPE
  {
    const float* qp = row + h_off;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
      v0 = qp[lane];
      v1 = qp[lane + 18];
      v2 = qp[lane + 36];
      v3 = qp[lane + 54];
    }
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);
    const float inv = rsqrtf(sq * (1.0f / 72.0f) + eps);
    if (active) {
      v0 *= inv * q_norm_w[lane];
      v1 *= inv * q_norm_w[lane + 18];
      v2 *= inv * q_norm_w[lane + 36];
      v3 *= inv * q_norm_w[lane + 54];
      __half* qo = q_out + static_cast<size_t>(t) * D + h_off;
      qo[lane]      = __float2half_rn(v0 * cx - v1 * sx);
      qo[lane + 18] = __float2half_rn(v1 * cx + v0 * sx);
      qo[lane + 36] = __float2half_rn(v2 * cy - v3 * sy);
      qo[lane + 54] = __float2half_rn(v3 * cy + v2 * sy);
    }
  }

  // K: RMSNorm(k_norm_w) + 2D Axial RoPE
  {
    const float* kp = row + D + h_off;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
      v0 = kp[lane];
      v1 = kp[lane + 18];
      v2 = kp[lane + 36];
      v3 = kp[lane + 54];
    }
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);
    const float inv = rsqrtf(sq * (1.0f / 72.0f) + eps);
    if (active) {
      v0 *= inv * k_norm_w[lane];
      v1 *= inv * k_norm_w[lane + 18];
      v2 *= inv * k_norm_w[lane + 36];
      v3 *= inv * k_norm_w[lane + 54];
      __half* ko = k_out + static_cast<size_t>(t) * D + h_off;
      ko[lane]      = __float2half_rn(v0 * cx - v1 * sx);
      ko[lane + 18] = __float2half_rn(v1 * cx + v0 * sx);
      ko[lane + 36] = __float2half_rn(v2 * cy - v3 * sy);
      ko[lane + 54] = __float2half_rn(v3 * cy + v2 * sy);
    }
  }

  // V: Weightless RMSNorm (NO RoPE)
  {
    const float* vp = row + 2 * D + h_off;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
      v0 = vp[lane];
      v1 = vp[lane + 18];
      v2 = vp[lane + 36];
      v3 = vp[lane + 54];
    }
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);
    const float inv = rsqrtf(sq * (1.0f / 72.0f) + eps);
    if (active) {
      __half* vo = v_out + static_cast<size_t>(t) * D + h_off;
      vo[lane]      = __float2half_rn(v0 * inv);
      vo[lane + 18] = __float2half_rn(v1 * inv);
      vo[lane + 36] = __float2half_rn(v2 * inv);
      vo[lane + 54] = __float2half_rn(v3 * inv);
    }
  }
}

// Generic Gemma 4 Vision Q/K/V RMSNorm + 2D Axial RoPE fallback for any head_dim % 4 == 0.
__global__ void k_gemma4_vision_qkv_norm_rope_generic_f16(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int t0, int m, int n_head, int head_dim, float eps) {
  const int r = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (r >= m || h >= n_head || lane >= 32) return;

  const int D = n_head * head_dim;
  const int h_off = h * head_dim;
  const int t = t0 + r;
  const int spatial_dim = head_dim / 2;
  const int qtr = spatial_dim / 2;
  const float* row = qkv + static_cast<size_t>(r) * (3 * D);
  const float* rc = rope_cos + static_cast<size_t>(t) * head_dim;
  const float* rs = rope_sin + static_cast<size_t>(t) * head_dim;

  auto run_qk = [&](const float* src, const float* nw, __half* dst) {
    float sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      const float v = src[d];
      sq += v * v;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);
    const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
    for (int k = lane; k < qtr; k += 32) {
      const float x0 = src[k] * inv * nw[k];
      const float x1 = src[qtr + k] * inv * nw[qtr + k];
      dst[k]       = __float2half_rn(x0 * rc[k] - x1 * rs[k]);
      dst[qtr + k] = __float2half_rn(x1 * rc[k] + x0 * rs[k]);
      const float y0 = src[spatial_dim + k] * inv * nw[spatial_dim + k];
      const float y1 = src[spatial_dim + qtr + k] * inv * nw[spatial_dim + qtr + k];
      dst[spatial_dim + k]       = __float2half_rn(y0 * rc[spatial_dim + k] - y1 * rs[spatial_dim + k]);
      dst[spatial_dim + qtr + k] = __float2half_rn(y1 * rc[spatial_dim + k] + y0 * rs[spatial_dim + k]);
    }
  };
  run_qk(row + h_off, q_norm_w, q_out + static_cast<size_t>(t) * D + h_off);
  run_qk(row + D + h_off, k_norm_w, k_out + static_cast<size_t>(t) * D + h_off);

  const float* vp = row + 2 * D + h_off;
  float vsq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = vp[d];
    vsq += v * v;
  }
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) vsq += __shfl_xor_sync(0xFFFFFFFFu, vsq, s);
  const float vinv = rsqrtf(vsq / static_cast<float>(head_dim) + eps);
  __half* vo = v_out + static_cast<size_t>(t) * D + h_off;
  for (int d = lane; d < head_dim; d += 32) vo[d] = __float2half_rn(vp[d] * vinv);
}

// Native `sm_80..sm_121a` Tensor Core (`mma.m16n8k16`) Bidirectional FlashAttention for Gemma 4 Vision `head_dim = 72`.
// 4 warps (128 threads) = 64 Q tokens/CTA, `kBK = 32`, `11.26 KiB` union SMEM, cols 72..79 zero-padded for 5x16 MMA!
__global__ void __launch_bounds__(128, 4) k_vision_flash_attn_d72_tc_sm80(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ Out,
    const AttnTile* __restrict__ tiles,
    int n_tiles,
    int n_head,
    float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kBQ = 64;
  constexpr int kBK = 32;
  constexpr int kDim = 72;
  constexpr int kStride = 88;  // 80 active (72 + 8 zero pad) + 8 bank-conflict pad = 176 B (16B aligned!)
  union VisionAttnSmem72 {
    __half q[kBQ][kStride];
    struct {
      __half k[kBK][kStride];
      __half v[kBK][kStride];
    } kv;
  };
  __shared__ __align__(16) VisionAttnSmem72 sm;

  const int tile_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles || h >= n_head) return;

  const AttnTile tl = tiles[tile_idx];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int D = n_head * kDim;
  const int h_off = h * kDim;

  // 1) Load 64 x 72 Q (+ zero-pad cols 72..79): 64 * 10 = 640 uint4 (5 uint4/thread).
  for (int e = tid; e < kBQ * 10; e += 128) {
    const int qr = e / 10;
    const int c8 = e - qr * 10;
    const int q_idx = tl.q_start + qr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (q_idx < tl.seg_end && c8 < 9) {
      v = __ldg(reinterpret_cast<const uint4*>(Q + static_cast<size_t>(q_idx) * D + h_off + c8 * 8));
    }
    *reinterpret_cast<uint4*>(&sm.q[qr][c8 * 8]) = v;
  }
  __syncthreads();

  uint32_t q_frag[5][4];
  const int q_ld_r = warp * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
  const int q_ld_c = ((lane >> 4) & 1) * 8;
#pragma unroll
  for (int d16 = 0; d16 < 5; ++d16) {
    vx::gpu::ldmatrix_m8n8_x4_b16(q_frag[d16], &sm.q[q_ld_r][d16 * 16 + q_ld_c]);
  }
  __syncthreads();

  float m_i[2] = {-1e30f, -1e30f};
  float l_i[2] = {0.0f, 0.0f};
  float o_acc[9][4] = {};

  const int k_ld_r = lane & 7;
  const int k_ld_c = ((lane >> 3) & 1) * 8;
  const int v_ld_r = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int v_ld_c = ((lane >> 4) & 1) * 8;

  for (int k_base = tl.seg_start; k_base < tl.seg_end; k_base += kBK) {
    const int k_cnt = min(kBK, tl.seg_end - k_base);
    for (int e = tid; e < kBK * 10; e += 128) {
      const int kk = e / 10;
      const int c8 = e - kk * 10;
      uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
      uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
      if (kk < k_cnt && c8 < 9) {
        const size_t g_off = static_cast<size_t>(k_base + kk) * D + h_off + c8 * 8;
        kv_k = __ldg(reinterpret_cast<const uint4*>(K + g_off));
        kv_v = __ldg(reinterpret_cast<const uint4*>(V + g_off));
      }
      *reinterpret_cast<uint4*>(&sm.kv.k[kk][c8 * 8]) = kv_k;
      *reinterpret_cast<uint4*>(&sm.kv.v[kk][c8 * 8]) = kv_v;
    }
    __syncthreads();

    float s_acc[4][4] = {};
#pragma unroll
    for (int kn = 0; kn < 4; ++kn) {
#pragma unroll
      for (int d16 = 0; d16 < 5; ++d16) {
        uint32_t kf[2];
        vx::gpu::ldmatrix_m8n8_x2_b16(kf, &sm.kv.k[kn * 8 + k_ld_r][d16 * 16 + k_ld_c]);
        vx::gpu::mma_m16n8k16_f32_f16(
            s_acc[kn][0], s_acc[kn][1], s_acc[kn][2], s_acc[kn][3],
            q_frag[d16][0], q_frag[d16][1], q_frag[d16][2], q_frag[d16][3],
            kf[0], kf[1]);
      }
    }

    float rmax[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int kn = 0; kn < 4; ++kn) {
      const int kc0 = kn * 8 + 2 * t4;
      const int kc1 = kc0 + 1;
      s_acc[kn][0] = (kc0 < k_cnt) ? (s_acc[kn][0] * scale) : -1e30f;
      s_acc[kn][1] = (kc1 < k_cnt) ? (s_acc[kn][1] * scale) : -1e30f;
      s_acc[kn][2] = (kc0 < k_cnt) ? (s_acc[kn][2] * scale) : -1e30f;
      s_acc[kn][3] = (kc1 < k_cnt) ? (s_acc[kn][3] * scale) : -1e30f;
      rmax[0] = fmaxf(rmax[0], fmaxf(s_acc[kn][0], s_acc[kn][1]));
      rmax[1] = fmaxf(rmax[1], fmaxf(s_acc[kn][2], s_acc[kn][3]));
    }
    rmax[0] = fmaxf(rmax[0], __shfl_xor_sync(0xFFFFFFFFu, rmax[0], 1));
    rmax[0] = fmaxf(rmax[0], __shfl_xor_sync(0xFFFFFFFFu, rmax[0], 2));
    rmax[1] = fmaxf(rmax[1], __shfl_xor_sync(0xFFFFFFFFu, rmax[1], 1));
    rmax[1] = fmaxf(rmax[1], __shfl_xor_sync(0xFFFFFFFFu, rmax[1], 2));

    const float m_new0 = fmaxf(m_i[0], rmax[0]);
    const float m_new1 = fmaxf(m_i[1], rmax[1]);
    const float alpha0 = (m_i[0] > -1e20f) ? __expf(m_i[0] - m_new0) : 0.0f;
    const float alpha1 = (m_i[1] > -1e20f) ? __expf(m_i[1] - m_new1) : 0.0f;
    m_i[0] = m_new0;
    m_i[1] = m_new1;
    l_i[0] *= alpha0;
    l_i[1] *= alpha1;
#pragma unroll
    for (int dn = 0; dn < 9; ++dn) {
      o_acc[dn][0] *= alpha0;
      o_acc[dn][1] *= alpha0;
      o_acc[dn][2] *= alpha1;
      o_acc[dn][3] *= alpha1;
    }

    uint32_t p_frag[2][4];
    float l_add0 = 0.0f, l_add1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kn0 = ks * 2;
      const int kn1 = ks * 2 + 1;
      const float p00 = (kn0 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn0][0] - m_new0) : 0.0f;
      const float p01 = (kn0 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn0][1] - m_new0) : 0.0f;
      const float p02 = (kn0 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn0][2] - m_new1) : 0.0f;
      const float p03 = (kn0 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn0][3] - m_new1) : 0.0f;
      const float p10 = (kn1 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn1][0] - m_new0) : 0.0f;
      const float p11 = (kn1 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn1][1] - m_new0) : 0.0f;
      const float p12 = (kn1 * 8 + 2 * t4 < k_cnt) ? __expf(s_acc[kn1][2] - m_new1) : 0.0f;
      const float p13 = (kn1 * 8 + 2 * t4 + 1 < k_cnt) ? __expf(s_acc[kn1][3] - m_new1) : 0.0f;
      l_add0 += p00 + p01 + p10 + p11;
      l_add1 += p02 + p03 + p12 + p13;
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 1);
    l_add0 += __shfl_xor_sync(0xFFFFFFFFu, l_add0, 2);
    l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 1);
    l_add1 += __shfl_xor_sync(0xFFFFFFFFu, l_add1, 2);
    l_i[0] += l_add0;
    l_i[1] += l_add1;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t vf[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vf, &sm.kv.v[k_off + v_ld_r][dp * 16 + v_ld_c]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dp * 2][0], o_acc[dp * 2][1], o_acc[dp * 2][2], o_acc[dp * 2][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            vf[0], vf[1]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[dp * 2 + 1][0], o_acc[dp * 2 + 1][1], o_acc[dp * 2 + 1][2], o_acc[dp * 2 + 1][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            vf[2], vf[3]);
      }
      // Final 8 columns [64..71]: only first half of the 5th 16-col tile is needed!
      {
        uint32_t vf[4];
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vf, &sm.kv.v[k_off + v_ld_r][64 + v_ld_c]);
        vx::gpu::mma_m16n8k16_f32_f16(
            o_acc[8][0], o_acc[8][1], o_acc[8][2], o_acc[8][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            vf[0], vf[1]);
      }
    }
    __syncthreads();
  }

  const int q0 = tl.q_start + warp * 16 + g;
  const int q1 = q0 + 8;
  const float inv_l0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
  const float inv_l1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
  if (q0 < tl.seg_end) {
    float* op0 = Out + static_cast<size_t>(q0) * D + h_off;
#pragma unroll
    for (int dn = 0; dn < 9; ++dn) {
      op0[dn * 8 + 2 * t4]     = o_acc[dn][0] * inv_l0;
      op0[dn * 8 + 2 * t4 + 1] = o_acc[dn][1] * inv_l0;
    }
  }
  if (q1 < tl.seg_end) {
    float* op1 = Out + static_cast<size_t>(q1) * D + h_off;
#pragma unroll
    for (int dn = 0; dn < 9; ++dn) {
      op1[dn * 8 + 2 * t4]     = o_acc[dn][2] * inv_l1;
      op1[dn * 8 + 2 * t4 + 1] = o_acc[dn][3] * inv_l1;
    }
  }
#else
  (void)Q; (void)K; (void)V; (void)Out; (void)tiles; (void)n_tiles; (void)n_head; (void)scale;
#endif
}

// Warp-parallel fallback Bidirectional FlashAttention for `head_dim = 72` (sm_70 / BXD_VISION_NO_TC_ATTN=1).
__global__ void __launch_bounds__(256, 3) k_vision_flash_attn_d72_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    float* __restrict__ Out,
    const AttnTile* __restrict__ tiles,
    int n_tiles,
    int n_head,
    float scale) {
  constexpr int kBK = 32;
  constexpr int kStride = 76;
  __shared__ alignas(16) __half sm_k[kBK][kStride];
  __shared__ alignas(16) __half sm_v[kBK][kStride];

  const int tile_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  if (tile_idx >= n_tiles || h >= n_head) return;

  const AttnTile tl = tiles[tile_idx];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D = n_head * 72;
  const int h_off = h * 72;
  const int q_idx = tl.q_start + warp;
  const bool q_valid = (q_idx < tl.seg_end);

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_valid) {
    const __half* qp = Q + static_cast<size_t>(q_idx) * D + h_off;
    q0 = __half2float(qp[lane]);
    q1 = __half2float(qp[lane + 32]);
    q2 = (lane < 8) ? __half2float(qp[lane + 64]) : 0.0f;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

  for (int k_base = tl.seg_start; k_base < tl.seg_end; k_base += kBK) {
    const int k_cnt = min(kBK, tl.seg_end - k_base);
    for (int e = tid; e < k_cnt * 36; e += 256) {
      const int kk = e / 36;
      const int d2 = (e - kk * 36) * 2;
      const size_t g_off = static_cast<size_t>(k_base + kk) * D + h_off + d2;
      *reinterpret_cast<__half2*>(&sm_k[kk][d2]) = *reinterpret_cast<const __half2*>(K + g_off);
      *reinterpret_cast<__half2*>(&sm_v[kk][d2]) = *reinterpret_cast<const __half2*>(V + g_off);
    }
    __syncthreads();

    if (q_valid) {
      for (int kk = 0; kk < k_cnt; ++kk) {
        float dot = q0 * __half2float(sm_k[kk][lane]) + q1 * __half2float(sm_k[kk][lane + 32]);
        if (lane < 8) dot += q2 * __half2float(sm_k[kk][lane + 64]);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        const float s = dot * scale;
        const float m_new = fmaxf(m_i, s);
        const float alpha = __expf(m_i - m_new);
        const float p = __expf(s - m_new);
        l_i = l_i * alpha + p;
        o0 = o0 * alpha + p * __half2float(sm_v[kk][lane]);
        o1 = o1 * alpha + p * __half2float(sm_v[kk][lane + 32]);
        if (lane < 8) o2 = o2 * alpha + p * __half2float(sm_v[kk][lane + 64]);
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* op = Out + static_cast<size_t>(q_idx) * D + h_off;
    op[lane] = o0 * inv_l;
    op[lane + 32] = o1 * inv_l;
    if (lane < 8) op[lane + 64] = o2 * inv_l;
  }
}

// Gemma 4 Vision MLP GeGLU (`gelu_pytorch_tanh`): out[r, d] = gelu_tanh(gate_up[r, d]) * gate_up[r, n_ff + d].
__global__ void k_vision_geglu_tanh_f32(const float* __restrict__ gate_up,
                                        float* __restrict__ out,
                                        int M, int n_ff) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= M || d >= n_ff) return;
  const float* row = gate_up + static_cast<size_t>(r) * (2 * n_ff);
  const float g = row[d];
  const float u = row[n_ff + d];
  constexpr float kSqrt2OverPi = 0.79788456080286535588f;
  const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
#else
  const float th = tanhf(inner);
#endif
  out[static_cast<size_t>(r) * n_ff + d] = (0.5f * g * (1.0f + th)) * u;
}

// Fused `Gemma4VisionPooler` (k x k spatial avg-pool * sqrt(D)) + optional `(h - std_bias) * std_scale` in FP32.
__global__ void k_gemma4_vision_pool_and_std_f32(const float* __restrict__ hidden,
                                                 const float* __restrict__ std_bias,
                                                 const float* __restrict__ std_scale,
                                                 float* __restrict__ out,
                                                 int grid_h, int grid_w, int pool_k, int D) {
  const int out_h = grid_h / pool_k;
  const int out_w = grid_w / pool_k;
  const int n_merged = out_h * out_w;
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= n_merged || d >= D) return;

  const int by = m / out_w;
  const int bx = m - by * out_w;
  const int y0 = by * pool_k;
  const int x0 = bx * pool_k;
  float sum = 0.0f;
  for (int dy = 0; dy < pool_k; ++dy) {
    const int y = y0 + dy;
    for (int dx = 0; dx < pool_k; ++dx) {
      const int x = x0 + dx;
      sum += hidden[static_cast<size_t>(y * grid_w + x) * D + d];
    }
  }
  const float inv_k2 = 1.0f / static_cast<float>(pool_k * pool_k);
  float val = (sum * inv_k2) * sqrtf(static_cast<float>(D));
  if (std_bias != nullptr && std_scale != nullptr) {
    val = (val - std_bias[d]) * std_scale[d];
  }
  out[static_cast<size_t>(m) * D + d] = val;
}

// Helper: prepare tensor bytes (pack VTQ -> VTQ-QP or NVFP4 -> NVFP4-SP, or raw copy for MXFP8/MXFP4/F16/F32).
std::vector<uint8_t> prepare_weight_host(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo& ti,
                                         bool& out_is_qp) {
  const uint8_t* raw = mf.tensor_data(ti);
  out_is_qp = false;
  if (vx::quant::vtq::is_vtq(static_cast<int>(ti.type))) {
    if (ti.shape.size() != 2) vx::fail("vision: expected 2D VTQ weight for '{}'", ti.name);
    const int K = static_cast<int>(ti.shape[0]);
    const int N = static_cast<int>(ti.shape[1]);
    if ((K % 128) != 0) vx::fail("vision: VTQ weight '{}' has K={} not divisible by 128", ti.name, K);
    const size_t src_rb = vx::quant::row_bytes(ti.type, K);
    std::vector<uint8_t> packed(ti.nbytes);
    // Vision encoder feeds rotated FP16 activations (`d_chunk_x_f16`, `d_xq == nullptr`) to WMMA/TC kernels;
    // keep canonical Quadpair packing unconditionally so weights and activations match on all SM architectures.
    axd::kern::vtq_gpu::pack_vtq_qp(ti.type, raw, N, src_rb, packed.data(), K / 128);
    out_is_qp = true;
    return packed;
  }
  std::vector<uint8_t> buf(ti.nbytes);
  std::memcpy(buf.data(), raw, ti.nbytes);
  return buf;
}

float load_scale2_opt(const vx::gguf::ModelFiles& mf, const std::string& name) {
  const auto* ti = mf.tensor(name + ".scale2");
  if (!ti || ti->n_elems == 0) return 1.0f;
  const uint8_t* raw = mf.tensor_data(*ti);
  if (!raw) return 1.0f;
  float v = 1.0f;
  vx::quant::dequant_row(ti->type, raw, 1, &v);
  return (std::isfinite(v) && v != 0.0f) ? v : 1.0f;
}

const vx::gguf::TensorInfo& require_tensor(const vx::gguf::ModelFiles& mf, const std::string& name) {
  const auto* t = mf.tensor(name);
  if (!t) vx::fail("vision mmproj: missing required tensor '{}'", name);
  return *t;
}

int kv_int_or(const vx::gguf::ModelFiles& mf, const std::string& key, int def_val) {
  const auto* v = mf.kv(key);
  return (v && v->is_int()) ? static_cast<int>(v->as_int()) : def_val;
}

float kv_float_or(const vx::gguf::ModelFiles& mf, const std::string& key, float def_val) {
  const auto* v = mf.kv(key);
  return v ? static_cast<float>(v->as_float()) : def_val;
}

}  // namespace

VisionOffloadMode parse_vision_offload_mode(std::string_view s) {
  if (s.empty() || s == "auto") return VisionOffloadMode::Auto;
  if (s == "vram" || s == "gpu" || s == "full") return VisionOffloadMode::Vram;
  if (s == "hybrid" || s == "split") return VisionOffloadMode::Hybrid;
  if (s == "stream" || s == "ram" || s == "cpu") return VisionOffloadMode::Stream;
  vx::fail("vision: unknown --vision-mode '{}' (expected auto, vram, hybrid, or stream)", s);
}

bool is_vision_mmproj_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  if (!arch || arch->type != vx::gguf::ValueType::STRING) return false;
  const std::string a = arch->as_string();
  return a == "muse_glimmer_vision" || a == "gemma4_vision";
}

struct VisionEncoder::Impl {
  VisionSpec spec;
  VisionEncoderConfig cfg;
  VisionPlacementSummary placement;

  cudaStream_t compute_stream = nullptr;
  cudaStream_t dma_stream = nullptr;
  cudaEvent_t ev_dma_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_dma_consumed[2] = {nullptr, nullptr};

  // Fixed small VRAM weights (always GPU-resident)
  __half* d_patch_embd = nullptr;  // Muse: [1536, 1176] F16 | Gemma4: [1152, 768] F16
  __half* d_pos_embd = nullptr;    // Muse: [1024, 1536] F16 | Gemma4: [2 * 10240, 1152] F16
  float* d_ln_pre_w = nullptr;     // Muse only
  float* d_ln_pre_b = nullptr;     // Muse only
  float* d_ln_post_w = nullptr;    // Muse only
  float* d_ln_post_b = nullptr;    // Muse only
  float* d_std_bias = nullptr;     // Gemma 4 only (`[n_embd]`)
  float* d_std_scale = nullptr;    // Gemma 4 only (`[n_embd]`)

  // Multimodal adapter & projection (pinned in VRAM)
  struct MatWeight {
    uint32_t type = 0;
    size_t rb = 0;
    int N = 0;
    int K = 0;
    bool is_qp = false;
    float scale2 = 1.0f;
    uint8_t* d_ptr = nullptr;
  };
  MatWeight w_adapter_fc1;         // Muse only
  MatWeight w_adapter_fc2;         // Muse only
  MatWeight w_projection;          // Muse `mm.projection.weight` | Gemma 4 `mm.projection.weight` (`embed_vision`)

  // Per-layer tiny norms + biases (packed into one small VRAM slab)
  float* d_all_layer_vecs = nullptr;
  struct LayerVecs {
    // Muse-Glimmer LayerNorm + biases:
    float* norm1_w = nullptr;
    float* norm1_b = nullptr;
    float* norm2_w = nullptr;
    float* norm2_b = nullptr;
    float* b_qkv = nullptr;
    float* b_out = nullptr;
    float* b_up = nullptr;
    float* b_down = nullptr;
    // Gemma 4 4x RMSNorm + Q/K head RMSNorm:
    float* post_attn_norm_w = nullptr;
    float* post_ffn_norm_w = nullptr;
    float* q_norm_w = nullptr;
    float* k_norm_w = nullptr;
  };
  std::vector<LayerVecs> layer_vecs;

  // Per-layer matrix slab layout (4 matrices packed at 256B alignment inside one contiguous slab)
  struct LayerMatLayout {
    uint32_t qkv_type = 0, out_type = 0, up_type = 0, down_type = 0;
    size_t qkv_rb = 0, out_rb = 0, up_rb = 0, down_rb = 0;
    size_t qkv_off = 0, out_off = 0, up_off = 0, down_off = 0;
    bool qkv_qp = false, out_qp = false, up_qp = false, down_qp = false;
    float qkv_scale2 = 1.0f, out_scale2 = 1.0f, up_scale2 = 1.0f, down_scale2 = 1.0f;
    size_t slab_bytes = 0;
  };
  std::vector<LayerMatLayout> layer_layouts;
  size_t max_layer_slab_bytes = 0;

  // Tier-1: VRAM-resident encoder layer slabs [0 .. vram_layers - 1]
  uint8_t* d_vram_layer_pool = nullptr;
  std::vector<uint8_t*> d_layer_slab;  // non-null if layer l is VRAM-resident

  // Tier-2: Host-RAM-streamed encoder layer slabs [vram_layers .. n_layer - 1]
  std::vector<uint8_t*> h_pinned_layer_slab;  // cudaHostAlloc pinned if available
  std::vector<bool> h_slab_is_pinned;
  uint8_t* h_bounce_slab[2] = {nullptr, nullptr};  // fallback bounce buffer if cudaHostAlloc fails
  uint8_t* d_pingpong_slab[2] = {nullptr, nullptr};

  // Reusable FP16 weight unpack scratch (for VTQ -> cuBLAS HMMA)
  void* d_w_unpack_scratch = nullptr;
  size_t w_unpack_bytes = 0;

  // Chunked linear scratch (sized for up to chunk_cap tokens)
  int chunk_cap = 1024;
  __half* d_chunk_x_f16 = nullptr;     // [chunk_cap, max_k_chunk]
  float* d_chunk_y_f32 = nullptr;      // [chunk_cap, max_k_chunk]
  float* d_chunk_geglu_f32 = nullptr;  // [chunk_cap, n_ff] (Gemma 4 GeGLU intermediate)

  Impl(const vx::gguf::ModelFiles& mf, const VisionEncoderConfig& config) : cfg(config) {
    try {
      init(mf);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const vx::gguf::ModelFiles& mf) {
    if (!is_vision_mmproj_gguf(mf)) {
      vx::fail("VisionEncoder: GGUF is not a supported vision mmproj (expected general.architecture='muse_glimmer_vision' or 'gemma4_vision')");
    }
    VXD_VIS_CK(cudaSetDevice(cfg.device));

    spec.arch = mf.kv("general.architecture")->as_string();
    spec.vision_arch = (spec.arch == "gemma4_vision") ? VisionArch::Gemma4 : VisionArch::MuseGlimmer;
    const bool is_gemma4 = (spec.vision_arch == VisionArch::Gemma4);
    spec.name = mf.kv("general.name") ? mf.kv("general.name")->as_string() : spec.arch;
    const std::string& p = spec.arch;
    if (is_gemma4) {
      spec.n_layer = kv_int_or(mf, p + ".block_count", 27);
      spec.n_embd = kv_int_or(mf, p + ".embedding_length", 1152);
      spec.n_ff = kv_int_or(mf, p + ".feed_forward_length", 4304);
      spec.n_head = kv_int_or(mf, p + ".attention.head_count", 16);
      spec.head_dim = kv_int_or(mf, p + ".attention.head_dim", spec.n_embd / std::max(1, spec.n_head));
      spec.patch_size = kv_int_or(mf, p + ".patch_size", 16);
      spec.patch_temporal = 1;
      spec.merge_size = kv_int_or(mf, p + ".pooling_kernel_size", 3);
      spec.position_embedding_size = kv_int_or(mf, p + ".position_embedding_size", 10240);
      spec.standardize = (kv_int_or(mf, p + ".standardize", 1) != 0);
      spec.layer_norm_eps = kv_float_or(mf, p + ".rms_norm_eps", 1e-6f);
      spec.rope_theta = kv_float_or(mf, p + ".rope.freq_base", 100.0f);
      spec.out_hidden_size = spec.n_embd;
      spec.projector_hidden_size = spec.n_embd;
      spec.text_hidden_size = kv_int_or(mf, p + ".text_hidden_size", 5376);
      spec.text_rms_norm_eps = spec.layer_norm_eps;
      spec.image_token_id = kv_int_or(mf, p + ".image_token_id", 258880);
      spec.image_start_token_id = kv_int_or(mf, p + ".image_start_token_id", 255999);
      spec.image_end_token_id = kv_int_or(mf, p + ".image_end_token_id", 258882);
      spec.max_image_tokens = kv_int_or(mf, p + ".default_output_length", 280);
      if (cfg.max_soft_tokens > 0) spec.max_image_tokens = cfg.max_soft_tokens;
      if (cfg.max_soft_tokens_cap > 0 && spec.max_image_tokens > cfg.max_soft_tokens_cap) {
        std::fprintf(stderr,
                     "[VISION] Clamping Gemma 4 max_soft_tokens %d -> %d to fit single prefill chunk (max_batch=%d, preserves bidirectional intra-image attention)\n",
                     spec.max_image_tokens, cfg.max_soft_tokens_cap, cfg.max_soft_tokens_cap);
        spec.max_image_tokens = cfg.max_soft_tokens_cap;
      }
      spec.layer_is_full.assign(static_cast<size_t>(spec.n_layer), 1);
    } else {
      spec.n_layer = kv_int_or(mf, p + ".block_count", 50);
      spec.n_embd = kv_int_or(mf, p + ".embedding_length", 1536);
      spec.n_ff = kv_int_or(mf, p + ".feed_forward_length", 8960);
      spec.n_head = kv_int_or(mf, p + ".attention.head_count", 16);
      spec.head_dim = spec.n_embd / std::max(1, spec.n_head);
      spec.patch_size = kv_int_or(mf, p + ".patch_size", 14);
      spec.patch_temporal = kv_int_or(mf, p + ".patch_temporal", 2);
      spec.merge_size = kv_int_or(mf, p + ".merge_size", 2);
      spec.pos_emb_height = kv_int_or(mf, p + ".pos_emb_height", 32);
      spec.pos_emb_width = kv_int_or(mf, p + ".pos_emb_width", 32);
      spec.layer_norm_eps = kv_float_or(mf, p + ".layer_norm_eps", 1e-5f);
      spec.rope_theta = kv_float_or(mf, p + ".rope.freq_base", 10000.0f);
      spec.out_hidden_size = kv_int_or(mf, p + ".out_hidden_size", spec.n_embd * spec.merge_size * spec.merge_size);
      spec.projector_hidden_size = kv_int_or(mf, p + ".projector_hidden_size", 4096);
      spec.text_hidden_size = kv_int_or(mf, p + ".text_hidden_size", 6656);
      spec.text_rms_norm_eps = kv_float_or(mf, p + ".text_rms_norm_eps", 1e-5f);
      spec.image_token_id = kv_int_or(mf, p + ".image_token_id", 200092);
      spec.image_start_token_id = kv_int_or(mf, p + ".image_start_token_id", 200080);
      spec.image_end_token_id = kv_int_or(mf, p + ".image_end_token_id", 200081);
      spec.max_image_tokens = kv_int_or(mf, p + ".max_image_tokens", 4096);
      if (cfg.max_soft_tokens > 0) spec.max_image_tokens = cfg.max_soft_tokens;

      spec.layer_is_full.assign(static_cast<size_t>(spec.n_layer), 0);
      if (const auto* lf = mf.kv(p + ".layer_is_full"); lf && lf->type == vx::gguf::ValueType::ARRAY &&
          lf->ints.size() == static_cast<size_t>(spec.n_layer)) {
        for (int l = 0; l < spec.n_layer; ++l) {
          spec.layer_is_full[static_cast<size_t>(l)] = (lf->ints[static_cast<size_t>(l)] != 0) ? 1 : 0;
        }
      } else {
        for (int l = 0; l < spec.n_layer; ++l) {
          spec.layer_is_full[static_cast<size_t>(l)] = ((l + 1) % 4 == 0 || l == spec.n_layer - 1) ? 1 : 0;
        }
      }
    }

    VXD_VIS_CK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    VXD_VIS_CK(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
      VXD_VIS_CK(cudaEventCreateWithFlags(&ev_dma_ready[i], cudaEventDisableTiming));
      VXD_VIS_CK(cudaEventCreateWithFlags(&ev_dma_consumed[i], cudaEventDisableTiming));
    }

    size_t free_b0 = 0, total_b0 = 0;
    VXD_VIS_CK(cudaMemGetInfo(&free_b0, &total_b0));
    placement.vram_free_before = free_b0;
    placement.total_layers = spec.n_layer;

    // 1. Upload fixed small tensors: patch_embd, pos_embd, ln_pre, ln_post, adapter, projection.
    auto upload_f16 = [&](const std::string& tname) -> __half* {
      const auto& ti = require_tensor(mf, tname);
      __half* ptr = nullptr;
      VXD_VIS_CK(cudaMalloc(&ptr, ti.nbytes));
      VXD_VIS_CK(cudaMemcpy(ptr, mf.tensor_data(ti), ti.nbytes, cudaMemcpyHostToDevice));
      placement.total_weight_bytes += ti.nbytes;
      placement.vram_weight_bytes += ti.nbytes;
      return ptr;
    };
    auto upload_f32 = [&](const std::string& tname) -> float* {
      const auto& ti = require_tensor(mf, tname);
      float* ptr = nullptr;
      VXD_VIS_CK(cudaMalloc(&ptr, ti.nbytes));
      VXD_VIS_CK(cudaMemcpy(ptr, mf.tensor_data(ti), ti.nbytes, cudaMemcpyHostToDevice));
      placement.total_weight_bytes += ti.nbytes;
      placement.vram_weight_bytes += ti.nbytes;
      return ptr;
    };
    auto upload_mat = [&](const std::string& tname, MatWeight& out) {
      const auto& ti = require_tensor(mf, tname);
      out.type = ti.type;
      out.K = static_cast<int>(ti.shape[0]);
      out.N = static_cast<int>(ti.shape[1]);
      out.rb = vx::quant::row_bytes(ti.type, out.K);
      out.scale2 = load_scale2_opt(mf, tname);
      auto host_buf = prepare_weight_host(mf, ti, out.is_qp);
      VXD_VIS_CK(cudaMalloc(&out.d_ptr, host_buf.size() + 64));
      VXD_VIS_CK(cudaMemset(out.d_ptr + host_buf.size(), 0, 64));
      VXD_VIS_CK(cudaMemcpy(out.d_ptr, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice));
      placement.total_weight_bytes += host_buf.size();
      placement.vram_weight_bytes += host_buf.size();
    };

    d_patch_embd = upload_f16("v.patch_embd.weight");
    d_pos_embd = upload_f16("v.position_embd.weight");
    if (is_gemma4) {
      if (spec.standardize) {
        d_std_bias = upload_f32("v.std_bias");
        d_std_scale = upload_f32("v.std_scale");
      }
      upload_mat("mm.projection.weight", w_projection);
    } else {
      d_ln_pre_w = upload_f32("v.ln_pre.weight");
      d_ln_pre_b = upload_f32("v.ln_pre.bias");
      d_ln_post_w = upload_f32("v.ln_post.weight");
      d_ln_post_b = upload_f32("v.ln_post.bias");
      upload_mat("mm.adapter.fc1.weight", w_adapter_fc1);
      upload_mat("mm.adapter.fc2.weight", w_adapter_fc2);
      upload_mat("mm.projection.weight", w_projection);
    }

    // 2. Upload all layers' F32 norms + biases in one tiny contiguous VRAM allocation.
    const size_t vecs_per_layer =
        is_gemma4 ? static_cast<size_t>(4 * spec.n_embd + 2 * spec.head_dim)
                  : static_cast<size_t>(4 * spec.n_embd + 3 * spec.n_embd + spec.n_embd + spec.n_ff + spec.n_embd);
    const size_t total_vec_floats = static_cast<size_t>(spec.n_layer) * vecs_per_layer;
    std::vector<float> h_all_vecs(total_vec_floats);
    VXD_VIS_CK(cudaMalloc(&d_all_layer_vecs, total_vec_floats * sizeof(float)));
    layer_vecs.resize(static_cast<size_t>(spec.n_layer));
    for (int l = 0; l < spec.n_layer; ++l) {
      size_t off = static_cast<size_t>(l) * vecs_per_layer;
      auto copy_vec = [&](const std::string& name, int expected) -> float* {
        const auto& ti = require_tensor(mf, name);
        if (static_cast<int>(ti.n_elems) != expected) {
          vx::fail("vision: tensor '{}' elems={} != expected {}", name, ti.n_elems, expected);
        }
        std::memcpy(h_all_vecs.data() + off, mf.tensor_data(ti), static_cast<size_t>(expected) * sizeof(float));
        float* dptr = d_all_layer_vecs + off;
        off += static_cast<size_t>(expected);
        return dptr;
      };
      const std::string lp = std::format("v.blk.{}", l);
      auto& lv = layer_vecs[static_cast<size_t>(l)];
      if (is_gemma4) {
        lv.norm1_w = copy_vec(lp + ".input_norm.weight", spec.n_embd);
        lv.post_attn_norm_w = copy_vec(lp + ".post_attn_norm.weight", spec.n_embd);
        lv.norm2_w = copy_vec(lp + ".pre_ffn_norm.weight", spec.n_embd);
        lv.post_ffn_norm_w = copy_vec(lp + ".post_ffn_norm.weight", spec.n_embd);
        lv.q_norm_w = copy_vec(lp + ".attn_q_norm.weight", spec.head_dim);
        lv.k_norm_w = copy_vec(lp + ".attn_k_norm.weight", spec.head_dim);
      } else {
        lv.norm1_w = copy_vec(lp + ".norm1.weight", spec.n_embd);
        lv.norm1_b = copy_vec(lp + ".norm1.bias", spec.n_embd);
        lv.norm2_w = copy_vec(lp + ".norm2.weight", spec.n_embd);
        lv.norm2_b = copy_vec(lp + ".norm2.bias", spec.n_embd);
        lv.b_qkv = copy_vec(lp + ".attn_qkv.bias", 3 * spec.n_embd);
        lv.b_out = copy_vec(lp + ".attn_out.bias", spec.n_embd);
        lv.b_up = copy_vec(lp + ".ffn_up.bias", spec.n_ff);
        lv.b_down = copy_vec(lp + ".ffn_down.bias", spec.n_embd);
      }
    }
    VXD_VIS_CK(cudaMemcpy(d_all_layer_vecs, h_all_vecs.data(), total_vec_floats * sizeof(float), cudaMemcpyHostToDevice));
    placement.total_weight_bytes += total_vec_floats * sizeof(float);
    placement.vram_weight_bytes += total_vec_floats * sizeof(float);

    // 3. Measure per-layer matrix slab sizes across all encoder layers.
    const auto needs_unpack = [](uint32_t t) {
      return vx::quant::vtq::is_vtq(static_cast<int>(t)) ||
             vx::quant::nvfp4::is_nvfp4(static_cast<int>(t)) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP4) ||
             t == static_cast<uint32_t>(vx::GgmlType::MXFP8);
    };
    bool any_vtq = (!is_gemma4 && (needs_unpack(w_adapter_fc1.type) || needs_unpack(w_adapter_fc2.type))) ||
                   needs_unpack(w_projection.type);
    layer_layouts.resize(static_cast<size_t>(spec.n_layer));
    uint64_t all_layers_bytes = 0;
    const std::string up_suffix = is_gemma4 ? ".ffn_gate_up.weight" : ".ffn_up.weight";
    for (int l = 0; l < spec.n_layer; ++l) {
      const std::string lp = std::format("v.blk.{}", l);
      const auto& tqkv = require_tensor(mf, lp + ".attn_qkv.weight");
      const auto& tout = require_tensor(mf, lp + ".attn_out.weight");
      const auto& tup = require_tensor(mf, lp + up_suffix);
      const auto& tdn = require_tensor(mf, lp + ".ffn_down.weight");
      if (l == 0) spec.layer_weight_type = tqkv.type;
      if (needs_unpack(tqkv.type) || needs_unpack(tout.type) || needs_unpack(tup.type) || needs_unpack(tdn.type)) {
        any_vtq = true;
      }

      auto& ly = layer_layouts[static_cast<size_t>(l)];
      ly.qkv_type = tqkv.type; ly.qkv_rb = vx::quant::row_bytes(tqkv.type, spec.n_embd); ly.qkv_scale2 = load_scale2_opt(mf, lp + ".attn_qkv.weight");
      ly.out_type = tout.type; ly.out_rb = vx::quant::row_bytes(tout.type, spec.n_embd); ly.out_scale2 = load_scale2_opt(mf, lp + ".attn_out.weight");
      ly.up_type = tup.type;   ly.up_rb = vx::quant::row_bytes(tup.type, spec.n_embd);   ly.up_scale2 = load_scale2_opt(mf, lp + up_suffix);
      ly.down_type = tdn.type; ly.down_rb = vx::quant::row_bytes(tdn.type, spec.n_ff);   ly.down_scale2 = load_scale2_opt(mf, lp + ".ffn_down.weight");

      size_t off = 0;
      ly.qkv_off = off;  off = align256(off + tqkv.nbytes);
      ly.out_off = off;  off = align256(off + tout.nbytes);
      ly.up_off = off;   off = align256(off + tup.nbytes);
      ly.down_off = off; off = align256(off + tdn.nbytes);
      ly.slab_bytes = off;
      max_layer_slab_bytes = std::max(max_layer_slab_bytes, ly.slab_bytes);
      all_layers_bytes += ly.slab_bytes;
    }
    placement.total_weight_bytes += all_layers_bytes;

    // 4. Auto-Tier VRAM vs Hybrid vs Pinned-RAM Placement Decision!
    //    Check exact remaining physical free VRAM right now (clamped to NVML on Windows WDDM
    //    minus safety margin) so lower-bpw text models (or 24-32GB GPUs / no-drafter runs)
    //    automatically pin 100% of vision layers in GPU VRAM, while tight 16GB Full-VRAM+DFlash runs gracefully
    //    split or stream from pinned Host RAM with ZERO eviction of Text / KV / DFlash!
    size_t free_now_rt = 0, total_now = 0;
    VXD_VIS_CK(cudaMemGetInfo(&free_now_rt, &total_now));
    uint64_t free_now = static_cast<uint64_t>(free_now_rt);
    {
      vx::probe::Result pr;
      vx::probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      po.devices = {cfg.device};
      vx::probe::probe_gpus(pr, po);
      for (const auto& g : pr.gpus) {
        if (g.index == cfg.device) {
          if (g.vram_free > 0 && g.vram_free < free_now) free_now = g.vram_free;
          const uint64_t wddm_guard =
              (cfg.vram_margin_bytes > 0)
                  ? cfg.vram_margin_bytes
                  : ((g.driver_model == "WDDM") ? (384ull * 1024 * 1024) : 0ull);
          free_now = (free_now > wddm_guard) ? (free_now - wddm_guard) : 0ull;
          break;
        }
      }
    }

    const size_t min_unpack_b = any_vtq ? (28ull * 1024 * 1024) : 0ull;
    const size_t opt_unpack_b = any_vtq ? (56ull * 1024 * 1024) : 0ull;

    // Dynamic per-image activation + cuBLAS workspace safety reserve derived from spec.max_image_tokens.
    const size_t max_k_chunk = static_cast<size_t>(std::max({
        3 * spec.n_embd,
        is_gemma4 ? (2 * spec.n_ff) : spec.n_ff,
        spec.out_hidden_size,
        spec.text_hidden_size}));
    chunk_cap = (free_now > (768ull * 1024 * 1024))
                    ? 2048
                    : ((free_now > (320ull * 1024 * 1024))
                           ? 1024
                           : ((free_now > (192ull * 1024 * 1024)) ? 512 : 256));
    const size_t geglu_scratch_b = is_gemma4 ? (static_cast<size_t>(chunk_cap) * spec.n_ff * sizeof(float)) : 0ull;
    const size_t chunk_scratch_b =
        static_cast<size_t>(chunk_cap) * max_k_chunk * sizeof(__half) +
        static_cast<size_t>(chunk_cap) * max_k_chunk * sizeof(float) +
        geglu_scratch_b;
    const size_t max_patches = static_cast<size_t>(std::max(1, spec.max_image_tokens)) *
                               static_cast<size_t>(std::max(1, spec.merge_size) * std::max(1, spec.merge_size));
    const size_t peak_image_act_b =
        max_patches * static_cast<size_t>(spec.n_embd) * (2u * sizeof(float) + 3u * sizeof(__half)) +
        32ull * 1024 * 1024;
    const size_t desired_act_b = std::min<size_t>(peak_image_act_b, 384ull * 1024 * 1024);
    const size_t activation_reserve_b = (free_now > desired_act_b + (256ull * 1024 * 1024))
                                            ? desired_act_b
                                            : ((free_now > (384ull * 1024 * 1024)) ? (192ull * 1024 * 1024)
                                                                                    : (96ull * 1024 * 1024));

    const size_t overhead_min = min_unpack_b + chunk_scratch_b + activation_reserve_b;
    const uint64_t avail_for_layers = (free_now > overhead_min) ? (free_now - overhead_min) : 0ull;

    int vram_layers = 0;
    if (cfg.explicit_vram_layers >= 0) {
      vram_layers = std::clamp(cfg.explicit_vram_layers, 0, spec.n_layer);
    } else if (cfg.offload_mode == VisionOffloadMode::Vram) {
      if (avail_for_layers < all_layers_bytes) {
        vx::fail("VisionEncoder: --vision-mode vram requested ({:.1f} MiB layers) but only {:.1f} MiB safe VRAM available (free={:.1f} MiB)",
                 all_layers_bytes / 1048576.0, avail_for_layers / 1048576.0, free_now / 1048576.0);
      }
      vram_layers = spec.n_layer;
    } else if (cfg.offload_mode == VisionOffloadMode::Stream) {
      vram_layers = 0;
    } else {
      // Auto or Hybrid:
      if (avail_for_layers >= all_layers_bytes) {
        vram_layers = spec.n_layer;  // FULL-VRAM Resident!
      } else {
        const uint64_t pp_cost = 2ull * max_layer_slab_bytes;
        if (avail_for_layers > pp_cost) {
          uint64_t budget = avail_for_layers - pp_cost;
          for (int l = 0; l < spec.n_layer - 1; ++l) {
            if (budget >= layer_layouts[static_cast<size_t>(l)].slab_bytes) {
              budget -= layer_layouts[static_cast<size_t>(l)].slab_bytes;
              ++vram_layers;
            } else {
              break;
            }
          }
        } else {
          vram_layers = 0;
        }
      }
    }

    // Allocate reusable unpack scratch & chunk linear scratch
    const uint64_t remaining_after_layers =
        (free_now > (vram_layers == spec.n_layer ? all_layers_bytes : (static_cast<uint64_t>(vram_layers) * max_layer_slab_bytes + 2ull * max_layer_slab_bytes)))
            ? (free_now - (vram_layers == spec.n_layer ? all_layers_bytes : (static_cast<uint64_t>(vram_layers) * max_layer_slab_bytes + 2ull * max_layer_slab_bytes)))
            : 0ull;
    w_unpack_bytes = (any_vtq && remaining_after_layers > (opt_unpack_b + chunk_scratch_b + activation_reserve_b))
                         ? opt_unpack_b
                         : min_unpack_b;
    if (w_unpack_bytes > 0) {
      VXD_VIS_CK(cudaMalloc(&d_w_unpack_scratch, w_unpack_bytes));
    }
    VXD_VIS_CK(cudaMalloc(&d_chunk_x_f16, static_cast<size_t>(chunk_cap) * max_k_chunk * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&d_chunk_y_f32, static_cast<size_t>(chunk_cap) * max_k_chunk * sizeof(float)));
    if (is_gemma4) {
      VXD_VIS_CK(cudaMalloc(&d_chunk_geglu_f32, static_cast<size_t>(chunk_cap) * spec.n_ff * sizeof(float)));
    }
    placement.scratch_vram_bytes = w_unpack_bytes + chunk_scratch_b;

    // Allocate Tier-1 VRAM layer pool + Tier-2 Ping-Pong DMA slots
    d_layer_slab.assign(static_cast<size_t>(spec.n_layer), nullptr);
    h_pinned_layer_slab.assign(static_cast<size_t>(spec.n_layer), nullptr);
    h_slab_is_pinned.assign(static_cast<size_t>(spec.n_layer), false);

    uint64_t vram_pool_bytes = 0;
    for (int l = 0; l < vram_layers; ++l) vram_pool_bytes += layer_layouts[static_cast<size_t>(l)].slab_bytes;
    if (vram_pool_bytes > 0) {
      VXD_VIS_CK(cudaMalloc(&d_vram_layer_pool, vram_pool_bytes + 64));
      VXD_VIS_CK(cudaMemset(d_vram_layer_pool + vram_pool_bytes, 0, 64));
      uint64_t off = 0;
      for (int l = 0; l < vram_layers; ++l) {
        d_layer_slab[static_cast<size_t>(l)] = d_vram_layer_pool + off;
        off += layer_layouts[static_cast<size_t>(l)].slab_bytes;
      }
      placement.vram_weight_bytes += vram_pool_bytes;
    }

    const int ram_layers = spec.n_layer - vram_layers;
    if (ram_layers > 0) {
      for (int pp = 0; pp < 2; ++pp) {
        VXD_VIS_CK(cudaMalloc(&d_pingpong_slab[pp], max_layer_slab_bytes + 64));
        VXD_VIS_CK(cudaMemset(d_pingpong_slab[pp] + max_layer_slab_bytes, 0, 64));
      }
      placement.pingpong_vram_bytes = 2ull * max_layer_slab_bytes;
    }

    // Populate all 50 layer slabs (VRAM or Pinned Host RAM)
    std::vector<uint8_t> tmp_slab(max_layer_slab_bytes);
    bool need_bounce = false;
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& ly = layer_layouts[static_cast<size_t>(l)];
      const std::string lp = std::format("v.blk.{}", l);
      auto pack_into = [&](const std::string& tname, size_t off, bool& is_qp_out) {
        const auto& ti = require_tensor(mf, tname);
        auto buf = prepare_weight_host(mf, ti, is_qp_out);
        std::memcpy(tmp_slab.data() + off, buf.data(), buf.size());
      };
      pack_into(lp + ".attn_qkv.weight", ly.qkv_off, ly.qkv_qp);
      pack_into(lp + ".attn_out.weight", ly.out_off, ly.out_qp);
      pack_into(lp + up_suffix, ly.up_off, ly.up_qp);
      pack_into(lp + ".ffn_down.weight", ly.down_off, ly.down_qp);

      if (l < vram_layers) {
        VXD_VIS_CK(cudaMemcpy(d_layer_slab[static_cast<size_t>(l)], tmp_slab.data(), ly.slab_bytes, cudaMemcpyHostToDevice));
      } else {
        uint8_t* hptr = nullptr;
        if (cudaHostAlloc(reinterpret_cast<void**>(&hptr), ly.slab_bytes, cudaHostAllocDefault) == cudaSuccess) {
          std::memcpy(hptr, tmp_slab.data(), ly.slab_bytes);
          h_pinned_layer_slab[static_cast<size_t>(l)] = hptr;
          h_slab_is_pinned[static_cast<size_t>(l)] = true;
        } else {
          (void)cudaGetLastError();
          hptr = static_cast<uint8_t*>(std::malloc(ly.slab_bytes));
          if (!hptr) vx::fail("VisionEncoder: host OOM allocating {} bytes for layer {}", ly.slab_bytes, l);
          std::memcpy(hptr, tmp_slab.data(), ly.slab_bytes);
          h_pinned_layer_slab[static_cast<size_t>(l)] = hptr;
          h_slab_is_pinned[static_cast<size_t>(l)] = false;
          need_bounce = true;
        }
        placement.ram_weight_bytes += ly.slab_bytes;
      }
    }
    if (need_bounce) {
      for (int pp = 0; pp < 2; ++pp) {
        VXD_VIS_CK(cudaHostAlloc(reinterpret_cast<void**>(&h_bounce_slab[pp]), max_layer_slab_bytes, cudaHostAllocDefault));
      }
    }

    placement.vram_layers = vram_layers;
    placement.ram_stream_layers = ram_layers;
    if (vram_layers == spec.n_layer) {
      placement.effective_mode = VisionOffloadMode::Vram;
    } else if (vram_layers > 0) {
      placement.effective_mode = VisionOffloadMode::Hybrid;
    } else {
      placement.effective_mode = VisionOffloadMode::Stream;
    }
    size_t free_after = 0, total_after = 0;
    VXD_VIS_CK(cudaMemGetInfo(&free_after, &total_after));
    placement.vram_free_after = free_after;
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(cfg.device);
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (dma_stream) (void)cudaStreamSynchronize(dma_stream);
    auto dfree = [](auto*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    dfree(d_patch_embd);
    dfree(d_pos_embd);
    dfree(d_ln_pre_w);
    dfree(d_ln_pre_b);
    dfree(d_ln_post_w);
    dfree(d_ln_post_b);
    dfree(d_std_bias);
    dfree(d_std_scale);
    dfree(w_adapter_fc1.d_ptr);
    dfree(w_adapter_fc2.d_ptr);
    dfree(w_projection.d_ptr);
    dfree(d_all_layer_vecs);
    dfree(d_vram_layer_pool);
    dfree(d_pingpong_slab[0]);
    dfree(d_pingpong_slab[1]);
    dfree(d_w_unpack_scratch);
    dfree(d_chunk_x_f16);
    dfree(d_chunk_y_f32);
    dfree(d_chunk_geglu_f32);

    for (size_t l = 0; l < h_pinned_layer_slab.size(); ++l) {
      if (!h_pinned_layer_slab[l]) continue;
      if (h_slab_is_pinned[l]) (void)cudaFreeHost(h_pinned_layer_slab[l]);
      else std::free(h_pinned_layer_slab[l]);
      h_pinned_layer_slab[l] = nullptr;
    }
    for (int pp = 0; pp < 2; ++pp) {
      if (h_bounce_slab[pp]) { (void)cudaFreeHost(h_bounce_slab[pp]); h_bounce_slab[pp] = nullptr; }
      if (ev_dma_ready[pp]) { (void)cudaEventDestroy(ev_dma_ready[pp]); ev_dma_ready[pp] = nullptr; }
      if (ev_dma_consumed[pp]) { (void)cudaEventDestroy(ev_dma_consumed[pp]); ev_dma_consumed[pp] = nullptr; }
    }
    if (compute_stream) {
      axd::kern::gpu::release_volta_splitk_scratch(cfg.device, compute_stream);
      kern::gpu::release_fitq_sp_scratch(compute_stream);
      (void)cudaStreamDestroy(compute_stream);
      compute_stream = nullptr;
    }
    if (dma_stream) { (void)cudaStreamDestroy(dma_stream); dma_stream = nullptr; }
  }

  ~Impl() { cleanup(); }

  // Linear projection for a chunk of `m` rows (m <= chunk_cap): Y[m, N_out] = X[m, K] @ W[N_out, K]^T
  void run_linear_chunk(uint32_t type, const uint8_t* d_w, size_t rb, int N_out, int K, bool is_qp,
                        const float* d_x_f32, int m, float* d_y_f32, float scale2 = 1.0f) {
    if (m <= 0) return;
    if (vx::quant::vtq::is_vtq(static_cast<int>(type))) {
      axd::kern::gpu::launch_quantize_fitq_act(
          compute_stream, d_x_f32, K, m, K,
          nullptr, nullptr, nullptr, d_chunk_x_f16, /*vtq_r64=*/true, /*allow_adapair=*/false);
      axd::kern::gpu::launch_dense_linear_cuda(
          compute_stream, type, d_w, rb, N_out, K,
          d_x_f32, K, nullptr, nullptr, nullptr,
          m, d_y_f32, N_out,
          /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
          d_chunk_x_f16, /*force_wmma_fp16=*/false,
          d_w_unpack_scratch, w_unpack_bytes, /*fitq_sp=*/is_qp, /*allow_adapair=*/false, scale2);
      return;
    }
    if (type == static_cast<uint32_t>(vx::GgmlType::F16)) {
      const size_t n_el = static_cast<size_t>(m) * static_cast<size_t>(K);
      k_cast_f32_to_f16<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, compute_stream>>>(
          d_x_f32, d_chunk_x_f16, n_el);
      const __half* w_h = reinterpret_cast<const __half*>(d_w);
      const bool cb = axd::kern::gpu::dynamic_cublas().gemm_f16_tn_f32(
          compute_stream, N_out, m, K, scale2, w_h, K, d_chunk_x_f16, K, 0.0f, d_y_f32, N_out);
      if (!cb) {
        const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(m));
        k_f16_gemm_tn_f32_fallback<<<grid, 256, 0, compute_stream>>>(w_h, N_out, K, d_chunk_x_f16, m, d_y_f32, N_out, scale2);
      }
      return;
    }
    const bool is_nvfp4_or_mxfp = (type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) ||
                                  (type == static_cast<uint32_t>(vx::GgmlType::MXFP4)) ||
                                  (type == static_cast<uint32_t>(vx::GgmlType::MXFP8));
    if (is_nvfp4_or_mxfp) {
      const size_t n_el = static_cast<size_t>(m) * static_cast<size_t>(K);
      k_cast_f32_to_f16<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, compute_stream>>>(
          d_x_f32, d_chunk_x_f16, n_el);
      axd::kern::gpu::launch_dense_linear_cuda(
          compute_stream, type, d_w, rb, N_out, K, d_x_f32, K,
          nullptr, nullptr, nullptr, m, d_y_f32, N_out,
          /*accumulate=*/false, /*exact_fp32=*/false, /*allow_tc=*/true,
          d_chunk_x_f16, /*force_wmma_fp16=*/false,
          d_w_unpack_scratch, w_unpack_bytes, /*fitq_sp=*/is_qp, /*allow_adapair=*/false, scale2);
      return;
    }
    axd::kern::gpu::launch_dense_linear_cuda(
        compute_stream, type, d_w, rb, N_out, K, d_x_f32, K,
        nullptr, nullptr, nullptr, m, d_y_f32, N_out,
        false, false, /*allow_tc=*/true, nullptr, false, d_w_unpack_scratch, w_unpack_bytes, false, false, scale2);
  }

  std::vector<AttnTile> build_attn_tiles(const std::vector<int32_t>& cu_seqlens, int q_step = 8) const {
    std::vector<AttnTile> tiles;
    for (size_t s = 0; s + 1 < cu_seqlens.size(); ++s) {
      const int32_t a = cu_seqlens[s];
      const int32_t b = cu_seqlens[s + 1];
      for (int32_t q = a; q < b; q += q_step) {
        tiles.push_back(AttnTile{a, b, q});
      }
    }
    return tiles;
  }

  VisionEncodeResult encode_rgb_gemma4(const RgbImage& img) {
    VXD_VIS_CK(cudaSetDevice(cfg.device));
    const auto t_pre0 = std::chrono::steady_clock::now();
    const PreprocessedImage prep = preprocess_gemma4_image(
        img, spec.patch_size, spec.merge_size, spec.max_image_tokens);
    const Gemma4VisionGeometry geo = build_gemma4_vision_geometry(
        prep.grid_h, prep.grid_w, spec.merge_size, spec.head_dim, spec.rope_theta);
    const bool no_tc_env = (std::getenv("AXD_VISION_NO_TC_ATTN") && std::getenv("AXD_VISION_NO_TC_ATTN")[0] == '1') || (std::getenv("BXD_VISION_NO_TC_ATTN") && std::getenv("BXD_VISION_NO_TC_ATTN")[0] == '1');
    const bool use_tc_attn_d72 = (!no_tc_env) && (spec.head_dim == 72) && (kern::gpu::current_device_cc_major() >= 8);
    const int attn_q_step = use_tc_attn_d72 ? 64 : 8;
    const auto full_tiles_h = build_attn_tiles(geo.cu_full_seqlens, attn_q_step);
    const auto t_pre1 = std::chrono::steady_clock::now();

    const int N = prep.num_patches;
    const int N_merged = prep.num_merged_tokens;
    const int D = spec.n_embd;
    const int patch_dim = prep.patch_dim;

    struct G4ImageBufs {
      int dev = 0;
      cudaStream_t cs = nullptr;
      cudaStream_t ds = nullptr;
      float* d_pixels = nullptr;
      __half* d_pixels_f16 = nullptr;
      float* d_hidden = nullptr;
      float* d_work = nullptr;
      __half* d_q = nullptr;
      __half* d_k = nullptr;
      __half* d_v = nullptr;
      int32_t* d_pos_x = nullptr;
      int32_t* d_pos_y = nullptr;
      float* d_rope_cos = nullptr;
      float* d_rope_sin = nullptr;
      AttnTile* d_full_tiles = nullptr;
      float* d_pooled = nullptr;
      float* d_out_embeds = nullptr;
      ~G4ImageBufs() {
        (void)cudaSetDevice(dev);
        if (cs) (void)cudaStreamSynchronize(cs);
        if (ds) (void)cudaStreamSynchronize(ds);
        auto f = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
        f(d_pixels); f(d_pixels_f16); f(d_hidden); f(d_work);
        f(d_q); f(d_k); f(d_v);
        f(d_pos_x); f(d_pos_y); f(d_rope_cos); f(d_rope_sin);
        f(d_full_tiles); f(d_pooled); f(d_out_embeds);
      }
    } b{cfg.device, compute_stream, dma_stream};

    const auto t_enc0 = std::chrono::steady_clock::now();

    VXD_VIS_CK(cudaMalloc(&b.d_pixels, prep.pixel_values.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_pixels_f16, prep.pixel_values.size() * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_hidden, static_cast<size_t>(N) * D * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_pos_x, geo.pos_x.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_pos_y, geo.pos_y.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_rope_cos, geo.rope_cos.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_rope_sin, geo.rope_sin.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_full_tiles, full_tiles_h.size() * sizeof(AttnTile)));

    VXD_VIS_CK(cudaMemcpyAsync(b.d_pixels, prep.pixel_values.data(), prep.pixel_values.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_pos_x, geo.pos_x.data(), geo.pos_x.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_pos_y, geo.pos_y.data(), geo.pos_y.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_rope_cos, geo.rope_cos.data(), geo.rope_cos.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_rope_sin, geo.rope_sin.data(), geo.rope_sin.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_full_tiles, full_tiles_h.data(), full_tiles_h.size() * sizeof(AttnTile),
                               cudaMemcpyHostToDevice, compute_stream));

    // Step 1: Patch Embedding [N, 768] -> [N, 1152] + 2D factorized position table lookup (x_emb + y_emb)
    {
      const size_t n_pix = prep.pixel_values.size();
      k_cast_f32_to_f16<<<static_cast<unsigned>((n_pix + 255) / 256), 256, 0, compute_stream>>>(
          b.d_pixels, b.d_pixels_f16, n_pix);
      const bool cb = axd::kern::gpu::dynamic_cublas().gemm_f16_tn_f32(
          compute_stream, D, N, patch_dim, 1.0f, d_patch_embd, patch_dim, b.d_pixels_f16, patch_dim, 0.0f, b.d_hidden, D);
      if (!cb) {
        const dim3 g(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
        k_f16_gemm_tn_f32_fallback<<<g, 256, 0, compute_stream>>>(d_patch_embd, D, patch_dim, b.d_pixels_f16, N, b.d_hidden, D, 1.0f);
      }
      const dim3 g_pos(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
      k_gemma4_vision_add_pos_embed_f32<<<g_pos, 256, 0, compute_stream>>>(
          b.d_hidden, d_pos_embd, b.d_pos_x, b.d_pos_y, N, D, spec.position_embedding_size);
    }

    // Free pixel buffers before allocating `d_work` + Q/K/V
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));
    (void)cudaFree(b.d_pixels);     b.d_pixels = nullptr;
    (void)cudaFree(b.d_pixels_f16); b.d_pixels_f16 = nullptr;
    VXD_VIS_CK(cudaMalloc(&b.d_work, static_cast<size_t>(N) * D * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_q, static_cast<size_t>(N) * D * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_k, static_cast<size_t>(N) * D * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_v, static_cast<size_t>(N) * D * sizeof(__half)));

    // Step 2: 27 Gemma 4 Vision Encoder Layers (Full-VRAM or Overlapped Async Ping-Pong Host-RAM Streaming!)
    const int first_ram_layer = placement.vram_layers;
    auto prefetch_ram_layer = [&](int l) {
      if (l < first_ram_layer || l >= spec.n_layer) return;
      const int pp = (l - first_ram_layer) & 1;
      const size_t sb = layer_layouts[static_cast<size_t>(l)].slab_bytes;
      if (l >= first_ram_layer + 2) {
        VXD_VIS_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
      }
      if (h_slab_is_pinned[static_cast<size_t>(l)]) {
        VXD_VIS_CK(cudaMemcpyAsync(d_pingpong_slab[pp], h_pinned_layer_slab[static_cast<size_t>(l)],
                                   sb, cudaMemcpyHostToDevice, dma_stream));
      } else {
        VXD_VIS_CK(cudaStreamSynchronize(dma_stream));
        std::memcpy(h_bounce_slab[pp], h_pinned_layer_slab[static_cast<size_t>(l)], sb);
        VXD_VIS_CK(cudaMemcpyAsync(d_pingpong_slab[pp], h_bounce_slab[pp], sb, cudaMemcpyHostToDevice, dma_stream));
      }
      VXD_VIS_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
    };

    if (first_ram_layer < spec.n_layer) prefetch_ram_layer(first_ram_layer);

    // Gemma 4 Vision Attention uses `scaling = 1.0f` (Q/K are RMS-normalized per head).
    constexpr float kGemma4AttnScale = 1.0f;
    const int n_tiles = static_cast<int>(full_tiles_h.size());
    const dim3 g_attn(static_cast<unsigned>(n_tiles), static_cast<unsigned>(spec.n_head));

    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ly = layer_layouts[static_cast<size_t>(l)];
      const auto& lv = layer_vecs[static_cast<size_t>(l)];
      const uint8_t* slab = nullptr;
      int pp = -1;
      if (l < first_ram_layer) {
        slab = d_layer_slab[static_cast<size_t>(l)];
      } else {
        pp = (l - first_ram_layer) & 1;
        VXD_VIS_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
        slab = d_pingpong_slab[pp];
        prefetch_ram_layer(l + 1);
      }

      // 2a. input_layernorm -> chunked QKV GEMM -> per-head Q/K/V RMSNorm + 2D Axial RoPE -> FP16 Q/K/V
      k_vision_rmsnorm_scaled_f32<<<N, 256, 0, compute_stream>>>(
          b.d_hidden, lv.norm1_w, b.d_work, N, D, spec.layer_norm_eps);
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.qkv_type, slab + ly.qkv_off, ly.qkv_rb, 3 * D, D, ly.qkv_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.qkv_scale2);
        if (spec.head_dim == 72) {
          const dim3 g_qr(static_cast<unsigned>((spec.n_head + 3) / 4), static_cast<unsigned>(m));
          k_gemma4_vision_qkv_norm_rope_d72_f16<<<g_qr, 128, 0, compute_stream>>>(
              d_chunk_y_f32, lv.q_norm_w, lv.k_norm_w, b.d_rope_cos, b.d_rope_sin,
              b.d_q, b.d_k, b.d_v, t0, m, spec.n_head, spec.layer_norm_eps);
        } else {
          const dim3 g_qr(static_cast<unsigned>(spec.n_head), static_cast<unsigned>(m));
          k_gemma4_vision_qkv_norm_rope_generic_f16<<<g_qr, 32, 0, compute_stream>>>(
              d_chunk_y_f32, lv.q_norm_w, lv.k_norm_w, b.d_rope_cos, b.d_rope_sin,
              b.d_q, b.d_k, b.d_v, t0, m, spec.n_head, spec.head_dim, spec.layer_norm_eps);
        }
      }

      // 2b. Full Bidirectional FlashAttention (scale = 1.0f) -> b.d_work [N, D] FP32
      if (use_tc_attn_d72) {
        k_vision_flash_attn_d72_tc_sm80<<<g_attn, 128, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, b.d_full_tiles, n_tiles, spec.n_head, kGemma4AttnScale);
      } else if (spec.head_dim == 72) {
        k_vision_flash_attn_d72_f16<<<g_attn, 256, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, b.d_full_tiles, n_tiles, spec.n_head, kGemma4AttnScale);
      } else {
        k_vision_flash_attn_generic_f16<<<g_attn, 256, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, b.d_full_tiles, n_tiles, spec.n_head, spec.head_dim, kGemma4AttnScale);
      }

      // 2c. o_proj -> fused post_attention_layernorm + residual add into b.d_hidden
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.out_type, slab + ly.out_off, ly.out_rb, D, D, ly.out_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.out_scale2);
        k_vision_rmsnorm_residual_add_f32<<<m, 256, 0, compute_stream>>>(
            b.d_hidden + static_cast<size_t>(t0) * D, d_chunk_y_f32, lv.post_attn_norm_w, m, D, spec.layer_norm_eps);
      }

      // 2d. pre_feedforward_layernorm -> fused gate_up GEMM -> GeGLU(tanh) -> down_proj -> fused post_ffn_norm + residual
      k_vision_rmsnorm_scaled_f32<<<N, 256, 0, compute_stream>>>(
          b.d_hidden, lv.norm2_w, b.d_work, N, D, spec.layer_norm_eps);
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.up_type, slab + ly.up_off, ly.up_rb, 2 * spec.n_ff, D, ly.up_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.up_scale2);
        const dim3 g_geglu(static_cast<unsigned>((spec.n_ff + 255) / 256), static_cast<unsigned>(m));
        k_vision_geglu_tanh_f32<<<g_geglu, 256, 0, compute_stream>>>(d_chunk_y_f32, d_chunk_geglu_f32, m, spec.n_ff);
        run_linear_chunk(ly.down_type, slab + ly.down_off, ly.down_rb, D, spec.n_ff, ly.down_qp,
                         d_chunk_geglu_f32, m, b.d_work + static_cast<size_t>(t0) * D, ly.down_scale2);
        k_vision_rmsnorm_residual_add_f32<<<m, 256, 0, compute_stream>>>(
            b.d_hidden + static_cast<size_t>(t0) * D, b.d_work + static_cast<size_t>(t0) * D,
            lv.post_ffn_norm_w, m, D, spec.layer_norm_eps);
      }

      if (pp >= 0) {
        VXD_VIS_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
      }
    }

    // Free Q/K/V/work before allocating pooled + projected embeddings
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));
    (void)cudaFree(b.d_q);    b.d_q = nullptr;
    (void)cudaFree(b.d_k);    b.d_k = nullptr;
    (void)cudaFree(b.d_v);    b.d_v = nullptr;
    (void)cudaFree(b.d_work); b.d_work = nullptr;

    VXD_VIS_CK(cudaMalloc(&b.d_pooled, static_cast<size_t>(N_merged) * D * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_out_embeds, static_cast<size_t>(N_merged) * spec.text_hidden_size * sizeof(float)));

    // Step 3: 3x3 Spatial Avg-Pool * sqrt(1152) + Standardize (`(h - std_bias) * std_scale`) in FP32
    {
      const dim3 g_pool(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N_merged));
      k_gemma4_vision_pool_and_std_f32<<<g_pool, 256, 0, compute_stream>>>(
          b.d_hidden, d_std_bias, d_std_scale, b.d_pooled, prep.grid_h, prep.grid_w, spec.merge_size, D);
    }

    // Step 4: Gemma4MultimodalEmbedder: weightless RMSNorm(eps=1e-6) -> embedding_projection [1152 -> 5376]
    k_vision_rmsnorm_noscale_f32<<<N_merged, 256, 0, compute_stream>>>(
        b.d_pooled, N_merged, D, spec.layer_norm_eps);
    for (int t0 = 0; t0 < N_merged; t0 += chunk_cap) {
      const int m = std::min(chunk_cap, N_merged - t0);
      run_linear_chunk(w_projection.type, w_projection.d_ptr, w_projection.rb,
                       spec.text_hidden_size, D, w_projection.is_qp,
                       b.d_pooled + static_cast<size_t>(t0) * D, m,
                       b.d_out_embeds + static_cast<size_t>(t0) * spec.text_hidden_size, w_projection.scale2);
    }

    VisionEncodeResult res;
    res.grid_h = prep.grid_h;
    res.grid_w = prep.grid_w;
    res.num_patches = N;
    res.num_merged_tokens = N_merged;
    res.text_hidden_size = spec.text_hidden_size;
    res.embeds_f32.resize(static_cast<size_t>(N_merged) * static_cast<size_t>(spec.text_hidden_size));

    VXD_VIS_CK(cudaMemcpyAsync(res.embeds_f32.data(), b.d_out_embeds,
                               res.embeds_f32.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, compute_stream));
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));

    const auto t_enc1 = std::chrono::steady_clock::now();
    res.preprocess_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.encode_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    return res;
  }

  VisionEncodeResult encode_rgb(const RgbImage& img) {
    if (spec.vision_arch == VisionArch::Gemma4) {
      return encode_rgb_gemma4(img);
    }
    VXD_VIS_CK(cudaSetDevice(cfg.device));
    const auto t_pre0 = std::chrono::steady_clock::now();
    const PreprocessedImage prep = preprocess_muse_image(
        img, spec.patch_size, spec.patch_temporal, spec.merge_size, spec.max_image_tokens);
    const VisionGridGeometry geo = build_muse_vision_geometry(
        prep.grid_h, prep.grid_w, spec.pos_emb_height, spec.patch_size, spec.merge_size,
        spec.head_dim, spec.rope_theta);
    const bool no_tc_env = (std::getenv("AXD_VISION_NO_TC_ATTN") && std::getenv("AXD_VISION_NO_TC_ATTN")[0] == '1') || (std::getenv("BXD_VISION_NO_TC_ATTN") && std::getenv("BXD_VISION_NO_TC_ATTN")[0] == '1');
    const bool use_tc_attn_d96 = (!no_tc_env) && (spec.head_dim == 96) && (kern::gpu::current_device_cc_major() >= 8);
    const int attn_q_step = use_tc_attn_d96 ? 64 : 8;
    const auto full_tiles_h = build_attn_tiles(geo.cu_full_seqlens, attn_q_step);
    const auto win_tiles_h = build_attn_tiles(geo.cu_window_seqlens, attn_q_step);
    const auto t_pre1 = std::chrono::steady_clock::now();

    const int N = prep.num_patches;
    const int N_merged = prep.num_merged_tokens;
    const int D = spec.n_embd;
    const int patch_dim = prep.patch_dim;

    // RAII transient per-image GPU buffers (freed immediately on exit so 0 MiB lingers during text decode!)
    struct ImageBufs {
      int dev = 0;
      cudaStream_t cs = nullptr;
      cudaStream_t ds = nullptr;
      float* d_pixels = nullptr;
      __half* d_pixels_f16 = nullptr;
      float* d_hidden = nullptr;
      float* d_work = nullptr;
      __half* d_q = nullptr;
      __half* d_k = nullptr;
      __half* d_v = nullptr;
      int32_t* d_interp_idx = nullptr;
      float* d_interp_w = nullptr;
      int32_t* d_win_idx = nullptr;
      int32_t* d_rev_idx = nullptr;
      int32_t* d_shuf_idx = nullptr;
      float* d_rope_cos = nullptr;
      float* d_rope_sin = nullptr;
      AttnTile* d_full_tiles = nullptr;
      AttnTile* d_win_tiles = nullptr;
      float* d_merged = nullptr;
      float* d_proj_mid = nullptr;
      float* d_out_embeds = nullptr;
      ~ImageBufs() {
        (void)cudaSetDevice(dev);
        if (cs) (void)cudaStreamSynchronize(cs);
        if (ds) (void)cudaStreamSynchronize(ds);
        auto f = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
        f(d_pixels); f(d_pixels_f16); f(d_hidden); f(d_work);
        f(d_q); f(d_k); f(d_v);
        f(d_interp_idx); f(d_interp_w); f(d_win_idx); f(d_rev_idx); f(d_shuf_idx);
        f(d_rope_cos); f(d_rope_sin); f(d_full_tiles); f(d_win_tiles);
        f(d_merged); f(d_proj_mid); f(d_out_embeds);
      }
    } b{cfg.device, compute_stream, dma_stream};

    const auto t_enc0 = std::chrono::steady_clock::now();

    VXD_VIS_CK(cudaMalloc(&b.d_pixels, prep.pixel_values.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_pixels_f16, prep.pixel_values.size() * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_work, static_cast<size_t>(N) * D * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_interp_idx, geo.interp_indices.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_interp_w, geo.interp_weights.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_win_idx, geo.window_index.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_rev_idx, geo.reverse_window_index.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_shuf_idx, geo.pixel_shuffle_index.size() * sizeof(int32_t)));
    VXD_VIS_CK(cudaMalloc(&b.d_rope_cos, geo.rope_cos.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_rope_sin, geo.rope_sin.size() * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_full_tiles, full_tiles_h.size() * sizeof(AttnTile)));
    VXD_VIS_CK(cudaMalloc(&b.d_win_tiles, win_tiles_h.size() * sizeof(AttnTile)));

    VXD_VIS_CK(cudaMemcpyAsync(b.d_pixels, prep.pixel_values.data(), prep.pixel_values.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_interp_idx, geo.interp_indices.data(), geo.interp_indices.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_interp_w, geo.interp_weights.data(), geo.interp_weights.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_win_idx, geo.window_index.data(), geo.window_index.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_rev_idx, geo.reverse_window_index.data(), geo.reverse_window_index.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_shuf_idx, geo.pixel_shuffle_index.data(), geo.pixel_shuffle_index.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_rope_cos, geo.rope_cos.data(), geo.rope_cos.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_rope_sin, geo.rope_sin.data(), geo.rope_sin.size() * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_full_tiles, full_tiles_h.data(), full_tiles_h.size() * sizeof(AttnTile),
                               cudaMemcpyHostToDevice, compute_stream));
    VXD_VIS_CK(cudaMemcpyAsync(b.d_win_tiles, win_tiles_h.data(), win_tiles_h.size() * sizeof(AttnTile),
                               cudaMemcpyHostToDevice, compute_stream));

    // Step 1: Patch Embedding [N, 1176] -> [N, 1536] + Bilinear Position Embedding
    {
      const size_t n_pix = prep.pixel_values.size();
      k_cast_f32_to_f16<<<static_cast<unsigned>((n_pix + 255) / 256), 256, 0, compute_stream>>>(
          b.d_pixels, b.d_pixels_f16, n_pix);
      const bool cb = axd::kern::gpu::dynamic_cublas().gemm_f16_tn_f32(
          compute_stream, D, N, patch_dim, 1.0f, d_patch_embd, patch_dim, b.d_pixels_f16, patch_dim, 0.0f, b.d_work, D);
      if (!cb) {
        const dim3 g(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
        k_f16_gemm_tn_f32_fallback<<<g, 256, 0, compute_stream>>>(d_patch_embd, D, patch_dim, b.d_pixels_f16, N, b.d_work, D, 1.0f);
      }
      const dim3 g_pos(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
      k_vision_add_pos_embed_f32<<<g_pos, 256, 0, compute_stream>>>(
          b.d_work, d_pos_embd, b.d_interp_idx, b.d_interp_w, N, D);
    }

    // Free pixel buffers BEFORE allocating `d_hidden` + Q/K/V (~115 MiB + ~96 MiB peak transient reduction on 4K images).
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));
    (void)cudaFree(b.d_pixels);     b.d_pixels = nullptr;
    (void)cudaFree(b.d_pixels_f16); b.d_pixels_f16 = nullptr;
    VXD_VIS_CK(cudaMalloc(&b.d_hidden, static_cast<size_t>(N) * D * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_q, static_cast<size_t>(N) * D * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_k, static_cast<size_t>(N) * D * sizeof(__half)));
    VXD_VIS_CK(cudaMalloc(&b.d_v, static_cast<size_t>(N) * D * sizeof(__half)));

    // Step 2: ln_pre -> window_index permutation into b.d_hidden
    k_vision_layernorm_f32<<<N, 256, 0, compute_stream>>>(
        b.d_work, d_ln_pre_w, d_ln_pre_b, b.d_work, N, D, spec.layer_norm_eps);
    {
      const dim3 g_perm(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
      k_vision_gather_rows_f32<<<g_perm, 256, 0, compute_stream>>>(b.d_work, b.d_win_idx, b.d_hidden, N, D);
    }

    // Step 3: 50 Vision Encoder Layers (Full-VRAM or Overlapped Async Ping-Pong Host-RAM Streaming!)
    const int first_ram_layer = placement.vram_layers;
    auto prefetch_ram_layer = [&](int l) {
      if (l < first_ram_layer || l >= spec.n_layer) return;
      const int pp = (l - first_ram_layer) & 1;
      const size_t sb = layer_layouts[static_cast<size_t>(l)].slab_bytes;
      if (l >= first_ram_layer + 2) {
        VXD_VIS_CK(cudaStreamWaitEvent(dma_stream, ev_dma_consumed[pp], 0));
      }
      if (h_slab_is_pinned[static_cast<size_t>(l)]) {
        VXD_VIS_CK(cudaMemcpyAsync(d_pingpong_slab[pp], h_pinned_layer_slab[static_cast<size_t>(l)],
                                   sb, cudaMemcpyHostToDevice, dma_stream));
      } else {
        VXD_VIS_CK(cudaStreamSynchronize(dma_stream));
        std::memcpy(h_bounce_slab[pp], h_pinned_layer_slab[static_cast<size_t>(l)], sb);
        VXD_VIS_CK(cudaMemcpyAsync(d_pingpong_slab[pp], h_bounce_slab[pp], sb, cudaMemcpyHostToDevice, dma_stream));
      }
      VXD_VIS_CK(cudaEventRecord(ev_dma_ready[pp], dma_stream));
    };

    // Start prefetching the first RAM-streamed layer early if any!
    if (first_ram_layer < spec.n_layer) {
      prefetch_ram_layer(first_ram_layer);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(spec.head_dim));
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ly = layer_layouts[static_cast<size_t>(l)];
      const auto& lv = layer_vecs[static_cast<size_t>(l)];
      const uint8_t* slab = nullptr;
      int pp = -1;
      if (l < first_ram_layer) {
        slab = d_layer_slab[static_cast<size_t>(l)];
      } else {
        pp = (l - first_ram_layer) & 1;
        VXD_VIS_CK(cudaStreamWaitEvent(compute_stream, ev_dma_ready[pp], 0));
        slab = d_pingpong_slab[pp];
        prefetch_ram_layer(l + 1);
      }

      // 3a. norm1 -> chunked QKV GEMM + bias + 2D Axial RoPE -> b.d_q / b.d_k / b.d_v (FP16)
      k_vision_layernorm_f32<<<N, 256, 0, compute_stream>>>(
          b.d_hidden, lv.norm1_w, lv.norm1_b, b.d_work, N, D, spec.layer_norm_eps);
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.qkv_type, slab + ly.qkv_off, ly.qkv_rb, 3 * D, D, ly.qkv_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.qkv_scale2);
        const int half_pairs = spec.n_head * (spec.head_dim / 2);
        const dim3 g_rope(static_cast<unsigned>((half_pairs + 255) / 256), static_cast<unsigned>(m));
        k_vision_qkv_bias_rope_f16<<<g_rope, 256, 0, compute_stream>>>(
            d_chunk_y_f32, lv.b_qkv, b.d_rope_cos, b.d_rope_sin,
            b.d_q, b.d_k, b.d_v, t0, m, spec.n_head, spec.head_dim);
      }

      // 3b. Bidirectional Variable-Length FlashAttention (window or full) -> b.d_work [N, D] FP32
      const bool is_full = (spec.layer_is_full[static_cast<size_t>(l)] != 0);
      const AttnTile* d_tiles = is_full ? b.d_full_tiles : b.d_win_tiles;
      const int n_tiles = static_cast<int>(is_full ? full_tiles_h.size() : win_tiles_h.size());
      const dim3 g_attn(static_cast<unsigned>(n_tiles), static_cast<unsigned>(spec.n_head));
      if (use_tc_attn_d96) {
        k_vision_flash_attn_d96_tc_sm80<<<g_attn, 128, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, d_tiles, n_tiles, spec.n_head, attn_scale);
      } else if (spec.head_dim == 96) {
        k_vision_flash_attn_d96_f16<<<g_attn, 256, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, d_tiles, n_tiles, spec.n_head, attn_scale);
      } else {
        k_vision_flash_attn_generic_f16<<<g_attn, 256, 0, compute_stream>>>(
            b.d_q, b.d_k, b.d_v, b.d_work, d_tiles, n_tiles, spec.n_head, spec.head_dim, attn_scale);
      }

      // 3c. attn_out projection + bias + residual into b.d_hidden
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.out_type, slab + ly.out_off, ly.out_rb, D, D, ly.out_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.out_scale2);
        const dim3 g_res(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(m));
        k_vision_add_bias_residual_f32<<<g_res, 256, 0, compute_stream>>>(
            b.d_hidden + static_cast<size_t>(t0) * D, d_chunk_y_f32, lv.b_out, m, D);
      }

      // 3d. norm2 -> chunked MLP (fc1 + bias + exact GELU -> fc2 + bias + residual)
      k_vision_layernorm_f32<<<N, 256, 0, compute_stream>>>(
          b.d_hidden, lv.norm2_w, lv.norm2_b, b.d_work, N, D, spec.layer_norm_eps);
      for (int t0 = 0; t0 < N; t0 += chunk_cap) {
        const int m = std::min(chunk_cap, N - t0);
        run_linear_chunk(ly.up_type, slab + ly.up_off, ly.up_rb, spec.n_ff, D, ly.up_qp,
                         b.d_work + static_cast<size_t>(t0) * D, m, d_chunk_y_f32, ly.up_scale2);
        const dim3 g_gelu(static_cast<unsigned>((spec.n_ff + 255) / 256), static_cast<unsigned>(m));
        k_vision_bias_gelu_f32<<<g_gelu, 256, 0, compute_stream>>>(d_chunk_y_f32, lv.b_up, m, spec.n_ff);
        // Output of fc2 fits in b.d_work[t0 .. t0+m) safely since we've already consumed b.d_work[t0..t0+m)!
        run_linear_chunk(ly.down_type, slab + ly.down_off, ly.down_rb, D, spec.n_ff, ly.down_qp,
                         d_chunk_y_f32, m, b.d_work + static_cast<size_t>(t0) * D, ly.down_scale2);
        const dim3 g_res(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(m));
        k_vision_add_bias_residual_f32<<<g_res, 256, 0, compute_stream>>>(
            b.d_hidden + static_cast<size_t>(t0) * D, b.d_work + static_cast<size_t>(t0) * D, lv.b_down, m, D);
      }

      if (pp >= 0) {
        VXD_VIS_CK(cudaEventRecord(ev_dma_consumed[pp], compute_stream));
      }
    }

    // Step 4: Reverse window permutation -> ln_post -> pixel_shuffle [N_merged, 6144]
    {
      const dim3 g_rev(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N));
      k_vision_gather_rows_f32<<<g_rev, 256, 0, compute_stream>>>(b.d_hidden, b.d_rev_idx, b.d_work, N, D);
      k_vision_layernorm_f32<<<N, 256, 0, compute_stream>>>(
          b.d_work, d_ln_post_w, d_ln_post_b, b.d_hidden, N, D, spec.layer_norm_eps);
    }

    // Free Q/K/V/pixels before allocating merged + projected buffers to keep peak VRAM ultra-low!
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));
    cudaFree(b.d_pixels);     b.d_pixels = nullptr;
    cudaFree(b.d_pixels_f16); b.d_pixels_f16 = nullptr;
    cudaFree(b.d_q);          b.d_q = nullptr;
    cudaFree(b.d_k);          b.d_k = nullptr;
    cudaFree(b.d_v);          b.d_v = nullptr;
    cudaFree(b.d_work);       b.d_work = nullptr;

    const int merge_sq = spec.merge_size * spec.merge_size;
    VXD_VIS_CK(cudaMalloc(&b.d_merged, static_cast<size_t>(N_merged) * spec.out_hidden_size * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_proj_mid, static_cast<size_t>(N_merged) * spec.projector_hidden_size * sizeof(float)));
    VXD_VIS_CK(cudaMalloc(&b.d_out_embeds, static_cast<size_t>(N_merged) * spec.text_hidden_size * sizeof(float)));

    {
      const dim3 g_shuf(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(N_merged));
      k_vision_pixel_shuffle_f32<<<g_shuf, 256, 0, compute_stream>>>(
          b.d_hidden, b.d_shuf_idx, b.d_merged, N_merged, D, merge_sq);
    }

    // Step 5: VisionAdapter (fc1 -> GELU -> fc2 -> GELU) -> VisionProjection -> perception_emb_norm
    for (int t0 = 0; t0 < N_merged; t0 += chunk_cap) {
      const int m = std::min(chunk_cap, N_merged - t0);
      // fc1: [m, 6144] -> [m, 4096]
      run_linear_chunk(w_adapter_fc1.type, w_adapter_fc1.d_ptr, w_adapter_fc1.rb,
                       spec.projector_hidden_size, spec.out_hidden_size, w_adapter_fc1.is_qp,
                       b.d_merged + static_cast<size_t>(t0) * spec.out_hidden_size, m,
                       b.d_proj_mid + static_cast<size_t>(t0) * spec.projector_hidden_size, w_adapter_fc1.scale2);
      const dim3 g_act(static_cast<unsigned>((spec.projector_hidden_size + 255) / 256), static_cast<unsigned>(m));
      k_vision_bias_gelu_f32<<<g_act, 256, 0, compute_stream>>>(
          b.d_proj_mid + static_cast<size_t>(t0) * spec.projector_hidden_size, nullptr, m, spec.projector_hidden_size);

      // fc2: [m, 4096] -> [m, 4096] (via d_chunk_y_f32, then exact GELU)
      run_linear_chunk(w_adapter_fc2.type, w_adapter_fc2.d_ptr, w_adapter_fc2.rb,
                       spec.projector_hidden_size, spec.projector_hidden_size, w_adapter_fc2.is_qp,
                       b.d_proj_mid + static_cast<size_t>(t0) * spec.projector_hidden_size, m, d_chunk_y_f32, w_adapter_fc2.scale2);
      k_vision_bias_gelu_f32<<<g_act, 256, 0, compute_stream>>>(d_chunk_y_f32, nullptr, m, spec.projector_hidden_size);

      // projection: [m, 4096] -> [m, 6656]
      run_linear_chunk(w_projection.type, w_projection.d_ptr, w_projection.rb,
                       spec.text_hidden_size, spec.projector_hidden_size, w_projection.is_qp,
                       d_chunk_y_f32, m, b.d_out_embeds + static_cast<size_t>(t0) * spec.text_hidden_size, w_projection.scale2);
    }

    // perception_emb_norm: RMSNorm without scale (eps = text_rms_norm_eps = 1e-5)
    k_vision_rmsnorm_noscale_f32<<<N_merged, 256, 0, compute_stream>>>(
        b.d_out_embeds, N_merged, spec.text_hidden_size, spec.text_rms_norm_eps);

    VisionEncodeResult res;
    res.grid_h = prep.grid_h;
    res.grid_w = prep.grid_w;
    res.num_patches = N;
    res.num_merged_tokens = N_merged;
    res.text_hidden_size = spec.text_hidden_size;
    res.embeds_f32.resize(static_cast<size_t>(N_merged) * static_cast<size_t>(spec.text_hidden_size));

    VXD_VIS_CK(cudaMemcpyAsync(res.embeds_f32.data(), b.d_out_embeds,
                               res.embeds_f32.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, compute_stream));
    VXD_VIS_CK(cudaStreamSynchronize(compute_stream));

    const auto t_enc1 = std::chrono::steady_clock::now();
    res.preprocess_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.encode_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    return res;
  }
};

VisionEncoder::VisionEncoder(const vx::gguf::ModelFiles& mf, const VisionEncoderConfig& cfg)
    : impl_(std::make_unique<Impl>(mf, cfg)) {}
VisionEncoder::~VisionEncoder() = default;

const VisionSpec& VisionEncoder::spec() const { return impl_->spec; }
const VisionPlacementSummary& VisionEncoder::placement() const { return impl_->placement; }

VisionEncodeResult VisionEncoder::encode_rgb(const RgbImage& img) { return impl_->encode_rgb(img); }
VisionEncodeResult VisionEncoder::encode_source(std::string_view src, bool allow_local_files, bool allow_remote_urls) {
  return impl_->encode_rgb(load_image_from_source(src, allow_local_files, allow_remote_urls));
}

std::string VisionEncoder::format_summary() const {
  const auto& s = impl_->spec;
  const auto& p = impl_->placement;
  const char* mode_tag = (p.effective_mode == VisionOffloadMode::Vram)     ? "FULL-VRAM"
                         : (p.effective_mode == VisionOffloadMode::Hybrid) ? "HYBRID"
                                                                           : "RAM-STREAM";
  return std::format(
      "[VISION] Ready '{}' ({}L, {}, {:.1f} MiB): mode={} ({}/{} VRAM={:.1f} MiB, {}/{} RAM-stream={:.1f} MiB, pingpong={:.1f} MiB, scratch={:.1f} MiB, free_after={:.1f} MiB)",
      s.name, s.n_layer, vx::ggml_type_name(s.layer_weight_type),
      p.total_weight_bytes / 1048576.0, mode_tag,
      p.vram_layers, p.total_layers, p.vram_weight_bytes / 1048576.0,
      p.ram_stream_layers, p.total_layers, p.ram_weight_bytes / 1048576.0,
      p.pingpong_vram_bytes / 1048576.0, p.scratch_vram_bytes / 1048576.0,
      p.vram_free_after / 1048576.0);
}

}  // namespace axd::vision
