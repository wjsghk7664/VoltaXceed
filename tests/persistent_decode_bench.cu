// Standalone Verification & Controlled A/B Roofline Benchmark for Track 2:
// SM-Level Persistent Megakernel M=1 Quantized Decode (`src/dense/kern/gpu_persistent_decode.cuh`).
//
// Compares three execution modes back-to-back on identical packed CUDAXceed ATXQ v2 / VXQ v2.1 weights:
//   (a) Standard multi-kernel launches (4 separate CUDAXceed kernels per layer x L layers)
//   (b) CUDA Graph replay of those exact separate kernels
//   (c) Single-launch SM-level Persistent Megakernel (`k_persistent_decode_ffn_sm80`)
//
// Also measures:
//   - Physical hardware D2D copy and streaming read-only bandwidth ceiling
//   - Empty-kernel launch overhead vs CUDA Graph inter-node drain vs software atomic grid barrier cost
//   - Multi-shape / multi-tier / multi-layer parity gate (`0 failure(s)` required)
//   - Controlled A/B ablations (2-barrier vs 3-barrier RMSNorm, deterministic vs wave-balanced Split-K, CTAs/SM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "kern/gpu_persistent_decode.cuh"
#include "kern/gpu_xq_v22.cuh"

#define BENCH_CU_CK(expr)                                                                     \
  do {                                                                                        \
    cudaError_t _e = (expr);                                                                  \
    if (_e != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,                 \
                   cudaGetErrorString(_e), static_cast<int>(_e));                             \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

using axd::kern::persistent::PersistentAct128;
using axd::kern::persistent::PersistentBarrierState;
using axd::kern::persistent::PersistentDecodeConfig;
using axd::kern::persistent::PersistentDecodeWorkspace;
using axd::kern::persistent::PersistentFfnLayerDesc;
using axd::kern::persistent::PersistentLaunchPlan;

// Exact OutSeg4 compatible with `axd::kern::xq_gpu` kernels.
struct BenchOutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  float scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  const float* row_scales = nullptr;
  int nseg = 1;

  static BenchOutSeg4 single(float* d_y, int N, int ldy_val, float s_val = 1.0f) {
    BenchOutSeg4 s;
    s.y[0] = d_y;
    s.end_row[0] = N;
    s.ldy[0] = ldy_val;
    s.scale[0] = s_val;
    s.nseg = 1;
    return s;
  }

  static BenchOutSeg4 gate_up(float* d_gate, float* d_up, int I, float sg, float su) {
    BenchOutSeg4 s;
    s.y[0] = d_gate;
    s.end_row[0] = I;
    s.ldy[0] = I;
    s.scale[0] = sg;
    s.y[1] = d_up;
    s.end_row[1] = 2 * I;
    s.ldy[1] = I;
    s.scale[1] = su;
    s.nseg = 2;
    return s;
  }

  __host__ __device__ __forceinline__ float* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * ldy[0] + g_row;
    }
    return y[1] + static_cast<size_t>(tok) * ldy[1] + (g_row - end_row[0]);
  }

  __host__ __device__ __forceinline__ float scale_at(int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) return scale[0];
    return scale[1];
  }
};

// ---- Hardware Roofline & Launch Overhead Probe Kernels ----

__global__ void k_empty_noop() {}

__global__ void __launch_bounds__(256) k_d2d_copy_u4(
    const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < n_u4; i += stride) {
    dst[i] = __ldcs(src + i);
  }
}

__global__ void __launch_bounds__(256) k_stream_read_u4(
    const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = idx; i < n_u4; i += stride) {
    const uint4 v = __ldcs(src + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xDEADBEEFu && threadIdx.x == 0 && blockIdx.x == 0) *sink = acc;
}

__global__ void __launch_bounds__(128, 4) k_barrier_probe(
    PersistentBarrierState* __restrict__ bar, int n_barriers) {
  const int tid = static_cast<int>(threadIdx.x);
  uint32_t gen = axd::kern::persistent::ld_acquire_gpu_u32(&bar->generation);
  __syncthreads();
  for (int i = 0; i < n_barriers; ++i) {
    axd::kern::persistent::persistent_grid_barrier(bar, gen, gridDim.x, tid);
  }
}

// ---- Exact Baseline Separate Kernels (1:1 with CUDAXceed `gpu_fitq_sm86.cuh` M=1 path) ----

__global__ void __launch_bounds__(1024, 1) k_ref_rmsnorm_rot128_wide(
    const float* __restrict__ x, const float* __restrict__ w,
    int D, float eps, bool add_unit_offset, PersistentAct128* __restrict__ xq) {
  __shared__ float warp_sums[32];
  __shared__ float s_bcast;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = D >> 7;
  const int D4 = D >> 2;

  float sq = 0.0f;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = tid; i < D4; i += 1024) {
    const float4 v4 = __ldg(x4 + i);
    sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = warp_sums[lane];
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  for (int b = warp; b < nb; b += 32) {
    const int base = b * 128 + lane * 4;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x + base));
    float v0, v1, v2, v3;
    if (w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
      v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
    }
    axd::kern::persistent::rot128_quantize_to_gmem(v0, v1, v2, v3, lane, xq + b);
  }
}

__global__ void __launch_bounds__(256, 4) k_ref_glu_rot128(
    const float* __restrict__ gate, const float* __restrict__ up,
    int n_slice, bool is_geglu, PersistentAct128* __restrict__ xq) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = n_slice >> 7;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  for (int b = static_cast<int>(blockIdx.x) * nwarps + warp; b < nb; b += static_cast<int>(gridDim.x) * nwarps) {
    const int off = b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up + off));
    const float v0 = axd::kern::persistent::glu_activate(gv.x, uv.x, is_geglu);
    const float v1 = axd::kern::persistent::glu_activate(gv.y, uv.y, is_geglu);
    const float v2 = axd::kern::persistent::glu_activate(gv.z, uv.z, is_geglu);
    const float v3 = axd::kern::persistent::glu_activate(gv.w, uv.w, is_geglu);
    axd::kern::persistent::rot128_quantize_to_gmem(v0, v1, v2, v3, lane, xq + b);
  }
}

__global__ void __launch_bounds__(256, 4) k_ref_rmsnorm_rot128_256t(
    const float* __restrict__ x, const float* __restrict__ w,
    int D, float eps, bool add_unit_offset, PersistentAct128* __restrict__ xq) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = D >> 7;
  const int D4 = D >> 2;

  float sq = 0.0f;
  const float4* x4 = reinterpret_cast<const float4*>(x);
#pragma unroll 1
  for (int i = tid; i < D4; i += 256) {
    const float4 v4 = __ldg(x4 + i);
    sq = fmaf(v4.x, v4.x, sq);
    sq = fmaf(v4.y, v4.y, sq);
    sq = fmaf(v4.z, v4.z, sq);
    sq = fmaf(v4.w, v4.w, sq);
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, m);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
#pragma unroll 1
  for (int b = warp; b < nb; b += 8) {
    const int base = b * 128 + lane * 4;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x + base));
    float v0, v1, v2, v3;
    if (w) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(w + base));
      v0 = xv.x * (inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x));
      v1 = xv.y * (inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y));
      v2 = xv.z * (inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z));
      v3 = xv.w * (inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w));
    } else {
      v0 = xv.x * inv_rms; v1 = xv.y * inv_rms; v2 = xv.z * inv_rms; v3 = xv.w * inv_rms;
    }
    axd::kern::persistent::rot128_quantize_to_gmem(v0, v1, v2, v3, lane, xq + b);
  }
}

template <int TIER_IDX, bool IS_ATXQ>
void launch_baseline_ffn_stack(
    cudaStream_t stream,
    const std::vector<PersistentFfnLayerDesc>& h_layers,
    int H, int I, bool is_geglu, bool add_unit_offset,
    float* d_x, float* d_gate, float* d_up,
    PersistentAct128* d_xq_h, PersistentAct128* d_xq_i,
    bool bit_exact_rms = false) {
  const int nb_H = H >> 7;
  const int nb_I = I >> 7;
  const int N_gu = 2 * I;
  const int m_tiles_gu = N_gu >> 3;
  const int grid_gu4 = (m_tiles_gu + 3) / 4;
  const int m_tiles_d = H >> 3;
  const int grid_glu = (nb_I <= 128) ? nb_I : std::min(1024, (nb_I + 7) / 8);
  const int threads_glu = (nb_I <= 128) ? 32 : 256;

  for (const auto& l : h_layers) {
    // 1. RMSNorm + R_128 + FitqAct128
    if (bit_exact_rms) {
      k_ref_rmsnorm_rot128_256t<<<1, 256, 0, stream>>>(
          d_x, l.norm_w, H, l.rms_eps, add_unit_offset, d_xq_h);
    } else {
      k_ref_rmsnorm_rot128_wide<<<1, 1024, 0, stream>>>(
          d_x, l.norm_w, H, l.rms_eps, add_unit_offset, d_xq_h);
    }
    // 2. GateUp GEMV (exact CUDAXceed M=1 4-warp streaming dp4a kernel)
    const BenchOutSeg4 gu_segs = BenchOutSeg4::gate_up(d_gate, d_up, I, l.gate_scale2, l.up_scale2);
    if constexpr (IS_ATXQ) {
      axd::kern::xq_gpu::k_atxq_dp4a_m1_4warp<TIER_IDX, PersistentAct128, BenchOutSeg4>
          <<<grid_gu4, 128, 0, stream>>>(l.w_gate_up, N_gu, nb_H, d_xq_h, gu_segs, false);
    } else {
      axd::kern::xq_gpu::k_vxq2_dp4a_m1_4warp_sm70<TIER_IDX, PersistentAct128, BenchOutSeg4>
          <<<grid_gu4, 128, 0, stream>>>(l.w_gate_up, N_gu, nb_H, d_xq_h, gu_segs, false);
    }
    // 3. SwiGLU/GeGLU + R_128 + FitqAct128
    k_ref_glu_rot128<<<grid_glu, threads_glu, 0, stream>>>(d_gate, d_up, I, is_geglu, d_xq_i);
    // 4. Down GEMV + Residual Add (exact CUDAXceed M=1 4-warp split-K kernel)
    const BenchOutSeg4 dn_seg = BenchOutSeg4::single(d_x, H, H, l.down_scale2);
    if constexpr (IS_ATXQ) {
      axd::kern::xq_gpu::k_atxq_dp4a_m1_splitk<TIER_IDX, 4, PersistentAct128, BenchOutSeg4>
          <<<m_tiles_d, 128, 0, stream>>>(l.w_down, H, nb_I, d_xq_i, dn_seg, true);
    } else {
      axd::kern::xq_gpu::k_vxq2_dp4a_m1_splitk_sm70<TIER_IDX, 4, PersistentAct128, BenchOutSeg4>
          <<<m_tiles_d, 128, 0, stream>>>(l.w_down, H, nb_I, d_xq_i, dn_seg, true);
    }
  }
}

// ---- Realistic Packed Weight Stack Generator ----

struct LayerStackDevice {
  int H = 0;
  int I = 0;
  int L = 0;
  uint32_t gguf_type = 0;
  size_t total_weight_bytes = 0;
  std::vector<float*> d_norm_w;
  std::vector<uint8_t*> d_w_gu;
  std::vector<uint8_t*> d_w_dn;
  std::vector<PersistentFfnLayerDesc> h_descs;
  PersistentFfnLayerDesc* d_descs = nullptr;

  void build(int h, int i, int l_cnt, uint32_t gtype, uint32_t seed) {
    release();
    H = h;
    I = i;
    L = l_cnt;
    gguf_type = gtype;
    const bool is_atxq = xq::atxq::is_atxq(static_cast<int>(gtype));
    const int tier_idx = is_atxq ? xq::atxq::tier_index(static_cast<int>(gtype))
                                 : xq::vxq::tier_index(static_cast<int>(gtype));
    const xq::TrellisTierSpec sp = xq::trellis_tier_spec(tier_idx);
    const int bb = 2 + 4 * sp.qtr_bytes;
    const int nb_H = H >> 7;
    const int nb_I = I >> 7;
    const size_t gu_bytes = static_cast<size_t>(2 * I) * static_cast<size_t>(nb_H) * static_cast<size_t>(bb);
    const size_t dn_bytes = static_cast<size_t>(H) * static_cast<size_t>(nb_I) * static_cast<size_t>(bb);
    const size_t norm_bytes = static_cast<size_t>(H) * sizeof(float);

    // Calibrate FP16 block scales so residual norm stays O(1) across 36 layers (zero NaN/Inf overflow).
    const float w_rms_expected = static_cast<float>(sp.center_u8) * 0.35f;
    const float sc_gu_target = 0.65f / (std::sqrt(static_cast<float>(H)) * std::max(1.0f, w_rms_expected));
    const float sc_dn_target = (0.35f / std::sqrt(static_cast<float>(L))) /
                               (std::sqrt(static_cast<float>(I)) * std::max(1.0f, w_rms_expected));

    // Generate 1 base canonical buffer per shape & mutate per layer on host to build 36 unique GPU layers fast!
    std::mt19937 rng(seed);
    std::vector<uint8_t> raw_gu(gu_bytes);
    std::vector<uint8_t> raw_dn(dn_bytes);
    std::vector<uint8_t> pack_gu(gu_bytes);
    std::vector<uint8_t> pack_dn(dn_bytes);
    std::vector<float> h_nw(H);

    auto fill_canonical = [&](std::vector<uint8_t>& buf, int rows, int nb, float base_sc) {
      const size_t rb = static_cast<size_t>(nb) * bb;
      // Fast xorshift32 byte fill + realistic FP16 scales
      uint32_t st = rng();
      uint32_t* p32 = reinterpret_cast<uint32_t*>(buf.data());
      const size_t n32 = buf.size() / 4;
      for (size_t k = 0; k < n32; ++k) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        p32[k] = st;
      }
      for (int r = 0; r < rows; ++r) {
        uint8_t* rowp = buf.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
          st ^= st << 13; st ^= st >> 17; st ^= st << 5;
          const float jitter = 0.75f + 0.50f * static_cast<float>(st & 0xFFFFu) / 65535.0f;
          const uint16_t h16 = xq::f32_to_f16(base_sc * jitter);
          xq::wr_u16_le(rowp + static_cast<size_t>(b) * bb, h16);
        }
      }
    };

    d_norm_w.resize(L, nullptr);
    d_w_gu.resize(L, nullptr);
    d_w_dn.resize(L, nullptr);
    h_descs.resize(L);

    // Build 4 distinct packed templates and cycle them into L distinct device allocations
    // (every layer gets its OWN distinct VRAM allocation so L2 never artificially caches weights across layers!).
    const int n_unique = std::min(L, 4);
    std::vector<std::vector<uint8_t>> tpl_gu(n_unique);
    std::vector<std::vector<uint8_t>> tpl_dn(n_unique);
    std::vector<std::vector<float>> tpl_nw(n_unique);
    for (int u = 0; u < n_unique; ++u) {
      fill_canonical(raw_gu, 2 * I, nb_H, sc_gu_target);
      fill_canonical(raw_dn, H, nb_I, sc_dn_target);
      tpl_gu[u].resize(gu_bytes);
      tpl_dn[u].resize(dn_bytes);
      const std::pair<const uint8_t*, int> gu_seg[1] = {{raw_gu.data(), 2 * I}};
      const std::pair<const uint8_t*, int> dn_seg[1] = {{raw_dn.data(), H}};
      if (is_atxq) {
        axd::kern::xq_gpu::pack_atxq_concat_aligned(gtype, gu_seg, static_cast<size_t>(nb_H) * bb, tpl_gu[u].data(), nb_H);
        axd::kern::xq_gpu::pack_atxq_concat_aligned(gtype, dn_seg, static_cast<size_t>(nb_I) * bb, tpl_dn[u].data(), nb_I);
      } else {
        axd::kern::xq_gpu::pack_vxq2_concat_qp(gtype, gu_seg, static_cast<size_t>(nb_H) * bb, tpl_gu[u].data(), nb_H);
        axd::kern::xq_gpu::pack_vxq2_concat_qp(gtype, dn_seg, static_cast<size_t>(nb_I) * bb, tpl_dn[u].data(), nb_I);
      }
      tpl_nw[u].resize(H);
      std::uniform_real_distribution<float> dist_nw(0.85f, 1.15f);
      for (int c = 0; c < H; ++c) tpl_nw[u][c] = dist_nw(rng);
    }

    total_weight_bytes = 0;
    for (int l = 0; l < L; ++l) {
      const int u = l % n_unique;
      BENCH_CU_CK(cudaMalloc(&d_norm_w[l], norm_bytes));
      BENCH_CU_CK(cudaMalloc(&d_w_gu[l], gu_bytes));
      BENCH_CU_CK(cudaMalloc(&d_w_dn[l], dn_bytes));
      BENCH_CU_CK(cudaMemcpy(d_norm_w[l], tpl_nw[u].data(), norm_bytes, cudaMemcpyHostToDevice));
      BENCH_CU_CK(cudaMemcpy(d_w_gu[l], tpl_gu[u].data(), gu_bytes, cudaMemcpyHostToDevice));
      BENCH_CU_CK(cudaMemcpy(d_w_dn[l], tpl_dn[u].data(), dn_bytes, cudaMemcpyHostToDevice));

      PersistentFfnLayerDesc d{};
      d.norm_w = d_norm_w[l];
      d.w_gate_up = d_w_gu[l];
      d.w_down = d_w_dn[l];
      d.gate_scale2 = 1.0f;
      d.up_scale2 = 1.0f;
      d.down_scale2 = 1.0f;
      d.rms_eps = 1e-6f;
      h_descs[l] = d;
      total_weight_bytes += gu_bytes + dn_bytes + norm_bytes;
    }
    BENCH_CU_CK(cudaMalloc(&d_descs, static_cast<size_t>(L) * sizeof(PersistentFfnLayerDesc)));
    BENCH_CU_CK(cudaMemcpy(d_descs, h_descs.data(),
                           static_cast<size_t>(L) * sizeof(PersistentFfnLayerDesc),
                           cudaMemcpyHostToDevice));
  }

  void release() {
    for (auto* p : d_norm_w) if (p) (void)cudaFree(p);
    for (auto* p : d_w_gu) if (p) (void)cudaFree(p);
    for (auto* p : d_w_dn) if (p) (void)cudaFree(p);
    if (d_descs) (void)cudaFree(d_descs);
    d_norm_w.clear();
    d_w_gu.clear();
    d_w_dn.clear();
    h_descs.clear();
    d_descs = nullptr;
    total_weight_bytes = 0;
  }

  ~LayerStackDevice() { release(); }
};

struct ParityStats {
  double max_abs_err = 0.0;
  double rel_l2 = 0.0;
  bool all_finite = true;
};

ParityStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
  ParityStats s{};
  double sum_r2 = 0.0, sum_d2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
      s.all_finite = false;
      return s;
    }
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    const double d = std::abs(r - g);
    if (d > s.max_abs_err) s.max_abs_err = d;
    sum_r2 += r * r;
    sum_d2 += d * d;
  }
  s.rel_l2 = (sum_r2 > 1e-30) ? (std::sqrt(sum_d2) / std::sqrt(sum_r2)) : std::sqrt(sum_d2);
  return s;
}

template <typename Fn>
void measure_ms(cudaStream_t stream, int warmup, int reps, Fn&& fn, double& out_best_ms, double& out_med_ms) {
  cudaEvent_t ev0, ev1;
  BENCH_CU_CK(cudaEventCreate(&ev0));
  BENCH_CU_CK(cudaEventCreate(&ev1));
  for (int i = 0; i < warmup; ++i) fn();
  BENCH_CU_CK(cudaStreamSynchronize(stream));

  std::vector<double> samples(reps);
  for (int r = 0; r < reps; ++r) {
    BENCH_CU_CK(cudaEventRecord(ev0, stream));
    fn();
    BENCH_CU_CK(cudaEventRecord(ev1, stream));
    BENCH_CU_CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    BENCH_CU_CK(cudaEventElapsedTime(&ms, ev0, ev1));
    samples[r] = static_cast<double>(ms);
  }
  std::sort(samples.begin(), samples.end());
  out_best_ms = samples.front();
  out_med_ms = samples[samples.size() / 2];
  BENCH_CU_CK(cudaEventDestroy(ev0));
  BENCH_CU_CK(cudaEventDestroy(ev1));
}

// ---- Section 1: Hardware Roofline & Launch Overhead Probe ----

struct HwRoofline {
  int sm_count = 0;
  size_t l2_bytes = 0;
  double peak_gbs = 0.0;
  double d2d_memcpy_gbs = 0.0;
  double d2d_kernel_gbs = 0.0;
  double read_only_gbs = 0.0;
  double launch_us = 0.0;
  double graph_node_us = 0.0;
  double barrier_us = 0.0;
};

HwRoofline probe_hardware_roofline(cudaStream_t stream) {
  HwRoofline hw{};
  cudaDeviceProp prop{};
  BENCH_CU_CK(cudaGetDeviceProperties(&prop, 0));
  hw.sm_count = prop.multiProcessorCount;
  hw.l2_bytes = static_cast<size_t>(prop.l2CacheSize);
  int mem_clk_khz = 0, bus_bits = 0;
  BENCH_CU_CK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
  BENCH_CU_CK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
  hw.peak_gbs = 2.0 * static_cast<double>(mem_clk_khz) * 1e3 * (static_cast<double>(bus_bits) / 8.0) / 1e9;

  std::printf("=== [1] Local GPU Hardware Roofline & Overhead Probes ===\n");
  std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2, %.1f GB/s theoretical peak)\n",
              prop.name, prop.major, prop.minor, hw.sm_count,
              static_cast<double>(hw.l2_bytes) / (1024.0 * 1024.0), hw.peak_gbs);

  // Measure real D2D copy & read-only streaming bandwidth on 256 MiB buffers.
  const size_t nbytes = 256ull << 20;
  const size_t n_u4 = nbytes / sizeof(uint4);
  uint4 *d_a = nullptr, *d_b = nullptr;
  uint32_t* d_sink = nullptr;
  BENCH_CU_CK(cudaMalloc(&d_a, nbytes));
  BENCH_CU_CK(cudaMalloc(&d_b, nbytes));
  BENCH_CU_CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
  BENCH_CU_CK(cudaMemsetAsync(d_a, 0x5A, nbytes, stream));
  BENCH_CU_CK(cudaMemsetAsync(d_b, 0x00, nbytes, stream));

  double best_ms = 0.0, med_ms = 0.0;
  measure_ms(stream, 3, 11, [&]() {
    BENCH_CU_CK(cudaMemcpyAsync(d_b, d_a, nbytes, cudaMemcpyDeviceToDevice, stream));
  }, best_ms, med_ms);
  hw.d2d_memcpy_gbs = (2.0 * static_cast<double>(nbytes) / 1e9) / (best_ms / 1e3);

  const int bw_grid = hw.sm_count * 8;
  measure_ms(stream, 3, 11, [&]() {
    k_d2d_copy_u4<<<bw_grid, 256, 0, stream>>>(d_a, d_b, n_u4);
  }, best_ms, med_ms);
  hw.d2d_kernel_gbs = (2.0 * static_cast<double>(nbytes) / 1e9) / (best_ms / 1e3);

  measure_ms(stream, 3, 11, [&]() {
    k_stream_read_u4<<<bw_grid, 256, 0, stream>>>(d_a, d_sink, n_u4);
  }, best_ms, med_ms);
  hw.read_only_gbs = (static_cast<double>(nbytes) / 1e9) / (best_ms / 1e3);

  BENCH_CU_CK(cudaFree(d_a));
  BENCH_CU_CK(cudaFree(d_b));
  BENCH_CU_CK(cudaFree(d_sink));

  // Measure empty-kernel launch overhead (144 launches = 36 layers x 4 kernels) vs CUDA Graph vs 72 atomic barriers.
  constexpr int kOps = 144;
  measure_ms(stream, 5, 15, [&]() {
    for (int i = 0; i < kOps; ++i) k_empty_noop<<<1, 32, 0, stream>>>();
  }, best_ms, med_ms);
  hw.launch_us = (med_ms * 1e3) / kOps;

  cudaGraph_t gr = nullptr;
  cudaGraphExec_t gre = nullptr;
  BENCH_CU_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < kOps; ++i) k_empty_noop<<<1, 32, 0, stream>>>();
  BENCH_CU_CK(cudaStreamEndCapture(stream, &gr));
  BENCH_CU_CK(cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0));
  measure_ms(stream, 5, 15, [&]() {
    BENCH_CU_CK(cudaGraphLaunch(gre, stream));
  }, best_ms, med_ms);
  hw.graph_node_us = (med_ms * 1e3) / kOps;
  BENCH_CU_CK(cudaGraphExecDestroy(gre));
  BENCH_CU_CK(cudaGraphDestroy(gr));

  PersistentBarrierState* d_bar = nullptr;
  BENCH_CU_CK(cudaMalloc(&d_bar, sizeof(PersistentBarrierState)));
  BENCH_CU_CK(cudaMemsetAsync(d_bar, 0, sizeof(PersistentBarrierState), stream));
  int max_bps = 0;
  BENCH_CU_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, k_barrier_probe, 128, 0));
  const int bar_ctas = std::min(max_bps, 4) * hw.sm_count;
  constexpr int kBars = 72;  // 2 barriers/layer * 36 layers
  measure_ms(stream, 5, 15, [&]() {
    k_barrier_probe<<<bar_ctas, 128, 0, stream>>>(d_bar, kBars);
  }, best_ms, med_ms);
  hw.barrier_us = (med_ms * 1e3) / kBars;
  BENCH_CU_CK(cudaFree(d_bar));

  std::printf("Measured D2D cudaMemcpy : %.1f GB/s (%.1f%% of %.1f GB/s peak)\n",
              hw.d2d_memcpy_gbs, 100.0 * hw.d2d_memcpy_gbs / hw.peak_gbs, hw.peak_gbs);
  std::printf("Measured D2D Kernel u4  : %.1f GB/s (%.1f%% of peak)\n",
              hw.d2d_kernel_gbs, 100.0 * hw.d2d_kernel_gbs / hw.peak_gbs);
  std::printf("Measured Read-Only u4   : %.1f GB/s (%.1f%% of peak)\n",
              hw.read_only_gbs, 100.0 * hw.read_only_gbs / hw.peak_gbs);
  std::printf("Launch overhead (144x)  : %.2f us/launch (%.3f ms / 36L)\n",
              hw.launch_us, hw.launch_us * 144.0 / 1e3);
  std::printf("CUDA Graph gap  (144x)  : %.2f us/node   (%.3f ms / 36L)\n",
              hw.graph_node_us, hw.graph_node_us * 144.0 / 1e3);
  std::printf("Atomic grid bar (%d CTA): %.2f us/bar    (%.3f ms / 72 bars)\n\n",
              bar_ctas, hw.barrier_us, hw.barrier_us * 72.0 / 1e3);
  return hw;
}

// ---- Section 2: Parity Gate ----

template <int TIER_IDX, bool IS_ATXQ>
bool run_parity_case(
    const char* label, cudaStream_t stream,
    int H, int I, int L, uint32_t gtype,
    const PersistentDecodeConfig& cfg,
    double tol_max_abs, double tol_rel_l2, int repeat_calls = 1, bool bit_exact_rms = false) {
  LayerStackDevice stack;
  stack.build(H, I, L, gtype, 1337u + static_cast<uint32_t>(L * 31 + TIER_IDX * 7 + (IS_ATXQ ? 1 : 0)));

  PersistentDecodeWorkspace ws;
  BENCH_CU_CK(ws.allocate(H, I, stream));

  std::mt19937 rng(4242u + static_cast<uint32_t>(H + L));
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> h_x0(H);
  for (int i = 0; i < H; ++i) h_x0[i] = nd(rng);

  float *d_x_ref = nullptr, *d_x_got = nullptr;
  BENCH_CU_CK(cudaMalloc(&d_x_ref, static_cast<size_t>(H) * sizeof(float)));
  BENCH_CU_CK(cudaMalloc(&d_x_got, static_cast<size_t>(H) * sizeof(float)));

  std::vector<float> h_ref(H), h_got(H);
  double worst_abs = 0.0, worst_rel = 0.0;
  bool ok = true;
  PersistentLaunchPlan plan{};

  for (int c = 0; c < repeat_calls; ++c) {
    BENCH_CU_CK(cudaMemcpyAsync(d_x_ref, h_x0.data(), static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, stream));
    BENCH_CU_CK(cudaMemcpyAsync(d_x_got, h_x0.data(), static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, stream));

    launch_baseline_ffn_stack<TIER_IDX, IS_ATXQ>(
        stream, stack.h_descs, H, I, cfg.is_geglu, cfg.add_unit_offset,
        d_x_ref, ws.d_gate, ws.d_up, ws.d_xq_h, ws.d_xq_i, bit_exact_rms);

    const cudaError_t lerr = axd::kern::persistent::launch_persistent_decode_ffn(
        stream, gtype, stack.d_descs, L, H, I, d_x_got, ws, cfg, &plan);
    BENCH_CU_CK(lerr);
    BENCH_CU_CK(cudaStreamSynchronize(stream));

    BENCH_CU_CK(cudaMemcpy(h_ref.data(), d_x_ref, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost));
    BENCH_CU_CK(cudaMemcpy(h_got.data(), d_x_got, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost));

    const ParityStats st = compare_vecs(h_ref, h_got);
    worst_abs = std::max(worst_abs, st.max_abs_err);
    worst_rel = std::max(worst_rel, st.rel_l2);
    if (!st.all_finite || st.max_abs_err > tol_max_abs || st.rel_l2 > tol_rel_l2) ok = false;
  }

  std::printf("[%s] %-42s H=%4d I=%5d L=%2d CTAs=%3d(max=%3d) sk=%d | max_abs=%.3e rel_l2=%.3e\n",
              ok ? "PASS" : "FAIL", label, H, I, L, plan.grid_ctas, plan.max_resident_ctas, plan.down_sk,
              worst_abs, worst_rel);

  BENCH_CU_CK(cudaFree(d_x_ref));
  BENCH_CU_CK(cudaFree(d_x_got));
  ws.release();
  return ok;
}

int run_all_parity_tests(cudaStream_t stream) {
  std::printf("=== [2] Multi-Shape / Multi-Tier Parity & Fail-Closed Gate ===\n");
  int failures = 0;

  auto check = [&](bool b) { if (!b) ++failures; };

  // (A) BIT-EXACT 0.000e+00 PROOF across L=1, L=4, L=36 (proves zero barrier/coherency/indexing bugs!).
  {
    PersistentDecodeConfig c{};
    c.deterministic_down = true;
    check(run_parity_case<3, true>("BIT-EXACT ATXQ_T2 L=1  det=1 staticQ ", stream, 4096, 12288,  1, xq::atxq::kATXQ_T2, c, 0.0, 0.0, 1, true));
    check(run_parity_case<3, true>("BIT-EXACT ATXQ_T2 L=4  det=1 3x-rep  ", stream, 4096, 12288,  4, xq::atxq::kATXQ_T2, c, 0.0, 0.0, 3, true));
    check(run_parity_case<3, true>("BIT-EXACT ATXQ_T2 L=36 det=1 Qwen3-8B", stream, 4096, 12288, 36, xq::atxq::kATXQ_T2, c, 0.0, 0.0, 1, true));
    check(run_parity_case<7, true>("BIT-EXACT ATXQ_T4 L=36 det=1 Qwen3-8B", stream, 4096, 12288, 36, xq::atxq::kATXQ_T4, c, 0.0, 0.0, 1, true));
    check(run_parity_case<3, false>("BIT-EXACT VXQ_T2  L=36 det=1 Qwen3-8B", stream, 4096, 12288, 36, xq::vxq::kVXQ_T2, c, 0.0, 0.0, 1, true));
    c.use_dynamic_queue = true;
    check(run_parity_case<3, true>("BIT-EXACT ATXQ_T2 L=36 det=1 dynQ=1  ", stream, 4096, 12288, 36, xq::atxq::kATXQ_T2, c, 0.0, 0.0, 1, true));
    c.use_dynamic_queue = false;
    c.is_geglu = true;
    c.add_unit_offset = true;
    check(run_parity_case<5, true>("BIT-EXACT ATXQ_T3 L=4  GeGLU unit+1  ", stream, 4096, 12288,  4, xq::atxq::kATXQ_T3, c, 0.0, 0.0, 1, true));
    c.is_geglu = false;
    c.add_unit_offset = false;
    c.sm_count_override = 14;
    check(run_parity_case<3, true>("BIT-EXACT ATXQ_T2 H=2048 L=4 SM=14   ", stream, 2048,  6144,  4, xq::atxq::kATXQ_T2, c, 0.0, 0.0, 2, true));
  }

  // (B) Non-deterministic Split-K (`det=0`) vs wide 1024-thread RMSNorm baseline (1-ULP FP32 sum order + INT8 tie flips).
  {
    PersistentDecodeConfig c{};
    c.deterministic_down = false;
    check(run_parity_case<3, true>("ATXQ_T2  L=1  SwiGLU det=0 vs wide1024", stream, 4096, 12288,  1, xq::atxq::kATXQ_T2, c, 5e-4, 2e-4));
    check(run_parity_case<7, true>("ATXQ_T4  L=1  SwiGLU det=0 vs wide1024", stream, 4096, 12288,  1, xq::atxq::kATXQ_T4, c, 5e-4, 2e-4));
    check(run_parity_case<3, false>("VXQ_T2   L=1  SwiGLU det=0 vs wide1024", stream, 4096, 12288,  1, xq::vxq::kVXQ_T2, c, 5e-4, 2e-4));
    check(run_parity_case<7, false>("VXQ_T4   L=1  SwiGLU det=0 vs wide1024", stream, 4096, 12288,  1, xq::vxq::kVXQ_T4, c, 5e-4, 2e-4));
    check(run_parity_case<3, true>("ATXQ_T2  L=36 SwiGLU det=0 vs wide1024", stream, 4096, 12288, 36, xq::atxq::kATXQ_T2, c, 1e-2, 2e-3));
    check(run_parity_case<7, true>("ATXQ_T4  L=36 SwiGLU det=0 vs wide1024", stream, 4096, 12288, 36, xq::atxq::kATXQ_T4, c, 1e-2, 2e-3));
    check(run_parity_case<3, false>("VXQ_T2   L=36 SwiGLU det=0 vs wide1024", stream, 4096, 12288, 36, xq::vxq::kVXQ_T2, c, 1e-2, 2e-3));
  }

  // Fail-closed API validation checks.
  {
    PersistentDecodeWorkspace ws;
    const bool neg_bad_shape = (ws.allocate(4000, 12288, stream) == cudaErrorInvalidValue);
    BENCH_CU_CK(ws.allocate(4096, 12288, stream));
    const bool neg_null = (axd::kern::persistent::launch_persistent_decode_ffn(
                               stream, xq::atxq::kATXQ_T2, nullptr, 1, 4096, 12288, nullptr, ws) ==
                           cudaErrorInvalidValue);
    const bool neg_type = (axd::kern::persistent::launch_persistent_decode_ffn(
                               stream, 999u, reinterpret_cast<const PersistentFfnLayerDesc*>(1), 1,
                               4096, 12288, reinterpret_cast<float*>(1), ws) == cudaErrorNotSupported);
    const bool neg_ok = neg_bad_shape && neg_null && neg_type;
    std::printf("[%s] Fail-closed guard checks (unaligned=%d, null=%d, bad_type=%d)\n",
                neg_ok ? "PASS" : "FAIL", neg_bad_shape ? 1 : 0, neg_null ? 1 : 0, neg_type ? 1 : 0);
    check(neg_ok);
    ws.release();
  }

  std::printf("Parity Gate Summary: %d failure(s)\n\n", failures);
  return failures;
}

// ---- Section 3: Controlled A/B Roofline Benchmark ----

template <int TIER_IDX, bool IS_ATXQ>
void run_roofline_bench_case(
    const char* label, cudaStream_t stream, const HwRoofline& hw,
    int H, int I, int L, uint32_t gtype, const PersistentDecodeConfig& cfg) {
  LayerStackDevice stack;
  stack.build(H, I, L, gtype, 9001u + static_cast<uint32_t>(L + TIER_IDX * 13));

  PersistentDecodeWorkspace ws;
  BENCH_CU_CK(ws.allocate(H, I, stream));

  std::mt19937 rng(777u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> h_x0(H);
  for (int i = 0; i < H; ++i) h_x0[i] = nd(rng);

  float *d_x0 = nullptr, *d_x = nullptr;
  BENCH_CU_CK(cudaMalloc(&d_x0, static_cast<size_t>(H) * sizeof(float)));
  BENCH_CU_CK(cudaMalloc(&d_x, static_cast<size_t>(H) * sizeof(float)));
  BENCH_CU_CK(cudaMemcpy(d_x0, h_x0.data(), static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
  BENCH_CU_CK(cudaMemcpy(d_x, d_x0, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice));

  const int warmup = 5;
  const int reps = 15;
  const double wt_gb = static_cast<double>(stack.total_weight_bytes) / 1e9;

  // (a) Standard multi-kernel launches (L layers x 4 separate CUDAXceed kernels)
  double multi_best = 0.0, multi_med = 0.0;
  measure_ms(stream, warmup, reps, [&]() {
    launch_baseline_ffn_stack<TIER_IDX, IS_ATXQ>(
        stream, stack.h_descs, H, I, cfg.is_geglu, cfg.add_unit_offset,
        d_x, ws.d_gate, ws.d_up, ws.d_xq_h, ws.d_xq_i);
  }, multi_best, multi_med);

  // (b) CUDA Graph replay of those exact separate kernels
  cudaGraph_t gr = nullptr;
  cudaGraphExec_t gre = nullptr;
  BENCH_CU_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_baseline_ffn_stack<TIER_IDX, IS_ATXQ>(
      stream, stack.h_descs, H, I, cfg.is_geglu, cfg.add_unit_offset,
      d_x, ws.d_gate, ws.d_up, ws.d_xq_h, ws.d_xq_i);
  BENCH_CU_CK(cudaStreamEndCapture(stream, &gr));
  BENCH_CU_CK(cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0));

  double graph_best = 0.0, graph_med = 0.0;
  measure_ms(stream, warmup, reps, [&]() {
    BENCH_CU_CK(cudaGraphLaunch(gre, stream));
  }, graph_best, graph_med);
  BENCH_CU_CK(cudaGraphExecDestroy(gre));
  BENCH_CU_CK(cudaGraphDestroy(gr));

  // (c) Single-launch SM-level Persistent Megakernel
  PersistentLaunchPlan plan{};
  double pers_best = 0.0, pers_med = 0.0;
  measure_ms(stream, warmup, reps, [&]() {
    BENCH_CU_CK(axd::kern::persistent::launch_persistent_decode_ffn(
        stream, gtype, stack.d_descs, L, H, I, d_x, ws, cfg, &plan));
  }, pers_best, pers_med);

  const double bw_multi = wt_gb / (multi_best / 1e3);
  const double bw_graph = wt_gb / (graph_best / 1e3);
  const double bw_pers  = wt_gb / (pers_best  / 1e3);
  const double pct_d2d  = 100.0 * bw_pers / hw.d2d_kernel_gbs;
  const double pct_rd   = 100.0 * bw_pers / hw.read_only_gbs;
  const double sp_multi_best = multi_best / pers_best;
  const double sp_graph_best = graph_best / pers_best;
  const double sp_multi_med  = multi_med  / pers_med;
  const double sp_graph_med  = graph_med  / pers_med;

  std::printf("--- %s (weights=%.2f MiB, CTAs=%d/%d, sk=%d, dynQ=%d) ---\n",
              label, static_cast<double>(stack.total_weight_bytes) / (1024.0 * 1024.0),
              plan.grid_ctas, plan.max_resident_ctas, plan.down_sk, cfg.use_dynamic_queue ? 1 : 0);
  std::printf("  (a) Multi-Launch (%3d k) : best=%7.3f ms  med=%7.3f ms  BW=%6.1f GB/s (%.1f%% D2D)\n",
              4 * L, multi_best, multi_med, bw_multi, 100.0 * bw_multi / hw.d2d_kernel_gbs);
  std::printf("  (b) CUDA Graph   (%3d k) : best=%7.3f ms  med=%7.3f ms  BW=%6.1f GB/s (%.1f%% D2D)\n",
              4 * L, graph_best, graph_med, bw_graph, 100.0 * bw_graph / hw.d2d_kernel_gbs);
  std::printf("  (c) Persistent   (  1 k) : best=%7.3f ms  med=%7.3f ms  BW=%6.1f GB/s (%.1f%% D2D, %.1f%% Read)\n",
              pers_best, pers_med, bw_pers, pct_d2d, pct_rd);
  std::printf("  Speedup (c) vs (a) Multi : best=%.3fx  med=%.3fx  |  vs (b) Graph : best=%.3fx  med=%.3fx\n\n",
              sp_multi_best, sp_multi_med, sp_graph_best, sp_graph_med);

  BENCH_CU_CK(cudaFree(d_x0));
  BENCH_CU_CK(cudaFree(d_x));
  ws.release();
}

template <int TIER_IDX, bool IS_ATXQ>
void run_ablation_sweep(cudaStream_t stream, const HwRoofline& hw, int H, int I, int L, uint32_t gtype) {
  std::printf("=== [4] Controlled A/B Design Ablation (ATXQ_T2 H=%d I=%d L=%d) ===\n", H, I, L);
  LayerStackDevice stack;
  stack.build(H, I, L, gtype, 5555u);
  PersistentDecodeWorkspace ws;
  BENCH_CU_CK(ws.allocate(H, I, stream));
  float* d_x = nullptr;
  BENCH_CU_CK(cudaMalloc(&d_x, static_cast<size_t>(H) * sizeof(float)));
  BENCH_CU_CK(cudaMemsetAsync(d_x, 0, static_cast<size_t>(H) * sizeof(float), stream));

  const double wt_gb = static_cast<double>(stack.total_weight_bytes) / 1e9;
  struct Variant {
    const char* name;
    bool dyn_q;
    bool det_down;
    int ctas_per_sm;
    int down_sk;
  };
  const Variant vars[] = {
      {"staticQ det=1 CTAs/SM=4             ", false, true,  4, 1},
      {"staticQ det=1 CTAs/SM=5             ", false, true,  5, 1},
      {"staticQ det=0 CTAs/SM=4 sk=4        ", false, false, 4, 4},
      {"staticQ det=0 CTAs/SM=5 sk=2        ", false, false, 5, 2},
      {"staticQ det=0 CTAs/SM=5 sk=4 (auto) ", false, false, 5, 0},
      {"staticQ det=0 CTAs/SM=5 sk=8        ", false, false, 5, 8},
      {"dynQ=1  det=0 CTAs/SM=5 sk=4        ", true,  false, 5, 4},
      {"dynQ=1  det=1 CTAs/SM=5             ", true,  true,  5, 1},
  };
  for (const auto& v : vars) {
    PersistentDecodeConfig cfg{};
    cfg.use_dynamic_queue = v.dyn_q;
    cfg.deterministic_down = v.det_down;
    cfg.max_ctas_per_sm = v.ctas_per_sm;
    cfg.down_sk_override = v.down_sk;
    PersistentLaunchPlan plan{};
    double best_ms = 0.0, med_ms = 0.0;
    measure_ms(stream, 3, 9, [&]() {
      BENCH_CU_CK(axd::kern::persistent::launch_persistent_decode_ffn(
          stream, gtype, stack.d_descs, L, H, I, d_x, ws, cfg, &plan));
    }, best_ms, med_ms);
    const double bw = wt_gb / (best_ms / 1e3);
    std::printf("  %-36s | CTAs=%3d/%3d sk=%2d | best=%6.3f ms med=%6.3f ms | %6.1f GB/s (%.1f%% D2D)\n",
                v.name, plan.grid_ctas, plan.max_resident_ctas, plan.down_sk, best_ms, med_ms, bw, 100.0 * bw / hw.d2d_kernel_gbs);
  }
  std::printf("\n");
  BENCH_CU_CK(cudaFree(d_x));
  ws.release();
}

}  // namespace

int main() {
  cudaStream_t stream = nullptr;
  BENCH_CU_CK(cudaStreamCreate(&stream));

  const HwRoofline hw = probe_hardware_roofline(stream);

  const int failures = run_all_parity_tests(stream);
  if (failures != 0) {
    std::fprintf(stderr, "ABORT: Parity gate FAILED with %d failure(s)!\n", failures);
    BENCH_CU_CK(cudaStreamDestroy(stream));
    return 1;
  }

  std::printf("=== [3] Controlled A/B Roofline Benchmark (Multi-Launch vs CUDA Graph vs Persistent) ===\n");
  PersistentDecodeConfig cfg{};
  run_roofline_bench_case<3, true>("Qwen3-8B ATXQ_T2  (2.125 bpw) H=4096 I=12288 L=1 ", stream, hw, 4096, 12288,  1, xq::atxq::kATXQ_T2, cfg);
  run_roofline_bench_case<3, true>("Qwen3-8B ATXQ_T2  (2.125 bpw) H=4096 I=12288 L=4 ", stream, hw, 4096, 12288,  4, xq::atxq::kATXQ_T2, cfg);
  run_roofline_bench_case<3, true>("Qwen3-8B ATXQ_T2  (2.125 bpw) H=4096 I=12288 L=36", stream, hw, 4096, 12288, 36, xq::atxq::kATXQ_T2, cfg);
  run_roofline_bench_case<7, true>("Qwen3-8B ATXQ_T4  (4.125 bpw) H=4096 I=12288 L=36", stream, hw, 4096, 12288, 36, xq::atxq::kATXQ_T4, cfg);
  run_roofline_bench_case<3, false>("Qwen3-8B VXQ_T2   (2.125 bpw) H=4096 I=12288 L=36", stream, hw, 4096, 12288, 36, xq::vxq::kVXQ_T2, cfg);
  run_roofline_bench_case<3, true>("Compact  ATXQ_T2  (2.125 bpw) H=2048 I=6144  L=36", stream, hw, 2048,  6144, 36, xq::atxq::kATXQ_T2, cfg);

  run_ablation_sweep<3, true>(stream, hw, 4096, 12288, 36, xq::atxq::kATXQ_T2);

  BENCH_CU_CK(cudaStreamDestroy(stream));
  return 0;
}
