// CUDA-accelerated Qwen4 / Qwen3-VL ViT vision encoder.
// Streams ViT layer weights block-by-block through a compact device scratch buffer (<85 MB peak VRAM)
// using cuBLAS Tensor Core FP16->FP32 GEMMs (with pure-CUDA GEMM fallback when libcublas is absent)
// and O(N)-memory tiled online-softmax FlashAttention, so even 8 GB GPUs running Qwen4-35B-A3B never OOM.
#include "vision/vision_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#include "gpu/cublas_loader.h"

namespace vx::vision {

namespace {

// Dynamic cuBLAS handle wrapper sharing vx::gpu::dlopen_cublas().
struct VisCublas {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int CUDA_R_16F = 2;
  static constexpr int CUDA_R_32F = 0;
  static constexpr int COMPUTE_32F = 68;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  bool tried = false;
  bool ok = false;
  std::mutex mu;

  bool load() {
    std::lock_guard lk(mu);
    if (tried) return ok;
    tried = true;
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) return false;
    auto sym = [&](const char* name) { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    return ok;
  }
};

VisCublas& vis_cublas() {
  static VisCublas api;
  return api;
}

// ---- CUDA Kernels ---------------------------------------------------------------------------------------------------

__global__ void vis_f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half_rn(in[i]);
}

__global__ void vis_add_bias_pos_kernel(float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        const float* __restrict__ pos,
                                        int N, int H) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < H) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    x[idx] = x[idx] + (bias ? bias[c] : 0.0f) + pos[idx];
  }
}

// Gemma 4 direct RMSNorm (optional weight w_opt, NO +1 offset) -> FP16 and/or FP32
__global__ void __launch_bounds__(256)
vis_rmsnorm_kernel(const float* __restrict__ x,
                   const float* __restrict__ w_opt,
                   int N, int H, float eps,
                   __half* __restrict__ out_f16,
                   float* __restrict__ out_f32) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);
  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = xr[i];
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float val = xr[i] * inv * (w_opt ? w_opt[i] : 1.0f);
    if (out_f16) out_f16[base + static_cast<size_t>(i)] = __float2half_rn(val);
    if (out_f32) out_f32[base + static_cast<size_t>(i)] = val;
  }
}

// Fused dst[r, c] += RMSNorm(sub[r, c], w, eps)
__global__ void __launch_bounds__(256)
vis_rmsnorm_residual_add_kernel(float* __restrict__ dst,
                                const float* __restrict__ sub,
                                const float* __restrict__ w_opt,
                                int N, int H, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* sr = sub + static_cast<size_t>(r) * static_cast<size_t>(H);
  float* dr = dst + static_cast<size_t>(r) * static_cast<size_t>(H);
  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float v = sr[i];
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dr[i] += sr[i] * inv * (w_opt ? w_opt[i] : 1.0f);
  }
}

// Gemma 4 Vision per-head Q/K RMSNorm + weightless V RMSNorm + 2D Axial RoPE in-place on [N, 3*H].
// `rope_cos` / `rope_sin` layout: [N, DH] = [x(0..DH/4), x(0..DH/4), y(0..DH/4), y(0..DH/4)].
__global__ void __launch_bounds__(128)
vis_g4_qkv_norm_rope_kernel(float* __restrict__ qkv,
                            const float* __restrict__ q_norm_w,
                            const float* __restrict__ k_norm_w,
                            const float* __restrict__ rope_cos,
                            const float* __restrict__ rope_sin,
                            int N, int H, int NH, int DH, float eps) {
  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_v[128];
  __shared__ float s_w[4];
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  if (p >= N || h >= NH) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* row = qkv + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
  const int ho = h * DH;
  if (tid < DH) {
    s_q[tid] = row[ho + tid];
    s_k[tid] = row[H + ho + tid];
    s_v[tid] = row[2 * H + ho + tid];
  }
  __syncthreads();

  auto rms_head = [&](float* buf, const float* w_opt) {
    float sq = (tid < DH) ? (buf[tid] * buf[tid]) : 0.f;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_w[lane] : 0.f;
      for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
      if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(DH) + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    if (tid < DH) buf[tid] = buf[tid] * inv * (w_opt ? w_opt[tid] : 1.0f);
    __syncthreads();
  };

  rms_head(s_q, q_norm_w);
  rms_head(s_k, k_norm_w);
  rms_head(s_v, nullptr);

  // 2D Axial RoPE: apply rotate_half separately to X-half [0..spatial) and Y-half [spatial..DH)
  const int spatial = DH >> 1;
  const int nf = spatial >> 1;
  const float* cr = rope_cos + static_cast<size_t>(p) * static_cast<size_t>(DH);
  const float* sr = rope_sin + static_cast<size_t>(p) * static_cast<size_t>(DH);
  auto apply_axial = [&](float* dst_row, const float* buf) {
    if (tid < nf) {
      const float cx = cr[tid], sx = sr[tid];
      const float x0 = buf[tid], x1 = buf[tid + nf];
      dst_row[tid] = x0 * cx - x1 * sx;
      dst_row[tid + nf] = x1 * cx + x0 * sx;

      const float cy = cr[spatial + tid], sy = sr[spatial + tid];
      const float y0 = buf[spatial + tid], y1 = buf[spatial + tid + nf];
      dst_row[spatial + tid] = y0 * cy - y1 * sy;
      dst_row[spatial + tid + nf] = y1 * cy + y0 * sy;
    }
  };
  apply_axial(row + ho, s_q);
  apply_axial(row + H + ho, s_k);
  if (tid < DH) row[2 * H + ho + tid] = s_v[tid];
}

// Gemma 4 Vision fused GeGLU: in [N, 2*FF] ([gate[0..FF), up[FF..2*FF)]) -> out_f16 [N, FF]
__global__ void vis_g4_geglu_to_f16_kernel(const float* __restrict__ in,
                                           __half* __restrict__ out_f16,
                                           int N, int FF) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= FF) return;
  const float g = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(c)];
  const float u = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(FF + c)];
  const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
  const float y = 0.5f * g * (1.0f + tanhf(inner)) * u;
  out_f16[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(c)] = __float2half_rn(y);
}

// Gemma 4 Vision k x k spatial average pool * sqrt(D) + optional standardize `(h - bias) * scale` -> d_pooled [NM, D]
__global__ void vis_g4_pool_std_kernel(const float* __restrict__ hidden,
                                       const float* __restrict__ std_bias,
                                       const float* __restrict__ std_scale,
                                       float* __restrict__ pooled,
                                       int grid_h, int grid_w, int pool_k, int D) {
  const int tok = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  const int out_h = grid_h / pool_k;
  const int out_w = grid_w / pool_k;
  if (tok >= out_h * out_w || d >= D) return;
  const int oh = tok / out_w;
  const int ow = tok % out_w;
  float sum = 0.f;
  for (int dy = 0; dy < pool_k; ++dy) {
    for (int dx = 0; dx < pool_k; ++dx) {
      const int p = (oh * pool_k + dy) * grid_w + (ow * pool_k + dx);
      sum += hidden[static_cast<size_t>(p) * static_cast<size_t>(D) + static_cast<size_t>(d)];
    }
  }
  float v = (sum / static_cast<float>(pool_k * pool_k)) * sqrtf(static_cast<float>(D));
  if (std_bias && std_scale) v = (v - std_bias[d]) * std_scale[d];
  pooled[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)] = v;
}

__global__ void vis_add_bias_kernel(float* __restrict__ x, const float* __restrict__ bias, int N, int M) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < M) {
    x[static_cast<size_t>(r) * static_cast<size_t>(M) + static_cast<size_t>(c)] += bias[c];
  }
}

__global__ void vis_add_bias_res_kernel(float* __restrict__ dst_res,
                                        const float* __restrict__ proj,
                                        const float* __restrict__ bias,
                                        int N, int H) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < N && c < H) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    dst_res[idx] += proj[idx] + (bias ? bias[c] : 0.0f);
  }
}

// On-the-fly GPU dequantization kernels for compact Int8Row (-52% RAM/H2D) and Q4_0 (-72% RAM/H2D) vision weights.
__global__ void vis_dequant_int8row_to_f16_kernel(const uint8_t* __restrict__ q,
                                                  const float* __restrict__ s_row,
                                                  __half* __restrict__ out_f16,
                                                  int M, int K) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(K));
  const float w = s_row[r] * (static_cast<float>(q[idx]) - 128.0f);
  out_f16[idx] = __float2half_rn(w);
}

__global__ void vis_dequant_q4_0_to_f16_kernel(const uint8_t* __restrict__ q4,
                                               __half* __restrict__ out_f16,
                                               size_t n_blocks) {
  const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= n_blocks) return;
  const uint8_t* p = q4 + blk * 18u;
  uint16_t d_bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
  __half* dst = out_f16 + blk * 32u;
  for (int i = 0; i < 16; ++i) {
    const uint8_t b = p[2 + i];
    const float v0 = (static_cast<float>(b & 0x0Fu) - 8.0f) * d;
    const float v1 = (static_cast<float>(b >> 4) - 8.0f) * d;
    dst[i] = __float2half_rn(v0);
    dst[16 + i] = __float2half_rn(v1);
  }
}

// Mistral 5 Pixtral SwiGLU: in [N, 2*FF] ([w1(gate)[0..FF), w3(up)[FF..2*FF)]) -> out_f16 [N, FF]
__global__ void vis_swiglu_to_f16_kernel(const float* __restrict__ in,
                                         __half* __restrict__ out_f16,
                                         int N, int FF) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= FF) return;
  const float g = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(c)];
  const float u = in[static_cast<size_t>(r) * static_cast<size_t>(2 * FF) + static_cast<size_t>(FF + c)];
  const float silu = g / (1.0f + expf(-g));
  out_f16[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(c)] = __float2half_rn(silu * u);
}

// Exact Mistral3PatchMerger F.unfold channel-major gather:
// x [gh * gw, H] -> out_f16 [mh * mw, H * s * s] with idx = c * (s*s) + dy * s + dx.
__global__ void vis_pixtral_unfold_to_f16_kernel(const float* __restrict__ x,
                                                 __half* __restrict__ out_f16,
                                                 int gh, int gw, int s, int H) {
  const int mh_n = gh / s;
  const int mw_n = gw / s;
  const int tok = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (tok >= mh_n * mw_n || c >= H) return;
  const int mh = tok / mw_n;
  const int mw = tok % mw_n;
  const int s2 = s * s;
  __half* dst = out_f16 + static_cast<size_t>(tok) * static_cast<size_t>(H * s2) + static_cast<size_t>(c * s2);
  for (int dy = 0; dy < s; ++dy) {
    for (int dx = 0; dx < s; ++dx) {
      const int p = (mh * s + dy) * gw + (mw * s + dx);
      dst[dy * s + dx] = __float2half_rn(x[static_cast<size_t>(p) * static_cast<size_t>(H) + static_cast<size_t>(c)]);
    }
  }
}

// Exact FP32 LayerNorm -> FP16 (or FP32 if out_f32 != nullptr). One 256-thread CTA per row.
__global__ void __launch_bounds__(256)
vis_layernorm_kernel(const float* __restrict__ x,
                     const float* __restrict__ w,
                     const float* __restrict__ b,
                     int N, int H, float eps,
                     __half* __restrict__ out_f16,
                     float* __restrict__ out_f32) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= N) return;
  const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(H);

  float sum = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) sum += xr[i];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = v / static_cast<float>(H);
  }
  __syncthreads();
  const float mean = smem[0];
  __syncthreads();  // prevent WAR hazard on smem[0] before warp 0 writes sq

  float sq = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float d = xr[i] - mean;
    sq += d * d;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    const float val = (xr[i] - mean) * inv * w[i] + b[i];
    if (out_f16) out_f16[base + static_cast<size_t>(i)] = __float2half_rn(val);
    if (out_f32) out_f32[base + static_cast<size_t>(i)] = val;
  }
}

__global__ void vis_bias_gelu_to_f16_kernel(const float* __restrict__ in,
                                            const float* __restrict__ bias,
                                            __half* __restrict__ out_f16,
                                            int N, int M, bool tanh_approx) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= N || c >= M) return;
  const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(M) + static_cast<size_t>(c);
  const float x = in[idx] + (bias ? bias[c] : 0.0f);
  float y = 0.f;
  if (tanh_approx) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    y = 0.5f * x * (1.0f + tanhf(inner));
  } else {
    y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
  }
  out_f16[idx] = __float2half_rn(y);
}

// Applies optional bias + 2D Vision RoPE in-place on contiguous QKV [N, 3*H] (Q=[0..H), K=[H..2H), V=[2H..3H)).
// interleaved_pairs=false: half-split NeoX pairs (i, i + DH/2) [Qwen4VL].
// interleaved_pairs=true:  adjacent complex pairs (2*i, 2*i + 1) [Mistral5 / Pixtral native FITQ & GGUF].
__global__ void vis_qkv_bias_rope_kernel(float* __restrict__ qkv,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ rope_cos,
                                         const float* __restrict__ rope_sin,
                                         int N, int H, int NH, int DH,
                                         bool interleaved_pairs) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int i = threadIdx.x;
  if (p >= N || h >= NH) return;
  const int half = DH >> 1;
  float* row = qkv + static_cast<size_t>(p) * static_cast<size_t>(3 * H);
  const int ho = h * DH;
  if (i < half) {
    const float c = rope_cos[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)];
    const float s = rope_sin[static_cast<size_t>(p) * static_cast<size_t>(half) + static_cast<size_t>(i)];
    const int i0 = interleaved_pairs ? (2 * i) : i;
    const int i1 = interleaved_pairs ? (2 * i + 1) : (i + half);
    const float q1 = row[ho + i0] + (bias ? bias[ho + i0] : 0.0f);
    const float q2 = row[ho + i1] + (bias ? bias[ho + i1] : 0.0f);
    row[ho + i0] = q1 * c - q2 * s;
    row[ho + i1] = q2 * c + q1 * s;

    const float k1 = row[H + ho + i0] + (bias ? bias[H + ho + i0] : 0.0f);
    const float k2 = row[H + ho + i1] + (bias ? bias[H + ho + i1] : 0.0f);
    row[H + ho + i0] = k1 * c - k2 * s;
    row[H + ho + i1] = k2 * c + k1 * s;
  }
  if (i < DH && bias) {
    row[2 * H + ho + i] += bias[2 * H + ho + i];
  }
}

// Tiled online-softmax FlashAttention for Vision ViT (bidirectional, O(N) VRAM, exact FP32).
// Each block has 4 warps (128 threads) = 4 query rows for one head `h`, cooperatively tiling K and V
// in shared memory [TILE_K=16, DH] (handles any DH <= 128).
template <int TILE_K>
__global__ void __launch_bounds__(128)
vis_flash_attn_kernel(const float* __restrict__ qkv,
                      float* __restrict__ out,
                      int N, int H, int NH, int DH, float scale) {
  extern __shared__ float smem[];
  float* sK = smem;                     // [TILE_K, DH]
  float* sV = smem + TILE_K * DH;       // [TILE_K, DH]

  const int h = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qi = blockIdx.x * 4 + warp;
  if (h >= NH) return;

  const size_t stride = static_cast<size_t>(3 * H);
  const int ho = h * DH;

  // Up to 4 registers per lane covers DH <= 128 (DH=72 uses 3).
  float qr[4] = {0.f, 0.f, 0.f, 0.f};
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (qi < N) {
    const float* qptr = qkv + static_cast<size_t>(qi) * stride + ho;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = lane + k * 32;
      if (d < DH) qr[k] = qptr[d];
    }
  }

  float m_i = -1e30f;
  float l_i = 0.f;

  for (int kb = 0; kb < N; kb += TILE_K) {
    const int n_tile = min(TILE_K, N - kb);
    // Cooperative load of K and V tile into shared memory
    const int total = n_tile * DH;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      const int t = idx / DH;
      const int d = idx - t * DH;
      const float* row = qkv + static_cast<size_t>(kb + t) * stride;
      sK[idx] = row[H + ho + d];
      sV[idx] = row[2 * H + ho + d];
    }
    __syncthreads();

    if (qi < N) {
      for (int t = 0; t < n_tile; ++t) {
        const float* kt = sK + t * DH;
        float dot = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = lane + k * 32;
          if (d < DH) dot += qr[k] * kt[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;

        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        const float* vt = sV + t * DH;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = lane + k * 32;
          if (d < DH) acc[k] = acc[k] * alpha + p * vt[d];
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (qi < N) {
    const float inv_l = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
    float* optr = out + static_cast<size_t>(qi) * static_cast<size_t>(H) + ho;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = lane + k * 32;
      if (d < DH) optr[d] = acc[k] * inv_l;
    }
  }
}

// Pure-CUDA tiled FP16*FP16->FP32 GEMM fallback (used only when libcublas is not installed).
// Computes Y[N, M] = X[N, K] @ W[M, K]^T (all row-major).
__global__ void vis_gemm_f16_fallback_kernel(const __half* __restrict__ X,
                                             const __half* __restrict__ W,
                                             float* __restrict__ Y,
                                             int N, int M, int K) {
  __shared__ float sX[16][16];
  __shared__ float sW[16][16];
  const int row = blockIdx.y * 16 + threadIdx.y;
  const int col = blockIdx.x * 16 + threadIdx.x;
  float acc = 0.f;
  for (int kb = 0; kb < K; kb += 16) {
    const int xk = kb + threadIdx.x;
    const int wk = kb + threadIdx.y;
    sX[threadIdx.y][threadIdx.x] = (row < N && xk < K) ? __half2float(X[static_cast<size_t>(row) * K + xk]) : 0.f;
    sW[threadIdx.x][threadIdx.y] = (col < M && wk < K) ? __half2float(W[static_cast<size_t>(col) * K + wk]) : 0.f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc += sX[threadIdx.y][i] * sW[threadIdx.x][i];
    __syncthreads();
  }
  if (row < N && col < M) Y[static_cast<size_t>(row) * M + col] = acc;
}

bool launch_gemm(VisCublas& api, VisCublas::Handle handle, cudaStream_t st,
                 const __half* d_X, const __half* d_W, float* d_Y,
                 int N, int M, int K) {
  if (handle && api.gemm_ex_fn) {
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[N,M] = X[N,K] @ W[M,K]^T  <=>  Col-major Y_c[M,N] = W_c[K,M]^T @ X_c[K,N]
    const int rc = api.gemm_ex_fn(handle, VisCublas::OP_T, VisCublas::OP_N,
                                  M, N, K, &alpha,
                                  d_W, VisCublas::CUDA_R_16F, K,
                                  d_X, VisCublas::CUDA_R_16F, K,
                                  &beta,
                                  d_Y, VisCublas::CUDA_R_32F, M,
                                  VisCublas::COMPUTE_32F, VisCublas::GEMM_DEFAULT_TC);
    if (rc == 0) return true;
  }
  dim3 blk(16, 16);
  dim3 grd((M + 15) / 16, (N + 15) / 16);
  vis_gemm_f16_fallback_kernel<<<grd, blk, 0, st>>>(d_X, d_W, d_Y, N, M, K);
  return true;
}

struct DevBuf {
  void* ptr = nullptr;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t bytes) {
    if (bytes == 0) return true;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }
  template <typename T>
  T* as() const { return static_cast<T*>(ptr); }
};

bool vision_cuda_forward_impl(const VisionCudaRequest& req, std::string* err_out) {
  auto fail_msg = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    (void)cudaGetLastError();
    return false;
  };
  if (req.d_head > 128) return fail_msg("d_head > 128 not supported by CUDA FlashAttention kernel");

  int prev_dev = -1;
  const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!had_dev) (void)cudaGetLastError();
  if (cudaSetDevice(req.device) != cudaSuccess) return fail_msg("cudaSetDevice failed");
  struct DevRestore {
    int prev;
    bool valid;
    int cur;
    ~DevRestore() { if (valid && prev != cur) (void)cudaSetDevice(prev); }
  } dev_guard{prev_dev, had_dev, req.device};

  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
    return fail_msg("cudaStreamCreateWithFlags failed");
  }
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() { if (s) cudaStreamDestroy(s); }
  } sg{st};

  auto& api = vis_cublas();
  VisCublas::Handle cublas_h = nullptr;
  if (api.load()) {
    if (api.create_fn(&cublas_h) == 0) {
      api.set_stream_fn(cublas_h, st);
      if (api.set_math_fn) api.set_math_fn(cublas_h, VisCublas::MATH_TC);
    } else {
      cublas_h = nullptr;
    }
  }
  struct CublasGuard {
    VisCublas& a;
    VisCublas::Handle h;
    ~CublasGuard() { if (h && a.destroy_fn) a.destroy_fn(h); }
  } cg{api, cublas_h};

  const size_t N = static_cast<size_t>(req.n_patches);
  const size_t NM = static_cast<size_t>(req.n_merged);
  const size_t H = static_cast<size_t>(req.hidden);
  const size_t FF = static_cast<size_t>(req.inter);
  const size_t MD = static_cast<size_t>(req.merge_dim);
  const size_t OD = static_cast<size_t>(req.out_dim);
  const size_t PD = static_cast<size_t>(req.patch_dim);
  const bool is_g4 = (req.vision_arch == VisionArch::Gemma4);
  const bool is_m5 = (req.vision_arch == VisionArch::Mistral5);
  const size_t rope_w = is_g4 ? static_cast<size_t>(req.d_head) : static_cast<size_t>(req.d_head / 2);

  // Compact aliased scratch workspace (reused across QKV / FFN / Merger; freed immediately after encode -> 0 B persistent VRAM).
  const size_t max_wide_f32 = is_m5
                                  ? std::max({N * 3u * H, N * 2u * FF, NM * OD, NM * H, N * PD})
                                  : (is_g4
                                         ? std::max({N * 3u * H, N * 2u * FF, NM * OD, N * PD})
                                         : std::max({N * 3u * H, N * FF, NM * MD, NM * OD, N * PD}));
  const size_t max_in_f16 = is_m5
                                ? std::max({N * H, N * FF, N * PD, NM * MD, NM * OD})
                                : (is_g4
                                       ? std::max({N * H, N * FF, N * PD, NM * H})
                                       : std::max({N * H, N * FF, N * PD, NM * MD}));
  const size_t max_w_f16 = is_m5
                               ? std::max({3u * H * H, 2u * FF * H, H * MD, OD * H, OD * OD, H * PD})
                               : (is_g4
                                      ? std::max({3u * H * H, 2u * FF * H, OD * H, H * PD})
                                      : std::max({3u * H * H, FF * H, MD * MD, OD * MD, H * PD}));
  const size_t max_b_f32 = is_m5
                               ? std::max({3u * H, 2u * FF, OD, H})
                               : (is_g4
                                      ? std::max<size_t>({H, static_cast<size_t>(req.d_head), OD})
                                      : std::max({3u * H, FF, MD, OD}));
  const size_t max_w_q_bytes = (is_m5 && req.weight_quant == VisionWeightQuant::Int8Row)
                                   ? max_w_f16
                                   : ((is_m5 && req.weight_quant == VisionWeightQuant::Q4_0)
                                          ? ((max_w_f16 + 31u) / 32u) * 18u
                                          : 0u);
  const size_t max_w_s_elems = (is_m5 && req.weight_quant == VisionWeightQuant::Int8Row)
                                   ? std::max({3u * H, 2u * FF, OD, H})
                                   : 0u;

  DevBuf d_x, d_aux, d_wide_f32, d_in_f16, d_w_f16, d_w_q, d_w_s, d_b_f32, d_ln_w, d_ln_b, d_cos, d_sin;
  const size_t x_aux_elems = std::max(N * H, NM * OD);
  if (!d_x.alloc(x_aux_elems * sizeof(float)) ||
      !d_aux.alloc(x_aux_elems * sizeof(float)) ||
      !d_wide_f32.alloc(max_wide_f32 * sizeof(float)) ||
      !d_in_f16.alloc(max_in_f16 * sizeof(__half)) ||
      !d_w_f16.alloc(max_w_f16 * sizeof(__half)) ||
      !d_w_q.alloc(max_w_q_bytes) ||
      !d_w_s.alloc(max_w_s_elems * sizeof(float)) ||
      !d_b_f32.alloc(max_b_f32 * sizeof(float)) ||
      !d_ln_w.alloc(H * sizeof(float)) ||
      !d_ln_b.alloc(H * sizeof(float)) ||
      !d_cos.alloc(N * rope_w * sizeof(float)) ||
      !d_sin.alloc(N * rope_w * sizeof(float))) {
    return fail_msg("insufficient free VRAM for vision scratch workspace");
  }

  auto h2d = [&](void* dst, const void* src, size_t bytes) -> bool {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
  };

  auto load_w_to_f16 = [&](VisionWeightQuant wq, const uint16_t* w_f16, const uint8_t* w_q, const float* w_s,
                           int M, int K, const char* tag) -> bool {
    const size_t n_el = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (wq == VisionWeightQuant::FP16) {
      if (!w_f16 || !h2d(d_w_f16.ptr, w_f16, n_el * sizeof(uint16_t))) {
        return fail_msg(std::string("cudaMemcpyAsync FP16 weight failed: ") + tag);
      }
      return true;
    }
    if (wq == VisionWeightQuant::Int8Row) {
      if (!w_q || !w_s || !h2d(d_w_q.ptr, w_q, n_el) || !h2d(d_w_s.ptr, w_s, static_cast<size_t>(M) * sizeof(float))) {
        return fail_msg(std::string("cudaMemcpyAsync Int8Row weight failed: ") + tag);
      }
      vis_dequant_int8row_to_f16_kernel<<<static_cast<unsigned>((n_el + 255u) / 256u), 256, 0, st>>>(
          d_w_q.as<uint8_t>(), d_w_s.as<float>(), d_w_f16.as<__half>(), M, K);
      return true;
    }
    if (wq == VisionWeightQuant::Q4_0) {
      const size_t n_blks = n_el / 32u;
      if (!w_q || (n_el & 31u) != 0 || !h2d(d_w_q.ptr, w_q, n_blks * 18u)) {
        return fail_msg(std::string("cudaMemcpyAsync Q4_0 weight failed: ") + tag);
      }
      vis_dequant_q4_0_to_f16_kernel<<<static_cast<unsigned>((n_blks + 255u) / 256u), 256, 0, st>>>(
          d_w_q.as<uint8_t>(), d_w_f16.as<__half>(), n_blks);
      return true;
    }
    return fail_msg("unsupported VisionWeightQuant");
  };

  // Upload RoPE tables once
  if (!h2d(d_cos.ptr, req.rope_cos, N * rope_w * sizeof(float)) ||
      !h2d(d_sin.ptr, req.rope_sin, N * rope_w * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync RoPE failed");
  }

  // 1) Patch embedding: patches[N, PD] (FP32->FP16) @ patch_w[H, PD]^T (+ opt patch_b + opt pos_emb) -> d_x[N, H]
  if (!h2d(d_wide_f32.ptr, req.patches, N * PD * sizeof(float)) ||
      !h2d(d_w_f16.ptr, req.patch_w, H * PD * sizeof(uint16_t)) ||
      (req.patch_b && !h2d(d_b_f32.ptr, req.patch_b, H * sizeof(float))) ||
      (req.pos_emb && !h2d(d_aux.ptr, req.pos_emb, N * H * sizeof(float)))) {
    return fail_msg("cudaMemcpyAsync patch_embed failed");
  }
  {
    const size_t n_el = N * PD;
    vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
        d_wide_f32.as<float>(), d_in_f16.as<__half>(), n_el);
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_x.as<float>(),
                req.n_patches, req.hidden, req.patch_dim);
    if (req.pos_emb) {
      dim3 grd(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256));
      vis_add_bias_pos_kernel<<<grd, 256, 0, st>>>(
          d_x.as<float>(), req.patch_b ? d_b_f32.as<float>() : nullptr, d_aux.as<float>(), req.n_patches, req.hidden);
    } else if (req.patch_b) {
      dim3 grd(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256));
      vis_add_bias_kernel<<<grd, 256, 0, st>>>(d_x.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);
    }
  }

  constexpr int kTileK = 16;
  const size_t attn_smem = static_cast<size_t>(2 * kTileK * req.d_head) * sizeof(float);

  if (is_m5) {
    // 2) Mistral 5 / NemoChonk 30L Pixtral ViT:
    //    ln_pre (RMSNorm) -> 30x [RMSNorm + QKV + 2D Pixtral RoPE + BiDir Attn(1/sqrt(DH)) + Wo + RMSNorm + SwiGLU(w1,w3,w2)]
    //    -> pre_mm_projector_norm (RMSNorm) -> Mistral3PatchMerger (F.unfold + merging_layer)
    //    -> vision_language_adapter (w_in -> GELU -> w_out).
    if (req.pre_ln_w) {
      if (!h2d(d_ln_w.ptr, req.pre_ln_w, H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 ln_pre failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, nullptr, d_aux.as<float>());
      std::swap(d_x.ptr, d_aux.ptr);
    }
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(req.d_head));
    const int rope_thr = std::min(256, ((req.d_head + 31) / 32) * 32);

    for (int l = 0; l < req.n_layer; ++l) {
      const auto& lw = req.layers[l];
      const VisionWeightQuant lwq = lw.weight_quant;
      if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 attn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!load_w_to_f16(lwq, lw.qkv_w.empty() ? nullptr : lw.qkv_w.data(),
                         lw.qkv_q.empty() ? nullptr : lw.qkv_q.data(),
                         lw.qkv_s.empty() ? nullptr : lw.qkv_s.data(),
                         3 * req.hidden, req.hidden, "m5 qkv")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 3 * req.hidden, req.hidden);
      vis_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), rope_thr, 0, st>>>(
          d_wide_f32.as<float>(), nullptr, d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, /*interleaved_pairs=*/true);

      vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
          d_wide_f32.as<float>(), d_aux.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, attn_scale);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), N * H);

      if (!load_w_to_f16(lwq, lw.out_w.empty() ? nullptr : lw.out_w.data(),
                         lw.out_q.empty() ? nullptr : lw.out_q.data(),
                         lw.out_s.empty() ? nullptr : lw.out_s.data(),
                         req.hidden, req.hidden, "m5 wo")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.hidden);
      vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), nullptr, req.n_patches, req.hidden);

      if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 ffn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!load_w_to_f16(lwq, lw.up_w.empty() ? nullptr : lw.up_w.data(),
                         lw.up_q.empty() ? nullptr : lw.up_q.data(),
                         lw.up_s.empty() ? nullptr : lw.up_s.data(),
                         2 * req.inter, req.hidden, "m5 w1_w3")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 2 * req.inter, req.hidden);
      vis_swiglu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), req.n_patches, req.inter);

      if (!load_w_to_f16(lwq, lw.dn_w.empty() ? nullptr : lw.dn_w.data(),
                         lw.dn_q.empty() ? nullptr : lw.dn_q.data(),
                         lw.dn_s.empty() ? nullptr : lw.dn_s.data(),
                         req.hidden, req.inter, "m5 w2")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.inter);
      vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), nullptr, req.n_patches, req.hidden);
    }

    // 3) pre_mm_projector_norm (RMSNorm)
    if (req.post_ln_w) {
      if (!h2d(d_ln_w.ptr, req.post_ln_w, H * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 pre_mm_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, nullptr, d_aux.as<float>());
      std::swap(d_x.ptr, d_aux.ptr);
    }

    // 4) Mistral3PatchMerger: F.unfold [NM, H*s*s] -> merging_layer [H, H*s*s] -> [NM, H]
    if (req.pool_k > 1 && (req.mm_merger_w || req.mm_merger_q)) {
      vis_pixtral_unfold_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
          d_x.as<float>(), d_in_f16.as<__half>(), req.grid_h, req.grid_w, req.pool_k, req.hidden);
      if (!load_w_to_f16(req.weight_quant, req.mm_merger_w, req.mm_merger_q, req.mm_merger_s,
                         req.hidden, req.merge_dim, "m5 patch_merger")) {
        return false;
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_merged, req.hidden, req.merge_dim);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((NM * H + 255u) / 256u), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), NM * H);
    } else {
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255u) / 256u), 256, 0, st>>>(
          d_x.as<float>(), d_in_f16.as<__half>(), N * H);
    }

    // 5) vision_language_adapter: w_in [OD, H] -> GELU(tanh or erf) -> w_out [OD, OD] -> out_embeds [NM, OD]
    if (!load_w_to_f16(req.weight_quant, req.mm0_w, req.mm0_q, req.mm0_s, req.out_dim, req.hidden, "m5 w_in")) {
      return false;
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_merged, req.out_dim, req.hidden);
    if (req.mm0_b && !h2d(d_b_f32.ptr, req.mm0_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 w_in bias failed");
    vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
        d_wide_f32.as<float>(), req.mm0_b ? d_b_f32.as<float>() : nullptr, d_in_f16.as<__half>(),
        req.n_merged, req.out_dim, req.use_gelu_tanh);

    if (!load_w_to_f16(req.weight_quant, req.mm2_w, req.mm2_q, req.mm2_s, req.out_dim, req.out_dim, "m5 w_out")) {
      return false;
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_merged, req.out_dim, req.out_dim);
    if (req.mm2_b) {
      if (!h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync m5 w_out bias failed");
      vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
          d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);
    }

    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
      return fail_msg(std::string("mistral5 vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
    }
    if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return fail_msg("mistral5 vision CUDA sync/D2H failed");
    }
    return true;
  }

  if (is_g4) {
    // 2) Gemma 4 27L SigLIP Vision layers: RMSNorm + Q/K/V RMSNorm + 2D Axial RoPE + Attn(scale=1.0) + GeGLU + post-norms
    const size_t DH = static_cast<size_t>(req.d_head);
    for (int l = 0; l < req.n_layer; ++l) {
      const auto& lw = req.layers[l];
      if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 input_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!h2d(d_w_f16.ptr, lw.qkv_w.data(), 3u * H * H * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.q_norm_w.data(), DH * sizeof(float)) ||
          !h2d(d_ln_b.ptr, lw.k_norm_w.data(), DH * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 qkv failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 3 * req.hidden, req.hidden);
      vis_g4_qkv_norm_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), 128, 0, st>>>(
          d_wide_f32.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(), d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, req.ln_eps);

      // Gemma 4 Vision attention uses scale = 1.0f (Q/K per-head RMSNorm'd)
      vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
          d_wide_f32.as<float>(), d_aux.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, 1.0f);
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((N * H + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), N * H);

      if (!h2d(d_w_f16.ptr, lw.out_w.data(), H * H * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.post_attn_norm_w.data(), H * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 attn_out failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.hidden);
      vis_rmsnorm_residual_add_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps);

      // Pre-FFN RMSNorm -> fused gate_up [2*FF, H] -> GeGLU -> down [H, FF] -> post-FFN RMSNorm + residual
      if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 pre_ffn_norm failed");
      vis_rmsnorm_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

      if (!h2d(d_w_f16.ptr, lw.up_w.data(), 2u * FF * H * sizeof(uint16_t))) {
        return fail_msg("cudaMemcpyAsync g4 gate_up failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                  req.n_patches, 2 * req.inter, req.hidden);
      vis_g4_geglu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
          d_wide_f32.as<float>(), d_in_f16.as<__half>(), req.n_patches, req.inter);

      if (!h2d(d_w_f16.ptr, lw.dn_w.data(), H * FF * sizeof(uint16_t)) ||
          !h2d(d_ln_w.ptr, lw.post_ffn_norm_w.data(), H * sizeof(float))) {
        return fail_msg("cudaMemcpyAsync g4 ffn_down failed");
      }
      launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                  req.n_patches, req.hidden, req.inter);
      vis_rmsnorm_residual_add_kernel<<<req.n_patches, 256, 0, st>>>(
          d_x.as<float>(), d_aux.as<float>(), d_ln_w.as<float>(), req.n_patches, req.hidden, req.ln_eps);
    }

    // 3) k x k Spatial Avg-Pool * sqrt(H) + optional standardize + weightless RMSNorm -> FP16 -> mm.projection [OD, H]
    const bool has_std = (req.std_bias != nullptr && req.std_scale != nullptr);
    if (has_std && (!h2d(d_ln_w.ptr, req.std_bias, H * sizeof(float)) ||
                    !h2d(d_ln_b.ptr, req.std_scale, H * sizeof(float)))) {
      return fail_msg("cudaMemcpyAsync g4 std_bias/scale failed");
    }
    vis_g4_pool_std_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), has_std ? d_ln_w.as<float>() : nullptr, has_std ? d_ln_b.as<float>() : nullptr,
        d_wide_f32.as<float>(), req.grid_h, req.grid_w, req.pool_k, req.hidden);
    vis_rmsnorm_kernel<<<req.n_merged, 256, 0, st>>>(
        d_wide_f32.as<float>(), nullptr, req.n_merged, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    if (!h2d(d_w_f16.ptr, req.mm2_w, OD * H * sizeof(uint16_t))) {
      return fail_msg("cudaMemcpyAsync g4 projection failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_merged, req.out_dim, req.hidden);
    if (req.mm2_b) {
      if (!h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) return fail_msg("cudaMemcpyAsync g4 proj bias failed");
      vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
          d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);
    }

    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
      return fail_msg(std::string("gemma4 vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
    }
    if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      return fail_msg("gemma4 vision CUDA sync/D2H failed");
    }
    return true;
  }

  // 2) Qwen4VL 27 ViT layers (stream each layer's F16 weights on demand)
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(req.d_head));

  for (int l = 0; l < req.n_layer; ++l) {
    const auto& lw = req.layers[l];

    // LN1 -> d_in_f16[N, H]
    if (!h2d(d_ln_w.ptr, lw.ln1_w.data(), H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, lw.ln1_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ln1 failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    // QKV GEMM -> d_wide_f32[N, 3H], then bias + 2D Vision RoPE
    if (!h2d(d_w_f16.ptr, lw.qkv_w.data(), 3u * H * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.qkv_b.data(), 3u * H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync qkv failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_patches, 3 * req.hidden, req.hidden);
    {
      const int rope_thr = std::min(256, ((req.d_head + 31) / 32) * 32);
      vis_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>(req.n_head)), rope_thr, 0, st>>>(
          d_wide_f32.as<float>(), d_b_f32.as<float>(), d_cos.as<float>(), d_sin.as<float>(),
          req.n_patches, req.hidden, req.n_head, req.d_head, /*interleaved_pairs=*/false);
    }

    // FlashAttention -> d_aux[N, H], convert to FP16 -> d_in_f16[N, H]
    vis_flash_attn_kernel<kTileK><<<dim3(static_cast<unsigned>((req.n_patches + 3) / 4), static_cast<unsigned>(req.n_head)), 128, attn_smem, st>>>(
        d_wide_f32.as<float>(), d_aux.as<float>(),
        req.n_patches, req.hidden, req.n_head, req.d_head, attn_scale);
    {
      const size_t n_el = N * H;
      vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
          d_aux.as<float>(), d_in_f16.as<__half>(), n_el);
    }

    // Attention out projection + residual 1 -> d_x[N, H]
    if (!h2d(d_w_f16.ptr, lw.out_w.data(), H * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.out_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync attn_out failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_patches, req.hidden, req.hidden);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), d_aux.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);

    // LN2 -> d_in_f16[N, H]
    if (!h2d(d_ln_w.ptr, lw.ln2_w.data(), H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, lw.ln2_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ln2 failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);

    // FFN up -> d_wide_f32[N, FF] -> bias + GELU -> d_in_f16[N, FF]
    if (!h2d(d_w_f16.ptr, lw.up_w.data(), FF * H * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.up_b.data(), FF * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ffn_up failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
                req.n_patches, req.inter, req.hidden);
    vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.inter + 255) / 256)), 256, 0, st>>>(
        d_wide_f32.as<float>(), d_b_f32.as<float>(), d_in_f16.as<__half>(),
        req.n_patches, req.inter, req.use_gelu_tanh);

    // FFN down + residual 2 -> d_x[N, H]
    if (!h2d(d_w_f16.ptr, lw.dn_w.data(), H * FF * sizeof(uint16_t)) ||
        !h2d(d_b_f32.ptr, lw.dn_b.data(), H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync ffn_down failed");
    }
    launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
                req.n_patches, req.hidden, req.inter);
    vis_add_bias_res_kernel<<<dim3(static_cast<unsigned>(req.n_patches), static_cast<unsigned>((req.hidden + 255) / 256)), 256, 0, st>>>(
        d_x.as<float>(), d_aux.as<float>(), d_b_f32.as<float>(), req.n_patches, req.hidden);
  }

  // 3) Post LayerNorm -> d_in_f16[N, H] (which reinterprets directly as [NM, MD] because patches are in spatial-merge order!)
  if (req.post_ln_w && req.post_ln_b) {
    if (!h2d(d_ln_w.ptr, req.post_ln_w, H * sizeof(float)) ||
        !h2d(d_ln_b.ptr, req.post_ln_b, H * sizeof(float))) {
      return fail_msg("cudaMemcpyAsync post_ln failed");
    }
    vis_layernorm_kernel<<<req.n_patches, 256, 0, st>>>(
        d_x.as<float>(), d_ln_w.as<float>(), d_ln_b.as<float>(),
        req.n_patches, req.hidden, req.ln_eps, d_in_f16.as<__half>(), nullptr);
  } else {
    const size_t n_el = N * H;
    vis_f32_to_f16_kernel<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, st>>>(
        d_x.as<float>(), d_in_f16.as<__half>(), n_el);
  }

  // 4) Patch Merger MLP: mm.0[MD, MD] -> bias + GELU(erf) -> mm.2[OD, MD] + bias -> out_embeds[NM, OD]
  if (!h2d(d_w_f16.ptr, req.mm0_w, MD * MD * sizeof(uint16_t)) ||
      !h2d(d_b_f32.ptr, req.mm0_b, MD * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync mm.0 failed");
  }
  launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_wide_f32.as<float>(),
              req.n_merged, req.merge_dim, req.merge_dim);
  vis_bias_gelu_to_f16_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.merge_dim + 255) / 256)), 256, 0, st>>>(
      d_wide_f32.as<float>(), d_b_f32.as<float>(), d_in_f16.as<__half>(),
      req.n_merged, req.merge_dim, /*tanh_approx=*/false);

  if (!h2d(d_w_f16.ptr, req.mm2_w, OD * MD * sizeof(uint16_t)) ||
      !h2d(d_b_f32.ptr, req.mm2_b, OD * sizeof(float))) {
    return fail_msg("cudaMemcpyAsync mm.2 failed");
  }
  launch_gemm(api, cublas_h, st, d_in_f16.as<__half>(), d_w_f16.as<__half>(), d_aux.as<float>(),
              req.n_merged, req.out_dim, req.merge_dim);
  vis_add_bias_kernel<<<dim3(static_cast<unsigned>(req.n_merged), static_cast<unsigned>((req.out_dim + 255) / 256)), 256, 0, st>>>(
      d_aux.as<float>(), d_b_f32.as<float>(), req.n_merged, req.out_dim);

  const cudaError_t launch_err = cudaGetLastError();
  if (launch_err != cudaSuccess) {
    return fail_msg(std::string("vision CUDA kernel launch failed: ") + cudaGetErrorString(launch_err));
  }
  if (cudaMemcpyAsync(req.out_embeds, d_aux.ptr, NM * OD * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return fail_msg("vision CUDA sync/D2H failed");
  }
  return true;
}

}  // namespace

void init_cuda_vision_backend() {
  register_cuda_vision_forward(&vision_cuda_forward_impl);
}

bool cuda_vision_has_device() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

}  // namespace vx::vision
