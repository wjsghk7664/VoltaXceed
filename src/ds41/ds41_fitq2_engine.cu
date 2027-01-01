#include "ds41/ds41_fitq2_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <set>
#include <unordered_map>

#include "core/error.h"
#include "ds41/ds41_config.h"
#include "ds41/ds41_engram.h"
#include "fitq/fitq2_file.h"
#include "gpu/gpu_fitq2_moe.cuh"
#include "offload/cpu_fitq2_moe.h"
#include "serve/backend.h"
#include "spec/philox.h"
#include "spec/sampler.h"

namespace vx::ds41 {

namespace {

using namespace vx::fitq2;
using namespace vx::fitq2::gpu;

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    fail("ds41_fitq2 CUDA error in {}: {}", what, cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float d_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float d_block_sum(float v, float* sm) {
  const int tid = threadIdx.x;
  sm[tid] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s >= 1; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  return sm[0];
}

// Single-token RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w.
__global__ __launch_bounds__(256, 2) void k_ds41f2_rms_norm(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int dim, float eps) {
  __shared__ float sm[256];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = x[i];
    ss += v * v;
  }
  ss = d_block_sum(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    y[i] = x[i] * inv * (w ? w[i] : 1.0f);
  }
}

// Single-CTA RMS rsqrt over all `4 * dim` elements of `h_streams` matching canonical `ds41_kernels.cu`.
__global__ __launch_bounds__(256, 2) void k_ds41f2_mhc_rsqrt(
    const float* __restrict__ h_streams,
    float* __restrict__ rsqrt_out,
    int hc_dim,
    float eps) {
  __shared__ float sm[256];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) {
    const float v = h_streams[i];
    ss += v * v;
  }
  ss = d_block_sum(ss, sm);
  if (threadIdx.x == 0) {
    *rsqrt_out = rsqrtf(ss / static_cast<float>(hc_dim) + eps);
  }
}

// 4-stream Sinkhorn mHC pre-mix: computes `pre[4], post[4], comb[4,4]` on thread 0 (tiny 24-elem Sinkhorn!),
// then produces `x_in[dim] = sum_s pre[s] * h[s, :]` and stores `post[4], comb[16]` for post-combine.
__global__ __launch_bounds__(256, 2) void k_ds41f2_mhc_pre(
    const float* __restrict__ h_streams,  // [4, dim]
    const float* __restrict__ hc_mix,     // [24] = hc_fn @ h_flat
    const float* __restrict__ hc_rsqrt,   // [1] = rsqrt(mean(h_streams^2) + kRmsNormEps)
    const float* __restrict__ hc_base,    // [24]
    const float* __restrict__ hc_scale,   // [3]
    float* __restrict__ x_in,             // [dim]
    float* __restrict__ post_out,         // [4]
    float* __restrict__ comb_out,         // [16]
    int dim) {
  __shared__ float sm_pre[4];
  if (threadIdx.x == 0) {
    constexpr int HC = Config::kHcMult;
    constexpr float eps = Config::kHcEps;
    const float rsqrt_val = *hc_rsqrt;
    const float sc0 = hc_scale[0];
    for (int i = 0; i < HC; ++i) {
      sm_pre[i] = d_sigmoid(hc_mix[i] * rsqrt_val * sc0 + hc_base[i]) + eps;
    }
    if (blockIdx.x == 0) {
      const float sc1 = hc_scale[1], sc2 = hc_scale[2];
      float post[HC];
      float comb[HC * HC];
      for (int i = 0; i < HC; ++i) {
        post[i] = 2.0f * d_sigmoid(hc_mix[HC + i] * rsqrt_val * sc1 + hc_base[HC + i]);
      }
      // 4x4 Sinkhorn doubly-stochastic projection (20 iters) purely in thread-local registers.
      for (int r = 0; r < HC; ++r) {
        float mx = -1e30f;
        for (int c = 0; c < HC; ++c) {
          const float v = hc_mix[2 * HC + r * HC + c] * rsqrt_val * sc2 + hc_base[2 * HC + r * HC + c];
          comb[r * HC + c] = v;
          mx = fmaxf(mx, v);
        }
        float s = 0.0f;
        for (int c = 0; c < HC; ++c) {
          const float e = expf(comb[r * HC + c] - mx);
          comb[r * HC + c] = e;
          s += e;
        }
        for (int c = 0; c < HC; ++c) comb[r * HC + c] = comb[r * HC + c] / s + eps;
      }
      for (int it = 0; it < Config::kHcSinkhornIters; ++it) {
        if (it > 0) {
          for (int r = 0; r < HC; ++r) {
            float rs = eps;
            for (int c = 0; c < HC; ++c) rs += comb[r * HC + c];
            for (int c = 0; c < HC; ++c) comb[r * HC + c] /= rs;
          }
        }
        for (int c = 0; c < HC; ++c) {
          float cs = eps;
          for (int r = 0; r < HC; ++r) cs += comb[r * HC + c];
          for (int r = 0; r < HC; ++r) comb[r * HC + c] /= cs;
        }
      }
      for (int i = 0; i < HC; ++i) post_out[i] = post[i];
      for (int i = 0; i < HC * HC; ++i) comb_out[i] = comb[i];
    }
  }
  __syncthreads();

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < Config::kHcMult; ++s) {
      acc += sm_pre[s] * h_streams[static_cast<size_t>(s) * dim + i];
    }
    x_in[i] = acc;
  }
}

__global__ __launch_bounds__(256, 2) void k_ds41f2_mhc_post(
    float* __restrict__ h_streams,
    const float* __restrict__ y_block,
    const float* __restrict__ post_w,
    const float* __restrict__ comb_w,
    int dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const float h0 = h_streams[0 * dim + i];
  const float h1 = h_streams[1 * dim + i];
  const float h2 = h_streams[2 * dim + i];
  const float h3 = h_streams[3 * dim + i];
  const float yv = y_block[i];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float v = comb_w[r * 4 + 0] * h0 + comb_w[r * 4 + 1] * h1 +
                    comb_w[r * 4 + 2] * h2 + comb_w[r * 4 + 3] * h3 + post_w[r] * yv;
    h_streams[static_cast<size_t>(r) * dim + i] = v;
  }
}

// Interleaved pair RoPE on trailing `rope_dim` elements of each head (forward or inverse).
__global__ __launch_bounds__(256, 2) void k_ds41f2_rope_tail(
    float* __restrict__ x, const float* __restrict__ inv_freq,
    int n_heads, int head_dim, int rope_dim, int pos, int inverse) {
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const int half = rope_dim >> 1;
  float* tail = x + static_cast<size_t>(h) * head_dim + (head_dim - rope_dim);
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float ang = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    __sincosf(ang, &s, &c);
    if (inverse) s = -s;
    const float x0 = tail[2 * i];
    const float x1 = tail[2 * i + 1];
    tail[2 * i] = x0 * c - x1 * s;
    tail[2 * i + 1] = x0 * s + x1 * c;
  }
}

// MLA sliding-window + sink decode attention (1 CTA of 256 threads per q_head, head_dim = 512 -> 2 elems/thread).
__global__ __launch_bounds__(256, 2) void k_ds41f2_mla_attn_decode(
    const float* __restrict__ q_all,      // [n_heads, head_dim]
    const float* __restrict__ kv_cache,   // [max_ctx, head_dim]
    const float* __restrict__ attn_sink,  // [n_heads]
    float* __restrict__ o_out,            // [n_heads, head_dim]
    int n_heads, int head_dim, int start_t, int end_t) {
  __shared__ float sm_red[256];
  const int h = blockIdx.x;
  if (h >= n_heads) return;
  const int tid = threadIdx.x;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float* qr = q_all + static_cast<size_t>(h) * head_dim;

  // head_dim == 512, blockDim == 256 -> each thread holds 2 Q elements and 2 O accumulators in registers (0 B spill!).
  const float q0 = (tid < head_dim) ? qr[tid] : 0.0f;
  const float q1 = (tid + 256 < head_dim) ? qr[tid + 256] : 0.0f;

  float m_max = attn_sink[h];
  float l_sum = 1.0f;  // sink contributes exp(sink - m_max) = 1.0 initially
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (int t = start_t; t < end_t; ++t) {
    const float* kvt = kv_cache + static_cast<size_t>(t) * head_dim;
    const float k0 = (tid < head_dim) ? kvt[tid] : 0.0f;
    const float k1 = (tid + 256 < head_dim) ? kvt[tid + 256] : 0.0f;
    const float score = d_block_sum(q0 * k0 + q1 * k1, sm_red) * scale;
    const float m_new = fmaxf(m_max, score);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(score - m_new);
    l_sum = l_sum * alpha + beta;
    acc0 = acc0 * alpha + beta * k0;
    acc1 = acc1 * alpha + beta * k1;
    m_max = m_new;
  }

  float* orow = o_out + static_cast<size_t>(h) * head_dim;
  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  if (tid < head_dim) orow[tid] = acc0 * inv_l;
  if (tid + 256 < head_dim) orow[tid + 256] = acc1 * inv_l;
}

// Clamped SwiGLU (`g = min(g, limit); u = clamp(u, -limit, +limit); silu(g) * u`).
__global__ __launch_bounds__(256, 2) void k_ds41f2_clamped_swiglu(
    const float* __restrict__ g, const float* __restrict__ u,
    float* __restrict__ out, size_t n, float limit) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float gv = g[i];
    float uv = u[i];
    if (limit > 0.0f) {
      gv = fminf(gv, limit);
      uv = fmaxf(-limit, fminf(uv, limit));
    }
    out[i] = d_silu(gv) * uv;
  }
}

// DeepSeek-V4.1 sqrtsoftplus noaux_tc router (E = 384, top_k = 6, scale = 1.5).
__global__ __launch_bounds__(256, 2) void k_ds41f2_router_sqrtsoftplus(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int E, int top_k, float route_scale,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
  __shared__ float sm_scores[512];
  __shared__ float sm_biased[512];
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) {
    const float s = sqrtf(fmaxf(0.0f, d_softplus(logits[e])));
    sm_scores[e] = s;
    sm_biased[e] = s + (bias ? bias[e] : 0.0f);
  }
  __syncthreads();
  if (tid == 0) {
    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_b = -1e30f;
      for (int e = 0; e < E; ++e) {
        if (sm_biased[e] > best_b) {
          best_b = sm_biased[e];
          best_e = e;
        }
      }
      out_ids[k] = best_e;
      const float sc = sm_scores[best_e];
      out_weights[k] = sc;
      top_sum += sc;
      sm_biased[best_e] = -1e35f;
    }
    const float inv_s = route_scale / (top_sum + 1e-20f);
    for (int k = 0; k < top_k; ++k) out_weights[k] *= inv_s;
  }
}

// DeepSeek-V4.1 Engram gated stream injection (L1, L14).
__global__ __launch_bounds__(256, 2) void k_ds41f2_engram_inject(
    float* __restrict__ h_streams,        // [4, dim]
    const float* __restrict__ kv_proj,    // [(4+1)*dim]: key[4, dim] then value[dim]
    const float* __restrict__ q_weight,   // [4, dim]
    const float* __restrict__ k_weight,   // [4, dim]
    int dim, float eps) {
  __shared__ float sm_red[256];
  const int s = blockIdx.x;
  if (s >= Config::kHcMult) return;
  float* hr = h_streams + static_cast<size_t>(s) * dim;
  const float* kr = kv_proj + static_cast<size_t>(s) * dim;
  const float* vr = kv_proj + static_cast<size_t>(Config::kHcMult) * dim;
  const float* qw = q_weight + static_cast<size_t>(s) * dim;
  const float* kw = k_weight + static_cast<size_t>(s) * dim;

  float hss = 0.0f, kss = 0.0f, dot = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float hv = hr[i];
    const float kv = kr[i];
    hss += hv * hv;
    kss += kv * kv;
    dot += hv * (qw[i] * kw[i]) * kv;
  }
  const float h_rstd = rsqrtf(d_block_sum(hss, sm_red) / static_cast<float>(dim) + eps);
  const float k_rstd = rsqrtf(d_block_sum(kss, sm_red) / static_cast<float>(dim) + eps);
  const float d_tot = d_block_sum(dot, sm_red) * (h_rstd * k_rstd) * rsqrtf(static_cast<float>(dim));
  const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(d_tot), Config::kEngramClampVal)), d_tot);
  const float gate = d_sigmoid(signed_sqrt);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    hr[i] += gate * vr[i];
  }
}

__global__ __launch_bounds__(256, 2) void k_ds41f2_vec_add(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ __launch_bounds__(256, 2) void k_ds41f2_stream_mean(const float* __restrict__ h_streams, float* __restrict__ out, int dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) {
    out[i] = 0.25f * (h_streams[0 * dim + i] + h_streams[1 * dim + i] + h_streams[2 * dim + i] + h_streams[3 * dim + i]);
  }
}

std::vector<float> load_exact_f32(const Fitq2Model& f2, const TensorRecord& rec) {
  std::vector<float> v;
  f2.decode_tensor_to_fp32(rec, v, false);
  return v;
}

}  // namespace

struct Ds41Fitq2Engine::Impl {
  ResolvedDs41Paths rp;
  Ds41Fitq2Config cfg;
  VxdsShard shard;
  const Fitq2Model* f2 = nullptr;
  EngramHostRuntime engram;
  bool engram_ready = false;

  cudaStream_t stream = nullptr;
  Fitq2ActScratch scratch;
  std::vector<void*> dev_allocs;
  std::unordered_map<std::string, const uint32_t*> d_signs_cache;

  void* alloc_dev(size_t bytes) {
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, std::max<size_t>(bytes, 16u)), "ds41_fitq2.alloc_dev");
    dev_allocs.push_back(p);
    return p;
  }

  template <typename T>
  T* upload_vec(const std::vector<T>& v) {
    T* p = static_cast<T*>(alloc_dev(v.size() * sizeof(T)));
    if (!v.empty()) check_cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "ds41_fitq2.upload_vec");
    return p;
  }

  const uint32_t* upload_signs(const std::string& sign_name) {
    if (sign_name.empty()) return nullptr;
    auto it = d_signs_cache.find(sign_name);
    if (it != d_signs_cache.end()) return it->second;
    const TensorRecord& srec = f2->require(sign_name);
    const size_t nb = static_cast<size_t>(srec.bits.nbytes);
    uint32_t* dp = static_cast<uint32_t*>(alloc_dev(nb));
    check_cuda(cudaMemcpy(dp, f2->signs_bits_bytes(srec), nb, cudaMemcpyHostToDevice), "ds41_fitq2.upload_signs");
    d_signs_cache.emplace(sign_name, dp);
    return dp;
  }

  Fitq2MatDesc upload_mat(const TensorRecord& rec) {
    Fitq2MatDesc d{};
    d.kind = rec.kind;
    d.code = rec.code;
    d.exact_dtype = rec.dtype;
    if (rec.shape.size() >= 2) {
      d.N = static_cast<int>(rec.shape[0]);
      d.K = static_cast<int>(rec.shape[1]);
    }
    d.unit = rec.unit;
    d.rot_in = rec.rot_in;
    d.rot_out = rec.rot_out;
    d.a8_block_size = f2->a8_block_size().value_or(0);

    if (rec.kind == StorageKind::Packed) {
      const size_t sb = static_cast<size_t>(rec.streams.nbytes);
      const size_t rb = static_cast<size_t>(rec.s_row.nbytes);
      uint32_t* ds = static_cast<uint32_t*>(alloc_dev(sb));
      float* dr = static_cast<float*>(alloc_dev(rb));
      check_cuda(cudaMemcpy(ds, f2->streams_ptr(rec), sb, cudaMemcpyHostToDevice), "ds41_fitq2.streams");
      check_cuda(cudaMemcpy(dr, f2->s_row_ptr(rec), rb, cudaMemcpyHostToDevice), "ds41_fitq2.s_row");
      d.d_streams = ds;
      d.d_s_row = dr;
    } else if (rec.kind == StorageKind::Plain8) {
      const size_t ub = static_cast<size_t>(rec.u8.nbytes);
      const size_t rb = static_cast<size_t>(rec.s_row.nbytes);
      uint8_t* du = static_cast<uint8_t*>(alloc_dev(ub));
      float* dr = static_cast<float*>(alloc_dev(rb));
      check_cuda(cudaMemcpy(du, f2->u8_ptr(rec), ub, cudaMemcpyHostToDevice), "ds41_fitq2.u8");
      check_cuda(cudaMemcpy(dr, f2->s_row_ptr(rec), rb, cudaMemcpyHostToDevice), "ds41_fitq2.s_row");
      d.d_u8 = du;
      d.d_s_row = dr;
    } else if (rec.kind == StorageKind::Exact) {
      const size_t db = static_cast<size_t>(rec.data.nbytes);
      uint8_t* dd = static_cast<uint8_t*>(alloc_dev(db));
      check_cuda(cudaMemcpy(dd, f2->data_ptr(rec), db, cudaMemcpyHostToDevice), "ds41_fitq2.exact");
      d.d_u8 = dd;
    } else {
      fail("ds41_fitq2: unsupported storage kind '{}' on '{}'", storage_kind_name(rec.kind), rec.name);
    }
    if (rec.rot_in > 1 && !rec.sign_in.empty()) d.d_sig_in = upload_signs(rec.sign_in);
    if (rec.rot_out > 1 && rec.has_out_signs) {
      const size_t ob = static_cast<size_t>(rec.out_signs.nbytes);
      uint32_t* dob = static_cast<uint32_t*>(alloc_dev(ob));
      check_cuda(cudaMemcpy(dob, f2->out_signs_bytes(rec), ob, cudaMemcpyHostToDevice), "ds41_fitq2.out_signs");
      d.d_sig_out = dob;
    }
    return d;
  }

  struct LayerDev {
    float *d_attn_norm = nullptr, *d_ffn_norm = nullptr;
    Fitq2MatDesc hc_attn_fn{}, hc_ffn_fn{};
    float *d_hc_attn_base = nullptr, *d_hc_attn_scale = nullptr;
    float *d_hc_ffn_base = nullptr, *d_hc_ffn_scale = nullptr;

    // MLA
    Fitq2MatDesc wq_a{}, wq_b{}, wkv{}, wo_a{}, wo_b{};
    float *d_q_norm = nullptr, *d_kv_norm = nullptr, *d_attn_sink = nullptr;

    // Optional Engram (L1, L14)
    int engram_idx = -1;
    Fitq2MatDesc engram_wkv{};
    float *d_engram_qw = nullptr, *d_engram_kw = nullptr;

    // MoE (384 mixed-code 1..3 routed + 1 shared)
    Fitq2MatDesc router{};
    float* d_router_bias = nullptr;
    Fitq2MatDesc sh_w1{}, sh_w2{}, sh_w3{};
    Fitq2MoeLayerMeta moe_meta{};
    std::vector<cpu::CpuExpertView> cpu_experts;
    std::vector<uint8_t> cpu_mask;
    bool has_cpu_experts = false;
  };

  std::vector<LayerDev> layers;
  cpu::CpuTableView embed_tbl{};
  float* d_final_norm = nullptr;
  Fitq2MatDesc head{};
  float* d_inv_freq = nullptr;

  struct Slot {
    bool in_use = false;
    int pos = 0;
    std::vector<float*> d_kv_cache;  // [n_layer] [max_ctx, kHeadDim]
  };
  std::vector<Slot> slots;

  // Activation workspace
  float *d_h_streams = nullptr, *d_hc_mix = nullptr, *d_hc_rsqrt = nullptr, *d_hc_post = nullptr, *d_hc_comb = nullptr;
  float *d_x_in = nullptr, *d_x_norm = nullptr, *d_y = nullptr;
  float *d_qr = nullptr, *d_q = nullptr, *d_kv = nullptr, *d_o = nullptr, *d_oa = nullptr, *d_oa_tmp = nullptr;
  float *d_eng_in = nullptr, *d_eng_kv = nullptr;
  float *d_router_logits = nullptr, *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_mid = nullptr, *d_sh_out = nullptr;
  float *d_final_h = nullptr, *d_logits = nullptr;
  int32_t* d_topk_ids = nullptr;
  float* d_topk_weights = nullptr;

  bool has_vision = false;
  bool has_dspark = false;
  double expert_residency = 1.0;
  double load_s = 0.0;
  std::string report;

  Impl(const ResolvedDs41Paths& rp_, const Ds41Fitq2Config& cfg_) : rp(rp_), cfg(cfg_) {
    const auto t0 = std::chrono::steady_clock::now();
    check_cuda(cudaSetDevice(cfg.device), "ds41_fitq2.cudaSetDevice");
    check_cuda(cudaStreamCreate(&stream), "ds41_fitq2.cudaStreamCreate");

    std::string serr;
    const auto dir = rp.core_paths.empty() ? rp.tokenizer_path : rp.core_paths.front();
    if (!shard.open_fitq2_dir(dir, rp.engram_meta_bin_path, &serr)) {
      fail("ds41_fitq2: failed to open FITQ 2.0 checkpoint '{}': {}", dir.string(), serr);
    }
    f2 = shard.fitq2();
    if (!f2) fail("ds41_fitq2: Fitq2Model is null");

    for (const auto& rec : f2->records()) {
      if (rec.name.rfind("vision.", 0) == 0 || rec.name.rfind("aligner.", 0) == 0) has_vision = true;
      if (rec.name.rfind("mtp.", 0) == 0) has_dspark = true;
    }

    // Initialize Engram host runtime (supports packedrow fq0p5..fq6, int8row, exact BF16/F16/F32!).
    {
      std::string eerr;
      engram_ready = engram.init_from_shard(shard, cfg.max_context, &eerr, cfg.max_requests);
    }

    // Precompute YaRN/RoPE inverse frequencies for rope_head_dim = 64.
    std::vector<float> inv_f(Config::kRopeHeadDim / 2);
    for (int i = 0; i < Config::kRopeHeadDim / 2; ++i) {
      inv_f[static_cast<size_t>(i)] =
          static_cast<float>(1.0 / std::pow(static_cast<double>(Config::kRopeTheta),
                                            (2.0 * i) / Config::kRopeHeadDim));
    }
    d_inv_freq = upload_vec(inv_f);

    embed_tbl = cpu::CpuTableView::from_record(*f2, f2->require("embed.weight"));
    d_final_norm = upload_vec(load_exact_f32(*f2, f2->require("norm.weight")));
    head = upload_mat(f2->require("head.weight"));

    layers.resize(Config::kNumLayers);
    for (int l = 0; l < Config::kNumLayers; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      const std::string lp = "layers." + std::to_string(l) + ".";
      L.d_attn_norm = upload_vec(load_exact_f32(*f2, f2->require(lp + "attn_norm.weight")));
      L.d_ffn_norm = upload_vec(load_exact_f32(*f2, f2->require(lp + "ffn_norm.weight")));
      L.hc_attn_fn = upload_mat(f2->require(lp + "hc_attn_fn"));
      L.hc_ffn_fn = upload_mat(f2->require(lp + "hc_ffn_fn"));
      L.d_hc_attn_base = upload_vec(load_exact_f32(*f2, f2->require(lp + "hc_attn_base")));
      L.d_hc_attn_scale = upload_vec(load_exact_f32(*f2, f2->require(lp + "hc_attn_scale")));
      L.d_hc_ffn_base = upload_vec(load_exact_f32(*f2, f2->require(lp + "hc_ffn_base")));
      L.d_hc_ffn_scale = upload_vec(load_exact_f32(*f2, f2->require(lp + "hc_ffn_scale")));

      L.wq_a = upload_mat(f2->require(lp + "attn.wq_a.weight"));
      L.wq_b = upload_mat(f2->require(lp + "attn.wq_b.weight"));
      L.wkv = upload_mat(f2->require(lp + "attn.wkv.weight"));
      L.wo_a = upload_mat(f2->require(lp + "attn.wo_a.weight"));
      L.wo_b = upload_mat(f2->require(lp + "attn.wo_b.weight"));
      L.d_q_norm = upload_vec(load_exact_f32(*f2, f2->require(lp + "attn.q_norm.weight")));
      L.d_kv_norm = upload_vec(load_exact_f32(*f2, f2->require(lp + "attn.kv_norm.weight")));
      L.d_attn_sink = upload_vec(load_exact_f32(*f2, f2->require(lp + "attn.attn_sink")));

      for (int ei = 0; ei < Config::kNumEngramLayers; ++ei) {
        if (Config::kEngramLayerIds[static_cast<size_t>(ei)] == l) {
          if (const auto* wkv_r = f2->find(lp + "engram.wkv.weight")) {
            L.engram_idx = ei;
            L.engram_wkv = upload_mat(*wkv_r);
            L.d_engram_qw = upload_vec(load_exact_f32(*f2, f2->require(lp + "engram.q_weight")));
            L.d_engram_kw = upload_vec(load_exact_f32(*f2, f2->require(lp + "engram.k_weight")));
          }
        }
      }

      L.router = upload_mat(f2->require(lp + "ffn.gate.weight"));
      if (const auto* br = f2->find(lp + "ffn.gate.bias")) {
        L.d_router_bias = upload_vec(load_exact_f32(*f2, *br));
      }
      L.sh_w1 = upload_mat(f2->require(lp + "ffn.shared_experts.w1.weight"));
      L.sh_w2 = upload_mat(f2->require(lp + "ffn.shared_experts.w2.weight"));
      L.sh_w3 = upload_mat(f2->require(lp + "ffn.shared_experts.w3.weight"));
    }

    // Slot KV caches & scratch buffers.
    slots.resize(static_cast<size_t>(cfg.max_requests));
    for (int s = 0; s < cfg.max_requests; ++s) {
      slots[static_cast<size_t>(s)].d_kv_cache.resize(Config::kNumLayers, nullptr);
      for (int l = 0; l < Config::kNumLayers; ++l) {
        slots[static_cast<size_t>(s)].d_kv_cache[static_cast<size_t>(l)] =
            static_cast<float*>(alloc_dev(static_cast<size_t>(cfg.max_context) * Config::kHeadDim * sizeof(float)));
      }
    }

    d_h_streams = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHcMult) * Config::kDim * sizeof(float)));
    d_hc_mix = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHcMixDim) * sizeof(float)));
    d_hc_rsqrt = static_cast<float*>(alloc_dev(sizeof(float)));
    d_hc_post = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHcMult) * sizeof(float)));
    d_hc_comb = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHcMult * Config::kHcMult) * sizeof(float)));
    d_x_in = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kDim) * sizeof(float)));
    d_x_norm = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kDim) * sizeof(float)));
    d_y = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kDim) * sizeof(float)));
    d_qr = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kQLoraRank) * sizeof(float)));
    d_q = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kNumHeads) * Config::kHeadDim * sizeof(float)));
    d_kv = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHeadDim) * sizeof(float)));
    d_o = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kNumHeads) * Config::kHeadDim * sizeof(float)));
    d_oa = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kOGroups) * Config::kOLoraRank * sizeof(float)));
    d_oa_tmp = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kOGroups) * Config::kOLoraRank * sizeof(float)));
    d_eng_in = static_cast<float*>(alloc_dev(static_cast<size_t>(EngramHostRuntime::kOutDim) * sizeof(float)));
    d_eng_kv = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kHcMult + 1) * Config::kDim * sizeof(float)));
    d_router_logits = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kNumRoutedExperts) * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(alloc_dev(static_cast<size_t>(Config::kNumExpertsPerTok) * sizeof(int32_t)));
    d_topk_weights = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kNumExpertsPerTok) * sizeof(float)));
    d_sh_g = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kMoeInterDim) * sizeof(float)));
    d_sh_u = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kMoeInterDim) * sizeof(float)));
    d_sh_mid = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kMoeInterDim) * sizeof(float)));
    d_sh_out = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kDim) * sizeof(float)));
    d_final_h = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kDim) * sizeof(float)));
    d_logits = static_cast<float*>(alloc_dev(static_cast<size_t>(Config::kVocabSize) * sizeof(float)));

    // Hybrid VRAM + CPU AVX2 routed experts (mixed codes 1..3+ per layer!).
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "ds41_fitq2.cudaMemGetInfo");
    const uint64_t margin_b = static_cast<uint64_t>(std::max(0.0, cfg.vram_margin_gb) * 1e9);
    uint64_t exp_budget = (free_b > margin_b) ? (free_b - margin_b) : 0ULL;
    if (cfg.expert_vram_gb >= 0.0) {
      exp_budget = std::min(exp_budget, static_cast<uint64_t>(cfg.expert_vram_gb * 1e9));
    }

    uint64_t used_exp_bytes = 0;
    size_t vram_experts = 0;
    const size_t total_experts = static_cast<size_t>(Config::kNumLayers) * Config::kNumRoutedExperts;
    std::vector<std::vector<Fitq2ExpertDesc>> h_edescs(Config::kNumLayers);
    std::set<std::string> distinct_codes;

    for (int l = 0; l < Config::kNumLayers; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      L.cpu_experts.resize(Config::kNumRoutedExperts);
      L.cpu_mask.assign(Config::kNumRoutedExperts, 1);
      h_edescs[static_cast<size_t>(l)].resize(Config::kNumRoutedExperts);
      L.moe_meta.n_experts = Config::kNumRoutedExperts;
      L.moe_meta.hidden_dim = Config::kDim;
      L.moe_meta.inter_dim = Config::kMoeInterDim;
      L.moe_meta.a8_block_size = f2->a8_block_size().value_or(0);
      L.moe_meta.shared_gu_rot_in = true;
      L.moe_meta.gu_rot_in = -1;
      L.moe_meta.all_down_rot_in_1_or_128 = true;
      L.moe_meta.max_down_rot_in = 1;
      const std::string ep = "layers." + std::to_string(l) + ".ffn.experts.";
      for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
        const std::string eb = ep + std::to_string(e) + ".";
        const TensorRecord* gu_rec = f2->find(eb + "gate_up");
        const TensorRecord* dn_rec = f2->find(eb + "down");
        if (!dn_rec) dn_rec = f2->find(eb + "w2.weight");
        if (gu_rec && dn_rec) {
          L.cpu_experts[static_cast<size_t>(e)].fused_gate_up = true;
          L.cpu_experts[static_cast<size_t>(e)].gate_up = cpu::CpuMatView::from_record(*f2, *gu_rec);
          L.cpu_experts[static_cast<size_t>(e)].down = cpu::CpuMatView::from_record(*f2, *dn_rec);
          if (gu_rec->kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(gu_rec->code));
          if (dn_rec->kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(dn_rec->code));
        } else {
          const TensorRecord& w1_rec = f2->require(eb + "w1.weight");
          const TensorRecord& w3_rec = f2->require(eb + "w3.weight");
          const TensorRecord& w2_rec = f2->require(eb + "w2.weight");
          L.cpu_experts[static_cast<size_t>(e)].fused_gate_up = false;
          L.cpu_experts[static_cast<size_t>(e)].gate = cpu::CpuMatView::from_record(*f2, w1_rec);
          L.cpu_experts[static_cast<size_t>(e)].up = cpu::CpuMatView::from_record(*f2, w3_rec);
          L.cpu_experts[static_cast<size_t>(e)].down = cpu::CpuMatView::from_record(*f2, w2_rec);
          if (w1_rec.kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(w1_rec.code));
          if (w2_rec.kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(w2_rec.code));
        }
      }
    }

    // Round-robin upload of routed experts (either fused gate_up+down or separate w1+w3+w2) into VRAM up to budget.
    for (int e = 0; e < Config::kNumRoutedExperts; ++e) {
      for (int l = 0; l < Config::kNumLayers; ++l) {
        const std::string eb = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
        const TensorRecord* gu_rec = f2->find(eb + "gate_up");
        const TensorRecord* dn_rec = f2->find(eb + "down");
        if (!dn_rec) dn_rec = f2->find(eb + "w2.weight");
        const TensorRecord* w1_rec = gu_rec ? nullptr : f2->find(eb + "w1.weight");
        const TensorRecord* w3_rec = gu_rec ? nullptr : f2->find(eb + "w3.weight");
        const bool is_fused = (gu_rec != nullptr && dn_rec != nullptr);
        const bool is_split = (!is_fused && w1_rec != nullptr && w3_rec != nullptr && dn_rec != nullptr &&
                               w1_rec->kind == w3_rec->kind && w1_rec->code == w3_rec->code &&
                               w1_rec->rot_in == w3_rec->rot_in && w1_rec->sign_in == w3_rec->sign_in);
        if (!is_fused && !is_split) continue;

        uint64_t need = 0;
        if (is_fused) {
          for (const auto& [_, pl] : gu_rec->parts) need += pl.nbytes;
        } else {
          for (const auto& [_, pl] : w1_rec->parts) need += pl.nbytes;
          for (const auto& [_, pl] : w3_rec->parts) need += pl.nbytes;
        }
        for (const auto& [_, pl] : dn_rec->parts) need += pl.nbytes;
        if (used_exp_bytes + need > exp_budget) continue;

        const Fitq2MatDesc gmd = upload_mat(is_fused ? *gu_rec : *w1_rec);
        const Fitq2MatDesc umd = is_fused ? Fitq2MatDesc{} : upload_mat(*w3_rec);
        const Fitq2MatDesc dmd = upload_mat(*dn_rec);
        Fitq2ExpertDesc& ed = h_edescs[static_cast<size_t>(l)][static_cast<size_t>(e)];
        ed.in_vram = 1;
        ed.fused_gate_up = is_fused ? 1 : 0;
        ed.gu_kind = gmd.kind;
        ed.down_kind = dmd.kind;
        ed.gu_code = gmd.code;
        ed.up_code = is_fused ? gmd.code : umd.code;
        ed.down_code = dmd.code;
        ed.gu_unit = gmd.unit;
        ed.up_unit = is_fused ? gmd.unit : umd.unit;
        ed.down_unit = dmd.unit;
        ed.gu_rot_in = gmd.rot_in;
        ed.gu_rot_out = gmd.rot_out;
        ed.down_rot_in = dmd.rot_in;
        ed.down_rot_out = dmd.rot_out;
        ed.d_gu_streams = gmd.d_streams;
        ed.d_gu_u8 = gmd.d_u8;
        ed.d_gu_s_row = gmd.d_s_row;
        ed.d_gu_sig_in = gmd.d_sig_in;
        ed.d_gu_sig_out = gmd.d_sig_out;
        if (!is_fused) {
          ed.d_up_streams = umd.d_streams;
          ed.d_up_u8 = umd.d_u8;
          ed.d_up_s_row = umd.d_s_row;
        }
        ed.d_down_streams = dmd.d_streams;
        ed.d_down_u8 = dmd.d_u8;
        ed.d_down_s_row = dmd.d_s_row;
        ed.d_down_sig_in = dmd.d_sig_in;
        ed.d_down_sig_out = dmd.d_sig_out;

        LayerDev& L = layers[static_cast<size_t>(l)];
        L.cpu_mask[static_cast<size_t>(e)] = 0;
        const int gslot = (gmd.kind == StorageKind::Packed) ? static_cast<int>(gmd.code) : 0;
        const int dslot = (dmd.kind == StorageKind::Packed) ? static_cast<int>(dmd.code) : 0;
        L.moe_meta.gu_code_mask |= static_cast<uint16_t>(1u << gslot);
        L.moe_meta.down_code_mask |= static_cast<uint16_t>(1u << dslot);
        if (!is_fused) L.moe_meta.any_split_gu = true;
        if (L.moe_meta.gu_rot_in < 0) {
          L.moe_meta.gu_rot_in = gmd.rot_in;
          L.moe_meta.d_shared_gu_sig_in = gmd.d_sig_in;
        } else if (L.moe_meta.gu_rot_in != gmd.rot_in || L.moe_meta.d_shared_gu_sig_in != gmd.d_sig_in) {
          L.moe_meta.shared_gu_rot_in = false;
        }
        if (gmd.rot_out > 1) L.moe_meta.any_gu_rot_out = true;
        if (dmd.rot_out > 1) L.moe_meta.any_down_rot_out = true;
        if (dmd.rot_in > 1 && dmd.rot_in != 128) L.moe_meta.all_down_rot_in_1_or_128 = false;
        L.moe_meta.max_down_rot_in = std::max(L.moe_meta.max_down_rot_in, dmd.rot_in);

        used_exp_bytes += need;
        ++vram_experts;
      }
    }

    for (int l = 0; l < Config::kNumLayers; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      if (L.moe_meta.gu_rot_in < 0) L.moe_meta.gu_rot_in = 1;
      L.moe_meta.d_experts = upload_vec(h_edescs[static_cast<size_t>(l)]);
      L.has_cpu_experts = std::any_of(L.cpu_mask.begin(), L.cpu_mask.end(), [](uint8_t m) { return m != 0; });
    }

    expert_residency = static_cast<double>(vram_experts) / static_cast<double>(total_experts);
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::string codes_csv;
    for (const auto& c : distinct_codes) {
      if (!codes_csv.empty()) codes_csv += ",";
      codes_csv += c;
    }
    report = std::format(
        "ds41_fitq2: {} layers, {} experts (codes [{}]), VRAM residency {:.1f}% ({}/{} experts, {:.2f} GB), "
        "engram={}, vision={}, dspark={}, a8_block={}\n",
        Config::kNumLayers, Config::kNumRoutedExperts, codes_csv, expert_residency * 100.0, vram_experts,
        total_experts, static_cast<double>(used_exp_bytes) / 1e9, engram_ready, has_vision, has_dspark,
        f2->a8_block_size().value_or(0));
  }

  ~Impl() {
    cudaSetDevice(cfg.device);
    scratch.release();
    for (void* p : dev_allocs) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
  }

  static bool can_share_a8(const Fitq2MatDesc& a, const Fitq2MatDesc& b, bool use_a8) {
    return use_a8 &&
           a.kind != StorageKind::Exact && b.kind != StorageKind::Exact &&
           a.rot_in > 1 && a.rot_in == b.rot_in &&
           a.d_sig_in == b.d_sig_in &&
           a.a8_block_size == b.a8_block_size &&
           a.K == b.K;
  }

  void run_linear_pair_shared_a8(const Fitq2MatDesc& m0, float* y0, const char* tag0,
                                 const Fitq2MatDesc& m1, float* y1, const char* tag1,
                                 const float* d_x, int M, bool use_a8) {
    if (can_share_a8(m0, m1, use_a8)) {
      const int b_a8 = static_cast<int>(effective_a8_block_size(m0.K, m0.a8_block_size));
      const int max_dim = std::max(m0.K, std::max(m0.N, m1.N));
      check_cuda(scratch.ensure_linear(M, max_dim, b_a8), "ds41_shared_a8.ensure");
      check_cuda(launch_fitq2_rot_quant_a8_f32(
                     d_x, M, m0.K, m0.d_sig_in, m0.rot_in, b_a8,
                     scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream),
                 "ds41_shared_a8.quant");
      check_cuda(launch_fitq2_linear_prequant_a8(
                     m0, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, y0, scratch, false, stream),
                 tag0);
      check_cuda(launch_fitq2_linear_prequant_a8(
                     m1, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, y1, scratch, false, stream),
                 tag1);
      return;
    }
    check_cuda(launch_fitq2_linear_f32(m0, d_x, M, y0, scratch, use_a8, false, false, stream), tag0);
    check_cuda(launch_fitq2_linear_f32(m1, d_x, M, y1, scratch, use_a8, false, false, stream), tag1);
  }

  void step_one_token(int slot_id, Slot& sl, int32_t tok, bool want_logits,
                      std::vector<float>* logits_out, int32_t* argmax_out) {
    check_cuda(cudaSetDevice(cfg.device), "ds41_fitq2.set_device");
    if (sl.pos >= cfg.max_context) fail("ds41_fitq2: slot exceeded max_context {}", cfg.max_context);
    const bool use_a8 = !cfg.exact_mode;

    // 1. Host token embedding lookup -> broadcast to 4 mHC streams.
    std::vector<float> h_emb(Config::kDim);
    const int64_t safe_tok = std::clamp<int64_t>(tok, 0, embed_tbl.rows - 1);
    cpu::table_lookup_row_f32(embed_tbl, safe_tok, h_emb.data());
    std::vector<float> h_4s(static_cast<size_t>(Config::kHcMult) * Config::kDim);
    for (int s = 0; s < Config::kHcMult; ++s) {
      std::memcpy(h_4s.data() + static_cast<size_t>(s) * Config::kDim, h_emb.data(), Config::kDim * sizeof(float));
    }
    check_cuda(cudaMemcpyAsync(d_h_streams, h_4s.data(), h_4s.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream), "ds41_fitq2.h2d_embed");

    int64_t engram_hashes[Config::kNumEngramLayers * EngramHostRuntime::kHashCols] = {};
    if (engram_ready) {
      engram.compute_hashes_slot(slot_id, &tok, 1, sl.pos, nullptr, engram_hashes);
    }

    std::vector<float> h_x_cpu(Config::kDim);
    std::vector<int32_t> h_ids(Config::kNumExpertsPerTok);
    std::vector<float> h_wts(Config::kNumExpertsPerTok);
    std::vector<float> h_cpu_moe(Config::kDim);
    std::vector<float> h_eng_buf(EngramHostRuntime::kOutDim);

    for (int l = 0; l < Config::kNumLayers; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];

      // Optional Engram host-table gather + gated injection (L1, L14).
      if (engram_ready && L.engram_idx >= 0) {
        engram.gather_dequant_f32(L.engram_idx, engram_hashes, 1, h_eng_buf.data());
        check_cuda(cudaMemcpyAsync(d_eng_in, h_eng_buf.data(), h_eng_buf.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "ds41_fitq2.engram_h2d");
        check_cuda(launch_fitq2_linear_f32(L.engram_wkv, d_eng_in, 1, d_eng_kv, scratch, use_a8, false, false, stream),
                   "ds41_fitq2.engram_wkv");
        k_ds41f2_engram_inject<<<Config::kHcMult, 256, 0, stream>>>(
            d_h_streams, d_eng_kv, L.d_engram_qw, L.d_engram_kw, Config::kDim, Config::kRmsNormEps);
      }

      // ---- Attention block (Sinkhorn mHC + MLA) ----
      check_cuda(launch_fitq2_linear_f32(L.hc_attn_fn, d_h_streams, 1, d_hc_mix, scratch, false, false, false, stream),
                 "ds41_fitq2.hc_attn_fn");
      k_ds41f2_mhc_rsqrt<<<1, 256, 0, stream>>>(
          d_h_streams, d_hc_rsqrt, Config::kHcMult * Config::kDim, Config::kRmsNormEps);
      k_ds41f2_mhc_pre<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(
          d_h_streams, d_hc_mix, d_hc_rsqrt, L.d_hc_attn_base, L.d_hc_attn_scale, d_x_in, d_hc_post, d_hc_comb, Config::kDim);
      k_ds41f2_rms_norm<<<1, 256, 0, stream>>>(d_x_in, L.d_attn_norm, d_x_norm, Config::kDim, Config::kRmsNormEps);

      // Share single rot_in + A8 quantization across wq_a and wkv when input rotation signatures match.
      run_linear_pair_shared_a8(L.wq_a, d_qr, "mla.wq_a", L.wkv, d_kv, "mla.wkv", d_x_norm, 1, use_a8);
      k_ds41f2_rms_norm<<<1, 256, 0, stream>>>(d_qr, L.d_q_norm, d_qr, Config::kQLoraRank, Config::kRmsNormEps);
      check_cuda(launch_fitq2_linear_f32(L.wq_b, d_qr, 1, d_q, scratch, use_a8, false, false, stream), "mla.wq_b");
      k_ds41f2_rope_tail<<<Config::kNumHeads, 64, 0, stream>>>(
          d_q, d_inv_freq, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim, sl.pos, 0);

      float* kv_slot = sl.d_kv_cache[static_cast<size_t>(l)] + static_cast<size_t>(sl.pos) * Config::kHeadDim;
      k_ds41f2_rms_norm<<<1, 256, 0, stream>>>(d_kv, L.d_kv_norm, kv_slot, Config::kHeadDim, Config::kRmsNormEps);
      k_ds41f2_rope_tail<<<1, 64, 0, stream>>>(kv_slot, d_inv_freq, 1, Config::kHeadDim, Config::kRopeHeadDim, sl.pos, 0);

      const int win_start = std::max(0, sl.pos + 1 - Config::kSlidingWindow);
      k_ds41f2_mla_attn_decode<<<Config::kNumHeads, 256, 0, stream>>>(
          d_q, sl.d_kv_cache[static_cast<size_t>(l)], L.d_attn_sink, d_o,
          Config::kNumHeads, Config::kHeadDim, win_start, sl.pos + 1);
      k_ds41f2_rope_tail<<<Config::kNumHeads, 64, 0, stream>>>(
          d_o, d_inv_freq, Config::kNumHeads, Config::kHeadDim, Config::kRopeHeadDim, sl.pos, 1);

      // Grouped wo_a (8 groups of [o_lora_rank=1024, group_in=4096]) -> wo_b [5120, 8192].
      // Note: wo_a in FITQ 2.0 has logical shape [8192, 4096]; each group g in 0..7 uses rows [g*1024..(g+1)*1024)
      // applied to o[g*4096..(g+1)*4096). Dispatch each group cleanly via Fitq2MatDesc row slice or full linear if K == 32768.
      if (L.wo_a.K == Config::kNumHeads * Config::kHeadDim) {
        check_cuda(launch_fitq2_linear_f32(L.wo_a, d_o, 1, d_oa, scratch, use_a8, false, false, stream), "mla.wo_a");
      } else {
        // Grouped block-diagonal wo_a [8*1024, 4096]: run into dedicated non-aliasing d_oa_tmp and slice each group.
        const int g_in = L.wo_a.K;
        const int g_out = L.wo_a.N / Config::kOGroups;
        for (int g = 0; g < Config::kOGroups; ++g) {
          check_cuda(launch_fitq2_linear_f32(L.wo_a, d_o + static_cast<size_t>(g) * g_in, 1,
                                             d_oa_tmp, scratch, use_a8, false, false, stream),
                     "mla.wo_a_grp");
          check_cuda(cudaMemcpyAsync(d_oa + static_cast<size_t>(g) * g_out,
                                     d_oa_tmp + static_cast<size_t>(g) * g_out,
                                     static_cast<size_t>(g_out) * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream), "mla.wo_a_copy");
        }
      }
      check_cuda(launch_fitq2_linear_f32(L.wo_b, d_oa, 1, d_y, scratch, use_a8, false, false, stream), "mla.wo_b");
      k_ds41f2_mhc_post<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(
          d_h_streams, d_y, d_hc_post, d_hc_comb, Config::kDim);

      // ---- MoE block (Sinkhorn mHC + sqrtsoftplus top-6 + 384 mixed-code 1..3 experts + shared expert) ----
      check_cuda(launch_fitq2_linear_f32(L.hc_ffn_fn, d_h_streams, 1, d_hc_mix, scratch, false, false, false, stream),
                 "ds41_fitq2.hc_ffn_fn");
      k_ds41f2_mhc_rsqrt<<<1, 256, 0, stream>>>(
          d_h_streams, d_hc_rsqrt, Config::kHcMult * Config::kDim, Config::kRmsNormEps);
      k_ds41f2_mhc_pre<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(
          d_h_streams, d_hc_mix, d_hc_rsqrt, L.d_hc_ffn_base, L.d_hc_ffn_scale, d_x_in, d_hc_post, d_hc_comb, Config::kDim);
      k_ds41f2_rms_norm<<<1, 256, 0, stream>>>(d_x_in, L.d_ffn_norm, d_x_norm, Config::kDim, Config::kRmsNormEps);

      check_cuda(launch_fitq2_linear_f32(L.router, d_x_norm, 1, d_router_logits, scratch, false, false, false, stream),
                 "moe.router");
      k_ds41f2_router_sqrtsoftplus<<<1, 256, 0, stream>>>(
          d_router_logits, L.d_router_bias, Config::kNumRoutedExperts, Config::kNumExpertsPerTok,
          Config::kRoutedScalingFactor, d_topk_ids, d_topk_weights);

      // Shared expert (clamped SwiGLU limit=10.0; reuses single rot_in + A8 quantization across sh_w1 & sh_w3)
      run_linear_pair_shared_a8(L.sh_w1, d_sh_g, "sh.w1", L.sh_w3, d_sh_u, "sh.w3", d_x_norm, 1, use_a8);
      k_ds41f2_clamped_swiglu<<<(Config::kMoeInterDim + 255) / 256, 256, 0, stream>>>(
          d_sh_g, d_sh_u, d_sh_mid, Config::kMoeInterDim, Config::kSwigluLimit);
      check_cuda(launch_fitq2_linear_f32(L.sh_w2, d_sh_mid, 1, d_sh_out, scratch, use_a8, false, false, stream), "sh.w2");

      // Routed experts on GPU (mixed-code 1..3 zero-sync dispatch, clamped SwiGLU limit=10.0)
      check_cuda(launch_fitq2_moe_routed_f32(
          L.moe_meta, d_x_norm, 1, d_topk_ids, d_topk_weights, Config::kNumExpertsPerTok,
          d_y, scratch, /*add_to_y=*/false, Config::kSwigluLimit, stream), "moe.routed");

      // Hybrid CPU AVX2 fallback for RAM-offloaded cold experts
      if (L.has_cpu_experts) {
        check_cuda(cudaMemcpyAsync(h_x_cpu.data(), d_x_norm, Config::kDim * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "ds41_cpu_moe.x");
        check_cuda(cudaMemcpyAsync(h_ids.data(), d_topk_ids, Config::kNumExpertsPerTok * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "ds41_cpu_moe.ids");
        check_cuda(cudaMemcpyAsync(h_wts.data(), d_topk_weights, Config::kNumExpertsPerTok * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "ds41_cpu_moe.wts");
        check_cuda(cudaStreamSynchronize(stream), "ds41_cpu_moe.sync");
        bool any_cold = false;
        for (int32_t eid : h_ids) {
          if (eid >= 0 && eid < Config::kNumRoutedExperts && L.cpu_mask[static_cast<size_t>(eid)]) any_cold = true;
        }
        if (any_cold) {
          std::fill(h_cpu_moe.begin(), h_cpu_moe.end(), 0.0f);
          cpu::moe_routed_experts_f32(
              L.cpu_experts.data(), Config::kNumRoutedExperts, h_x_cpu.data(), 1,
              h_ids.data(), h_wts.data(), Config::kNumExpertsPerTok,
              h_cpu_moe.data(), true, Config::kSwigluLimit, L.cpu_mask.data(),
              vx::offload::cpu::select_isa());
          std::vector<float> h_gy(Config::kDim);
          check_cuda(cudaMemcpy(h_gy.data(), d_y, Config::kDim * sizeof(float), cudaMemcpyDeviceToHost), "ds41_cpu_moe.gy");
          for (int i = 0; i < Config::kDim; ++i) h_gy[static_cast<size_t>(i)] += h_cpu_moe[static_cast<size_t>(i)];
          check_cuda(cudaMemcpyAsync(d_y, h_gy.data(), Config::kDim * sizeof(float),
                                     cudaMemcpyHostToDevice, stream), "ds41_cpu_moe.hy");
        }
      }

      k_ds41f2_vec_add<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(d_y, d_sh_out, Config::kDim);
      k_ds41f2_mhc_post<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(
          d_h_streams, d_y, d_hc_post, d_hc_comb, Config::kDim);
    }

    sl.pos += 1;

    if (want_logits || argmax_out != nullptr) {
      k_ds41f2_stream_mean<<<(Config::kDim + 255) / 256, 256, 0, stream>>>(d_h_streams, d_final_h, Config::kDim);
      k_ds41f2_rms_norm<<<1, 256, 0, stream>>>(d_final_h, d_final_norm, d_final_h, Config::kDim, Config::kRmsNormEps);
      check_cuda(launch_fitq2_linear_f32(head, d_final_h, 1, d_logits, scratch, use_a8, false, false, stream), "ds41.head");
      std::vector<float> h_lg(Config::kVocabSize);
      check_cuda(cudaMemcpyAsync(h_lg.data(), d_logits, Config::kVocabSize * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream), "ds41.d2h_logits");
      check_cuda(cudaStreamSynchronize(stream), "ds41.sync_logits");
      if (argmax_out != nullptr) {
        int32_t best = 0;
        float best_v = h_lg[0];
        for (int32_t i = 1; i < Config::kVocabSize; ++i) {
          if (h_lg[static_cast<size_t>(i)] > best_v) {
            best_v = h_lg[static_cast<size_t>(i)];
            best = i;
          }
        }
        *argmax_out = best;
      }
      if (want_logits && logits_out != nullptr) {
        *logits_out = std::move(h_lg);
      }
    }
  }
};

Ds41Fitq2Engine::Ds41Fitq2Engine(const ResolvedDs41Paths& rp, const Ds41Fitq2Config& cfg)
    : impl_(std::make_unique<Impl>(rp, cfg)) {}

Ds41Fitq2Engine::~Ds41Fitq2Engine() = default;

int Ds41Fitq2Engine::open_slot() {
  for (int i = 0; i < static_cast<int>(impl_->slots.size()); ++i) {
    auto& sl = impl_->slots[static_cast<size_t>(i)];
    if (!sl.in_use) {
      sl.in_use = true;
      sl.pos = 0;
      if (impl_->engram_ready) impl_->engram.reset_slot(i);
      return i;
    }
  }
  return -1;
}

void Ds41Fitq2Engine::close_slot(int slot) {
  if (slot >= 0 && slot < static_cast<int>(impl_->slots.size())) {
    impl_->slots[static_cast<size_t>(slot)].in_use = false;
    impl_->slots[static_cast<size_t>(slot)].pos = 0;
    if (impl_->engram_ready) impl_->engram.reset_slot(slot);
  }
}

int Ds41Fitq2Engine::position(int slot) const {
  if (slot < 0 || slot >= static_cast<int>(impl_->slots.size())) return 0;
  return impl_->slots[static_cast<size_t>(slot)].pos;
}

void Ds41Fitq2Engine::forward_tokens(int slot, const std::vector<int32_t>& tokens,
                                     bool want_last_logits, std::vector<float>* logits_out,
                                     int32_t* argmax_out) {
  check_cuda(cudaSetDevice(impl_->cfg.device), "ds41_fitq2.set_device");
  if (slot < 0 || slot >= static_cast<int>(impl_->slots.size()) || !impl_->slots[static_cast<size_t>(slot)].in_use) {
    fail("ds41_fitq2: invalid slot {}", slot);
  }
  auto& sl = impl_->slots[static_cast<size_t>(slot)];
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_last = (i + 1 == tokens.size());
    impl_->step_one_token(slot, sl, tokens[i], is_last && want_last_logits,
                          is_last ? logits_out : nullptr, is_last ? argmax_out : nullptr);
  }
}

int Ds41Fitq2Engine::n_vocab() const { return Config::kVocabSize; }
int Ds41Fitq2Engine::n_embd() const { return Config::kDim; }
int Ds41Fitq2Engine::max_slots() const { return impl_->cfg.max_requests; }
int Ds41Fitq2Engine::max_context() const { return impl_->cfg.max_context; }
bool Ds41Fitq2Engine::has_engram() const { return impl_->engram_ready; }
bool Ds41Fitq2Engine::has_vision() const { return impl_->has_vision; }
bool Ds41Fitq2Engine::has_dspark() const { return impl_->has_dspark; }
double Ds41Fitq2Engine::expert_residency() const { return impl_->expert_residency; }
double Ds41Fitq2Engine::load_seconds() const { return impl_->load_s; }
std::string Ds41Fitq2Engine::load_report() const { return impl_->report; }

namespace {

Ds41Fitq2Config parse_ds41_fitq2_cfg(const std::map<std::string, std::string>& opt) {
  Ds41Fitq2Config c;
  auto get = [&](const char* k, const char* d) -> std::string {
    auto it = opt.find(k);
    return it == opt.end() ? std::string(d) : it->second;
  };
  if (opt.count("device")) c.device = std::stoi(get("device", "0"));
  if (opt.count("max-requests")) c.max_requests = std::max(1, std::stoi(get("max-requests", "4")));
  if (opt.count("max-context")) c.max_context = std::max(64, std::stoi(get("max-context", "8192")));
  else if (opt.count("ctx")) c.max_context = std::max(64, std::stoi(get("ctx", "8192")));
  if (opt.count("expert-vram-gb")) c.expert_vram_gb = std::stod(get("expert-vram-gb", "-1"));
  if (opt.count("vram-margin-gb")) c.vram_margin_gb = std::stod(get("vram-margin-gb", "0.5"));
  if (opt.count("mode") && get("mode", "") == "exact") c.exact_mode = true;
  return c;
}

class Ds41Fitq2ServeBackend final : public serve::Backend {
 public:
  Ds41Fitq2ServeBackend(const ResolvedDs41Paths& rp,
                        const std::vector<int32_t>& eos_tokens,
                        const Ds41Fitq2Config& cfg,
                        std::string& notes)
      : eng_(rp, cfg) {
    info_.name = "gpu ds41-fitq2";
    info_.n_vocab = eng_.n_vocab();
    info_.eos = eos_tokens;
    info_.max_slots = eng_.max_slots();
    info_.max_context = eng_.max_context();
    info_.max_rows = eng_.max_slots();
    info_.mode = cfg.exact_mode ? "exact" : "default";
    info_.offloading = eng_.expert_residency() < 0.999;
    info_.expert_residency = eng_.expert_residency();
    info_.n_embd = eng_.n_embd();
    info_.logprobs = true;
    notes += eng_.load_report();
  }

  const serve::BackendInfo& info() const override { return info_; }
  int open() override { return eng_.open_slot(); }
  void close(int slot) override { eng_.close_slot(slot); }
  int position(int slot) const override { return eng_.position(slot); }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& it : items) {
      if (it.cancel_fn && it.cancel_fn()) continue;
      eng_.forward_tokens(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr, nullptr);
      stats_.prefill_tokens += it.tokens.size();
    }
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& it : items) {
      std::vector<float> logits;
      int32_t argmax = 0;
      eng_.forward_tokens(it.slot, {it.root}, true, &logits, &argmax);
      int32_t next_tok = argmax;
      if (it.cfg && it.st) {
        spec::SamplerState st_next = spec::advance(*it.st, *it.cfg, it.root).committed();
        spec::apply_mask_and_penalties(logits, *it.cfg, st_next);
        const auto dist = spec::truncate_softmax(logits, *it.cfg);
        if (!dist.empty()) {
          if (it.cfg->greedy()) {
            next_tok = dist.argmax();
          } else {
            const double u = spec::uniform(it.seed, eng_.position(it.slot), 0, 0, spec::Draw::Plain);
            const int32_t idx = spec::sample_index(dist, u);
            next_tok = dist.tok[static_cast<size_t>(std::clamp<int32_t>(idx, 0, static_cast<int32_t>(dist.size()) - 1))];
          }
        }
        *it.st = std::move(st_next);
      }
      it.out = {next_tok};
      if (it.want_top_logprobs >= 0) {
        it.logprobs.push_back(serve::compute_token_logprob(logits.data(), logits.size(), next_tok, it.want_top_logprobs));
      }
      stats_.decode_rows += 1;
    }
    stats_.windows += 1;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  serve::BackendStats stats() const override { return stats_; }

 private:
  Ds41Fitq2Engine eng_;
  serve::BackendInfo info_;
  serve::BackendStats stats_{};
};

}  // namespace

std::unique_ptr<serve::Backend> make_ds41_fitq2_backend(
    const ResolvedDs41Paths& rp,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes) {
  return std::make_unique<Ds41Fitq2ServeBackend>(rp, eos_tokens, parse_ds41_fitq2_cfg(opt), notes);
}

int run_ds41_fitq2_prefill(const ResolvedDs41Paths& rp,
                           const std::map<std::string, std::string>& opt) {
  Ds41Fitq2Engine eng(rp, parse_ds41_fitq2_cfg(opt));
  std::printf("load %.1f s\n%s", eng.load_seconds(), eng.load_report().c_str());
  const auto pit = opt.find("prompts");
  if (pit == opt.end() || pit->second.empty()) fail("ds41_fitq2 prefill: --prompts FILE is required");
  std::ifstream ifs(pit->second);
  if (!ifs) fail("ds41_fitq2 prefill: cannot read {}", pit->second);
  std::vector<int32_t> tokens;
  std::string tok;
  while (std::getline(ifs, tok, ',')) {
    try {
      tokens.push_back(std::stoi(tok));
    } catch (...) {}
  }
  if (tokens.empty()) fail("ds41_fitq2 prefill: no token ids in {}", pit->second);
  const int slot = eng.open_slot();
  const auto t0 = std::chrono::steady_clock::now();
  int32_t next_tok = 0;
  eng.forward_tokens(slot, tokens, false, nullptr, &next_tok);
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  eng.close_slot(slot);
  std::printf("ds41_fitq2 prefill: %zu tokens in %.3f s = %.1f tok/s (next=%d)\n",
              tokens.size(), dt, dt > 0 ? tokens.size() / dt : 0.0, next_tok);
  return 0;
}

}  // namespace vx::ds41
