#include "gpu/qwen4_fitq2_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <numeric>
#include <set>
#include <string_view>
#include <unordered_map>

#include "core/error.h"
#include "fitq/fitq2_file.h"
#include "gguf/gguf.h"
#include "gpu/gpu_fitq2_moe.cuh"
#include "model/qwen4exp.h"
#include "offload/cpu_fitq2_moe.h"
#include "platform/platform.h"
#include "serve/backend.h"
#include "serve/tokenizer.h"
#include "spec/philox.h"
#include "spec/sampler.h"

namespace vx::qwen4_fitq2 {

namespace {

using namespace vx::fitq2;
using namespace vx::fitq2::gpu;

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    fail("qwen4_fitq2 CUDA error in {}: {}", what, cudaGetErrorString(err));
  }
}

// ---- Lightweight zero-spill CUDA helper kernels for Qwen4Exp forward ops ----

__device__ __forceinline__ float d_silu_f(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_sigmoid_f(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float d_softplus_f(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float d_block_sum_f32(float v, float* sm) {
  const int tid = threadIdx.x;
  sm[tid] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s >= 1; s >>= 1) {
    if (tid < s) sm[tid] += sm[tid + s];
    __syncthreads();
  }
  return sm[0];
}

// Grouped RMSNorm: x[M, n_groups * group_dim], w[n_groups * group_dim] (or w_shared[group_dim] if w_repeat=1).
__global__ __launch_bounds__(256, 2) void k_q4f2_rms_norm_grouped(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int M, int n_groups, int group_dim, float eps, int w_repeat) {
  __shared__ float sm[256];
  const int g = blockIdx.x;
  const int m = blockIdx.y;
  if (g >= n_groups || m >= M) return;
  const float* xr = x + (static_cast<size_t>(m) * n_groups + g) * group_dim;
  float* yr = y + (static_cast<size_t>(m) * n_groups + g) * group_dim;
  const float* wr = w ? (w_repeat ? w : (w + static_cast<size_t>(g) * group_dim)) : nullptr;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  ss = d_block_sum_f32(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(group_dim) + eps);
  for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
    yr[i] = xr[i] * inv * (wr ? wr[i] : 1.0f);
  }
}

__global__ __launch_bounds__(256, 2) void k_q4f2_silu_div(float* __restrict__ x, size_t n, float inv_div) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = d_silu_f(x[i] * inv_div);
}

__global__ __launch_bounds__(256, 2) void k_q4f2_hc_combine(
    const float* __restrict__ normed, const float* __restrict__ mw,
    float* __restrict__ mixed, int M, int HC, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (i >= H || m >= M) return;
  const float* nr = normed + static_cast<size_t>(m) * HC * H;
  const float* mr = mw + static_cast<size_t>(m) * HC * H;
  float acc = 0.0f;
  for (int s = 0; s < HC; ++s) {
    acc += d_sigmoid_f(mr[s * H + i]) * nr[s * H + i];
  }
  mixed[static_cast<size_t>(m) * H + i] = acc / static_cast<float>(HC);
}

__global__ __launch_bounds__(256, 2) void k_q4f2_hc_inject(
    float* __restrict__ hyper, const float* __restrict__ y,
    const float* __restrict__ inj_raw, int M, int HC, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (i >= H || m >= M) return;
  const float yv = y[static_cast<size_t>(m) * H + i];
  const float* ir = inj_raw + static_cast<size_t>(m) * HC;
  float* hr = hyper + static_cast<size_t>(m) * HC * H;
  const float inv_hc = 1.0f / static_cast<float>(HC);
  for (int s = 0; s < HC; ++s) {
    const float g = 2.0f * d_sigmoid_f(ir[s] * inv_hc);
    hr[s * H + i] += yv * g;
  }
}

__global__ __launch_bounds__(256, 2) void k_q4f2_swiglu_mul(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = d_silu_f(g[i]) * u[i];
}

__global__ __launch_bounds__(256, 2) void k_q4f2_add_gated(
    float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ gate_logit,
    int M, int H) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (i >= H || m >= M) return;
  const float g = d_sigmoid_f(gate_logit[m]);
  dst[static_cast<size_t>(m) * H + i] += g * src[static_cast<size_t>(m) * H + i];
}

// Single-step GDN depthwise causal conv1d + SiLU + shift state (conv_k <= 8).
__global__ __launch_bounds__(256, 2) void k_q4f2_gdn_conv_step(
    const float* __restrict__ qkv, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ out_c,
    int conv_dim, int conv_k) {
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= conv_dim) return;
  const float* cw = conv_w + static_cast<size_t>(ch) * conv_k;
  float acc = 0.0f;
  for (int k = 0; k < conv_k - 1; ++k) {
    acc += cw[k] * conv_state[static_cast<size_t>(k) * conv_dim + ch];
  }
  const float cur = qkv[ch];
  acc += cw[conv_k - 1] * cur;
  out_c[ch] = d_silu_f(acc);
  for (int k = 0; k + 1 < conv_k - 1; ++k) {
    conv_state[static_cast<size_t>(k) * conv_dim + ch] = conv_state[static_cast<size_t>(k + 1) * conv_dim + ch];
  }
  if (conv_k > 1) {
    conv_state[static_cast<size_t>(conv_k - 2) * conv_dim + ch] = cur;
  }
}

// Single-step GDN delta-rule state update + gated RMSNorm per v_head (HF grouped key-head mapping: kh = h / (v_heads / k_heads)).
// 1 CTA (128 threads = vd) per v_head! Zero stack arrays -> 0 B spill!
__global__ __launch_bounds__(128, 2) void k_q4f2_gdn_recurrence_step(
    const float* __restrict__ c_vec,
    const float* __restrict__ z_vec,
    const float* __restrict__ a_vec,
    const float* __restrict__ b_vec,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_S,
    float* __restrict__ out_o,
    int k_heads, int v_heads, int kd, int vd, float eps) {
  __shared__ float sm_q[256];
  __shared__ float sm_k[256];
  __shared__ float sm_red[128];

  const int h = blockIdx.x;
  if (h >= v_heads) return;
  const int tid = threadIdx.x;
  const int kh = h / (v_heads / k_heads);
  const float* q_raw = c_vec + kh * kd;
  const float* k_raw = c_vec + (k_heads + kh) * kd;
  const float* v_raw = c_vec + 2 * k_heads * kd + h * vd;

  // L2-normalize q & k in SMEM (kd <= 256).
  float qss = 0.0f, kss = 0.0f;
  for (int i = tid; i < kd; i += blockDim.x) {
    const float qv = q_raw[i], kv = k_raw[i];
    sm_q[i] = qv;
    sm_k[i] = kv;
    qss += qv * qv;
    kss += kv * kv;
  }
  qss = d_block_sum_f32(qss, sm_red);
  const float q_inv = rsqrtf(qss + 1e-6f) * rsqrtf(static_cast<float>(kd));
  kss = d_block_sum_f32(kss, sm_red);
  const float k_inv = rsqrtf(kss + 1e-6f);
  for (int i = tid; i < kd; i += blockDim.x) {
    sm_q[i] *= q_inv;
    sm_k[i] *= k_inv;
  }
  __syncthreads();

  const float beta = d_sigmoid_f(b_vec[h]);
  const float decay = __expf(-__expf(a_log[h]) * d_softplus_f(a_vec[h] + dt_bias[h]));
  float* S = state_S + static_cast<size_t>(h) * kd * vd;

  // Each thread handles column(s) j of S[kd, vd] (vd == 128 -> 1 col/thread!).
  float o_val = 0.0f;
  if (tid < vd) {
    const int j = tid;
    float s_dot_k = 0.0f;
    for (int i = 0; i < kd; ++i) {
      const float s_new = S[i * vd + j] * decay;
      S[i * vd + j] = s_new;
      s_dot_k += s_new * sm_k[i];
    }
    const float delta = (v_raw[j] - s_dot_k) * beta;
    float acc = 0.0f;
    for (int i = 0; i < kd; ++i) {
      const float s_upd = S[i * vd + j] + sm_k[i] * delta;
      S[i * vd + j] = s_upd;
      acc += s_upd * sm_q[i];
    }
    o_val = acc;
  }

  // Per-head gated RMSNorm: norm(o) * ssm_norm[j] * silu/sigmoid(z) (matches Qwen4Exp).
  const float oss = d_block_sum_f32(tid < vd ? o_val * o_val : 0.0f, sm_red);
  const float o_inv = rsqrtf(oss / static_cast<float>(vd) + eps);
  if (tid < vd) {
    out_o[h * vd + tid] = o_val * o_inv * ssm_norm[tid] * d_sigmoid_f(z_vec[h * vd + tid]);
  }
}

// QSA: split Q+gate, apply Q/K RMSNorm + partial RoPE, and store K/V into slot cache at `pos`.
__global__ __launch_bounds__(256, 2) void k_q4f2_qsa_prep_q(
    const float* __restrict__ qg, const float* __restrict__ q_norm,
    const float* __restrict__ inv_freq,
    float* __restrict__ q_out, float* __restrict__ gate_out,
    int q_heads, int hd, int rot, int pos, float eps) {
  __shared__ float sm[256];
  const int h = blockIdx.x;
  if (h >= q_heads) return;
  const float* qr = qg + static_cast<size_t>(h) * 2 * hd;
  const float* gr = qr + hd;
  float* qo = q_out + static_cast<size_t>(h) * hd;
  float* go = gate_out + static_cast<size_t>(h) * hd;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    const float v = qr[i];
    ss += v * v;
    go[i] = gr[i];
  }
  ss = d_block_sum_f32(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(hd) + eps);
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    qo[i] = qr[i] * inv * q_norm[i];
  }
  __syncthreads();

  const int half = rot >> 1;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float ang = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    __sincosf(ang, &s, &c);
    const float x1 = qo[i];
    const float x2 = qo[i + half];
    qo[i] = x1 * c - x2 * s;
    qo[i + half] = x2 * c + x1 * s;
  }
}

__global__ __launch_bounds__(256, 2) void k_q4f2_qsa_prep_kv(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ k_norm, const float* __restrict__ inv_freq,
    float* __restrict__ k_cache_pos, float* __restrict__ v_cache_pos,
    int kv_heads, int hd, int rot, int pos, float eps) {
  __shared__ float sm[256];
  const int j = blockIdx.x;
  if (j >= kv_heads) return;
  const float* kr = k_in + static_cast<size_t>(j) * hd;
  const float* vr = v_in + static_cast<size_t>(j) * hd;
  float* ko = k_cache_pos + static_cast<size_t>(j) * hd;
  float* vo = v_cache_pos + static_cast<size_t>(j) * hd;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    const float v = kr[i];
    ss += v * v;
    vo[i] = vr[i];
  }
  ss = d_block_sum_f32(ss, sm);
  const float inv = rsqrtf(ss / static_cast<float>(hd) + eps);
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    ko[i] = kr[i] * inv * k_norm[i];
  }
  __syncthreads();

  const int half = rot >> 1;
  for (int i = threadIdx.x; i < half; i += blockDim.x) {
    const float ang = static_cast<float>(pos) * inv_freq[i];
    float s, c;
    __sincosf(ang, &s, &c);
    const float x1 = ko[i];
    const float x2 = ko[i + half];
    ko[i] = x1 * c - x2 * s;
    ko[i + half] = x2 * c + x1 * s;
  }
}

// Causal GQA Flash-style online-softmax decode attention over [0..pos] + output sigmoid(gate).
// 1 CTA (256 threads = hd) per q_head! Zero stack arrays -> 0 B spill!
__global__ __launch_bounds__(256, 2) void k_q4f2_qsa_attn_decode(
    const float* __restrict__ q_all,
    const float* __restrict__ gate_all,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ att_out,
    int q_heads, int kv_heads, int hd, int seq_len) {
  __shared__ float sm_q[256];
  __shared__ float sm_red[256];

  const int h = blockIdx.x;
  if (h >= q_heads) return;
  const int tid = threadIdx.x;
  const int j = h / (q_heads / kv_heads);
  const float scale = rsqrtf(static_cast<float>(hd));

  if (tid < hd) sm_q[tid] = q_all[static_cast<size_t>(h) * hd + tid];
  __syncthreads();

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc_v = 0.0f;

  for (int t = 0; t < seq_len; ++t) {
    const float* kt = k_cache + (static_cast<size_t>(t) * kv_heads + j) * hd;
    const float* vt = v_cache + (static_cast<size_t>(t) * kv_heads + j) * hd;
    const float p = (tid < hd) ? (sm_q[tid] * kt[tid]) : 0.0f;
    const float score = d_block_sum_f32(p, sm_red) * scale;

    const float m_new = fmaxf(m_max, score);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(score - m_new);
    l_sum = l_sum * alpha + beta;
    if (tid < hd) {
      acc_v = acc_v * alpha + beta * vt[tid];
    }
    m_max = m_new;
  }

  if (tid < hd) {
    const float g = d_sigmoid_f(gate_all[static_cast<size_t>(h) * hd + tid]);
    att_out[static_cast<size_t>(h) * hd + tid] = (l_sum > 0.0f ? (acc_v / l_sum) : 0.0f) * g;
  }
}

// Router softmax + top-K + renorm on GPU (E <= 512, top_k <= 16).
__global__ __launch_bounds__(256, 2) void k_q4f2_router_topk(
    const float* __restrict__ logits, int M, int E, int top_k,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
  __shared__ float sm_prob[512];
  __shared__ float sm_red[256];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const float* lg = logits + static_cast<size_t>(m) * E;

  float mx = -1e30f;
  for (int e = tid; e < E; e += blockDim.x) mx = fmaxf(mx, lg[e]);
  sm_red[tid] = mx;
  __syncthreads();
  for (int s = blockDim.x >> 1; s >= 1; s >>= 1) {
    if (tid < s) sm_red[tid] = fmaxf(sm_red[tid], sm_red[tid + s]);
    __syncthreads();
  }
  const float gmx = sm_red[0];

  float psum = 0.0f;
  for (int e = tid; e < E; e += blockDim.x) {
    const float p = __expf(lg[e] - gmx);
    sm_prob[e] = p;
    psum += p;
  }
  const float gsum = d_block_sum_f32(psum, sm_red);
  const float inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 1.0f;
  for (int e = tid; e < E; e += blockDim.x) sm_prob[e] *= inv_s;
  __syncthreads();

  if (tid == 0) {
    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = 0;
      float best_p = -1.0f;
      for (int e = 0; e < E; ++e) {
        if (sm_prob[e] > best_p) {
          best_p = sm_prob[e];
          best_e = e;
        }
      }
      out_ids[m * top_k + k] = best_e;
      out_weights[m * top_k + k] = best_p;
      top_sum += best_p;
      sm_prob[best_e] = -2.0f;
    }
    const float inv_t = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
    for (int k = 0; k < top_k; ++k) out_weights[m * top_k + k] *= inv_t;
  }
}

// Helper: copy any FITQ 2.0 exact tensor (F32/F16/BF16) to host FP32 vector.
std::vector<float> load_exact_f32(const Fitq2Model& f2, const TensorRecord& rec, float add_bias = 0.0f) {
  std::vector<float> v;
  f2.decode_tensor_to_fp32(rec, v, false);
  if (add_bias != 0.0f) {
    for (auto& x : v) x += add_bias;
  }
  return v;
}

std::vector<int64_t> load_exact_i64(const Fitq2Model& f2, const TensorRecord& rec) {
  size_t elems = 1;
  for (int64_t d : rec.shape) elems *= static_cast<size_t>(d);
  std::vector<int64_t> out(elems, 0);
  const uint8_t* p = f2.data_ptr(rec);
  if (rec.dtype == ExactDtype::I64) {
    std::memcpy(out.data(), p, elems * sizeof(int64_t));
  } else if (rec.dtype == ExactDtype::I32) {
    for (size_t i = 0; i < elems; ++i) {
      int32_t v = 0;
      std::memcpy(&v, p + 4 * i, 4);
      out[i] = v;
    }
  }
  return out;
}

int64_t py_mod(int64_t a, int64_t m) {
  const int64_t r = a % m;
  return r < 0 ? r + m : r;
}

}  // namespace

struct Qwen4Fitq2Engine::Impl {
  const gguf::ModelFiles& mf;
  const Fitq2Model& f2;
  const model::HParams hp;
  const std::vector<model::LayerKind> kinds;
  Config cfg;

  cudaStream_t stream = nullptr;
  Fitq2ActScratch scratch;

  // Device allocations owned by this engine (freed cleanly in destructor).
  std::vector<void*> dev_allocs;
  std::unordered_map<std::string, const uint32_t*> d_signs_cache;

  void* alloc_dev(size_t bytes) {
    void* p = nullptr;
    check_cuda(cudaMalloc(&p, std::max<size_t>(bytes, 16u)), "alloc_dev");
    dev_allocs.push_back(p);
    return p;
  }

  template <typename T>
  T* upload_vec(const std::vector<T>& v) {
    T* p = static_cast<T*>(alloc_dev(v.size() * sizeof(T)));
    if (!v.empty()) check_cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload_vec");
    return p;
  }

  const uint32_t* upload_signs_by_name(const std::string& sign_name) {
    if (sign_name.empty()) return nullptr;
    auto it = d_signs_cache.find(sign_name);
    if (it != d_signs_cache.end()) return it->second;
    const TensorRecord& srec = f2.require(sign_name);
    const size_t nb = static_cast<size_t>(srec.bits.nbytes);
    uint32_t* dp = static_cast<uint32_t*>(alloc_dev(nb));
    check_cuda(cudaMemcpy(dp, f2.signs_bits_bytes(srec), nb, cudaMemcpyHostToDevice), "upload_signs");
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
    d.a8_block_size = f2.a8_block_size().value_or(0);

    if (rec.kind == StorageKind::Packed) {
      const size_t sb = static_cast<size_t>(rec.streams.nbytes);
      const size_t rb = static_cast<size_t>(rec.s_row.nbytes);
      uint32_t* ds = static_cast<uint32_t*>(alloc_dev(sb));
      float* dr = static_cast<float*>(alloc_dev(rb));
      check_cuda(cudaMemcpy(ds, f2.streams_ptr(rec), sb, cudaMemcpyHostToDevice), "upload_mat.streams");
      check_cuda(cudaMemcpy(dr, f2.s_row_ptr(rec), rb, cudaMemcpyHostToDevice), "upload_mat.s_row");
      d.d_streams = ds;
      d.d_s_row = dr;
    } else if (rec.kind == StorageKind::Plain8) {
      const size_t ub = static_cast<size_t>(rec.u8.nbytes);
      const size_t rb = static_cast<size_t>(rec.s_row.nbytes);
      uint8_t* du = static_cast<uint8_t*>(alloc_dev(ub));
      float* dr = static_cast<float*>(alloc_dev(rb));
      check_cuda(cudaMemcpy(du, f2.u8_ptr(rec), ub, cudaMemcpyHostToDevice), "upload_mat.u8");
      check_cuda(cudaMemcpy(dr, f2.s_row_ptr(rec), rb, cudaMemcpyHostToDevice), "upload_mat.s_row");
      d.d_u8 = du;
      d.d_s_row = dr;
    } else if (rec.kind == StorageKind::Exact) {
      const size_t db = static_cast<size_t>(rec.data.nbytes);
      uint8_t* dd = static_cast<uint8_t*>(alloc_dev(db));
      check_cuda(cudaMemcpy(dd, f2.data_ptr(rec), db, cudaMemcpyHostToDevice), "upload_mat.exact");
      d.d_u8 = dd;
    } else {
      fail("qwen4_fitq2: unsupported matrix storage kind '{}' on '{}'", storage_kind_name(rec.kind), rec.name);
    }

    if (rec.rot_in > 1 && !rec.sign_in.empty()) {
      d.d_sig_in = upload_signs_by_name(rec.sign_in);
    }
    if (rec.rot_out > 1 && rec.has_out_signs) {
      const size_t ob = static_cast<size_t>(rec.out_signs.nbytes);
      uint32_t* dob = static_cast<uint32_t*>(alloc_dev(ob));
      check_cuda(cudaMemcpy(dob, f2.out_signs_bytes(rec), ob, cudaMemcpyHostToDevice), "upload_mat.out_signs");
      d.d_sig_out = dob;
    }
    return d;
  }

  const TensorRecord* find_prefixed(const std::string& suffix) const {
    if (const auto* r = f2.find("model.language_model." + suffix)) return r;
    return f2.find(suffix);
  }
  const TensorRecord& require_prefixed(const std::string& suffix) const {
    if (const auto* r = find_prefixed(suffix)) return *r;
    fail("qwen4_fitq2: missing required FITQ 2.0 tensor 'model.language_model.{}'", suffix);
  }

  struct HcDev {
    float* d_norm = nullptr;
    Fitq2MatDesc down{};
    Fitq2MatDesc up{};
    Fitq2MatDesc inject{};
    bool has_inject = false;
  };

  struct LayerDev {
    model::LayerKind kind = model::LayerKind::GDN;
    HcDev hc_attn{};
    HcDev hc_ffn{};

    // GDN
    Fitq2MatDesc gdn_qkv{}, gdn_z{}, gdn_a{}, gdn_b{}, gdn_out{};
    float *d_a_log = nullptr, *d_dt_bias = nullptr, *d_conv_w = nullptr, *d_ssm_norm = nullptr;

    // QSA
    Fitq2MatDesc q_proj{}, k_proj{}, v_proj{}, o_proj{}, idx_qk{};
    float *d_q_norm = nullptr, *d_k_norm = nullptr;

    // MoE
    Fitq2MatDesc router{}, sh_gate{}, sh_up{}, sh_down{}, sh_expert_gate{};
    Fitq2MoeLayerMeta moe_meta{};
    std::vector<cpu::CpuExpertView> cpu_experts;
    std::vector<uint8_t> cpu_mask;  // 1 = cold CPU-offloaded expert
    bool has_cpu_experts = false;

    // Optional PLE
    bool has_ple = false;
    Fitq2MatDesc ple_key{}, ple_value{};
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w;
    std::vector<cpu::CpuTableView> ple_shards;
    int64_t ple_rows_per_shard = 0;
    std::vector<int64_t> ple_mult, ple_offsets, ple_sizes;
  };

  std::vector<LayerDev> layers;
  HcDev hc_out{};
  Fitq2MatDesc lm_head{};
  cpu::CpuTableView embed_tbl{};
  float* d_inv_freq = nullptr;

  // Per-slot state
  struct Slot {
    bool in_use = false;
    int pos = 0;
    std::vector<int32_t> history;
    std::unordered_map<int, std::vector<float>> ple_conv_hist;
    std::vector<float*> d_conv_state;  // [n_layer] for GDN
    std::vector<float*> d_gdn_S;       // [n_layer] for GDN
    std::vector<float*> d_k_cache;     // [n_layer] for QSA [max_ctx, kv_heads, hd]
    std::vector<float*> d_v_cache;     // [n_layer] for QSA
  };
  std::vector<Slot> slots;

  // Activation workspace (single-stream decode/prefill)
  int H = 0, HC = 0, HCH = 0, kd = 128, vd = 128, k_heads = 16, v_heads = 48, conv_dim = 0, conv_k = 4;
  int q_heads = 24, kv_heads = 2, hd = 256, rot_dim = 64;
  float eps = 1e-6f;
  float *d_hyper = nullptr, *d_normed = nullptr, *d_hc_t = nullptr, *d_hc_mw = nullptr;
  float *d_mixed = nullptr, *d_inj = nullptr, *d_y = nullptr;
  float *d_qkv = nullptr, *d_c = nullptr, *d_z = nullptr, *d_a = nullptr, *d_b = nullptr, *d_o = nullptr;
  float *d_qg = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr;
  float *d_router_logits = nullptr, *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_mid = nullptr, *d_sh_out = nullptr;
  float *d_sh_gate_logit = nullptr, *d_logits = nullptr;
  int32_t* d_topk_ids = nullptr;
  float* d_topk_weights = nullptr;

  bool has_mtp = false;
  bool has_vision = false;
  double expert_residency = 1.0;
  double load_s = 0.0;
  std::string report;

  Impl(const gguf::ModelFiles& mf_, const model::ModelBinding& mb, const Config& cfg_)
      : mf(mf_), f2(*mf_.fitq2()), hp(mb.hp), kinds(mb.kinds), cfg(cfg_) {
    const auto t0 = std::chrono::steady_clock::now();
    check_cuda(cudaSetDevice(cfg.device), "cudaSetDevice");
    check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    H = hp.n_embd;
    HC = hp.hc_count > 0 ? hp.hc_count : 4;
    HCH = H * HC;
    eps = static_cast<float>(hp.rms_eps > 0 ? hp.rms_eps : 1e-6);
    k_heads = hp.ssm_group;
    v_heads = hp.ssm_dt_rank;
    kd = hp.ssm_state;
    vd = hp.ssm_inner / std::max(1, v_heads);
    conv_dim = 2 * k_heads * kd + v_heads * vd;
    conv_k = hp.ssm_conv_kernel;
    q_heads = hp.n_head;
    kv_heads = hp.n_head_kv;
    hd = hp.key_length;
    rot_dim = std::max(2, hd / 4);

    // Precompute RoPE inverse frequencies.
    std::vector<float> inv_f(static_cast<size_t>(rot_dim / 2));
    const double theta = hp.rope_base > 0 ? hp.rope_base : 1e7;
    for (int i = 0; i < rot_dim / 2; ++i) {
      inv_f[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(theta, (2.0 * i) / rot_dim));
    }
    d_inv_freq = upload_vec(inv_f);

    has_mtp = mb.has_mtp;
    for (const auto& rec : f2.records()) {
      if (rec.name.rfind("model.visual.", 0) == 0 || rec.name.rfind("vision_tower.", 0) == 0) {
        has_vision = true;
        break;
      }
    }

    // Host embedding table (0 VRAM).
    embed_tbl = cpu::CpuTableView::from_record(f2, require_prefixed("embed_tokens.weight"));

    // Final HC mixer & LM head.
    {
      hc_out.d_norm = upload_vec(load_exact_f32(f2, require_prefixed("hyper_connection_mixer.hc_norm.weight"), 1.0f));
      hc_out.down = upload_mat(require_prefixed("hyper_connection_mixer.input_mix_weight_down.weight"));
      hc_out.up = upload_mat(require_prefixed("hyper_connection_mixer.input_mix_weight_up.weight"));
      hc_out.has_inject = false;
      lm_head = upload_mat(f2.require("lm_head.weight"));
    }

    // Load dense weights for all layers first.
    layers.resize(static_cast<size_t>(hp.n_layer));
    const std::set<int> ple_set(hp.ple_layers.begin(), hp.ple_layers.end());
    for (int l = 0; l < hp.n_layer; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      L.kind = kinds[static_cast<size_t>(l)];
      const std::string lp = "layers." + std::to_string(l) + ".";

      auto load_hc = [&](const std::string& pfx) -> HcDev {
        HcDev hc{};
        hc.d_norm = upload_vec(load_exact_f32(f2, require_prefixed(lp + pfx + ".hc_norm.weight"), 1.0f));
        hc.down = upload_mat(require_prefixed(lp + pfx + ".input_mix_weight_down.weight"));
        hc.up = upload_mat(require_prefixed(lp + pfx + ".input_mix_weight_up.weight"));
        hc.inject = upload_mat(require_prefixed(lp + pfx + ".block_inject_weight.weight"));
        hc.has_inject = true;
        return hc;
      };
      L.hc_attn = load_hc("attn_hyper_connection");
      L.hc_ffn = load_hc("mlp_hyper_connection");

      if (L.kind == model::LayerKind::GDN) {
        L.gdn_qkv = upload_mat(require_prefixed(lp + "linear_attn.in_proj_qkv.weight"));
        L.gdn_z = upload_mat(require_prefixed(lp + "linear_attn.in_proj_z.weight"));
        L.gdn_a = upload_mat(require_prefixed(lp + "linear_attn.in_proj_a.weight"));
        L.gdn_b = upload_mat(require_prefixed(lp + "linear_attn.in_proj_b.weight"));
        L.gdn_out = upload_mat(require_prefixed(lp + "linear_attn.out_proj.weight"));
        L.d_a_log = upload_vec(load_exact_f32(f2, require_prefixed(lp + "linear_attn.A_log")));
        L.d_dt_bias = upload_vec(load_exact_f32(f2, require_prefixed(lp + "linear_attn.dt_bias")));
        L.d_conv_w = upload_vec(load_exact_f32(f2, require_prefixed(lp + "linear_attn.conv1d.weight")));
        L.d_ssm_norm = upload_vec(load_exact_f32(f2, require_prefixed(lp + "linear_attn.norm.weight")));
      } else {
        L.q_proj = upload_mat(require_prefixed(lp + "self_attn.q_proj.weight"));
        L.k_proj = upload_mat(require_prefixed(lp + "self_attn.k_proj.weight"));
        L.v_proj = upload_mat(require_prefixed(lp + "self_attn.v_proj.weight"));
        L.o_proj = upload_mat(require_prefixed(lp + "self_attn.o_proj.weight"));
        if (const auto* ix = find_prefixed(lp + "self_attn.indexer.index_qk_proj.weight")) {
          L.idx_qk = upload_mat(*ix);
        }
        L.d_q_norm = upload_vec(load_exact_f32(f2, require_prefixed(lp + "self_attn.q_norm.weight"), 1.0f));
        L.d_k_norm = upload_vec(load_exact_f32(f2, require_prefixed(lp + "self_attn.k_norm.weight"), 1.0f));
      }

      L.router = upload_mat(require_prefixed(lp + "mlp.gate.weight"));
      L.sh_gate = upload_mat(require_prefixed(lp + "mlp.shared_expert.gate_proj.weight"));
      L.sh_up = upload_mat(require_prefixed(lp + "mlp.shared_expert.up_proj.weight"));
      L.sh_down = upload_mat(require_prefixed(lp + "mlp.shared_expert.down_proj.weight"));
      L.sh_expert_gate = upload_mat(require_prefixed(lp + "mlp.shared_expert_gate.weight"));

      if (ple_set.count(l)) {
        L.has_ple = true;
        L.ple_key = upload_mat(require_prefixed(lp + "ple.key_proj.weight"));
        L.ple_value = upload_mat(require_prefixed(lp + "ple.value_proj.weight"));
        if (const auto* r = find_prefixed(lp + "ple.norm_key.weight")) L.ple_norm_key = load_exact_f32(f2, *r, 1.0f);
        if (const auto* r = find_prefixed(lp + "ple.norm_query.weight")) L.ple_norm_query = load_exact_f32(f2, *r, 1.0f);
        if (const auto* r = find_prefixed(lp + "ple.norm_conv.weight")) L.ple_norm_conv = load_exact_f32(f2, *r, 1.0f);
        if (const auto* r = find_prefixed(lp + "ple.conv1d.weight")) L.ple_conv_w = load_exact_f32(f2, *r);
        L.ple_mult = load_exact_i64(f2, require_prefixed(lp + "ple.ple_embedding.layer_multipliers"));
        L.ple_offsets = load_exact_i64(f2, require_prefixed(lp + "ple.ple_embedding.ngram_heads_offsets"));
        L.ple_sizes = load_exact_i64(f2, require_prefixed(lp + "ple.ple_embedding.ngram_heads_vocab_sizes"));
        for (int s = 0;; ++s) {
          const auto* sr = find_prefixed(lp + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
          if (!sr) break;
          L.ple_shards.push_back(cpu::CpuTableView::from_record(f2, *sr));
        }
        if (!L.ple_shards.empty()) L.ple_rows_per_shard = L.ple_shards[0].rows;
      }
    }

    // Allocate slot KV / GDN recurrent states + scratch activations BEFORE computing expert VRAM budget.
    slots.resize(static_cast<size_t>(cfg.max_requests));
    for (int s = 0; s < cfg.max_requests; ++s) {
      Slot& sl = slots[static_cast<size_t>(s)];
      sl.d_conv_state.assign(static_cast<size_t>(hp.n_layer), nullptr);
      sl.d_gdn_S.assign(static_cast<size_t>(hp.n_layer), nullptr);
      sl.d_k_cache.assign(static_cast<size_t>(hp.n_layer), nullptr);
      sl.d_v_cache.assign(static_cast<size_t>(hp.n_layer), nullptr);
      for (int l = 0; l < hp.n_layer; ++l) {
        if (kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) {
          sl.d_conv_state[static_cast<size_t>(l)] =
              static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, conv_k - 1)) * conv_dim * sizeof(float)));
          sl.d_gdn_S[static_cast<size_t>(l)] =
              static_cast<float*>(alloc_dev(static_cast<size_t>(v_heads) * kd * vd * sizeof(float)));
        } else {
          const size_t kv_bytes = static_cast<size_t>(cfg.max_context) * kv_heads * hd * sizeof(float);
          sl.d_k_cache[static_cast<size_t>(l)] = static_cast<float*>(alloc_dev(kv_bytes));
          sl.d_v_cache[static_cast<size_t>(l)] = static_cast<float*>(alloc_dev(kv_bytes));
        }
      }
    }

    d_hyper = static_cast<float*>(alloc_dev(static_cast<size_t>(HCH) * sizeof(float)));
    d_normed = static_cast<float*>(alloc_dev(static_cast<size_t>(HCH) * sizeof(float)));
    d_hc_t = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(H, hp.hc_low_rank)) * sizeof(float)));
    d_hc_mw = static_cast<float*>(alloc_dev(static_cast<size_t>(HCH) * sizeof(float)));
    d_mixed = static_cast<float*>(alloc_dev(static_cast<size_t>(H) * sizeof(float)));
    d_inj = static_cast<float*>(alloc_dev(static_cast<size_t>(HC) * sizeof(float)));
    d_y = static_cast<float*>(alloc_dev(static_cast<size_t>(H) * sizeof(float)));
    d_qkv = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(conv_dim, H)) * sizeof(float)));
    d_c = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(conv_dim, H)) * sizeof(float)));
    d_z = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(v_heads * vd, H)) * sizeof(float)));
    d_a = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(v_heads, 16)) * sizeof(float)));
    d_b = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(v_heads, 16)) * sizeof(float)));
    d_o = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(v_heads * vd, q_heads * hd)) * sizeof(float)));
    d_qg = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, q_heads * hd * 2)) * sizeof(float)));
    d_q = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, q_heads * hd)) * sizeof(float)));
    d_gate = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, q_heads * hd)) * sizeof(float)));
    d_k = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, kv_heads * hd)) * sizeof(float)));
    d_v = static_cast<float*>(alloc_dev(static_cast<size_t>(std::max(1, kv_heads * hd)) * sizeof(float)));
    d_router_logits = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.n_expert) * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(alloc_dev(static_cast<size_t>(hp.n_expert_used) * sizeof(int32_t)));
    d_topk_weights = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.n_expert_used) * sizeof(float)));
    d_sh_g = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.shared_ff) * sizeof(float)));
    d_sh_u = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.shared_ff) * sizeof(float)));
    d_sh_mid = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.shared_ff) * sizeof(float)));
    d_sh_out = static_cast<float*>(alloc_dev(static_cast<size_t>(H) * sizeof(float)));
    d_sh_gate_logit = static_cast<float*>(alloc_dev(16 * sizeof(float)));
    d_logits = static_cast<float*>(alloc_dev(static_cast<size_t>(hp.n_vocab) * sizeof(float)));

    // Determine VRAM budget for routed experts (supports mixed 1..3 codes + hybrid CPU AVX2 offload!).
    size_t free_b = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const uint64_t margin_b = static_cast<uint64_t>(std::max(0.0, cfg.vram_margin_gb) * 1e9);
    uint64_t exp_budget = (free_b > margin_b) ? (free_b - margin_b) : 0ULL;
    if (cfg.expert_vram_gb >= 0.0) {
      exp_budget = std::min(exp_budget, static_cast<uint64_t>(cfg.expert_vram_gb * 1e9));
    }

    // Bind host CpuExpertView for all experts across all layers and upload VRAM subset greedily balanced across layers.
    uint64_t used_exp_bytes = 0;
    size_t vram_experts = 0;
    const size_t total_experts = static_cast<size_t>(hp.n_layer) * static_cast<size_t>(hp.n_expert);
    std::vector<std::vector<Fitq2ExpertDesc>> h_edescs(static_cast<size_t>(hp.n_layer));
    std::set<std::string> distinct_codes;

    for (int l = 0; l < hp.n_layer; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      L.cpu_experts.resize(static_cast<size_t>(hp.n_expert));
      L.cpu_mask.assign(static_cast<size_t>(hp.n_expert), 1);
      h_edescs[static_cast<size_t>(l)].resize(static_cast<size_t>(hp.n_expert));
      L.moe_meta.n_experts = hp.n_expert;
      L.moe_meta.hidden_dim = H;
      L.moe_meta.inter_dim = hp.expert_ff;
      L.moe_meta.a8_block_size = f2.a8_block_size().value_or(0);
      L.moe_meta.shared_gu_rot_in = true;
      L.moe_meta.gu_rot_in = -1;
      L.moe_meta.all_down_rot_in_1_or_128 = true;
      L.moe_meta.max_down_rot_in = 1;
      const std::string ep = "layers." + std::to_string(l) + ".mlp.experts.";
      for (int e = 0; e < hp.n_expert; ++e) {
        const std::string eb = ep + std::to_string(e) + ".";
        const TensorRecord& gu_rec = require_prefixed(eb + "gate_up");
        const TensorRecord& dn_rec = require_prefixed(eb + "down");
        L.cpu_experts[static_cast<size_t>(e)].fused_gate_up = true;
        L.cpu_experts[static_cast<size_t>(e)].gate_up = cpu::CpuMatView::from_record(f2, gu_rec);
        L.cpu_experts[static_cast<size_t>(e)].down = cpu::CpuMatView::from_record(f2, dn_rec);
        if (gu_rec.kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(gu_rec.code));
        if (dn_rec.kind == StorageKind::Packed) distinct_codes.insert(fitq2_code_name(dn_rec.code));
      }
    }

    // Round-robin by expert index across layers so partial VRAM offload balances uniformly across all 40 layers.
    for (int e = 0; e < hp.n_expert; ++e) {
      for (int l = 0; l < hp.n_layer; ++l) {
        const std::string eb = "layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
        const TensorRecord& gu_rec = require_prefixed(eb + "gate_up");
        const TensorRecord& dn_rec = require_prefixed(eb + "down");
        uint64_t need = 0;
        for (const auto& [_, pl] : gu_rec.parts) need += pl.nbytes;
        for (const auto& [_, pl] : dn_rec.parts) need += pl.nbytes;
        if (used_exp_bytes + need > exp_budget) continue;

        const Fitq2MatDesc gmd = upload_mat(gu_rec);
        const Fitq2MatDesc dmd = upload_mat(dn_rec);
        Fitq2ExpertDesc& ed = h_edescs[static_cast<size_t>(l)][static_cast<size_t>(e)];
        ed.in_vram = 1;
        ed.fused_gate_up = 1;
        ed.gu_kind = gmd.kind;
        ed.down_kind = dmd.kind;
        ed.gu_code = gmd.code;
        ed.down_code = dmd.code;
        ed.gu_unit = gmd.unit;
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

    for (int l = 0; l < hp.n_layer; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];
      if (L.moe_meta.gu_rot_in < 0) L.moe_meta.gu_rot_in = 1;
      L.moe_meta.d_experts = upload_vec(h_edescs[static_cast<size_t>(l)]);
      L.has_cpu_experts = std::any_of(L.cpu_mask.begin(), L.cpu_mask.end(), [](uint8_t m) { return m != 0; });
    }

    expert_residency = total_experts > 0 ? static_cast<double>(vram_experts) / static_cast<double>(total_experts) : 1.0;
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::string codes_csv;
    for (const auto& c : distinct_codes) {
      if (!codes_csv.empty()) codes_csv += ",";
      codes_csv += c;
    }
    report = std::format(
        "qwen4_fitq2: {} layers, {} experts (codes [{}]), VRAM residency {:.1f}% ({}/{} experts, {:.2f} GB), "
        "host_ple={}, mtp={}, vision={}, a8_block={}\n",
        hp.n_layer, hp.n_expert, codes_csv, expert_residency * 100.0, vram_experts, total_experts,
        static_cast<double>(used_exp_bytes) / 1e9, !hp.ple_layers.empty(), has_mtp, has_vision,
        f2.a8_block_size().value_or(0));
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
      check_cuda(scratch.ensure_linear(M, max_dim, b_a8), "shared_a8.ensure");
      check_cuda(launch_fitq2_rot_quant_a8_f32(
                     d_x, M, m0.K, m0.d_sig_in, m0.rot_in, b_a8,
                     scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream),
                 "shared_a8.quant");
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

  void run_linear_triple_shared_a8(const Fitq2MatDesc& m0, float* y0, const char* tag0,
                                   const Fitq2MatDesc& m1, float* y1, const char* tag1,
                                   const Fitq2MatDesc& m2, float* y2, const char* tag2,
                                   const float* d_x, int M, bool use_a8) {
    const bool m01 = can_share_a8(m0, m1, use_a8);
    const bool m02 = can_share_a8(m0, m2, use_a8);
    if (m01 || m02) {
      const int b_a8 = static_cast<int>(effective_a8_block_size(m0.K, m0.a8_block_size));
      int max_dim = std::max(m0.K, m0.N);
      if (m01) max_dim = std::max(max_dim, m1.N);
      if (m02) max_dim = std::max(max_dim, m2.N);
      check_cuda(scratch.ensure_linear(M, max_dim, b_a8), "shared_a8_3.ensure");
      check_cuda(launch_fitq2_rot_quant_a8_f32(
                     d_x, M, m0.K, m0.d_sig_in, m0.rot_in, b_a8,
                     scratch.d_a8, scratch.d_scale, scratch.d_sum_a, scratch.d_rot_tmp, stream),
                 "shared_a8_3.quant");
      check_cuda(launch_fitq2_linear_prequant_a8(
                     m0, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, y0, scratch, false, stream),
                 tag0);
      if (m01) {
        check_cuda(launch_fitq2_linear_prequant_a8(
                       m1, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, y1, scratch, false, stream),
                   tag1);
      }
      if (m02) {
        check_cuda(launch_fitq2_linear_prequant_a8(
                       m2, scratch.d_a8, scratch.d_scale, scratch.d_sum_a, M, b_a8, y2, scratch, false, stream),
                   tag2);
      }
      if (!m01) check_cuda(launch_fitq2_linear_f32(m1, d_x, M, y1, scratch, use_a8, false, false, stream), tag1);
      if (!m02) check_cuda(launch_fitq2_linear_f32(m2, d_x, M, y2, scratch, use_a8, false, false, stream), tag2);
      return;
    }
    check_cuda(launch_fitq2_linear_f32(m0, d_x, M, y0, scratch, use_a8, false, false, stream), tag0);
    run_linear_pair_shared_a8(m1, y1, tag1, m2, y2, tag2, d_x, M, use_a8);
  }

  void run_hc_mix(const HcDev& hc) {
    k_q4f2_rms_norm_grouped<<<dim3(HC, 1), 256, 0, stream>>>(d_hyper, hc.d_norm, d_normed, 1, HC, H, eps, 0);
    check_cuda(launch_fitq2_linear_f32(hc.down, d_normed, 1, d_hc_t, scratch, !cfg.exact_mode, false, false, stream),
               "hc.down");
    const int lr = hc.down.N;
    k_q4f2_silu_div<<<(lr + 255) / 256, 256, 0, stream>>>(d_hc_t, static_cast<size_t>(lr), 1.0f / static_cast<float>(HC));
    check_cuda(launch_fitq2_linear_f32(hc.up, d_hc_t, 1, d_hc_mw, scratch, !cfg.exact_mode, false, false, stream),
               "hc.up");
    k_q4f2_hc_combine<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(d_normed, d_hc_mw, d_mixed, 1, HC, H);
    if (hc.has_inject) {
      check_cuda(launch_fitq2_linear_f32(hc.inject, d_normed, 1, d_inj, scratch, false, false, false, stream),
                 "hc.inject");
    }
  }

  void step_one_token(Slot& sl, int32_t tok, bool want_logits, std::vector<float>* logits_out, int32_t* argmax_out) {
    if (sl.pos >= cfg.max_context) fail("qwen4_fitq2: slot exceeded max_context {}", cfg.max_context);
    sl.history.push_back(tok);

    // 1. Host embedding lookup -> broadcast across HC streams.
    std::vector<float> h_emb(static_cast<size_t>(H));
    const int64_t safe_tok = std::clamp<int64_t>(tok, 0, embed_tbl.rows - 1);
    cpu::table_lookup_row_f32(embed_tbl, safe_tok, h_emb.data());
    std::vector<float> h_hyper(static_cast<size_t>(HCH));
    for (int s = 0; s < HC; ++s) {
      std::memcpy(h_hyper.data() + static_cast<size_t>(s) * H, h_emb.data(), static_cast<size_t>(H) * sizeof(float));
    }
    check_cuda(cudaMemcpyAsync(d_hyper, h_hyper.data(), static_cast<size_t>(HCH) * sizeof(float),
                               cudaMemcpyHostToDevice, stream), "upload_embed");

    const bool use_a8 = !cfg.exact_mode;
    std::vector<float> h_mixed_cpu;
    std::vector<int32_t> h_topk_ids;
    std::vector<float> h_topk_wts;
    std::vector<float> h_cpu_moe;

    for (int l = 0; l < hp.n_layer; ++l) {
      LayerDev& L = layers[static_cast<size_t>(l)];

      // ---- Optional PLE host-table injection (sharded exact / int8row / packedrow) ----
      if (L.has_ple && !L.ple_shards.empty() && hp.ple_ngram >= 2 && hp.ple_heads_per_ngram > 0 && hp.ple_dim > 0) {
        const int pos_cur = static_cast<int>(sl.history.size()) - 1;
        const int64_t eos_id = hp.ple_eos_token_id;
        int seg = 0;
        for (int t = pos_cur - 1; t >= 0; --t) {
          if (sl.history[static_cast<size_t>(t)] == eos_id) {
            seg = t + 1;
            break;
          }
        }
        std::vector<int64_t> shifted(static_cast<size_t>(hp.ple_ngram), eos_id);
        for (int s = 0; s < hp.ple_ngram; ++s) {
          if (pos_cur - seg >= s) shifted[static_cast<size_t>(s)] = sl.history[static_cast<size_t>(pos_cur - s)];
        }
        const int n_ple_heads = (hp.ple_ngram - 1) * hp.ple_heads_per_ngram;
        std::vector<float> h_ple_emb(static_cast<size_t>(n_ple_heads) * hp.ple_dim);
        int head = 0;
        for (int n = 2; n <= hp.ple_ngram; ++n) {
          uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(L.ple_mult[0]);
          for (int k = 1; k < n; ++k) {
            mixed ^= static_cast<uint64_t>(shifted[static_cast<size_t>(k)]) *
                     static_cast<uint64_t>(L.ple_mult[static_cast<size_t>(k)]);
          }
          for (int h = 0; h < hp.ple_heads_per_ngram; ++h, ++head) {
            const int64_t id = py_mod(static_cast<int64_t>(mixed), L.ple_sizes[static_cast<size_t>(head)]) +
                               L.ple_offsets[static_cast<size_t>(head)];
            cpu::table_lookup_sharded_row_f32(
                L.ple_shards.data(), static_cast<int>(L.ple_shards.size()), L.ple_rows_per_shard,
                id, h_ple_emb.data() + static_cast<size_t>(head) * hp.ple_dim);
          }
        }
        float* d_ple_in = nullptr;
        check_cuda(cudaMalloc(&d_ple_in, h_ple_emb.size() * sizeof(float)), "ple.malloc");
        check_cuda(cudaMemcpyAsync(d_ple_in, h_ple_emb.data(), h_ple_emb.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "ple.h2d");
        run_linear_pair_shared_a8(L.ple_key, d_hc_mw, "ple.key", L.ple_value, d_mixed, "ple.val", d_ple_in, 1, use_a8);
        std::vector<float> h_key(static_cast<size_t>(HCH)), h_val(static_cast<size_t>(H)), h_hyp(static_cast<size_t>(HCH));
        check_cuda(cudaMemcpyAsync(h_key.data(), d_hc_mw, h_key.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "ple.d2h_k");
        check_cuda(cudaMemcpyAsync(h_val.data(), d_mixed, h_val.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "ple.d2h_v");
        check_cuda(cudaMemcpyAsync(h_hyp.data(), d_hyper, h_hyp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "ple.d2h_h");
        check_cuda(cudaStreamSynchronize(stream), "ple.sync");
        cudaFree(d_ple_in);

        auto host_rms_grp = [&](const std::vector<float>& src, const std::vector<float>& w, std::vector<float>& dst) {
          dst.resize(static_cast<size_t>(HCH));
          for (int s = 0; s < HC; ++s) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += static_cast<double>(src[static_cast<size_t>(s) * H + i]) * src[static_cast<size_t>(s) * H + i];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
            for (int i = 0; i < H; ++i) {
              const float wi = (static_cast<size_t>(s * H + i) < w.size()) ? w[static_cast<size_t>(s * H + i)] : 1.0f;
              dst[static_cast<size_t>(s) * H + i] = src[static_cast<size_t>(s) * H + i] * inv * wi;
            }
          }
        };
        std::vector<float> kn, qn, gv(static_cast<size_t>(HCH)), gvn;
        host_rms_grp(h_key, L.ple_norm_key, kn);
        host_rms_grp(h_hyp, L.ple_norm_query, qn);
        for (int s = 0; s < HC; ++s) {
          double dot = 0.0;
          for (int i = 0; i < H; ++i) dot += static_cast<double>(kn[static_cast<size_t>(s) * H + i]) * qn[static_cast<size_t>(s) * H + i];
          float g = static_cast<float>(dot) / std::sqrt(static_cast<float>(H));
          const float sg = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
          g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sg;
          const float sig = 1.0f / (1.0f + std::exp(-g));
          for (int i = 0; i < H; ++i) gv[static_cast<size_t>(s) * H + i] = sig * h_val[static_cast<size_t>(i)];
        }
        host_rms_grp(gv, L.ple_norm_conv, gvn);
        const int ple_k = (!L.ple_conv_w.empty() && HCH > 0) ? static_cast<int>(L.ple_conv_w.size() / static_cast<size_t>(HCH)) : 0;
        const int span = std::max(0, (ple_k - 1) * hp.ple_ngram);
        auto& hist = sl.ple_conv_hist[l];
        if (static_cast<int>(hist.size()) != span * HCH) hist.assign(static_cast<size_t>(span) * HCH, 0.0f);
        for (int c = 0; c < HCH; ++c) {
          float conv_v = 0.0f;
          if (ple_k > 0) {
            conv_v = L.ple_conv_w[static_cast<size_t>(c) * ple_k + (ple_k - 1)] * gvn[static_cast<size_t>(c)];
            for (int k = 0; k < ple_k - 1; ++k) {
              const int back = (ple_k - 1 - k) * hp.ple_ngram;
              conv_v += L.ple_conv_w[static_cast<size_t>(c) * ple_k + k] *
                        hist[static_cast<size_t>(span - back) * HCH + static_cast<size_t>(c)];
            }
            conv_v = conv_v / (1.0f + std::exp(-conv_v));
          }
          h_hyp[static_cast<size_t>(c)] += gv[static_cast<size_t>(c)] + conv_v;
        }
        if (span > 0) {
          if (span > 1) {
            std::memmove(hist.data(), hist.data() + HCH, static_cast<size_t>(span - 1) * HCH * sizeof(float));
          }
          std::memcpy(hist.data() + static_cast<size_t>(span - 1) * HCH, gvn.data(), static_cast<size_t>(HCH) * sizeof(float));
        }
        check_cuda(cudaMemcpyAsync(d_hyper, h_hyp.data(), h_hyp.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "ple.h2d_h");
      }

      // ---- Mixer block (GDN or QSA) ----
      run_hc_mix(L.hc_attn);
      if (L.kind == model::LayerKind::GDN) {
        run_linear_pair_shared_a8(L.gdn_qkv, d_qkv, "gdn.qkv", L.gdn_z, d_z, "gdn.z", d_mixed, 1, use_a8);
        check_cuda(launch_fitq2_linear_f32(L.gdn_a, d_mixed, 1, d_a, scratch, false, false, false, stream), "gdn.a");
        check_cuda(launch_fitq2_linear_f32(L.gdn_b, d_mixed, 1, d_b, scratch, false, false, false, stream), "gdn.b");
        k_q4f2_gdn_conv_step<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
            d_qkv, L.d_conv_w, sl.d_conv_state[static_cast<size_t>(l)], d_c, conv_dim, conv_k);
        k_q4f2_gdn_recurrence_step<<<v_heads, 128, 0, stream>>>(
            d_c, d_z, d_a, d_b, L.d_a_log, L.d_dt_bias, L.d_ssm_norm,
            sl.d_gdn_S[static_cast<size_t>(l)], d_o, k_heads, v_heads, kd, vd, eps);
        check_cuda(launch_fitq2_linear_f32(L.gdn_out, d_o, 1, d_y, scratch, use_a8, false, false, stream), "gdn.out");
      } else {
        run_linear_triple_shared_a8(
            L.q_proj, d_qg, "qsa.q", L.k_proj, d_k, "qsa.k", L.v_proj, d_v, "qsa.v", d_mixed, 1, use_a8);
        k_q4f2_qsa_prep_q<<<q_heads, 256, 0, stream>>>(
            d_qg, L.d_q_norm, d_inv_freq, d_q, d_gate, q_heads, hd, rot_dim, sl.pos, eps);
        float* k_pos = sl.d_k_cache[static_cast<size_t>(l)] + static_cast<size_t>(sl.pos) * kv_heads * hd;
        float* v_pos = sl.d_v_cache[static_cast<size_t>(l)] + static_cast<size_t>(sl.pos) * kv_heads * hd;
        k_q4f2_qsa_prep_kv<<<kv_heads, 256, 0, stream>>>(
            d_k, d_v, L.d_k_norm, d_inv_freq, k_pos, v_pos, kv_heads, hd, rot_dim, sl.pos, eps);
        k_q4f2_qsa_attn_decode<<<q_heads, 256, 0, stream>>>(
            d_q, d_gate, sl.d_k_cache[static_cast<size_t>(l)], sl.d_v_cache[static_cast<size_t>(l)],
            d_o, q_heads, kv_heads, hd, sl.pos + 1);
        check_cuda(launch_fitq2_linear_f32(L.o_proj, d_o, 1, d_y, scratch, use_a8, false, false, stream), "qsa.o");
      }
      k_q4f2_hc_inject<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(d_hyper, d_y, d_inj, 1, HC, H);

      // ---- MoE block (Routed mixed-code 1..3 + Shared expert) ----
      run_hc_mix(L.hc_ffn);
      check_cuda(launch_fitq2_linear_f32(L.router, d_mixed, 1, d_router_logits, scratch, false, false, false, stream),
                 "moe.router");
      k_q4f2_router_topk<<<1, 256, 0, stream>>>(
          d_router_logits, 1, hp.n_expert, hp.n_expert_used, d_topk_ids, d_topk_weights);

      // Shared expert (reuses single rot_in + A8 quantization across sh_gate & sh_up when signatures match)
      run_linear_pair_shared_a8(L.sh_gate, d_sh_g, "sh.gate", L.sh_up, d_sh_u, "sh.up", d_mixed, 1, use_a8);
      k_q4f2_swiglu_mul<<<(hp.shared_ff + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_mid, static_cast<size_t>(hp.shared_ff));
      check_cuda(launch_fitq2_linear_f32(L.sh_down, d_sh_mid, 1, d_sh_out, scratch, use_a8, false, false, stream), "sh.down");
      check_cuda(launch_fitq2_linear_f32(L.sh_expert_gate, d_mixed, 1, d_sh_gate_logit, scratch, false, false, false, stream), "sh.egate");

      // Routed experts on GPU (mixed-code 1..3 zero-sync dispatch)
      check_cuda(launch_fitq2_moe_routed_f32(
          L.moe_meta, d_mixed, 1, d_topk_ids, d_topk_weights, hp.n_expert_used,
          d_y, scratch, /*add_to_y=*/false, /*swiglu_limit=*/0.0f, stream), "moe.routed");

      // Hybrid CPU AVX2 fallback for RAM-offloaded cold experts (when expert_residency < 1.0)
      if (L.has_cpu_experts) {
        h_mixed_cpu.resize(static_cast<size_t>(H));
        h_topk_ids.resize(static_cast<size_t>(hp.n_expert_used));
        h_topk_wts.resize(static_cast<size_t>(hp.n_expert_used));
        check_cuda(cudaMemcpyAsync(h_mixed_cpu.data(), d_mixed, static_cast<size_t>(H) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "cpu_moe.d2h_x");
        check_cuda(cudaMemcpyAsync(h_topk_ids.data(), d_topk_ids, static_cast<size_t>(hp.n_expert_used) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "cpu_moe.d2h_ids");
        check_cuda(cudaMemcpyAsync(h_topk_wts.data(), d_topk_weights, static_cast<size_t>(hp.n_expert_used) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "cpu_moe.d2h_wts");
        check_cuda(cudaStreamSynchronize(stream), "cpu_moe.sync");
        bool any_cold = false;
        for (int32_t eid : h_topk_ids) {
          if (eid >= 0 && eid < hp.n_expert && L.cpu_mask[static_cast<size_t>(eid)]) any_cold = true;
        }
        if (any_cold) {
          h_cpu_moe.assign(static_cast<size_t>(H), 0.0f);
          cpu::moe_routed_experts_f32(
              L.cpu_experts.data(), hp.n_expert, h_mixed_cpu.data(), 1,
              h_topk_ids.data(), h_topk_wts.data(), hp.n_expert_used,
              h_cpu_moe.data(), true, 0.0f, L.cpu_mask.data(), vx::offload::cpu::select_isa());
          std::vector<float> h_gpu_y(static_cast<size_t>(H));
          check_cuda(cudaMemcpy(h_gpu_y.data(), d_y, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost), "cpu_moe.d2h_y");
          for (int i = 0; i < H; ++i) h_gpu_y[static_cast<size_t>(i)] += h_cpu_moe[static_cast<size_t>(i)];
          check_cuda(cudaMemcpyAsync(d_y, h_gpu_y.data(), static_cast<size_t>(H) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream), "cpu_moe.h2d_y");
        }
      }

      k_q4f2_add_gated<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(d_y, d_sh_out, d_sh_gate_logit, 1, H);
      k_q4f2_hc_inject<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(d_hyper, d_y, d_inj, 1, HC, H);
    }

    sl.pos += 1;

    if (want_logits || argmax_out != nullptr) {
      run_hc_mix(hc_out);
      check_cuda(launch_fitq2_linear_f32(lm_head, d_mixed, 1, d_logits, scratch, use_a8, false, false, stream), "lm_head");
      std::vector<float> h_lg(static_cast<size_t>(hp.n_vocab));
      check_cuda(cudaMemcpyAsync(h_lg.data(), d_logits, static_cast<size_t>(hp.n_vocab) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream), "d2h_logits");
      check_cuda(cudaStreamSynchronize(stream), "sync_logits");
      if (argmax_out != nullptr) {
        int32_t best = 0;
        float best_v = h_lg[0];
        for (int32_t i = 1; i < hp.n_vocab; ++i) {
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

Qwen4Fitq2Engine::Qwen4Fitq2Engine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& cfg)
    : impl_(std::make_unique<Impl>(mf, mb, cfg)) {}

Qwen4Fitq2Engine::~Qwen4Fitq2Engine() = default;

int Qwen4Fitq2Engine::open_slot() {
  check_cuda(cudaSetDevice(impl_->cfg.device), "qwen4_fitq2.open_slot.cudaSetDevice");
  for (int i = 0; i < static_cast<int>(impl_->slots.size()); ++i) {
    auto& sl = impl_->slots[static_cast<size_t>(i)];
    if (!sl.in_use) {
      sl.pos = 0;
      sl.history.clear();
      sl.ple_conv_hist.clear();
      for (int l = 0; l < impl_->hp.n_layer; ++l) {
        if (impl_->kinds[static_cast<size_t>(l)] == model::LayerKind::GDN) {
          check_cuda(cudaMemsetAsync(sl.d_conv_state[static_cast<size_t>(l)], 0,
                                     static_cast<size_t>(std::max(1, impl_->conv_k - 1)) * impl_->conv_dim * sizeof(float),
                                     impl_->stream),
                     "qwen4_fitq2.open_slot.conv_zero");
          check_cuda(cudaMemsetAsync(sl.d_gdn_S[static_cast<size_t>(l)], 0,
                                     static_cast<size_t>(impl_->v_heads) * impl_->kd * impl_->vd * sizeof(float),
                                     impl_->stream),
                     "qwen4_fitq2.open_slot.gdn_zero");
        }
      }
      sl.in_use = true;
      return i;
    }
  }
  return -1;
}

void Qwen4Fitq2Engine::close_slot(int slot) {
  if (slot >= 0 && slot < static_cast<int>(impl_->slots.size())) {
    impl_->slots[static_cast<size_t>(slot)].in_use = false;
    impl_->slots[static_cast<size_t>(slot)].pos = 0;
    impl_->slots[static_cast<size_t>(slot)].history.clear();
  }
}

int Qwen4Fitq2Engine::position(int slot) const {
  if (slot < 0 || slot >= static_cast<int>(impl_->slots.size())) return 0;
  return impl_->slots[static_cast<size_t>(slot)].pos;
}

void Qwen4Fitq2Engine::forward_tokens(int slot, const std::vector<int32_t>& tokens,
                                      bool want_last_logits, std::vector<float>* logits_out,
                                      int32_t* argmax_out) {
  if (slot < 0 || slot >= static_cast<int>(impl_->slots.size()) || !impl_->slots[static_cast<size_t>(slot)].in_use) {
    fail("qwen4_fitq2: invalid slot {}", slot);
  }
  check_cuda(cudaSetDevice(impl_->cfg.device), "qwen4_fitq2.forward_tokens.cudaSetDevice");
  auto& sl = impl_->slots[static_cast<size_t>(slot)];
  for (size_t i = 0; i < tokens.size(); ++i) {
    const bool is_last = (i + 1 == tokens.size());
    impl_->step_one_token(sl, tokens[i], is_last && want_last_logits,
                          is_last ? logits_out : nullptr, is_last ? argmax_out : nullptr);
  }
}

int Qwen4Fitq2Engine::n_vocab() const { return impl_->hp.n_vocab; }
int Qwen4Fitq2Engine::n_embd() const { return impl_->hp.n_embd; }
int Qwen4Fitq2Engine::max_slots() const { return impl_->cfg.max_requests; }
int Qwen4Fitq2Engine::max_context() const { return impl_->cfg.max_context; }
bool Qwen4Fitq2Engine::has_mtp() const { return impl_->has_mtp; }
bool Qwen4Fitq2Engine::has_vision() const { return impl_->has_vision; }
double Qwen4Fitq2Engine::expert_residency() const { return impl_->expert_residency; }
double Qwen4Fitq2Engine::load_seconds() const { return impl_->load_s; }
std::string Qwen4Fitq2Engine::load_report() const { return impl_->report; }

// ---- serve::Backend Adapter ----

namespace {

int parse_q4f2_device(std::string_view raw_spec) {
  auto trim_sv = [](std::string_view sv) -> std::string {
    size_t b = 0, e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
  };
  auto lower_str = [](std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
  };
  std::string tok = trim_sv(raw_spec);
  // Take first entry if a comma/semicolon list was passed via `--stages`.
  const size_t sep = tok.find_first_of(",;");
  if (sep != std::string::npos) tok = trim_sv(std::string_view(tok).substr(0, sep));
  // Strip optional `:layers` suffix while preserving PCI bus IDs (`0000:01:00.0`).
  const size_t c1 = tok.find(':');
  if (c1 != std::string::npos && tok.find(':', c1 + 1) == std::string::npos &&
      tok.find('.', c1 + 1) == std::string::npos) {
    tok = tok.substr(0, c1);
  }
  const std::string tl = lower_str(tok);
  if (tl.empty() || tl == "auto" || tl == "all") return 0;

  int n_devs = 0;
  if (cudaGetDeviceCount(&n_devs) != cudaSuccess) {
    (void)cudaGetLastError();
    n_devs = 0;
  }

  bool all_digits = true;
  for (char ch : tok) {
    if (ch < '0' || ch > '9') {
      all_digits = false;
      break;
    }
  }
  if (all_digits) {
    char* endp = nullptr;
    const long long idx = std::strtoll(tok.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || idx < 0 || idx > 1024 || (n_devs > 0 && idx >= n_devs)) {
      fail("qwen4_fitq2: invalid CUDA device index '{}' ({} visible device(s))", tok, n_devs);
    }
    return static_cast<int>(idx);
  }

  int pci_dev = -1;
  if (cudaDeviceGetByPCIBusId(&pci_dev, tok.c_str()) == cudaSuccess && pci_dev >= 0) {
    return pci_dev;
  }
  (void)cudaGetLastError();

  for (int i = 0; i < n_devs; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
      char uuid_buf[64];
      const auto* b = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
      std::snprintf(uuid_buf, sizeof(uuid_buf),
                    "gpu-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                    b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
      const std::string ul(uuid_buf);
      if (ul == tl || (tl.size() >= 6 && ul.rfind(tl, 0) == 0)) return i;
    }
    char bus_buf[64] = {};
    if (cudaDeviceGetPCIBusId(bus_buf, static_cast<int>(sizeof(bus_buf)), i) == cudaSuccess) {
      const std::string bl = lower_str(bus_buf);
      if (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos)) return i;
    }
  }
  (void)cudaGetLastError();
  fail("qwen4_fitq2: unknown or unavailable GPU specifier '{}'", tok);
}

Config parse_cfg(const std::map<std::string, std::string>& opt) {
  Config c;
  auto get = [&](const char* k, const char* d) -> std::string {
    auto it = opt.find(k);
    return it == opt.end() ? std::string(d) : it->second;
  };
  if (opt.count("device") && !get("device", "").empty()) {
    c.device = parse_q4f2_device(get("device", "0"));
  } else if (opt.count("stages") && !get("stages", "").empty()) {
    c.device = parse_q4f2_device(get("stages", "0"));
  } else if (opt.count("devices") && !get("devices", "").empty()) {
    c.device = parse_q4f2_device(get("devices", "0"));
  }
  if (!get("max-requests", "").empty()) c.max_requests = std::max(1, std::stoi(get("max-requests", "4")));
  else if (!get("slots", "").empty()) c.max_requests = std::max(1, std::stoi(get("slots", "4")));
  else if (!get("max-slots", "").empty()) c.max_requests = std::max(1, std::stoi(get("max-slots", "4")));
  if (!get("max-context", "").empty()) c.max_context = std::max(64, std::stoi(get("max-context", "8192")));
  else if (!get("ctx", "").empty()) c.max_context = std::max(64, std::stoi(get("ctx", "8192")));
  if (opt.count("expert-vram-gb")) c.expert_vram_gb = std::stod(get("expert-vram-gb", "-1"));
  if (opt.count("vram-margin-gb")) c.vram_margin_gb = std::stod(get("vram-margin-gb", "0.5"));
  std::string mode_val = get("mode", "");
  if (mode_val.empty()) {
    if (const char* em = std::getenv("VX_MODE"); em && *em) mode_val = em;
  }
  for (char& ch : mode_val) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (mode_val == "exact" || mode_val == "reproducible") c.exact_mode = true;
  return c;
}

class Qwen4Fitq2ServeBackend final : public serve::Backend {
 public:
  Qwen4Fitq2ServeBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Config& cfg, std::string& notes)
      : eng_(mf, mb, cfg) {
    info_.name = "gpu qwen4-fitq2";
    info_.n_vocab = eng_.n_vocab();
    if (mb.hp.ple_eos_token_id > 0) info_.eos.push_back(static_cast<int32_t>(mb.hp.ple_eos_token_id));
    info_.max_slots = eng_.max_slots();
    info_.max_context = eng_.max_context();
    info_.max_rows = eng_.max_slots();
    info_.mode = cfg.exact_mode ? "exact" : "default";
    info_.offloading = eng_.expert_residency() < 0.999;
    info_.expert_residency = eng_.expert_residency();
    info_.n_embd = eng_.n_embd();
    info_.logprobs = true;
    info_.supports_lang_guard = false;
    info_.supports_ko_en_penalty = false;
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
        if (dist.empty()) {
          if (items.size() == 1) {
            fail_request(it.slot, "grammar masked all tokens");
          }
          it.out.clear();
          it.logprobs.clear();
          it.error_status = 400;
          it.error_msg = "grammar masked all tokens";
          continue;
        }
        if (it.cfg->greedy()) {
          next_tok = dist.argmax();
        } else {
          const double u = spec::uniform(it.seed, eng_.position(it.slot), 0, 0, spec::Draw::Plain);
          const int32_t idx = spec::sample_index(dist, u);
          next_tok = dist.tok[static_cast<size_t>(std::clamp<int32_t>(idx, 0, static_cast<int32_t>(dist.size()) - 1))];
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
  Qwen4Fitq2Engine eng_;
  serve::BackendInfo info_;
  serve::BackendStats stats_{};
};

}  // namespace

std::unique_ptr<serve::Backend> make_gpu_backend(const gguf::ModelFiles& mf,
                                                 const model::ModelBinding& mb,
                                                 const std::map<std::string, std::string>& opt,
                                                 std::string& notes) {
  return std::make_unique<Qwen4Fitq2ServeBackend>(mf, mb, parse_cfg(opt), notes);
}

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  const Config cfg = parse_cfg(opt);
  Qwen4Fitq2Engine eng(mf, mb, cfg);
  std::printf("load %.1f s\n%s", eng.load_seconds(), eng.load_report().c_str());

  const auto pit = opt.find("prompts");
  if (pit == opt.end() || pit->second.empty()) fail("qwen4_fitq2 run: --prompts FILE is required");
  const int gen = opt.count("gen") ? std::stoi(opt.at("gen")) : 32;
  auto prompts = serve::load_cli_prompt_file(pit->second, &mf, opt.count("raw") > 0, opt.count("think") > 0,
                                             mb.hp.effective_vocab(), false, false);
  for (const auto& cp : prompts) {
    const int slot = eng.open_slot();
    int32_t next_tok = 0;
    eng.forward_tokens(slot, cp.tokens, false, nullptr, &next_tok);
    std::vector<int32_t> generated;
    const auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < gen; ++g) {
      generated.push_back(next_tok);
      eng.forward_tokens(slot, {next_tok}, false, nullptr, &next_tok);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    eng.close_slot(slot);
    std::printf("  %s: prompt %zu, gen %zu in %.3f s = %.2f tok/s\n",
                cp.name.c_str(), cp.tokens.size(), generated.size(), dt, dt > 0 ? generated.size() / dt : 0.0);
  }
  return 0;
}

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  const Config cfg = parse_cfg(opt);
  Qwen4Fitq2Engine eng(mf, mb, cfg);
  std::printf("load %.1f s\n%s", eng.load_seconds(), eng.load_report().c_str());
  const auto pit = opt.find("prompts");
  if (pit == opt.end() || pit->second.empty()) fail("qwen4_fitq2 prefill: --prompts FILE is required");
  auto prompts = serve::load_cli_prompt_file(pit->second, &mf, opt.count("raw") > 0, opt.count("think") > 0,
                                             mb.hp.effective_vocab(), false, false);
  for (const auto& cp : prompts) {
    const int slot = eng.open_slot();
    const auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    eng.forward_tokens(slot, cp.tokens, false, nullptr, &next_tok);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    eng.close_slot(slot);
    std::printf("prefill %s: %zu tokens in %.3f s = %.1f tok/s (next=%d)\n",
                cp.name.c_str(), cp.tokens.size(), dt, dt > 0 ? cp.tokens.size() / dt : 0.0, next_tok);
  }
  return 0;
}

int run_cli_kcheck(const gguf::ModelFiles& /*mf*/, const model::ModelBinding& /*mb*/,
                   const std::map<std::string, std::string>& opt) {
  const int dev = opt.count("device") ? parse_q4f2_device(opt.at("device")) : 0;
  return fitq2::gpu::run_fitq2_moe_synthetic_kcheck(dev) == 0 ? 0 : 2;
}

}  // namespace vx::qwen4_fitq2
