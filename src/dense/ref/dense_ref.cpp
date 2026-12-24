#include "ref/dense_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

#include "core/error.h"
#include "kern/cpu_fitq_avx2.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"
#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#endif

namespace axd::ref {

size_t RawTensor::row_bytes() const {
  return vx::quant::row_bytes(type, ncols);
}

namespace {

std::vector<float> read_norm_fp32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  if (!ti) return {};
  const int n = static_cast<int>(ti->n_elems);
  std::vector<float> out(static_cast<size_t>(n));
  vx::quant::dequant_row(ti->type, mf.tensor_data(*ti), n, out.data());
  return out;
}

RawTensor bind_raw_tensor(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo* ti) {
  RawTensor rt;
  if (!ti) return rt;
  rt.type = ti->type;
  rt.ncols = static_cast<int>(ti->shape.at(0));
  rt.nrows = static_cast<int>(ti->shape.size() >= 2 ? ti->shape.at(1) : 1);
  rt.data = mf.tensor_data(*ti);
  if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(ti->type))) {
    if (const auto* s2 = mf.tensor(ti->name + ".scale2")) {
      auto v = read_norm_fp32(mf, s2);
      if (!v.empty()) rt.scale2 = v[0];
    }
    if (const auto* isc = mf.tensor(ti->name + ".input_scale")) {
      auto v = read_norm_fp32(mf, isc);
      if (!v.empty()) rt.input_scale = v[0];
    }
  }
  return rt;
}

void encode_matrix_fitq(uint32_t fitq_type, const std::vector<float>& f32, int nrows, int ncols,
                        RawTensor& out, bool use_gpu_encoder) {
  out.type = fitq_type;
  out.nrows = nrows;
  out.ncols = ncols;
  out.scale2 = 1.0f;
  const size_t rb = vx::quant::row_bytes(fitq_type, ncols);
  out.owned.resize(static_cast<size_t>(nrows) * rb);
  if (static_cast<vx::GgmlType>(fitq_type) == vx::GgmlType::GGML_NVFP4) {
    float gmax = 0.0f;
    for (float v : f32) gmax = std::max(gmax, std::fabs(v));
    const float s2 = (gmax > 1e-12f) ? (gmax / (6.0f * 448.0f)) : 1.0f;
    out.scale2 = s2;
    const int nb64 = ncols / 64;
    for (int r = 0; r < nrows; ++r) {
      const float* row = f32.data() + static_cast<size_t>(r) * ncols;
      uint8_t* dst = out.owned.data() + static_cast<size_t>(r) * rb;
      for (int b = 0; b < nb64; ++b) {
        vx::quant::nvfp4::encode_block_nvfp4(row + b * 64, s2, dst + static_cast<size_t>(b) * 36);
      }
    }
    return;
  }
#if defined(AXD_HAVE_CUDA)
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  if (use_gpu_encoder && vx::quant::fitq::is_fitq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (fitq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
  if (use_gpu_encoder && vx::quant::vtq::is_vtq(static_cast<int>(fitq_type))) {
    const int64_t n_blocks = (static_cast<int64_t>(nrows) * ncols) / 128;
    double sqnr = 0.0;
    if (vtq128_encode_f32(cur_dev, static_cast<int>(fitq_type), f32.data(), n_blocks, out.owned.data(), &sqnr) == 0) {
      return;
    }
  }
#else
  (void)use_gpu_encoder;
#endif
  for (int r = 0; r < nrows; ++r) {
    vx::quant::encode_fitq128_host_test(fitq_type, f32.data() + static_cast<size_t>(r) * ncols,
                                        ncols, out.owned.data() + static_cast<size_t>(r) * rb);
  }
}

void ref_rmsnorm(const float* x, const std::vector<float>& w, int D, float eps, bool add_unit, float* y) {
  double sq = 0.0;
  for (int i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
  for (int i = 0; i < D; ++i) {
    float sc = inv;
    if (!w.empty()) sc *= (add_unit ? (1.0f + w[i]) : w[i]);
    y[i] = x[i] * sc;
  }
}

void ref_layernorm(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                   int D, float eps, float* y) {
  double mean = 0.0;
  for (int i = 0; i < D; ++i) mean += static_cast<double>(x[i]);
  mean /= static_cast<double>(D);
  double var = 0.0;
  for (int i = 0; i < D; ++i) {
    const double d = static_cast<double>(x[i]) - mean;
    var += d * d;
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(D)) + eps);
  const float mean_f = static_cast<float>(mean);
  for (int i = 0; i < D; ++i) {
    float v = (x[i] - mean_f) * inv;
    if (!w.empty()) v *= w[i];
    if (!b.empty()) v += b[i];
    y[i] = v;
  }
}

void ref_norm(model::NormKind nk, const float* x, const std::vector<float>& w, const std::vector<float>& b,
              int D, float eps, bool add_unit, float* y) {
  if (nk == model::NormKind::LayerNorm) {
    ref_layernorm(x, w, b, D, eps, y);
  } else {
    ref_rmsnorm(x, w, D, eps, add_unit, y);
  }
}

void ref_rope_inplace(float* vec, const model::LayerSpec& ls, int pos, bool neox, int seq_len,
                      std::span<const float> rope_freqs = {}) {
  if (ls.rope_dim <= 0 || ls.rope_base <= 0.0f) return;
  const int half = ls.rope_dim / 2;
  const int neox_stride = ls.rope_proportional ? (ls.head_dim / 2) : half;
  std::vector<float> inv_freq;
  float mscale = 1.0f;
  model::compute_rope_inv_freq(ls, seq_len, inv_freq, mscale, rope_freqs);
  for (int p = 0; p < half; ++p) {
    const float ang = static_cast<float>(pos) * inv_freq[static_cast<size_t>(p)];
    const float c = std::cos(ang) * mscale;
    const float s = std::sin(ang) * mscale;
    const int i0 = neox ? p : (2 * p);
    const int i1 = neox ? (p + neox_stride) : (2 * p + 1);
    const float x0 = vec[i0], x1 = vec[i1];
    vec[i0] = x0 * c - x1 * s;
    vec[i1] = x1 * c + x0 * s;
  }
}

RawTensor slice_raw_rows(const RawTensor& src, int r0, int nrows) {
  RawTensor dst;
  dst.type = src.type;
  dst.nrows = nrows;
  dst.ncols = src.ncols;
  dst.scale2 = src.scale2;
  dst.input_scale = src.input_scale;
  dst.data = src.ptr() + static_cast<size_t>(r0) * src.row_bytes();
  return dst;
}

void ref_matvec(const RawTensor& W, const float* x, float* y) {
  std::vector<float> row(static_cast<size_t>(W.ncols));
  const size_t rb = W.row_bytes();
  for (int r = 0; r < W.nrows; ++r) {
    vx::quant::dequant_row_scaled(W.type, W.ptr() + static_cast<size_t>(r) * rb, W.ncols, W.scale2, row.data());
    double s = 0.0;
    for (int k = 0; k < W.ncols; ++k) s += static_cast<double>(row[k]) * x[k];
    y[r] = static_cast<float>(s);
  }
}

}  // namespace

RawDenseWeights load_raw_weights_from_gguf(const vx::gguf::ModelFiles& mf, const model::BoundDenseModel& bm) {
  RawDenseWeights rw;
  rw.spec = bm.spec;
  rw.token_embd = bind_raw_tensor(mf, bm.token_embd);
  rw.output_norm = read_norm_fp32(mf, bm.output_norm);
  rw.output_norm_bias = read_norm_fp32(mf, bm.output_norm_bias);
  rw.output_head = bind_raw_tensor(mf, bm.output_head);
  if (bm.ple_table) rw.ple_table = bind_raw_tensor(mf, bm.ple_table);
  if (bm.ple_model_proj) rw.ple_model_proj = bind_raw_tensor(mf, bm.ple_model_proj);
  if (bm.ple_proj_norm) rw.ple_proj_norm = read_norm_fp32(mf, bm.ple_proj_norm);
  if (bm.rope_freqs) rw.rope_freqs = read_norm_fp32(mf, bm.rope_freqs);

  rw.layers.resize(bm.spec.n_layer);
  for (int l = 0; l < bm.spec.n_layer; ++l) {
    const auto& lt = bm.layers[l];
    const auto& ls = bm.spec.layers[l];
    auto& dst = rw.layers[l];
    dst.attn_norm = read_norm_fp32(mf, lt.attn_norm);
    dst.attn_norm_bias = read_norm_fp32(mf, lt.attn_norm_bias);
    if (lt.wqkv && !lt.wq) {
      const RawTensor qkv = bind_raw_tensor(mf, lt.wqkv);
      dst.wq = slice_raw_rows(qkv, 0, ls.q_dim());
      dst.wk = slice_raw_rows(qkv, ls.q_dim(), ls.kv_dim());
      dst.wv = slice_raw_rows(qkv, ls.q_dim() + ls.kv_dim(), ls.kv_dim());
      if (lt.bqkv) {
        auto bqkv = read_norm_fp32(mf, lt.bqkv);
        if (static_cast<int>(bqkv.size()) == ls.q_dim() + 2 * ls.kv_dim()) {
          dst.bq.assign(bqkv.begin(), bqkv.begin() + ls.q_dim());
          dst.bk.assign(bqkv.begin() + ls.q_dim(), bqkv.begin() + ls.q_dim() + ls.kv_dim());
          dst.bv.assign(bqkv.begin() + ls.q_dim() + ls.kv_dim(), bqkv.end());
        }
      }
    } else {
      dst.wq = bind_raw_tensor(mf, lt.wq);
      dst.wk = bind_raw_tensor(mf, lt.wk);
      if (lt.wv) dst.wv = bind_raw_tensor(mf, lt.wv);
      dst.bq = read_norm_fp32(mf, lt.bq);
      dst.bk = read_norm_fp32(mf, lt.bk);
      dst.bv = read_norm_fp32(mf, lt.bv);
    }
    if (lt.wgate) dst.wgate = bind_raw_tensor(mf, lt.wgate);
    dst.wo = bind_raw_tensor(mf, lt.wo);
    dst.bo = read_norm_fp32(mf, lt.bo);
    dst.q_norm = read_norm_fp32(mf, lt.q_norm);
    dst.k_norm = read_norm_fp32(mf, lt.k_norm);
    if (ls.has_qk_norm && dst.q_norm.empty()) {
      dst.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && dst.k_norm.empty()) {
      dst.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    dst.post_attn_norm = read_norm_fp32(mf, lt.post_attn_norm);
    dst.ffn_norm = read_norm_fp32(mf, lt.ffn_norm);
    dst.ffn_norm_bias = read_norm_fp32(mf, lt.ffn_norm_bias);
    if (lt.ffn_gate_up && !lt.ffn_gate) {
      const RawTensor gu = bind_raw_tensor(mf, lt.ffn_gate_up);
      dst.ffn_gate = slice_raw_rows(gu, 0, ls.n_ff);
      dst.ffn_up = slice_raw_rows(gu, ls.n_ff, ls.n_ff);
      if (lt.b_ffn_gate_up) {
        auto bgu = read_norm_fp32(mf, lt.b_ffn_gate_up);
        if (static_cast<int>(bgu.size()) == 2 * ls.n_ff) {
          dst.b_ffn_gate.assign(bgu.begin(), bgu.begin() + ls.n_ff);
          dst.b_ffn_up.assign(bgu.begin() + ls.n_ff, bgu.end());
        }
      }
    } else {
      if (lt.ffn_gate) dst.ffn_gate = bind_raw_tensor(mf, lt.ffn_gate);
      dst.ffn_up = bind_raw_tensor(mf, lt.ffn_up);
      dst.b_ffn_gate = read_norm_fp32(mf, lt.b_ffn_gate);
      dst.b_ffn_up = read_norm_fp32(mf, lt.b_ffn_up);
    }
    dst.ffn_down = bind_raw_tensor(mf, lt.ffn_down);
    dst.b_ffn_down = read_norm_fp32(mf, lt.b_ffn_down);
    dst.post_ffn_norm = read_norm_fp32(mf, lt.post_ffn_norm);
    if (lt.layer_scalar) {
      auto sc = read_norm_fp32(mf, lt.layer_scalar);
      if (!sc.empty()) {
        dst.layer_scalar = sc[0];
        dst.has_layer_scalar = true;
      }
    }
    if (lt.ple_gate) dst.ple_gate = bind_raw_tensor(mf, lt.ple_gate);
    if (lt.ple_proj) dst.ple_proj = bind_raw_tensor(mf, lt.ple_proj);
    if (lt.ple_post_norm) dst.ple_post_norm = read_norm_fp32(mf, lt.ple_post_norm);
  }
  return rw;
}

RawDenseWeights make_synthetic_gemma4_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                           uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_gemma4_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-gemma4-fitq";
  s.arch_str = "gemma4";
  s.family = model::Family::Gemma4;
  s.act = model::ActKind::GeGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-6f;
  s.rope_neox = true;
  s.embd_scale = std::sqrt(static_cast<float>(n_embd));
  s.final_logit_softcap = 30.0f;
  s.tied_lm_head = true;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = fitq_type;

  std::mt19937 rng(20261213);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  rw.output_head.type = fitq_type;
  rw.output_head.nrows = n_vocab;
  rw.output_head.ncols = n_embd;
  rw.output_head.scale2 = rw.token_embd.scale2;
  rw.output_head.data = rw.token_embd.ptr();
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = (l == n_layer - 1) || (((l + 1) % 3) == 0);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = is_global;
    ls.has_v_norm = true;
    ls.head_dim = is_global ? 512 : 256;
    ls.n_head = std::max(2, n_embd / 256);
    ls.n_head_kv = is_global ? 1 : std::max(1, ls.n_head / 2);
    ls.rope_dim = is_global ? 128 : 256;
    ls.rope_proportional = is_global;
    ls.rope_base = is_global ? 1000000.0f : 10000.0f;
    ls.attn_scale = 1.0f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = fitq_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = true;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    lw.k_norm = rand_norm(static_cast<size_t>(ls.head_dim));
    const float k_temp = 1.0f / std::sqrt(static_cast<float>(ls.head_dim));
    for (float& kv : lw.k_norm) kv *= k_temp;
    lw.layer_scalar = 0.92f + 0.03f * static_cast<float>(l);
    lw.has_layer_scalar = true;

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    if (!ls.k_eq_v) {
      encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                         ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    }
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim + 1ull) * sizeof(float);
  }
  return rw;
}

RawDenseWeights make_synthetic_muse_glimmer_fitq(int n_layer, int n_embd, int n_ff, int n_vocab,
                                                 uint32_t fitq_type, int swa_window, bool use_gpu_encoder) {
  if (n_embd % 128 != 0 || n_ff % 128 != 0) {
    vx::fail("make_synthetic_muse_glimmer_fitq: n_embd={} and n_ff={} must be multiples of 128", n_embd, n_ff);
  }
  RawDenseWeights rw;
  auto& s = rw.spec;
  s.name = "synthetic-muse-glimmer-fitq";
  s.arch_str = "muse_glimmer";
  s.family = model::Family::MuseGlimmer;
  s.act = model::ActKind::SwiGLU;
  s.n_layer = n_layer;
  s.n_embd = n_embd;
  s.n_vocab = n_vocab;
  s.ctx_train = 2048;
  s.rms_eps = 1e-5f;
  s.post_rms_eps = 1e-8f;
  s.has_embed_norm = true;
  s.rope_neox = true;
  s.embd_scale = 1.0f;
  s.output_multiplier = 0.19611613513818404f;
  s.final_logit_softcap = 20.0f;
  s.tied_lm_head = false;
  s.embd_type = fitq_type;
  s.head_type = fitq_type;
  s.attn_type = fitq_type;
  s.ffn_type = fitq_type;

  std::mt19937 rng(20261219);
  auto rand_vec = [&](size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto rand_norm = [&](size_t n) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const float emb_std = 1.0f / std::sqrt(static_cast<float>(n_embd));
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, emb_std),
                     n_vocab, n_embd, rw.token_embd, use_gpu_encoder);
  encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_vocab) * n_embd, 0.06f),
                     n_vocab, n_embd, rw.output_head, use_gpu_encoder);
  rw.output_norm = rand_norm(static_cast<size_t>(n_embd));

  s.bytes_embd = static_cast<uint64_t>(n_vocab) * rw.token_embd.row_bytes();
  s.bytes_head = static_cast<uint64_t>(n_vocab) * rw.output_head.row_bytes();
  s.bytes_norms = static_cast<uint64_t>(n_embd) * sizeof(float);
  s.layers.resize(n_layer);
  s.layer_attn_bytes.resize(n_layer, 0);
  s.layer_ffn_bytes.resize(n_layer, 0);
  rw.layers.resize(n_layer);

  for (int l = 0; l < n_layer; ++l) {
    const bool is_global = ((l % 4) == 3) || (l == n_layer - 1);
    auto& ls = s.layers[l];
    ls.layer_idx = l;
    ls.is_sliding = !is_global;
    ls.sliding_window = is_global ? 0 : swa_window;
    ls.k_eq_v = false;
    ls.has_v_norm = false;
    ls.has_attn_gate = true;
    ls.head_dim = 128;
    ls.n_head = std::max(2, n_embd / 128);
    ls.n_head_kv = 2;
    ls.rope_dim = is_global ? 0 : 128;  // NoPE on global layers!
    ls.rope_proportional = false;
    ls.rope_base = is_global ? 0.0f : 500000.0f;
    ls.attn_scale = 1.0f / std::sqrt(128.0f);
    ls.qk_scale_factor = 3.87f;
    ls.n_ff = n_ff;
    ls.layer_attn_type = fitq_type;
    ls.layer_ffn_type = fitq_type;
    ls.has_qk_norm = true;
    ls.has_post_attn_norm = true;
    ls.has_post_ffn_norm = true;
    ls.has_layer_scalar = false;

    auto& lw = rw.layers[l];
    lw.attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_attn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.post_ffn_norm = rand_norm(static_cast<size_t>(n_embd));
    lw.q_norm.assign(static_cast<size_t>(ls.head_dim), 3.87f);
    lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);

    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wq, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wk, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.kv_dim()) * n_embd, emb_std),
                       ls.kv_dim(), n_embd, lw.wv, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(ls.q_dim()) * n_embd, emb_std),
                       ls.q_dim(), n_embd, lw.wgate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * ls.q_dim(), 1.0f / std::sqrt(static_cast<float>(ls.q_dim()))),
                       n_embd, ls.q_dim(), lw.wo, use_gpu_encoder);

    const float ff_std = 1.0f / std::sqrt(static_cast<float>(n_ff));
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_gate, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_ff) * n_embd, emb_std),
                       n_ff, n_embd, lw.ffn_up, use_gpu_encoder);
    encode_matrix_fitq(fitq_type, rand_vec(static_cast<size_t>(n_embd) * n_ff, ff_std),
                       n_embd, n_ff, lw.ffn_down, use_gpu_encoder);

    const uint64_t ab = lw.wq.owned.size() + lw.wk.owned.size() + lw.wv.owned.size() +
                        lw.wgate.owned.size() + lw.wo.owned.size();
    const uint64_t fb = lw.ffn_gate.owned.size() + lw.ffn_up.owned.size() + lw.ffn_down.owned.size();
    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
    s.bytes_norms += (4ull * n_embd + 2ull * ls.head_dim) * sizeof(float);
  }
  return rw;
}

GoldenCpuReference::GoldenCpuReference(const RawDenseWeights& weights, int max_seq, bool kv_int8)
    : w_(weights), max_seq_(max_seq), kv_int8_(kv_int8) {
  k_hist_.resize(w_.spec.n_layer);
  v_hist_.resize(w_.spec.n_layer);
  for (int l = 0; l < w_.spec.n_layer; ++l) {
    const size_t cap = static_cast<size_t>(max_seq_) * w_.spec.layers[l].kv_dim();
    k_hist_[l].assign(cap, 0.0f);
    v_hist_[l].assign(cap, 0.0f);
  }
}

void GoldenCpuReference::reset() {
  seq_len_ = 0;
}

void GoldenCpuReference::forward_token(int32_t token_id, float* logits_out) {
  const auto& s = w_.spec;
  if (seq_len_ >= max_seq_) vx::fail("GoldenCpuReference: seq_len {} >= max_seq {}", seq_len_, max_seq_);
  if (token_id < 0 || token_id >= s.n_vocab) vx::fail("GoldenCpuReference: invalid token_id={}", token_id);
  const int pos = seq_len_;
  const std::vector<float> empty_w;
  const float post_eps = s.effective_post_rms_eps();

  std::vector<float> x(static_cast<size_t>(s.n_embd));
  vx::quant::dequant_row_scaled(w_.token_embd.type,
                                w_.token_embd.ptr() + static_cast<size_t>(token_id) * w_.token_embd.row_bytes(),
                                s.n_embd, w_.token_embd.scale2, x.data());
  if (s.has_embed_norm) {
    ref_rmsnorm(x.data(), empty_w, s.n_embd, s.rms_eps, false, x.data());
  }
  for (float& v : x) v *= s.embd_scale;

  // Gemma 4 E2B / E4B Per-Layer Embeddings (PLE): compute `ple_in[l][0..ple_dim-1]` once from token + initial embed!
  const bool has_ple = (s.ple_dim > 0 && w_.ple_table.ptr() != nullptr && w_.ple_model_proj.ptr() != nullptr);
  std::vector<float> ple_all;
  if (has_ple) {
    const int tot_ple = s.n_layer * s.ple_dim;
    ple_all.assign(static_cast<size_t>(tot_ple), 0.0f);
    std::vector<float> ple_tok(static_cast<size_t>(tot_ple), 0.0f);
    vx::quant::dequant_row_scaled(w_.ple_table.type,
                                  w_.ple_table.ptr() + static_cast<size_t>(token_id) * w_.ple_table.row_bytes(),
                                  tot_ple, w_.ple_table.scale2, ple_tok.data());
    const float tok_sc = std::sqrt(static_cast<float>(s.ple_dim));
    for (float& v : ple_tok) v *= tok_sc;

    std::vector<float> ple_proj(static_cast<size_t>(tot_ple), 0.0f);
    ref_matvec(w_.ple_model_proj, x.data(), ple_proj.data());
    const float proj_sc = 1.0f / std::sqrt(static_cast<float>(s.n_embd));
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int l = 0; l < s.n_layer; ++l) {
      float* p_l = ple_proj.data() + static_cast<size_t>(l) * s.ple_dim;
      for (int d = 0; d < s.ple_dim; ++d) p_l[d] *= proj_sc;
      if (!w_.ple_proj_norm.empty()) {
        ref_rmsnorm(p_l, w_.ple_proj_norm, s.ple_dim, s.rms_eps, s.norm_add_unit_offset, p_l);
      }
      const float* t_l = ple_tok.data() + static_cast<size_t>(l) * s.ple_dim;
      float* o_l = ple_all.data() + static_cast<size_t>(l) * s.ple_dim;
      for (int d = 0; d < s.ple_dim; ++d) {
        o_l[d] = (p_l[d] + t_l[d]) * inv_sqrt2;
      }
    }
  }

  std::vector<float> x_norm(static_cast<size_t>(s.n_embd));
  for (int l = 0; l < s.n_layer; ++l) {
    const auto& ls = s.layers[l];
    const auto& lw = w_.layers[l];

    ref_norm(s.norm_kind, x.data(), lw.attn_norm, lw.attn_norm_bias, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());

    std::vector<float> q(static_cast<size_t>(ls.q_dim()));
    std::vector<float> k_raw(static_cast<size_t>(ls.kv_dim()));
    std::vector<float> v_raw(static_cast<size_t>(ls.kv_dim()));
    std::vector<float> attn_gate;
    ref_matvec(lw.wq, x_norm.data(), q.data());
    ref_matvec(lw.wk, x_norm.data(), k_raw.data());
    if (!ls.k_eq_v) ref_matvec(lw.wv, x_norm.data(), v_raw.data());
    if (ls.has_attn_gate) {
      attn_gate.resize(static_cast<size_t>(ls.q_dim()));
      ref_matvec(lw.wgate, x_norm.data(), attn_gate.data());
    }

    if (!lw.bq.empty()) for (int i = 0; i < ls.q_dim(); ++i) q[i] += lw.bq[i];
    if (!lw.bk.empty()) for (int i = 0; i < ls.kv_dim(); ++i) k_raw[i] += lw.bk[i];
    if (!ls.k_eq_v && !lw.bv.empty()) for (int i = 0; i < ls.kv_dim(); ++i) v_raw[i] += lw.bv[i];

    const std::span<const float> layer_rf =
        (model::layer_uses_rope_freqs(s, ls) && !w_.rope_freqs.empty())
            ? std::span<const float>(w_.rope_freqs)
            : std::span<const float>{};
    for (int h = 0; h < ls.n_head; ++h) {
      float* qh = q.data() + h * ls.head_dim;
      if (!lw.q_norm.empty()) {
        ref_rmsnorm(qh, lw.q_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, qh);
      }
      ref_rope_inplace(qh, ls, pos, s.rope_neox, pos + 1, layer_rf);
    }

    float* k_dst = k_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
    float* v_dst = v_hist_[l].data() + static_cast<size_t>(pos) * ls.kv_dim();
    for (int hkv = 0; hkv < ls.n_head_kv; ++hkv) {
      const float* kh_in = k_raw.data() + hkv * ls.head_dim;
      float* kh_out = k_dst + hkv * ls.head_dim;
      float* vh_out = v_dst + hkv * ls.head_dim;
      if (ls.k_eq_v) {
        ref_rmsnorm(kh_in, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
      } else if (ls.has_v_norm) {
        ref_rmsnorm(v_raw.data() + hkv * ls.head_dim, empty_w, ls.head_dim, s.rms_eps, false, vh_out);
      } else {
        std::memcpy(vh_out, v_raw.data() + hkv * ls.head_dim, static_cast<size_t>(ls.head_dim) * sizeof(float));
      }
      if (!lw.k_norm.empty()) {
        ref_rmsnorm(kh_in, lw.k_norm, ls.head_dim, s.rms_eps, s.norm_add_unit_offset, kh_out);
      } else {
        std::memcpy(kh_out, kh_in, static_cast<size_t>(ls.head_dim) * sizeof(float));
      }
      ref_rope_inplace(kh_out, ls, pos, s.rope_neox, pos + 1, layer_rf);
      if (kv_int8_) {
        auto quant_deq_head = [&](float* vec) {
          float amax = 0.0f;
          for (int d = 0; d < ls.head_dim; ++d) amax = std::max(amax, std::fabs(vec[d]));
          const float sc_f16 = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(amax / 127.0f));
          const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
          for (int d = 0; d < ls.head_dim; ++d) {
            const int qv = static_cast<int>(std::nearbyint(std::clamp(vec[d] * inv, -127.0f, 127.0f)));
            vec[d] = static_cast<float>(qv) * sc_f16;
          }
        };
        quant_deq_head(kh_out);
        quant_deq_head(vh_out);
      } else {
        for (int d = 0; d < ls.head_dim; ++d) {
          kh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(kh_out[d]));
          vh_out[d] = vx::quant::fp16_to_fp32(vx::quant::fp32_to_fp16(vh_out[d]));
        }
      }
    }

    std::vector<float> attn_cat(static_cast<size_t>(ls.q_dim()), 0.0f);
    const int t_start = ls.is_sliding ? std::max(0, pos - ls.sliding_window + 1) : 0;
    for (int h = 0; h < ls.n_head; ++h) {
      const int hkv = (h * ls.n_head_kv) / ls.n_head;
      const float* qh = q.data() + h * ls.head_dim;
      std::vector<float> scores(static_cast<size_t>(pos - t_start + 1));
      float mx = -1e30f;
      for (int t = t_start; t <= pos; ++t) {
        const float* kt = k_hist_[l].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        double dot = 0.0;
        for (int d = 0; d < ls.head_dim; ++d) dot += static_cast<double>(qh[d]) * kt[d];
        float sc = static_cast<float>(dot) * ls.attn_scale;
        if (ls.attn_softcap > 0.0f) sc = ls.attn_softcap * std::tanh(sc / ls.attn_softcap);
        scores[static_cast<size_t>(t - t_start)] = sc;
        mx = std::max(mx, sc);
      }
      double sum_e = 0.0;
      for (float& sc : scores) {
        sc = std::exp(sc - mx);
        sum_e += sc;
      }
      float* oh = attn_cat.data() + h * ls.head_dim;
      for (int t = t_start; t <= pos; ++t) {
        const float p = static_cast<float>(scores[static_cast<size_t>(t - t_start)] / sum_e);
        const float* vt = v_hist_[l].data() + static_cast<size_t>(t) * ls.kv_dim() + hkv * ls.head_dim;
        for (int d = 0; d < ls.head_dim; ++d) oh[d] += p * vt[d];
      }
    }

    if (ls.has_attn_gate) {
      for (int i = 0; i < ls.q_dim(); ++i) {
        attn_cat[static_cast<size_t>(i)] *= 1.0f / (1.0f + std::exp(-attn_gate[static_cast<size_t>(i)]));
      }
    }

    std::vector<float> attn_proj(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.wo, attn_cat.data(), attn_proj.data());
    if (!lw.bo.empty()) {
      for (int i = 0; i < s.n_embd; ++i) attn_proj[i] += lw.bo[i];
    }
    if (ls.has_post_attn_norm && !lw.post_attn_norm.empty()) {
      ref_rmsnorm(attn_proj.data(), lw.post_attn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, attn_proj.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += attn_proj[i];

    ref_norm(s.norm_kind, x.data(), lw.ffn_norm, lw.ffn_norm_bias, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
    std::vector<float> up(static_cast<size_t>(ls.n_ff));
    std::vector<float> h_ff(static_cast<size_t>(ls.n_ff));
    ref_matvec(lw.ffn_up, x_norm.data(), up.data());
    if (!lw.b_ffn_up.empty()) {
      for (int i = 0; i < ls.n_ff; ++i) up[i] += lw.b_ffn_up[i];
    }
    if (ls.has_ffn_gate) {
      std::vector<float> gate(static_cast<size_t>(ls.n_ff));
      ref_matvec(lw.ffn_gate, x_norm.data(), gate.data());
      if (!lw.b_ffn_gate.empty()) {
        for (int i = 0; i < ls.n_ff; ++i) gate[i] += lw.b_ffn_gate[i];
      }
      for (int i = 0; i < ls.n_ff; ++i) {
        h_ff[i] = kern::cpu::apply_glu_gate(s.act, gate[i], up[i]);
      }
    } else {
      for (int i = 0; i < ls.n_ff; ++i) {
        h_ff[i] = kern::cpu::apply_act(s.act, up[i]);
      }
    }
    std::vector<float> ffn_out(static_cast<size_t>(s.n_embd));
    ref_matvec(lw.ffn_down, h_ff.data(), ffn_out.data());
    if (!lw.b_ffn_down.empty()) {
      for (int i = 0; i < s.n_embd; ++i) ffn_out[i] += lw.b_ffn_down[i];
    }
    if (ls.has_post_ffn_norm && !lw.post_ffn_norm.empty()) {
      ref_rmsnorm(ffn_out.data(), lw.post_ffn_norm, s.n_embd, post_eps, s.norm_add_unit_offset, ffn_out.data());
    }
    for (int i = 0; i < s.n_embd; ++i) x[i] += ffn_out[i];

    // Gemma 4 E2B / E4B Per-Layer Embedding residual injection (`x += post_norm(proj(gelu(inp_gate(x)) * ple_l))`)
    if (has_ple && lw.ple_gate.ptr() != nullptr && lw.ple_proj.ptr() != nullptr) {
      std::vector<float> pg(static_cast<size_t>(s.ple_dim), 0.0f);
      ref_matvec(lw.ple_gate, x.data(), pg.data());
      const float* pl = ple_all.data() + static_cast<size_t>(l) * s.ple_dim;
      for (int d = 0; d < s.ple_dim; ++d) {
        pg[static_cast<size_t>(d)] = kern::cpu::apply_act(model::ActKind::GeGLU, pg[static_cast<size_t>(d)]) * pl[d];
      }
      std::vector<float> pdelta(static_cast<size_t>(s.n_embd), 0.0f);
      ref_matvec(lw.ple_proj, pg.data(), pdelta.data());
      if (!lw.ple_post_norm.empty()) {
        ref_rmsnorm(pdelta.data(), lw.ple_post_norm, s.n_embd, post_eps, s.norm_add_unit_offset, pdelta.data());
      }
      for (int i = 0; i < s.n_embd; ++i) x[i] += pdelta[i];
    }

    if (lw.has_layer_scalar) {
      for (int i = 0; i < s.n_embd; ++i) x[i] *= lw.layer_scalar;
    }
  }

  ref_norm(s.norm_kind, x.data(), w_.output_norm, w_.output_norm_bias, s.n_embd, s.rms_eps, s.norm_add_unit_offset, x_norm.data());
  ref_matvec(w_.output_head, x_norm.data(), logits_out);
  for (int i = 0; i < s.n_vocab; ++i) {
    float v = logits_out[i] * s.output_multiplier;
    if (s.final_logit_softcap > 0.0f) {
      v = s.final_logit_softcap * std::tanh(v / s.final_logit_softcap);
    }
    logits_out[i] = v;
  }
  ++seq_len_;
}

}  // namespace axd::ref
