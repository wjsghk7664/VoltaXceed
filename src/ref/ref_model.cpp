// CPU FP32 reference forward pass for Qwen3.8-Flash-Next (qwen4exp).
// Mathematical layer specification adapted from Hugging Face Transformers
// `src/transformers/models/qwen4_exp/modeling_qwen4_exp.py` (commit 50e35cc0),
// Copyright 2024-2026 The Qwen team, Alibaba Group and The HuggingFace Inc. team,
// and expert deferral evaluation (`defer_n`) adapted from KTransformers `kt-kernel`
// (`python/experts_base.py`), both licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0; full text in THIRD_PARTY_NOTICES.md).
// Modified for standalone C++20 reference verification in VoltaXceed.
#include "ref/ref_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "core/error.h"
#include "core/ggml_types.h"
#include "quant/dequant.h"

namespace vx::ref {
namespace {

// A weight matrix as GGUF stores it: rows of ne0 (input) elements; `rows` outputs (x 512 for expert stacks).
struct Mat {
  const uint8_t* data = nullptr;
  uint32_t type = 0;
  int64_t ne0 = 0, rows = 0;
  uint64_t row_bytes = 0;
};

float silu(float x) { return x / (1.f + std::exp(-x)); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }  // torch: beta 1, threshold 20

double dot(const float* a, const float* b, int64_t n) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

// acc[t] = dot(a, column t of XT) for t in [0, N); XT is n x N (XT[i * N + t] = x_t[i]).  Each token's sum is its own
// chain over i in ascending order with the same double operations as dot(), so acc[t] == dot(a, x_t) bit for bit; the
// chains of 8 tokens run side by side (independent accumulators, so the compiler may vectorize across tokens).
void dots_multi(const float* a, const float* XT, int64_t n, int N, double* acc) {
  for (int t0 = 0; t0 < N; t0 += 8) {
    const int tn = std::min(8, N - t0);
    double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (tn == 8) {
      for (int64_t i = 0; i < n; ++i) {
        const double ai = static_cast<double>(a[i]);
        const float* x = XT + i * N + t0;
        for (int j = 0; j < 8; ++j) s[j] += ai * x[j];
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        const double ai = static_cast<double>(a[i]);
        const float* x = XT + i * N + t0;
        for (int j = 0; j < tn; ++j) s[j] += ai * x[j];
      }
    }
    for (int j = 0; j < tn; ++j) acc[t0 + j] = s[j];
  }
}

// RMSNorm over groups of `group` elements, times w (the GGUF weights already include HF's 1 + w).
void rms_norm_grouped(const float* x, const float* w, float* y, int64_t n, int64_t group, float eps) {
  for (int64_t g0 = 0; g0 < n; g0 += group) {
    double ss = 0;
    for (int64_t i = 0; i < group; ++i) ss += static_cast<double>(x[g0 + i]) * x[g0 + i];
    const float r = 1.f / std::sqrt(static_cast<float>(ss / group) + eps);
    for (int64_t i = 0; i < group; ++i) y[g0 + i] = x[g0 + i] * r * (w ? w[g0 + i] : 1.f);
  }
}

void l2norm(float* x, int64_t n, float eps) {
  double ss = 0;
  for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float r = 1.f / std::sqrt(static_cast<float>(ss) + eps);
  for (int64_t i = 0; i < n; ++i) x[i] *= r;
}

// Rotary embedding on the first `rot` dims of x (rotate-half layout, as the HF reference).
void rope(float* x, int rot, int pos, const std::vector<float>& inv_freq) {
  const int half = rot / 2;
  for (int i = 0; i < half; ++i) {
    const double a = static_cast<double>(pos) * inv_freq[i];
    const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
    const float x1 = x[i], x2 = x[i + half];
    x[i] = x1 * c - x2 * s;
    x[i + half] = x2 * c + x1 * s;
  }
}

int64_t py_mod(int64_t a, int64_t m) {
  if (m <= 0) fail("ref: invalid modulo divisor {}", m);
  const int64_t r = a % m;
  return r < 0 ? r + m : r;
}

}  // namespace

struct RefModel::Impl {
  const gguf::ModelFiles& mf;
  const model::ModelBinding& mb;
  const model::HParams& hp;
  ThreadPool pool;
  int max_ctx;
  float eps;
  int H = 0, HC = 0, HCH = 0;          // hidden, streams, streams x hidden
  int64_t active_vocab = 0;            // effective vocabulary <= min(output.rows, tok_embd.rows, hp.n_vocab)
  std::vector<float> inv_freq;         // rotary, 32 entries
  int rot = 0;

  // ---- weights --------------------------------------------------------------------------------
  Mat mat(const std::string& name) const {
    const auto* tw = mf.tensor(name + ".weight");
    const auto* tb = mf.tensor(name);
    if (tw && tb) fail("ref: duplicate tensor aliases '{}' and '{}.weight'", name, name);
    const auto* t = tw ? tw : tb;
    if (!t) fail("ref: missing tensor {}", name);
    if (t->shape.empty() || t->shape[0] == 0) fail("ref: tensor {} has empty shape", t->name);
    Mat m;
    m.data = mf.tensor_data(*t);
    m.type = t->type;
    m.ne0 = static_cast<int64_t>(t->shape.at(0));
    m.rows = static_cast<int64_t>(t->n_elems) / m.ne0;
    const auto rb = ggml_tensor_bytes(t->type, static_cast<uint64_t>(m.ne0));
    if (!rb || *rb == 0 || static_cast<uint64_t>(m.rows) > t->nbytes / *rb)
      fail("ref: {} rows are not whole blocks or exceed tensor bytes", name);
    m.row_bytes = *rb;
    if (quant::dequant_l4_supported(m.type)) {
      if (m.ne0 != 2560 || (m.rows % 4) != 0 || (t->shape.size() >= 2 && (t->shape[1] % 4) != 0))
        fail("ref: lane-laid tensor {} requires ne0 == 2560 and rows % 4 == 0 (got ne0={}, rows={})", name, m.ne0, m.rows);
    }
    return m;
  }
  Mat mat_opt(const std::string& name) const {
    const auto* t = mf.tensor(name);
    if (!t) t = mf.tensor(name + ".weight");
    if (!t) return Mat{};
    return mat(name);
  }
  Mat mat_opt_exact_2d(const std::string& name, int64_t expected_cols, int64_t expected_rows) const {
    const auto* t = mf.tensor(name);
    if (!t) t = mf.tensor(name + ".weight");
    if (!t) return Mat{};
    if (t->shape.size() != 2 ||
        static_cast<int64_t>(t->shape[0]) != expected_cols ||
        static_cast<int64_t>(t->shape[1]) != expected_rows)
      fail("ref: merged tensor {} has shape rank={} ({}x{}), expected 2D {}x{}", name, t->shape.size(),
           t->shape.empty() ? 0ull : t->shape[0], t->shape.size() > 1 ? t->shape[1] : 0ull,
           expected_cols, expected_rows);
    const Mat m = mat(name);
    if (m.ne0 != expected_cols || m.rows != expected_rows ||
        static_cast<uint64_t>(m.rows) > t->nbytes / std::max<uint64_t>(1, m.row_bytes))
      fail("ref: merged tensor {} byte span ({} x {} B) exceeds tensor bytes ({})",
           name, m.rows, m.row_bytes, t->nbytes);
    return m;
  }
  static Mat slice_rows(const Mat& m, int64_t row0, int64_t nrows, const std::string& name) {
    if (quant::dequant_l4_supported(m.type))
      fail("ref: cannot row-slice lane-laid tensor {}", name);
    if (row0 < 0 || nrows < 0 || row0 + nrows > m.rows)
      fail("ref: row slice [{}, +{}) out of range for {} (rows={})", row0, nrows, name, m.rows);
    Mat s = m;
    s.data = m.data + static_cast<uint64_t>(row0) * m.row_bytes;
    s.rows = nrows;
    return s;
  }
  std::vector<float> vec(const std::string& name) const {  // a small tensor fully dequantized
    const Mat m = mat(name);
    std::vector<float> v(static_cast<size_t>(m.ne0 * m.rows));
    for (int64_t r = 0; r < m.rows; ++r) quant::dequant_row(m.type, m.data + r * m.row_bytes, v.data() + r * m.ne0, m.ne0);
    return v;
  }
  std::string blk(int l, const char* role) const { return "blk." + std::to_string(l) + "." + role; }

  static void deq_mat_row(const Mat& w, int64_t r, float* dst, int64_t ne0) {
    if (quant::dequant_l4_supported(w.type)) quant::dequant_row_l4(w.type, w.data, r, dst, ne0, w.rows);
    else quant::dequant_row(w.type, w.data + static_cast<uint64_t>(r) * w.row_bytes, dst, ne0);
  }

  // y[o] = W[row0 + o] . x for o in [0, n)
  void matvec(const Mat& w, const float* x, float* y, int64_t row0, int64_t n) {
    const int64_t ne0 = w.ne0;
    pool.parallel_for(n, [&](int64_t b, int64_t e, int) {
      std::vector<float> row(static_cast<size_t>(ne0));
      for (int64_t o = b; o < e; ++o) {
        deq_mat_row(w, row0 + o, row.data(), ne0);
        y[o] = static_cast<float>(dot(row.data(), x, ne0));
      }
    });
  }
  void matvec(const Mat& w, const float* x, float* y) { matvec(w, x, y, 0, w.rows); }

  // ---- per-layer weights and state ------------------------------------------------------------
  struct HcW {
    std::vector<float> norm;
    Mat down, up, inject;
    bool has_inject = false;
  };
  struct Layer {
    model::LayerKind kind;
    HcW hc_attn, hc_ffn;
    // MoE
    Mat router, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh;
    std::vector<float> sh_gate;  // ffn_gate_inp_shexp, 2560
    // GDN
    Mat qkv, z, beta, alpha, out;
    std::vector<float> A, dt_bias, conv_w, ssm_norm;
    std::vector<float> conv_state;   // 3 x conv_dim, oldest first
    std::vector<float> S;            // v_heads x k_dim x v_dim
    // QSA
    Mat q, k, v, o, iq, ik;
    std::vector<float> q_norm, k_norm, iq_norm, ik_norm;
    std::vector<float> kcache, vcache, rawkeys;  // [pos][kv_heads][256], [pos][kv][256], [pos][128]
  };
  std::vector<Layer> layers;
  HcW hc_out;
  Mat tok_embd, output, ple_table, ple_key, ple_value;
  std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w;
  int ple_layer = -1;
  std::vector<int64_t> ple_mult, ple_offsets, ple_sizes;
  int ple_ngram = 3, ple_heads_per = 8, ple_dim = 160, ple_kernel = 4;
  int64_t eos = 0;
  std::vector<int32_t> history;              // every token fed so far
  std::vector<float> ple_conv_hist;          // ring of the last (kernel-1)*ngram normed gated values

  // GDN dims
  int k_heads = 16, v_heads = 48, kd = 128, vd = 128, conv_dim = 0, conv_k = 4;
  // QSA dims
  int q_heads = 24, kv_heads = 2, hd = 256, ix_heads = 4, ix_dim = 128, ix_budget = 2048, ix_ratio = 4;

  std::vector<float> logits;
  bool la = false;                               // lookahead routing probe
  LookaheadStats la_stats;
  std::vector<std::vector<int>> la_pred[LookaheadStats::kPredictors];  // [predictor][layer] -> top-32
  std::vector<std::vector<float>> expert_w;                            // [layer] routing weights of the last step

  // quality-gate variants (Options); defaults = the exact reference
  const gguf::ModelFiles* hc_mf = nullptr;
  std::vector<uint8_t> skip_mask;
  float skip_w = 0.f;
  int skip_rank = -1;
  bool skip_renorm = false;
  SkipStats skip_st;
  std::vector<float> chunk_logits;                                     // step_chunk output, n x vocab
  std::vector<uint8_t> defer_mask;
  int defer_n = 0;
  std::vector<float> defer_carry;                                      // Q3: deferred output of the previous layer (per token: H)
  std::vector<float> defer_carry_b;                                    // the same for step_chunk (N x H)
  float perturb_eps = 0.f;
  uint64_t perturb_seed = 1;
  // offload-sim probes (Options); off by default
  bool s2 = false;
  std::vector<std::vector<uint8_t>> s2_masks;
  std::vector<std::vector<std::vector<int>>> s2_pred;  // [slot][layer] -> top-32
  std::vector<std::vector<float>> s2_y;               // [mask] partial MoE output of the layer being computed
  std::vector<int> causal_pos, causal_layers;
  std::vector<CausalRecord> causal_rec;               // of the last step

  // Q3: is this routed cell deferred to the next layer?
  bool defer_cell(int l, int e, int k, float w) {
    if (defer_n <= 0 || l + 1 >= hp.n_layer || k < hp.n_expert_used - defer_n) return false;
    if (!defer_mask.empty() && !defer_mask[static_cast<size_t>(l) * hp.n_expert + e]) return false;
    skip_st.deferred += 1;
    skip_st.deferred_mass += w;
    return true;
  }
  // noise-floor control: hyper *= 1 + eps * u, u uniform in [-1, 1) from a hash of (seed, pos, layer, i)
  void perturb(float* hyper, int pos, int l) const {
    if (perturb_eps <= 0.f) return;
    for (int i = 0; i < HCH; ++i) {
      uint64_t z = perturb_seed * 0x9E3779B97F4A7C15ull + (static_cast<uint64_t>(pos) << 32) + (static_cast<uint64_t>(l) << 20) +
                   static_cast<uint64_t>(i);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      z ^= z >> 31;
      const float u = static_cast<float>(static_cast<double>(z >> 11) * (2.0 / 9007199254740992.0) - 1.0);
      hyper[i] *= 1.f + perturb_eps * u;
    }
  }

  Mat mat_in(const gguf::ModelFiles& f, const std::string& name) const {  // mat() on another model file
    const auto* tw = f.tensor(name + ".weight");
    const auto* tb = f.tensor(name);
    if (tw && tb) fail("ref: duplicate tensor aliases '{}' and '{}.weight' in the --hc-from file", name, name);
    const auto* t = tw ? tw : tb;
    if (!t) fail("ref: missing tensor {} in the --hc-from file", name);
    if (t->shape.empty() || t->shape[0] == 0) fail("ref: tensor {} has empty shape in the --hc-from file", t->name);
    Mat m;
    m.data = f.tensor_data(*t);
    m.type = t->type;
    m.ne0 = static_cast<int64_t>(t->shape.at(0));
    m.rows = static_cast<int64_t>(t->n_elems) / m.ne0;
    const auto rb = ggml_tensor_bytes(t->type, static_cast<uint64_t>(m.ne0));
    if (!rb || *rb == 0 || static_cast<uint64_t>(m.rows) > t->nbytes / *rb)
      fail("ref: {} rows are not whole blocks or exceed tensor bytes", name);
    m.row_bytes = *rb;
    if (quant::dequant_l4_supported(m.type)) {
      if (m.ne0 != 2560 || (m.rows % 4) != 0 || (t->shape.size() >= 2 && (t->shape[1] % 4) != 0))
        fail("ref: lane-laid tensor {} requires ne0 == 2560 and rows % 4 == 0 (got ne0={}, rows={})", name, m.ne0, m.rows);
    }
    return m;
  }
  Mat hc_mat(const std::string& name) const {  // Q1: the HC projection from --hc-from (same shape required)
    const Mat own = mat(name);
    if (!hc_mf) return own;
    const Mat m = mat_in(*hc_mf, name);
    if (m.ne0 != own.ne0 || m.rows != own.rows) fail("ref: --hc-from {} has shape {}x{}, expected {}x{}", name, m.ne0, m.rows, own.ne0, own.rows);
    if (!quant::dequant_supported(m.type)) fail("ref: --hc-from {}: type {} not supported", name, ggml_type_name(m.type));
    return m;
  }
  // Q2: does this routed cell (layer l, expert e, rank k, normalized weight w) get skipped?
  bool skip_cell(int l, int e, int k, float w) {
    if (skip_mask.empty()) return false;
    skip_st.cells += 1;
    if (!skip_mask[static_cast<size_t>(l) * hp.n_expert + e]) return false;
    skip_st.masked += 1;
    if (skip_w > 0.f && !(w < skip_w)) return false;
    if (skip_rank >= 0 && k < skip_rank) return false;
    skip_st.skipped += 1;
    skip_st.mass += w;
    return true;
  }

  Impl(const gguf::ModelFiles& f, const model::ModelBinding& b, const Options& o)
      : mf(f), mb(b), hp(b.hp), pool(o.threads > 0 ? o.threads : static_cast<int>(std::thread::hardware_concurrency())),
        max_ctx(o.max_context), la(o.lookahead_probe), hc_mf(o.hc_from), skip_mask(o.skip_mask), skip_w(o.skip_w),
        skip_rank(o.skip_rank), skip_renorm(o.skip_renorm) {
    if (!skip_mask.empty() && skip_mask.size() != static_cast<size_t>(hp.n_layer) * hp.n_expert)
      fail("ref: skip mask has {} entries, expected {} x {}", skip_mask.size(), hp.n_layer, hp.n_expert);
    if (!skip_mask.empty() && skip_w <= 0.f && skip_rank < 0) fail("ref: a skip mask needs --skip-w and/or --skip-rank");
    defer_mask = o.defer_mask;
    defer_n = o.defer_n;
    perturb_eps = o.perturb_eps;
    perturb_seed = o.perturb_seed;
    if (!defer_mask.empty() && defer_mask.size() != static_cast<size_t>(hp.n_layer) * hp.n_expert)
      fail("ref: defer mask has {} entries, expected {} x {}", defer_mask.size(), hp.n_layer, hp.n_expert);
    if (defer_n < 0 || defer_n > hp.n_expert_used) fail("ref: --defer-n {} outside 0..{}", defer_n, hp.n_expert_used);
    s2 = o.stage2_probe;
    s2_masks = o.stage2_masks;
    for (const auto& m : s2_masks)
      if (m.size() != static_cast<size_t>(hp.n_layer) * hp.n_expert)
        fail("ref: stage-2 mask has {} entries, expected {} x {}", m.size(), hp.n_layer, hp.n_expert);
    if (s2 && !la) fail("ref: the stage-2 probe needs the lookahead probe");
    if (s2 && defer_n > 0) fail("ref: the stage-2 probe does not take --defer-n");
    if (s2) s2_pred.resize(2 * (s2_masks.size() + 1));
    causal_pos = o.causal_pos;
    causal_layers = o.causal_layers;
    eps = static_cast<float>(hp.rms_eps > 0 ? hp.rms_eps : 1e-6);
    H = hp.n_embd;
    HC = hp.hc_count;
    HCH = H * HC;
    k_heads = hp.ssm_group;
    v_heads = hp.ssm_dt_rank;
    kd = hp.ssm_state;
    vd = hp.ssm_inner / v_heads;
    conv_dim = 2 * k_heads * kd + v_heads * vd;
    conv_k = hp.ssm_conv_kernel;
    q_heads = hp.n_head;
    kv_heads = hp.n_head_kv;
    hd = hp.key_length;
    ix_heads = hp.indexer_heads;
    ix_dim = hp.indexer_key_length;
    ix_budget = hp.indexer_top_k;
    // Rotary: partial factor 0.25 of the head dim (HF config; the GGUF keeps rope.dimension_count).
    const auto* rd = mf.kv(hp.arch + ".rope.dimension_count");
    rot = rd ? static_cast<int>(rd->as_int()) : hd / 4;
    inv_freq.resize(rot / 2);
    const double theta = hp.rope_base > 0 ? hp.rope_base : 1e7;
    for (int i = 0; i < rot / 2; ++i) inv_freq[i] = static_cast<float>(1.0 / std::pow(theta, (2.0 * i) / rot));
    // Indexer compress ratio: body layers only (0 = GDN); reject mixed non-zero body ratios.
    const int body_cr_n = std::min(hp.n_layer, static_cast<int>(hp.compress_ratios.size()));
    int body_ratio = 0;
    for (int i = 0; i < body_cr_n; ++i) {
      const int r = hp.compress_ratios[static_cast<size_t>(i)];
      if (r > 0) {
        if (body_ratio > 0 && r != body_ratio)
          fail("ref: mixed body indexer compress ratios ({} vs {})", body_ratio, r);
        body_ratio = r;
      }
    }
    if (body_ratio > 0) ix_ratio = body_ratio;

    auto hc = [&](const std::string& p, bool inject) {
      HcW w;
      w.norm = vec(p + "_norm");
      w.up = hc_mat(p + "_up");
      w.has_inject = inject;
      if (inject) {
        const Mat merged = mat_opt_exact_2d(p + "_down_inject", HCH, static_cast<int64_t>(hp.hc_low_rank + HC));
        if (merged.data) {
          Mat m = merged;
          if (hc_mf) {
            const auto* ht = hc_mf->tensor(p + "_down_inject");
            if (!ht) ht = hc_mf->tensor(p + "_down_inject.weight");
            if (!ht || ht->shape.size() != 2 ||
                static_cast<int64_t>(ht->shape[0]) != HCH ||
                static_cast<int64_t>(ht->shape[1]) != static_cast<int64_t>(hp.hc_low_rank + HC))
              fail("ref: --hc-from {}_down_inject must have 2D shape {}x{}", p, HCH, hp.hc_low_rank + HC);
            m = hc_mat(p + "_down_inject");
            if (static_cast<uint64_t>(m.rows) > ht->nbytes / std::max<uint64_t>(1, m.row_bytes))
              fail("ref: --hc-from {}_down_inject byte span exceeds tensor bytes ({})", p, ht->nbytes);
          }
          w.down = slice_rows(m, 0, hp.hc_low_rank, p + "_down_inject");
          w.inject = slice_rows(m, hp.hc_low_rank, HC, p + "_down_inject");
        } else {
          w.down = hc_mat(p + "_down");  // hc_mat() = mat() unless --hc-from (Q1)
          w.inject = hc_mat(p + "_inject");
        }
      } else {
        w.down = hc_mat(p + "_down");
      }
      return w;
    };
    layers.resize(hp.n_layer);
    for (int l = 0; l < hp.n_layer; ++l) {
      Layer& L = layers[l];
      L.kind = mb.kinds[l];
      L.hc_attn = hc(blk(l, "hc_attn"), true);
      L.hc_ffn = hc(blk(l, "hc_ffn"), true);
      L.router = mat(blk(l, "ffn_gate_inp"));
      L.gate_exps = mat(blk(l, "ffn_gate_exps"));
      L.up_exps = mat(blk(l, "ffn_up_exps"));
      L.down_exps = mat(blk(l, "ffn_down_exps"));
      L.gate_sh = mat(blk(l, "ffn_gate_shexp"));
      L.up_sh = mat(blk(l, "ffn_up_shexp"));
      L.down_sh = mat(blk(l, "ffn_down_shexp"));
      L.sh_gate = vec(blk(l, "ffn_gate_inp_shexp"));
      if (L.kind == model::LayerKind::GDN) {
        const Mat qkv_gate = mat_opt_exact_2d(blk(l, "attn_qkv_gate"), H, conv_dim + static_cast<int64_t>(v_heads) * vd);
        if (qkv_gate.data) {
          L.qkv = slice_rows(qkv_gate, 0, conv_dim, blk(l, "attn_qkv_gate"));
          L.z = slice_rows(qkv_gate, conv_dim, static_cast<int64_t>(v_heads) * vd, blk(l, "attn_qkv_gate"));
        } else {
          L.qkv = mat(blk(l, "attn_qkv"));
          L.z = mat(blk(l, "attn_gate"));
        }
        const Mat ba = mat_opt_exact_2d(blk(l, "ssm_beta_alpha"), H, static_cast<int64_t>(v_heads) * 2);
        if (ba.data) {
          L.beta = slice_rows(ba, 0, v_heads, blk(l, "ssm_beta_alpha"));
          L.alpha = slice_rows(ba, v_heads, v_heads, blk(l, "ssm_beta_alpha"));
        } else {
          L.beta = mat(blk(l, "ssm_beta"));
          L.alpha = mat(blk(l, "ssm_alpha"));
        }
        L.out = mat(blk(l, "ssm_out"));
        L.A = vec(blk(l, "ssm_a"));
        L.dt_bias = vec(blk(l, "ssm_dt.bias"));
        L.conv_w = vec(blk(l, "ssm_conv1d"));
        L.ssm_norm = vec(blk(l, "ssm_norm"));
      } else {
        L.q = mat(blk(l, "attn_q"));
        L.k = mat(blk(l, "attn_k"));
        L.v = mat(blk(l, "attn_v"));
        L.o = mat(blk(l, "attn_output"));
        L.iq = mat(blk(l, "indexer.q_proj"));
        L.ik = mat(blk(l, "indexer.k_proj"));
        L.q_norm = vec(blk(l, "attn_q_norm"));
        L.k_norm = vec(blk(l, "attn_k_norm"));
        L.iq_norm = vec(blk(l, "indexer.q_norm"));
        L.ik_norm = vec(blk(l, "indexer.k_norm"));
      }
    }
    hc_out = hc("output_hc", false);
    tok_embd = mat("token_embd");
    output = mat("output");
    if (tok_embd.ne0 != H || tok_embd.rows <= 0)
      fail("ref: token_embd shape [{}x{}] mismatches hidden size {}", tok_embd.ne0, tok_embd.rows, H);
    if (output.ne0 != H || output.rows <= 0)
      fail("ref: output shape [{}x{}] mismatches hidden size {}", output.ne0, output.rows, H);
    {
      const int64_t tok_v = hp.effective_vocab() > 0 ? static_cast<int64_t>(hp.effective_vocab()) : output.rows;
      active_vocab = std::min({output.rows, tok_embd.rows, tok_v});
      if (active_vocab <= 0) fail("ref: invalid active vocabulary size {}", active_vocab);
    }

    if (!hp.ple_layers.empty()) {
      ple_layer = hp.ple_layers[0];  // GGUF stores the 0-based layer (HF's ple_layer_ids are 1-based)
      ple_table = mat("per_layer_token_embd");
      ple_key = mat(blk(ple_layer, "ple_key"));
      ple_value = mat(blk(ple_layer, "ple_value"));
      ple_norm_key = vec(blk(ple_layer, "ple_norm_key"));
      ple_norm_query = vec(blk(ple_layer, "ple_norm_query"));
      ple_norm_conv = vec(blk(ple_layer, "ple_norm_conv"));
      ple_conv_w = vec(blk(ple_layer, "ple_conv1d"));
      const std::string a = hp.arch + ".ple.";
      auto ints = [&](const std::string& k) {
        const auto* v = mf.kv(a + k);
        if (!v) fail("ref: missing metadata {}{}", a, k);
        return v->ints;
      };
      ple_mult = ints("layer_multipliers");
      ple_offsets = ints("head_offsets");
      ple_sizes = ints("head_vocab_sizes");
      ple_ngram = hp.ple_ngram;
      ple_heads_per = hp.ple_heads_per_ngram;
      ple_dim = hp.ple_dim;
      if (const auto* v = mf.kv(a + "conv_kernel")) ple_kernel = static_cast<int>(v->as_int());
      if (const auto* v = mf.kv(a + "eos_token_id")) eos = v->as_int();
      if (ple_ngram < 2 || ple_heads_per <= 0 || ple_dim <= 0 || ple_kernel <= 0)
        fail("ref: invalid PLE parameters (ngram={}, heads_per={}, dim={}, kernel={})", ple_ngram, ple_heads_per, ple_dim,
             ple_kernel);
      const int n_ple_heads = (ple_ngram - 1) * ple_heads_per;
      if (static_cast<int>(ple_mult.size()) < ple_ngram)
        fail("ref: PLE layer_multipliers has {} entries, need >= {}", ple_mult.size(), ple_ngram);
      if (static_cast<int>(ple_offsets.size()) != n_ple_heads || static_cast<int>(ple_sizes.size()) != n_ple_heads)
        fail("ref: PLE head tables have offsets={}, sizes={}, expected {}", ple_offsets.size(), ple_sizes.size(), n_ple_heads);
      if (ple_table.ne0 != ple_dim)
        fail("ref: PLE table ne0 {} != ple_dim {}", ple_table.ne0, ple_dim);
      for (int h = 0; h < n_ple_heads; ++h) {
        if (ple_sizes[h] <= 0 || ple_offsets[h] < 0 || ple_sizes[h] > ple_table.rows ||
            ple_offsets[h] > ple_table.rows - ple_sizes[h])
          fail("ref: PLE head {} range [{}, +{}) exceeds table rows {}", h, ple_offsets[h], ple_sizes[h], ple_table.rows);
      }
      const int64_t ple_emb_dim = static_cast<int64_t>(n_ple_heads) * ple_dim;
      if (ple_key.ne0 != ple_emb_dim || ple_key.rows != HCH)
        fail("ref: ple_key shape ({}, {}) != ({}, {})", ple_key.rows, ple_key.ne0, HCH, ple_emb_dim);
      if (ple_value.ne0 != ple_emb_dim || ple_value.rows != H)
        fail("ref: ple_value shape ({}, {}) != ({}, {})", ple_value.rows, ple_value.ne0, H, ple_emb_dim);
      if (ple_conv_w.size() != static_cast<size_t>(HCH) * static_cast<size_t>(ple_kernel))
        fail("ref: ple_conv1d size {} != {}", ple_conv_w.size(), static_cast<size_t>(HCH) * static_cast<size_t>(ple_kernel));
    }
    reset();
  }

  void reset() {
    for (auto& L : layers) {
      if (L.kind == model::LayerKind::GDN) {
        L.conv_state.assign(static_cast<size_t>(conv_k - 1) * conv_dim, 0.f);
        L.S.assign(static_cast<size_t>(v_heads) * kd * vd, 0.f);
      } else {
        L.kcache.clear();
        L.vcache.clear();
        L.rawkeys.clear();
      }
    }
    history.clear();
    ple_conv_hist.assign(static_cast<size_t>((ple_kernel - 1) * ple_ngram) * HCH, 0.f);
  }

  // ---- blocks ---------------------------------------------------------------------------------
  // HC mixing: returns the block input (H) and the per-stream injection weights.
  void hc_mix(const HcW& w, const std::vector<float>& hyper, std::vector<float>& mixed, std::vector<float>& inj) {
    std::vector<float> normed(HCH), t(w.down.rows), mw(HCH);
    rms_norm_grouped(hyper.data(), w.norm.data(), normed.data(), HCH, H, eps);
    matvec(w.down, normed.data(), t.data());
    for (auto& v : t) v = silu(v / static_cast<float>(HC));
    matvec(w.up, t.data(), mw.data());
    mixed.assign(H, 0.f);
    for (int s = 0; s < HC; ++s)
      for (int i = 0; i < H; ++i) mixed[i] += sigmoid(mw[s * H + i]) * normed[s * H + i];
    for (auto& v : mixed) v /= static_cast<float>(HC);
    if (w.has_inject) {
      inj.resize(HC);
      matvec(w.inject, normed.data(), inj.data());
      for (auto& v : inj) v = 2.f * sigmoid(v / static_cast<float>(HC));
    }
  }

  std::vector<int> router_topk(Layer& L, const std::vector<float>& x, int k) {
    std::vector<float> lg(hp.n_expert);
    matvec(L.router, x.data(), lg.data());
    std::vector<int> idx(hp.n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize(k);
    return idx;
  }

  void inject(std::vector<float>& hyper, const std::vector<float>& y, const std::vector<float>& inj) {
    for (int s = 0; s < HC; ++s)
      for (int i = 0; i < H; ++i) hyper[s * H + i] += y[i] * inj[s];
  }

  void gdn(Layer& L, const std::vector<float>& x, std::vector<float>& y) {
    std::vector<float> qkv(conv_dim), z(v_heads * vd), b(v_heads), a(v_heads);
    matvec(L.qkv, x.data(), qkv.data());
    matvec(L.z, x.data(), z.data());
    matvec(L.beta, x.data(), b.data());
    matvec(L.alpha, x.data(), a.data());
    // depthwise causal conv over time (kernel conv_k, state = previous conv_k-1 inputs), then SiLU
    std::vector<float> c(conv_dim);
    for (int ch = 0; ch < conv_dim; ++ch) {
      float s = 0;
      for (int k = 0; k < conv_k - 1; ++k) s += L.conv_w[ch * conv_k + k] * L.conv_state[k * conv_dim + ch];
      s += L.conv_w[ch * conv_k + conv_k - 1] * qkv[ch];
      c[ch] = silu(s);
    }
    if (conv_k > 1) {
      for (int k = 0; k + 1 < conv_k - 1; ++k)
        std::memcpy(&L.conv_state[k * conv_dim], &L.conv_state[(k + 1) * conv_dim], sizeof(float) * conv_dim);
      std::memcpy(&L.conv_state[(conv_k - 2) * conv_dim], qkv.data(), sizeof(float) * conv_dim);
    }

    const int qoff = 0, koff = k_heads * kd, voff = 2 * k_heads * kd;
    std::vector<float> qn(static_cast<size_t>(k_heads) * kd), kn(static_cast<size_t>(k_heads) * kd);
    for (int h = 0; h < k_heads; ++h) {
      std::memcpy(&qn[h * kd], &c[qoff + h * kd], sizeof(float) * kd);
      std::memcpy(&kn[h * kd], &c[koff + h * kd], sizeof(float) * kd);
      l2norm(&qn[h * kd], kd, 1e-6f);
      l2norm(&kn[h * kd], kd, 1e-6f);
      for (int i = 0; i < kd; ++i) qn[h * kd + i] /= std::sqrt(static_cast<float>(kd));
    }
    // The GGUF converter stores the value heads in tiled order [K0, K1, .., K0, K1, ..] (llama.cpp's broadcast
    // layout; z, beta, alpha, A, dt_bias, the conv's V channels and ssm_out's columns follow the same order), so
    // value head h shares key head h % k_heads, not HF's grouped h / (v_heads / k_heads).
    std::vector<float> o(static_cast<size_t>(v_heads) * vd);
    pool.parallel_for(v_heads, [&](int64_t hb, int64_t he, int) {
      std::vector<float> kv(vd), delta(vd);
      for (int64_t h = hb; h < he; ++h) {
        const float* q = &qn[(h % k_heads) * kd];
        const float* k = &kn[(h % k_heads) * kd];
        const float* v = &c[voff + h * vd];
        float* S = &L.S[static_cast<size_t>(h) * kd * vd];
        const float beta = sigmoid(b[h]);
        const float decay = std::exp(L.A[h] * softplus(a[h] + L.dt_bias[h]));
        for (int i = 0; i < kd * vd; ++i) S[i] *= decay;
        for (int j = 0; j < vd; ++j) {
          float s = 0;
          for (int i = 0; i < kd; ++i) s += S[i * vd + j] * k[i];
          delta[j] = (v[j] - s) * beta;
        }
        for (int i = 0; i < kd; ++i)
          for (int j = 0; j < vd; ++j) S[i * vd + j] += k[i] * delta[j];
        for (int j = 0; j < vd; ++j) {
          float s = 0;
          for (int i = 0; i < kd; ++i) s += S[i * vd + j] * q[i];
          kv[j] = s;
        }
        // gated RMSNorm per head: norm(o) * w * sigmoid(z)
        double ss = 0;
        for (int j = 0; j < vd; ++j) ss += static_cast<double>(kv[j]) * kv[j];
        const float r = 1.f / std::sqrt(static_cast<float>(ss / vd) + eps);
        for (int j = 0; j < vd; ++j) o[h * vd + j] = kv[j] * r * L.ssm_norm[j] * sigmoid(z[h * vd + j]);
      }
    });
    y.assign(H, 0.f);
    matvec(L.out, o.data(), y.data());
  }

  void qsa(Layer& L, const std::vector<float>& x, std::vector<float>& y, int pos) {
    std::vector<float> qg(static_cast<size_t>(q_heads) * hd * 2), k(static_cast<size_t>(kv_heads) * hd),
        v(static_cast<size_t>(kv_heads) * hd);
    matvec(L.q, x.data(), qg.data());
    matvec(L.k, x.data(), k.data());
    matvec(L.v, x.data(), v.data());
    std::vector<float> q(static_cast<size_t>(q_heads) * hd), gate(static_cast<size_t>(q_heads) * hd);
    for (int h = 0; h < q_heads; ++h) {
      std::memcpy(&q[h * hd], &qg[h * 2 * hd], sizeof(float) * hd);
      std::memcpy(&gate[h * hd], &qg[h * 2 * hd + hd], sizeof(float) * hd);
      rms_norm_grouped(&q[h * hd], L.q_norm.data(), &q[h * hd], hd, hd, eps);
      rope(&q[h * hd], rot, pos, inv_freq);
    }
    for (int j = 0; j < kv_heads; ++j) {
      rms_norm_grouped(&k[j * hd], L.k_norm.data(), &k[j * hd], hd, hd, eps);
      rope(&k[j * hd], rot, pos, inv_freq);
    }
    L.kcache.insert(L.kcache.end(), k.begin(), k.end());
    L.vcache.insert(L.vcache.end(), v.begin(), v.end());

    // Indexer: choose which past tokens this query attends to.
    std::vector<float> iq(static_cast<size_t>(ix_heads) * ix_dim), rk(ix_dim);
    matvec(L.iq, x.data(), iq.data());
    matvec(L.ik, x.data(), rk.data());
    for (int h = 0; h < ix_heads; ++h) {
      rms_norm_grouped(&iq[h * ix_dim], L.iq_norm.data(), &iq[h * ix_dim], ix_dim, ix_dim, eps);
      rope(&iq[h * ix_dim], rot, pos, inv_freq);
    }
    L.rawkeys.insert(L.rawkeys.end(), rk.begin(), rk.end());
    const int n_vis = pos + 1;
    const int n_blocks = n_vis / ix_ratio;
    const int block_topk = ix_budget / ix_ratio;
    std::vector<int> selected;
    if (n_blocks > 0) {
      std::vector<float> score(n_blocks);
      pool.parallel_for(n_blocks, [&](int64_t bb, int64_t be, int) {
        std::vector<float> pk(ix_dim);
        for (int64_t blkno = bb; blkno < be; ++blkno) {
          std::fill(pk.begin(), pk.end(), 0.f);
          for (int t = 0; t < ix_ratio; ++t)
            for (int i = 0; i < ix_dim; ++i) pk[i] += L.rawkeys[(blkno * ix_ratio + t) * ix_dim + i];
          for (auto& e : pk) e /= static_cast<float>(ix_ratio);
          rms_norm_grouped(pk.data(), L.ik_norm.data(), pk.data(), ix_dim, ix_dim, eps);
          rope(pk.data(), rot, static_cast<int>(blkno * ix_ratio), inv_freq);
          float s = 0;
          for (int h = 0; h < ix_heads; ++h) s += std::max(0.f, static_cast<float>(dot(&iq[h * ix_dim], pk.data(), ix_dim)));
          score[blkno] = s / std::sqrt(static_cast<float>(ix_dim));
        }
      });
      std::vector<int> order(n_blocks);
      std::iota(order.begin(), order.end(), 0);
      const int keep = std::min(block_topk, n_blocks);
      std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) { return score[a] > score[b]; });
      for (int r = 0; r < keep; ++r)
        for (int t = 0; t < ix_ratio; ++t) selected.push_back(order[r] * ix_ratio + t);
    }
    for (int t = n_blocks * ix_ratio; t < n_vis; ++t) selected.push_back(t);
    std::sort(selected.begin(), selected.end());

    // Attention over the selected tokens (GQA), output gated by sigmoid(gate).
    std::vector<float> att(static_cast<size_t>(q_heads) * hd);
    const int group = q_heads / kv_heads;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    pool.parallel_for(q_heads, [&](int64_t hb, int64_t he, int) {
      std::vector<double> w(selected.size());
      for (int64_t h = hb; h < he; ++h) {
        const int j = static_cast<int>(h / group);
        double mx = -1e300;
        for (size_t r = 0; r < selected.size(); ++r) {
          w[r] = dot(&q[h * hd], &L.kcache[(static_cast<size_t>(selected[r]) * kv_heads + j) * hd], hd) * scale;
          mx = std::max(mx, w[r]);
        }
        double sum = 0;
        for (auto& e : w) sum += (e = std::exp(e - mx));
        for (int i = 0; i < hd; ++i) {
          double acc = 0;
          for (size_t r = 0; r < selected.size(); ++r) acc += w[r] * L.vcache[(static_cast<size_t>(selected[r]) * kv_heads + j) * hd + i];
          att[h * hd + i] = static_cast<float>(acc / sum) * sigmoid(gate[h * hd + i]);
        }
      }
    });
    y.assign(H, 0.f);
    matvec(L.o, att.data(), y.data());
  }

  void moe(Layer& L, const std::vector<float>& x, std::vector<float>& y, std::vector<int>& chosen, std::vector<float>& weights) {
    const int E = hp.n_expert, K = hp.n_expert_used, F = hp.expert_ff;
    std::vector<float> logit(E);
    matvec(L.router, x.data(), logit.data());
    const float mx = *std::max_element(logit.begin(), logit.end());
    std::vector<double> p(E);
    double sum = 0;
    for (int e = 0; e < E; ++e) sum += (p[e] = std::exp(static_cast<double>(logit[e] - mx)));
    for (auto& e : p) e /= sum;
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return p[a] > p[b]; });
    chosen.assign(idx.begin(), idx.begin() + K);
    double top = 0;
    for (int e : chosen) top += p[e];
    weights.clear();
    for (int e : chosen) weights.push_back(static_cast<float>(p[e] / top));
    // Q2 (--skip-*): which cells are skipped; off = none, and the loop below is the reference loop unchanged
    const int l = static_cast<int>(&L - layers.data());
    std::vector<char> skip(K, 0);
    double kept = 0;
    for (int k = 0; k < K; ++k) {
      skip[k] = skip_cell(l, chosen[k], k, static_cast<float>(p[chosen[k]] / top));
      if (!skip[k]) kept += p[chosen[k]];
    }
    const double denom = skip_renorm ? kept : top;
    // Q3 (--defer-n): this layer's deferred cells go to defer_carry; the previous layer's carry is added below
    std::vector<float> carry_in;
    if (defer_n > 0) {
      carry_in.swap(defer_carry);
      defer_carry.assign(H, 0.f);
    }
    y.assign(H, 0.f);
    if (s2) s2_y.assign(s2_masks.size(), std::vector<float>(H, 0.f));  // stage-2 probe: partial outputs per mask
    std::vector<float> g(F), u(F), h(F), d(H);
    for (int k = 0; k < K; ++k) {
      const int e = chosen[k];
      if (skip[k]) continue;
      const bool dfr = defer_n > 0 && defer_cell(l, e, k, static_cast<float>(p[e] / top));
      matvec(L.gate_exps, x.data(), g.data(), static_cast<int64_t>(e) * F, F);
      matvec(L.up_exps, x.data(), u.data(), static_cast<int64_t>(e) * F, F);
      for (int i = 0; i < F; ++i) h[i] = silu(g[i]) * u[i];
      matvec(L.down_exps, h.data(), d.data(), static_cast<int64_t>(e) * H, H);
      const float w = static_cast<float>(p[e] / denom);
      float* acc = dfr ? defer_carry.data() : y.data();
      for (int i = 0; i < H; ++i) acc[i] += w * d[i];
      if (s2)
        for (size_t m = 0; m < s2_masks.size(); ++m)
          if (s2_masks[m][static_cast<size_t>(l) * E + e])
            for (int i = 0; i < H; ++i) s2_y[m][i] += w * d[i];
    }
    const int FS = static_cast<int>(L.gate_sh.rows);
    std::vector<float> gs(FS), us(FS), hs(FS), ds(H);
    matvec(L.gate_sh, x.data(), gs.data());
    matvec(L.up_sh, x.data(), us.data());
    for (int i = 0; i < FS; ++i) hs[i] = silu(gs[i]) * us[i];
    matvec(L.down_sh, hs.data(), ds.data());
    const float sg = sigmoid(static_cast<float>(dot(L.sh_gate.data(), x.data(), H)));
    for (int i = 0; i < H; ++i) y[i] += sg * ds[i];
    for (auto& ym : s2_y)
      for (int i = 0; i < H; ++i) ym[i] += sg * ds[i];
    if (!carry_in.empty())
      for (int i = 0; i < H; ++i) y[i] += carry_in[i];
  }

  // PLE: hashed n-gram embeddings injected into every stream (HF Qwen4ExpTextPLELayer).
  void ple(std::vector<float>& hyper) {
    const int pos = static_cast<int>(history.size()) - 1;
    // Segment start: the token after the last EOS strictly before pos (virtual EOS before position 0).
    int seg = 0;
    for (int t = pos - 1; t >= 0; --t)
      if (history[t] == eos) {
        seg = t + 1;
        break;
      }
    std::vector<int64_t> shifted(ple_ngram);
    for (int s = 0; s < ple_ngram; ++s) shifted[s] = (pos - seg >= s) ? history[pos - s] : eos;
    std::vector<float> emb(static_cast<size_t>((ple_ngram - 1) * ple_heads_per) * ple_dim);
    int head = 0;
    for (int n = 2; n <= ple_ngram; ++n) {
      uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(ple_mult[0]);
      for (int k = 1; k < n; ++k) mixed ^= static_cast<uint64_t>(shifted[k]) * static_cast<uint64_t>(ple_mult[k]);
      for (int h = 0; h < ple_heads_per; ++h, ++head) {
        const int64_t id = py_mod(static_cast<int64_t>(mixed), ple_sizes[head]) + ple_offsets[head];
        quant::dequant_row(ple_table.type, ple_table.data + static_cast<uint64_t>(id) * ple_table.row_bytes,
                           &emb[static_cast<size_t>(head) * ple_dim], ple_dim);
      }
    }
    std::vector<float> key(HCH), value(H), kn(HCH), qn(HCH);
    matvec(ple_key, emb.data(), key.data());
    matvec(ple_value, emb.data(), value.data());
    rms_norm_grouped(key.data(), ple_norm_key.data(), kn.data(), HCH, H, eps);
    rms_norm_grouped(hyper.data(), ple_norm_query.data(), qn.data(), HCH, H, eps);
    std::vector<float> gv(HCH), gvn(HCH);
    for (int s = 0; s < HC; ++s) {
      float g = static_cast<float>(dot(&kn[s * H], &qn[s * H], H)) / std::sqrt(static_cast<float>(H));
      const float sg = g > 0 ? 1.f : (g < 0 ? -1.f : 0.f);
      g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sg;
      const float sig = sigmoid(g);
      for (int i = 0; i < H; ++i) gv[s * H + i] = sig * value[i];
    }
    rms_norm_grouped(gv.data(), ple_norm_conv.data(), gvn.data(), HCH, H, eps);
    // depthwise conv, kernel ple_kernel, dilation ple_ngram, over the normed gated values; then SiLU
    const int span = (ple_kernel - 1) * ple_ngram;  // history slots, oldest first
    for (int c = 0; c < HCH; ++c) {
      float s = ple_conv_w[c * ple_kernel + (ple_kernel - 1)] * gvn[c];
      for (int k = 0; k < ple_kernel - 1; ++k) {
        const int back = (ple_kernel - 1 - k) * ple_ngram;  // steps into the past
        s += ple_conv_w[c * ple_kernel + k] * ple_conv_hist[static_cast<size_t>(span - back) * HCH + c];
      }
      hyper[c] += gv[c] + silu(s);
    }
    if (span > 0) {
      if (span > 1)
        std::memmove(ple_conv_hist.data(), ple_conv_hist.data() + HCH, sizeof(float) * static_cast<size_t>(span - 1) * HCH);
      std::memcpy(ple_conv_hist.data() + static_cast<size_t>(span - 1) * HCH, gvn.data(), sizeof(float) * HCH);
    }
  }

  // ---- offload-sim probes ----------------------------------------------------------------------
  // Stage-2 foresight for layer l+1 (Options::stage2_probe): x = layer l's FFN input, y = its MoE output, hyper the
  // residual before y is injected, inj the injection weights.
  void stage2(int l, const std::vector<float>& x, const std::vector<float>& y, const std::vector<float>& hyper,
              const std::vector<float>& inj) {
    const int M = static_cast<int>(s2_masks.size());
    Layer& N = layers[l + 1];
    std::vector<float> xa(H), hb, mb_, ib;
    for (int m = 0; m <= M; ++m) {
      const std::vector<float>& yp = m < M ? s2_y[m] : y;
      for (int i = 0; i < H; ++i) xa[i] = x[i] + yp[i];
      s2_pred[m][l + 1] = router_topk(N, xa, 32);  // A
      hb = hyper;
      inject(hb, yp, inj);
      hc_mix(N.hc_ffn, hb, mb_, ib);
      s2_pred[M + 1 + m][l + 1] = router_topk(N, mb_, 32);  // B
    }
  }

  // The routing part of moe(), same operations.
  void route_only(Layer& L, const std::vector<float>& x, std::vector<int>& chosen, std::vector<float>& weights) {
    const int E = hp.n_expert, K = hp.n_expert_used;
    std::vector<float> logit(E);
    matvec(L.router, x.data(), logit.data());
    const float mx = *std::max_element(logit.begin(), logit.end());
    std::vector<double> p(E);
    double sum = 0;
    for (int e = 0; e < E; ++e) sum += (p[e] = std::exp(static_cast<double>(logit[e] - mx)));
    for (auto& e : p) e /= sum;
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return p[a] > p[b]; });
    chosen.assign(idx.begin(), idx.begin() + K);
    double top = 0;
    for (int e : chosen) top += p[e];
    weights.clear();
    for (int e : chosen) weights.push_back(static_cast<float>(p[e] / top));
  }

  // Causal check at (pos, l), Options::causal_*: every CausalRecord kind of layer l's MoE output (x its FFN input, y
  // the real output, hyper / inj as in stage2) is followed through layers l+1 (whole) and l+2 (up to its routing) on a
  // copy of their state; the state is put back after each kind. Kind 0 repeats moe()'s sums in its order.
  void causal_probe(int pos, int l, const std::vector<float>& x, const std::vector<float>& y,
                    const std::vector<float>& hyper, const std::vector<float>& inj) {
    Layer& L = layers[l];
    const int E = hp.n_expert, K = hp.n_expert_used, F = hp.expert_ff;
    std::vector<float> logit(E);
    matvec(L.router, x.data(), logit.data());
    const float mx = *std::max_element(logit.begin(), logit.end());
    std::vector<double> p(E);
    double sum = 0;
    for (int e = 0; e < E; ++e) sum += (p[e] = std::exp(static_cast<double>(logit[e] - mx)));
    for (auto& e : p) e /= sum;
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    const int K_ext = std::min(E, K + 1);
    std::partial_sort(idx.begin(), idx.begin() + K_ext, idx.end(), [&](int a, int b) { return p[a] > p[b]; });
    std::vector<std::vector<float>> d(K_ext, std::vector<float>(H));  // ranks 0..K_ext-1
    std::vector<float> g(F), u(F), h(F);
    for (int k = 0; k < K_ext; ++k) {
      const int e = idx[k];
      matvec(L.gate_exps, x.data(), g.data(), static_cast<int64_t>(e) * F, F);
      matvec(L.up_exps, x.data(), u.data(), static_cast<int64_t>(e) * F, F);
      for (int i = 0; i < F; ++i) h[i] = silu(g[i]) * u[i];
      matvec(L.down_exps, h.data(), d[k].data(), static_cast<int64_t>(e) * H, H);
    }
    const int FS = static_cast<int>(L.gate_sh.rows);
    std::vector<float> gs(FS), us(FS), hs(FS), ds(H);
    matvec(L.gate_sh, x.data(), gs.data());
    matvec(L.up_sh, x.data(), us.data());
    for (int i = 0; i < FS; ++i) hs[i] = silu(gs[i]) * us[i];
    matvec(L.down_sh, hs.data(), ds.data());
    const float sg = sigmoid(static_cast<float>(dot(L.sh_gate.data(), x.data(), H)));
    double ny = 0;
    for (int i = 0; i < H; ++i) ny += static_cast<double>(y[i]) * y[i];
    struct Saved {
      std::vector<float> conv, S;
      size_t nk = 0, nv = 0, nr = 0;
    };
    for (int kind = 0; kind < CausalRecord::kKinds; ++kind) {
      std::vector<int> set;  // ranks kept, in moe()'s summation order
      for (int k = 0; k < K; ++k)
        if (!((kind == 1 || kind == 2) && k == 0) && !((kind == 3 || kind == 4) && k == K - 1) && kind != 5) set.push_back(k);
      const bool has_swap_in = (kind == 1 || kind == 3) && K < K_ext;
      if (has_swap_in) set.push_back(K);
      double denom = 0;
      for (int k : set) denom += p[idx[k]];
      std::vector<float> ya(H, 0.f);
      if (denom > 0.0) {
        for (int k : set) {
          const float w = static_cast<float>(p[idx[k]] / denom);
          for (int i = 0; i < H; ++i) ya[i] += w * d[k][i];
        }
      }
      for (int i = 0; i < H; ++i) ya[i] += sg * ds[i];
      CausalRecord r;
      r.pos = pos, r.layer = l, r.kind = kind, r.swapped_in = has_swap_in ? idx[K] : -1;
      double dd = 0;
      for (int i = 0; i < H; ++i) dd += static_cast<double>(ya[i] - y[i]) * (ya[i] - y[i]);
      r.rel_dy = static_cast<float>(ny > 0 ? std::sqrt(dd / ny) : 0.0);
      Saved sv[2];
      for (int j = 0; j < 2; ++j) {
        const Layer& J = layers[l + 1 + j];
        if (J.kind == model::LayerKind::GDN) sv[j].conv = J.conv_state, sv[j].S = J.S;
        else sv[j].nk = J.kcache.size(), sv[j].nv = J.vcache.size(), sv[j].nr = J.rawkeys.size();
      }
      const std::vector<float> ple_saved = ple_conv_hist;
      std::vector<float> hb = hyper, mixed_b, inj_b, yb;
      inject(hb, ya, inj);
      for (int j = l + 1; j <= l + 2; ++j) {
        Layer& J = layers[j];
        if (j == ple_layer) ple(hb);
        hc_mix(J.hc_attn, hb, mixed_b, inj_b);
        if (J.kind == model::LayerKind::GDN) gdn(J, mixed_b, yb);
        else qsa(J, mixed_b, yb, pos);
        inject(hb, yb, inj_b);
        hc_mix(J.hc_ffn, hb, mixed_b, inj_b);
        if (j == l + 1) {
          moe(J, mixed_b, yb, r.ids1, r.w1);
          inject(hb, yb, inj_b);
        } else {
          route_only(J, mixed_b, r.ids2, r.w2);
        }
      }
      for (int j = 0; j < 2; ++j) {
        Layer& J = layers[l + 1 + j];
        if (J.kind == model::LayerKind::GDN) J.conv_state = sv[j].conv, J.S = sv[j].S;
        else J.kcache.resize(sv[j].nk), J.vcache.resize(sv[j].nv), J.rawkeys.resize(sv[j].nr);
      }
      ple_conv_hist = ple_saved;
      causal_rec.push_back(std::move(r));
    }
  }

  bool causal_site(int pos, int l) const {
    return l + 2 < hp.n_layer && std::find(causal_pos.begin(), causal_pos.end(), pos) != causal_pos.end() &&
           std::find(causal_layers.begin(), causal_layers.end(), l) != causal_layers.end();
  }

  void forward(int32_t token, int pos, std::vector<double>& norms, std::vector<std::vector<int>>& experts) {
    if (token < 0 || static_cast<int64_t>(token) >= active_vocab)
      fail("ref: token id {} out of range [0, {})", token, active_vocab);
    history.push_back(token);
    std::vector<float> x(H);
    quant::dequant_row(tok_embd.type, tok_embd.data + static_cast<uint64_t>(token) * tok_embd.row_bytes, x.data(), H);
    std::vector<float> hyper(HCH);
    for (int s = 0; s < HC; ++s) std::memcpy(&hyper[s * H], x.data(), sizeof(float) * H);
    norms.assign(hp.n_layer, 0);
    experts.assign(hp.n_layer, {});
    expert_w.assign(hp.n_layer, {});
    std::vector<float> mixed, inj, y;
    if (defer_n > 0) defer_carry.assign(H, 0.f);  // Q3: nothing deferred into layer 0
    if (la)
      for (auto& v : la_pred) v.assign(hp.n_layer, {});
    for (auto& v : s2_pred) v.assign(hp.n_layer, {});
    causal_rec.clear();
    for (int l = 0; l < hp.n_layer; ++l) {
      Layer& L = layers[l];
      if (l == ple_layer) ple(hyper);
      hc_mix(L.hc_attn, hyper, mixed, inj);
      if (la) la_pred[0][l] = router_topk(L, mixed, 32);
      if (L.kind == model::LayerKind::GDN) gdn(L, mixed, y);
      else qsa(L, mixed, y, pos);
      inject(hyper, y, inj);
      hc_mix(L.hc_ffn, hyper, mixed, inj);
      if (la)
        for (int k = 1; k <= 2; ++k)
          if (l + k < hp.n_layer) la_pred[k][l + k] = router_topk(layers[l + k], mixed, 32);
      moe(L, mixed, y, experts[l], expert_w[l]);
      if (s2 && l + 1 < hp.n_layer) stage2(l, mixed, y, hyper, inj);                         // offload-sim probes,
      if (!causal_pos.empty() && causal_site(pos, l)) causal_probe(pos, l, mixed, y, hyper, inj);  // off by default
      if (la)
        for (int p = 0; p < LookaheadStats::kPredictors; ++p) {
          const auto& pr = la_pred[p][l];
          if (pr.empty()) continue;
          for (int kk = 0; kk < 4; ++kk) {
            int hit = 0;
            for (int e : experts[l])
              hit += std::find(pr.begin(), pr.begin() + LookaheadStats::kK[kk], e) != pr.begin() + LookaheadStats::kK[kk];
            la_stats.hit[p][kk] += static_cast<double>(hit) / static_cast<double>(experts[l].size());
          }
          la_stats.total[p] += 1;
        }
      inject(hyper, y, inj);
      perturb(hyper.data(), pos, l);  // noise-floor control, off by default
      norms[l] = std::sqrt(dot(hyper.data(), hyper.data(), HCH));
    }
    std::vector<float> none;
    hc_mix(hc_out, hyper, mixed, none);
    logits.assign(static_cast<size_t>(active_vocab), 0.f);
    matvec(output, mixed.data(), logits.data(), 0, active_vocab);
  }

  // ==== teacher forcing in chunks (step_chunk) ====================================================================
  // The chunk path runs N consecutive positions layer by layer. Matrix-vector products are batched over the chunk
  // (one dequantization per weight row, then N dots in dot()'s order); everything sequential in time (GDN state, KV
  // cache, indexer, PLE history) runs token by token in position order with the same code as forward(). The per-token
  // bodies below are copies of gdn() / qsa() / moe() split around their matvecs (keep them in sync; the bit-identity
  // check `--tf-chunk N` against `--tf-chunk 0` guards that).

  // Y[t * ldy + o] = W[row0 + o] . X[t * ldx ...], o in [0, n), t in [0, N)
  void matvec_batch(const Mat& w, const float* X, int64_t ldx, int N, float* Y, int64_t ldy, int64_t row0, int64_t n) {
    const int64_t ne0 = w.ne0;
    std::vector<float> XT(static_cast<size_t>(ne0) * N);
    for (int t = 0; t < N; ++t)
      for (int64_t i = 0; i < ne0; ++i) XT[static_cast<size_t>(i) * N + t] = X[t * ldx + i];
    pool.parallel_for(n, [&](int64_t b, int64_t e, int) {
      std::vector<float> row(static_cast<size_t>(ne0));
      std::vector<double> acc(N);
      for (int64_t o = b; o < e; ++o) {
        deq_mat_row(w, row0 + o, row.data(), ne0);
        dots_multi(row.data(), XT.data(), ne0, N, acc.data());
        for (int t = 0; t < N; ++t) Y[t * ldy + o] = static_cast<float>(acc[t]);
      }
    });
  }

  // hc_mix() for N tokens: hyper N x HCH -> mixed N x H, inj N x HC
  void hc_mix_batch(const HcW& w, const std::vector<float>& hyper, int N, std::vector<float>& mixed, std::vector<float>& inj) {
    const int64_t R = w.down.rows;
    std::vector<float> normed(static_cast<size_t>(N) * HCH), t(static_cast<size_t>(N) * R), mw(static_cast<size_t>(N) * HCH);
    for (int k = 0; k < N; ++k)
      rms_norm_grouped(&hyper[static_cast<size_t>(k) * HCH], w.norm.data(), &normed[static_cast<size_t>(k) * HCH], HCH, H, eps);
    matvec_batch(w.down, normed.data(), HCH, N, t.data(), R, 0, R);
    for (auto& v : t) v = silu(v / static_cast<float>(HC));
    matvec_batch(w.up, t.data(), R, N, mw.data(), HCH, 0, w.up.rows);
    mixed.assign(static_cast<size_t>(N) * H, 0.f);
    for (int k = 0; k < N; ++k) {
      float* m = &mixed[static_cast<size_t>(k) * H];
      const float* mwk = &mw[static_cast<size_t>(k) * HCH];
      const float* nk = &normed[static_cast<size_t>(k) * HCH];
      for (int s = 0; s < HC; ++s)
        for (int i = 0; i < H; ++i) m[i] += sigmoid(mwk[s * H + i]) * nk[s * H + i];
      for (int i = 0; i < H; ++i) m[i] /= static_cast<float>(HC);
    }
    if (w.has_inject) {
      inj.resize(static_cast<size_t>(N) * HC);
      matvec_batch(w.inject, normed.data(), HCH, N, inj.data(), HC, 0, w.inject.rows);
      for (auto& v : inj) v = 2.f * sigmoid(v / static_cast<float>(HC));
    }
  }

  // gdn() after its four input matvecs, one token (qkv, z, b, a -> o), state updated in place
  void gdn_core(Layer& L, const float* qkv, const float* z, const float* b, const float* a, float* o) {
    std::vector<float> c(conv_dim);
    for (int ch = 0; ch < conv_dim; ++ch) {
      float s = 0;
      for (int k = 0; k < conv_k - 1; ++k) s += L.conv_w[ch * conv_k + k] * L.conv_state[k * conv_dim + ch];
      s += L.conv_w[ch * conv_k + conv_k - 1] * qkv[ch];
      c[ch] = silu(s);
    }
    if (conv_k > 1) {
      for (int k = 0; k + 1 < conv_k - 1; ++k)
        std::memcpy(&L.conv_state[k * conv_dim], &L.conv_state[(k + 1) * conv_dim], sizeof(float) * conv_dim);
      std::memcpy(&L.conv_state[(conv_k - 2) * conv_dim], qkv, sizeof(float) * conv_dim);
    }

    const int qoff = 0, koff = k_heads * kd, voff = 2 * k_heads * kd;
    std::vector<float> qn(static_cast<size_t>(k_heads) * kd), kn(static_cast<size_t>(k_heads) * kd);
    for (int h = 0; h < k_heads; ++h) {
      std::memcpy(&qn[h * kd], &c[qoff + h * kd], sizeof(float) * kd);
      std::memcpy(&kn[h * kd], &c[koff + h * kd], sizeof(float) * kd);
      l2norm(&qn[h * kd], kd, 1e-6f);
      l2norm(&kn[h * kd], kd, 1e-6f);
      for (int i = 0; i < kd; ++i) qn[h * kd + i] /= std::sqrt(static_cast<float>(kd));
    }
    pool.parallel_for(v_heads, [&](int64_t hb, int64_t he, int) {
      std::vector<float> kv(vd), delta(vd);
      for (int64_t h = hb; h < he; ++h) {
        const float* q = &qn[(h % k_heads) * kd];
        const float* k = &kn[(h % k_heads) * kd];
        const float* v = &c[voff + h * vd];
        float* S = &L.S[static_cast<size_t>(h) * kd * vd];
        const float beta = sigmoid(b[h]);
        const float decay = std::exp(L.A[h] * softplus(a[h] + L.dt_bias[h]));
        for (int i = 0; i < kd * vd; ++i) S[i] *= decay;
        for (int j = 0; j < vd; ++j) {
          float s = 0;
          for (int i = 0; i < kd; ++i) s += S[i * vd + j] * k[i];
          delta[j] = (v[j] - s) * beta;
        }
        for (int i = 0; i < kd; ++i)
          for (int j = 0; j < vd; ++j) S[i * vd + j] += k[i] * delta[j];
        for (int j = 0; j < vd; ++j) {
          float s = 0;
          for (int i = 0; i < kd; ++i) s += S[i * vd + j] * q[i];
          kv[j] = s;
        }
        double ss = 0;
        for (int j = 0; j < vd; ++j) ss += static_cast<double>(kv[j]) * kv[j];
        const float r = 1.f / std::sqrt(static_cast<float>(ss / vd) + eps);
        for (int j = 0; j < vd; ++j) o[h * vd + j] = kv[j] * r * L.ssm_norm[j] * sigmoid(z[h * vd + j]);
      }
    });
  }

  void gdn_batch(Layer& L, const float* X, int N, float* Y) {
    const int64_t nq = L.qkv.rows, nz = L.z.rows, nb = L.beta.rows, na = L.alpha.rows, no = static_cast<int64_t>(v_heads) * vd;
    if (nq != conv_dim || nz != no || nb != v_heads || na != v_heads) fail("ref: GDN shapes differ from the chunk path's");
    std::vector<float> qkv(static_cast<size_t>(N) * nq), z(static_cast<size_t>(N) * nz), b(static_cast<size_t>(N) * nb),
        a(static_cast<size_t>(N) * na), O(static_cast<size_t>(N) * no);
    matvec_batch(L.qkv, X, H, N, qkv.data(), nq, 0, nq);
    matvec_batch(L.z, X, H, N, z.data(), nz, 0, nz);
    matvec_batch(L.beta, X, H, N, b.data(), nb, 0, nb);
    matvec_batch(L.alpha, X, H, N, a.data(), na, 0, na);
    for (int t = 0; t < N; ++t) gdn_core(L, &qkv[t * nq], &z[t * nz], &b[t * nb], &a[t * na], &O[t * no]);
    matvec_batch(L.out, O.data(), no, N, Y, H, 0, H);
  }

  // qsa() after its input matvecs, one token at position pos; qg / k / iq are modified in place
  void qsa_core(Layer& L, const float* qg, float* k, const float* v, float* iq, const float* rk, int pos, float* att) {
    std::vector<float> q(static_cast<size_t>(q_heads) * hd), gate(static_cast<size_t>(q_heads) * hd);
    for (int h = 0; h < q_heads; ++h) {
      std::memcpy(&q[h * hd], &qg[h * 2 * hd], sizeof(float) * hd);
      std::memcpy(&gate[h * hd], &qg[h * 2 * hd + hd], sizeof(float) * hd);
      rms_norm_grouped(&q[h * hd], L.q_norm.data(), &q[h * hd], hd, hd, eps);
      rope(&q[h * hd], rot, pos, inv_freq);
    }
    for (int j = 0; j < kv_heads; ++j) {
      rms_norm_grouped(&k[j * hd], L.k_norm.data(), &k[j * hd], hd, hd, eps);
      rope(&k[j * hd], rot, pos, inv_freq);
    }
    L.kcache.insert(L.kcache.end(), k, k + static_cast<size_t>(kv_heads) * hd);
    L.vcache.insert(L.vcache.end(), v, v + static_cast<size_t>(kv_heads) * hd);
    for (int h = 0; h < ix_heads; ++h) {
      rms_norm_grouped(&iq[h * ix_dim], L.iq_norm.data(), &iq[h * ix_dim], ix_dim, ix_dim, eps);
      rope(&iq[h * ix_dim], rot, pos, inv_freq);
    }
    L.rawkeys.insert(L.rawkeys.end(), rk, rk + ix_dim);
    const int n_vis = pos + 1;
    const int n_blocks = n_vis / ix_ratio;
    const int block_topk = ix_budget / ix_ratio;
    std::vector<int> selected;
    if (n_blocks > 0) {
      std::vector<float> score(n_blocks);
      pool.parallel_for(n_blocks, [&](int64_t bb, int64_t be, int) {
        std::vector<float> pk(ix_dim);
        for (int64_t blkno = bb; blkno < be; ++blkno) {
          std::fill(pk.begin(), pk.end(), 0.f);
          for (int t = 0; t < ix_ratio; ++t)
            for (int i = 0; i < ix_dim; ++i) pk[i] += L.rawkeys[(blkno * ix_ratio + t) * ix_dim + i];
          for (auto& e : pk) e /= static_cast<float>(ix_ratio);
          rms_norm_grouped(pk.data(), L.ik_norm.data(), pk.data(), ix_dim, ix_dim, eps);
          rope(pk.data(), rot, static_cast<int>(blkno * ix_ratio), inv_freq);
          float s = 0;
          for (int h = 0; h < ix_heads; ++h) s += std::max(0.f, static_cast<float>(dot(&iq[h * ix_dim], pk.data(), ix_dim)));
          score[blkno] = s / std::sqrt(static_cast<float>(ix_dim));
        }
      });
      std::vector<int> order(n_blocks);
      std::iota(order.begin(), order.end(), 0);
      const int keep = std::min(block_topk, n_blocks);
      std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) { return score[a] > score[b]; });
      for (int r = 0; r < keep; ++r)
        for (int t = 0; t < ix_ratio; ++t) selected.push_back(order[r] * ix_ratio + t);
    }
    for (int t = n_blocks * ix_ratio; t < n_vis; ++t) selected.push_back(t);
    std::sort(selected.begin(), selected.end());
    const int group = q_heads / kv_heads;
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    pool.parallel_for(q_heads, [&](int64_t hb, int64_t he, int) {
      std::vector<double> w(selected.size());
      for (int64_t h = hb; h < he; ++h) {
        const int j = static_cast<int>(h / group);
        double mx = -1e300;
        for (size_t r = 0; r < selected.size(); ++r) {
          w[r] = dot(&q[h * hd], &L.kcache[(static_cast<size_t>(selected[r]) * kv_heads + j) * hd], hd) * scale;
          mx = std::max(mx, w[r]);
        }
        double sum = 0;
        for (auto& e : w) sum += (e = std::exp(e - mx));
        for (int i = 0; i < hd; ++i) {
          double acc = 0;
          for (size_t r = 0; r < selected.size(); ++r) acc += w[r] * L.vcache[(static_cast<size_t>(selected[r]) * kv_heads + j) * hd + i];
          att[h * hd + i] = static_cast<float>(acc / sum) * sigmoid(gate[h * hd + i]);
        }
      }
    });
  }

  void qsa_batch(Layer& L, const float* X, int N, int pos0, float* Y) {
    const int64_t nq = L.q.rows, nk = L.k.rows, nv = L.v.rows, niq = L.iq.rows, nik = L.ik.rows,
                  na = static_cast<int64_t>(q_heads) * hd;
    if (nq != 2 * na || nk != static_cast<int64_t>(kv_heads) * hd || nv != nk || niq != static_cast<int64_t>(ix_heads) * ix_dim ||
        nik != ix_dim)
      fail("ref: QSA shapes differ from the chunk path's");
    std::vector<float> qg(static_cast<size_t>(N) * nq), k(static_cast<size_t>(N) * nk), v(static_cast<size_t>(N) * nv),
        iq(static_cast<size_t>(N) * niq), rk(static_cast<size_t>(N) * nik), att(static_cast<size_t>(N) * na);
    matvec_batch(L.q, X, H, N, qg.data(), nq, 0, nq);
    matvec_batch(L.k, X, H, N, k.data(), nk, 0, nk);
    matvec_batch(L.v, X, H, N, v.data(), nv, 0, nv);
    matvec_batch(L.iq, X, H, N, iq.data(), niq, 0, niq);
    matvec_batch(L.ik, X, H, N, rk.data(), nik, 0, nik);
    for (int t = 0; t < N; ++t)
      qsa_core(L, &qg[t * nq], &k[t * nk], &v[t * nv], &iq[t * niq], &rk[t * nik], pos0 + t, &att[t * na]);
    matvec_batch(L.o, att.data(), na, N, Y, H, 0, H);
  }

  // moe() for N tokens: routing per token (same code), the routed experts grouped by expert (one dequantization of an
  // expert's rows for all the chunk's tokens that use it), then each token's sum in its own rank order as moe() does.
  void moe_batch(Layer& L, int l, const float* X, int N, float* Y) {
    const int E = hp.n_expert, K = hp.n_expert_used, F = hp.expert_ff;
    if (L.gate_exps.ne0 != H || L.up_exps.ne0 != H || L.down_exps.ne0 != F || L.router.rows != E)
      fail("ref: MoE shapes differ from the chunk path's");
    std::vector<float> logit(static_cast<size_t>(N) * E);
    matvec_batch(L.router, X, H, N, logit.data(), E, 0, E);
    std::vector<int> chosen(static_cast<size_t>(N) * K);
    std::vector<double> wnum(static_cast<size_t>(N) * K), denom(N);
    std::vector<char> skip(static_cast<size_t>(N) * K, 0), dfr(static_cast<size_t>(N) * K, 0);
    std::vector<std::vector<int>> users(E);  // expert -> cells t * K + k that compute it
    for (int t = 0; t < N; ++t) {
      const float* lg = &logit[static_cast<size_t>(t) * E];
      const float mx = *std::max_element(lg, lg + E);
      std::vector<double> p(E);
      double sum = 0;
      for (int e = 0; e < E; ++e) sum += (p[e] = std::exp(static_cast<double>(lg[e] - mx)));
      for (auto& e : p) e /= sum;
      std::vector<int> idx(E);
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return p[a] > p[b]; });
      double top = 0;
      for (int k = 0; k < K; ++k) top += p[idx[k]];
      double kept = 0;
      for (int k = 0; k < K; ++k) {
        const int e = idx[k];
        chosen[t * K + k] = e;
        wnum[t * K + k] = p[e];
        skip[t * K + k] = skip_cell(l, e, k, static_cast<float>(p[e] / top));
        if (!skip[t * K + k]) {
          kept += p[e];
          users[e].push_back(t * K + k);
          dfr[t * K + k] = defer_n > 0 && defer_cell(l, e, k, static_cast<float>(p[e] / top));
        }
      }
      denom[t] = skip_renorm ? kept : top;
    }
    std::vector<int> active;
    for (int e = 0; e < E; ++e)
      if (!users[e].empty()) active.push_back(e);
    std::vector<float> D(static_cast<size_t>(N) * K * H, 0.f);  // expert output per cell
    pool.parallel_for(static_cast<int64_t>(active.size()), [&](int64_t ab, int64_t ae, int) {
      std::vector<float> row(std::max(H, F)), XT, G, U, HT;
      std::vector<double> acc;
      for (int64_t ai = ab; ai < ae; ++ai) {
        const int e = active[ai];
        const auto& cells = users[e];
        const int m = static_cast<int>(cells.size());
        XT.assign(static_cast<size_t>(H) * m, 0.f);
        for (int j = 0; j < m; ++j) {
          const float* x = X + static_cast<size_t>(cells[j] / K) * H;
          for (int i = 0; i < H; ++i) XT[static_cast<size_t>(i) * m + j] = x[i];
        }
        G.assign(static_cast<size_t>(F) * m, 0.f);
        U.assign(static_cast<size_t>(F) * m, 0.f);
        acc.assign(m, 0.0);
        for (int o = 0; o < F; ++o) {
          const int64_t r = static_cast<int64_t>(e) * F + o;
          deq_mat_row(L.gate_exps, r, row.data(), H);
          dots_multi(row.data(), XT.data(), H, m, acc.data());
          for (int j = 0; j < m; ++j) G[static_cast<size_t>(j) * F + o] = static_cast<float>(acc[j]);
          deq_mat_row(L.up_exps, r, row.data(), H);
          dots_multi(row.data(), XT.data(), H, m, acc.data());
          for (int j = 0; j < m; ++j) U[static_cast<size_t>(j) * F + o] = static_cast<float>(acc[j]);
        }
        HT.assign(static_cast<size_t>(F) * m, 0.f);  // h = silu(g) * u, transposed for the down rows
        for (int j = 0; j < m; ++j)
          for (int i = 0; i < F; ++i) HT[static_cast<size_t>(i) * m + j] = silu(G[static_cast<size_t>(j) * F + i]) * U[static_cast<size_t>(j) * F + i];
        for (int o = 0; o < H; ++o) {
          const int64_t r = static_cast<int64_t>(e) * H + o;
          deq_mat_row(L.down_exps, r, row.data(), F);
          dots_multi(row.data(), HT.data(), F, m, acc.data());
          for (int j = 0; j < m; ++j) D[static_cast<size_t>(cells[j]) * H + o] = static_cast<float>(acc[j]);
        }
      }
    });
    const int FS = static_cast<int>(L.gate_sh.rows);
    std::vector<float> gs(static_cast<size_t>(N) * FS), us(static_cast<size_t>(N) * FS), hs(static_cast<size_t>(N) * FS),
        ds(static_cast<size_t>(N) * H);
    matvec_batch(L.gate_sh, X, H, N, gs.data(), FS, 0, FS);
    matvec_batch(L.up_sh, X, H, N, us.data(), FS, 0, FS);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = silu(gs[i]) * us[i];
    matvec_batch(L.down_sh, hs.data(), FS, N, ds.data(), H, 0, H);
    std::vector<float> carry_in;  // Q3, as moe()
    if (defer_n > 0) {
      carry_in.swap(defer_carry_b);
      defer_carry_b.assign(static_cast<size_t>(N) * H, 0.f);
    }
    for (int t = 0; t < N; ++t) {
      float* y = Y + static_cast<size_t>(t) * H;
      std::fill(y, y + H, 0.f);
      for (int k = 0; k < K; ++k) {
        if (skip[t * K + k]) continue;
        const float w = static_cast<float>(wnum[t * K + k] / denom[t]);
        const float* d = &D[static_cast<size_t>(t * K + k) * H];
        float* acc = dfr[t * K + k] ? &defer_carry_b[static_cast<size_t>(t) * H] : y;
        for (int i = 0; i < H; ++i) acc[i] += w * d[i];
      }
      const float* x = X + static_cast<size_t>(t) * H;
      const float sg = sigmoid(static_cast<float>(dot(L.sh_gate.data(), x, H)));
      const float* dst = &ds[static_cast<size_t>(t) * H];
      for (int i = 0; i < H; ++i) y[i] += sg * dst[i];
      if (!carry_in.empty()) {
        const float* ci = &carry_in[static_cast<size_t>(t) * H];
        for (int i = 0; i < H; ++i) y[i] += ci[i];
      }
    }
  }

  void forward_chunk(const int32_t* tok, int N, int pos0) {
    std::vector<float> hyper(static_cast<size_t>(N) * HCH), x(H);
    for (int t = 0; t < N; ++t) {
      if (tok[t] < 0 || static_cast<int64_t>(tok[t]) >= active_vocab)
        fail("ref: token id {} out of range [0, {})", tok[t], active_vocab);
      quant::dequant_row(tok_embd.type, tok_embd.data + static_cast<uint64_t>(tok[t]) * tok_embd.row_bytes, x.data(), H);
      for (int s = 0; s < HC; ++s) std::memcpy(&hyper[static_cast<size_t>(t) * HCH + s * H], x.data(), sizeof(float) * H);
    }
    if (ple_layer < 0)
      for (int t = 0; t < N; ++t) history.push_back(tok[t]);
    if (defer_n > 0) defer_carry_b.assign(static_cast<size_t>(N) * H, 0.f);  // Q3: nothing deferred into layer 0
    std::vector<float> mixed, inj, none, Y(static_cast<size_t>(N) * H), one(HCH);
    auto inject_all = [&]() {
      for (int t = 0; t < N; ++t) {
        float* hy = &hyper[static_cast<size_t>(t) * HCH];
        const float* y = &Y[static_cast<size_t>(t) * H];
        const float* in = &inj[static_cast<size_t>(t) * HC];
        for (int s = 0; s < HC; ++s)
          for (int i = 0; i < H; ++i) hy[s * H + i] += y[i] * in[s];
      }
    };
    for (int l = 0; l < hp.n_layer; ++l) {
      Layer& L = layers[l];
      if (l == ple_layer)  // PLE reads the token history up to its own position: feed it token by token
        for (int t = 0; t < N; ++t) {
          history.push_back(tok[t]);
          std::memcpy(one.data(), &hyper[static_cast<size_t>(t) * HCH], sizeof(float) * HCH);
          ple(one);
          std::memcpy(&hyper[static_cast<size_t>(t) * HCH], one.data(), sizeof(float) * HCH);
        }
      hc_mix_batch(L.hc_attn, hyper, N, mixed, inj);
      if (L.kind == model::LayerKind::GDN) gdn_batch(L, mixed.data(), N, Y.data());
      else qsa_batch(L, mixed.data(), N, pos0, Y.data());
      inject_all();
      hc_mix_batch(L.hc_ffn, hyper, N, mixed, inj);
      moe_batch(L, l, mixed.data(), N, Y.data());
      inject_all();
      for (int t = 0; t < N; ++t) perturb(&hyper[static_cast<size_t>(t) * HCH], pos0 + t, l);  // off by default
    }
    hc_mix_batch(hc_out, hyper, N, mixed, none);
    chunk_logits.assign(static_cast<size_t>(N) * static_cast<size_t>(active_vocab), 0.f);
    matvec_batch(output, mixed.data(), H, N, chunk_logits.data(), active_vocab, 0, active_vocab);
  }
};

RefModel::RefModel(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Options& o)
    : impl_(std::make_unique<Impl>(mf, mb, o)) {}
RefModel::~RefModel() = default;

const LookaheadStats& RefModel::lookahead() const { return impl_->la_stats; }
const SkipStats& RefModel::skip_stats() const { return impl_->skip_st; }

const std::vector<float>& RefModel::step_chunk(const int32_t* tokens, int n) {
  if (n <= 0) fail("ref: empty chunk");
  if (pos_ + n > impl_->max_ctx) fail("ref: context {} reached", impl_->max_ctx);
  if (impl_->la) fail("ref: the lookahead probe runs on step() only");
  impl_->forward_chunk(tokens, n, pos_);
  pos_ += n;
  return impl_->chunk_logits;
}
const std::vector<std::vector<float>>& RefModel::layer_weights() const { return impl_->expert_w; }
const std::vector<std::vector<int>>& RefModel::lookahead_pred(int p) const { return impl_->la_pred[p]; }
int RefModel::stage2_slots() const { return static_cast<int>(impl_->s2_pred.size()); }
const std::vector<std::vector<int>>& RefModel::stage2_pred(int slot) const { return impl_->s2_pred[slot]; }
const std::vector<CausalRecord>& RefModel::causal() const { return impl_->causal_rec; }

void RefModel::reset() {
  impl_->reset();
  pos_ = 0;
}

const std::vector<float>& RefModel::step(int32_t token) {
  if (pos_ >= impl_->max_ctx) fail("ref: context {} reached", impl_->max_ctx);
  impl_->forward(token, pos_, layer_norms_, layer_experts_);
  ++pos_;
  return impl_->logits;
}

// GPT-2 style byte-level BPE: each byte is shown as one unicode char; invert that mapping.
std::string detokenize(const gguf::ModelFiles& mf, const std::vector<int32_t>& ids) {
  const auto* tok = mf.kv("tokenizer.ggml.tokens");
  if (!tok) return {};
  // byte -> codepoint table of GPT-2
  std::vector<int> cp_of(256);
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    cp_of[b] = keep ? b : 256 + n++;
  }
  std::vector<int> byte_of(512, -1);
  for (int b = 0; b < 256; ++b) byte_of[cp_of[b]] = b;
  std::string out;
  for (int32_t id : ids) {
    if (id < 0 || static_cast<uint64_t>(id) >= tok->strings.size()) continue;
    const std::string& s = tok->strings[id];
    if (s.size() > 2 && s.front() == '<' && s.back() == '>') {  // special token: keep as text
      out += s;
      continue;
    }
    for (size_t i = 0; i < s.size();) {  // decode UTF-8 code points, map back to bytes
      const unsigned char c = static_cast<unsigned char>(s[i]);
      int cp, len;
      if (c < 0x80) { cp = c; len = 1; }
      else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F); len = 2; }
      else { cp = -1; len = 1; }
      if (cp >= 0 && cp < 512 && byte_of[cp] >= 0) out += static_cast<char>(byte_of[cp]);
      else out += s.substr(i, len);
      i += len;
    }
  }
  return out;
}

}  // namespace vx::ref
