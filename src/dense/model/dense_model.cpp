#include "model/dense_model.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "core/error.h"
#include "quant/dequant.h"

namespace axd::model {

inline bool can_dense_gpu_linear_type(uint32_t type) {
  return vx::quant::can_dequant_type(type);
}


namespace {

Family detect_family(std::string_view arch) {
  if (arch == "muse_glimmer" || arch == "muse-glimmer" || arch == "muse_glimmer_text" ||
      arch.starts_with("muse_glimmer") || arch.starts_with("muse-glimmer")) {
    return Family::MuseGlimmer;
  }
  if (arch == "gemma4" || arch == "gemma4_text") return Family::Gemma4;
  if (arch == "gemma3" || arch == "gemma3n") return Family::Gemma3;
  if (arch == "gemma2" || arch == "gemma") return Family::Gemma2;
  if (arch == "llama" || arch == "llama4") return Family::Llama;
  if (arch.starts_with("qwen")) return Family::Qwen;
  if (arch.starts_with("mistral") || arch.starts_with("ministral") ||
      arch.starts_with("devstral") || arch.starts_with("codestral")) {
    return Family::Mistral;
  }
  if (arch.starts_with("phi")) return Family::Phi;
  if (arch.starts_with("deepseek")) return Family::DeepSeek;
  return Family::GenericDense;
}

const vx::gguf::Value* find_arch_kv(const vx::gguf::ModelFiles& mf, std::string_view arch, std::string_view suffix) {
  const std::string k = std::format("{}.{}", arch, suffix);
  return mf.kv(k);
}

int64_t kv_int_or(const vx::gguf::ModelFiles& mf, std::string_view arch, std::string_view suffix, int64_t def_val, int layer = -1) {
  const auto* v = find_arch_kv(mf, arch, suffix);
  if (!v) return def_val;
  if (v->type == vx::gguf::ValueType::ARRAY && !v->ints.empty()) {
    const size_t idx = (layer >= 0 && static_cast<size_t>(layer) < v->ints.size()) ? static_cast<size_t>(layer) : 0;
    return v->ints[idx];
  }
  if (v->is_int()) return v->as_int();
  return def_val;
}

double kv_float_or(const vx::gguf::ModelFiles& mf, std::string_view arch, std::string_view suffix, double def_val, int layer = -1) {
  const auto* v = find_arch_kv(mf, arch, suffix);
  if (!v) return def_val;
  if (v->type == vx::gguf::ValueType::ARRAY) {
    if (!v->floats.empty()) {
      const size_t idx = (layer >= 0 && static_cast<size_t>(layer) < v->floats.size()) ? static_cast<size_t>(layer) : 0;
      return v->floats[idx];
    }
    if (!v->ints.empty()) {
      const size_t idx = (layer >= 0 && static_cast<size_t>(layer) < v->ints.size()) ? static_cast<size_t>(layer) : 0;
      return static_cast<double>(v->ints[idx]);
    }
  }
  return v->as_float();
}

const vx::gguf::TensorInfo* find_layer_tensor(const vx::gguf::ModelFiles& mf, int l, std::initializer_list<std::string_view> roles) {
  for (std::string_view r : roles) {
    const std::string name = std::format("blk.{}.{}", l, r);
    if (const auto* t = mf.tensor(name)) return t;
  }
  return nullptr;
}

uint64_t tensor_bytes_exact(uint32_t type, uint64_t elems) {
  auto b = vx::ggml_tensor_bytes(type, elems);
  if (!b.has_value()) {
    vx::fail("dense_model: cannot compute tensor bytes for type={} elems={}", vx::ggml_type_name(type), elems);
  }
  return *b;
}

void populate_spec_bytes(DenseModelSpec& s) {
  s.bytes_head = tensor_bytes_exact(s.head_type, static_cast<uint64_t>(s.n_vocab) * s.n_embd);
  s.bytes_embd = s.tied_lm_head ? 0 : tensor_bytes_exact(s.embd_type, static_cast<uint64_t>(s.n_vocab) * s.n_embd);
  if (s.ple_dim > 0) {
    s.bytes_ple_ram = tensor_bytes_exact(static_cast<uint32_t>(vx::GgmlType::Q4_0),
                                         static_cast<uint64_t>(s.n_layer) * s.n_vocab * s.ple_dim);
  } else {
    s.bytes_ple_ram = 0;
  }

  s.bytes_norms = static_cast<uint64_t>(s.n_embd) * sizeof(float);
  s.bytes_attn_total = 0;
  s.bytes_ffn_total = 0;
  s.layer_attn_bytes.assign(s.n_layer, 0);
  s.layer_ffn_bytes.assign(s.n_layer, 0);

  for (int l = 0; l < s.n_layer; ++l) {
    const auto& ls = s.layers[l];
    int norm_vecs = 2 + (ls.has_post_attn_norm ? 1 : 0) + (ls.has_post_ffn_norm ? 1 : 0);
    s.bytes_norms += static_cast<uint64_t>(norm_vecs) * s.n_embd * sizeof(float);
    if (ls.has_qk_norm) s.bytes_norms += 2ull * ls.head_dim * sizeof(float);
    if (ls.has_layer_scalar) s.bytes_norms += sizeof(float);

    const uint64_t q_el = static_cast<uint64_t>(ls.q_dim()) * s.n_embd;
    const uint64_t k_el = static_cast<uint64_t>(ls.kv_dim()) * s.n_embd;
    const uint64_t v_el = ls.k_eq_v ? 0ull : (static_cast<uint64_t>(ls.kv_dim()) * s.n_embd);
    const uint64_t g_el = ls.has_attn_gate ? (static_cast<uint64_t>(ls.q_dim()) * s.n_embd) : 0ull;
    const uint64_t o_el = static_cast<uint64_t>(s.n_embd) * ls.q_dim();
    uint64_t ab = tensor_bytes_exact(ls.eff_wq_type(), q_el) +
                  tensor_bytes_exact(ls.eff_wk_type(), k_el) +
                  (v_el ? tensor_bytes_exact(ls.eff_wv_type(), v_el) : 0ull) +
                  (g_el ? tensor_bytes_exact(ls.eff_wgate_type(), g_el) : 0ull) +
                  tensor_bytes_exact(ls.eff_wo_type(), o_el);
    if (ls.has_qkv_bias) {
      ab += static_cast<uint64_t>(ls.q_dim() + ls.kv_dim() + (ls.k_eq_v ? 0 : ls.kv_dim())) * sizeof(float);
    }
    if (ls.has_o_bias) {
      ab += static_cast<uint64_t>(s.n_embd) * sizeof(float);
    }

    const uint64_t ffn_mat_el = static_cast<uint64_t>(ls.n_ff) * s.n_embd;
    uint64_t fb = (ls.has_ffn_gate ? tensor_bytes_exact(ls.eff_ffn_gate_type(), ffn_mat_el) : 0ull) +
                  tensor_bytes_exact(ls.eff_ffn_up_type(), ffn_mat_el) +
                  tensor_bytes_exact(ls.eff_ffn_down_type(), ffn_mat_el);
    if (ls.has_ffn_bias) {
      fb += static_cast<uint64_t>((ls.has_ffn_gate ? 2 : 1) * ls.n_ff + s.n_embd) * sizeof(float);
    }

    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;
  }
}

}  // namespace

const char* family_name(Family f) {
  switch (f) {
    case Family::MuseGlimmer: return "MuseGlimmer";
    case Family::Gemma4: return "Gemma4";
    case Family::Gemma3: return "Gemma3";
    case Family::Gemma2: return "Gemma2";
    case Family::Llama: return "Llama";
    case Family::Qwen: return "Qwen";
    case Family::Mistral: return "Mistral";
    case Family::Phi: return "Phi";
    case Family::DeepSeek: return "DeepSeek";
    default: return "GenericDense";
  }
}

const char* act_name(ActKind a) {
  switch (a) {
    case ActKind::GeGLU: return "GeGLU";
    case ActKind::SwiGLU: return "SwiGLU";
    case ActKind::GELU: return "GELU";
    case ActKind::SiLU: return "SiLU";
    case ActKind::ReLU: return "ReLU";
    default: return "SwiGLU";
  }
}

const char* norm_name(NormKind n) {
  return (n == NormKind::LayerNorm) ? "LayerNorm" : "RMSNorm";
}

ChatTemplateKind detect_chat_template_from_jinja(std::string_view tpl) {
  if (tpl.empty()) return ChatTemplateKind::Auto;
  if (tpl.find("<|start|>") != std::string_view::npos && tpl.find("<|message|>") != std::string_view::npos) {
    return ChatTemplateKind::MuseGlimmer;
  }
  if (tpl.find("<|turn>") != std::string_view::npos || tpl.find("<turn|>") != std::string_view::npos) {
    return ChatTemplateKind::Gemma4;
  }
  if (tpl.find("<start_of_turn>") != std::string_view::npos) {
    return ChatTemplateKind::Gemma23;
  }
  if (tpl.find("<|start_header_id|>") != std::string_view::npos) {
    return ChatTemplateKind::Llama3;
  }
  if (tpl.find("<|user|>") != std::string_view::npos && tpl.find("<|end|>") != std::string_view::npos) {
    return ChatTemplateKind::Phi3;
  }
  if (tpl.find("[|user|]") != std::string_view::npos || tpl.find("[|endofturn|]") != std::string_view::npos) {
    return ChatTemplateKind::Exaone;
  }
  if (tpl.find("\xEF\xBD\x9CUser\xEF\xBD\x9C") != std::string_view::npos ||
      tpl.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string_view::npos) {
    return ChatTemplateKind::DeepSeek;
  }
  if (tpl.find("[INST]") != std::string_view::npos) {
    return ChatTemplateKind::MistralInst;
  }
  if (tpl.find("<|im_start|>") != std::string_view::npos) {
    return ChatTemplateKind::ChatML;
  }
  return ChatTemplateKind::Auto;
}

void compute_rope_inv_freq(const LayerSpec& ls,
                           int effective_max_ctx,
                           std::vector<float>& out_inv_freq,
                           float& out_mscale,
                           std::span<const float> rope_freqs) {
  out_inv_freq.clear();
  out_mscale = 1.0f;
  if (ls.rope_dim <= 0 || ls.rope_base <= 0.0f) return;

  const int half = ls.rope_dim / 2;
  out_inv_freq.resize(static_cast<size_t>(half));
  const double base = static_cast<double>(ls.rope_base);
  const double denom = static_cast<double>(ls.rope_proportional ? ls.head_dim : ls.rope_dim);
  constexpr double kTwoPi = 6.28318530717958647692;

  std::vector<double> base_freq(static_cast<size_t>(half));
  for (int p = 0; p < half; ++p) {
    base_freq[static_cast<size_t>(p)] = std::pow(base, -static_cast<double>(2 * p) / denom);
  }

  if (!rope_freqs.empty()) {
    for (int p = 0; p < half; ++p) {
      double f = base_freq[static_cast<size_t>(p)];
      if (static_cast<size_t>(p) < rope_freqs.size() && rope_freqs[static_cast<size_t>(p)] > 0.0f) {
        f /= static_cast<double>(rope_freqs[static_cast<size_t>(p)]);
      }
      out_inv_freq[static_cast<size_t>(p)] = static_cast<float>(f);
    }
    return;
  }

  const RopeScalingKind kind = ls.rope_scaling_kind;
  if (kind == RopeScalingKind::Linear && ls.rope_llama3_factor > 1.0f) {
    const double inv_f = 1.0 / static_cast<double>(ls.rope_llama3_factor);
    for (int p = 0; p < half; ++p) {
      out_inv_freq[static_cast<size_t>(p)] = static_cast<float>(base_freq[static_cast<size_t>(p)] * inv_f);
    }
    return;
  }

  if ((kind == RopeScalingKind::Llama3 || kind == RopeScalingKind::None) && ls.rope_llama3_factor > 1.0f &&
      ls.rope_llama3_orig_ctx > 0 && ls.rope_llama3_high_freq > ls.rope_llama3_low_freq) {
    const double factor = static_cast<double>(ls.rope_llama3_factor);
    const double orig = static_cast<double>(ls.rope_llama3_orig_ctx);
    const double low_f = static_cast<double>(ls.rope_llama3_low_freq);
    const double high_f = static_cast<double>(ls.rope_llama3_high_freq);
    const double low_wl = orig / low_f;
    const double high_wl = orig / high_f;
    for (int p = 0; p < half; ++p) {
      double f = base_freq[static_cast<size_t>(p)];
      const double wl = kTwoPi / f;
      if (wl > low_wl) {
        f /= factor;
      } else if (wl >= high_wl) {
        const double smooth = (orig / wl - low_f) / (high_f - low_f);
        f = (1.0 - smooth) * (f / factor) + smooth * f;
      }
      out_inv_freq[static_cast<size_t>(p)] = static_cast<float>(f);
    }
    return;
  }

  if (kind == RopeScalingKind::YaRN && ls.rope_llama3_factor > 1.0f) {
    const double factor = static_cast<double>(ls.rope_llama3_factor);
    const double orig = static_cast<double>(std::max(1, ls.rope_llama3_orig_ctx));
    const double beta_fast = static_cast<double>(ls.rope_yarn_beta_fast > 0.0f ? ls.rope_yarn_beta_fast : 32.0f);
    const double beta_slow = static_cast<double>(ls.rope_yarn_beta_slow > 0.0f ? ls.rope_yarn_beta_slow : 1.0f);
    auto find_corr = [&](double n_rot) {
      return (static_cast<double>(ls.rope_dim) * std::log(orig / (n_rot * kTwoPi))) / (2.0 * std::log(base));
    };
    const double low = std::max(0.0, std::floor(find_corr(beta_fast)));
    double high = std::min(static_cast<double>(ls.rope_dim - 1), std::ceil(find_corr(beta_slow)));
    if (std::abs(high - low) < 1e-6) high += 0.001;
    for (int p = 0; p < half; ++p) {
      const double ramp = std::clamp((static_cast<double>(p) - low) / (high - low), 0.0, 1.0);
      const double extrap = 1.0 - ramp;
      const double f = base_freq[static_cast<size_t>(p)];
      out_inv_freq[static_cast<size_t>(p)] = static_cast<float>((f / factor) * (1.0 - extrap) + f * extrap);
    }
    auto get_mscale = [](double sc, double ms) {
      return (sc <= 1.0) ? 1.0 : (0.1 * ms * std::log(sc) + 1.0);
    };
    if (ls.rope_attn_factor > 0.0f) {
      out_mscale = ls.rope_attn_factor;
    } else if (ls.rope_yarn_mscale > 0.0f && ls.rope_yarn_mscale_all_dim > 0.0f) {
      out_mscale = static_cast<float>(get_mscale(factor, ls.rope_yarn_mscale) /
                                      get_mscale(factor, ls.rope_yarn_mscale_all_dim));
    } else {
      out_mscale = static_cast<float>(get_mscale(factor, ls.rope_yarn_mscale > 0.0f ? ls.rope_yarn_mscale : 1.0));
    }
    return;
  }

  if (kind == RopeScalingKind::LongRoPE) {
    const int orig = std::max(1, ls.rope_llama3_orig_ctx);
    const bool use_long = (effective_max_ctx > orig) && !ls.rope_long_factor.empty();
    const auto& ext_factors = use_long ? ls.rope_long_factor
                                       : (!ls.rope_short_factor.empty() ? ls.rope_short_factor : ls.rope_long_factor);
    for (int p = 0; p < half; ++p) {
      const double div = (static_cast<size_t>(p) < ext_factors.size() && ext_factors[static_cast<size_t>(p)] > 0.0f)
                             ? static_cast<double>(ext_factors[static_cast<size_t>(p)])
                             : 1.0;
      out_inv_freq[static_cast<size_t>(p)] = static_cast<float>(base_freq[static_cast<size_t>(p)] / div);
    }
    if (ls.rope_attn_factor > 0.0f) {
      out_mscale = ls.rope_attn_factor;
    } else if (ls.rope_llama3_factor > 1.0f && orig > 1) {
      out_mscale = static_cast<float>(std::sqrt(1.0 + std::log(static_cast<double>(ls.rope_llama3_factor)) /
                                                          std::log(static_cast<double>(orig))));
    }
    return;
  }

  const double fscale = (ls.rope_freq_scale > 0.0f) ? static_cast<double>(ls.rope_freq_scale) : 1.0;
  for (int p = 0; p < half; ++p) {
    out_inv_freq[static_cast<size_t>(p)] = static_cast<float>(base_freq[static_cast<size_t>(p)] * fscale);
  }
}

uint64_t DenseModelSpec::total_params() const {
  uint64_t p = static_cast<uint64_t>(n_vocab) * n_embd * (tied_lm_head ? 1ull : 2ull);
  if (ple_dim > 0) p += static_cast<uint64_t>(n_layer) * n_vocab * ple_dim;
  for (const auto& ls : layers) {
    p += static_cast<uint64_t>(ls.q_dim()) * n_embd;
    p += static_cast<uint64_t>(ls.kv_dim()) * n_embd;
    if (!ls.k_eq_v) p += static_cast<uint64_t>(ls.kv_dim()) * n_embd;
    if (ls.has_attn_gate) p += static_cast<uint64_t>(ls.q_dim()) * n_embd;
    p += static_cast<uint64_t>(n_embd) * ls.q_dim();
    p += (ls.has_ffn_gate ? 3ull : 2ull) * static_cast<uint64_t>(ls.n_ff) * n_embd;
  }
  return p;
}

int DenseModelSpec::count_sliding_layers() const {
  int c = 0;
  for (const auto& l : layers) if (l.is_sliding) ++c;
  return c;
}

int DenseModelSpec::count_global_layers() const {
  return n_layer - count_sliding_layers();
}

int DenseModelSpec::count_k_eq_v_layers() const {
  int c = 0;
  for (const auto& l : layers) if (l.k_eq_v) ++c;
  return c;
}

BoundDenseModel bind_dense_gguf(const vx::gguf::ModelFiles& mf) {
  BoundDenseModel bm;
  DenseModelSpec& s = bm.spec;

  const auto* arch_kv = mf.kv("general.architecture");
  if (!arch_kv) vx::fail("bind_dense_gguf: missing general.architecture in GGUF");
  s.arch_str = arch_kv->as_string();
  if (s.arch_str == "qwen4exp") {
    vx::fail("bind_dense_gguf: '{}' is an MoE model; use CUDAXceed MoE (`vx run` / `vx serve`) or a Dense GGUF for CUDAXceed Dense", s.arch_str);
  }
  if (const auto* n_exp = find_arch_kv(mf, s.arch_str, "expert_count"); n_exp && n_exp->is_int() && n_exp->as_int() > 1) {
    vx::fail("bind_dense_gguf: GGUF declares expert_count={} (MoE); CUDAXceed Dense targets Dense transformers", n_exp->as_int());
  }
  if (s.arch_str.starts_with("mamba") || s.arch_str.starts_with("rwkv") ||
      find_arch_kv(mf, s.arch_str, "ssm.state_size") != nullptr) {
    vx::fail("bind_dense_gguf: '{}' uses recurrent/SSM layers; CUDAXceed Dense targets Dense Transformer models", s.arch_str);
  }
  if (s.arch_str.starts_with("command") || s.arch_str.starts_with("cohere")) {
    vx::fail("bind_dense_gguf: '{}' uses parallel attention+FFN without separate ffn_norm; not supported by CUDAXceed Dense", s.arch_str);
  }

  s.family = detect_family(s.arch_str);
  const bool is_gemma = (s.family == Family::Gemma4 || s.family == Family::Gemma3 || s.family == Family::Gemma2);
  const bool is_muse = (s.family == Family::MuseGlimmer);
  s.act = is_gemma ? ActKind::GeGLU : ActKind::SwiGLU;
  if (const auto* nm = mf.kv("general.name")) s.name = nm->as_string();
  else s.name = s.arch_str;

  s.n_layer = static_cast<int>(kv_int_or(mf, s.arch_str, "block_count", 0));
  s.n_embd = static_cast<int>(kv_int_or(mf, s.arch_str, "embedding_length", 0));
  s.ctx_train = static_cast<int>(kv_int_or(mf, s.arch_str, "context_length", 32768));
  const double def_eps = is_muse ? 1e-5 : 1e-6;
  if (find_arch_kv(mf, s.arch_str, "attention.layer_norm_rms_epsilon")) {
    s.rms_eps = static_cast<float>(kv_float_or(mf, s.arch_str, "attention.layer_norm_rms_epsilon", def_eps));
  } else if (find_arch_kv(mf, s.arch_str, "attention.layer_norm_epsilon")) {
    s.rms_eps = static_cast<float>(kv_float_or(mf, s.arch_str, "attention.layer_norm_epsilon", 1e-5));
  } else {
    s.rms_eps = static_cast<float>(def_eps);
  }
  s.post_rms_eps = static_cast<float>(kv_float_or(mf, s.arch_str, "attention.post_norm_rms_epsilon", is_muse ? 1e-8 : 0.0));
  s.has_embed_norm = (kv_int_or(mf, s.arch_str, "has_embed_norm", is_muse ? 1 : 0) != 0);
  s.final_logit_softcap = static_cast<float>(kv_float_or(mf, s.arch_str, "final_logit_softcapping", 0.0));
  if (const auto* tpl = mf.kv("tokenizer.chat_template"); tpl && tpl->type == vx::gguf::ValueType::STRING) {
    s.chat_template_hint = detect_chat_template_from_jinja(tpl->as_string());
  }
  if (const auto* eos_kv = mf.kv("tokenizer.ggml.eos_token_id")) {
    if (eos_kv->type == vx::gguf::ValueType::ARRAY) {
      for (int64_t id : eos_kv->ints) {
        if (id >= 0) s.extra_eos_token_ids.push_back(static_cast<int32_t>(id));
      }
    } else if (eos_kv->is_int() && eos_kv->as_int() >= 0) {
      s.extra_eos_token_ids.push_back(static_cast<int32_t>(eos_kv->as_int()));
    }
  }
  if (const auto* om = find_arch_kv(mf, s.arch_str, "output_multiplier")) {
    s.output_multiplier = static_cast<float>(om->as_float());
  } else if (const auto* ls_kv = find_arch_kv(mf, s.arch_str, "logit_scale")) {
    s.output_multiplier = static_cast<float>(ls_kv->as_float());
  } else {
    s.output_multiplier = is_muse ? 0.19611613513818404f : 1.0f;
  }

  s.embd_scale = is_gemma ? std::sqrt(static_cast<float>(s.n_embd)) : 1.0f;
  if (const auto* es = find_arch_kv(mf, s.arch_str, "embedding_scale")) {
    s.embd_scale = static_cast<float>(es->as_float());
  }
  const bool is_non_neox_arch = (s.family == Family::Llama || s.family == Family::Mistral ||
                                 s.arch_str == "falcon" || s.arch_str == "internlm2");
  s.rope_neox = !is_non_neox_arch;
  if (const auto* rn = find_arch_kv(mf, s.arch_str, "rope.is_neox")) {
    s.rope_neox = (rn->as_int() != 0);
  }
  if (const auto* nau = find_arch_kv(mf, s.arch_str, "norm_add_unit_offset")) {
    s.norm_add_unit_offset = (nau->as_int() != 0);
  }

  bm.token_embd = mf.tensor("token_embd.weight");
  bm.output_norm = mf.tensor("output_norm.weight");
  bm.output_norm_bias = mf.tensor("output_norm.bias");
  bm.output_head = mf.tensor("output.weight");
  bm.ple_table = mf.tensor("per_layer_token_embd.weight");
  bm.ple_model_proj = mf.tensor("per_layer_model_proj.weight");
  bm.ple_proj_norm = mf.tensor("per_layer_proj_norm.weight");
  bm.rope_freqs = mf.tensor("rope_freqs.weight");
  if (bm.rope_freqs) {
    if (bm.rope_freqs->shape.size() != 1 || bm.rope_freqs->n_elems == 0) {
      vx::fail("bind_dense_gguf: rope_freqs.weight must be a non-empty 1D tensor");
    }
    if (!vx::quant::can_dequant_type(bm.rope_freqs->type)) {
      vx::fail("bind_dense_gguf: rope_freqs.weight uses unsupported quantization type {} ({})",
               vx::ggml_type_name(bm.rope_freqs->type), bm.rope_freqs->type);
    }
    s.has_rope_freqs = true;
  }
  if (bm.output_norm_bias != nullptr) {
    s.norm_kind = NormKind::LayerNorm;
  }

  if (!bm.token_embd || !bm.output_norm) {
    vx::fail("bind_dense_gguf: missing token_embd.weight or output_norm.weight");
  }
  if (bm.token_embd->shape.size() != 2) {
    vx::fail("bind_dense_gguf: token_embd.weight must be 2D (got {}D)", bm.token_embd->shape.size());
  }
  if (s.n_embd == 0) s.n_embd = static_cast<int>(bm.token_embd->shape[0]);
  s.n_vocab = static_cast<int>(bm.token_embd->shape[1]);
  if (s.n_embd <= 0 || s.n_vocab <= 0 || static_cast<int>(bm.token_embd->shape[0]) != s.n_embd) {
    vx::fail("bind_dense_gguf: invalid token_embd shape [{}, {}] vs embedding_length={}",
             bm.token_embd->shape[0], bm.token_embd->shape[1], s.n_embd);
  }
  if (static_cast<int>(bm.output_norm->n_elems) != s.n_embd) {
    vx::fail("bind_dense_gguf: output_norm.weight elems {} != n_embd {}", bm.output_norm->n_elems, s.n_embd);
  }
  if (!bm.output_head) {
    bm.output_head = bm.token_embd;
    s.tied_lm_head = true;
  } else {
    s.tied_lm_head = false;
    if (bm.output_head->shape.size() != 2 ||
        static_cast<int>(bm.output_head->shape[0]) != s.n_embd ||
        static_cast<int>(bm.output_head->shape[1]) != s.n_vocab) {
      vx::fail("bind_dense_gguf: output.weight shape mismatch (expected [{}, {}])", s.n_embd, s.n_vocab);
    }
  }
  s.embd_type = bm.token_embd->type;
  s.head_type = bm.output_head->type;
  if (!vx::quant::can_dequant_type(s.embd_type)) {
    vx::fail("bind_dense_gguf: token_embd.weight uses unsupported GGUF quant type {}",
             vx::ggml_type_name(s.embd_type));
  }
  if (!can_dense_gpu_linear_type(s.head_type)) {
    vx::fail("bind_dense_gguf: output.weight uses unsupported GPU GGUF quant type {}",
             vx::ggml_type_name(s.head_type));
  }
  if (bm.ple_model_proj && !can_dense_gpu_linear_type(bm.ple_model_proj->type)) {
    vx::fail("bind_dense_gguf: per_layer_model_proj.weight uses unsupported GPU GGUF quant type {}",
             vx::ggml_type_name(bm.ple_model_proj->type));
  }
  if (bm.ple_table) {
    s.bytes_ple_ram = bm.ple_table->nbytes;
    if (s.n_layer > 0 && s.n_vocab > 0) {
      s.ple_dim = static_cast<int>(bm.ple_table->n_elems / (static_cast<uint64_t>(s.n_layer) * s.n_vocab));
    }
  }

  if (s.n_layer <= 0) vx::fail("bind_dense_gguf: invalid block_count={}", s.n_layer);
  s.layers.resize(s.n_layer);
  bm.layers.resize(s.n_layer);
  s.layer_attn_bytes.assign(s.n_layer, 0);
  s.layer_ffn_bytes.assign(s.n_layer, 0);
  s.bytes_embd = s.tied_lm_head ? 0 : bm.token_embd->nbytes;
  s.bytes_head = bm.output_head->nbytes;
  s.bytes_norms = bm.output_norm->nbytes + (bm.rope_freqs ? bm.rope_freqs->nbytes : 0ull);

  const int default_swa = static_cast<int>(kv_int_or(mf, s.arch_str, "attention.sliding_window", is_muse ? 2048 : 0));
  const double default_rope_base = kv_float_or(mf, s.arch_str, "rope.freq_base", is_muse ? 500000.0 : 10000.0);
  const double default_local_rope =
      (s.family == Family::Gemma3 || s.family == Family::Gemma4) ? 10000.0 : default_rope_base;
  const double local_rope_base = kv_float_or(mf, s.arch_str, "rope.freq_base_swa", default_local_rope);
  const float default_attn_softcap = static_cast<float>(kv_float_or(mf, s.arch_str, "attn_logit_softcapping", 0.0));
  const float default_qk_scale = static_cast<float>(kv_float_or(mf, s.arch_str, "attention.qk_scale_factor", is_muse ? 3.87 : 1.0));
  std::string rope_scaling_type;
  if (const auto* rst = find_arch_kv(mf, s.arch_str, "rope.scaling.type")) {
    rope_scaling_type = rst->as_string();
  }
  const RopeScalingKind rope_scaling_kind =
      (rope_scaling_type == "llama3")   ? RopeScalingKind::Llama3 :
      (rope_scaling_type == "yarn")     ? RopeScalingKind::YaRN :
      (rope_scaling_type == "linear")   ? RopeScalingKind::Linear :
      (rope_scaling_type == "longrope") ? RopeScalingKind::LongRoPE :
                                          RopeScalingKind::None;
  const float rope_scale_factor = (rope_scaling_kind != RopeScalingKind::None)
      ? static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.factor", 1.0))
      : 1.0f;
  const float llama3_rope_low = (rope_scaling_kind == RopeScalingKind::Llama3)
      ? static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.low_freq_factor", 1.0))
      : 1.0f;
  const float llama3_rope_high = (rope_scaling_kind == RopeScalingKind::Llama3)
      ? static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.high_freq_factor", 4.0))
      : 4.0f;
  const int rope_orig_ctx = (rope_scaling_kind != RopeScalingKind::None)
      ? static_cast<int>(kv_int_or(mf, s.arch_str, "rope.scaling.original_context_length", 8192))
      : 8192;
  const float rope_yarn_beta_fast = static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.beta_fast", 32.0));
  const float rope_yarn_beta_slow = static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.beta_slow", 1.0));
  const float rope_attn_factor = static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scaling.attn_factor", 0.0));
  const float rope_freq_scale = static_cast<float>(kv_float_or(mf, s.arch_str, "rope.scale_linear", 1.0));

  for (int l = 0; l < s.n_layer; ++l) {
    LayerTensors& lt = bm.layers[l];
    LayerSpec& ls = s.layers[l];
    ls.layer_idx = l;

    lt.attn_norm = find_layer_tensor(mf, l, {"attn_norm.weight"});
    lt.attn_norm_bias = find_layer_tensor(mf, l, {"attn_norm.bias"});
    lt.wq = find_layer_tensor(mf, l, {"attn_q.weight"});
    lt.wk = find_layer_tensor(mf, l, {"attn_k.weight"});
    lt.wv = find_layer_tensor(mf, l, {"attn_v.weight"});
    lt.wqkv = find_layer_tensor(mf, l, {"attn_qkv.weight"});
    lt.wgate = find_layer_tensor(mf, l, {"attn_gate.weight", "attn_q_gate.weight"});
    lt.wo = find_layer_tensor(mf, l, {"attn_output.weight"});
    lt.bq = find_layer_tensor(mf, l, {"attn_q.bias"});
    lt.bk = find_layer_tensor(mf, l, {"attn_k.bias"});
    lt.bv = find_layer_tensor(mf, l, {"attn_v.bias"});
    lt.bqkv = find_layer_tensor(mf, l, {"attn_qkv.bias"});
    lt.bo = find_layer_tensor(mf, l, {"attn_output.bias"});
    lt.q_norm = find_layer_tensor(mf, l, {"attn_q_norm.weight"});
    lt.k_norm = find_layer_tensor(mf, l, {"attn_k_norm.weight"});
    lt.post_attn_norm = find_layer_tensor(mf, l, {"post_attention_norm.weight", "attn_post_norm.weight"});
    lt.ffn_norm = find_layer_tensor(mf, l, {"ffn_norm.weight"});
    lt.ffn_norm_bias = find_layer_tensor(mf, l, {"ffn_norm.bias"});
    lt.ffn_gate = find_layer_tensor(mf, l, {"ffn_gate.weight"});
    lt.ffn_up = find_layer_tensor(mf, l, {"ffn_up.weight"});
    lt.ffn_gate_up = find_layer_tensor(mf, l, {"ffn_gate_up.weight"});
    lt.ffn_down = find_layer_tensor(mf, l, {"ffn_down.weight"});
    lt.b_ffn_gate = find_layer_tensor(mf, l, {"ffn_gate.bias"});
    lt.b_ffn_up = find_layer_tensor(mf, l, {"ffn_up.bias"});
    lt.b_ffn_gate_up = find_layer_tensor(mf, l, {"ffn_gate_up.bias"});
    lt.b_ffn_down = find_layer_tensor(mf, l, {"ffn_down.bias"});
    lt.post_ffn_norm = find_layer_tensor(mf, l, {"post_ffw_norm.weight", "ffn_post_norm.weight"});
    lt.layer_scalar = find_layer_tensor(mf, l, {"layer_output_scale.weight", "layer_scalar.weight", "layer_scalar"});
    lt.ple_gate = find_layer_tensor(mf, l, {"inp_gate.weight", "ple_gate.weight", "per_layer_input_gate.weight"});
    lt.ple_proj = find_layer_tensor(mf, l, {"proj.weight", "ple_proj.weight", "per_layer_proj.weight"});
    lt.ple_post_norm = find_layer_tensor(mf, l, {"post_norm.weight", "ple_post_norm.weight", "per_layer_post_norm.weight"});

    if (lt.attn_norm_bias || lt.ffn_norm_bias) {
      s.norm_kind = NormKind::LayerNorm;
      ls.has_norm_bias = true;
    }

    const bool has_sep_qkv = (lt.wq != nullptr && lt.wk != nullptr);
    const bool has_fused_qkv = (!has_sep_qkv && lt.wqkv != nullptr);
    const bool has_sep_gu = (lt.ffn_gate != nullptr && lt.ffn_up != nullptr);
    const bool has_fused_gu = (!has_sep_gu && lt.ffn_gate_up != nullptr);
    const bool has_nongated_ffn = (!has_sep_gu && !has_fused_gu && lt.ffn_up != nullptr);

    if (!lt.attn_norm || (!has_sep_qkv && !has_fused_qkv) || !lt.wo || !lt.ffn_norm ||
        (!has_sep_gu && !has_fused_gu && !has_nongated_ffn) || !lt.ffn_down) {
      vx::fail("bind_dense_gguf: layer {} is missing required attention or FFN tensors", l);
    }
    auto check_2d = [&](const vx::gguf::TensorInfo* ti, const char* role) {
      if (ti->shape.size() != 2) {
        vx::fail("bind_dense_gguf: layer {} {} must be 2D (got {}D)", l, role, ti->shape.size());
      }
      if (!can_dense_gpu_linear_type(ti->type)) {
        vx::fail("bind_dense_gguf: layer {} {} uses unsupported GPU GGUF quant type {}",
                 l, role, vx::ggml_type_name(ti->type));
      }
    };
    if (has_sep_qkv) {
      check_2d(lt.wq, "attn_q.weight");
      check_2d(lt.wk, "attn_k.weight");
      if (lt.wv) check_2d(lt.wv, "attn_v.weight");
    } else {
      check_2d(lt.wqkv, "attn_qkv.weight");
    }
    if (lt.wgate) check_2d(lt.wgate, "attn_gate.weight");
    check_2d(lt.wo, "attn_output.weight");
    if (has_sep_gu) {
      check_2d(lt.ffn_gate, "ffn_gate.weight");
      check_2d(lt.ffn_up, "ffn_up.weight");
    } else if (has_fused_gu) {
      check_2d(lt.ffn_gate_up, "ffn_gate_up.weight");
    } else {
      check_2d(lt.ffn_up, "ffn_up.weight");
    }
    check_2d(lt.ffn_down, "ffn_down.weight");

    ls.has_ffn_gate = !has_nongated_ffn;
    if (has_nongated_ffn && is_gated_act(s.act)) {
      s.act = (s.arch_str.find("opt") != std::string::npos) ? ActKind::ReLU : ActKind::GELU;
    }

    // Record exact per-tensor quant types (allows heterogeneous mixed-quant GGUFs like Q4_K_M / Q5_K_M / Q3_K_M!).
    ls.wq_type = has_sep_qkv ? lt.wq->type : lt.wqkv->type;
    ls.wk_type = has_sep_qkv ? lt.wk->type : lt.wqkv->type;
    ls.wv_type = has_sep_qkv ? (lt.wv ? lt.wv->type : ls.wk_type) : lt.wqkv->type;
    ls.wgate_type = lt.wgate ? lt.wgate->type : ls.wq_type;
    ls.wo_type = lt.wo->type;
    ls.ffn_gate_type = has_sep_gu ? lt.ffn_gate->type : (has_fused_gu ? lt.ffn_gate_up->type : lt.ffn_up->type);
    ls.ffn_up_type = has_sep_gu ? lt.ffn_up->type : (has_fused_gu ? lt.ffn_gate_up->type : lt.ffn_up->type);
    ls.ffn_down_type = lt.ffn_down->type;

    ls.layer_attn_type = ls.wq_type;
    ls.layer_ffn_type = ls.ffn_up_type;
    if (l == 0) {
      s.attn_type = ls.layer_attn_type;
      s.ffn_type = ls.layer_ffn_type;
      s.global_ffn_type = ls.layer_ffn_type;
    }

    const int meta_n_head = static_cast<int>(kv_int_or(mf, s.arch_str, "attention.head_count", 32, l));
    const int meta_n_kv = static_cast<int>(kv_int_or(mf, s.arch_str, "attention.head_count_kv", meta_n_head, l));
    int q_dim = 0;
    int k_dim = 0;
    if (has_sep_qkv) {
      q_dim = static_cast<int>(lt.wq->shape[1]);
      k_dim = static_cast<int>(lt.wk->shape[1]);
      ls.k_eq_v = (lt.wv == nullptr);
    } else {
      const int qkv_rows = static_cast<int>(lt.wqkv->shape[1]);
      const int hd = static_cast<int>(kv_int_or(mf, s.arch_str, "attention.key_length",
                                                qkv_rows / std::max(1, meta_n_head + 2 * meta_n_kv), l));
      q_dim = meta_n_head * hd;
      k_dim = meta_n_kv * hd;
      if (q_dim + 2 * k_dim != qkv_rows) {
        vx::fail("bind_dense_gguf: layer {} attn_qkv rows {} != q_dim({}) + 2*kv_dim({})",
                 l, qkv_rows, q_dim, k_dim);
      }
      ls.k_eq_v = false;
    }
    ls.has_v_norm = (s.family == Family::Gemma4) || ls.k_eq_v;
    ls.has_attn_gate = (lt.wgate != nullptr);
    ls.qk_scale_factor = default_qk_scale;
    ls.n_ff = has_sep_gu ? static_cast<int>(lt.ffn_gate->shape[1])
                         : (has_fused_gu ? static_cast<int>(lt.ffn_gate_up->shape[1] / 2)
                                         : static_cast<int>(lt.ffn_up->shape[1]));

    if (has_sep_qkv) {
      if (static_cast<int>(lt.wq->shape[0]) != s.n_embd || static_cast<int>(lt.wk->shape[0]) != s.n_embd ||
          (lt.wv && (static_cast<int>(lt.wv->shape[0]) != s.n_embd || static_cast<int>(lt.wv->shape[1]) != k_dim))) {
        vx::fail("bind_dense_gguf: layer {} attention projection shape mismatch (n_embd={}, q_dim={}, k_dim={})",
                 l, s.n_embd, q_dim, k_dim);
      }
    } else if (static_cast<int>(lt.wqkv->shape[0]) != s.n_embd) {
      vx::fail("bind_dense_gguf: layer {} attn_qkv ncols {} != n_embd {}", l, lt.wqkv->shape[0], s.n_embd);
    }
    if ((lt.wgate && (static_cast<int>(lt.wgate->shape[0]) != s.n_embd || static_cast<int>(lt.wgate->shape[1]) != q_dim)) ||
        static_cast<int>(lt.wo->shape[0]) != q_dim || static_cast<int>(lt.wo->shape[1]) != s.n_embd) {
      vx::fail("bind_dense_gguf: layer {} attention o/gate shape mismatch (n_embd={}, q_dim={})", l, s.n_embd, q_dim);
    }
    if (ls.n_ff <= 0 ||
        (has_sep_gu && (static_cast<int>(lt.ffn_gate->shape[0]) != s.n_embd ||
                        static_cast<int>(lt.ffn_up->shape[0]) != s.n_embd ||
                        static_cast<int>(lt.ffn_up->shape[1]) != ls.n_ff)) ||
        (has_fused_gu && (static_cast<int>(lt.ffn_gate_up->shape[0]) != s.n_embd ||
                          static_cast<int>(lt.ffn_gate_up->shape[1]) != 2 * ls.n_ff)) ||
        (has_nongated_ffn && (static_cast<int>(lt.ffn_up->shape[0]) != s.n_embd ||
                              static_cast<int>(lt.ffn_up->shape[1]) != ls.n_ff)) ||
        static_cast<int>(lt.ffn_down->shape[0]) != ls.n_ff || static_cast<int>(lt.ffn_down->shape[1]) != s.n_embd) {
      vx::fail("bind_dense_gguf: layer {} FFN projection shape mismatch (n_embd={}, n_ff={})", l, s.n_embd, ls.n_ff);
    }

    ls.n_head = meta_n_head;
    if (lt.q_norm && lt.q_norm->n_elems > 0) {
      ls.head_dim = static_cast<int>(lt.q_norm->n_elems);
    } else {
      ls.head_dim = static_cast<int>(kv_int_or(mf, s.arch_str, "attention.key_length", q_dim / std::max(1, ls.n_head), l));
    }
    if (ls.head_dim <= 0 || (q_dim % ls.head_dim) != 0 || (k_dim % ls.head_dim) != 0) {
      vx::fail("bind_dense_gguf: layer {} invalid head_dim={} for q_dim={} k_dim={}", l, ls.head_dim, q_dim, k_dim);
    }
    ls.n_head = q_dim / ls.head_dim;
    ls.n_head_kv = k_dim / ls.head_dim;
    if (ls.n_head <= 0 || ls.n_head_kv <= 0 || (ls.n_head % ls.n_head_kv) != 0) {
      vx::fail("bind_dense_gguf: layer {} invalid head counts n_head={} n_head_kv={}", l, ls.n_head, ls.n_head_kv);
    }

    int swa = -1;
    if (const auto* swp = find_arch_kv(mf, s.arch_str, "attention.sliding_window_pattern")) {
      if (swp->type == vx::gguf::ValueType::ARRAY && !swp->ints.empty()) {
        const size_t idx = (static_cast<size_t>(l) < swp->ints.size()) ? static_cast<size_t>(l) : 0;
        if (swp->elem == vx::gguf::ValueType::BOOL) {
          // Standard llama.cpp GGUF (e.g. Gemma 4): `BOOL[]` where `true` = local SWA (`default_swa`), `false` = global (`0`).
          swa = (swp->ints[idx] != 0) ? default_swa : 0;
        } else {
          swa = static_cast<int>(swp->ints[idx]);
        }
      } else if (swp->type == vx::gguf::ValueType::BOOL) {
        swa = (swp->as_int() != 0) ? default_swa : 0;
      } else if (swp->is_int()) {
        const int period = static_cast<int>(swp->as_int());
        if (period > 1) {
          // Scalar periodicity (e.g. Gemma 3 `attention.sliding_window_pattern = 6`):
          // global full-attention layer iff `(l + 1) % P == 0`, else sliding with `default_swa`.
          swa = (((l + 1) % period) == 0) ? 0 : default_swa;
        } else {
          swa = 0;
        }
      }
    }
    if (swa < 0 && default_swa > 0) {
      if (s.family == Family::MuseGlimmer) {
        swa = ((l % 4) == 3) ? 0 : default_swa;
      } else if (s.family == Family::Gemma4) {
        const bool is_global = ls.k_eq_v || ((l + 1) % 6 == 0);
        swa = is_global ? 0 : default_swa;
      } else if (s.family == Family::Gemma3) {
        swa = (((l + 1) % 6) == 0) ? 0 : default_swa;
      } else if (s.family == Family::Gemma2) {
        swa = ((l % 2) == 0) ? default_swa : 0;
      } else {
        swa = default_swa;
      }
    }
    ls.is_sliding = (swa > 0);
    ls.sliding_window = std::max(0, swa);
    if (!ls.is_sliding) s.global_ffn_type = ls.layer_ffn_type;

    if (ls.is_sliding && (s.family == Family::Gemma4 || s.family == Family::Gemma3)) {
      ls.rope_base = static_cast<float>(local_rope_base);
    } else {
      const double def_rb = (is_muse && !ls.is_sliding) ? 0.0 : default_rope_base;
      ls.rope_base = static_cast<float>(kv_float_or(mf, s.arch_str, "rope.freq_base", def_rb, l));
    }

    const int def_rope_dim = (ls.rope_base <= 0.0f) ? 0 : ls.head_dim;
    const int meta_rope_dim = static_cast<int>(kv_int_or(mf, s.arch_str, "rope.dimension_count", def_rope_dim, l));
    if (ls.rope_base <= 0.0f) {
      ls.rope_dim = 0;  // Full NoPE layer (e.g. Muse Glimmer Global layers 3, 7, ..., 51)
    } else if (s.family == Family::Gemma4 && !ls.is_sliding && meta_rope_dim == ls.head_dim && ls.head_dim >= 512) {
      const double prop = kv_float_or(mf, s.arch_str, "rope.proportion", 0.25, l);
      ls.rope_dim = static_cast<int>(std::nearbyint(ls.head_dim * prop));
    } else {
      ls.rope_dim = std::clamp(meta_rope_dim, 0, ls.head_dim);
    }
    ls.rope_proportional = (s.family == Family::Gemma4) && (ls.rope_dim > 0 && ls.rope_dim < ls.head_dim);
    // Gemma 3 / Gemma 4 local SWA layers use unscaled local RoPE (`freq_base_swa`); global RoPE scaling
    // (e.g. Gemma 3 8x linear scaling) applies exclusively to full-attention global layers.
    const bool apply_rope_scaling_layer = !((s.family == Family::Gemma3 || s.family == Family::Gemma4) && ls.is_sliding);
    ls.rope_scaling_kind = apply_rope_scaling_layer ? rope_scaling_kind : RopeScalingKind::None;
    ls.rope_freq_scale =
        (apply_rope_scaling_layer && rope_freq_scale > 0.0f && rope_freq_scale != 1.0f) ? (1.0f / rope_freq_scale) : 1.0f;
    ls.rope_llama3_factor = apply_rope_scaling_layer ? rope_scale_factor : 1.0f;
    ls.rope_llama3_low_freq = llama3_rope_low;
    ls.rope_llama3_high_freq = llama3_rope_high;
    ls.rope_llama3_orig_ctx = rope_orig_ctx;
    ls.rope_yarn_beta_fast = rope_yarn_beta_fast;
    ls.rope_yarn_beta_slow = rope_yarn_beta_slow;
    ls.rope_attn_factor = apply_rope_scaling_layer ? rope_attn_factor : 0.0f;
    ls.uses_rope_freqs = layer_uses_rope_freqs(s, ls);

    double default_scale = (s.family == Family::Gemma4) ? 1.0 : (1.0 / std::sqrt(static_cast<double>(ls.head_dim)));
    if ((s.family == Family::Gemma2 || s.family == Family::Gemma3) &&
        ls.head_dim == 128 && ls.n_head == 32 && (s.n_embd == 4608 || s.n_embd == 5376)) {
      default_scale = 1.0 / std::sqrt(static_cast<double>(s.n_embd) / static_cast<double>(ls.n_head));
    }
    if (const auto* qpas = find_arch_kv(mf, s.arch_str, "attention.query_pre_attn_scalar"); qpas && qpas->as_float() > 0.0) {
      default_scale = 1.0 / std::sqrt(qpas->as_float());
    }
    ls.attn_scale = static_cast<float>(kv_float_or(mf, s.arch_str, "attention.scale", default_scale, l));
    ls.attn_softcap = default_attn_softcap;
    ls.has_qkv_bias = (lt.bq != nullptr || lt.bqkv != nullptr);
    ls.has_o_bias = (lt.bo != nullptr);
    ls.has_ffn_bias = (lt.b_ffn_gate != nullptr || lt.b_ffn_up != nullptr || lt.b_ffn_gate_up != nullptr || lt.b_ffn_down != nullptr);
    ls.has_qk_norm = (lt.q_norm != nullptr && lt.k_norm != nullptr) || is_muse;
    ls.has_post_attn_norm = (lt.post_attn_norm != nullptr);
    ls.has_post_ffn_norm = (lt.post_ffn_norm != nullptr);
    ls.has_layer_scalar = (lt.layer_scalar != nullptr);

    uint64_t ab = (has_sep_qkv ? (lt.wq->nbytes + lt.wk->nbytes + (lt.wv ? lt.wv->nbytes : 0)) : lt.wqkv->nbytes) +
                  (lt.wgate ? lt.wgate->nbytes : 0) + lt.wo->nbytes;
    if (lt.bq) ab += lt.bq->nbytes;
    if (lt.bk) ab += lt.bk->nbytes;
    if (lt.bv) ab += lt.bv->nbytes;
    if (lt.bqkv) ab += lt.bqkv->nbytes;
    if (lt.bo) ab += lt.bo->nbytes;
    uint64_t fb = (has_sep_gu ? (lt.ffn_gate->nbytes + lt.ffn_up->nbytes)
                              : (has_fused_gu ? lt.ffn_gate_up->nbytes : lt.ffn_up->nbytes)) +
                  lt.ffn_down->nbytes;
    if (lt.b_ffn_gate) fb += lt.b_ffn_gate->nbytes;
    if (lt.b_ffn_up) fb += lt.b_ffn_up->nbytes;
    if (lt.b_ffn_gate_up) fb += lt.b_ffn_gate_up->nbytes;
    if (lt.b_ffn_down) fb += lt.b_ffn_down->nbytes;

    s.layer_attn_bytes[l] = ab;
    s.layer_ffn_bytes[l] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;

    s.bytes_norms += lt.attn_norm->nbytes + lt.ffn_norm->nbytes;
    if (lt.q_norm) s.bytes_norms += lt.q_norm->nbytes;
    else if (ls.has_qk_norm) s.bytes_norms += static_cast<uint64_t>(ls.head_dim) * sizeof(float);
    if (lt.k_norm) s.bytes_norms += lt.k_norm->nbytes;
    else if (ls.has_qk_norm) s.bytes_norms += static_cast<uint64_t>(ls.head_dim) * sizeof(float);
    if (lt.post_attn_norm) s.bytes_norms += lt.post_attn_norm->nbytes;
    if (lt.post_ffn_norm) s.bytes_norms += lt.post_ffn_norm->nbytes;
    if (lt.layer_scalar) s.bytes_norms += lt.layer_scalar->nbytes;
  }

  return bm;
}

DenseModelSpec make_preset_spec(std::string_view preset_name,
                                uint32_t attn_type,
                                uint32_t local_ffn_type,
                                uint32_t head_type,
                                uint32_t global_ffn_type) {
  DenseModelSpec s;
  s.attn_type = attn_type;
  s.ffn_type = local_ffn_type;
  const bool is_muse_preset = (preset_name == "muse-glimmer-30b" || preset_name == "muse-glimmer-1.5-30b");
  s.global_ffn_type = (global_ffn_type != 0) ? global_ffn_type : (is_muse_preset ? local_ffn_type : attn_type);
  s.head_type = head_type;
  s.embd_type = is_muse_preset ? local_ffn_type : head_type;

  if (is_muse_preset) {
    s.name = "meta-models/Muse-Glimmer-1.5-30B";
    s.arch_str = "muse_glimmer";
    s.family = Family::MuseGlimmer;
    s.act = ActKind::SwiGLU;
    s.n_layer = 52;
    s.n_embd = 6656;
    s.n_vocab = 202048;
    s.ctx_train = 1048576;
    s.rms_eps = 1e-5f;
    s.post_rms_eps = 1e-8f;
    s.has_embed_norm = true;
    s.embd_scale = 1.0f;
    s.output_multiplier = 0.19611613513818404f;
    s.final_logit_softcap = 20.0f;
    s.tied_lm_head = false;
    s.layers.resize(52);
    for (int l = 0; l < 52; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      const bool global = ((l % 4) == 3);
      ls.is_sliding = !global;
      ls.sliding_window = global ? 0 : 2048;
      ls.k_eq_v = false;
      ls.has_v_norm = false;
      ls.has_attn_gate = true;
      ls.n_head = 32;
      ls.n_head_kv = 2;
      ls.head_dim = 128;
      ls.rope_dim = global ? 0 : 128;  // NoPE on all 13 full-attention layers (3, 7, ..., 51)
      ls.rope_proportional = false;
      ls.rope_base = global ? 0.0f : 500000.0f;
      ls.attn_scale = 1.0f / std::sqrt(128.0f);
      ls.qk_scale_factor = 3.87f;
      ls.n_ff = 19968;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = global ? s.global_ffn_type : local_ffn_type;
      ls.has_qk_norm = true;
      ls.has_post_attn_norm = true;
      ls.has_post_ffn_norm = true;
      ls.has_layer_scalar = false;
    }
  } else if (preset_name == "gemma4-31b") {
    s.name = "google/gemma-4-31B-it";
    s.arch_str = "gemma4";
    s.family = Family::Gemma4;
    s.act = ActKind::GeGLU;
    s.n_layer = 60;
    s.n_embd = 5376;
    s.n_vocab = 262144;
    s.ctx_train = 262144;
    s.rms_eps = 1e-6f;
    s.embd_scale = std::sqrt(5376.0f);
    s.final_logit_softcap = 30.0f;
    s.tied_lm_head = true;
    s.layers.resize(60);
    for (int l = 0; l < 60; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      const bool global = (((l + 1) % 6) == 0);
      ls.is_sliding = !global;
      ls.sliding_window = global ? 0 : 1024;
      ls.k_eq_v = global;
      ls.has_v_norm = true;
      ls.n_head = 32;
      ls.n_head_kv = global ? 4 : 16;
      ls.head_dim = global ? 512 : 256;
      ls.rope_dim = global ? 128 : 256;
      ls.rope_proportional = global;
      ls.rope_base = global ? 1000000.0f : 10000.0f;
      ls.attn_scale = 1.0f;
      ls.n_ff = 21504;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = global ? s.global_ffn_type : local_ffn_type;
      ls.has_qk_norm = true;
      ls.has_post_attn_norm = true;
      ls.has_post_ffn_norm = true;
      ls.has_layer_scalar = true;
    }
  } else if (preset_name == "gemma4-12b") {
    s.name = "google/gemma-4-12B-it";
    s.arch_str = "gemma4";
    s.family = Family::Gemma4;
    s.act = ActKind::GeGLU;
    s.n_layer = 48;
    s.n_embd = 3840;
    s.n_vocab = 262144;
    s.ctx_train = 262144;
    s.rms_eps = 1e-6f;
    s.embd_scale = std::sqrt(3840.0f);
    s.final_logit_softcap = 30.0f;
    s.tied_lm_head = true;
    s.layers.resize(48);
    for (int l = 0; l < 48; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      const bool global = (((l + 1) % 6) == 0);
      ls.is_sliding = !global;
      ls.sliding_window = global ? 0 : 1024;
      ls.k_eq_v = global;
      ls.has_v_norm = true;
      ls.n_head = 16;
      ls.n_head_kv = global ? 1 : 8;
      ls.head_dim = global ? 512 : 256;
      ls.rope_dim = global ? 128 : 256;
      ls.rope_proportional = global;
      ls.rope_base = global ? 1000000.0f : 10000.0f;
      ls.attn_scale = 1.0f;
      ls.n_ff = 15360;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = global ? s.global_ffn_type : local_ffn_type;
      ls.has_qk_norm = true;
      ls.has_post_attn_norm = true;
      ls.has_post_ffn_norm = true;
      ls.has_layer_scalar = true;
    }
  } else if (preset_name == "gemma4-e2b") {
    s.name = "google/gemma-4-E2B-it";
    s.arch_str = "gemma4";
    s.family = Family::Gemma4;
    s.act = ActKind::GeGLU;
    s.n_layer = 35;
    s.n_embd = 2048;
    s.n_vocab = 262144;
    s.ctx_train = 131072;
    s.rms_eps = 1e-6f;
    s.embd_scale = std::sqrt(2048.0f);
    s.final_logit_softcap = 30.0f;
    s.tied_lm_head = true;
    s.ple_dim = 256;
    s.layers.resize(35);
    for (int l = 0; l < 35; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      const bool global = (((l + 1) % 5) == 0);
      ls.is_sliding = !global;
      ls.sliding_window = global ? 0 : 512;
      ls.k_eq_v = false;
      ls.has_v_norm = true;
      ls.n_head = 8;
      ls.n_head_kv = 2;
      ls.head_dim = 256;
      ls.rope_dim = global ? 64 : 256;
      ls.rope_proportional = global;
      ls.rope_base = global ? 1000000.0f : 10000.0f;
      ls.attn_scale = 1.0f;
      ls.n_ff = 8192;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = global ? s.global_ffn_type : local_ffn_type;
      ls.has_qk_norm = true;
      ls.has_post_attn_norm = true;
      ls.has_post_ffn_norm = true;
      ls.has_layer_scalar = true;
    }
  } else if (preset_name == "qwen3-32b") {
    s.name = "Qwen/Qwen3-32B-Dense";
    s.arch_str = "qwen3";
    s.family = Family::Qwen;
    s.act = ActKind::SwiGLU;
    s.n_layer = 64;
    s.n_embd = 5120;
    s.n_vocab = 151936;
    s.ctx_train = 131072;
    s.rms_eps = 1e-6f;
    s.tied_lm_head = false;
    s.layers.resize(64);
    for (int l = 0; l < 64; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      ls.n_head = 64;
      ls.n_head_kv = 8;
      ls.head_dim = 128;
      ls.rope_dim = 128;
      ls.rope_base = 1000000.0f;
      ls.attn_scale = 1.0f / std::sqrt(128.0f);
      ls.n_ff = 25600;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = local_ffn_type;
      ls.has_qk_norm = true;
    }
  } else if (preset_name == "llama3-70b") {
    s.name = "meta-llama/Llama-3.3-70B-Instruct";
    s.arch_str = "llama";
    s.family = Family::Llama;
    s.act = ActKind::SwiGLU;
    s.n_layer = 80;
    s.n_embd = 8192;
    s.n_vocab = 128256;
    s.ctx_train = 131072;
    s.rms_eps = 1e-5f;
    s.rope_neox = false;
    s.tied_lm_head = false;
    s.layers.resize(80);
    for (int l = 0; l < 80; ++l) {
      auto& ls = s.layers[l];
      ls.layer_idx = l;
      ls.n_head = 64;
      ls.n_head_kv = 8;
      ls.head_dim = 128;
      ls.rope_dim = 128;
      ls.rope_base = 500000.0f;
      ls.rope_llama3_factor = 8.0f;
      ls.rope_llama3_low_freq = 1.0f;
      ls.rope_llama3_high_freq = 4.0f;
      ls.rope_llama3_orig_ctx = 8192;
      ls.attn_scale = 1.0f / std::sqrt(128.0f);
      ls.n_ff = 28672;
      ls.layer_attn_type = attn_type;
      ls.layer_ffn_type = local_ffn_type;
    }
  } else {
    vx::fail("make_preset_spec: unknown preset '{}' (expected muse-glimmer-30b, gemma4-31b, gemma4-12b, gemma4-e2b, qwen3-32b, llama3-70b)", preset_name);
  }

  populate_spec_bytes(s);
  return s;
}

}  // namespace axd::model
