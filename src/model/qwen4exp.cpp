#include "model/qwen4exp.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <regex>
#include <set>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq2_file.h"

namespace vx::model {
namespace {

int require_int_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) fail("missing required model metadata key '{}'", key);
  if (!v->is_int()) fail("model metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

int optional_int_range(const gguf::ModelFiles& mf, const std::string& key, int dflt, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  if (!v->is_int()) fail("model metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

double optional_pos_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val <= 0.0)
    fail("model metadata key '{}'={} must be finite and > 0", key, val);
  return val;
}

std::vector<int> kv_ints_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return {};
  if (v->type == gguf::ValueType::ARRAY) {
    if (v->ints.size() != v->count)
      fail("model metadata key '{}' must be an integer array", key);
    std::vector<int> out;
    out.reserve(v->ints.size());
    for (int64_t x : v->ints) {
      if (x < lo || x > hi)
        fail("model metadata key '{}' contains element {} outside valid range [{}..{}]", key, x, lo, hi);
      out.push_back(static_cast<int>(x));
    }
    return out;
  }
  if (v->is_int()) {
    const int64_t x = v->as_int();
    if (x < lo || x > hi)
      fail("model metadata key '{}'={} is out of valid range [{}..{}]", key, x, lo, hi);
    return {static_cast<int>(x)};
  }
  fail("model metadata key '{}' must be an integer array or integer scalar", key);
}

// Per-layer roles every layer has, and the ones only GDN or only QSA layers have.
// Supports both legacy split GGUF tensors (hc_*_down + hc_*_inject, attn_qkv + attn_gate, ssm_beta + ssm_alpha)
// and merged Qwen4 GGUF tensors (hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha).
const std::set<std::string> kCommon = {
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    "ffn_gate_inp", "ffn_gate_inp_shexp", "hc_attn_up", "hc_attn_norm", "hc_ffn_up", "hc_ffn_norm"};
const std::set<std::string> kCommonOptional = {
    "hc_attn_down", "hc_attn_inject", "hc_attn_down_inject",
    "hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"};
const std::set<std::string> kGdn = {"ssm_a", "ssm_conv1d", "ssm_dt.bias", "ssm_norm", "ssm_out"};
const std::set<std::string> kGdnOptional = {
    "attn_qkv", "attn_gate", "attn_qkv_gate", "ssm_beta", "ssm_alpha", "ssm_beta_alpha"};
const std::set<std::string> kQsa = {"attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
                                    "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm"};
const std::set<std::string> kPle = {"ple_conv1d", "ple_key", "ple_value", "ple_norm_conv", "ple_norm_key", "ple_norm_query"};
const std::set<std::string> kGlobal = {"token_embd", "per_layer_token_embd", "output", "output_hc_down",
                                       "output_hc_up", "output_hc_norm"};

std::string dense_group(const std::string& role, int layer) {
  if (layer < 0) return role == "output" || role.rfind("output_hc", 0) == 0 ? "output" : "other";
  if (role.find("shexp") != std::string::npos) return "shared_expert";
  if (role == "ffn_gate_inp") return "router";
  if (role.rfind("hc_", 0) == 0) return "hc";
  if (role.rfind("indexer.", 0) == 0) return "indexer";
  if (role.rfind("ple_", 0) == 0) return "ple_proj";
  if (kGdn.count(role) || kGdnOptional.count(role)) return "gdn";
  if (kQsa.count(role)) return "attention";
  return "other";
}

ModelBinding bind_qwen4exp_fitq2(const gguf::ModelFiles& mf) {
  const auto* f2 = mf.fitq2();
  if (!f2) fail("bind_qwen4exp_fitq2: model is not FITQ 2.0");
  ModelBinding mb;
  HParams& hp = mb.hp;
  hp.arch = "qwen4exp";
  hp.arch_kind = ArchKind::Qwen4Exp;

  nlohmann::json root = nlohmann::json::object();
  const std::filesystem::path cfg_path = f2->folder() / "config.json";
  {
    std::ifstream cf(cfg_path, std::ios::binary);
    if (!cf) fail("qwen4exp fitq2: missing required config.json in '{}'", f2->folder().string());
    try {
      root = nlohmann::json::parse(cf);
    } catch (const std::exception& e) {
      fail("qwen4exp fitq2: failed to parse config.json: {}", e.what());
    }
  }
  const nlohmann::json& tc = (root.contains("text_config") && root["text_config"].is_object())
                                 ? root["text_config"]
                                 : root;
  auto jint = [&](const char* k, int dflt) -> int {
    if (tc.contains(k) && tc[k].is_number_integer()) return tc[k].get<int>();
    if (root.contains(k) && root[k].is_number_integer()) return root[k].get<int>();
    return dflt;
  };
  auto jdbl = [&](const char* k, double dflt) -> double {
    if (tc.contains(k) && tc[k].is_number()) return tc[k].get<double>();
    if (root.contains(k) && root[k].is_number()) return root[k].get<double>();
    return dflt;
  };

  hp.n_layer = jint("num_hidden_layers", 40);
  hp.n_layer_nextn = jint("mtp_num_hidden_layers", 0);
  hp.n_layer_all = hp.n_layer + hp.n_layer_nextn;
  hp.n_moe_layer = hp.n_layer;
  hp.n_dense_ffn_layer = 0;
  hp.n_mixer_only_layer = 0;
  hp.n_embd = jint("hidden_size", 2560);
  hp.n_vocab = jint("vocab_size", 248320);
  hp.ctx_train = jint("max_position_embeddings", 262144);
  hp.n_head = jint("num_attention_heads", 24);
  hp.n_head_kv = jint("num_key_value_heads", 2);
  hp.key_length = jint("head_dim", 256);
  hp.value_length = hp.key_length;
  hp.n_expert = jint("num_experts", 256);
  hp.n_expert_used = jint("num_experts_per_tok", 8);
  hp.expert_ff = jint("moe_intermediate_size", 512);
  hp.shared_ff = jint("shared_expert_intermediate_size", hp.expert_ff);
  hp.ssm_conv_kernel = jint("linear_conv_kernel_dim", 4);
  hp.ssm_state = jint("linear_key_head_dim", 128);
  hp.ssm_group = jint("linear_num_key_heads", 16);
  hp.ssm_dt_rank = jint("linear_num_value_heads", 48);
  const int v_hd = jint("linear_value_head_dim", 128);
  hp.ssm_inner = hp.ssm_dt_rank * v_hd;
  hp.full_attention_interval = jint("full_attention_interval", 4);
  hp.hc_count = jint("hc_count", 4);
  hp.hc_low_rank = jint("hc_low_rank", jint("hyper_connection_low_rank", 128));
  hp.indexer_heads = jint("index_n_heads", jint("indexer_n_heads", 4));
  hp.indexer_key_length = jint("index_head_dim", jint("indexer_head_dim", 128));
  hp.indexer_top_k = jint("index_topk", jint("token_budget", 2048));
  hp.rms_eps = jdbl("rms_norm_eps", 1e-6);
  hp.rope_base = jdbl("rope_theta", 1e7);
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) hp.rope_base = rp["rope_theta"].get<double>();
    if (rp.contains("mrope_section") && rp["mrope_section"].is_array() && rp["mrope_section"].size() >= 3) {
      hp.mrope_section = {rp["mrope_section"][0].get<int>(), rp["mrope_section"][1].get<int>(),
                          rp["mrope_section"][2].get<int>()};
    }
  }
  if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
    for (const auto& el : tc["ple_layer_ids"]) {
      if (el.is_number_integer()) {
        const int lid = el.get<int>() - 1;  // HF ple_layer_ids are 1-based -> 0-based
        if (lid >= 0 && lid < hp.n_layer) hp.ple_layers.push_back(lid);
      }
    }
  }
  hp.ple_ngram = jint("ngram_size", hp.ple_layers.empty() ? 0 : 3);
  hp.ple_heads_per_ngram = jint("heads_per_ngram", hp.ple_layers.empty() ? 0 : 8);
  hp.ple_dim = jint("ple_dim", jint("ngram_embedding_dim", hp.ple_layers.empty() ? 0 : 160));
  if (tc.contains("eos_token_id")) {
    if (tc["eos_token_id"].is_number_integer()) hp.ple_eos_token_id = tc["eos_token_id"].get<int64_t>();
    else if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].empty() && tc["eos_token_id"][0].is_number_integer())
      hp.ple_eos_token_id = tc["eos_token_id"][0].get<int64_t>();
  }

  // Layer kinds from layer_types or tensor inspection.
  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  hp.compress_ratios.assign(static_cast<size_t>(hp.n_layer), 0);
  const int default_cr = jint("indexer_compress_ratio", 4);
  if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
      static_cast<int>(tc["layer_types"].size()) >= hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const std::string lt = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      const bool is_qsa = (lt == "indexed_attention" || lt == "full_attention" ||
                           lt == "qwen_sparse_attention" || lt == "deepseek_sparse_attention");
      mb.kinds[static_cast<size_t>(l)] = is_qsa ? LayerKind::QSA : LayerKind::GDN;
      hp.compress_ratios[static_cast<size_t>(l)] = is_qsa ? default_cr : 0;
    }
  } else {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_qsa = (hp.full_attention_interval > 0) && (((l + 1) % hp.full_attention_interval) == 0);
      mb.kinds[static_cast<size_t>(l)] = is_qsa ? LayerKind::QSA : LayerKind::GDN;
      hp.compress_ratios[static_cast<size_t>(l)] = is_qsa ? default_cr : 0;
    }
  }

  // Infer hc_low_rank / ple_dim from actual FITQ 2.0 tensors if present.
  for (const auto& rec : f2->records()) {
    if (rec.name.find("attn_hyper_connection.input_mix_weight_down") != std::string::npos && rec.shape.size() >= 2) {
      hp.hc_low_rank = static_cast<int>(rec.shape[0]);
    }
    if (rec.name.find("ple.ple_embedding.ngram_embedding.shard_0") != std::string::npos && rec.shape.size() >= 2) {
      hp.ple_dim = static_cast<int>(rec.shape[1]);
    }
    if (rec.name.find("self_attn.q_proj") != std::string::npos && rec.layer >= 0 && rec.layer < hp.n_layer) {
      mb.kinds[static_cast<size_t>(rec.layer)] = LayerKind::QSA;
      if (hp.compress_ratios[static_cast<size_t>(rec.layer)] == 0) {
        hp.compress_ratios[static_cast<size_t>(rec.layer)] = default_cr;
      }
    }
  }

  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);

  static const std::regex re_layer(R"((?:model\.language_model\.)?layers\.(\d+)\.(.+))");
  for (const auto* ti : mf.tensors()) {
    const auto* rec = f2->find(ti->name);
    if (!rec) continue;
    BoundTensor bt;
    bt.info = ti;
    bt.layer = rec->layer;
    const std::string& nm = rec->name;
    std::smatch m;
    if (rec->kind == fitq2::StorageKind::Signs) {
      bt.role = nm;
      bt.category = Category::Dense;
    } else if (nm.rfind("mtp.", 0) == 0 || nm.rfind("language_model.mtp.", 0) == 0) {
      mb.has_mtp = true;
      mb.has_embedded_mtp = true;
      bt.role = nm;
      bt.category = Category::Mtp;
    } else if (nm.rfind("model.visual.", 0) == 0 || nm.rfind("vision_tower.", 0) == 0) {
      bt.role = nm;
      bt.category = Category::Ignored;
    } else if (nm.find(".ple_embedding.ngram_embedding.shard_") != std::string::npos) {
      bt.role = "per_layer_token_embd";
      bt.category = Category::PleTable;
    } else if (nm == "model.language_model.embed_tokens.weight" || nm == "embed_tokens.weight") {
      bt.role = "token_embd";
      bt.category = Category::TokenEmbd;
    } else if (std::regex_match(nm, m, re_layer)) {
      bt.layer = std::stoi(m[1].str());
      const std::string sub = m[2].str();
      bt.role = sub;
      if (sub.rfind("mlp.experts.", 0) == 0) {
        bt.category = Category::RoutedExpert;
      } else {
        bt.category = Category::Dense;
      }
    } else {
      bt.role = nm;
      bt.category = Category::Dense;
    }

    const uint64_t n = ti->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
        std::string rtag = "other";
        if (nm.find(".gate_up") != std::string::npos) rtag = "gate_up";
        else if (nm.find(".gate_proj") != std::string::npos) rtag = "gate";
        else if (nm.find(".up_proj") != std::string::npos) rtag = "up";
        else if (nm.find(".down") != std::string::npos) rtag = "down";
        std::string tname = (rec->kind == fitq2::StorageKind::Packed)
                                ? std::string(fitq2::fitq2_code_name(rec->code))
                                : std::string(fitq2::storage_kind_name(rec->kind));
        b.routed_by_role_type[rtag][tname] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default: {
        b.dense += n;
        std::string grp = "other";
        if (nm == "lm_head.weight" || nm.find("hyper_connection_mixer") != std::string::npos) grp = "output";
        else if (nm.find("shared_expert") != std::string::npos) grp = "shared_expert";
        else if (nm.find("mlp.gate.") != std::string::npos) grp = "router";
        else if (nm.find("hyper_connection") != std::string::npos) grp = "hc";
        else if (nm.find("indexer") != std::string::npos) grp = "indexer";
        else if (nm.find("ple.") != std::string::npos) grp = "ple_proj";
        else if (nm.find("linear_attn") != std::string::npos) grp = "gdn";
        else if (nm.find("self_attn") != std::string::npos) grp = "attention";
        b.dense_by_group[grp] += n;
        break;
      }
    }
    mb.tensors.push_back(std::move(bt));
  }

  if (hp.n_expert > 0 && hp.n_layer > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * hp.n_layer);
    const auto [mn, mx] = std::minmax_element(b.routed_expert_per_layer.begin(), b.routed_expert_per_layer.end());
    b.expert_bytes_min = *mn / static_cast<uint64_t>(hp.n_expert);
    b.expert_bytes_max = *mx / static_cast<uint64_t>(hp.n_expert);
  }
  return mb;
}

}  // namespace

const char* layer_kind_name(LayerKind k) { return k == LayerKind::GDN ? "GDN" : "QSA"; }

const char* layer_kind_name(LayerKind k, ArchKind arch) {
  if (arch == ArchKind::Mistral5) return k == LayerKind::GDN ? "GDP" : "DSA";
  if (arch == ArchKind::Gemma4) return k == LayerKind::GDN ? "SWA" : "Global";
  if (arch == ArchKind::HyV4Flash) return k == LayerKind::GDN ? "SWA" : "DSA";
  return layer_kind_name(k);
}

const char* ffn_kind_name(FfnKind k) {
  switch (k) {
    case FfnKind::MoE: return "MoE";
    case FfnKind::DenseReLU2: return "Dense";
    case FfnKind::None: return "None";
  }
  return "None";
}

ModelBinding bind_model(const gguf::ModelFiles& mf) {
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("no general.architecture in the model files");
  const std::string& a = arch->as_string();
  if (a == "qwen4exp") return bind_qwen4exp(mf);
  if (a == "mistral5" || a == "nemochonk") return bind_mistral5(mf);
  if (a == "gemma4" || a == "gemma4_text") return bind_gemma4(mf);
  if (a == "hy_v4_flash") return bind_hy4(mf);
  fail("unsupported model architecture '{}' (supported MoE: qwen4exp, mistral5, nemochonk, gemma4, hy_v4_flash, deepseek_v41; for Dense GGUF models use `vx dense run` or `vx dense serve`)", a);
}

const char* category_name(Category c) {
  switch (c) {
    case Category::RoutedExpert: return "routed_expert";
    case Category::PleTable: return "ple_table";
    case Category::TokenEmbd: return "token_embd";
    case Category::Mtp: return "mtp";
    case Category::Ignored: return "ignored";
    default: return "dense";
  }
}

ModelBinding bind_qwen4exp(const gguf::ModelFiles& mf) {
  if (mf.is_fitq2()) return bind_qwen4exp_fitq2(mf);
  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("no general.architecture in the model files");
  hp.arch = arch->as_string();
  if (hp.arch != "qwen4exp") fail("architecture {} is not Qwen3.8-Flash-Next / Qwen4 (qwen4exp)", hp.arch);
  hp.arch_kind = ArchKind::Qwen4Exp;
  const std::string a = hp.arch + ".";
  hp.n_layer_all = require_int_range(mf, a + "block_count", 1, 256);
  hp.n_layer_nextn = optional_int_range(mf, a + "nextn_predict_layers", 0, 0, 16);
  if (hp.n_layer_nextn >= hp.n_layer_all)
    fail("model metadata key '{}nextn_predict_layers'={} must be < '{}block_count'={}",
         a, hp.n_layer_nextn, a, hp.n_layer_all);
  hp.n_layer = hp.n_layer_all - hp.n_layer_nextn;
  hp.n_moe_layer = hp.n_layer;
  hp.n_dense_ffn_layer = 0;
  hp.n_mixer_only_layer = 0;
  hp.n_embd = require_int_range(mf, a + "embedding_length", 1, 65536);
  hp.ctx_train = optional_int_range(mf, a + "context_length", 8192, 1, 16777216);
  (void)optional_int_range(mf, a + "feed_forward_length", 0, 1, 262144);
  hp.n_head = require_int_range(mf, a + "attention.head_count", 1, 512);
  hp.n_head_kv = require_int_range(mf, a + "attention.head_count_kv", 1, 512);
  if ((hp.n_head % hp.n_head_kv) != 0)
    fail("model metadata key '{}attention.head_count'={} must be divisible by '{}attention.head_count_kv'={}",
         a, hp.n_head, a, hp.n_head_kv);
  hp.key_length = require_int_range(mf, a + "attention.key_length", 4, 4096);
  if ((hp.key_length % 2) != 0)
    fail("model metadata key '{}attention.key_length'={} must be even", a, hp.key_length);
  hp.value_length = require_int_range(mf, a + "attention.value_length", 1, 4096);
  const int rope_dims = optional_int_range(mf, a + "rope.dimension_count", hp.key_length / 4, 2, hp.key_length);
  if (rope_dims < 2 || (rope_dims % 2) != 0)
    fail("resolved rotary dimension {} (from '{}rope.dimension_count' / '{}attention.key_length') must be an even integer >= 2",
         rope_dims, a, a);
  hp.n_expert = require_int_range(mf, a + "expert_count", 1, 512);
  hp.n_expert_used = require_int_range(mf, a + "expert_used_count", 1, 16);
  if (hp.n_expert_used > hp.n_expert)
    fail("model metadata key '{}expert_used_count'={} exceeds '{}expert_count'={}",
         a, hp.n_expert_used, a, hp.n_expert);
  hp.expert_ff = require_int_range(mf, a + "expert_feed_forward_length", 1, 65536);
  hp.shared_ff = require_int_range(mf, a + "expert_shared_feed_forward_length", 1, 65536);
  hp.ssm_conv_kernel = require_int_range(mf, a + "ssm.conv_kernel", 1, 64);
  hp.ssm_state = require_int_range(mf, a + "ssm.state_size", 1, 4096);
  hp.ssm_group = require_int_range(mf, a + "ssm.group_count", 1, 512);
  hp.ssm_dt_rank = require_int_range(mf, a + "ssm.time_step_rank", 1, 512);
  if ((hp.ssm_dt_rank % hp.ssm_group) != 0)
    fail("model metadata key '{}ssm.time_step_rank'={} must be divisible by '{}ssm.group_count'={}",
         a, hp.ssm_dt_rank, a, hp.ssm_group);
  hp.ssm_inner = require_int_range(mf, a + "ssm.inner_size", 1, 65536);
  if ((hp.ssm_inner % hp.ssm_dt_rank) != 0)
    fail("model metadata key '{}ssm.inner_size'={} must be divisible by '{}ssm.time_step_rank'={}",
         a, hp.ssm_inner, a, hp.ssm_dt_rank);
  hp.full_attention_interval = optional_int_range(mf, a + "full_attention_interval", 4, 1, 256);
  hp.hc_count = require_int_range(mf, a + "hyper_connection.count", 1, 16);
  hp.hc_low_rank = require_int_range(mf, a + "hyper_connection.low_rank", 1, 16384);
  hp.indexer_heads = require_int_range(mf, a + "attention.indexer.head_count", 1, 512);
  hp.indexer_key_length = require_int_range(mf, a + "attention.indexer.key_length", 1, 4096);
  hp.indexer_top_k = require_int_range(mf, a + "attention.indexer.top_k", 1, 262144);
  hp.compress_ratios = kv_ints_range(mf, a + "attention.compress_ratios", 0, 64);
  if (!hp.compress_ratios.empty() && static_cast<int>(hp.compress_ratios.size()) != hp.n_layer &&
      static_cast<int>(hp.compress_ratios.size()) != hp.n_layer_all)
    fail("model metadata key '{}attention.compress_ratios' has {} entries, expected {} or {}",
         a, hp.compress_ratios.size(), hp.n_layer, hp.n_layer_all);
  int body_ix_ratio = 0;
  const int body_cr_n = std::min(hp.n_layer, static_cast<int>(hp.compress_ratios.size()));
  for (int i = 0; i < static_cast<int>(hp.compress_ratios.size()); ++i) {
    const int r = hp.compress_ratios[static_cast<size_t>(i)];
    if (r > 0) {
      if ((64 % r) != 0 || (hp.indexer_top_k % r) != 0)
        fail("model metadata key '{}attention.compress_ratios' entry {} must divide KV page size 64 and '{}attention.indexer.top_k'={}",
             a, r, a, hp.indexer_top_k);
      if (i < body_cr_n) {
        if (body_ix_ratio > 0 && r != body_ix_ratio)
          fail("model metadata key '{}attention.compress_ratios' has mixed body ratios ({} vs {}), unsupported",
               a, body_ix_ratio, r);
        body_ix_ratio = r;
      }
    }
  }
  if (static_cast<int>(hp.compress_ratios.size()) > hp.n_layer)
    hp.compress_ratios.resize(static_cast<size_t>(hp.n_layer));
  const int eff_ix_ratio = body_ix_ratio > 0 ? body_ix_ratio : 4;
  if ((hp.indexer_top_k % eff_ix_ratio) != 0)
    fail("model metadata key '{}attention.indexer.top_k'={} must be divisible by indexer compress ratio {}",
         a, hp.indexer_top_k, eff_ix_ratio);
  hp.ple_layers = kv_ints_range(mf, a + "ple.layers", 0, hp.n_layer - 1);
  if (!hp.ple_layers.empty()) {
    hp.ple_ngram = require_int_range(mf, a + "ple.ngram_size", 2, 16);
    hp.ple_heads_per_ngram = require_int_range(mf, a + "ple.heads_per_ngram", 1, 64);
    hp.ple_dim = require_int_range(mf, a + "embedding_length_per_layer_input", 1, 16384);
    (void)optional_int_range(mf, a + "ple.conv_kernel", 4, 1, 64);
    if (const auto* v = mf.kv(a + "ple.eos_token_id")) hp.ple_eos_token_id = v->as_int();
    if (const auto* v = mf.kv(a + "ple.image_token_id")) hp.ple_image_token_id = v->as_int();
  } else {
    hp.ple_ngram = optional_int_range(mf, a + "ple.ngram_size", 0, 0, 16);
    hp.ple_heads_per_ngram = optional_int_range(mf, a + "ple.heads_per_ngram", 0, 0, 64);
    hp.ple_dim = optional_int_range(mf, a + "embedding_length_per_layer_input", 0, 0, 16384);
  }
  hp.rms_eps = optional_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-6);
  hp.rope_base = optional_pos_float(mf, a + "rope.freq_base", 1e7);
  {
    const int half = rope_dims / 2;
    hp.mrope_section = {half / 3 + (half % 3 > 0 ? 1 : 0),
                        half / 3 + (half % 3 > 1 ? 1 : 0),
                        half / 3};
    const auto* ms = mf.kv(a + "rope.dimension_sections");
    if (!ms) ms = mf.kv(a + "rope.mrope_section");
    if (ms && ms->ints.size() >= 3) {
      const int s0 = static_cast<int>(ms->ints[0]);
      const int s1 = static_cast<int>(ms->ints[1]);
      const int s2 = static_cast<int>(ms->ints[2]);
      if (s0 > 0 && s1 > 0 && s2 > 0 && s0 + s1 + s2 == half) {
        hp.mrope_section = {s0, s1, s2};
      }
    }
  }
  if (const auto* tok = mf.kv("tokenizer.ggml.tokens")) {
    if (tok->type != gguf::ValueType::ARRAY || tok->count < 1 || tok->count > 4194304)
      fail("model metadata key 'tokenizer.ggml.tokens' count={} is out of valid range [1..4194304]", tok->count);
    hp.n_vocab = static_cast<int>(tok->count);
  } else if (mf.kv(a + "vocab_size")) {
    hp.n_vocab = require_int_range(mf, a + "vocab_size", 1, 4194304);
  } else {
    const auto* te = mf.tensor("token_embd.weight");
    if (!te) te = mf.tensor("token_embd");
    if (te && te->shape.size() >= 2 && te->shape[1] >= 1 && te->shape[1] <= 4194304) {
      hp.n_vocab = static_cast<int>(te->shape[1]);
    } else {
      fail("missing required vocabulary metadata ('tokenizer.ggml.tokens' or '{}vocab_size')", a);
    }
  }

  // Bind every tensor to a role.
  static const std::regex blk(R"(blk\.(\d+)\.(.+))");
  std::vector<std::set<std::string>> roles(hp.n_layer);
  for (const auto* t : mf.tensors()) {
    BoundTensor bt;
    bt.info = t;
    std::string name = t->name;
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) name.resize(name.size() - 7);
    std::smatch m;
    if (std::regex_match(name, m, blk)) {
      const std::string lstr = m[1].str();
      if (lstr.size() > 6) fail("invalid layer index in tensor name '{}'", t->name);
      bt.layer = std::stoi(lstr);
      bt.role = m[2].str();
      if (bt.layer >= hp.n_layer) {
        mb.has_mtp = true;  // blocks past body n_layer are the embedded MTP (nextn) head
        if (bt.layer == hp.n_layer && bt.role == "nextn.eh_proj") mb.has_embedded_mtp = true;
        bt.role = "mtp." + bt.role;
        bt.category = Category::Mtp;
      } else {
        roles[bt.layer].insert(bt.role);
        if (!kCommon.count(bt.role) && !kCommonOptional.count(bt.role) && !kGdn.count(bt.role) &&
            !kGdnOptional.count(bt.role) && !kQsa.count(bt.role) && !kPle.count(bt.role))
          mb.unknown.push_back(t->name);
      }
    } else {
      bt.role = name;
      if (!kGlobal.count(name)) {
        if (name.find("mtp") != std::string::npos || name.find("nextn") != std::string::npos) {
          mb.has_mtp = true;
          bt.category = Category::Mtp;
        } else if (name.rfind("v.", 0) == 0 || name.rfind("mm.", 0) == 0 || name.rfind("vision.", 0) == 0) {
          bt.category = Category::Ignored;
        } else {
          mb.unknown.push_back(t->name);
        }
      }
    }
    if (bt.category != Category::Mtp && bt.category != Category::Ignored) {
      if (bt.role == "ffn_gate_exps" || bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") bt.category = Category::RoutedExpert;
      else if (bt.role == "per_layer_token_embd") bt.category = Category::PleTable;
      else if (bt.role == "token_embd") bt.category = Category::TokenEmbd;
    }
    mb.tensors.push_back(bt);
  }

  // Layer kinds from the tensors present; cross-checked with the metadata.
  mb.kinds.resize(hp.n_layer, LayerKind::GDN);
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  const std::set<int> ple(hp.ple_layers.begin(), hp.ple_layers.end());
  const bool has_nonzero_cr = std::any_of(hp.compress_ratios.begin(), hp.compress_ratios.end(),
                                          [](int r) { return r != 0; });
  for (int l = 0; l < hp.n_layer; ++l) {
    const bool qsa = roles[l].count("attn_q") > 0;
    const bool gdn = roles[l].count("attn_qkv") > 0 || roles[l].count("attn_qkv_gate") > 0;
    if (qsa == gdn) mb.notes.push_back(std::format("layer {}: cannot tell GDN from QSA from its tensors", l));
    mb.kinds[l] = qsa ? LayerKind::QSA : LayerKind::GDN;
    if (has_nonzero_cr && l < static_cast<int>(hp.compress_ratios.size())) {
      const bool meta_qsa = hp.compress_ratios[l] != 0;
      if (meta_qsa != qsa) mb.notes.push_back(std::format("layer {}: metadata says {}, tensors say {}", l, meta_qsa ? "QSA" : "GDN", qsa ? "QSA" : "GDN"));
    }
    auto expect = [&](const std::set<std::string>& want) {
      for (const auto& r : want)
        if (!roles[l].count(r)) mb.missing.push_back(std::format("blk.{}.{}", l, r));
    };
    auto expect_merged_or_split = [&](const char* merged, const char* a_role, const char* b_role) {
      if (roles[l].count(merged)) return;
      if (!roles[l].count(a_role)) mb.missing.push_back(std::format("blk.{}.{}", l, a_role));
      if (!roles[l].count(b_role)) mb.missing.push_back(std::format("blk.{}.{}", l, b_role));
    };
    expect(kCommon);
    expect_merged_or_split("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject");
    expect_merged_or_split("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject");
    if (qsa) {
      expect(kQsa);
    } else {
      expect(kGdn);
      expect_merged_or_split("attn_qkv_gate", "attn_qkv", "attn_gate");
      expect_merged_or_split("ssm_beta_alpha", "ssm_beta", "ssm_alpha");
    }
    if (ple.count(l)) expect(kPle);
  }
  for (const auto& g : kGlobal) {
    if (g == "per_layer_token_embd" && hp.ple_layers.empty()) continue;
    if (!mf.tensor(g + ".weight") && !mf.tensor(g)) mb.missing.push_back(g);
  }

  // Cross-layer shape sanity checks so corrupt/truncated GGUFs fail cleanly at bind time instead of reading OOB in CUDA.
  uint64_t expected_hc_attn_lr = 0;
  uint64_t expected_hc_ffn_lr = 0;
  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.category == Category::Ignored || bt.category == Category::Mtp || bt.layer < 0) continue;
    const auto& sh = bt.info->shape;
    if (bt.role == "ffn_gate_exps" || bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") {
      if (sh.size() != 3 || static_cast<int>(sh[2]) != hp.n_expert) {
        fail("model: tensor '{}' has invalid routed expert shape (expected 3D with n_expert={})",
             bt.info->name, hp.n_expert);
      }
      const int exp_in = (bt.role == "ffn_down_exps") ? hp.expert_ff : hp.n_embd;
      const int exp_out = (bt.role == "ffn_down_exps") ? hp.n_embd : hp.expert_ff;
      if (static_cast<int>(sh[0]) != exp_in || static_cast<int>(sh[1]) != exp_out) {
        fail("model: tensor '{}' shape [{}x{}x{}] mismatches hyperparameters [{}x{}x{}]",
             bt.info->name, sh[0], sh[1], sh[2], exp_in, exp_out, hp.n_expert);
      }
    } else if (bt.role == "hc_attn_down" || bt.role == "hc_ffn_down") {
      if (sh.size() < 2 || static_cast<int>(sh[0]) != hp.n_embd * hp.hc_count || sh[1] == 0) {
        fail("model: tensor '{}' shape mismatches n_embd={} / hc_count={}",
             bt.info->name, hp.n_embd, hp.hc_count);
      }
      uint64_t& exp_lr = (bt.role == "hc_attn_down") ? expected_hc_attn_lr : expected_hc_ffn_lr;
      if (exp_lr == 0) exp_lr = sh[1];
      else if (sh[1] != exp_lr) {
        fail("model: tensor '{}' low-rank dim {} mismatches earlier layer ({})", bt.info->name, sh[1], exp_lr);
      }
    }
  }

  // Byte summary.
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(hp.n_layer, 0);
  for (const auto& bt : mb.tensors) {
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[bt.layer] += n;
        const std::string role = bt.role == "ffn_gate_exps" ? "gate" : bt.role == "ffn_up_exps" ? "up" : "down";
        b.routed_by_role_type[role][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[dense_group(bt.role, bt.layer)] += n;
    }
  }
  if (hp.n_expert > 0 && hp.n_layer > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * hp.n_layer);
    const auto [mn, mx] = std::minmax_element(b.routed_expert_per_layer.begin(), b.routed_expert_per_layer.end());
    b.expert_bytes_min = *mn / hp.n_expert;
    b.expert_bytes_max = *mx / hp.n_expert;
  }
  return mb;
}

}  // namespace vx::model
