// SPDX-License-Identifier: MIT
#include "model/qwen4exp.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <regex>
#include <set>
#include <string>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "platform/platform.h"

namespace vx::model {
namespace {

int hy4_opt_int(const gguf::ModelFiles& mf, const std::string& key, int dflt, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  if (!v->is_int()) fail("hy4: metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi) fail("hy4: metadata key '{}'={} outside [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

double hy4_opt_pos_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val <= 0.0) fail("hy4: metadata key '{}'={} must be finite > 0", key, val);
  return val;
}

std::vector<int> hy4_kv_ints(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return {};
  if (v->type == gguf::ValueType::ARRAY) {
    if (v->ints.size() != v->count) fail("hy4: metadata key '{}' must be an integer array", key);
    std::vector<int> out;
    out.reserve(v->ints.size());
    for (int64_t x : v->ints) {
      if (x < lo || x > hi) fail("hy4: metadata key '{}' element {} outside [{}..{}]", key, x, lo, hi);
      out.push_back(static_cast<int>(x));
    }
    return out;
  }
  if (v->is_int()) {
    const int64_t x = v->as_int();
    if (x < lo || x > hi) fail("hy4: metadata key '{}'={} outside [{}..{}]", key, x, lo, hi);
    return {static_cast<int>(x)};
  }
  fail("hy4: metadata key '{}' must be an integer array or scalar", key);
}

const std::set<std::string> kHy4Global = {
    "token_embd", "per_layer_token_embd", "output", "output_norm",
    "output_hc_fn", "output_hc_base", "output_hc_scale",
};

const std::set<std::string> kHy4CommonAttn = {
    "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
    "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
    "attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm",
    "attn_q_a", "attn_q_a_norm", "attn_q_b",
    "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b", "attn_v_b",
    "attn_gate", "attn_output", "attn_sinks",
};

const std::set<std::string> kHy4Indexer = {
    "indexer.attn_q_b", "indexer.attn_k", "indexer.k_norm", "indexer.proj",
    "indexer_compressor_value", "indexer_compressor_gate", "indexer_compressor_ape", "indexer_compressor_norm",
};

const std::set<std::string> kHy4Engram = {
    "engram_lookup_norm", "engram_kv", "engram_kv_b",
    "engram_gate", "engram_pre_gamma", "engram_hc_scale",
};

const std::set<std::string> kHy4DenseMlp = {
    "ffn_gate", "ffn_up", "ffn_down",
};

const std::set<std::string> kHy4LatentMoe = {
    "ffn_gate_inp", "exp_probs_b.bias", "exp_probs_b",
    "ffn_routed_down", "ffn_routed_up",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
};

std::string hy4_dense_group(const std::string& role, int layer) {
  if (layer < 0) return (role == "output" || role == "output_norm" || role.rfind("output_hc", 0) == 0) ? "output" : "other";
  if (role.rfind("hc_", 0) == 0) return "hc";
  if (role.rfind("engram_", 0) == 0) return "ple_proj";
  if (role.rfind("indexer", 0) == 0) return "indexer";
  if (role.rfind("attn_", 0) == 0 || role == "post_attention_norm") return "attention";
  if (role == "ffn_gate_inp" || role == "exp_probs_b.bias" || role == "exp_probs_b") return "router";
  if (role.find("shexp") != std::string::npos) return "shared_expert";
  if (role == "ffn_gate" || role == "ffn_up" || role == "ffn_down" ||
      role == "ffn_routed_down" || role == "ffn_routed_up" ||
      role == "ffn_norm" || role == "post_ffw_norm") {
    return "dense_ffn";
  }
  return "other";
}

// Default DSA layer schedule for Hy4.1-flash (12 DSA layers out of 42):
// L in {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}.
bool default_hy4_is_dsa(int l) {
  return (l == 0) || ((l - 1) % 4 == 0);
}

ModelBinding bind_hy4_fitq(const gguf::ModelFiles& mf) {
  using json = nlohmann::json;
  const fitq::FitqFile* ff = mf.fitq();
  if (!ff) fail("hy4: internal error: bind_hy4_fitq called without FitqFile");

  ModelBinding mb;
  HParams& hp = mb.hp;
  hp.arch = "hy_v4_flash";
  hp.arch_kind = ArchKind::HyV4Flash;

  json root_cfg = json::object();
  {
    const auto cfg_p = ff->folder() / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_p, ec)) {
      ff->verify_used_source_file("config.json");
      std::ifstream in(cfg_p, std::ios::binary);
      if (!in) fail("hy4 fitq: cannot open config.json");
      root_cfg = json::parse(in);
    } else if (!ff->meta_model_json().empty()) {
      const json mm = json::parse(ff->meta_model_json());
      root_cfg = (mm.contains("config") && mm["config"].is_object()) ? mm["config"] : mm;
    } else {
      fail("hy4 fitq: missing config.json beside '{}'", platform::path_to_utf8(ff->path()));
    }
  }
  const json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                       ? root_cfg["text_config"]
                       : root_cfg;

  hp.n_layer = tc.value("num_hidden_layers", 42);
  hp.n_layer_all = hp.n_layer;
  hp.n_embd = tc.value("hidden_size", 3072);
  hp.n_vocab = tc.value("vocab_size", 120832);
  hp.active_vocab = hp.n_vocab;
  hp.ctx_train = tc.value("max_position_embeddings", 262144);
  hp.hc_count = tc.value("hc_mult", tc.value("hc_expansion_rate", 4));
  hp.hc_low_rank = 0;

  hp.q_lora_rank = tc.value("q_lora_rank", 1024);
  hp.kv_lora_rank = tc.value("kv_lora_rank", 512);
  hp.qk_nope_head_dim = tc.value("qk_nope_head_dim", 192);
  hp.qk_rope_head_dim = tc.value("qk_rope_head_dim", 64);
  hp.key_length = tc.value("qk_head_dim", hp.qk_nope_head_dim + hp.qk_rope_head_dim);  // 256
  hp.value_length = tc.value("v_head_dim", 256);
  hp.n_head = tc.value("num_attention_heads", 32);
  hp.n_head_kv = 1;  // MLA single latent KV cache per layer (576 = 512 + 64)
  hp.n_head_swa = tc.value("swa_num_attention_heads", 64);
  hp.sliding_window = tc.value("sliding_window", 512);
  hp.key_length_swa = hp.key_length;
  hp.value_length_swa = hp.value_length;
  hp.rope_dim_global = hp.qk_rope_head_dim;
  hp.rope_dim_swa = hp.qk_rope_head_dim;
  hp.rms_eps = tc.value("rms_norm_eps", 1e-5);
  hp.norm_eps = hp.rms_eps;
  hp.rope_base = tc.value("rope_theta", 10000000.0);
  hp.rope_base_swa = tc.value("swa_rope_theta", 10000.0);
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("deepseek_sparse_attention") && rp["deepseek_sparse_attention"].is_object()) {
      hp.rope_base = rp["deepseek_sparse_attention"].value("rope_theta", hp.rope_base);
    }
    if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
      hp.rope_base_swa = rp["sliding_attention"].value("rope_theta", hp.rope_base_swa);
    }
  }

  hp.indexer_heads = tc.value("compressed_indexer_num_attention_heads", tc.value("index_n_heads", 16));
  hp.indexer_key_length = tc.value("compressed_indexer_head_dim", tc.value("index_head_dim", 128));
  hp.indexer_compress_ratio = tc.value("compressed_indexer_compress_ratio", tc.value("index_compress_stride", 4));
  hp.indexer_top_k = tc.value("compressed_indexer_candidate_topk", tc.value("index_topk", 2048));
  hp.indexer_group_topk = hp.indexer_top_k / std::max(1, hp.indexer_compress_ratio);

  hp.dense_ff = tc.value("intermediate_size", 13824);
  hp.n_expert = tc.value("n_routed_experts", tc.value("num_experts", 512));
  hp.n_expert_used = tc.value("num_experts_per_tok", tc.value("moe_topk", 16));
  hp.moe_latent_dim = tc.value("routed_expert_hidden_size", tc.value("moe_latent_size", 1536));
  hp.expert_ff = tc.value("moe_intermediate_size", 1536);
  hp.shared_ff = tc.value("shared_intermediate_size", hp.expert_ff);
  hp.routed_scale = tc.value("routed_scaling_factor", 3.998);
  hp.expert_weights_norm = tc.value("norm_topk_prob", true);
  hp.swiglu_limit = tc.value("swiglu_limit", 10.0);

  if (tc.contains("engram_layer_ids") && tc["engram_layer_ids"].is_array()) {
    // HF config engram_layer_ids is 1-based [2, 12, 22, 32] -> 0-based [1, 11, 21, 31]
    for (const auto& v : tc["engram_layer_ids"]) {
      const int l = v.get<int>() - 1;
      if (l >= 0 && l < hp.n_layer) hp.ple_layers.push_back(l);
    }
  } else if (tc.contains("engram_layers") && tc["engram_layers"].is_array()) {
    for (const auto& v : tc["engram_layers"]) {
      const int l = v.get<int>();
      if (l >= 0 && l < hp.n_layer) hp.ple_layers.push_back(l);
    }
  } else {
    hp.ple_layers = {1, 11, 21, 31};
  }
  hp.ple_ngram = tc.value("engram_max_ngram_size", 3);
  hp.ple_heads_per_ngram = tc.value("engram_n_head_per_ngram", 8);
  hp.ple_dim = tc.value("engram_n_embed_per_ngram", 768) / std::max(1, hp.ple_heads_per_ngram);
  hp.ple_eos_token_id = tc.value("pad_token_id", 120002);
  hp.ple_image_token_id = tc.value("image_token_id", 120120);

  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  hp.layer_is_swa.assign(static_cast<size_t>(hp.n_layer), uint8_t{1});
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  hp.ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.exp_ff_lengths.assign(static_cast<size_t>(hp.n_layer), hp.expert_ff);

  if (tc.contains("swa_pattern") && tc["swa_pattern"].is_array() &&
      static_cast<int>(tc["swa_pattern"].size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_swa = tc["swa_pattern"][static_cast<size_t>(l)].get<bool>();
      mb.kinds[static_cast<size_t>(l)] = is_swa ? LayerKind::GDN : LayerKind::QSA;
      hp.layer_is_swa[static_cast<size_t>(l)] = is_swa ? uint8_t{1} : uint8_t{0};
    }
  } else if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
      static_cast<int>(tc["layer_types"].size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const std::string lt = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      const bool is_dsa = (lt != "sliding_attention");
      mb.kinds[static_cast<size_t>(l)] = is_dsa ? LayerKind::QSA : LayerKind::GDN;
      hp.layer_is_swa[static_cast<size_t>(l)] = is_dsa ? uint8_t{0} : uint8_t{1};
    }
  } else {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool is_dsa = default_hy4_is_dsa(l);
      mb.kinds[static_cast<size_t>(l)] = is_dsa ? LayerKind::QSA : LayerKind::GDN;
      hp.layer_is_swa[static_cast<size_t>(l)] = is_dsa ? uint8_t{0} : uint8_t{1};
    }
  }
  const int first_moe_layer = tc.value("first_k_dense_replace", 1);
  hp.n_dense_ffn_layer = 0;
  hp.n_moe_layer = 0;
  for (int l = 0; l < hp.n_layer; ++l) {
    if (l < first_moe_layer) {
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::DenseReLU2;
      hp.ff_lengths[static_cast<size_t>(l)] = hp.dense_ff;
      hp.exp_ff_lengths[static_cast<size_t>(l)] = 0;
      ++hp.n_dense_ffn_layer;
    } else {
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::MoE;
      ++hp.n_moe_layer;
    }
  }

  static const std::regex hf_layer(R"((?:model\.language_model\.|model\.)?layers\.(\d+)\.(.+))");
  for (const auto* t : mf.tensors()) {
    BoundTensor bt;
    bt.info = t;
    std::string nm = t->name;
    if (nm.size() > 7 && nm.compare(nm.size() - 7, 7, ".weight") == 0) nm.resize(nm.size() - 7);
    std::smatch m;
    if (std::regex_match(nm, m, hf_layer)) {
      bt.layer = std::stoi(m[1].str());
      bt.role = m[2].str();
      if (bt.role.find("mlp.experts.") != std::string::npos) {
        bt.category = Category::RoutedExpert;
      } else if (bt.role.find("engram_embeddings") != std::string::npos ||
                 bt.role.find("multi_head_embedding") != std::string::npos) {
        bt.category = Category::PleTable;
      } else {
        bt.category = Category::Dense;
      }
    } else {
      bt.role = nm;
      if (nm.find("embed_tokens") != std::string::npos || nm == "token_embd") {
        bt.category = Category::TokenEmbd;
      } else if (nm.find("vision") != std::string::npos || nm.find("visual") != std::string::npos ||
                 nm.rfind("v.", 0) == 0 || nm.rfind("mm.", 0) == 0) {
        bt.category = Category::Ignored;
      } else if (nm.find("engram") != std::string::npos && nm.find("embedding") != std::string::npos) {
        bt.category = Category::PleTable;
      } else {
        bt.category = Category::Dense;
      }
    }
    mb.tensors.push_back(std::move(bt));
  }

  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  for (const auto& bt : mb.tensors) {
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
        std::string r = "other";
        if (bt.role.find("gate") != std::string::npos) r = "gate";
        else if (bt.role.find("up") != std::string::npos) r = "up";
        else if (bt.role.find("down") != std::string::npos) r = "down";
        b.routed_by_role_type[r][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[hy4_dense_group(bt.role, bt.layer)] += n;
        break;
    }
  }
  if (hp.n_expert > 0 && hp.n_moe_layer > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) /
                         (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_moe_layer));
    uint64_t mn = std::numeric_limits<uint64_t>::max(), mx = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (mb.ffn_kinds[static_cast<size_t>(l)] != FfnKind::MoE) continue;
      const uint64_t per_e = b.routed_expert_per_layer[static_cast<size_t>(l)] / static_cast<uint64_t>(hp.n_expert);
      mn = std::min(mn, per_e);
      mx = std::max(mx, per_e);
    }
    if (mn != std::numeric_limits<uint64_t>::max()) {
      b.expert_bytes_min = mn;
      b.expert_bytes_max = mx;
    }
  }
  return mb;
}

}  // namespace

ModelBinding bind_hy4(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) return bind_hy4_fitq(mf);

  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("hy4: missing general.architecture in model files");
  hp.arch = arch->as_string();
  if (hp.arch != "hy_v4_flash") fail("hy4: architecture '{}' is not hy_v4_flash", hp.arch);
  hp.arch_kind = ArchKind::HyV4Flash;

  const std::string a = "hy_v4_flash.";
  hp.n_layer = hy4_opt_int(mf, a + "block_count", 42, 1, 256);
  hp.n_layer_all = hp.n_layer;
  hp.n_layer_nextn = 0;
  hp.n_embd = hy4_opt_int(mf, a + "embedding_length", 3072, 64, 65536);
  hp.ctx_train = hy4_opt_int(mf, a + "context_length", 262144, 1, 16777216);

  if (const auto* tok = mf.kv("tokenizer.ggml.tokens"); tok && tok->type == gguf::ValueType::ARRAY && tok->count > 0) {
    hp.n_vocab = static_cast<int>(tok->count);
  } else if (mf.kv(a + "vocab_size")) {
    hp.n_vocab = hy4_opt_int(mf, a + "vocab_size", 120832, 1, 4194304);
  } else if (const auto* te = mf.tensor("token_embd.weight"); te && te->shape.size() >= 2) {
    hp.n_vocab = static_cast<int>(te->shape[1]);
  } else {
    hp.n_vocab = 120832;
  }
  hp.active_vocab = hp.n_vocab;

  hp.hc_count = hy4_opt_int(mf, a + "hyper_connection.count", 4, 1, 16);
  hp.hc_low_rank = 0;

  // Hybrid Gated-MLA geometry (12 DSA + 30 SWA-512)
  hp.q_lora_rank = hy4_opt_int(mf, a + "attention.q_lora_rank", 1024, 16, 16384);
  hp.kv_lora_rank = hy4_opt_int(mf, a + "attention.kv_lora_rank", 512, 16, 16384);
  hp.qk_rope_head_dim = hy4_opt_int(mf, a + "rope.dimension_count", 64, 2, 1024);
  hp.key_length = hy4_opt_int(mf, a + "attention.key_length_mla", 256, 4, 4096);
  hp.qk_nope_head_dim = std::max(1, hp.key_length - hp.qk_rope_head_dim);  // 192
  hp.value_length = hy4_opt_int(mf, a + "attention.value_length_mla", 256, 4, 4096);
  hp.n_head_kv = 1;  // compressed MLA K_cache (576 = kv_lora + qk_rope)
  hp.sliding_window = hy4_opt_int(mf, a + "attention.sliding_window", 512, 1, 1048576);
  hp.key_length_swa = hp.key_length;
  hp.value_length_swa = hp.value_length;
  hp.rope_dim_global = hp.qk_rope_head_dim;
  hp.rope_dim_swa = hp.qk_rope_head_dim;
  hp.rms_eps = hy4_opt_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-5);
  hp.norm_eps = hp.rms_eps;
  hp.rope_base = hy4_opt_pos_float(mf, a + "rope.freq_base", 10000000.0);
  hp.rope_base_swa = hy4_opt_pos_float(mf, a + "rope.freq_base_swa", 10000.0);

  // Per-layer head counts & SWA/DSA schedule
  std::vector<int> head_counts = hy4_kv_ints(mf, a + "attention.head_count", 1, 512);
  std::vector<int> swa_pattern = hy4_kv_ints(mf, a + "attention.sliding_window_pattern", 0, 1);
  if (static_cast<int>(swa_pattern.size()) == hp.n_layer) {
    hp.layer_is_swa.resize(static_cast<size_t>(hp.n_layer));
    for (int l = 0; l < hp.n_layer; ++l) {
      hp.layer_is_swa[static_cast<size_t>(l)] = swa_pattern[static_cast<size_t>(l)] ? uint8_t{1} : uint8_t{0};
    }
  } else {
    hp.layer_is_swa.resize(static_cast<size_t>(hp.n_layer));
    for (int l = 0; l < hp.n_layer; ++l) {
      hp.layer_is_swa[static_cast<size_t>(l)] = default_hy4_is_dsa(l) ? uint8_t{0} : uint8_t{1};
    }
  }
  hp.n_head = 32;
  hp.n_head_swa = 64;
  if (static_cast<int>(head_counts.size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      if (hp.layer_is_swa[static_cast<size_t>(l)]) hp.n_head_swa = head_counts[static_cast<size_t>(l)];
      else hp.n_head = head_counts[static_cast<size_t>(l)];
    }
  } else if (head_counts.size() == 1) {
    hp.n_head = head_counts[0];
  }

  // Compressed DSA indexer
  hp.indexer_heads = hy4_opt_int(mf, a + "attention.indexer.head_count", 16, 1, 512);
  hp.indexer_key_length = hy4_opt_int(mf, a + "attention.indexer.key_length", 128, 4, 2048);
  hp.indexer_compress_ratio = hy4_opt_int(mf, a + "attention.indexer.kpool", 4, 1, 64);
  hp.indexer_top_k = hy4_opt_int(mf, a + "attention.indexer.top_k", 2048, 1, 262144);
  hp.indexer_group_topk = hp.indexer_top_k / std::max(1, hp.indexer_compress_ratio);

  // MLP & LatentMoE
  hp.dense_ff = hy4_opt_int(mf, a + "feed_forward_length", 13824, 1, 262144);
  const int leading_dense = hy4_opt_int(mf, a + "leading_dense_block_count", 1, 0, hp.n_layer);
  hp.n_expert = hy4_opt_int(mf, a + "expert_count", 512, 1, 4096);
  hp.n_expert_used = hy4_opt_int(mf, a + "expert_used_count", 16, 1, 64);
  hp.moe_latent_dim = hy4_opt_int(mf, a + "expert_latent_length", 1536, 1, 65536);
  hp.expert_ff = hy4_opt_int(mf, a + "expert_feed_forward_length", 1536, 1, 65536);
  hp.shared_ff = hy4_opt_int(mf, a + "expert_shared_feed_forward_length", hp.expert_ff, 1, 65536);
  hp.routed_scale = hy4_opt_pos_float(mf, a + "expert_weights_scale", 3.998);
  hp.expert_weights_norm = hy4_opt_int(mf, a + "expert_weights_norm", 1, 0, 1) != 0;
  hp.swiglu_limit = 10.0;
  if (const auto* sc = mf.kv(a + "swiglu_clamp_exp")) {
    if (sc->type == gguf::ValueType::ARRAY && !sc->floats.empty() && sc->floats[0] > 0.0) {
      hp.swiglu_limit = sc->floats[0];
    } else if (sc->type == gguf::ValueType::F32 || sc->type == gguf::ValueType::F64) {
      if (sc->as_float() > 0.0) hp.swiglu_limit = sc->as_float();
    }
  }

  // Engram (0-VRAM PLE)
  hp.ple_layers = hy4_kv_ints(mf, a + "ple.layers", 0, hp.n_layer - 1);
  if (hp.ple_layers.empty()) hp.ple_layers = {1, 11, 21, 31};
  hp.ple_ngram = hy4_opt_int(mf, a + "ple.ngram_size", 3, 2, 16);
  hp.ple_heads_per_ngram = hy4_opt_int(mf, a + "ple.heads_per_ngram", 8, 1, 64);
  hp.ple_dim = hy4_opt_int(mf, a + "embedding_length_per_layer_input", 96, 1, 16384);
  hp.ple_eos_token_id = hy4_opt_int(mf, a + "engram.pad_token_id", 120002, 0, hp.n_vocab - 1);
  hp.ple_image_token_id = hy4_opt_int(mf, a + "ple.image_token_id", 120120, 0, hp.n_vocab - 1);
  if (const auto* ef = mf.kv(a + "engram.file"); ef && ef->type == gguf::ValueType::STRING) {
    hp.engram_file = ef->s;
  }
  if (const auto* df = mf.kv(a + "dfly.file"); df && df->type == gguf::ValueType::STRING) {
    hp.dfly_file = df->s;
  }

  // Bind all tensors
  static const std::regex blk(R"(blk\.(\d+)\.(.+))");
  std::vector<std::set<std::string>> roles(static_cast<size_t>(hp.n_layer));
  for (const auto* t : mf.tensors()) {
    BoundTensor bt;
    bt.info = t;
    std::string name = t->name;
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) name.resize(name.size() - 7);
    std::smatch m;
    if (std::regex_match(name, m, blk)) {
      const std::string lstr = m[1].str();
      if (lstr.size() > 6) fail("hy4: invalid layer index in tensor '{}'", t->name);
      bt.layer = std::stoi(lstr);
      bt.role = m[2].str();
      if (bt.layer < 0 || bt.layer >= hp.n_layer) {
        bt.category = Category::Mtp;
        mb.has_mtp = true;
      } else {
        roles[static_cast<size_t>(bt.layer)].insert(bt.role);
        if (!kHy4CommonAttn.count(bt.role) && !kHy4Indexer.count(bt.role) &&
            !kHy4Engram.count(bt.role) && !kHy4DenseMlp.count(bt.role) && !kHy4LatentMoe.count(bt.role)) {
          mb.unknown.push_back(t->name);
        }
      }
    } else {
      bt.role = name;
      if (!kHy4Global.count(name)) {
        if (name.rfind("v.", 0) == 0 || name.rfind("mm.", 0) == 0 || name.rfind("vision.", 0) == 0) {
          bt.category = Category::Ignored;
        } else if (name.find("dfly") != std::string::npos || name.find("mtp") != std::string::npos) {
          bt.category = Category::Mtp;
          mb.has_mtp = true;
        } else {
          mb.unknown.push_back(t->name);
        }
      }
    }
    if (bt.category != Category::Mtp && bt.category != Category::Ignored) {
      if (bt.role == "ffn_gate_exps" || bt.role == "ffn_up_exps" || bt.role == "ffn_down_exps") {
        bt.category = Category::RoutedExpert;
      } else if (bt.role == "per_layer_token_embd") {
        bt.category = Category::PleTable;
      } else if (bt.role == "token_embd") {
        bt.category = Category::TokenEmbd;
      } else {
        bt.category = Category::Dense;
      }
    }
    mb.tensors.push_back(std::move(bt));
  }

  // Classify layers from metadata + tensors and verify completeness
  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  hp.ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  hp.exp_ff_lengths.assign(static_cast<size_t>(hp.n_layer), 0);
  const std::set<int> engram_set(hp.ple_layers.begin(), hp.ple_layers.end());
  hp.n_dense_ffn_layer = 0;
  hp.n_moe_layer = 0;
  hp.n_mixer_only_layer = 0;

  for (int l = 0; l < hp.n_layer; ++l) {
    const auto& rl = roles[static_cast<size_t>(l)];
    const bool has_idx = rl.count("indexer.attn_q_b") > 0;
    const bool is_dsa = has_idx || (hp.layer_is_swa[static_cast<size_t>(l)] == 0);
    hp.layer_is_swa[static_cast<size_t>(l)] = is_dsa ? uint8_t{0} : uint8_t{1};
    mb.kinds[static_cast<size_t>(l)] = is_dsa ? LayerKind::QSA : LayerKind::GDN;

    const bool is_dense_mlp = (l < leading_dense) || (rl.count("ffn_gate") > 0 && rl.count("ffn_gate_exps") == 0);
    if (is_dense_mlp) {
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::DenseReLU2;
      hp.ff_lengths[static_cast<size_t>(l)] = hp.dense_ff;
      ++hp.n_dense_ffn_layer;
    } else {
      mb.ffn_kinds[static_cast<size_t>(l)] = FfnKind::MoE;
      hp.exp_ff_lengths[static_cast<size_t>(l)] = hp.expert_ff;
      ++hp.n_moe_layer;
    }

    auto expect = [&](const std::set<std::string>& want) {
      for (const auto& r : want) {
        if (r == "exp_probs_b.bias" || r == "exp_probs_b") continue;
        if (!rl.count(r)) mb.missing.push_back(std::format("blk.{}.{}", l, r));
      }
    };
    expect(kHy4CommonAttn);
    if (is_dsa) expect(kHy4Indexer);
    if (engram_set.count(l)) expect(kHy4Engram);
    if (is_dense_mlp) {
      expect(kHy4DenseMlp);
    } else {
      expect(kHy4LatentMoe);
      if (!rl.count("exp_probs_b.bias") && !rl.count("exp_probs_b")) {
        mb.missing.push_back(std::format("blk.{}.exp_probs_b.bias", l));
      }
    }
  }
  for (const auto& g : {"token_embd", "output", "output_norm", "output_hc_fn", "output_hc_base", "output_hc_scale"}) {
    if (!mf.tensor(std::string(g) + ".weight") && !mf.tensor(g)) mb.missing.push_back(g);
  }

  // Validate routed expert 3D tensor shapes and uniform quantization type across gate/up/down.
  uint32_t uniform_exp_type = UINT32_MAX;
  std::string uniform_exp_ref;
  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.category != Category::RoutedExpert) continue;
    const auto& sh = bt.info->shape;
    if (sh.size() != 3 || static_cast<int>(sh[2]) != hp.n_expert) {
      fail("hy4: routed expert '{}' invalid shape (expected 3D with n_expert={})", bt.info->name, hp.n_expert);
    }
    const int exp_in = (bt.role == "ffn_down_exps") ? hp.expert_ff : hp.moe_latent_dim;
    const int exp_out = (bt.role == "ffn_down_exps") ? hp.moe_latent_dim : hp.expert_ff;
    if (static_cast<int>(sh[0]) != exp_in || static_cast<int>(sh[1]) != exp_out) {
      fail("hy4: routed expert '{}' shape [{}x{}x{}] mismatches [{}x{}x{}]",
           bt.info->name, sh[0], sh[1], sh[2], exp_in, exp_out, hp.n_expert);
    }
    if (uniform_exp_type == UINT32_MAX) {
      uniform_exp_type = bt.info->type;
      uniform_exp_ref = bt.info->name;
    } else if (bt.info->type != uniform_exp_type) {
      fail("hy4: mixed routed expert types are not supported ('{}' is {} vs '{}' {})",
           bt.info->name, ggml_type_name(bt.info->type), uniform_exp_ref, ggml_type_name(uniform_exp_type));
    }
  }

  // Byte summary
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  for (const auto& bt : mb.tensors) {
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
        const std::string role = (bt.role == "ffn_gate_exps") ? "gate" : (bt.role == "ffn_up_exps") ? "up" : "down";
        b.routed_by_role_type[role][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::PleTable: b.ple_table += n; break;
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::Mtp: b.mtp += n; break;
      case Category::Ignored: break;
      default:
        b.dense += n;
        b.dense_by_group[hy4_dense_group(bt.role, bt.layer)] += n;
        break;
    }
  }
  if (hp.n_expert > 0 && hp.n_moe_layer > 0) {
    b.expert_bytes_avg = static_cast<double>(b.routed_expert) /
                         (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_moe_layer));
    uint64_t mn = std::numeric_limits<uint64_t>::max(), mx = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (mb.ffn_kinds[static_cast<size_t>(l)] != FfnKind::MoE) continue;
      const uint64_t per_e = b.routed_expert_per_layer[static_cast<size_t>(l)] / static_cast<uint64_t>(hp.n_expert);
      mn = std::min(mn, per_e);
      mx = std::max(mx, per_e);
    }
    if (mn != std::numeric_limits<uint64_t>::max()) {
      b.expert_bytes_min = mn;
      b.expert_bytes_max = mx;
    }
  }
  return mb;
}

}  // namespace vx::model
