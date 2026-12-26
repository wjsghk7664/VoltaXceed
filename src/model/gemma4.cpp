#include "model/qwen4exp.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <regex>
#include <set>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "fitq/fitq_file.h"
#include "platform/platform.h"

namespace vx::model {
namespace {

int require_int_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) fail("gemma4: missing required metadata key '{}'", key);
  if (!v->is_int()) fail("gemma4: metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("gemma4: metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

int optional_int_range(const gguf::ModelFiles& mf, const std::string& key, int dflt, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  if (!v->is_int()) fail("gemma4: metadata key '{}' must be an integer scalar", key);
  const int64_t val = v->as_int();
  if (val < lo || val > hi)
    fail("gemma4: metadata key '{}'={} is out of valid range [{}..{}]", key, val, lo, hi);
  return static_cast<int>(val);
}

double optional_pos_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val <= 0.0)
    fail("gemma4: metadata key '{}'={} must be finite and > 0", key, val);
  return val;
}

double optional_nonneg_float(const gguf::ModelFiles& mf, const std::string& key, double dflt) {
  const auto* v = mf.kv(key);
  if (!v) return dflt;
  const double val = v->as_float();
  if (!std::isfinite(val) || val < 0.0)
    fail("gemma4: metadata key '{}'={} must be finite and >= 0", key, val);
  return val;
}

std::vector<int> kv_ints_range(const gguf::ModelFiles& mf, const std::string& key, int64_t lo, int64_t hi) {
  const auto* v = mf.kv(key);
  if (!v) return {};
  if (v->type == gguf::ValueType::ARRAY) {
    if (v->ints.size() != v->count)
      fail("gemma4: metadata key '{}' must be an integer/bool array", key);
    std::vector<int> out;
    out.reserve(v->ints.size());
    for (int64_t x : v->ints) {
      if (x < lo || x > hi)
        fail("gemma4: metadata key '{}' contains {} outside [{}..{}]", key, x, lo, hi);
      out.push_back(static_cast<int>(x));
    }
    return out;
  }
  if (v->is_int()) {
    const int64_t x = v->as_int();
    if (x < lo || x > hi)
      fail("gemma4: metadata key '{}'={} outside [{}..{}]", key, x, lo, hi);
    return {static_cast<int>(x)};
  }
  fail("gemma4: metadata key '{}' must be an integer array or scalar", key);
}

std::string gemma4_dense_group(const std::string& role, int layer) {
  if (layer < 0) {
    if (role == "output" || role == "output_norm" || role == "token_embd") return "output";
    return "other";
  }
  if (role == "ffn_gate_inp" || role == "ffn_gate_inp.scale" || role == "ffn_down_exps.scale") return "router";
  if (role == "ffn_norm" || role == "ffn_gate" || role == "ffn_up" || role == "ffn_down" ||
      role == "post_ffw_norm" || role == "post_ffw_norm_1" || role == "post_ffw_norm_2" ||
      role == "pre_ffw_norm_2" || role == "layer_output_scale") {
    return "shared_expert";
  }
  if (role.rfind("attn_", 0) == 0 || role == "post_attention_norm" || role == "rope_freqs") return "attention";
  return "other";
}

ModelBinding bind_gemma4_fitq(const gguf::ModelFiles& mf) {
  using json = nlohmann::json;
  const fitq::FitqFile* ff = mf.fitq();
  if (!ff) fail("gemma4: internal error: bind_gemma4_fitq called without FitqFile");

  ModelBinding mb;
  HParams& hp = mb.hp;
  hp.arch = "gemma4";
  hp.arch_kind = ArchKind::Gemma4;

  json root_cfg = json::object();
  {
    const auto cfg_p = ff->folder() / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_p, ec)) {
      ff->verify_used_source_file("config.json");
      std::ifstream in(cfg_p, std::ios::binary);
      if (!in) fail("gemma4 fitq: cannot open config.json");
      root_cfg = json::parse(in);
    } else if (!ff->meta_model_json().empty()) {
      const json mm = json::parse(ff->meta_model_json());
      root_cfg = (mm.contains("config") && mm["config"].is_object()) ? mm["config"] : mm;
    } else {
      fail("gemma4 fitq: missing config.json beside '{}'", platform::path_to_utf8(ff->path()));
    }
  }
  const json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                       ? root_cfg["text_config"]
                       : root_cfg;
  const bool enable_moe = tc.value("enable_moe_block", false) || tc.value("num_experts", 0) > 0;
  if (!enable_moe) {
    fail("gemma4 fitq: dense Gemma 4 models (num_experts=0) are not MoE; use CUDAXceed Dense (`vx dense run` / `vx dense serve`) for E2B/E4B/31B");
  }
  const int ple_dim = tc.value("hidden_size_per_layer_input", 0);
  if (ple_dim != 0) {
    fail("gemma4 fitq: per-layer-input dense Gemma 4 (hidden_size_per_layer_input={}) is not supported in MoE engine", ple_dim);
  }
  hp.n_layer = tc.value("num_hidden_layers", 30);
  hp.n_layer_all = hp.n_layer;
  hp.n_moe_layer = hp.n_layer;
  hp.n_embd = tc.value("hidden_size", 2816);
  hp.n_vocab = tc.value("vocab_size", 262144);
  hp.active_vocab = hp.n_vocab;
  hp.ctx_train = tc.value("max_position_embeddings", 262144);
  hp.n_head = tc.value("num_attention_heads", 16);
  const int n_kv_swa = tc.value("num_key_value_heads", 8);
  const int n_kv_global = tc.value("num_global_key_value_heads", 2);
  hp.n_head_kv = n_kv_global;
  hp.key_length_swa = tc.value("head_dim", 256);
  hp.value_length_swa = hp.key_length_swa;
  hp.key_length = tc.value("global_head_dim", 512);
  hp.value_length = hp.key_length;
  hp.sliding_window = tc.value("sliding_window", 1024);
  hp.rms_eps = tc.value("rms_norm_eps", 1e-6);
  hp.norm_eps = hp.rms_eps;
  hp.final_logit_softcap = tc.value("final_logit_softcapping", 30.0);
  hp.attention_k_eq_v = tc.value("attention_k_eq_v", true);
  hp.tied_embeddings = tc.value("tie_word_embeddings", true);
  hp.shared_ff = tc.value("intermediate_size", 2112);
  hp.n_expert = tc.value("num_experts", 128);
  hp.n_expert_used = tc.value("top_k_experts", 8);
  hp.expert_ff = tc.value("moe_intermediate_size", 704);
  hp.rope_base = 1000000.0;
  hp.rope_base_swa = 10000.0;
  hp.rope_dim_swa = hp.key_length_swa;
  double partial_rot = 0.25;
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
      hp.rope_base = rp["full_attention"].value("rope_theta", 1000000.0);
      partial_rot = rp["full_attention"].value("partial_rotary_factor", 0.25);
    }
    if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
      hp.rope_base_swa = rp["sliding_attention"].value("rope_theta", 10000.0);
    }
  }
  hp.rope_dim_global = std::max(2, static_cast<int>(std::llround(partial_rot * hp.key_length)));
  if (hp.rope_dim_global % 2 != 0) hp.rope_dim_global -= 1;

  hp.layer_is_swa.assign(static_cast<size_t>(hp.n_layer), 1);
  hp.head_count_kv_arr.assign(static_cast<size_t>(hp.n_layer), n_kv_swa);
  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);  // GDN = SWA, QSA = Global
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
      static_cast<int>(tc["layer_types"].size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const std::string lt = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      const bool swa = (lt == "sliding_attention");
      hp.layer_is_swa[static_cast<size_t>(l)] = swa ? 1 : 0;
      hp.head_count_kv_arr[static_cast<size_t>(l)] = swa ? n_kv_swa : n_kv_global;
      mb.kinds[static_cast<size_t>(l)] = swa ? LayerKind::GDN : LayerKind::QSA;
    }
  } else {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool swa = (((l + 1) % 6) != 0);
      hp.layer_is_swa[static_cast<size_t>(l)] = swa ? 1 : 0;
      hp.head_count_kv_arr[static_cast<size_t>(l)] = swa ? n_kv_swa : n_kv_global;
      mb.kinds[static_cast<size_t>(l)] = swa ? LayerKind::GDN : LayerKind::QSA;
    }
  }

  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  const std::regex layer_re(R"(^(?:model\.language_model\.|model\.)layers\.(\d+)\.(.+)$)");
  for (const auto* ti : mf.tensors()) {
    BoundTensor bt;
    bt.info = ti;
    bt.layer = -1;
    bt.role = ti->name;
    const std::string& nm = ti->name;
    if (nm.rfind("model.vision_tower.", 0) == 0 || nm.rfind("vision_tower.", 0) == 0 ||
        nm.rfind("model.embed_vision.", 0) == 0 || nm.rfind("model.audio_tower.", 0) == 0 ||
        nm.rfind("model.embed_audio.", 0) == 0 || nm.rfind("multi_modal_projector.", 0) == 0) {
      bt.category = Category::Ignored;
      mb.tensors.push_back(std::move(bt));
      continue;
    }
    std::smatch sm;
    if (std::regex_match(nm, sm, layer_re)) {
      bt.layer = std::stoi(sm[1].str());
      const std::string sub = sm[2].str();
      if (sub.find("experts.") != std::string::npos &&
          (sub.find("gate_up_proj") != std::string::npos || sub.find("gate_proj") != std::string::npos ||
           sub.find("up_proj") != std::string::npos || sub.find("down_proj") != std::string::npos)) {
        bt.category = Category::RoutedExpert;
        bt.role = (sub.find("down_proj") != std::string::npos) ? "ffn_down_exps" : "ffn_gate_up_exps";
      } else {
        bt.category = Category::Dense;
        bt.role = sub;
      }
    } else if (nm.find("embed_tokens") != std::string::npos) {
      bt.category = hp.tied_embeddings ? Category::Dense : Category::TokenEmbd;
      bt.role = "token_embd";
    } else if (nm == "lm_head.weight" || nm == "lm_head") {
      bt.category = Category::Dense;
      bt.role = "output";
      hp.tied_embeddings = false;
    } else {
      bt.category = Category::Dense;
    }
    const uint64_t n = ti->nbytes;
    b.total += n;
    if (bt.category == Category::RoutedExpert) {
      b.routed_expert += n;
      if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
      const std::string rk = (bt.role == "ffn_down_exps") ? "down" : "gate_up";
      b.routed_by_role_type[rk][std::string(ggml_type_name(ti->type))] += n;
    } else if (bt.category == Category::TokenEmbd) {
      b.token_embd += n;
    } else if (bt.category != Category::Ignored) {
      b.dense += n;
      b.dense_by_group[gemma4_dense_group(bt.role, bt.layer)] += n;
    }
    mb.tensors.push_back(std::move(bt));
  }
  if (hp.n_expert > 0 && hp.n_layer > 0) {
    b.expert_bytes_avg =
        static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_layer));
    const auto [mn, mx] = std::minmax_element(b.routed_expert_per_layer.begin(), b.routed_expert_per_layer.end());
    b.expert_bytes_min = *mn / static_cast<uint64_t>(hp.n_expert);
    b.expert_bytes_max = *mx / static_cast<uint64_t>(hp.n_expert);
  }
  return mb;
}

}  // namespace

ModelBinding bind_gemma4(const gguf::ModelFiles& mf) {
  if (mf.is_fitq()) return bind_gemma4_fitq(mf);

  ModelBinding mb;
  HParams& hp = mb.hp;
  const auto* arch = mf.kv("general.architecture");
  if (!arch) fail("gemma4: missing general.architecture in model files");
  const std::string raw_arch = arch->as_string();
  if (raw_arch != "gemma4" && raw_arch != "gemma4_text") fail("gemma4: architecture '{}' is not gemma4", raw_arch);
  hp.arch = "gemma4";
  hp.arch_kind = ArchKind::Gemma4;

  const std::string a = mf.kv("gemma4.block_count") ? "gemma4." : (raw_arch + ".");
  const int n_ple = optional_int_range(mf, a + "embedding_length_per_layer_input", 0, 0, 65536);
  const int n_kv_shared = optional_int_range(mf, a + "attention.shared_kv_layers", 0, 0, 256);
  const int n_exp = optional_int_range(mf, a + "expert_count", 0, 0, 1024);
  if (n_exp <= 0) {
    fail("gemma4: '{}' is a dense Gemma 4 model (expert_count=0); CUDAXceed supports Gemma 4 MoE (e.g. 26B-A4B) — use CUDAXceed Dense (`vx dense run` / `vx dense serve`) for E2B/E4B/31B",
         mf.shards().empty() ? "model" : platform::path_to_utf8(mf.shards().front().path.filename()));
  }
  if (n_ple > 0 || n_kv_shared > 0) {
    fail("gemma4: per-layer input embeddings ({}) or KV-shared layers ({}) are not supported on MoE engine",
         n_ple, n_kv_shared);
  }

  hp.n_layer = require_int_range(mf, a + "block_count", 1, 256);
  hp.n_layer_all = hp.n_layer;
  hp.n_layer_nextn = 0;
  hp.n_moe_layer = hp.n_layer;
  hp.n_embd = require_int_range(mf, a + "embedding_length", 1, 65536);
  hp.ctx_train = optional_int_range(mf, a + "context_length", 262144, 1, 16777216);
  hp.n_head = require_int_range(mf, a + "attention.head_count", 1, 512);

  hp.head_count_kv_arr = kv_ints_range(mf, a + "attention.head_count_kv", 1, 512);
  if (hp.head_count_kv_arr.empty()) {
    fail("gemma4: missing required metadata key '{}attention.head_count_kv'", a);
  }
  if (hp.head_count_kv_arr.size() == 1) {
    hp.head_count_kv_arr.assign(static_cast<size_t>(hp.n_layer), hp.head_count_kv_arr[0]);
  } else if (static_cast<int>(hp.head_count_kv_arr.size()) != hp.n_layer) {
    fail("gemma4: '{}attention.head_count_kv' length {} != block_count {}",
         a, hp.head_count_kv_arr.size(), hp.n_layer);
  }

  hp.key_length = require_int_range(mf, a + "attention.key_length", 4, 4096);
  hp.value_length = optional_int_range(mf, a + "attention.value_length", hp.key_length, 4, 4096);
  hp.key_length_swa = optional_int_range(mf, a + "attention.key_length_swa", hp.key_length, 4, 4096);
  hp.value_length_swa = optional_int_range(mf, a + "attention.value_length_swa", hp.key_length_swa, 4, 4096);
  hp.sliding_window = optional_int_range(mf, a + "attention.sliding_window", 1024, 1, 1048576);
  hp.rms_eps = optional_pos_float(mf, a + "attention.layer_norm_rms_epsilon", 1e-6);
  hp.norm_eps = hp.rms_eps;
  hp.rope_base = optional_pos_float(mf, a + "rope.freq_base", 1000000.0);
  hp.rope_base_swa = optional_pos_float(mf, a + "rope.freq_base_swa", 10000.0);
  hp.rope_dim_swa = optional_int_range(mf, a + "rope.dimension_count_swa", hp.key_length_swa, 2, hp.key_length_swa);
  const int raw_global_rd = optional_int_range(mf, a + "rope.dimension_count", hp.key_length / 4, 2, hp.key_length);
  hp.rope_dim_global = (raw_global_rd == hp.key_length && hp.key_length >= 512) ? (hp.key_length / 4) : raw_global_rd;
  hp.final_logit_softcap = optional_nonneg_float(mf, a + "final_logit_softcapping", 30.0);
  hp.shared_ff = require_int_range(mf, a + "feed_forward_length", 1, 262144);
  hp.n_expert = n_exp;
  hp.n_expert_used = require_int_range(mf, a + "expert_used_count", 1, 32);
  if (hp.n_expert_used > hp.n_expert)
    fail("gemma4: expert_used_count {} > expert_count {}", hp.n_expert_used, hp.n_expert);
  const auto exp_ffs = kv_ints_range(mf, a + "expert_feed_forward_length", 1, 65536);
  if (exp_ffs.empty()) fail("gemma4: missing required metadata key '{}expert_feed_forward_length'", a);
  hp.expert_ff = exp_ffs.front();

  const auto swa_pat = kv_ints_range(mf, a + "attention.sliding_window_pattern", 0, 1);
  hp.layer_is_swa.assign(static_cast<size_t>(hp.n_layer), 1);
  mb.kinds.assign(static_cast<size_t>(hp.n_layer), LayerKind::GDN);
  mb.ffn_kinds.assign(static_cast<size_t>(hp.n_layer), FfnKind::MoE);
  if (static_cast<int>(swa_pat.size()) == hp.n_layer) {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool swa = (swa_pat[static_cast<size_t>(l)] != 0);
      hp.layer_is_swa[static_cast<size_t>(l)] = swa ? 1 : 0;
      mb.kinds[static_cast<size_t>(l)] = swa ? LayerKind::GDN : LayerKind::QSA;
    }
  } else {
    for (int l = 0; l < hp.n_layer; ++l) {
      const bool swa = (((l + 1) % 6) != 0);
      hp.layer_is_swa[static_cast<size_t>(l)] = swa ? 1 : 0;
      mb.kinds[static_cast<size_t>(l)] = swa ? LayerKind::GDN : LayerKind::QSA;
    }
  }

  hp.n_head_kv = hp.head_count_kv_arr.back();
  for (int l = 0; l < hp.n_layer; ++l) {
    const int nkv = hp.head_count_kv_arr[static_cast<size_t>(l)];
    if ((hp.n_head % nkv) != 0)
      fail("gemma4: layer {} head_count {} not divisible by head_count_kv {}", l, hp.n_head, nkv);
    if (!hp.layer_is_swa[static_cast<size_t>(l)]) hp.n_head_kv = nkv;
  }

  // Vocabulary size from tokenizer or token_embd.weight
  if (const auto* tv = mf.kv("tokenizer.ggml.tokens"); tv && tv->type == gguf::ValueType::ARRAY) {
    hp.n_vocab = static_cast<int>(tv->count);
  }
  const auto* emb_t = mf.tensor("token_embd.weight") ? mf.tensor("token_embd.weight") : mf.tensor("token_embd");
  if (!emb_t || emb_t->shape.size() != 2 || static_cast<int>(emb_t->shape[0]) != hp.n_embd) {
    fail("gemma4: missing or invalid token_embd.weight (expected [n_embd={}, n_vocab])", hp.n_embd);
  }
  if (hp.n_vocab <= 0) hp.n_vocab = static_cast<int>(emb_t->shape[1]);
  hp.active_vocab = std::min(hp.n_vocab, static_cast<int>(emb_t->shape[1]));
  const auto* out_t = mf.tensor("output.weight") ? mf.tensor("output.weight") : mf.tensor("output");
  hp.tied_embeddings = (out_t == nullptr);

  // Detect K==V on global layers (attn_v.weight absent on global layers)
  hp.attention_k_eq_v = false;
  for (int l = 0; l < hp.n_layer; ++l) {
    if (!hp.layer_is_swa[static_cast<size_t>(l)]) {
      const std::string pfx = "blk." + std::to_string(l) + ".";
      if (!mf.tensor(pfx + "attn_v.weight") && !mf.tensor(pfx + "attn_v")) {
        hp.attention_k_eq_v = true;
      }
      break;
    }
  }

  // Bind all tensors
  const std::regex blk_re(R"(^blk\.(\d+)\.(.+)$)");
  std::vector<std::set<std::string>> roles(static_cast<size_t>(hp.n_layer));
  for (const auto* ti : mf.tensors()) {
    BoundTensor bt;
    bt.info = ti;
    std::string nm = ti->name;
    if (nm.rfind("v.", 0) == 0 || nm.rfind("mm.", 0) == 0 || nm.rfind("a.", 0) == 0 ||
        nm.rfind("vision.", 0) == 0 || nm.rfind("audio.", 0) == 0) {
      bt.category = Category::Ignored;
      bt.role = nm;
      mb.tensors.push_back(std::move(bt));
      continue;
    }
    if (nm.size() > 7 && nm.ends_with(".weight")) nm.resize(nm.size() - 7);
    std::smatch sm;
    if (std::regex_match(nm, sm, blk_re)) {
      const int l = std::stoi(sm[1].str());
      const std::string role = sm[2].str();
      bt.layer = l;
      bt.role = role;
      if (l < 0 || l >= hp.n_layer) {
        bt.category = Category::Ignored;
      } else {
        roles[static_cast<size_t>(l)].insert(role);
        if (role == "ffn_gate_up_exps" || role == "ffn_gate_exps" ||
            role == "ffn_up_exps" || role == "ffn_down_exps") {
          bt.category = Category::RoutedExpert;
        } else {
          bt.category = Category::Dense;
        }
      }
    } else {
      bt.layer = -1;
      bt.role = nm;
      if (nm == "token_embd") {
        // Tied embeddings double as the GPU lm_head, so account them in Dense VRAM when output.weight is absent.
        bt.category = hp.tied_embeddings ? Category::Dense : Category::TokenEmbd;
      } else {
        bt.category = Category::Dense;
      }
    }
    mb.tensors.push_back(std::move(bt));
  }

  // Validate required per-layer tensors and routed expert shapes
  for (int l = 0; l < hp.n_layer; ++l) {
    const auto& r = roles[static_cast<size_t>(l)];
    auto req = [&](const char* k) {
      if (!r.count(k)) mb.missing.push_back(std::format("blk.{}.{}", l, k));
    };
    req("attn_norm");
    req("attn_q");
    req("attn_k");
    if (hp.layer_is_swa[static_cast<size_t>(l)] || !hp.attention_k_eq_v) req("attn_v");
    req("attn_q_norm");
    req("attn_k_norm");
    req("attn_output");
    req("post_attention_norm");
    req("ffn_norm");
    req("ffn_gate");
    req("ffn_up");
    req("ffn_down");
    req("post_ffw_norm_1");
    req("pre_ffw_norm_2");
    req("post_ffw_norm_2");
    req("post_ffw_norm");
    req("ffn_gate_inp");
    req("ffn_gate_inp.scale");
    req("ffn_down_exps");
    req("ffn_down_exps.scale");
    if (!r.count("ffn_gate_up_exps")) {
      req("ffn_gate_exps");
      req("ffn_up_exps");
    }
  }
  if (!mf.tensor("output_norm.weight") && !mf.tensor("output_norm")) mb.missing.push_back("output_norm");

  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.category != Category::RoutedExpert || bt.layer < 0) continue;
    const auto& sh = bt.info->shape;
    if (sh.size() != 3 || static_cast<int>(sh[2]) != hp.n_expert) {
      fail("gemma4: routed expert '{}' has invalid 3D shape (expected n_expert={})", bt.info->name, hp.n_expert);
    }
    const int exp_in = (bt.role == "ffn_down_exps") ? hp.expert_ff : hp.n_embd;
    const int exp_out = (bt.role == "ffn_down_exps")
                            ? hp.n_embd
                            : ((bt.role == "ffn_gate_up_exps") ? (2 * hp.expert_ff) : hp.expert_ff);
    if (static_cast<int>(sh[0]) != exp_in || static_cast<int>(sh[1]) != exp_out) {
      fail("gemma4: routed expert '{}' shape [{}x{}x{}] mismatches [{}x{}x{}]",
           bt.info->name, sh[0], sh[1], sh[2], exp_in, exp_out, hp.n_expert);
    }
  }

  // Byte summary
  ByteSummary& b = mb.bytes;
  b.routed_expert_per_layer.assign(static_cast<size_t>(hp.n_layer), 0);
  for (const auto& bt : mb.tensors) {
    if (!bt.info || bt.category == Category::Ignored) continue;
    const uint64_t n = bt.info->nbytes;
    b.total += n;
    switch (bt.category) {
      case Category::RoutedExpert: {
        b.routed_expert += n;
        if (bt.layer >= 0 && bt.layer < hp.n_layer) b.routed_expert_per_layer[static_cast<size_t>(bt.layer)] += n;
        const std::string role = (bt.role == "ffn_gate_up_exps") ? "gate_up"
                                 : (bt.role == "ffn_gate_exps")  ? "gate"
                                 : (bt.role == "ffn_up_exps")    ? "up"
                                                                 : "down";
        b.routed_by_role_type[role][std::string(ggml_type_name(bt.info->type))] += n;
        break;
      }
      case Category::TokenEmbd: b.token_embd += n; break;
      case Category::PleTable: b.ple_table += n; break;
      case Category::Mtp: b.mtp += n; break;
      default:
        b.dense += n;
        b.dense_by_group[gemma4_dense_group(bt.role, bt.layer)] += n;
        break;
    }
  }
  if (hp.n_expert > 0 && hp.n_layer > 0) {
    b.expert_bytes_avg =
        static_cast<double>(b.routed_expert) / (static_cast<double>(hp.n_expert) * static_cast<double>(hp.n_layer));
    const auto [mn, mx] = std::minmax_element(b.routed_expert_per_layer.begin(), b.routed_expert_per_layer.end());
    b.expert_bytes_min = *mn / static_cast<uint64_t>(hp.n_expert);
    b.expert_bytes_max = *mx / static_cast<uint64_t>(hp.n_expert);
  }
  return mb;
}

}  // namespace vx::model
