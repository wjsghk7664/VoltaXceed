// Official `z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`) Native GPU Block-Diffusion Drafter.
#include "gemma4/gemma4_dflash.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace vx::gemma4 {

namespace {

#define G4DF_CK(call)                                                                    \
  do {                                                                                   \
    const cudaError_t err__ = (call);                                                    \
    if (err__ != cudaSuccess) {                                                          \
      vx::fail("gemma4 DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,         \
               cudaGetErrorString(err__), static_cast<int>(err__));                      \
    }                                                                                    \
  } while (0)

constexpr int kDfIngestChunk = 64;
constexpr int kDfMaxBlock = 32;

size_t compute_g4df_usable_vram(int dev, size_t free_b, size_t total_b) {
  size_t eff_free = free_b;
#if defined(_WIN32)
  if (total_b > 0) {
    int tcc = 0;
    (void)cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev);
    if (!tcc) {
      const size_t wddm_cap = gpu::wddm_proc_cap_bytes(total_b, false);
      const size_t used_est = (total_b > eff_free) ? (total_b - eff_free) : 0u;
      const size_t cap_left = (wddm_cap > used_est) ? (wddm_cap - used_est) : 0u;
      eff_free = std::min(eff_free, cap_left);
    }
  }
#else
  (void)dev;
  (void)total_b;
#endif
  return eff_free;
}

struct DevWeight {
  uint8_t* ptr = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
};

float* upload_f32_1d(const gguf::ModelFiles& mf, std::string_view name, int expected) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("gemma4 DFlash: missing tensor '{}'", name);
  if (static_cast<int>(ti->n_elems) != expected) {
    vx::fail("gemma4 DFlash: tensor '{}' elems {} != {}", name, ti->n_elems, expected);
  }
  std::vector<float> host(static_cast<size_t>(expected));
  quant::dequant_row(ti->type, mf.tensor_data(*ti), host.data(), expected);
  float* d = nullptr;
  G4DF_CK(cudaMalloc(&d, static_cast<size_t>(expected) * sizeof(float)));
  G4DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

DevWeight upload_2d(const gguf::ModelFiles& mf, std::string_view name, int rows, int cols) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("gemma4 DFlash: missing weight tensor '{}'", name);
  if (ti->shape.size() != 2 || static_cast<int>(ti->shape[0]) != cols || static_cast<int>(ti->shape[1]) != rows) {
    vx::fail("gemma4 DFlash: tensor '{}' shape mismatch (expected [{}, {}])", name, cols, rows);
  }
  DevWeight w{};
  w.type = ti->type;
  w.nrows = rows;
  w.ncols = cols;
  w.row_bytes = ti->nbytes / static_cast<size_t>(rows);
  G4DF_CK(cudaMalloc(&w.ptr, ti->nbytes + 64));
  G4DF_CK(cudaMemset(w.ptr + ti->nbytes, 0, 64));
  G4DF_CK(cudaMemcpy(w.ptr, mf.tensor_data(*ti), ti->nbytes, cudaMemcpyHostToDevice));
  return w;
}

DFlashSpec parse_spec(const gguf::ModelFiles& mf) {
  DFlashSpec s{};
  auto i_or = [&](std::string_view k, int def) {
    const auto* v = mf.kv(k);
    return v ? static_cast<int>(v->as_int()) : def;
  };
  auto f_or = [&](std::string_view k, float def) {
    const auto* v = mf.kv(k);
    return v ? static_cast<float>(v->as_float()) : def;
  };
  if (const auto* nm = mf.kv("general.name")) s.name = nm->as_string();
  s.n_layer = i_or("dflash.block_count", 5);
  s.n_embd = i_or("dflash.embedding_length", 2816);
  s.n_ff = i_or("dflash.feed_forward_length", 5632);
  s.n_head = i_or("dflash.attention.head_count", 32);
  s.n_head_kv = i_or("dflash.attention.head_count_kv", 8);
  s.head_dim = i_or("dflash.attention.key_length", 128);
  s.block_size = std::clamp(i_or("dflash.block_size", 16), 2, kDfMaxBlock);
  s.mask_token_id = static_cast<int32_t>(i_or("dflash.mask_token_id", 4));
  s.rms_eps = f_or("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  s.rope_base = f_or("dflash.rope.freq_base", 1000000.0f);
  s.sliding_window = i_or("dflash.attention.sliding_window", 2048);
  s.final_logit_softcap = f_or("dflash.final_logit_softcapping", 30.0f);
  s.input_embedding_scale = f_or("dflash.input_embedding_scale", 0.0f);

  const auto* tids = mf.kv("dflash.target_layer_ids");
  if (!tids || tids->ints.empty()) tids = mf.kv("dflash.target_layers");
  if (!tids || tids->ints.empty()) vx::fail("gemma4 DFlash: missing dflash.target_layer_ids (or dflash.target_layers)");
  for (int64_t id : tids->ints) s.target_layer_ids.push_back(static_cast<int32_t>(id));

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (const auto* lt = mf.kv("dflash.layer_types"); lt && !lt->strings.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt->strings.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (lt->strings[static_cast<size_t>(l)] == "sliding_attention");
    }
  } else if (const auto* swp = mf.kv("dflash.attention.sliding_window_pattern"); swp && !swp->ints.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < swp->ints.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (swp->ints[static_cast<size_t>(l)] != 0);
    }
  }
  s.layer_is_causal.assign(static_cast<size_t>(s.n_layer), false);
  const auto* ic = mf.kv("dflash.attention.causal");
  if (!ic) ic = mf.kv("dflash.is_causal");
  if (ic) {
    const bool forced = (ic->as_int() != 0);
    for (int l = 0; l < s.n_layer; ++l) s.layer_is_causal[static_cast<size_t>(l)] = forced;
  } else {
    // Match z-lab/dflash reference (`self.is_causal = layer_type == "sliding_attention"` when is_causal is omitted).
    for (int l = 0; l < s.n_layer; ++l) s.layer_is_causal[static_cast<size_t>(l)] = s.layer_is_sliding[static_cast<size_t>(l)];
  }
  return s;
}

// ---- Official HuggingFace SafeTensors (`z-lab/gemma-4-26B-A4B-it-DFlash`) Support ----
struct SfTensorEntry {
  uint32_t ggml_type = 0;  // 0=F32, 1=F16, 30=BF16
  size_t elem_bytes = 2;
  std::vector<int64_t> shape;
  uint64_t off_begin = 0;
  uint64_t off_end = 0;
};

struct SfArchive {
  std::filesystem::path config_path;
  std::filesystem::path st_path;
  uint64_t data_base = 0;
  uint64_t file_size = 0;
  std::unordered_map<std::string, SfTensorEntry> tensors;
};

bool resolve_sf_paths(const std::filesystem::path& p, std::filesystem::path& cfg_out, std::filesystem::path& st_out) {
  std::error_code ec;
  if (std::filesystem::is_directory(p, ec) && !ec) {
    cfg_out = p / "config.json";
    st_out = p / "model.safetensors";
    return std::filesystem::is_regular_file(cfg_out, ec) && !ec &&
           std::filesystem::is_regular_file(st_out, ec) && !ec;
  }
  if (std::filesystem::is_regular_file(p, ec) && !ec && p.extension() == ".safetensors") {
    st_out = p;
    cfg_out = p.parent_path() / "config.json";
    return std::filesystem::is_regular_file(cfg_out, ec) && !ec;
  }
  return false;
}

DFlashSpec parse_spec_from_json_file(const std::filesystem::path& cfg_path) {
  std::ifstream f(cfg_path, std::ios::binary);
  if (!f) vx::fail("gemma4 DFlash: cannot open '{}'", platform::path_to_utf8(cfg_path));
  const nlohmann::json j = nlohmann::json::parse(f);
  if (!j.is_object()) vx::fail("gemma4 DFlash: config.json must be a JSON object");

  const nlohmann::json* df_cfg = (j.contains("dflash_config") && j["dflash_config"].is_object())
                                     ? &j["dflash_config"]
                                     : nullptr;
  auto get_i = [&](const char* k, int def) -> int {
    if (df_cfg && df_cfg->contains(k) && (*df_cfg)[k].is_number_integer()) return (*df_cfg)[k].get<int>();
    if (j.contains(k) && j[k].is_number_integer()) return j[k].get<int>();
    return def;
  };
  auto get_f = [&](const char* k, float def) -> float {
    if (df_cfg && df_cfg->contains(k) && (*df_cfg)[k].is_number()) return (*df_cfg)[k].get<float>();
    if (j.contains(k) && j[k].is_number()) return j[k].get<float>();
    return def;
  };

  DFlashSpec s{};
  s.name = platform::path_to_utf8(cfg_path.parent_path().filename());
  if (s.name.empty()) s.name = "gemma4-dflash-safetensors";
  s.n_layer = get_i("num_hidden_layers", 5);
  s.n_embd = get_i("hidden_size", 2816);
  s.n_ff = get_i("intermediate_size", 5632);
  s.n_head = get_i("num_attention_heads", 32);
  s.n_head_kv = get_i("num_key_value_heads", 8);
  s.head_dim = get_i("head_dim", 128);
  s.block_size = std::clamp(get_i("block_size", 16), 2, kDfMaxBlock);
  s.mask_token_id = static_cast<int32_t>(get_i("mask_token_id", 4));
  s.rms_eps = get_f("rms_norm_eps", 1e-6f);
  s.rope_base = get_f("rope_theta", 1000000.0f);
  s.sliding_window = get_i("sliding_window", 2048);
  s.final_logit_softcap = get_f("final_logit_softcapping", 30.0f);
  s.input_embedding_scale = get_f("input_embedding_scale", 0.0f);

  const nlohmann::json* tids = nullptr;
  if (df_cfg && df_cfg->contains("target_layer_ids") && (*df_cfg)["target_layer_ids"].is_array()) {
    tids = &(*df_cfg)["target_layer_ids"];
  } else if (df_cfg && df_cfg->contains("target_layers") && (*df_cfg)["target_layers"].is_array()) {
    tids = &(*df_cfg)["target_layers"];
  } else if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
    tids = &j["target_layer_ids"];
  } else if (j.contains("target_layers") && j["target_layers"].is_array()) {
    tids = &j["target_layers"];
  }
  if (!tids || tids->empty()) vx::fail("gemma4 DFlash: config.json missing dflash_config.target_layer_ids");
  for (const auto& v : *tids) {
    if (!v.is_number_integer()) vx::fail("gemma4 DFlash: non-integer target_layer_ids entry");
    s.target_layer_ids.push_back(v.get<int32_t>());
  }

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (j.contains("layer_types") && j["layer_types"].is_array()) {
    const auto& lt = j["layer_types"];
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt.size(); ++l) {
      if (lt[static_cast<size_t>(l)].is_string()) {
        s.layer_is_sliding[static_cast<size_t>(l)] = (lt[static_cast<size_t>(l)].get<std::string>() == "sliding_attention");
      }
    }
  }
  s.layer_is_causal.assign(static_cast<size_t>(s.n_layer), false);
  bool has_explicit_causal = false;
  bool explicit_causal = false;
  if (df_cfg && df_cfg->contains("is_causal") && (*df_cfg)["is_causal"].is_boolean()) {
    has_explicit_causal = true;
    explicit_causal = (*df_cfg)["is_causal"].get<bool>();
  } else if (j.contains("is_causal") && j["is_causal"].is_boolean()) {
    has_explicit_causal = true;
    explicit_causal = j["is_causal"].get<bool>();
  }
  for (int l = 0; l < s.n_layer; ++l) {
    s.layer_is_causal[static_cast<size_t>(l)] = has_explicit_causal ? explicit_causal : s.layer_is_sliding[static_cast<size_t>(l)];
  }
  return s;
}

SfArchive open_safetensors(const std::filesystem::path& cfg_path, const std::filesystem::path& st_path) {
  SfArchive ar{};
  ar.config_path = cfg_path;
  ar.st_path = st_path;
  std::error_code ec;
  ar.file_size = std::filesystem::file_size(st_path, ec);
  if (ec || ar.file_size < 16) vx::fail("gemma4 DFlash: invalid safetensors file '{}'", platform::path_to_utf8(st_path));
  std::ifstream f(st_path, std::ios::binary);
  if (!f) vx::fail("gemma4 DFlash: cannot open '{}'", platform::path_to_utf8(st_path));
  uint64_t hdr_len = 0;
  f.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > ar.file_size) {
    vx::fail("gemma4 DFlash: corrupt safetensors header length {}", hdr_len);
  }
  std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
  f.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
  if (!f) vx::fail("gemma4 DFlash: truncated safetensors header");
  ar.data_base = 8ULL + hdr_len;

  const nlohmann::json j = nlohmann::json::parse(hdr_str);
  if (!j.is_object()) vx::fail("gemma4 DFlash: safetensors header is not a JSON object");
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() == "__metadata__" || !it.value().is_object()) continue;
    const auto& obj = it.value();
    const std::string dt = obj.value("dtype", std::string());
    SfTensorEntry e{};
    if (dt == "BF16") { e.ggml_type = 30u; e.elem_bytes = 2u; }
    else if (dt == "F16") { e.ggml_type = 1u; e.elem_bytes = 2u; }
    else if (dt == "F32") { e.ggml_type = 0u; e.elem_bytes = 4u; }
    else continue;
    if (!obj.contains("shape") || !obj["shape"].is_array() ||
        !obj.contains("data_offsets") || !obj["data_offsets"].is_array() || obj["data_offsets"].size() != 2) {
      continue;
    }
    for (const auto& d : obj["shape"]) e.shape.push_back(d.get<int64_t>());
    e.off_begin = obj["data_offsets"][0].get<uint64_t>();
    e.off_end = obj["data_offsets"][1].get<uint64_t>();
    if (e.off_end < e.off_begin || ar.data_base + e.off_end > ar.file_size) {
      vx::fail("gemma4 DFlash: safetensors tensor '{}' offsets out of bounds", it.key());
    }
    ar.tensors.emplace(it.key(), std::move(e));
  }
  return ar;
}

const SfTensorEntry& find_sf_tensor(const SfArchive& ar, const std::vector<std::string>& names) {
  for (const auto& nm : names) {
    auto it = ar.tensors.find(nm);
    if (it != ar.tensors.end()) return it->second;
  }
  vx::fail("gemma4 DFlash: missing safetensors tensor '{}'", names.empty() ? "" : names[0]);
}

float* upload_sf_f32_1d(const SfArchive& ar, std::ifstream& f, const std::vector<std::string>& names, int expected) {
  const auto& e = find_sf_tensor(ar, names);
  int64_t elems = 1;
  for (int64_t d : e.shape) elems *= d;
  if (elems != expected) {
    vx::fail("gemma4 DFlash: safetensors '{}' elems {} != {}", names[0], elems, expected);
  }
  const size_t nbytes = static_cast<size_t>(e.off_end - e.off_begin);
  if (nbytes != static_cast<size_t>(expected) * e.elem_bytes) {
    vx::fail("gemma4 DFlash: safetensors '{}' byte size mismatch", names[0]);
  }
  std::vector<uint8_t> raw(nbytes);
  f.seekg(static_cast<std::streamoff>(ar.data_base + e.off_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
  if (!f) vx::fail("gemma4 DFlash: short read for safetensors '{}'", names[0]);
  std::vector<float> host(static_cast<size_t>(expected));
  quant::dequant_row(e.ggml_type, raw.data(), host.data(), expected);
  float* d = nullptr;
  G4DF_CK(cudaMalloc(&d, static_cast<size_t>(expected) * sizeof(float)));
  G4DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

DevWeight upload_sf_2d(const SfArchive& ar, std::ifstream& f, const std::vector<std::string>& names, int rows, int cols) {
  const auto& e = find_sf_tensor(ar, names);
  if (e.shape.size() != 2 || e.shape[0] != rows || e.shape[1] != cols) {
    vx::fail("gemma4 DFlash: safetensors '{}' shape mismatch (expected [{}, {}])", names[0], rows, cols);
  }
  const size_t nbytes = static_cast<size_t>(e.off_end - e.off_begin);
  const size_t expect_b = static_cast<size_t>(rows) * static_cast<size_t>(cols) * e.elem_bytes;
  if (nbytes != expect_b) vx::fail("gemma4 DFlash: safetensors '{}' byte size mismatch", names[0]);
  std::vector<uint8_t> raw(nbytes);
  f.seekg(static_cast<std::streamoff>(ar.data_base + e.off_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
  if (!f) vx::fail("gemma4 DFlash: short read for safetensors '{}'", names[0]);
  DevWeight w{};
  w.type = e.ggml_type;
  w.nrows = rows;
  w.ncols = cols;
  w.row_bytes = static_cast<size_t>(cols) * e.elem_bytes;
  G4DF_CK(cudaMalloc(&w.ptr, nbytes + 64));
  G4DF_CK(cudaMemset(w.ptr + nbytes, 0, 64));
  G4DF_CK(cudaMemcpy(w.ptr, raw.data(), nbytes, cudaMemcpyHostToDevice));
  return w;
}

}  // namespace

bool is_dflash_gguf(const gguf::ModelFiles& mf) {
  const auto* a = mf.kv("general.architecture");
  if (!a) return false;
  const std::string s = a->as_string();
  return s == "dflash" || s == "dflash2";
}

bool is_dflash_safetensors_dir(const std::filesystem::path& path) {
  std::filesystem::path cfg_p, st_p;
  if (!resolve_sf_paths(path, cfg_p, st_p)) return false;
  try {
    std::ifstream f(cfg_p, std::ios::binary);
    if (!f) return false;
    const nlohmann::json j = nlohmann::json::parse(f);
    if (!j.is_object()) return false;
    if (j.contains("dflash_config") && j["dflash_config"].is_object() &&
        j["dflash_config"].contains("target_layer_ids")) {
      return true;
    }
    if (j.contains("architectures") && j["architectures"].is_array()) {
      for (const auto& a : j["architectures"]) {
        if (a.is_string() && a.get<std::string>().find("DFlash") != std::string::npos) return true;
      }
    }
  } catch (...) {
  }
  return false;
}

DFlashSpec parse_dflash_safetensors_spec(const std::filesystem::path& path) {
  std::filesystem::path cfg_p, st_p;
  if (!resolve_sf_paths(path, cfg_p, st_p)) {
    vx::fail("gemma4 DFlash: '{}' does not contain config.json + model.safetensors", platform::path_to_utf8(path));
  }
  return parse_spec_from_json_file(cfg_p);
}

struct Gemma4DFlash::Impl {
  struct Layer {
    bool is_sliding = false;
    bool is_causal = false;
    bool kv_in_ram = false;
    int kv_cap = 0;
    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    DevWeight wq, wk, wv, wo, wgate, wup, wdown;
    __half* d_k_cache = nullptr;  // [max_slots, kv_cap, n_head_kv, head_dim]
    __half* d_v_cache = nullptr;
    __half* h_k_cache = nullptr;  // non-null when spilled to zero-copy mapped pinned host RAM
    __half* h_v_cache = nullptr;
  };

  DFlashSpec spec;
  int device = 0;
  int max_slots = 1;
  int max_context = 4096;
  DFlashTargetHooks hooks;
  float eff_embd_scale = 1.0f;
  kern::CublasCtx cublas{};

  DevWeight w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<Layer> layers;
  std::vector<int> committed;

  // Device scratch
  float* d_mask_embd = nullptr;
  int32_t* d_tok_buf = nullptr;
  int32_t* d_slots = nullptr;
  int32_t* d_pos = nullptr;
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_split_scratch = nullptr;
  size_t split_scratch_floats = 0;

  // Pinned host staging for D2H argmax readback (slot/pos/tok metadata is generated stream-ordered on GPU).
  int32_t* h_argmax_pin = nullptr;

  Impl(const gguf::ModelFiles& mf, int dev, int ms, int mctx, DFlashTargetHooks hk)
      : spec(parse_spec(mf)), device(dev), max_slots(std::max(1, ms)),
        max_context(std::max(64, mctx)), hooks(std::move(hk)) {
    try {
      init_gguf(mf);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  Impl(const std::filesystem::path& sf_path, int dev, int ms, int mctx, DFlashTargetHooks hk)
      : spec(parse_dflash_safetensors_spec(sf_path)), device(dev), max_slots(std::max(1, ms)),
        max_context(std::max(64, mctx)), hooks(std::move(hk)) {
    try {
      init_safetensors(sf_path);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init_common_buffers() {
    committed.assign(static_cast<size_t>(max_slots), 0);

    const size_t ic = static_cast<size_t>(kDfIngestChunk);
    const size_t mw = static_cast<size_t>(kDfMaxBlock);
    G4DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_tok_buf, mw * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_slots, std::max(ic, mw) * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_pos, std::max(ic, mw) * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_tap_f32, ic * spec.concat_tap_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_fc_out, ic * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_ctx_feat, ic * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_x, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_x_norm, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_q, mw * spec.q_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_k_raw, std::max(ic, mw) * spec.kv_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_v_raw, std::max(ic, mw) * spec.kv_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_attn_out, mw * spec.q_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_proj_tmp, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_gate_buf, mw * spec.n_ff * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_up_buf, mw * spec.n_ff * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_logits, mw * static_cast<size_t>(hooks.n_vocab) * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_argmax, mw * sizeof(int32_t)));
    split_scratch_floats = mw * static_cast<size_t>(spec.n_head) * 16ull * static_cast<size_t>(spec.head_dim + 2);
    G4DF_CK(cudaMalloc(&d_split_scratch, split_scratch_floats * sizeof(float)));

    G4DF_CK(cudaHostAlloc(&h_argmax_pin, mw * sizeof(int32_t), cudaHostAllocDefault));

    // Precompute mask token embedding on GPU using shared target embedding table.
    const int32_t mask_tok = spec.mask_token_id;
    G4DF_CK(cudaMemcpy(d_tok_buf, &mask_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    hooks.embed_fn(d_tok_buf, 1, eff_embd_scale, d_mask_embd, nullptr);
    G4DF_CK(cudaDeviceSynchronize());
  }

  void alloc_layer_kv(Layer& lg, size_t& vram_kv_budget, size_t& vram_kv_used) {
    const int swa_need = spec.sliding_window + std::max(kDfMaxBlock, kDfIngestChunk) + 16;
    const int lin_need = max_context + kDfMaxBlock + 16;
    lg.kv_cap = lg.is_sliding ? std::min(lin_need, swa_need) : lin_need;
    const size_t kv_b = static_cast<size_t>(max_slots) * lg.kv_cap * spec.kv_dim() * sizeof(__half);
    const size_t pair_b = 2u * kv_b;
    const bool spill_ram = (vram_kv_used + pair_b > vram_kv_budget);
    lg.kv_in_ram = spill_ram;
    if (spill_ram) {
      G4DF_CK(cudaHostAlloc(&lg.h_k_cache, kv_b, cudaHostAllocMapped));
      G4DF_CK(cudaHostAlloc(&lg.h_v_cache, kv_b, cudaHostAllocMapped));
      std::memset(lg.h_k_cache, 0, kv_b);
      std::memset(lg.h_v_cache, 0, kv_b);
      G4DF_CK(cudaHostGetDevicePointer(&lg.d_k_cache, lg.h_k_cache, 0));
      G4DF_CK(cudaHostGetDevicePointer(&lg.d_v_cache, lg.h_v_cache, 0));
    } else {
      vram_kv_used += pair_b;
      G4DF_CK(cudaMalloc(&lg.d_k_cache, kv_b));
      G4DF_CK(cudaMalloc(&lg.d_v_cache, kv_b));
      G4DF_CK(cudaMemset(lg.d_k_cache, 0, kv_b));
      G4DF_CK(cudaMemset(lg.d_v_cache, 0, kv_b));
    }
  }

  void alloc_all_layer_kvs() {
    size_t free_b = 0, total_b = 0;
    G4DF_CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t usable_free = compute_g4df_usable_vram(device, free_b, total_b);
    const size_t reserve_b = 256ull << 20;  // Keep >= 256 MiB headroom after DFlash KV for target LRU / cuBLAS
    size_t vram_kv_budget = (usable_free > reserve_b) ? (usable_free - reserve_b) : 0u;
    size_t vram_kv_used = 0;
    // Prioritize smaller sliding-window layers in VRAM; spill full-context layers first if tight.
    for (int l = 0; l < spec.n_layer; ++l) {
      if (layers[static_cast<size_t>(l)].is_sliding) {
        alloc_layer_kv(layers[static_cast<size_t>(l)], vram_kv_budget, vram_kv_used);
      }
    }
    for (int l = 0; l < spec.n_layer; ++l) {
      if (!layers[static_cast<size_t>(l)].is_sliding) {
        alloc_layer_kv(layers[static_cast<size_t>(l)], vram_kv_budget, vram_kv_used);
      }
    }
  }

  void init_gguf(const gguf::ModelFiles& mf) {
    G4DF_CK(cudaSetDevice(device));
    kern::cublas_init(cublas, device, nullptr);
    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;

    w_fc = upload_2d(mf, "fc.weight", spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = upload_f32_1d(mf, "hidden_norm.weight", spec.n_embd);
    d_output_norm = upload_f32_1d(mf, "output_norm.weight", spec.n_embd);

    layers.resize(static_cast<size_t>(spec.n_layer));
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && spec.sliding_window > 0;
      lg.is_causal = (static_cast<size_t>(l) < spec.layer_is_causal.size()) ? spec.layer_is_causal[static_cast<size_t>(l)] : lg.is_sliding;
      lg.d_attn_norm = upload_f32_1d(mf, p + "attn_norm.weight", spec.n_embd);
      lg.d_ffn_norm = upload_f32_1d(mf, p + "ffn_norm.weight", spec.n_embd);
      lg.d_q_norm = upload_f32_1d(mf, p + "attn_q_norm.weight", spec.head_dim);
      lg.d_k_norm = upload_f32_1d(mf, p + "attn_k_norm.weight", spec.head_dim);
      lg.wq = upload_2d(mf, p + "attn_q.weight", spec.q_dim(), spec.n_embd);
      lg.wk = upload_2d(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
      lg.wv = upload_2d(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
      lg.wo = upload_2d(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      lg.wgate = upload_2d(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
      lg.wup = upload_2d(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
      lg.wdown = upload_2d(mf, p + "ffn_down.weight", spec.n_embd, spec.n_ff);
    }
    init_common_buffers();
    alloc_all_layer_kvs();
  }

  void init_safetensors(const std::filesystem::path& path) {
    std::filesystem::path cfg_p, st_p;
    if (!resolve_sf_paths(path, cfg_p, st_p)) {
      vx::fail("gemma4 DFlash: '{}' missing config.json or model.safetensors", platform::path_to_utf8(path));
    }
    const SfArchive ar = open_safetensors(cfg_p, st_p);
    std::ifstream f(st_p, std::ios::binary);
    if (!f) vx::fail("gemma4 DFlash: cannot open '{}'", platform::path_to_utf8(st_p));

    G4DF_CK(cudaSetDevice(device));
    kern::cublas_init(cublas, device, nullptr);
    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : 1.0f;

    w_fc = upload_sf_2d(ar, f, {"fc.weight", "model.fc.weight"}, spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = upload_sf_f32_1d(ar, f, {"hidden_norm.weight", "model.hidden_norm.weight"}, spec.n_embd);
    d_output_norm = upload_sf_f32_1d(ar, f, {"norm.weight", "output_norm.weight", "model.norm.weight"}, spec.n_embd);

    layers.resize(static_cast<size_t>(spec.n_layer));
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p1 = "layers." + std::to_string(l) + ".";
      const std::string p2 = "model.layers." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && spec.sliding_window > 0;
      lg.is_causal = (static_cast<size_t>(l) < spec.layer_is_causal.size()) ? spec.layer_is_causal[static_cast<size_t>(l)] : lg.is_sliding;
      lg.d_attn_norm = upload_sf_f32_1d(ar, f, {p1 + "input_layernorm.weight", p2 + "input_layernorm.weight"}, spec.n_embd);
      lg.d_ffn_norm = upload_sf_f32_1d(ar, f, {p1 + "post_attention_layernorm.weight", p2 + "post_attention_layernorm.weight"}, spec.n_embd);
      lg.d_q_norm = upload_sf_f32_1d(ar, f, {p1 + "self_attn.q_norm.weight", p2 + "self_attn.q_norm.weight"}, spec.head_dim);
      lg.d_k_norm = upload_sf_f32_1d(ar, f, {p1 + "self_attn.k_norm.weight", p2 + "self_attn.k_norm.weight"}, spec.head_dim);
      lg.wq = upload_sf_2d(ar, f, {p1 + "self_attn.q_proj.weight", p2 + "self_attn.q_proj.weight"}, spec.q_dim(), spec.n_embd);
      lg.wk = upload_sf_2d(ar, f, {p1 + "self_attn.k_proj.weight", p2 + "self_attn.k_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wv = upload_sf_2d(ar, f, {p1 + "self_attn.v_proj.weight", p2 + "self_attn.v_proj.weight"}, spec.kv_dim(), spec.n_embd);
      lg.wo = upload_sf_2d(ar, f, {p1 + "self_attn.o_proj.weight", p2 + "self_attn.o_proj.weight"}, spec.n_embd, spec.q_dim());
      lg.wgate = upload_sf_2d(ar, f, {p1 + "mlp.gate_proj.weight", p2 + "mlp.gate_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.wup = upload_sf_2d(ar, f, {p1 + "mlp.up_proj.weight", p2 + "mlp.up_proj.weight"}, spec.n_ff, spec.n_embd);
      lg.wdown = upload_sf_2d(ar, f, {p1 + "mlp.down_proj.weight", p2 + "mlp.down_proj.weight"}, spec.n_embd, spec.n_ff);
    }
    init_common_buffers();
    alloc_all_layer_kvs();
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(device);
    kern::cublas_destroy(cublas);
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto cfh = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      cf(lg.wq.ptr); cf(lg.wk.ptr); cf(lg.wv.ptr); cf(lg.wo.ptr);
      cf(lg.wgate.ptr); cf(lg.wup.ptr); cf(lg.wdown.ptr);
      if (lg.kv_in_ram) {
        cfh(lg.h_k_cache);
        cfh(lg.h_v_cache);
        lg.d_k_cache = nullptr;
        lg.d_v_cache = nullptr;
      } else {
        cf(lg.d_k_cache);
        cf(lg.d_v_cache);
      }
    }
    layers.clear();
    cf(w_fc.ptr); cf(d_hidden_norm); cf(d_output_norm);
    cf(d_mask_embd); cf(d_tok_buf); cf(d_slots); cf(d_pos);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax); cf(d_split_scratch);
    cfh(h_argmax_pin);
  }

  ~Impl() { cleanup(); }
};

Gemma4DFlash::Gemma4DFlash(const gguf::ModelFiles& mf, int device, int max_slots, int max_context,
                           DFlashTargetHooks hooks)
    : impl_(std::make_unique<Impl>(mf, device, max_slots, max_context, std::move(hooks))) {}

Gemma4DFlash::Gemma4DFlash(const std::filesystem::path& hf_safetensors_path, int device, int max_slots, int max_context,
                           DFlashTargetHooks hooks)
    : impl_(std::make_unique<Impl>(hf_safetensors_path, device, max_slots, max_context, std::move(hooks))) {}

Gemma4DFlash::~Gemma4DFlash() = default;

const DFlashSpec& Gemma4DFlash::spec() const { return impl_->spec; }
int Gemma4DFlash::block_size() const { return impl_->spec.block_size; }

int Gemma4DFlash::committed_len(int slot) const {
  if (slot < 0 || slot >= impl_->max_slots) return -1;
  return impl_->committed[static_cast<size_t>(slot)];
}

void Gemma4DFlash::reset_slot(int slot) {
  if (slot >= 0 && slot < impl_->max_slots) impl_->committed[static_cast<size_t>(slot)] = 0;
}

void Gemma4DFlash::invalidate_slot(int slot) {
  if (slot >= 0 && slot < impl_->max_slots) impl_->committed[static_cast<size_t>(slot)] = -1;
}

void Gemma4DFlash::truncate_slot(int slot, int new_len) {
  if (slot >= 0 && slot < impl_->max_slots) {
    if (impl_->committed[static_cast<size_t>(slot)] < 0) return;
    impl_->committed[static_cast<size_t>(slot)] = std::clamp(new_len, 0, impl_->committed[static_cast<size_t>(slot)]);
  }
}

DFlashSlotSnapshot Gemma4DFlash::snapshot_slot(int slot, cudaStream_t s) const {
  DFlashSlotSnapshot snap;
  if (slot < 0 || slot >= impl_->max_slots) return snap;
  const int cl = impl_->committed[static_cast<size_t>(slot)];
  if (cl < 0) return snap;
  G4DF_CK(cudaSetDevice(impl_->device));
  snap.committed = cl;
  const size_t n_lay = impl_->layers.size();
  snap.k.resize(n_lay);
  snap.v.resize(n_lay);
  const size_t kv_dim = static_cast<size_t>(impl_->spec.kv_dim());
  bool any_ram_kv = false;
  for (const auto& lg : impl_->layers) {
    if (lg.kv_in_ram) { any_ram_kv = true; break; }
  }
  if (any_ram_kv) G4DF_CK(cudaStreamSynchronize(s));
  for (size_t l = 0; l < n_lay; ++l) {
    const auto& lg = impl_->layers[l];
    const int save_toks = lg.is_sliding ? lg.kv_cap : std::min(cl, lg.kv_cap);
    const size_t bytes = static_cast<size_t>(save_toks) * kv_dim * sizeof(__half);
    const size_t slot_stride = static_cast<size_t>(lg.kv_cap) * kv_dim;
    if (bytes > 0) {
      snap.k[l].resize(bytes);
      snap.v[l].resize(bytes);
      if (lg.kv_in_ram) {
        std::memcpy(snap.k[l].data(), lg.h_k_cache + static_cast<size_t>(slot) * slot_stride, bytes);
        std::memcpy(snap.v[l].data(), lg.h_v_cache + static_cast<size_t>(slot) * slot_stride, bytes);
      } else {
        G4DF_CK(cudaMemcpyAsync(snap.k[l].data(), lg.d_k_cache + static_cast<size_t>(slot) * slot_stride,
                                bytes, cudaMemcpyDeviceToHost, s));
        G4DF_CK(cudaMemcpyAsync(snap.v[l].data(), lg.d_v_cache + static_cast<size_t>(slot) * slot_stride,
                                bytes, cudaMemcpyDeviceToHost, s));
      }
    }
  }
  G4DF_CK(cudaStreamSynchronize(s));
  return snap;
}

bool Gemma4DFlash::restore_slot(const DFlashSlotSnapshot& snap, int dst_slot, cudaStream_t s) {
  if (dst_slot < 0 || dst_slot >= impl_->max_slots) return false;
  if (snap.committed < 0 || snap.k.size() != impl_->layers.size() || snap.v.size() != impl_->layers.size()) {
    impl_->committed[static_cast<size_t>(dst_slot)] = -1;
    return false;
  }
  G4DF_CK(cudaSetDevice(impl_->device));
  const size_t kv_dim = static_cast<size_t>(impl_->spec.kv_dim());
  bool any_ram_kv = false;
  for (const auto& lg : impl_->layers) {
    if (lg.kv_in_ram) { any_ram_kv = true; break; }
  }
  if (any_ram_kv) G4DF_CK(cudaStreamSynchronize(s));
  for (size_t l = 0; l < impl_->layers.size(); ++l) {
    const auto& lg = impl_->layers[l];
    const size_t slot_stride = static_cast<size_t>(lg.kv_cap) * kv_dim;
    const size_t max_bytes = slot_stride * sizeof(__half);
    if (snap.k[l].size() > max_bytes || snap.v[l].size() > max_bytes) {
      impl_->committed[static_cast<size_t>(dst_slot)] = -1;
      return false;
    }
    if (!snap.k[l].empty()) {
      if (lg.kv_in_ram) {
        std::memcpy(lg.h_k_cache + static_cast<size_t>(dst_slot) * slot_stride,
                    snap.k[l].data(), snap.k[l].size());
      } else {
        G4DF_CK(cudaMemcpyAsync(lg.d_k_cache + static_cast<size_t>(dst_slot) * slot_stride,
                                snap.k[l].data(), snap.k[l].size(), cudaMemcpyHostToDevice, s));
      }
    }
    if (!snap.v[l].empty()) {
      if (lg.kv_in_ram) {
        std::memcpy(lg.h_v_cache + static_cast<size_t>(dst_slot) * slot_stride,
                    snap.v[l].data(), snap.v[l].size());
      } else {
        G4DF_CK(cudaMemcpyAsync(lg.d_v_cache + static_cast<size_t>(dst_slot) * slot_stride,
                                snap.v[l].data(), snap.v[l].size(), cudaMemcpyHostToDevice, s));
      }
    }
  }
  G4DF_CK(cudaStreamSynchronize(s));
  impl_->committed[static_cast<size_t>(dst_slot)] = snap.committed;
  return true;
}

void Gemma4DFlash::ingest_taps(int slot, const uint16_t* d_taps_bf16, int start_pos, int n_tokens, cudaStream_t s) {
  if (!d_taps_bf16 || n_tokens <= 0 || slot < 0 || slot >= impl_->max_slots) return;
  // Critical invariant: NEVER allow a gap in DFlash KV! If start_pos != committed[slot] (or already invalidated),
  // invalidate DFlash for this slot cleanly so propose_block can NEVER attend over stale/cross-request KV!
  const int cur_c = impl_->committed[static_cast<size_t>(slot)];
  if (cur_c < 0 || cur_c != start_pos) {
    impl_->committed[static_cast<size_t>(slot)] = -1;
    return;
  }
  G4DF_CK(cudaSetDevice(impl_->device));
  const auto& sp = impl_->spec;
  const int concat_d = sp.concat_tap_dim();

  for (int off = 0; off < n_tokens; off += kDfIngestChunk) {
    const int ch = std::min(kDfIngestChunk, n_tokens - off);
    // Stream-ordered GPU fill eliminates host-pinned buffer reuse races across multi-chunk/multi-slot async ingests.
    kern::launch_g4_fill_slot_pos(impl_->d_slots, impl_->d_pos, slot, start_pos + off, ch, s);

    kern::launch_g4_unpack_bf16(
        d_taps_bf16 + static_cast<size_t>(off) * concat_d,
        static_cast<int64_t>(ch) * concat_d, impl_->d_tap_f32, s);
    kern::launch_g4_linear(&impl_->cublas, impl_->w_fc.type, impl_->w_fc.ptr, impl_->w_fc.row_bytes,
                           impl_->d_tap_f32, impl_->d_fc_out,
                           ch, sp.n_embd, concat_d, concat_d, sp.n_embd, false, false, false, s);
    kern::launch_g4_rmsnorm(impl_->d_fc_out, impl_->d_hidden_norm, sp.rms_eps, impl_->d_ctx_feat, ch, sp.n_embd, s);

    for (int l = 0; l < sp.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];
      if (!lg.is_sliding && start_pos + off + ch > lg.kv_cap) {
        vx::fail("gemma4 DFlash: context overflow at pos {} (cap={})", start_pos + off + ch, lg.kv_cap);
      }
      kern::launch_g4_linear(&impl_->cublas, lg.wk.type, lg.wk.ptr, lg.wk.row_bytes,
                             impl_->d_ctx_feat, impl_->d_k_raw,
                             ch, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
      kern::launch_g4_linear(&impl_->cublas, lg.wv.type, lg.wv.ptr, lg.wv.row_bytes,
                             impl_->d_ctx_feat, impl_->d_v_raw,
                             ch, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
      // Context K/V write (n_head_q = 0 -> skips Q, writes normalized + RoPE'd K and raw V).
      kern::launch_g4_qkv_prep_and_kv_write(
          nullptr, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, lg.d_k_norm, nullptr,
          impl_->d_slots, impl_->d_pos,
          ch, /*n_head_q=*/0, sp.n_head_kv, sp.head_dim, sp.head_dim / 2,
          sp.rope_base, /*prop_rope_denom=*/false, sp.rms_eps,
          /*v_norm_noweight=*/false, lg.is_sliding, lg.kv_cap,
          KvMode::F16, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr, s);
    }
  }
  impl_->committed[static_cast<size_t>(slot)] = start_pos + n_tokens;
}

float* Gemma4DFlash::d_logits_ptr() const { return impl_->d_logits; }

int Gemma4DFlash::propose_block_gpu_logits(int slot, int32_t root_token, int n_draft, cudaStream_t s) {
  if (n_draft <= 0 || slot < 0 || slot >= impl_->max_slots) return 0;
  G4DF_CK(cudaSetDevice(impl_->device));
  const auto& sp = impl_->spec;
  const int eff_draft = std::min(n_draft, sp.block_size - 1);
  const int q_len = eff_draft + 1;
  const int start = impl_->committed[static_cast<size_t>(slot)];
  if (start < 0) return 0;

  kern::launch_g4_fill_slot_pos(impl_->d_slots, impl_->d_pos, slot, start, q_len, s, impl_->d_tok_buf, root_token);
  impl_->hooks.embed_fn(impl_->d_tok_buf, 1, impl_->eff_embd_scale, impl_->d_x, s);
  kern::launch_g4_fill_rows(impl_->d_mask_embd, eff_draft, sp.n_embd, impl_->d_x + sp.n_embd, s);

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(sp.head_dim));

  for (int l = 0; l < sp.n_layer; ++l) {
    auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding && start + q_len > lg.kv_cap) {
      vx::fail("gemma4 DFlash: propose_block context overflow at pos {} (cap={})", start + q_len, lg.kv_cap);
    }

    kern::launch_g4_rmsnorm(impl_->d_x, lg.d_attn_norm, sp.rms_eps, impl_->d_x_norm, q_len, sp.n_embd, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wq.type, lg.wq.ptr, lg.wq.row_bytes,
                           impl_->d_x_norm, impl_->d_q,
                           q_len, sp.q_dim(), sp.n_embd, sp.n_embd, sp.q_dim(), false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wk.type, lg.wk.ptr, lg.wk.row_bytes,
                           impl_->d_x_norm, impl_->d_k_raw,
                           q_len, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wv.type, lg.wv.ptr, lg.wv.row_bytes,
                           impl_->d_x_norm, impl_->d_v_raw,
                           q_len, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
    kern::launch_g4_qkv_prep_and_kv_write(
        impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
        lg.d_q_norm, lg.d_k_norm, nullptr,
        impl_->d_slots, impl_->d_pos,
        q_len, sp.n_head, sp.n_head_kv, sp.head_dim, sp.head_dim / 2,
        sp.rope_base, /*prop_rope_denom=*/false, sp.rms_eps,
        /*v_norm_noweight=*/false, lg.is_sliding, lg.kv_cap,
        KvMode::F16, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr, s);
    kern::launch_g4_attention(
        impl_->d_q, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr,
        impl_->d_slots, impl_->d_pos,
        q_len, sp.n_head, sp.n_head_kv, sp.head_dim,
        attn_scale, lg.is_sliding, lg.is_sliding ? sp.sliding_window : 0, lg.kv_cap,
        start + q_len, KvMode::F16,
        impl_->d_split_scratch, impl_->split_scratch_floats,
        impl_->d_attn_out, s,
        /*bidirectional_block=*/!lg.is_causal, start, q_len);
    kern::launch_g4_linear(&impl_->cublas, lg.wo.type, lg.wo.ptr, lg.wo.row_bytes,
                           impl_->d_attn_out, impl_->d_proj_tmp,
                           q_len, sp.n_embd, sp.q_dim(), sp.q_dim(), sp.n_embd, false, false, false, s);
    kern::launch_g4_add2(impl_->d_x, impl_->d_proj_tmp, impl_->d_x,
                         static_cast<int64_t>(q_len) * sp.n_embd, s);

    kern::launch_g4_rmsnorm(impl_->d_x, lg.d_ffn_norm, sp.rms_eps, impl_->d_x_norm, q_len, sp.n_embd, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wgate.type, lg.wgate.ptr, lg.wgate.row_bytes,
                           impl_->d_x_norm, impl_->d_gate_buf,
                           q_len, sp.n_ff, sp.n_embd, sp.n_embd, sp.n_ff, false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wup.type, lg.wup.ptr, lg.wup.row_bytes,
                           impl_->d_x_norm, impl_->d_up_buf,
                           q_len, sp.n_ff, sp.n_embd, sp.n_embd, sp.n_ff, false, false, false, s);
    kern::launch_g4_swiglu(impl_->d_gate_buf, impl_->d_up_buf, impl_->d_gate_buf,
                           static_cast<int64_t>(q_len) * sp.n_ff, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wdown.type, lg.wdown.ptr, lg.wdown.row_bytes,
                           impl_->d_gate_buf, impl_->d_proj_tmp,
                           q_len, sp.n_embd, sp.n_ff, sp.n_ff, sp.n_embd, false, false, false, s);
    kern::launch_g4_add2(impl_->d_x, impl_->d_proj_tmp, impl_->d_x,
                         static_cast<int64_t>(q_len) * sp.n_embd, s);
  }

  kern::launch_g4_rmsnorm(impl_->d_x + sp.n_embd, impl_->d_output_norm, sp.rms_eps,
                          impl_->d_x_norm, eff_draft, sp.n_embd, s);
  impl_->hooks.lm_head_fn(impl_->d_x_norm, eff_draft, impl_->d_logits, s);
  if (sp.final_logit_softcap > 0.0f) {
    kern::launch_g4_softcap_inplace(
        impl_->d_logits, static_cast<int64_t>(eff_draft) * impl_->hooks.n_vocab, sp.final_logit_softcap, s);
  }
  return eff_draft;
}

void Gemma4DFlash::propose_block(int slot, int32_t root_token, int n_draft,
                                 std::vector<int32_t>& draft_out,
                                 bool want_logits, std::vector<float>* logits_out,
                                 cudaStream_t s) {
  draft_out.clear();
  const int eff_draft = propose_block_gpu_logits(slot, root_token, n_draft, s);
  if (eff_draft <= 0) return;
  kern::launch_g4_argmax_simple(impl_->d_logits, eff_draft, impl_->hooks.n_vocab, impl_->d_argmax, s);

  draft_out.resize(static_cast<size_t>(eff_draft));
  G4DF_CK(cudaMemcpyAsync(impl_->h_argmax_pin, impl_->d_argmax,
                          static_cast<size_t>(eff_draft) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  if (want_logits && logits_out) {
    logits_out->resize(static_cast<size_t>(eff_draft) * impl_->hooks.n_vocab);
    G4DF_CK(cudaMemcpyAsync(logits_out->data(), impl_->d_logits,
                            logits_out->size() * sizeof(float), cudaMemcpyDeviceToHost, s));
  }
  G4DF_CK(cudaStreamSynchronize(s));
  std::memcpy(draft_out.data(), impl_->h_argmax_pin, static_cast<size_t>(eff_draft) * sizeof(int32_t));
}

}  // namespace vx::gemma4
