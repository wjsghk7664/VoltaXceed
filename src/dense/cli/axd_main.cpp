#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arch/arch_hooks.h"
#include "cli/axd_cli.h"
#include "cli/bundle_hub.h"
#include "core/error.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/kv_mode.h"
#include "core/version.h"
#include "fitq/fitq_dense_model.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "gguf/gguf_writer.h"
#include "model/dense_model.h"
#include "model/engram_adapter.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "server/openai_server.h"
#include "spec/paged_attn_policy.h"
#include "tokenizer/tokenizer.h"

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#else
#include <signal.h>
#endif

#ifndef CX_DENSE_CLI_NAME
#define CX_DENSE_CLI_NAME "vx dense"
#endif

#if defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>
#include "cli/axd_kcheck.h"
#include "engine/hybrid_engine.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#include "quant/xq_encoder.h"
#include "spec/batch_scheduler.h"
#include "spec/dflash_policy.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace {

uint32_t parse_type_name(std::string_view s) {
  if (s == "FITQ_T2" || s == "T2" || s == "2.2") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
  if (s == "FITQ_T2P5" || s == "T2P5" || s == "2.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
  if (s == "FITQ_T3" || s == "T3" || s == "3.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  if (s == "FITQ_T3P5" || s == "T3P5" || s == "3.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  if (s == "FITQ_T4" || s == "T4" || s == "4.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  if (s == "FITQ_T5" || s == "T5" || s == "5.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  if (s == "VTQ_T2") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2);
  if (s == "VTQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5);
  if (s == "VTQ_T3") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  if (s == "VTQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  if (s == "VTQ_T4") return static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  if (s == "VTQ_T5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T5);
  if (s == "VXQ_T0P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T0P5);
  if (s == "VXQ_T1") return static_cast<uint32_t>(vx::GgmlType::VXQ_T1);
  if (s == "VXQ_T1P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T1P5);
  if (s == "VXQ_T2") return static_cast<uint32_t>(vx::GgmlType::VXQ_T2);
  if (s == "VXQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T2P5);
  if (s == "VXQ_T3") return static_cast<uint32_t>(vx::GgmlType::VXQ_T3);
  if (s == "VXQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T3P5);
  if (s == "VXQ_T4") return static_cast<uint32_t>(vx::GgmlType::VXQ_T4);
  if (s == "VXQ_T4P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T4P5);
  if (s == "VXQ_T5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T5);
  if (s == "VXQ_T5P5") return static_cast<uint32_t>(vx::GgmlType::VXQ_T5P5);
  if (s == "VXQ_T6") return static_cast<uint32_t>(vx::GgmlType::VXQ_T6);
  if (s == "VXQ_T4F" || s == "VXQ_T4_FAST") return static_cast<uint32_t>(vx::GgmlType::VXQ_T4F);
  if (s == "ATXQ_T0P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T0P5);
  if (s == "ATXQ_T1") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T1);
  if (s == "ATXQ_T1P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T1P5);
  if (s == "ATXQ_T2") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T2);
  if (s == "ATXQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T2P5);
  if (s == "ATXQ_T3") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T3);
  if (s == "ATXQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T3P5);
  if (s == "ATXQ_T4") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T4);
  if (s == "ATXQ_T4P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T4P5);
  if (s == "ATXQ_T5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T5);
  if (s == "ATXQ_T5P5") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T5P5);
  if (s == "ATXQ_T6") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T6);
  if (s == "ATXQ_T4F" || s == "ATXQ_T4_FAST") return static_cast<uint32_t>(vx::GgmlType::ATXQ_T4F);
  if (s == "TXQ_T1P5") return static_cast<uint32_t>(vx::GgmlType::TXQ_T1P5);
  if (s == "TXQ_T2") return static_cast<uint32_t>(vx::GgmlType::TXQ_T2);
  if (s == "TXQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::TXQ_T2P5);
  if (s == "TXQ_T3") return static_cast<uint32_t>(vx::GgmlType::TXQ_T3);
  if (s == "TXQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::TXQ_T3P5);
  if (s == "TXQ_T4") return static_cast<uint32_t>(vx::GgmlType::TXQ_T4);
  if (s == "KEEP" || s == "keep") return 0xFFFFFFFFu;
  if (s == "Q8_0") return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  if (s == "NVFP4" || s == "GGML_NVFP4") return static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  if (s == "MXFP4") return static_cast<uint32_t>(vx::GgmlType::MXFP4);
  if (s == "MXFP8") return static_cast<uint32_t>(vx::GgmlType::MXFP8);
  if (s == "F16") return static_cast<uint32_t>(vx::GgmlType::F16);
  if (s == "BF16") return static_cast<uint32_t>(vx::GgmlType::BF16);
  vx::fail("Unknown quantization type '{}' (expected FITQ_T2..T5, VTQ_T2..T5, NVFP4, MXFP4, MXFP8, Q8_0, F16, BF16)", s);
}

#if defined(AXD_HAVE_CUDA)
struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
};

// Reads a prompt (and optional `"json_schema"`) from a sparkDash JSON file or plain UTF-8 text file.
LoadedPrompt load_prompt_case(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  LoadedPrompt lp;
  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  lp.label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    lp.text = raw;
    return lp;
  }

  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  const axd::server::JsonValue* item = &root;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty() && items->arr[0].is_object()) {
    item = &items->arr[0];
  }
  const auto* pval = item->find("p");
  if (!pval || !pval->is_string()) pval = item->find("prompt");
  if (!pval || !pval->is_string()) pval = root.find("p");
  if (!pval || !pval->is_string()) pval = root.find("prompt");
  if (!pval || !pval->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
  lp.text = pval->str;

  const auto* js = item->find("json_schema");
  if (!js || !js->is_object()) js = root.find("json_schema");
  if (js && js->is_object()) {
    lp.json_schema = js->dump();
  }
  return lp;
}

std::vector<LoadedPrompt> load_prompt_items(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  const std::string base_label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    return {LoadedPrompt{base_label, raw, ""}};
  }
  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  std::string root_schema;
  if (const auto* rjs = root.find("json_schema"); rjs && rjs->is_object()) root_schema = rjs->dump();

  std::vector<LoadedPrompt> out;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty()) {
    for (size_t i = 0; i < items->arr.size(); ++i) {
      const auto& it = items->arr[i];
      if (!it.is_object()) continue;
      const auto* pval = it.find("p");
      if (!pval || !pval->is_string()) pval = it.find("prompt");
      if (!pval || !pval->is_string()) continue;
      LoadedPrompt lp;
      lp.label = base_label + "#" + std::to_string(i);
      lp.text = pval->str;
      if (const auto* js = it.find("json_schema"); js && js->is_object()) lp.json_schema = js->dump();
      else lp.json_schema = root_schema;
      out.push_back(std::move(lp));
    }
  }
  if (out.empty()) {
    out.push_back(load_prompt_case(path));
  }
  return out;
}
#endif  // AXD_HAVE_CUDA

std::vector<int> parse_int_csv(std::string_view csv) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view tok = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    if (!tok.empty()) out.push_back(std::stoi(std::string(tok)));
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

std::vector<double> parse_double_csv(std::string_view csv) {
  std::vector<double> out;
  bool is_auto = false;
  std::string err;
  if (!axd::cli::parse_tensor_split_flag(csv, out, is_auto, err)) {
    vx::fail("{}", err);
  }
  return out;
}

void fail_unknown_flag(std::string_view cmd, std::string_view flag, const std::vector<std::string>& known) {
  const std::string sug = axd::cli::suggest_closest_flag(flag, known);
  if (!sug.empty()) {
    vx::fail("{}: unknown argument '{}' (did you mean '{}'?)", cmd, flag, sug);
  }
  vx::fail("{}: unknown argument '{}' (run `{} --help`)", cmd, flag, cmd);
}

const char* getenv_vx_axd_vxd(const char* vx_name, const char* axd_name, const char* vxd_name = nullptr) {
  if (vx_name) {
    if (const char* v = std::getenv(vx_name); v && *v) return v;
  }
  if (axd_name) {
    if (const char* v = std::getenv(axd_name); v && *v) return v;
  }
  if (vxd_name) {
    if (const char* v = std::getenv(vxd_name); v && *v) return v;
  }
  return nullptr;
}

#if defined(AXD_HAVE_CUDA)

axd::cli::DiscoveredBundle resolve_cli_model_input(std::string& model_arg,
                                                   std::string& drafter_arg,
                                                   bool explicit_drafter,
                                                   bool no_drafter,
                                                   std::string& mmproj_path,
                                                   bool explicit_mmproj,
                                                   bool no_vision,
                                                   const std::filesystem::path& cache_dir = {}) {
  axd::cli::DiscoveredBundle b;
  if (model_arg.empty()) return b;

  const std::filesystem::path lp = vx::platform::utf8_path(model_arg);
  std::error_code ec;
  if (std::filesystem::exists(lp, ec)) {
    b = axd::cli::discover_local_bundle(
        lp, /*disable_drafter=*/(no_drafter || explicit_drafter),
        /*disable_vision=*/(no_vision || explicit_mmproj), cache_dir);
  } else {
    // Try local cache lookup by bundle ID first before hitting Hugging Face
    b = axd::cli::discover_local_bundle(
        lp, /*disable_drafter=*/(no_drafter || explicit_drafter),
        /*disable_vision=*/(no_vision || explicit_mmproj), cache_dir);
    if (b.model_path.empty()) {
      const auto spec = axd::cli::parse_hf_spec(model_arg);
      if (spec.valid) {
        axd::cli::PullOptions popts;
        popts.cache_dir = cache_dir;
        auto pr = axd::cli::pull_hf_model(model_arg, popts);
        if (!pr.ok) {
          vx::fail("Failed to pull '{}': {}", model_arg, pr.error);
        }
        b = std::move(pr.bundle);
        if (no_drafter) b.drafter_path.clear();
        if (no_vision) b.vision_path.clear();
      } else {
        vx::fail("Model path '{}' does not exist and is not a valid HuggingFace repo spec (use local path, directory, cached ID, or hf:org/repo[:quant])",
                 model_arg);
      }
    }
  }
  if (b.model_path.empty()) {
    vx::fail("No runnable .gguf, .fitq, or FITQ 2.0 model found at '{}'", model_arg);
  }

  model_arg = vx::platform::path_to_utf8(b.model_path);
  if (no_drafter) {
    drafter_arg = "none";
  } else if (!explicit_drafter && !b.drafter_path.empty()) {
    drafter_arg = vx::platform::path_to_utf8(b.drafter_path);
  }
  if (no_vision) {
    mmproj_path.clear();
  } else if (!explicit_mmproj && !b.vision_path.empty()) {
    mmproj_path = vx::platform::path_to_utf8(b.vision_path);
  }

  const std::string sz_str = axd::cli::format_bytes(b.total_bytes);
  const std::string d_note =
      (!no_drafter && !drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none")
          ? (" | drafter=" + vx::platform::path_to_utf8(vx::platform::utf8_path(drafter_arg).filename()))
          : std::string();
  const std::string v_note =
      (!no_vision && !mmproj_path.empty())
          ? (" | vision=" + vx::platform::path_to_utf8(vx::platform::utf8_path(mmproj_path).filename()))
          : std::string();
  std::printf("[BUNDLE] id='%s' | main=%s (%s%s)%s%s\n",
              b.model_id.c_str(),
              vx::platform::path_to_utf8(b.model_path.filename()).c_str(),
              sz_str.c_str(),
              b.is_fitq2 ? ", FITQ 2.0"
                         : (b.is_fitq ? ", FITQ"
                                      : (b.shard_count > 1 ? (", " + std::to_string(b.shard_count) + " shards").c_str() : "")),
              d_note.c_str(), v_note.c_str());
  return b;
}
// Rows per decoding step for an automatic --spec-m with a DFlash drafter; 0 = no rule for this GPU and model.
int auto_verify_rows(const axd::model::DenseModelSpec& m, const axd::plan::HardwareEnvelope& hw,
                     const axd::plan::SplitPlan& plan, size_t n_devices) {
  if (plan.opts.kv_xq_bits > 0 || plan.opts.kv_fp4 || plan.opts.kv_q4_fwht ||
      hw.cc_major != 7 || hw.cc_minor != 0 || n_devices > 1 ||
      plan.host_pinned_dma_bytes + plan.host_avx2_ram_bytes != 0 || m.layers.empty()) {
    return 0;
  }
  for (const auto& layer : m.layers) {
    const uint32_t types[] = {
        layer.eff_wq_type(), layer.eff_wk_type(), layer.eff_wv_type(), layer.eff_wgate_type(),
        layer.eff_wo_type(), layer.eff_ffn_gate_type(), layer.eff_ffn_up_type(), layer.eff_ffn_down_type()};
    for (const uint32_t type : types) {
      if (type != static_cast<uint32_t>(vx::GgmlType::Q4_K)) return 0;
    }
  }
  // With INT8 KV the direct verification path costs more than target-only decode.
  return axd::spec::dflash2::volta_q4k_tc(plan.opts.kv_fp8_or_q8)
             ? axd::spec::dflash2::kVoltaQ4kAutoRows : 1;
}

#endif  // AXD_HAVE_CUDA

void populate_dense_device_hints(axd::plan::PlanOptions& popts,
                                 const vx::probe::Result& pr,
                                 int fallback_device = -1) {
  popts.device_vram_free_bytes.clear();
  popts.device_hints.clear();
  std::vector<int> target_devs;
  if (!popts.devices.empty()) {
    target_devs = popts.devices;
  } else if (fallback_device >= 0) {
    target_devs.push_back(fallback_device);
  } else if (!pr.gpus.empty()) {
    target_devs.push_back(pr.gpus.front().index);
  }
  const bool fill_vram_vec = !popts.devices.empty();
  for (int d : target_devs) {
    const auto dh = axd::plan::envelope_from_probe(pr, d);
    if (fill_vram_vec) popts.device_vram_free_bytes.push_back(dh.vram_free_bytes);
    axd::plan::DeviceHint hint;
    hint.device = d;
    hint.name = dh.gpu_name;
    hint.cc_major = dh.cc_major;
    hint.cc_minor = dh.cc_minor;
    hint.is_wddm = dh.is_wddm;
    hint.vram_total_bytes = dh.vram_total_bytes;
    hint.vram_free_bytes = dh.vram_free_bytes;
    hint.gddr_bw_gbs = dh.gddr_bw_gbs;
    const vx::probe::GpuInfo* matched = nullptr;
    for (const auto& g : pr.gpus) {
      if (g.index == d) {
        matched = &g;
        break;
      }
    }
    if (!matched && d >= 0 && static_cast<size_t>(d) < pr.gpus.size()) {
      matched = &pr.gpus[static_cast<size_t>(d)];
    }
    if (!matched && pr.gpus.size() == 1) {
      matched = &pr.gpus[0];
    }
    if (matched) {
      hint.sm_count = matched->sm_count;
      if (!matched->name.empty()) hint.name = matched->name;
    }
#if defined(AXD_HAVE_CUDA)
    if (hint.sm_count <= 0 && d >= 0) {
      int sm = 0;
      if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, d) == cudaSuccess && sm > 0) {
        hint.sm_count = sm;
      } else {
        (void)cudaGetLastError();
      }
    }
#endif
    popts.device_hints.push_back(std::move(hint));
  }
}

void validate_gguf_tp_kv_fp4_or_fail(const axd::model::DenseModelSpec& mspec,
                                     const axd::plan::PlanOptions& popts,
                                     const char* tag) {
  const bool is_tp = (popts.tp_world > 1) ||
                     (popts.parallel_pref == axd::plan::ParallelPref::TensorParallel &&
                      (popts.devices.size() == 2 || popts.devices.size() == 4));
  const bool req_fp4 = popts.kv_fp4 || popts.kv_q4_fwht;
  if (!mspec.is_fitq_container() && is_tp && req_fp4) {
    const int eff_tp = (popts.tp_world > 1) ? popts.tp_world : static_cast<int>(popts.devices.size());
    vx::fail("[{}] --kv-fp4/--kv-q4 is not supported on GGUF TP={} "
             "(supported on single-GPU, --pp, and FITQ TP=2); use --kv-q8 or --kv-f16 instead",
             tag, eff_tp);
  }
}

int parse_prefill_chunk_cli_value(std::string_view val,
                                  const char* flag_name,
                                  int max_prefill_chunk = 8192) {
  return std::clamp(axd::cli::parse_strict_int_flag(val, flag_name),
                    32,
                    std::max(max_prefill_chunk, 8192));
}

#if defined(AXD_HAVE_CUDA)
std::vector<axd::model::LoraAdapter> load_lora_specs(const std::vector<std::string>& specs,
                                                     const axd::model::DenseModelSpec& model_spec) {
  std::vector<axd::model::LoraAdapter> out;
  out.reserve(specs.size());
  for (const auto& s : specs) {
    const auto parsed = axd::model::parse_lora_cli_arg(s);
    auto ad = axd::model::load_lora_gguf(vx::platform::utf8_path(parsed.path), model_spec, parsed.scale);
    std::printf("[LORA] Loaded '%s' (%zu layer-target pairs, alpha=%.2f, scale=%.3f)\n",
                parsed.path.c_str(), ad.pairs.size(), ad.alpha, ad.user_scale);
    out.push_back(std::move(ad));
  }
  return out;
}

std::shared_ptr<axd::model::EngramAdapter> load_cli_engram_adapter(const std::string& path,
                                                                   const axd::model::DenseModelSpec& mspec) {
  if (path.empty()) return nullptr;
  auto ad = axd::model::load_engram_vxeg(vx::platform::utf8_path(path), mspec);
  const uint64_t ram_bytes = ad->occ_bits.size() + ad->tables_fp16.size() * sizeof(uint16_t);
  const uint64_t vram_bytes = ad->estimate_vram_bytes(axd::engine::kPrefillChunkSize);
  std::printf("[ENGRAM] Loaded '%s' (layers=%zu, M=%d, d_h=%d, C=%d, alpha=%.3f, occ_fill=%.2f%%, RAM=%.1f MiB, VRAM=%.1f MiB/GPU)\n",
              path.c_str(), ad->layers.size(), ad->table_size, ad->per_hash_dim, ad->concat_dim,
              ad->alpha, ad->occupancy_fill_rate() * 100.0,
              ram_bytes / 1048576.0, vram_bytes / 1048576.0);
  return ad;
}

std::string resolve_draft_svd_head_path(const std::string& cli_arg,
                                        const std::string& model_path,
                                        bool is_fitq1_model,
                                        uint64_t* out_vram_extra = nullptr) {
  if (out_vram_extra) *out_vram_extra = 0;
  std::string raw = cli_arg;
  if (raw.empty()) {
    if (const char* env = std::getenv("AXD_DRAFT_SVD_HEAD"); env && *env) raw = env;
  }
  auto is_off = [](const std::string& s) {
    return s == "0" || s == "off" || s == "OFF" || s == "none" || s == "NONE" || s == "false" || s == "FALSE";
  };
  if (is_off(raw)) return {};

  std::string found;
  if (!raw.empty()) {
    std::error_code ec;
    if (std::filesystem::exists(vx::platform::utf8_path(raw), ec)) {
      found = raw;
    } else {
      std::fprintf(stderr, "[DFLASH-SVD] WARNING: --draft-svd-head '%s' not found; using full draft LM head\n",
                   raw.c_str());
    }
  } else if (is_fitq1_model && !model_path.empty()) {
    const auto parent = vx::platform::utf8_path(model_path).parent_path();
    for (const char* name : {"lmhead_svd512.bin", "lmhead_svd384.bin", "lmhead_svd256.bin"}) {
      const auto cand = parent / name;
      std::error_code ec;
      if (std::filesystem::exists(cand, ec)) {
        found = vx::platform::path_to_utf8(cand);
        break;
      }
    }
  }
  if (!found.empty() && out_vram_extra) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(vx::platform::utf8_path(found), ec);
    if (!ec && sz > 0) *out_vram_extra = static_cast<uint64_t>(sz) + (16ull << 20);
  }
  return found;
}
#endif  // AXD_HAVE_CUDA

void apply_kv_mode_str(std::string_view mode_str, bool& kv_q8, bool& kv_fp4, int* kv_xq_bits = nullptr) {
  std::string low(mode_str);
  for (char& c : low) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (low == "auto" || low == "int8" || low == "i8" || low == "q8" || low == "fp8" || low == "k16v8" ||
      low == "kv_int8" || low == "kv-int8" || low == "kv_i8" || low == "kv-i8" ||
      low == "kv_k16v8" || low == "kv-k16v8") {
    kv_fp4 = false;
    kv_q8 = true;
    if (kv_xq_bits) *kv_xq_bits = 0;
    return;
  }
  if (low == "fp16" || low == "f16" || low == "kv_fp16" || low == "kv-fp16" ||
      low == "kv_f16" || low == "kv-f16") {
    kv_fp4 = false;
    kv_q8 = false;
    if (kv_xq_bits) *kv_xq_bits = 0;
    return;
  }
  if (low == "q4" || low == "fp4" || low == "int4" || low == "i4" || low == "k8v4" ||
      low == "nvfp4" || low == "nvfp4-raw" || low == "nvfp4_raw" || low == "nvfp4-fwht" || low == "nvfp4_fwht" ||
      low == "kv_q4" || low == "kv-q4" || low == "kv_fp4" || low == "kv-fp4" ||
      low == "kv_int4" || low == "kv-int4" || low == "kv_k8v4" || low == "kv-k8v4") {
    kv_fp4 = true;
    kv_q8 = true;
    if (kv_xq_bits) *kv_xq_bits = 0;
    return;
  }
  if (low == "xq2" || low == "xq-kv2" || low == "xq_kv2" || low == "kv-xq2" || low == "kv_xq2") {
    kv_fp4 = false;
    kv_q8 = false;
    if (kv_xq_bits) *kv_xq_bits = 2;
    return;
  }
  if (low == "xq3" || low == "xq-kv3" || low == "xq_kv3" || low == "kv-xq3" || low == "kv_xq3") {
    kv_fp4 = false;
    kv_q8 = false;
    if (kv_xq_bits) *kv_xq_bits = 3;
    return;
  }
  if (low == "xq4" || low == "xq-kv4" || low == "xq_kv4" || low == "kv-xq4" || low == "kv_xq4") {
    kv_fp4 = false;
    kv_q8 = false;
    if (kv_xq_bits) *kv_xq_bits = 4;
    return;
  }
  vx::fail("invalid or unsupported --kv-mode '{}' (expected auto, fp16/f16, int8/i8/q8/fp8, fp4/q4/nvfp4, or xq2/xq3/xq4)",
           mode_str);
}

#if defined(AXD_HAVE_CUDA)
inline const char* dense_kv_mode_label(bool kv_q8, bool kv_fp4, int kv_xq_bits) noexcept {
  if (kv_xq_bits == 2) return "xq2";
  if (kv_xq_bits == 3) return "xq3";
  if (kv_xq_bits == 4) return "xq4";
  return kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16");
}
#endif

void warn_if_ctx_exceeds_train(const char* cmd_label, bool auto_ctx, int max_ctx,
                               const axd::model::DenseModelSpec& spec) {
  if (!auto_ctx && spec.ctx_train > 0 && max_ctx > spec.ctx_train) {
    std::fprintf(stderr,
                 "[%s] warning: explicit --ctx %d exceeds model trained context length (%d); "
                 "generation quality may degrade beyond %d tokens (use --ctx %d or --ctx auto).\n",
                 cmd_label, max_ctx, spec.ctx_train, spec.ctx_train, spec.ctx_train);
  }
}

struct DensePullPreset {
  const char* key;
  const char* repo;
  const char* desc;
};

static constexpr DensePullPreset kDensePullPresets[] = {
    {"muse-30b-fitq", "karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw", "Muse-Glimmer-1.5-30B FITQ 4.5bpw (24GB Full-VRAM)"},
    {"muse-30b-fitq-16g", "karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k", "Muse-Glimmer-1.5-30B FITQ 16G-32K (single 16GB Full-VRAM)"},
    {"muse-30b-uncensored-fitq", "karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw", "Muse-Glimmer-1.5-30B Uncensored FITQ 4.5bpw"},
    {"muse-30b-vtq", "karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw", "Muse-Glimmer-1.5-30B VTQ 4.1bpw (Volta/Blackwell Tensor Quant)"},
    {"muse-30b-uncensored-vtq", "karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ", "Muse-Glimmer-1.5-30B Uncensored VTQ"},
    {"muse-30b-nvfp4", "karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4", "Muse-Glimmer-1.5-30B NVFP4"},
    {"muse-30b-win16g", "karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ", "Muse-Glimmer-1.5-30B Win16G NVFP4-VTQ (16GB Blackwell)"},
    {"muse-30b-uncensored-win16g", "karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ", "Muse-Glimmer-1.5-30B Uncensored Win16G NVFP4-VTQ"},
    {"gemma4-12b-fitq", "karwin7664/AX-Gemma-4-12B-it-FITQ", "Gemma 4 12B-it FITQ (8-12GB Full-VRAM)"},
    {"gemma4-12b-uncensored-fitq", "karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ", "Gemma 4 12B-it Uncensored FITQ"},
    {"gemma4-12b-nvfp4", "karwin7664/BX-Gemma-4-12B-it-NVFP4", "Gemma 4 12B-it Blackwell NVFP4"},
    {"gemma4-12b-uncensored-nvfp4", "karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4", "Gemma 4 12B-it Uncensored Blackwell NVFP4"},
    {"gemma4-12b-vtq", "karwin7664/VX-Gemma-4-12B-it-VTQ", "Gemma 4 12B-it VTQ"},
    {"gemma4-31b-fitq", "karwin7664/AX-Gemma-4-31B-it-FITQ", "Gemma 4 31B-it FITQ (24GB Full-VRAM / 12-16GB 3-way offload)"},
    {"gemma4-31b-uncensored-fitq", "karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ", "Gemma 4 31B-it Uncensored FITQ"},
    {"gemma4-31b-nvfp4", "karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ", "Gemma 4 31B-it Blackwell NVFP4-VTQ"},
    {"gemma4-31b-uncensored-nvfp4", "karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ", "Gemma 4 31B-it Uncensored Blackwell NVFP4-VTQ"},
    {"gemma4-31b-vtq", "karwin7664/VX-Gemma-4-31B-it-VTQ", "Gemma 4 31B-it VTQ"},
    {"gemma4-31b-win16g", "karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ", "Gemma 4 31B Win16G DFlash-VTQ (16GB Blackwell)"},
    {"qwen3-32b-fitq", "karwin7664/AX-Qwen3-32B-FITQ", "Qwen3-32B Dense FITQ"},
    {"qwen3-32b-uncensored-fitq", "karwin7664/AX-Qwen3-32B-Uncensored-FITQ", "Qwen3-32B Uncensored Dense FITQ"},
    {"qwen3-32b-nvfp4", "karwin7664/BX-Qwen3-32B-NVFP4-VTQ", "Qwen3-32B Blackwell NVFP4-VTQ"},
    {"qwen3-32b-vtq", "karwin7664/VX-Qwen3-32B-VTQ", "Qwen3-32B VTQ"},
    {"llama33-70b-fitq", "karwin7664/AX-Llama-3.3-70B-Instruct-FITQ", "Llama-3.3-70B-Instruct Dense FITQ"},
    {"llama33-70b-uncensored-fitq", "karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ", "Llama-3.3-70B-Instruct Uncensored FITQ"},
    {"llama33-70b-nvfp4", "karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ", "Llama-3.3-70B-Instruct Blackwell NVFP4-VTQ"},
    {"llama33-70b-vtq", "karwin7664/VX-Llama-3.3-70B-Instruct-VTQ", "Llama-3.3-70B-Instruct VTQ"},
};

void print_dense_pull_presets() {
  std::printf("Curated %s Dense presets (use `%s pull <preset>` or `%s pull hf:<org>/<repo>[:quant]`):\n",
              CX_BRAND_NAME, CX_DENSE_CLI_NAME, CX_DENSE_CLI_NAME);
  for (const auto& p : kDensePullPresets) {
    std::printf("  %-28s -> %-56s  %s\n", p.key, p.repo, p.desc);
  }
}

bool parse_bool_literal(std::string_view sv, bool& out) {
  std::string lo;
  lo.reserve(sv.size());
  for (unsigned char ch : sv) lo.push_back(static_cast<char>(std::tolower(ch)));
  if (lo == "1" || lo == "true" || lo == "on" || lo == "yes") {
    out = true;
    return true;
  }
  if (lo == "0" || lo == "false" || lo == "off" || lo == "no") {
    out = false;
    return true;
  }
  return false;
}

bool parse_cfg_bool_true(std::string_view sv) {
  bool b = false;
  return parse_bool_literal(sv, b) && b;
}

bool parse_dense_bool_arg(std::string_view arg, std::string_view flag_name, bool& out_val) {
  if (arg == flag_name) {
    out_val = true;
    return true;
  }
  constexpr std::string_view kFalseSfx = "=false";
  if (arg.size() == flag_name.size() + kFalseSfx.size() &&
      arg.starts_with(flag_name) &&
      arg.substr(flag_name.size()) == kFalseSfx) {
    out_val = false;
    return true;
  }
  return false;
}

std::string normalize_dense_kv_mode_value(std::string_view val) {
  std::string lo;
  lo.reserve(val.size());
  for (unsigned char ch : val) {
    if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
      lo.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  if (vx::kv_mode_is_auto(val)) return "auto";
  if (lo == "fp8" || lo == "nvfp4-raw" || lo == "nvfp4_raw" ||
      lo == "nvfp4-fwht" || lo == "nvfp4_fwht") {
    return lo;
  }
  if (lo == "fp16" || lo == "f16" || lo == "kv_fp16" || lo == "kv-fp16" ||
      lo == "kv_f16" || lo == "kv-f16") {
    return "f16";
  }
  if (lo == "int8" || lo == "i8" || lo == "q8" || lo == "k16v8" ||
      lo == "kv_int8" || lo == "kv-int8" || lo == "kv_i8" || lo == "kv-i8" ||
      lo == "kv_k16v8" || lo == "kv-k16v8") {
    return "i8";
  }
  if (lo == "q4" || lo == "fp4" || lo == "int4" || lo == "i4" || lo == "k8v4" ||
      lo == "nvfp4" || lo == "kv_q4" || lo == "kv-q4" || lo == "kv_fp4" || lo == "kv-fp4" ||
      lo == "kv_int4" || lo == "kv-int4" || lo == "kv_k8v4" || lo == "kv-k8v4") {
    return "q4";
  }
  if (lo == "xq2" || lo == "xq-kv2" || lo == "xq_kv2" || lo == "kv-xq2" || lo == "kv_xq2") return "xq2";
  if (lo == "xq3" || lo == "xq-kv3" || lo == "xq_kv3" || lo == "kv-xq3" || lo == "kv_xq3") return "xq3";
  if (lo == "xq4" || lo == "xq-kv4" || lo == "xq_kv4" || lo == "kv-xq4" || lo == "kv_xq4") return "xq4";
  if (const auto parsed = vx::parse_kv_mode(val); parsed.has_value()) {
    switch (*parsed) {
      case vx::KvMode::F16: return "f16";
      case vx::KvMode::Int8:
      case vx::KvMode::K16V8: return "i8";
      case vx::KvMode::Q4:
      case vx::KvMode::K8V4: return "q4";
      case vx::KvMode::F32:
      case vx::KvMode::K32V16: return {};  // Unified-only KV modes.
    }
  }
  return {};
}

std::string canonicalize_dense_opt_key(std::string_view k) {
  if (k == "alias" || k == "model-id") return "model-id";
  if (k == "cors-origin" || k == "cors-allow-origin") return "cors-allow-origin";
  if (k == "ctx" || k == "max-context") return "ctx";
  if (k == "max-slots" || k == "slots" || k == "requests") return "max-slots";
  if (k == "kv" || k == "kv-mode") return "kv-mode";
  if (k == "devices" || k == "stages") return "devices";
  if (k == "gpu-share" || k == "tensor-split") return "gpu-share";
  if (k == "http-max-body-mib" || k == "payload-max-mib") return "http-max-body-mib";
  if (k == "unlock-concurrency" || k == "max-slots-unlock") return "unlock-concurrency";
  if (k == "dflash" || k == "drafter") return "drafter";
  if (k == "temp" || k == "temperature") return "temp";
  if (k == "chat-template" || k == "template") return "template";
  if (k == "paged-kv-tokens" || k == "kv-pool-tokens") return "paged-kv-tokens";
  if (k == "prefill-chunk" || k == "chunked-prefill") return "prefill-chunk";
  if (k == "vram-margin-mb" || k == "wddm-margin-mib") return "vram-margin-mb";
  if (k == "vision-tokens" || k == "max-soft-tokens") return "vision-tokens";
  return std::string(k);
}

bool is_kv_bool_flag(std::string_view key, std::string& out_norm) {
  if (key == "kv-f16") { out_norm = "f16"; return true; }
  if (key == "kv-q8") { out_norm = "i8"; return true; }
  if (key == "kv-nvfp4-raw") { out_norm = "nvfp4-raw"; return true; }
  if (key == "kv-fp4" || key == "kv-q4" || key == "kv-nvfp4") { out_norm = "q4"; return true; }
  if (key == "kv-xq2") { out_norm = "xq2"; return true; }
  if (key == "kv-xq3") { out_norm = "xq3"; return true; }
  if (key == "kv-xq4") { out_norm = "xq4"; return true; }
  return false;
}

std::unordered_set<std::string> collect_explicit_cli_keys(
    int argc, char** argv, const std::unordered_set<std::string_view>& val_flags) {
  std::unordered_set<std::string> out;
  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i] ? std::string_view(argv[i]) : std::string_view();
    if (a.empty()) continue;
    if (!a.starts_with("--")) {
      if (a[0] != '-') out.insert("model");
      continue;
    }
    if (a == "--tp") {
      out.insert("tp");
      if (i + 1 < argc && argv[i + 1] && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') {
        ++i;
      }
      continue;
    }
    const size_t eq = a.find('=');
    const std::string_view key = (eq == std::string_view::npos) ? a.substr(2) : a.substr(2, eq - 2);
    const bool is_false = (eq != std::string_view::npos && a.substr(eq + 1) == "false");
    std::string kv_norm;
    if (is_kv_bool_flag(key, kv_norm)) {
      if (!is_false) out.insert("kv-mode");
      else out.insert(std::string(key));
      continue;
    }
    out.insert(canonicalize_dense_opt_key(key));
    if (eq == std::string_view::npos && val_flags.count(key) > 0 && i + 1 < argc) {
      ++i;
    }
  }
  return out;
}

// Single source of truth for order-independent `--mode` & `--kv` resolution (Stage 2).
bool resolve_dense_mode_and_kv(std::string_view mode_str,
                               bool mode_from_cli,
                               std::string_view explicit_kv_norm,
                               std::string_view explicit_kv_raw,
                               bool kv_from_cli,
                               bool& out_exact_fp32,
                               bool& out_no_relax,
                               std::string& out_final_kv,
                               std::string& out_error) {
  out_exact_fp32 = false;
  out_no_relax = false;
  out_final_kv.clear();
  out_error.clear();
  if (mode_str.empty() || mode_str == "default") {
    if (!explicit_kv_norm.empty()) out_final_kv = std::string(explicit_kv_norm);
    return true;
  }
  if (mode_str == "lossless") {
    out_no_relax = true;
    if (!explicit_kv_norm.empty()) out_final_kv = std::string(explicit_kv_norm);
    return true;
  }
  if (mode_str == "exact") {
    out_no_relax = true;
    out_exact_fp32 = true;
    if (!explicit_kv_norm.empty() && explicit_kv_norm != "f16" && explicit_kv_norm != "auto") {
      if (kv_from_cli || !mode_from_cli) {
        const std::string_view lbl = explicit_kv_raw.empty() ? explicit_kv_norm : explicit_kv_raw;
        out_error = "--mode exact requires FP16 KV cache and conflicts with --kv " + std::string(lbl);
        return false;
      }
    }
    out_final_kv = "f16";
    return true;
  }
  out_error = "unsupported --mode '" + std::string(mode_str) + "' (expected default, lossless, or exact)";
  return false;
}

void normalize_dense_argv(int argc, char** argv, std::vector<std::string>& storage, std::vector<char*>& out_argv) {
  static const std::unordered_set<std::string_view> kBoolFlags = {
      "no-drafter", "no-vision", "no-relax", "paged-kv", "pp", "allow-unauthenticated",
      "allow-local-images", "allow-remote-images", "exact-fp32", "unlock-concurrency",
      "max-slots-unlock", "kv-q8", "kv-f16", "kv-fp4", "kv-q4", "kv-nvfp4", "kv-nvfp4-raw",
      "kv-xq2", "kv-xq3", "kv-xq4",
      "no-verify", "force", "quiet", "json", "list", "chat", "no-chat", "no-dma", "no-cpu",
      "verify-parity"};
  const std::string_view cmd = (argc >= 2 && argv[1]) ? std::string_view(argv[1]) : std::string_view();
  const bool preserve_false_bool =
      (cmd == "serve" || cmd == "server" || cmd == "chat" || cmd == "repl" ||
       cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill" ||
       cmd == "bench-serve" || cmd == "serve-bench");
  storage.clear();
  storage.reserve(static_cast<size_t>(argc) * 2);
  for (int i = 0; i < argc; ++i) {
    std::string_view a = argv[i] ? std::string_view(argv[i]) : std::string_view();
    if (i >= 2 && a.starts_with("--")) {
      const size_t eq = a.find('=');
      if (eq != std::string_view::npos) {
        const std::string_view key = a.substr(2, eq - 2);
        const std::string_view val = a.substr(eq + 1);
        if (kBoolFlags.count(key) > 0) {
          bool bval = false;
          if (!parse_bool_literal(val, bval)) {
            vx::fail("--{}: invalid boolean value '{}' (expected 1|0|true|false|on|off)", key, val);
          }
          if (bval) {
            storage.push_back("--" + std::string(key));
          } else if (preserve_false_bool) {
            // Preserve explicit `=false` so CLI overrides `--config` truthy values (P1-1).
            storage.push_back("--" + std::string(key) + "=false");
          }
          continue;
        }
        storage.push_back("--" + std::string(key));
        storage.push_back(std::string(val));
        continue;
      }
    }
    storage.push_back(std::string(a));
  }
  out_argv.clear();
  out_argv.reserve(storage.size() + 1);
  for (auto& s : storage) out_argv.push_back(s.data());
  out_argv.push_back(nullptr);
}

[[maybe_unused]] int parse_dflash_slots_arg(std::string_view v, const char* flag_name) {
  std::string low(v);
  for (char& c : low) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (low == "auto") return 0;
  if (low == "off" || low == "none" || low == "0") return -1;
  const int n = axd::cli::parse_strict_int_flag(v, flag_name);
  if (n < 1 || n > 16) vx::fail("{}: expected auto, off, or 1..16 (got '{}')", flag_name, v);
  return n;
}

// Parses `--tp [1|2|4]`. Returns explicit width (1/2/4) if provided, or 0 for bare `--tp`.
int parse_tp_cli_flag(int& i, int argc, char** argv, axd::plan::ParallelPref& pref) {
  if (i + 1 < argc) {
    const std::string_view nxt = argv[i + 1];
    if (!nxt.empty() && nxt[0] >= '0' && nxt[0] <= '9') {
      const int w = axd::cli::parse_strict_int_flag(nxt, "--tp");
      if (w != 1 && w != 2 && w != 4) {
        vx::fail("--tp: expected 1, 2, or 4 (got {})", w);
      }
      ++i;
      pref = (w > 1) ? axd::plan::ParallelPref::TensorParallel : axd::plan::ParallelPref::Auto;
      return w;
    }
  }
  pref = axd::plan::ParallelPref::TensorParallel;
  return 0;
}

struct DenseServeParsedArgs {
  std::string model_path;
  std::string drafter_arg = "suffix";
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::filesystem::path cache_dir;
  std::vector<std::filesystem::path> models_dirs;
  std::string host = "127.0.0.1";
  int port_int = 8080;
  std::string model_id;
  std::string api_key;
  std::string cors_origin;
  std::string reasoning_replay = "auto";
  bool allow_local_images = false;
  bool allow_remote_images = false;
  bool allow_unauthenticated = false;
  size_t max_http_body_bytes = 64u << 20;
  size_t max_pending_jobs = 0;
  int models_max = 1;
  float default_relax_r = 0.0f;
  float default_relax_r_prose = 0.0f;
  int default_spec_window = 16;
  int prefill_chunk = 0;
  int tp_world_req = 0;
  int device = 0;
  std::vector<int> devices_list;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<double> gpu_share;
  int max_ctx = 4096;
  bool auto_ctx = true;
  int max_slots = 1;
  bool exact_fp32 = false;
  std::optional<bool> explicit_exact_fp32;
  std::optional<bool> explicit_no_relax;
  bool explicit_kv_cli = false;
  int paged_kv_tokens = 0;
  std::optional<bool> paged_kv_override;
  int dflash_slots = 0;
  bool unlock_concurrency = false;
  int threads = 0;
  int spec_m = 0;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool vram_margin_explicit = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  std::vector<std::string> lora_specs;
  std::string draft_svd_head_arg;
  std::string engram_adapter_path;
  std::string vision_mode_str;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  bool explicit_alias = false;
};

DenseServeParsedArgs parse_dense_serve_cli_args(int argc,
                                                char** argv,
                                                int max_batch_slots,
                                                int max_prefill_chunk,
                                                bool read_env) {
  static const std::unordered_set<std::string_view> kServeValFlags = {
      "config", "cache-dir", "model", "drafter", "dflash", "draft-svd-head", "mmproj",
      "models-dir", "models-max", "vision-mode", "vision-vram-layers", "vision-tokens",
      "max-soft-tokens", "http-max-body-mib", "payload-max-mib", "max-pending-jobs",
      "host", "port", "model-id", "alias", "api-key", "cors-origin", "cors-allow-origin",
      "reasoning-replay", "ctx", "max-context", "max-slots", "slots", "requests",
      "paged-kv-tokens", "kv-pool-tokens", "prefill-chunk", "chunked-prefill",
      "dflash-slots", "device", "devices", "stages", "parallel", "tp-link",
      "gpu-share", "tensor-split", "lora", "engram-adapter", "threads", "spec-m",
      "relax", "relax-prose", "geglu-skip", "dma-ratio", "wddm-margin-mib",
      "vram-margin-mb", "kv-mode", "kv", "mode"};

  DenseServeParsedArgs out;
  out.prefill_chunk = 0;  // 0 = auto (target.max_batch_tokens()); explicit --prefill-chunk N is honored directly

  std::string config_path;
  if (read_env) {
    if (const char* ec = getenv_vx_axd_vxd("VX_CONFIG", "AXD_CONFIG", "VXD_CONFIG")) config_path = ec;
  }
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i] ? std::string_view(argv[i]) : std::string_view();
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  // Collect canonicalized CLI explicit keys BEFORE merging `--config` so CLI flags (including `=false`)
  // are never overwritten by `--config` defaults (P1-1).
  const std::unordered_set<std::string> explicit_keys =
      collect_explicit_cli_keys(argc, argv, kServeValFlags);

  std::string requested_mode;
  bool mode_from_cli = false;
  std::string explicit_kv_norm;
  std::string explicit_kv_raw;
  bool kv_from_cli = false;
  bool explicit_relax_prose = false;
  bool cli_positional_model_seen = false;
  bool cli_explicit_drafter = false;
  bool cli_explicit_mmproj = false;

  // 1. Optional TOML/JSON config file (lowest priority: CLI > env > config)
  if (!config_path.empty()) {
    std::map<std::string, std::string> kv;
    std::string cfg_err;
    if (!axd::cli::load_config_file(vx::platform::utf8_path(config_path), kv, cfg_err)) {
      vx::fail("vx dense serve: {}", cfg_err);
    }
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    auto get_k2 = [&](const char* k1, const char* k2) -> std::string {
      if (auto v = get_k(k1); !v.empty()) return v;
      return get_k(k2);
    };
    if (!explicit_keys.count("model")) {
      if (auto v = get_k("model"); !v.empty()) out.model_path = v;
    }
    if (!explicit_keys.count("drafter")) {
      if (auto v = get_k2("drafter", "dflash"); !v.empty()) {
        out.drafter_arg = v;
        out.explicit_drafter = true;
        out.no_drafter = (v == "none");
      }
    }
    if (!explicit_keys.count("no-drafter") && !explicit_keys.count("drafter")) {
      if (auto v = get_k("no-drafter"); parse_cfg_bool_true(v)) {
        out.no_drafter = true;
        out.drafter_arg = "none";
        out.explicit_drafter = true;
      }
    }
    if (!explicit_keys.count("mmproj")) {
      if (auto v = get_k("mmproj"); !v.empty()) {
        out.mmproj_path = v;
        out.explicit_mmproj = true;
        out.no_vision = false;
      }
    }
    if (!explicit_keys.count("no-vision") && !explicit_keys.count("mmproj")) {
      if (auto v = get_k("no-vision"); parse_cfg_bool_true(v)) {
        out.no_vision = true;
        out.mmproj_path.clear();
        out.explicit_mmproj = true;
      }
    }
    if (!explicit_keys.count("host")) {
      if (auto v = get_k("host"); !v.empty()) out.host = v;
    }
    if (!explicit_keys.count("port")) {
      if (auto v = get_k("port"); !v.empty()) out.port_int = axd::cli::parse_strict_int_flag(v, "config:port");
    }
    if (!explicit_keys.count("model-id")) {
      if (auto v = get_k2("model-id", "alias"); !v.empty()) {
        out.model_id = v;
        out.explicit_alias = true;
      }
    }
    if (!explicit_keys.count("api-key")) {
      if (auto v = get_k("api-key"); !v.empty()) out.api_key = v;
    }
    if (!explicit_keys.count("allow-unauthenticated")) {
      if (auto v = get_k("allow-unauthenticated"); parse_cfg_bool_true(v)) out.allow_unauthenticated = true;
    }
    if (!explicit_keys.count("allow-local-images")) {
      if (auto v = get_k("allow-local-images"); parse_cfg_bool_true(v)) out.allow_local_images = true;
    }
    if (!explicit_keys.count("allow-remote-images")) {
      if (auto v = get_k("allow-remote-images"); parse_cfg_bool_true(v)) out.allow_remote_images = true;
    }
    if (!explicit_keys.count("no-relax")) {
      if (auto v = get_k("no-relax"); parse_cfg_bool_true(v)) {
        out.default_relax_r = 0.0f;
        out.default_relax_r_prose = 0.0f;
      }
    }
    if (!explicit_keys.count("exact-fp32")) {
      if (auto v = get_k("exact-fp32"); parse_cfg_bool_true(v)) out.exact_fp32 = true;
    }
    if (!explicit_keys.count("paged-kv")) {
      if (auto v = get_k("paged-kv"); !v.empty()) {
        bool bv = false;
        if (!parse_bool_literal(v, bv)) {
          vx::fail("config:paged-kv: invalid boolean value '{}'", v);
        }
        out.paged_kv_override = bv;
      }
    }
    if (!explicit_keys.count("prefill-chunk")) {
      if (auto v = get_k2("prefill-chunk", "chunked-prefill"); !v.empty()) {
        out.prefill_chunk = parse_prefill_chunk_cli_value(v, "config:prefill-chunk", max_prefill_chunk);
      }
    }
    if (!explicit_keys.count("unlock-concurrency")) {
      if (auto v = get_k2("unlock-concurrency", "max-slots-unlock"); parse_cfg_bool_true(v)) {
        out.unlock_concurrency = true;
      }
    }
    if (!explicit_keys.count("http-max-body-mib")) {
      if (auto v = get_k2("http-max-body-mib", "payload-max-mib"); !v.empty()) {
        const int mib = axd::cli::parse_strict_int_flag(v, "config:http-max-body-mib");
        if (mib < 1 || mib > 4096) vx::fail("config:http-max-body-mib {}: expected in [1, 4096]", mib);
        out.max_http_body_bytes = static_cast<size_t>(mib) << 20;
      }
    }
    if (!explicit_keys.count("max-pending-jobs")) {
      if (auto v = get_k("max-pending-jobs"); !v.empty()) {
        const int mpj = axd::cli::parse_strict_int_flag(v, "config:max-pending-jobs");
        if (mpj < 0) vx::fail("config:max-pending-jobs must be >= 0");
        out.max_pending_jobs = static_cast<size_t>(mpj);
      }
    }
    if (!explicit_keys.count("cors-allow-origin")) {
      if (auto v = get_k2("cors-allow-origin", "cors-origin"); !v.empty()) out.cors_origin = v;
    }
    if (!explicit_keys.count("reasoning-replay")) {
      if (auto v = get_k("reasoning-replay"); !v.empty()) out.reasoning_replay = v;
    }
    if (!explicit_keys.count("ctx")) {
      if (auto v = get_k2("ctx", "max-context"); !v.empty()) {
        std::string err;
        if (!axd::cli::parse_ctx_flag(v, out.max_ctx, out.auto_ctx, err)) vx::fail("config:ctx: {}", err);
      }
    }
    if (!explicit_keys.count("max-slots")) {
      std::string v = get_k("max-slots");
      if (v.empty()) v = get_k("slots");
      if (v.empty()) v = get_k("requests");
      if (!v.empty()) {
        out.max_slots = std::clamp(axd::cli::parse_strict_int_flag(v, "config:max-slots"), 1, max_batch_slots);
      }
    }
    if (!explicit_keys.count("kv-mode")) {
      if (auto v = get_k2("kv-mode", "kv"); !v.empty()) {
        const std::string norm = normalize_dense_kv_mode_value(v);
        if (norm.empty()) {
          vx::fail("config:kv-mode: invalid or unsupported '{}' (expected auto, fp16/f16, int8/i8/q8/fp8, or fp4/q4/int4/nvfp4)", v);
        }
        explicit_kv_norm = norm;
        explicit_kv_raw = v;
      }
    }
    if (!explicit_keys.count("mode")) {
      if (auto v = get_k("mode"); !v.empty()) requested_mode = v;
    }
    if (!explicit_keys.count("device") && !explicit_keys.count("devices")) {
      if (auto v = get_k("device"); !v.empty()) {
        out.device = axd::cli::parse_strict_int_flag(v, "config:device");
        out.devices_list.clear();
      }
    }
    if (!explicit_keys.count("devices")) {
      if (auto v = get_k2("devices", "stages"); !v.empty() && v != "auto" && v != "AUTO") {
        out.devices_list = parse_int_csv(v);
      }
    }
    if (!explicit_keys.count("gpu-share")) {
      if (auto v = get_k2("gpu-share", "tensor-split"); !v.empty()) out.gpu_share = parse_double_csv(v);
    }
    if (!explicit_keys.count("models-dir")) {
      if (auto v = get_k("models-dir"); !v.empty()) out.models_dirs.push_back(vx::platform::utf8_path(v));
    }
  }

  // 2. Environment variables (override config; CLI flags override env)
  if (read_env) {
    if (const char* v = getenv_vx_axd_vxd("VX_MODEL", "AXD_MODEL", "VXD_MODEL")) out.model_path = v;
    if (const char* v = getenv_vx_axd_vxd("VX_HOST", "AXD_HOST", "VXD_HOST")) out.host = v;
    if (const char* v = getenv_vx_axd_vxd("VX_PORT", "AXD_PORT", "VXD_PORT")) {
      out.port_int = axd::cli::parse_strict_int_flag(v, "VX_PORT");
    }
    if (const char* v = getenv_vx_axd_vxd("VX_API_KEY", "AXD_API_KEY", "VXD_API_KEY")) out.api_key = v;
    if (const char* v = getenv_vx_axd_vxd("VX_CORS_ORIGIN", "AXD_CORS_ORIGIN", "VXD_CORS_ORIGIN")) {
      out.cors_origin = v;
    }
    if (const char* v = getenv_vx_axd_vxd("VX_CTX", "AXD_CTX", "VXD_CTX")) {
      std::string err;
      if (!axd::cli::parse_ctx_flag(v, out.max_ctx, out.auto_ctx, err)) vx::fail("VX_CTX: {}", err);
    }
    if (const char* v = getenv_vx_axd_vxd("VX_MODELS_DIR", "AXD_MODELS_DIR", "VXD_MODELS_DIR")) {
      out.models_dirs.push_back(vx::platform::utf8_path(v));
    }
  }

  // 3. CLI arguments (highest priority; preserves explicit `=false` overrides)
  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i] ? std::string_view(argv[i]) : std::string_view();
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    bool bval = false;
    if (a == "--config") { (void)next(); }
    else if (a == "--cache-dir") out.cache_dir = vx::platform::utf8_path(std::string(next()));
    else if (a == "--model") out.model_path = std::string(next());
    else if (a == "--drafter" || a == "--dflash") {
      out.drafter_arg = std::string(next());
      out.explicit_drafter = true;
      cli_explicit_drafter = true;
      out.no_drafter = (out.drafter_arg == "none");
    }
    else if (a == "--draft-svd-head") out.draft_svd_head_arg = std::string(next());
    else if (parse_dense_bool_arg(a, "--no-drafter", bval)) {
      if (bval) {
        out.no_drafter = true;
        out.drafter_arg = "none";
        out.explicit_drafter = true;
      } else {
        out.no_drafter = false;
        if (!cli_explicit_drafter && out.drafter_arg == "none") {
          out.drafter_arg = "suffix";
          out.explicit_drafter = false;
        }
      }
    }
    else if (a == "--mmproj") {
      out.mmproj_path = std::string(next());
      out.explicit_mmproj = true;
      cli_explicit_mmproj = true;
      out.no_vision = out.mmproj_path.empty();
    }
    else if (parse_dense_bool_arg(a, "--no-vision", bval)) {
      if (bval) {
        out.no_vision = true;
        out.mmproj_path.clear();
        out.explicit_mmproj = true;
      } else {
        out.no_vision = false;
        if (!cli_explicit_mmproj && out.mmproj_path.empty()) {
          out.explicit_mmproj = false;
        }
      }
    }
    else if (a == "--models-dir") out.models_dirs.push_back(vx::platform::utf8_path(std::string(next())));
    else if (a == "--models-max") {
      const int mm = axd::cli::parse_strict_int_flag(next(), "--models-max");
      if (mm != 1) {
        vx::fail("vx dense serve: --models-max {} is unsupported (Router Mode currently supports 1 resident GPU model at a time with automatic VRAM drain/hot-swap)", mm);
      }
      out.models_max = 1;
    }
    else if (a == "--vision-mode") out.vision_mode_str = std::string(next());
    else if (a == "--vision-vram-layers") out.vision_vram_layers = axd::cli::parse_strict_int_flag(next(), "--vision-vram-layers");
    else if (a == "--vision-tokens" || a == "--max-soft-tokens") out.vision_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), "--vision-tokens"));
    else if (parse_dense_bool_arg(a, "--allow-local-images", bval)) out.allow_local_images = bval;
    else if (parse_dense_bool_arg(a, "--allow-remote-images", bval)) out.allow_remote_images = bval;
    else if (parse_dense_bool_arg(a, "--allow-unauthenticated", bval)) out.allow_unauthenticated = bval;
    else if (a == "--http-max-body-mib" || a == "--payload-max-mib") {
      const int mib = axd::cli::parse_strict_int_flag(next(), std::string(a).c_str());
      if (mib < 1 || mib > 4096) vx::fail("vx dense serve: {} {} out of range [1, 4096]", a, mib);
      out.max_http_body_bytes = static_cast<size_t>(mib) << 20;
    }
    else if (a == "--max-pending-jobs") {
      const int mpj = axd::cli::parse_strict_int_flag(next(), "--max-pending-jobs");
      if (mpj < 0) vx::fail("vx dense serve: --max-pending-jobs must be >= 0");
      out.max_pending_jobs = static_cast<size_t>(mpj);
    }
    else if (a == "--host") out.host = std::string(next());
    else if (a == "--port") out.port_int = axd::cli::parse_strict_int_flag(next(), "--port");
    else if (a == "--model-id" || a == "--alias") { out.model_id = std::string(next()); out.explicit_alias = true; }
    else if (a == "--api-key") out.api_key = std::string(next());
    else if (a == "--cors-origin" || a == "--cors-allow-origin") out.cors_origin = std::string(next());
    else if (a == "--reasoning-replay") out.reasoning_replay = std::string(next());
    else if (a == "--ctx" || a == "--max-context") {
      std::string err;
      if (!axd::cli::parse_ctx_flag(next(), out.max_ctx, out.auto_ctx, err)) vx::fail("vx dense serve: {}", err);
    }
    else if (a == "--max-slots" || a == "--slots" || a == "--requests") {
      out.max_slots = std::clamp(axd::cli::parse_strict_int_flag(next(), "--max-slots"), 1, max_batch_slots);
    }
    else if (parse_dense_bool_arg(a, "--unlock-concurrency", bval) ||
             parse_dense_bool_arg(a, "--max-slots-unlock", bval)) {
      out.unlock_concurrency = bval;
    }
    else if (parse_dense_bool_arg(a, "--paged-kv", bval)) {
      out.paged_kv_override = bval;
    }
    else if (a == "--paged-kv-tokens" || a == "--kv-pool-tokens") {
      out.paged_kv_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), std::string(a).c_str()));
    }
    else if (a == "--prefill-chunk" || a == "--chunked-prefill") {
      out.prefill_chunk = parse_prefill_chunk_cli_value(next(), std::string(a).c_str(), max_prefill_chunk);
    }
    else if (a == "--dflash-slots") {
      out.dflash_slots = parse_dflash_slots_arg(next(), "--dflash-slots");
      if (out.dflash_slots < 0) { out.no_drafter = true; out.drafter_arg = "none"; out.explicit_drafter = true; }
    }
    else if (a == "--device") { out.device = axd::cli::parse_strict_int_flag(next(), "--device"); out.devices_list.clear(); }
    else if (a == "--devices" || a == "--stages") {
      const std::string_view dv = next();
      if (dv != "auto" && dv != "AUTO") out.devices_list = parse_int_csv(dv);
    }
    else if (a == "--parallel") out.parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (parse_dense_bool_arg(a, "--pp", bval)) {
      if (bval) out.parallel_pref = axd::plan::ParallelPref::Pipeline;
      else if (out.parallel_pref == axd::plan::ParallelPref::Pipeline) out.parallel_pref = axd::plan::ParallelPref::Auto;
    }
    else if (a == "--tp") out.tp_world_req = parse_tp_cli_flag(i, argc, argv, out.parallel_pref);
    else if (a == "--tp-link") out.tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--gpu-share" || a == "--tensor-split") out.gpu_share = parse_double_csv(next());
    else if (a == "--lora") out.lora_specs.push_back(std::string(next()));
    else if (a == "--engram-adapter") out.engram_adapter_path = std::string(next());
    else if (a == "--threads") out.threads = axd::cli::parse_strict_int_flag(next(), "--threads");
    else if (a == "--spec-m") out.spec_m = axd::cli::parse_strict_int_flag(next(), "--spec-m");
    else if (a == "--relax") {
      out.default_relax_r = static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--relax"));
      out.explicit_no_relax = (out.default_relax_r <= 0.0f);
      if (!explicit_relax_prose && out.default_relax_r <= 0.0f) out.default_relax_r_prose = 0.0f;
    } else if (a == "--relax-prose") {
      out.default_relax_r_prose = static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--relax-prose"));
      explicit_relax_prose = true;
      if (out.default_relax_r_prose > 0.0f && !out.explicit_no_relax.has_value()) {
        out.explicit_no_relax = false;
      }
    } else if (parse_dense_bool_arg(a, "--no-relax", bval)) {
      out.explicit_no_relax = bval;
      if (bval) {
        out.default_relax_r = 0.0f;
        out.default_relax_r_prose = 0.0f;
      }
    }
    else if (parse_dense_bool_arg(a, "--exact-fp32", bval)) {
      out.exact_fp32 = bval;
      out.explicit_exact_fp32 = bval;
    }
    else if (a == "--mode") {
      requested_mode = std::string(next());
      mode_from_cli = true;
    }
    else if (a == "--geglu-skip") out.geglu_skip = axd::cli::parse_strict_double_flag(next(), "--geglu-skip");
    else if (a == "--dma-ratio") out.dma_ratio = axd::cli::parse_strict_double_flag(next(), "--dma-ratio");
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      out.vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
      out.vram_margin_explicit = true;
    }
    else if (parse_dense_bool_arg(a, "--kv-q8", bval)) {
      if (bval) { explicit_kv_norm = "i8"; explicit_kv_raw = "kv-q8"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-f16", bval)) {
      if (bval) { explicit_kv_norm = "f16"; explicit_kv_raw = "kv-f16"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-fp4", bval) || parse_dense_bool_arg(a, "--kv-q4", bval) ||
             parse_dense_bool_arg(a, "--kv-nvfp4", bval) || parse_dense_bool_arg(a, "--kv-nvfp4-raw", bval)) {
      if (bval) {
        explicit_kv_norm = (a == "--kv-nvfp4-raw") ? "nvfp4-raw" : "q4";
        explicit_kv_raw = std::string(a.substr(2));
        kv_from_cli = true;
      }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq2", bval)) {
      if (bval) { explicit_kv_norm = "xq2"; explicit_kv_raw = "kv-xq2"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq3", bval)) {
      if (bval) { explicit_kv_norm = "xq3"; explicit_kv_raw = "kv-xq3"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq4", bval)) {
      if (bval) { explicit_kv_norm = "xq4"; explicit_kv_raw = "kv-xq4"; kv_from_cli = true; }
    }
    else if (a == "--kv-mode" || a == "--kv") {
      const std::string_view raw_kv = next();
      const std::string norm = normalize_dense_kv_mode_value(raw_kv);
      if (norm.empty()) {
        vx::fail("invalid or unsupported --kv-mode '{}' (expected auto, fp16/f16, int8/i8/q8/fp8, fp4/q4/nvfp4, or xq2/xq3/xq4)",
                 raw_kv);
      }
      explicit_kv_norm = norm;
      explicit_kv_raw = std::string(raw_kv);
      kv_from_cli = true;
    }
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) {
      out.model_path = std::string(a);
      cli_positional_model_seen = true;
    }
    else {
      static const std::vector<std::string> kServeFlags = {
          "--model", "--alias", "--model-id", "--drafter", "--dflash", "--draft-svd-head", "--no-drafter", "--mmproj", "--no-vision",
          "--models-dir", "--models-max", "--config", "--cache-dir", "--vision-mode", "--vision-vram-layers",
          "--vision-tokens", "--max-soft-tokens",
          "--allow-local-images", "--allow-remote-images", "--allow-unauthenticated",
          "--http-max-body-mib", "--payload-max-mib", "--max-pending-jobs",
          "--host", "--port", "--api-key", "--cors-origin",
          "--cors-allow-origin", "--reasoning-replay",
          "--ctx", "--max-context", "--max-slots", "--slots", "--requests", "--unlock-concurrency", "--max-slots-unlock", "--paged-kv",
          "--paged-kv-tokens", "--kv-pool-tokens", "--prefill-chunk", "--chunked-prefill", "--dflash-slots",
          "--device", "--devices", "--stages", "--parallel", "--pp", "--tp", "--tp-link",
          "--gpu-share", "--tensor-split", "--lora", "--engram-adapter", "--threads", "--spec-m", "--relax", "--relax-prose",
          "--no-relax", "--exact-fp32", "--mode", "--geglu-skip", "--dma-ratio", "--vram-margin-mb", "--wddm-margin-mib",
          "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-q4", "--kv-nvfp4", "--kv-nvfp4-raw", "--kv-xq2", "--kv-xq3", "--kv-xq4", "--kv-mode", "--kv", "--help"};
      fail_unknown_flag(std::string(CX_DENSE_CLI_NAME) + " serve", a, kServeFlags);
    }
  }

  // Stage 2: Order-independent `--mode` & `--kv` resolution (P1-3).
  {
    bool mode_exact_fp32 = false;
    bool mode_no_relax = false;
    std::string final_kv;
    std::string mode_err;
    if (!resolve_dense_mode_and_kv(requested_mode, mode_from_cli, explicit_kv_norm, explicit_kv_raw,
                                   kv_from_cli, mode_exact_fp32, mode_no_relax, final_kv, mode_err)) {
      vx::fail("vx dense serve: {}", mode_err);
    }
    if (mode_exact_fp32) {
      out.exact_fp32 = true;
      out.explicit_exact_fp32 = true;
    }
    if (mode_no_relax) {
      out.default_relax_r = 0.0f;
      out.default_relax_r_prose = 0.0f;
      out.explicit_no_relax = true;
    }
    if (kv_from_cli) out.explicit_kv_cli = true;
    if (!final_kv.empty()) apply_kv_mode_str(final_kv, out.kv_q8, out.kv_fp4, &out.kv_xq_bits);
  }
  if (read_env && !out.explicit_no_relax.has_value()) {
    if (const char* nr = getenv_vx_axd_vxd(nullptr, "AXD_NO_RELAX", "VXD_NO_RELAX"); nr && std::atoi(nr) != 0) {
      out.default_relax_r = 0.0f;
      out.default_relax_r_prose = 0.0f;
    }
  }

  if (out.port_int < 1 || out.port_int > 65535) vx::fail("vx dense serve: --port {} out of range [1, 65535]", out.port_int);
  if (!out.auto_ctx && out.max_ctx < 128) vx::fail("vx dense serve: --ctx must be >= 128");
  if (out.spec_m < 0 || out.spec_m > 32) vx::fail("vx dense serve: --spec-m must be 0 (auto) or in [1, 32]");
  if (out.device < 0) vx::fail("vx dense serve: --device must be >= 0");
  if (out.reasoning_replay != "auto" && out.reasoning_replay != "all" &&
      out.reasoning_replay != "last-turn" && out.reasoning_replay != "none") {
    vx::fail("vx dense serve: --reasoning-replay '{}' must be auto, all, last-turn, or none", out.reasoning_replay);
  }
  out.default_spec_window = (out.drafter_arg == "none") ? 1 : ((out.spec_m > 0) ? out.spec_m : 16);
  return out;
}

void materialize_tp_devices(int tp_world_req, axd::plan::ParallelPref pref,
                            std::vector<int>& devices_list, const char* cmd_label) {
  if (pref != axd::plan::ParallelPref::TensorParallel) return;
  if (devices_list.empty()) {
    const int n = (tp_world_req > 1) ? tp_world_req : 2;
    for (int r = 0; r < n; ++r) devices_list.push_back(r);
    return;
  }
  if (tp_world_req > 1 && static_cast<int>(devices_list.size()) != tp_world_req) {
    vx::fail("{}: --tp {} requires {} device(s), but --devices specified {}",
             cmd_label, tp_world_req, tp_world_req, devices_list.size());
  }
}

#if defined(AXD_HAVE_CUDA)
const char* getenv_axd_vxd(const char* axd_name, const char* vxd_name) {
  if (const char* v = std::getenv(axd_name); v && *v) return v;
  if (const char* v = std::getenv(vxd_name); v && *v) return v;
  return nullptr;
}

axd::plan::SplitPlan build_companion_drafter_plan(const axd::model::DenseModelSpec& draft_spec,
                                                  const axd::plan::HardwareEnvelope& hw,
                                                  const axd::plan::SplitPlan& target_plan,
                                                  int max_ctx,
                                                  bool kv_q8,
                                                  bool kv_fp4,
                                                  int kv_xq_bits,
                                                  uint64_t vram_margin_bytes) {
  // Target's `total_vram_used_bytes` already includes `drafter_vram_bytes` (reserved for the companion!)
  // and `vision_vram_bytes` (inside `workspace_vram_bytes`). Subtract ONLY target's own allocation so we
  // never double-deduct the companion's reserved VRAM!
  const uint64_t target_only_used =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  axd::plan::HardwareEnvelope dhw = hw;
  dhw.vram_free_bytes = (hw.vram_free_bytes > target_only_used)
                            ? (hw.vram_free_bytes - target_only_used)
                            : (512ull << 20);
  axd::plan::PlanOptions dpopts;
  dpopts.max_context = max_ctx;
  dpopts.spec_window_m = 1;
  dpopts.kv_fp8_or_q8 = kv_q8;
  dpopts.kv_fp4 = kv_fp4;
  dpopts.kv_xq_bits = kv_xq_bits;
  dpopts.drafter_vram_bytes = 0;
  dpopts.wddm_margin_bytes = vram_margin_bytes;
  return axd::plan::build_split_plan(draft_spec, dhw, dpopts);
}
#endif

void print_usage() {
  const char* brand = CX_BRAND_NAME;
  const char* ver = VX_VERSION_STR;
  const char* cli = CX_DENSE_CLI_NAME;
  std::printf(
      "%s (v%s) - Adaptive Full-VRAM + 3-Way Offload + Continuous Batching + Paged/Radix KV + FP4-KV + NVFP4/FP8/VTQ/FITQ + DFlash-2 + Vision + LoRA Engine\n",
      brand, ver);
  std::printf(
      "\n"
      "Quick Start:\n"
      "  %s pull --list                              List curated Dense model presets\n"
      "  %s pull <preset|hf:org/repo[:quant]>        Download & SHA-256 verify a model bundle into local cache\n"
      "  %s serve ./my_model_dir                     Auto-discovers GGUF/FITQ + DFlash + Vision + --ctx auto\n"
      "  %s serve --models-dir ./models              Router Mode: on-demand multi-model hot-swap\n"
      "  %s chat  ./my_model_dir                     Interactive streaming terminal chat REPL\n"
      "\n"
      "Commands:\n"
      "  %s --version | -v | -V | version            Show version, CUDA, arch packs, and compiled SMs.\n"
      "  %s pull [--list | <preset|hf:org/repo[:quant]>] [--cache-dir <dir>] [--token <tok>] [--no-verify] [--force]\n"
      "      Download & SHA-256 verify a HuggingFace model bundle (GGUF/FITQ + DFlash + Vision) into local cache.\n"
      "  %s list [--models-dir <dir>] [--cache-dir <dir>] [--json]\n"
      "      List all locally cached and discovered runnable dense model bundles.\n"
      "  %s rm <model_id|org/repo> [--cache-dir <dir>]\n"
      "      Remove a cached model bundle from the local cache directory.\n"
      "  %s probe\n"
      "      Measure local GPU(s), VRAM BW, PCIe H2D/D2H BW, and Per-NUMA AVX2 RAM BW.\n"
      "  %s plan [<model|dir> | --model <file.fitq|file.gguf|dir> | --preset <slug>]\n"
      "          [--card live|rtx3060-12g|rtx3090-24g|rtx4090-24g|rtx5090-32g|a100-80g|v100-16g|cardA,cardB]\n"
      "          [--ctx auto|32768] [--spec-m 16] [--max-slots 1] [--devices 0,1] [--tensor-split auto|70:30]\n"
      "          [--kv-mode auto|fp16|int8|fp4|xq4|xq3|xq2]\n"
      "      Compute exact Full-VRAM, Multi-GPU Pipeline, or 3-Way Hybrid Offload + DFlash-2 split & roofline tok/s.\n"
      "  %s kcheck [--device 0]\n"
      "      Run CUDA kernel, Paged FlashAttn, FP4-KV, LoRA, PLE, and Pipeline verification checks.\n"
      "  %s vision-check --mmproj <vision.gguf> --image <img.png|https://...> [--allow-remote-images] [--device 0]\n"
      "  %s speedbench [--preset muse-glimmer-30b] [--ffn-type FITQ_T3P5] [--steps 16] [--device 0]\n"
      "  %s quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5] [--device 0]\n"
      "  %s run [<model|dir|hf:...>] [--config <file.toml|.json>] [--drafter <path|suffix|none>] [--no-drafter]\n"
      "         [--mmproj <vision.gguf>] [--no-vision] [--prompt \"...\" | --prompt-file <sparkdash.json>]\n"
      "         [--ctx auto|4096] [--max-tokens 128] [--temp 0.0] [--devices 0,1] [--tensor-split auto|70:30]\n"
      "  %s bench-serve --model <file.fitq|file.gguf> --prompt-file <c16.json> [--concurrency 1,4,8,16]\n"
      "  %s chat [<model|dir|hf:...>] [--config <file.toml|.json>] [--no-drafter] [--no-vision] [--system \"...\"]\n"
      "          [--ctx auto|8192] [--temp 0.7] [--max-tokens 1024] [--devices 0,1] [--tensor-split auto|70:30]\n"
      "  %s serve [<model|dir|hf:...>] [--alias <id>] [--config <file.toml|.json>] [--models-dir <dir>]\n"
      "           [--host 127.0.0.1] [--port 8080] [--api-key <key>] [--allow-unauthenticated] [--cors-origin <origin>]\n"
      "           [--http-max-body-mib 64] [--ctx auto|4096] [--max-slots 16] [--no-drafter] [--no-vision] [--devices 0,1]\n"
      "      Start multi-protocol local server: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
      "      /v1/embeddings), Anthropic (/v1/messages), Ollama (/api/chat, /api/generate, /api/tags, /api/show, /api/ps),\n"
      "      Router Mode (/v1/models/load|unload), Telemetry (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI.\n"
      "\n"
      "Run `%s <command> --help` for per-command options.\n",
      cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli, cli);
}

int cmd_pull(int argc, char** argv) {
  std::string target;
  bool list_presets = false;
  axd::cli::PullOptions popts;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: %s pull [--list | <preset|hf:org/repo[:quant]>] [--cache-dir <dir>] [--token <tok>] [--no-verify] [--force] [--quiet]\n"
                  "Environment: HF_TOKEN (private repos), VX_CACHE_DIR / AXD_CACHE_DIR (override cache root)\n",
                  CX_DENSE_CLI_NAME);
      return 0;
    }
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--list") list_presets = true;
    else if (a == "--no-verify") popts.verify_sha256 = false;
    else if (a == "--force") popts.force_redownload = true;
    else if (a == "--quiet" || a == "-q") popts.quiet = true;
    else if (a == "--token") popts.hf_token = std::string(next());
    else if (a == "--cache-dir" || a == "--dir") popts.cache_dir = vx::platform::utf8_path(std::string(next()));
    else if (!a.empty() && a[0] != '-' && target.empty()) target = std::string(a);
    else {
      static const std::vector<std::string> kPullFlags = {
          "--list", "--cache-dir", "--dir", "--token", "--no-verify", "--force", "--quiet", "--help"};
      fail_unknown_flag(std::string(CX_DENSE_CLI_NAME) + " pull", a, kPullFlags);
    }
  }
  if (list_presets || target.empty()) {
    print_dense_pull_presets();
    return 0;
  }
  for (const auto& p : kDensePullPresets) {
    if (target == p.key) {
      target = std::string("hf:") + p.repo;
      break;
    }
  }
  const auto res = axd::cli::pull_hf_model(target, popts);
  if (!res.ok) vx::fail("{} pull: {}", CX_DENSE_CLI_NAME, res.error);
  std::printf("[PULL] Ready: %s (%s)\n",
              vx::platform::path_to_utf8(res.bundle.model_path).c_str(),
              axd::cli::format_bytes(res.bundle.total_bytes).c_str());
  if (!res.bundle.drafter_path.empty()) {
    std::printf("       Drafter: %s\n", vx::platform::path_to_utf8(res.bundle.drafter_path).c_str());
  }
  if (!res.bundle.vision_path.empty()) {
    std::printf("       Vision : %s\n", vx::platform::path_to_utf8(res.bundle.vision_path).c_str());
  }
  std::printf("       Serve  : %s serve %s\n",
              CX_DENSE_CLI_NAME,
              vx::platform::path_to_utf8(res.bundle_dir).c_str());
  return 0;
}

int cmd_list(int argc, char** argv) {
  std::vector<std::filesystem::path> dirs;
  std::filesystem::path cache_dir;
  bool as_json = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: %s list [--models-dir <dir>] [--cache-dir <dir>] [--json]\n", CX_DENSE_CLI_NAME);
      return 0;
    }
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--models-dir") dirs.push_back(vx::platform::utf8_path(std::string(next())));
    else if (a == "--cache-dir") cache_dir = vx::platform::utf8_path(std::string(next()));
    else if (a == "--json") as_json = true;
    else if (!a.empty() && a[0] != '-') dirs.push_back(vx::platform::utf8_path(std::string(a)));
    else {
      static const std::vector<std::string> kListFlags = {"--models-dir", "--cache-dir", "--json", "--help"};
      fail_unknown_flag("vx dense list", a, kListFlags);
    }
  }

  std::vector<axd::cli::DiscoveredBundle> bundles;
  if (dirs.empty()) {
    const auto cached = axd::cli::list_cached_bundles(cache_dir);
    for (const auto& c : cached) bundles.push_back(c.bundle);
  } else {
    for (const auto& d : dirs) {
      auto found = axd::cli::scan_models_dir(d);
      bundles.insert(bundles.end(), found.begin(), found.end());
    }
  }

  if (as_json) {
    vx::JsonWriter jw;
    jw.begin_array();
    for (const auto& b : bundles) {
      jw.begin_object();
      jw.key("id").value(b.model_id);
      jw.key("quant").value(b.quant_tag);
      jw.key("format").value(b.is_fitq ? "fitq" : "gguf");
      jw.key("size_bytes").value(static_cast<int64_t>(b.total_bytes));
      jw.key("shards").value(static_cast<int64_t>(b.shard_count));
      jw.key("has_drafter").value(!b.drafter_path.empty());
      jw.key("has_vision").value(!b.vision_path.empty());
      jw.key("path").value(vx::platform::path_to_utf8(b.model_path));
      jw.end_object();
    }
    jw.end_array();
    std::printf("%s\n", jw.str().c_str());
    return 0;
  }

  if (bundles.empty()) {
    const auto root = dirs.empty() ? axd::cli::resolve_cache_dir(cache_dir) : dirs.front();
    std::printf("No dense models found in %s\n", vx::platform::path_to_utf8(root).c_str());
    std::printf("Pull a model with: %s pull --list  OR  %s pull hf:<org>/<repo>\n",
                CX_DENSE_CLI_NAME, CX_DENSE_CLI_NAME);
    return 0;
  }
  std::printf("%-36s  %-10s  %-10s  %-7s  %-6s  %s\n",
              "MODEL ID", "QUANT", "SIZE", "DRAFTER", "VISION", "PATH");
  for (const auto& b : bundles) {
    std::printf("%-36s  %-10s  %-10s  %-7s  %-6s  %s\n",
                b.model_id.c_str(),
                b.quant_tag.empty() ? "-" : b.quant_tag.c_str(),
                axd::cli::format_bytes(b.total_bytes).c_str(),
                b.drafter_path.empty() ? "no" : "yes",
                b.vision_path.empty() ? "no" : "yes",
                vx::platform::path_to_utf8(b.model_path).c_str());
  }
  return 0;
}

int cmd_rm(int argc, char** argv) {
  std::string query;
  std::filesystem::path cache_dir;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: %s rm <model_id|org/repo> [--cache-dir <dir>]\n", CX_DENSE_CLI_NAME);
      return 0;
    }
    if (a == "--cache-dir") {
      if (i + 1 >= argc) vx::fail("Missing value after --cache-dir");
      cache_dir = vx::platform::utf8_path(argv[++i]);
    } else if (!a.empty() && a[0] != '-' && query.empty()) {
      query = std::string(a);
    } else {
      static const std::vector<std::string> kRmFlags = {"--cache-dir", "--help"};
      fail_unknown_flag("vx dense rm", a, kRmFlags);
    }
  }
  if (query.empty()) vx::fail("vx dense rm: specify a cached model name (see `vx dense list`)");
  std::string removed_id, err;
  if (!axd::cli::remove_cached_bundle(query, removed_id, err, cache_dir)) {
    vx::fail("vx dense rm: {}", err.empty() ? ("no cached bundle matched '" + query + "'") : err);
  }
  std::printf("[RM] Removed cached bundle '%s'\n", removed_id.c_str());
  return 0;
}

int cmd_probe() {
  vx::probe::Options opts;
  auto res = vx::probe::probe_host(opts);
#if defined(AXD_HAVE_CUDA)
  vx::probe::probe_gpus(res, opts);
#else
  vx::probe::probe_gpus_driver_fallback(res, opts);
#endif
  vx::probe::print(res);
  return 0;
}

int cmd_plan(int argc, char** argv) {
  std::string model_path;
  std::string preset = "muse-glimmer-30b";
  std::string card = "live";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = 0;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  axd::plan::PlanOptions popts;
  popts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // Official 5L DFlash-2 FITQ_T3P5 + Q8_0 Selector (~1.35 GiB)
  bool auto_ctx = false;
  bool cli_positional_model_seen = false;

  bool force_paged_kv = false;
  bool disable_paged_kv = false;
  bool unlock_concurrency = false;
  int tp_world_req = 0;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("Usage: %s plan [<model.gguf|file.fitq|dir>] [--model <path>] [--preset <slug>]\n"
                  "               [--card live|rtx3060-12g|rtx3090-24g|rtx4090-24g|rtx5090-32g|a100-80g|v100-16g|cardA,cardB]\n"
                  "               [--ctx auto|32768] [--spec-m 16] [--max-slots 1] [--paged-kv] [--kv-pool-tokens 0]\n"
                  "               [--devices 0,1] [--pp|--tp 1|2|4] [--tensor-split auto|70:30] [--gpu-share 70:30]\n"
                  "               [--drafter-mib 1380] [--vram-margin-mb 640] [--kv-q8|--kv-q4|--kv-nvfp4|--kv-f16|--kv-mode <m>]\n",
                  CX_DENSE_CLI_NAME);
      return 0;
    }
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx" || a == "--max-context") {
      std::string err;
      if (!axd::cli::parse_ctx_flag(next(), popts.max_context, auto_ctx, err)) vx::fail("vx dense plan: {}", err);
    }
    else if (a == "--spec-m") popts.spec_window_m = axd::cli::parse_strict_int_flag(next(), "--spec-m");
    else if (a == "--drafter-mib") popts.drafter_vram_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = axd::cli::parse_strict_double_flag(next(), "--geglu-skip");
    else if (a == "--kv-q8") { popts.kv_fp8_or_q8 = true; popts.kv_fp4 = false; popts.kv_xq_bits = 0; }
    else if (a == "--kv-f16") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; popts.kv_xq_bits = 0; }
    else if (a == "--kv-fp4" || a == "--kv-q4" || a == "--kv-nvfp4" || a == "--kv-nvfp4-raw") {
      popts.kv_fp8_or_q8 = true; popts.kv_fp4 = true; popts.kv_xq_bits = 0;
    }
    else if (a == "--kv-xq2") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; popts.kv_xq_bits = 2; }
    else if (a == "--kv-xq3") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; popts.kv_xq_bits = 3; }
    else if (a == "--kv-xq4") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; popts.kv_xq_bits = 4; }
    else if (a == "--kv-mode" || a == "--kv") apply_kv_mode_str(next(), popts.kv_fp8_or_q8, popts.kv_fp4, &popts.kv_xq_bits);
    else if (a == "--max-slots" || a == "--slots") popts.max_slots = std::max(1, axd::cli::parse_strict_int_flag(next(), "--max-slots"));
    else if (a == "--unlock-concurrency" || a == "--max-slots-unlock") unlock_concurrency = true;
    else if (bool pv = false; parse_dense_bool_arg(a, "--paged-kv", pv)) { force_paged_kv = pv; disable_paged_kv = !pv; }
    else if (a == "--no-paged-kv") { force_paged_kv = false; disable_paged_kv = true; }
    else if (a == "--paged-kv-tokens" || a == "--kv-pool-tokens") {
      popts.paged_kv_pool_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), std::string(a).c_str()));
    }
    else if (a == "--devices" || a == "--stages") popts.devices = parse_int_csv(next());
    else if (a == "--parallel") popts.parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (a == "--pp") popts.parallel_pref = axd::plan::ParallelPref::Pipeline;
    else if (a == "--tp") tp_world_req = parse_tp_cli_flag(i, argc, argv, popts.parallel_pref);
    else if (a == "--tp-link") popts.tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--gpu-share" || a == "--tensor-split") popts.gpu_share = parse_double_csv(next());
    else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else if (a == "--dma-ratio") popts.dma_share_override = axd::cli::parse_strict_double_flag(next(), "--dma-ratio");
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      popts.wddm_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
      popts.vram_margin_explicit = true;
    }
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string> kPlanFlags = {
          "--model", "--preset", "--card", "--attn-type", "--ffn-type", "--local-ffn-type",
          "--global-ffn-type", "--head-type", "--ctx", "--spec-m", "--drafter-mib", "--geglu-skip",
          "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-q4", "--kv-nvfp4", "--kv-nvfp4-raw", "--kv-xq2", "--kv-xq3", "--kv-xq4", "--kv-mode",
          "--max-slots", "--unlock-concurrency", "--max-slots-unlock", "--paged-kv",
          "--paged-kv-tokens", "--kv-pool-tokens", "--devices", "--parallel", "--pp", "--tp", "--tp-link",
          "--gpu-share", "--tensor-split", "--no-dma", "--no-cpu", "--dma-ratio",
          "--vram-margin-mb", "--wddm-margin-mib", "--help"};
      fail_unknown_flag("vx dense plan", a, kPlanFlags);
    }
  }
  (void)unlock_concurrency;
  (void)disable_paged_kv;
  if (force_paged_kv && popts.paged_kv_pool_tokens == 0) {
    popts.paged_kv_pool_tokens = std::max(1, popts.max_context * std::max(1, popts.max_slots));
  }
  if (card.find(',') == std::string::npos) {
    materialize_tp_devices(tp_world_req, popts.parallel_pref, popts.devices, "vx dense plan");
  }
  if (popts.parallel_pref == axd::plan::ParallelPref::TensorParallel && tp_world_req > 1) {
    popts.tp_world = tp_world_req;
  }
  if (!auto_ctx && popts.max_context < 128) vx::fail("vx dense plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("vx dense plan: --spec-m must be in [1, 32]");

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
    auto mfs = vx::platform::utf8_path(model_path);
    std::error_code ec;
    if (std::filesystem::is_directory(mfs, ec) && !axd::fitq::is_fitq2_path(mfs)) {
      const auto b = axd::cli::discover_local_bundle(mfs);
      if (b.model_path.empty()) vx::fail("vx dense plan: no runnable .gguf, .fitq, or FITQ 2.0 model found in '{}'", model_path);
      mfs = b.model_path;
    }
    if (axd::fitq::is_any_fitq_path(mfs)) {
      mspec = axd::fitq::bind_dense_fitq(mfs).spec;
    } else {
      auto mf = vx::gguf::ModelFiles::open(mfs);
      mspec = axd::model::bind_dense_gguf(mf).spec;
    }
  } else {
    mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  }
  warn_if_ctx_exceeds_train("PLAN", auto_ctx, popts.max_context, mspec);

  std::vector<axd::plan::HardwareEnvelope> cards;
  if (card == "live") {
    vx::probe::Options o;
    if (!popts.devices.empty()) o.devices = popts.devices;
    auto pr = vx::probe::probe_host(o);
#if defined(AXD_HAVE_CUDA)
    vx::probe::probe_gpus(pr, o);
#else
    vx::probe::probe_gpus_driver_fallback(pr, o);
#endif
    if (!pr.gpus.empty()) {
      const int primary_dev = !popts.devices.empty() ? popts.devices.front() : pr.gpus.front().index;
      cards.push_back(axd::plan::envelope_from_probe(pr, primary_dev));
      populate_dense_device_hints(popts, pr, primary_dev);
    } else {
      cards.push_back(axd::plan::make_preset_card("v100-16g"));
    }
  } else if (card.find(',') != std::string::npos) {
    // Heterogeneous multi-GPU dry-run preset list (e.g. `--card rtx5090-32g,rtx3090-24g` or `rtx3090-24g,rtx3060-12g`)
    std::vector<axd::plan::HardwareEnvelope> hetero_cards;
    size_t pos = 0;
    while (pos < card.size()) {
      const size_t comma = card.find(',', pos);
      const std::string_view tok = (comma == std::string_view::npos) ? std::string_view(card).substr(pos)
                                                                     : std::string_view(card).substr(pos, comma - pos);
      if (!tok.empty()) hetero_cards.push_back(axd::plan::make_preset_card(tok));
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    if (hetero_cards.empty()) vx::fail("axd plan: empty --card list");
    popts.devices.clear();
    popts.device_vram_free_bytes.clear();
    popts.device_hints.clear();
    for (size_t idx = 0; idx < hetero_cards.size(); ++idx) {
      const auto& hc = hetero_cards[idx];
      popts.devices.push_back(static_cast<int>(idx));
      popts.device_vram_free_bytes.push_back(hc.vram_free_bytes);
      axd::plan::DeviceHint h;
      h.device = static_cast<int>(idx);
      h.name = hc.gpu_name;
      h.cc_major = hc.cc_major;
      h.cc_minor = hc.cc_minor;
      h.is_wddm = hc.is_wddm;
      h.vram_total_bytes = hc.vram_total_bytes;
      h.vram_free_bytes = hc.vram_free_bytes;
      h.gddr_bw_gbs = hc.gddr_bw_gbs;
      popts.device_hints.push_back(std::move(h));
    }
    cards.push_back(hetero_cards.front());
  } else if (card == "all-volta") {
    for (std::string_view slug : {"t4-16g", "v100-16g", "v100-32g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-sm86") {
    for (std::string_view slug : {"rtx3070-8g", "rtx3080-10g", "rtx3060-12g", "rtx3090-24g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else {
    cards.push_back(axd::plan::make_preset_card(card));
  }

  validate_gguf_tp_kv_fp4_or_fail(mspec, popts, "PLAN");

  for (const auto& hw : cards) {
    axd::plan::PlanOptions card_popts = popts;
    if (auto_ctx) {
      const auto rec = axd::plan::recommend_auto_context_length(mspec, hw, card_popts);
      card_popts.max_context = rec.recommended_context;
      std::printf("[CTX] Auto-selected --ctx %d for %s (%s)\n",
                  rec.recommended_context, hw.gpu_name.c_str(), rec.reason.c_str());
    }
    const auto sp = axd::plan::build_split_plan(mspec, hw, card_popts);
    const std::string txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(txt.data(), 1, txt.size(), stdout);
  }
  return 0;
}

#if defined(AXD_HAVE_CUDA)

// Builds a fast-initialized RawDenseWeights matching `mspec` (sharing read-only seed FITQ buffers on `RawDenseWeights`
// while `HybridDenseEngine` uploads/copies 60 independent physical layers into VRAM, PCIe Pinned, and Dual-NUMA RAM!).
struct SeedArena {
  std::vector<std::vector<uint8_t>> pools;
};

axd::ref::RawDenseWeights build_fast_physical_footprint_weights(const axd::model::DenseModelSpec& mspec,
                                                                int device,
                                                                SeedArena& arena) {
  axd::ref::RawDenseWeights rw;
  rw.spec = mspec;

  // Encode 4096 realistic FITQ blocks per needed type on GPU in < 20 ms, then tile into seed matrices.
  auto make_seed_matrix = [&](uint32_t tp, int nrows, int ncols) -> axd::ref::RawTensor {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    const size_t total_b = static_cast<size_t>(nrows) * rb;
    arena.pools.emplace_back(total_b);
    uint8_t* dst = arena.pools.back().data();

    const int seed_blks = 1024;
    std::mt19937 rng(42 + static_cast<uint32_t>(nrows ^ ncols ^ tp));
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> seed_f32(static_cast<size_t>(seed_blks) * 128);
    for (float& x : seed_f32) x = nd(rng);

    const size_t blk_b = vx::quant::row_bytes(tp, 128);
    std::vector<uint8_t> seed_q(static_cast<size_t>(seed_blks) * blk_b);
    if (vx::quant::fitq::is_fitq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)fitq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else if (vx::quant::vtq::is_vtq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else {
      std::memset(seed_q.data(), 0, seed_q.size());
    }

    size_t copied = 0;
    while (copied < total_b) {
      const size_t chunk = std::min(seed_q.size(), total_b - copied);
      std::memcpy(dst + copied, seed_q.data(), chunk);
      copied += chunk;
    }

    axd::ref::RawTensor rt;
    rt.type = tp;
    rt.nrows = nrows;
    rt.ncols = ncols;
    if (vx::ggml_is_txq(tp)) rt.row_scales.assign(static_cast<size_t>(nrows), 1.0f);
    rt.data = dst;
    return rt;
  };

  rw.token_embd = make_seed_matrix(mspec.embd_type, mspec.n_vocab, mspec.n_embd);
  rw.output_head = mspec.tied_lm_head ? rw.token_embd : make_seed_matrix(mspec.head_type, mspec.n_vocab, mspec.n_embd);
  rw.output_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);

  // Reuse seed tensors across identical-shape layers during `HybridDenseEngine` construction (`HybridDenseEngine`
  // allocates 60 completely separate physical GPU VRAM, PCIe DMA, and Dual-NUMA DDR4 buffers!).
  axd::ref::RawTensor loc_wq, loc_wk, loc_wv, loc_wg, loc_wo, loc_fg, loc_fu, loc_fd;
  axd::ref::RawTensor glb_wq, glb_wk, glb_wv, glb_wg, glb_wo, glb_fg, glb_fu, glb_fd;
  bool has_loc = false, has_glb = false;

  rw.layers.resize(mspec.n_layer);
  for (int l = 0; l < mspec.n_layer; ++l) {
    const auto& ls = mspec.layers[l];
    auto& lw = rw.layers[l];
    lw.attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    lw.ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_attn_norm) lw.post_attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_ffn_norm) lw.post_ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_qk_norm) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 0.25f);
    }
    lw.has_layer_scalar = ls.has_layer_scalar;
    lw.layer_scalar = 0.95f;

    if (ls.is_sliding) {
      if (!has_loc) {
        loc_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) loc_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) loc_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        loc_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_loc = true;
      }
      lw.wq = loc_wq; lw.wk = loc_wk; lw.wv = loc_wv; lw.wgate = loc_wg; lw.wo = loc_wo;
      lw.ffn_gate = loc_fg; lw.ffn_up = loc_fu; lw.ffn_down = loc_fd;
    } else {
      if (!has_glb) {
        glb_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) glb_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) glb_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        glb_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_glb = true;
      }
      lw.wq = glb_wq; lw.wk = glb_wk; lw.wv = glb_wv; lw.wgate = glb_wg; lw.wo = glb_wo;
      lw.ffn_gate = glb_fg; lw.ffn_up = glb_fu; lw.ffn_down = glb_fd;
    }
  }
  return rw;
}

int cmd_speedbench(int argc, char** argv) {
  std::string preset = "gemma4-31b";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  double geglu_skip = 0.60;
  int ctx = 4096;
  int steps = 12;
  int device = 0;
  int threads = 0;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--preset") preset = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--ctx") ctx = std::stoi(std::string(next()));
    else if (a == "--steps") steps = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else vx::fail("axd speedbench: unknown argument '{}'", a);
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  auto mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  if (vx::ggml_is_txq(mspec.embd_type)) {
    mspec.embd_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
    mspec.tied_lm_head = false;
  }
  SeedArena arena;
  const auto rw = build_fast_physical_footprint_weights(mspec, device, arena);

  struct ModeResult {
    std::string label;
    double ar_ms = 0.0;
    double ar_tok_s = 0.0;
    double tree16_ms = 0.0;
    double spec_prose_tok_s = 0.0;
    double spec_code_tok_s = 0.0;
    double prefill_tok_s = 0.0;
  };
  std::vector<ModeResult> results;

  for (double skip_r : {0.0, geglu_skip}) {
    if (skip_r > 0.0 && results.size() == 1 && mspec.act != axd::model::ActKind::GeGLU) continue;

    axd::plan::PlanOptions popts;
    popts.max_context = ctx;
    popts.spec_window_m = 16;
    popts.kv_fp8_or_q8 = true;
    popts.drafter_vram_bytes = 0;
    popts.cpu_geglu_skip_ratio = skip_r;
    populate_dense_device_hints(popts, pr, device);

    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string plan_txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

    axd::engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = ctx;
    ecfg.cpu_threads = threads;
    ecfg.fast_bench_init = true;
    const auto ti0 = std::chrono::steady_clock::now();
    axd::engine::HybridDenseEngine eng(rw, sp, ecfg);
    const auto ti1 = std::chrono::steady_clock::now();
    std::printf(" [bench] Engine allocated & uploaded in %.1f ms (skip=%.2f, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
                std::chrono::duration<double, std::milli>(ti1 - ti0).count(), skip_r,
                eng.stats().pf_pinned_layers, mspec.n_layer,
                eng.stats().unpacked_i8_layers, mspec.n_layer);

    // 1) Pure Prefill (512 tokens, 1 warmup + Best-of-3)
    std::vector<int32_t> pf_toks(512, 17);
    (void)eng.prefill(pf_toks, nullptr);
    double best_pf_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      eng.reset_kv();
      const auto t0 = std::chrono::steady_clock::now();
      (void)eng.prefill(pf_toks, nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      best_pf_ms = std::min(best_pf_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf(" [bench] Prefill 512 best=%.1f ms (%.1f tok/s)\n", best_pf_ms, 512000.0 / best_pf_ms);

    // 2) Pure M=1 AR Decode (3 warmup steps + Best-of-3 x `steps` tokens!)
    eng.reset_kv();
    std::vector<int32_t> seed_pf(32, 7);
    int32_t tok = eng.prefill(seed_pf, nullptr);
    for (int w = 0; w < 3; ++w) tok = eng.decode_one((tok + w) % 1024 + 1, nullptr);

    double best_ar_step_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        tok = eng.decode_one((tok + s) % 1024 + 1, nullptr);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_ar_step_ms = std::min(best_ar_step_ms,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] AR M=1 best=%.2f ms/tok (%.2f tok/s) [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_ar_step_ms, 1000.0 / best_ar_step_ms,
                eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    // 3) Speculative Tree Window Verification (`M = 16` nodes, 2 warmup + Best-of-3 x `steps` rounds!)
    axd::engine::TreeWindow tree16;
    tree16.tokens.resize(16);
    tree16.parent.resize(16);
    for (int m = 0; m < 16; ++m) {
      tree16.tokens[static_cast<size_t>(m)] = 10 + m;
      tree16.parent[static_cast<size_t>(m)] = (m == 0) ? -1 : (m - 1);
    }
    int32_t argmax16[16];
    const int32_t commit1[1] = {0};
    for (int w = 0; w < 2; ++w) {
      eng.evaluate_tree(tree16, argmax16, nullptr);
      eng.commit_tree_path(commit1);
    }
    double best_tree16_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        eng.evaluate_tree(tree16, argmax16, nullptr);
        eng.commit_tree_path(commit1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_tree16_ms = std::min(best_tree16_ms,
                                std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] SpecTree M=16 best=%.2f ms/round [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_tree16_ms, eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    ModeResult mr;
    mr.label = (skip_r > 0.0) ? ("v0.2 GeGLU-MoE Sparse (skip=" + std::to_string(static_cast<int>(skip_r * 100)) + "%)")
                              : "v0.2 Dual-NUMA INT8-AVX2 Lossless (skip=0%)";
    mr.ar_ms = best_ar_step_ms;
    mr.ar_tok_s = 1000.0 / best_ar_step_ms;
    mr.tree16_ms = best_tree16_ms;
    mr.spec_prose_tok_s = 4.5 * 1000.0 / best_tree16_ms;
    mr.spec_code_tok_s = 8.5 * 1000.0 / best_tree16_ms;
    mr.prefill_tok_s = 512.0 * 1000.0 / best_pf_ms;
    results.push_back(mr);
    if (geglu_skip <= 0.0) break;
  }

  std::printf("\n================================================================================\n");
  std::printf(" LIVE HARDWARE SPEEDBENCH SUMMARY (%s, %.2fB params, %d layers)\n",
              mspec.name.c_str(), mspec.total_params() / 1e9, mspec.n_layer);
  std::printf(" GPU: %s | Active NUMA Cores: %d\n", hw.gpu_name.c_str(), hw.cpu_workers);
  std::printf("================================================================================\n");
  for (const auto& r : results) {
    std::printf(" [%s]\n", r.label.c_str());
    std::printf("   * Pure AR Decode (M=1)      : %6.2f tok/s  (%6.2f ms/tok)\n", r.ar_tok_s, r.ar_ms);
    std::printf("   * SpecTree Verify (M=16)    : %6.2f ms/round -> Prose(E[tau]=4.5): %6.1f tok/s | Code(E[tau]=8.5): %6.1f tok/s\n",
                r.tree16_ms, r.spec_prose_tok_s, r.spec_code_tok_s);
    std::printf("   * Chunked Prefill (chunk256): %6.1f tok/s\n", r.prefill_tok_s);
  }
  std::printf("================================================================================\n");
  return 0;
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: axd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3] [--global-ffn-type FITQ_T4] [--head-type FITQ_T4] [--split-max-size 20G]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_t = 0;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint64_t split_max_bytes = 0;
  int dev = 0;

  for (int i = 4; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--attn-type") attn_t = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_t = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_t = parse_type_name(next());
    else if (a == "--head-type") head_t = parse_type_name(next());
    else if (a == "--split-max-size" || a == "--split-size") split_max_bytes = vx::gguf::parse_split_size_bytes(next());
    else if (a == "--device") dev = std::stoi(std::string(next()));
    else vx::fail("axd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == 0) global_ffn_t = attn_t;
  auto check_trellis = [](uint32_t t, const char* flag, bool allow_keep) {
    if (allow_keep && t == 0xFFFFFFFFu) return;
    if (!vx::quant::fitq::is_fitq(static_cast<int>(t)) &&
        !vx::quant::vtq::is_vtq(static_cast<int>(t)) &&
        !vx::ggml_is_xq_v22(t)) {
      vx::fail("axd quantize: {}='{}' is not supported by native GPU trellis quantize "
               "(expected FITQ_T2..T5, VTQ_T2..T5, VXQ_*, ATXQ_*, TXQ_*)",
               flag, vx::ggml_type_name(t));
    }
  };
  check_trellis(attn_t, "--attn-type", false);
  check_trellis(ffn_t, "--ffn-type", false);
  check_trellis(global_ffn_t, "--global-ffn-type", false);
  check_trellis(head_t, "--head-type", true);

  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(in_path));
  const auto all_tensors = mf.tensors();
  if (mf.shards().empty()) vx::fail("axd quantize: empty input GGUF");
  const uint64_t align = mf.shards()[0].alignment;

  std::string arch_str;
  if (const auto* av = mf.kv("general.architecture")) arch_str = av->as_string();
  const auto* swa_pat_kv = arch_str.empty() ? nullptr : mf.kv(arch_str + ".attention.sliding_window_pattern");
  auto is_global_layer = [&](int l) -> bool {
    if (l < 0) return false;
    if (swa_pat_kv) {
      if (swa_pat_kv->type == vx::gguf::ValueType::ARRAY &&
          static_cast<size_t>(l) < swa_pat_kv->ints.size()) {
        return swa_pat_kv->ints[static_cast<size_t>(l)] == 0;
      }
      if (swa_pat_kv->is_int()) {
        const int64_t pat = swa_pat_kv->as_int();
        if (pat > 0) return ((static_cast<int64_t>(l) + 1) % pat) == 0;
      }
    }
    return mf.tensor("blk." + std::to_string(l) + ".attn_v.weight") == nullptr;
  };
  auto parse_blk_idx = [](const std::string& name) -> int {
    if (!name.starts_with("blk.")) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(4, dot - 4));
  };

  auto classify_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    if (t.shape.size() != 2 || (t.shape[0] % 128) != 0) return t.type;
    if (!vx::quant::can_dequant_type(t.type)) return t.type;
    if (t.name.find(".ffn_gate.weight") != std::string::npos ||
        t.name.find(".ffn_up.weight") != std::string::npos ||
        t.name.find(".ffn_down.weight") != std::string::npos) {
      const int l = parse_blk_idx(t.name);
      return is_global_layer(l) ? global_ffn_t : ffn_t;
    }
    if (t.name.find(".attn_q.weight") != std::string::npos ||
        t.name.find(".attn_k.weight") != std::string::npos ||
        t.name.find(".attn_v.weight") != std::string::npos ||
        t.name.find(".attn_gate.weight") != std::string::npos ||
        t.name.find(".attn_q_gate.weight") != std::string::npos ||
        t.name.find(".attn_output.weight") != std::string::npos) {
      return attn_t;
    }
    if (t.name == "token_embd.weight" || t.name == "output.weight") {
      if (head_t == 0xFFFFFFFFu) return t.type;
      if (vx::ggml_is_txq(head_t) && (t.name == "token_embd.weight" || (t.shape[1] % 16) != 0)) {
        return t.type;
      }
      return head_t;
    }
    return t.type;
  };

  auto resolve_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    uint32_t dt = classify_target_type(t);
    if (vx::ggml_is_txq(dt) && (t.shape.size() != 2 || (t.shape[0] % 128) != 0 || (t.shape[1] % 16) != 0)) {
      dt = t.type;
    }
    return dt;
  };

  auto dequant_source_rows_f32 = [&](const vx::gguf::TensorInfo& src_ti, const uint8_t* src_ptr,
                                     int r0, int rn, int ncols, std::vector<float>& dst) {
    dst.resize(static_cast<size_t>(rn) * ncols);
    if (vx::ggml_is_txq(src_ti.type)) {
      if (src_ti.shape.size() != 2 || src_ti.shape[0] == 0 || src_ti.shape[1] == 0 ||
          (src_ti.shape[0] % 128) != 0 || (src_ti.shape[1] % 16) != 0) {
        vx::fail("axd quantize: source TXQ tensor '{}' requires 2D shape [ncols%128==0, nrows%16==0]",
                 src_ti.name);
      }
      const auto* rs_ti = mf.tensor(src_ti.name + ".row_scale");
      if (!rs_ti || static_cast<uint64_t>(src_ti.shape[1]) != rs_ti->n_elems) {
        vx::fail("axd quantize: source TXQ tensor '{}' is missing valid '{}.row_scale'", src_ti.name, src_ti.name);
      }
      std::vector<float> rs_vals(static_cast<size_t>(rs_ti->n_elems));
      vx::quant::dequant_row(rs_ti->type, mf.tensor_data(*rs_ti), static_cast<int>(rs_ti->n_elems), rs_vals.data());
      for (int r = 0; r < rn; ++r) {
        vx::quant::dequant_txq_row(src_ti.type, src_ptr, rs_vals[static_cast<size_t>(r0 + r)],
                                   ncols, r0 + r, dst.data() + static_cast<size_t>(r) * ncols);
      }
      return;
    }
    float src_scale2 = 1.0f;
    if (src_ti.type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) {
      if (const auto* s2_ti = mf.tensor(src_ti.name + ".scale2")) {
        if (s2_ti->n_elems >= 1) {
          std::vector<float> s2_vals(static_cast<size_t>(s2_ti->n_elems));
          vx::quant::dequant_row(s2_ti->type, mf.tensor_data(*s2_ti),
                                 static_cast<int>(s2_ti->n_elems), s2_vals.data());
          src_scale2 = s2_vals[0];
        }
      }
    }
    const size_t src_rb = vx::quant::row_bytes(src_ti.type, ncols);
    for (int r = 0; r < rn; ++r) {
      vx::quant::dequant_row_scaled(src_ti.type, src_ptr + static_cast<size_t>(r0 + r) * src_rb,
                                    ncols, src_scale2, dst.data() + static_cast<size_t>(r) * ncols);
    }
  };

  std::unordered_set<std::string> requantized_parents;
  for (const auto* ti : all_tensors) {
    const uint32_t dt = resolve_target_type(*ti);
    if (dt != ti->type) requantized_parents.insert(ti->name);
  }

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    std::string out_name;
    std::vector<uint64_t> out_shape;
    uint32_t dst_type;
    uint64_t dst_bytes;
    bool is_txq_row_scale = false;
    std::shared_ptr<std::vector<float>> shared_rs;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size() + 512);
  uint64_t total_tensor_bytes = 0;

  for (const auto* ti : all_tensors) {
    auto strip_suffix = [&](std::string_view suf) -> bool {
      if (ti->name.size() > suf.size() && ti->name.ends_with(suf)) {
        const std::string parent = ti->name.substr(0, ti->name.size() - suf.size());
        return requantized_parents.count(parent) > 0;
      }
      return false;
    };
    if (strip_suffix(".scale2") || strip_suffix(".input_scale") || strip_suffix(".row_scale")) continue;
    const uint32_t dt = resolve_target_type(*ti);
    const uint64_t db = (dt == ti->type) ? ti->nbytes : vx::ggml_tensor_bytes(dt, ti->n_elems).value();
    std::shared_ptr<std::vector<float>> rs_ptr;
    if (vx::ggml_is_txq(dt) && dt != ti->type) {
      rs_ptr = std::make_shared<std::vector<float>>();
    }
    plans.push_back(OutTensorPlan{ti, ti->name, ti->shape, dt, db, false, rs_ptr});
    total_tensor_bytes += db;
    if (rs_ptr) {
      const uint64_t nr = ti->shape[1];
      const uint64_t rsb = nr * sizeof(float);
      plans.push_back(OutTensorPlan{ti, ti->name + ".row_scale", {nr},
                                    static_cast<uint32_t>(vx::GgmlType::F32), rsb, true, rs_ptr});
      total_tensor_bytes += rsb;
    }
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  for (const auto& sh : mf.shards()) {
    for (const auto& [k, v] : sh.kv) {
      if (k.starts_with("split.")) continue;
      bool exists = false;
      for (const auto& [ek, _] : kvs) if (ek == k) { exists = true; break; }
      if (!exists) kvs.emplace_back(k, v);
    }
  }

  const size_t total_plans = plans.size();
  std::vector<vx::gguf::OutTensorSlice> slices;
  slices.reserve(total_plans);
  for (size_t idx = 0; idx < total_plans; ++idx) {
    const auto p = plans[idx];
    vx::gguf::OutTensorSlice sl;
    sl.name = p.out_name;
    sl.shape = p.out_shape;
    sl.type = p.dst_type;
    sl.nbytes = p.dst_bytes;
    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.is_txq_row_scale) {
      sl.stream_writer = [p](std::ostream& out) {
        if (!p.shared_rs || p.shared_rs->size() * sizeof(float) != p.dst_bytes) {
          vx::fail("axd quantize: missing pending TXQ row_scale for '{}'", p.out_name);
        }
        out.write(reinterpret_cast<const char*>(p.shared_rs->data()),
                  static_cast<std::streamsize>(p.dst_bytes));
        p.shared_rs->clear();
        p.shared_rs->shrink_to_fit();
      };
    } else if (p.dst_type == p.src->type) {
      sl.raw_data = src_ptr;
    } else if (vx::ggml_is_txq(p.dst_type)) {
      sl.stream_writer = [&dequant_source_rows_f32, src_ptr, p, idx, total_plans, dev](std::ostream& out) {
        const int ncols = static_cast<int>(p.src->shape[0]);
        const int nrows = static_cast<int>(p.src->shape[1]);
        std::vector<float> f32_buf;
        dequant_source_rows_f32(*p.src, src_ptr, 0, nrows, ncols, f32_buf);
        std::vector<uint8_t> out_buf(static_cast<size_t>(p.dst_bytes));
        p.shared_rs->assign(static_cast<size_t>(nrows), 1.0f);
        double last_sqnr = 0.0;
        const int rc = xq_v22_encode_txq_f32(dev, static_cast<int>(p.dst_type), f32_buf.data(), nrows, ncols,
                                             out_buf.data(), p.shared_rs->data(), &last_sqnr);
        if (rc != 0) vx::fail("xq_v22_encode_txq_f32 failed on '{}' with rc={}", p.src->name, rc);
        out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
        std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                    idx + 1, total_plans, p.src->name.c_str(),
                    std::string(vx::ggml_type_name(p.src->type)).c_str(),
                    std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                    p.dst_bytes / 1048576.0, last_sqnr);
      };
    } else {
      sl.stream_writer = [&dequant_source_rows_f32, src_ptr, p, idx, total_plans, dev](std::ostream& out) {
        const int ncols = static_cast<int>(p.src->shape[0]);
        const int nrows = static_cast<int>(p.src->shape[1]);
        const size_t src_rb = vx::quant::row_bytes(p.src->type, ncols);
        const size_t dst_rb = vx::quant::row_bytes(p.dst_type, ncols);
        const int row_chunk = std::max(1, std::min(nrows, 2048));
        std::vector<float> f32_buf;
        std::vector<uint8_t> out_buf;
        double last_sqnr = 0.0;
        const bool dst_is_xq128 = vx::ggml_is_vxq2(p.dst_type) || vx::ggml_is_atxq(p.dst_type);
        const bool dst_is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(p.dst_type));
        for (int r0 = 0; r0 < nrows; r0 += row_chunk) {
          const int rn = std::min(row_chunk, nrows - r0);
          const int64_t n_blks = (static_cast<int64_t>(rn) * ncols) / 128;
          out_buf.resize(static_cast<size_t>(rn) * dst_rb);
          int rc = 0;
          if (dst_is_xq128) {
            dequant_source_rows_f32(*p.src, src_ptr, r0, rn, ncols, f32_buf);
            rc = xq_v22_encode_trellis128_f32(dev, static_cast<int>(p.dst_type),
                                              f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
          } else if (p.src->type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
            rc = dst_is_vtq
                     ? vtq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                          src_ptr + static_cast<size_t>(r0) * src_rb,
                                          n_blks, out_buf.data(), &last_sqnr)
                     : fitq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                           src_ptr + static_cast<size_t>(r0) * src_rb,
                                           n_blks, out_buf.data(), &last_sqnr);
          } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
            rc = vtq128_encode_bf16(dev, static_cast<int>(p.dst_type),
                                    reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                    n_blks, out_buf.data(), &last_sqnr);
          } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::F16)) {
            rc = vtq128_encode_f16(dev, static_cast<int>(p.dst_type),
                                   reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                   n_blks, out_buf.data(), &last_sqnr);
          } else {
            dequant_source_rows_f32(*p.src, src_ptr, r0, rn, ncols, f32_buf);
            rc = dst_is_vtq
                     ? vtq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                         f32_buf.data(), n_blks, out_buf.data(), &last_sqnr)
                     : fitq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                          f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
          }
          if (rc != 0) vx::fail("trellis128_encode failed on '{}' with rc={}", p.src->name, rc);
          out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
        }
        std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                    idx + 1, total_plans, p.src->name.c_str(),
                    std::string(vx::ggml_type_name(p.src->type)).c_str(),
                    std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                    p.dst_bytes / 1048576.0, last_sqnr);
      };
    }
    slices.push_back(std::move(sl));
  }

  const auto written_files = vx::gguf::write_gguf_file_or_shards(
      vx::platform::utf8_path(out_path), kvs, slices, split_max_bytes, align);
  std::printf("Saved quantized GGUF (%zu file%s, %.2f GiB tensor payload) -> '%s'\n",
              written_files.size(), written_files.size() == 1 ? "" : "s",
              total_tensor_bytes / 1073741824.0,
              vx::platform::path_to_utf8(written_files.front()).c_str());
  return 0;
}

int query_gpu_temp_c(const std::string& pci_bus_id, int device) {
  std::string id;
  for (char ch : pci_bus_id) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.') {
      id.push_back(ch);
    }
  }
  if (id.empty()) id = std::to_string(std::max(0, device));
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits";
#if defined(_WIN32)
  FILE* fp = _popen(cmd.c_str(), "r");
#else
  FILE* fp = popen(cmd.c_str(), "r");
#endif
  if (!fp) return -1;
  char buf[64] = {};
  int temp = -1;
  if (std::fgets(buf, sizeof(buf), fp)) {
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp != buf && v > 0 && v < 150) temp = static_cast<int>(v);
  }
#if defined(_WIN32)
  _pclose(fp);
#else
  pclose(fp);
#endif
  return temp;
}

void cooldown_gpu(const std::string& pci_bus_id, int device, int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  int temp = (target_temp_c > 0) ? query_gpu_temp_c(pci_bus_id, device) : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = query_gpu_temp_c(pci_bus_id, device);
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[COOLDOWN] %s (dev=%d pci=%s): temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, device, pci_bus_id.empty() ? "idx" : pci_bus_id.c_str(), temp, target_temp_c, waited);
}

uint64_t estimate_vision_mmproj_size_bytes(const std::string& mmproj_path) {
  if (mmproj_path.empty()) return 0;
  const auto p = vx::platform::utf8_path(mmproj_path);
  if (axd::fitq::is_fitq2_vision_path(p)) {
    try {
      const auto fm = vx::fitq2::Fitq2Model::open(p);
      uint64_t bytes = 0;
      for (const auto& t : fm.records()) {
        if (t.name.find("vision_tower") != std::string::npos ||
            t.name.find("vision_adapter") != std::string::npos ||
            t.name.find("vision_projection") != std::string::npos ||
            t.name.find("embed_vision") != std::string::npos) {
          for (const auto& [pk, pv] : t.parts) {
            (void)pk;
            bytes += pv.nbytes;
          }
        }
      }
      return bytes > 0 ? bytes : (256ull << 20);
    } catch (...) {
      return 256ull << 20;
    }
  }
  std::error_code ec;
  const auto sz = std::filesystem::file_size(p, ec);
  return (!ec && sz > 0) ? static_cast<uint64_t>(sz) : 0ull;
}

std::unique_ptr<axd::vision::VisionEncoder> open_vision_encoder_any(
    const std::string& mmproj_path,
    const axd::vision::VisionEncoderConfig& vcfg) {
  const auto p = vx::platform::utf8_path(mmproj_path);
  if (axd::fitq::is_fitq2_vision_path(p)) {
    return std::make_unique<axd::vision::VisionEncoder>(p, vcfg);
  }
  auto vmf = vx::gguf::ModelFiles::open(p);
  return std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
}

int cmd_vision_check(int argc, char** argv) {
  std::string mmproj_path;
  std::string image_path;
  std::string dump_path;
  int device = 0;
  bool allow_remote_images = false;
  axd::vision::VisionOffloadMode vmode = axd::vision::VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--image") image_path = std::string(next());
    else if (a == "--dump-f32") dump_path = std::string(next());
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--vision-mode") vmode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") explicit_vram_layers = std::stoi(std::string(next()));
    else vx::fail("axd vision-check: unknown argument '{}'", a);
  }
  if (mmproj_path.empty()) vx::fail("axd vision-check: --mmproj <vision.gguf> is required");
  if (image_path.empty()) vx::fail("axd vision-check: --image <path> is required");

  const auto tl0 = std::chrono::steady_clock::now();
  axd::vision::VisionEncoderConfig vcfg;
  vcfg.device = device;
  vcfg.offload_mode = vmode;
  vcfg.explicit_vram_layers = explicit_vram_layers;
  auto venc_ptr = open_vision_encoder_any(mmproj_path, vcfg);
  auto& venc = *venc_ptr;
  const auto tl1 = std::chrono::steady_clock::now();
  std::printf("%s (loaded in %.2f s)\n", venc.format_summary().c_str(),
              std::chrono::duration<double>(tl1 - tl0).count());

  const auto rgb = axd::vision::load_image_from_source(image_path, true, allow_remote_images);
  const auto res = venc.encode_rgb(rgb);
  double sum = 0.0, sq = 0.0;
  float mn = 1e30f, mx = -1e30f;
  for (float v : res.embeds_f32) {
    sum += v;
    sq += static_cast<double>(v) * v;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double n = static_cast<double>(std::max<size_t>(1, res.embeds_f32.size()));
  std::printf("[VISION-CHECK] src=%s (%dx%d) -> grid=(1,%d,%d) patches=%d merged=%d dim=%d | pre=%.2f ms, enc=%.2f ms | mean=%.6f rms=%.6f min=%.4f max=%.4f\n",
              image_path.c_str(), rgb.width, rgb.height, res.grid_h, res.grid_w,
              res.num_patches, res.num_merged_tokens, res.text_hidden_size,
              res.preprocess_ms, res.encode_ms, sum / n, std::sqrt(sq / n), mn, mx);
  std::printf("[VISION-CHECK] tok0[0..7]:");
  for (int i = 0; i < std::min(8, static_cast<int>(res.embeds_f32.size())); ++i) {
    std::printf(" %.5f", res.embeds_f32[static_cast<size_t>(i)]);
  }
  std::printf("\n");

  if (!dump_path.empty()) {
    std::ofstream out(vx::platform::utf8_path(dump_path), std::ios::binary);
    if (!out) vx::fail("axd vision-check: cannot open '{}' for writing", dump_path);
    int32_t hdr[4] = {res.grid_h, res.grid_w, res.num_merged_tokens, res.text_hidden_size};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(res.embeds_f32.data()),
              static_cast<std::streamsize>(res.embeds_f32.size() * sizeof(float)));
    std::printf("[VISION-CHECK] Dumped %zu floats to %s\n", res.embeds_f32.size(), dump_path.c_str());
  }
  return 0;
}

struct PreparedCliDrafter {
  bool requested = false;       // drafter_arg is a path (not empty / "suffix" / "none")
  bool is_dflash = false;       // true for GGUF, HF SafeTensors, or FITQ 2.0 DFlash
  bool is_safetensors = false;  // true when loaded from HF SafeTensors dir/file
  bool is_fitq2 = false;        // true when loaded from FITQ 2.0 drafter dir
  std::filesystem::path safetensors_path;
  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;  // non-DFlash companion AR drafter (when enabled)
  uint64_t vram_reserve = 0;
  uint64_t svd_head_vram_extra = 0;
  std::string resolved_svd_head;

  bool has_dflash_source() const { return is_dflash && (is_safetensors || is_fitq2 || draft_mf != nullptr); }

  uint64_t estimate_vram(int ctx, int slots) const {
    if (!has_dflash_source()) return vram_reserve;
    const uint64_t base = is_fitq2
                              ? axd::spec::estimate_dflash_fitq2_vram_bytes(safetensors_path, ctx, slots)
                              : (is_safetensors
                                     ? axd::spec::estimate_dflash_safetensors_vram_bytes(safetensors_path, ctx, slots)
                                     : axd::spec::estimate_dflash_vram_bytes(*draft_mf, ctx, slots));
    return base + svd_head_vram_extra;
  }

  void clear_source() {
    draft_mf.reset();
    safetensors_path.clear();
    is_safetensors = false;
    is_fitq2 = false;
  }
};

void apply_volta_auto_window(int rows, PreparedCliDrafter& draft, axd::plan::PlanOptions& opts) {
  if (rows != 1) return;
  // Replan without reserving the drafter or collecting taps for unused proposals.
  draft = PreparedCliDrafter{};
  opts.drafter_loaded = false;
  opts.drafter_vram_bytes = 0;
  std::fprintf(stderr, "[DFlash] Volta Q4_K INT8 KV: automatic target-only decode. "
                       "Set --spec-m >= 2 to draft or AXD_VOLTA_Q4K_TC_INT8=1 for Tensor Cores.\n");
}

PreparedCliDrafter prepare_cli_drafter(const std::string& drafter_arg,
                                       const std::string& draft_svd_head_arg,
                                       const std::string& model_path,
                                       bool is_fitq1_model,
                                       const axd::model::DenseModelSpec& target_spec,
                                       int max_ctx,
                                       int max_slots,
                                       bool allow_companion_ar) {
  PreparedCliDrafter out;
  if (drafter_arg.empty() || drafter_arg == "suffix" || drafter_arg == "none") return out;
  out.requested = true;

  const std::filesystem::path dpath = vx::platform::utf8_path(drafter_arg);
  if (axd::spec::is_dflash_fitq2_dir(dpath)) {
    out.is_dflash = true;
    out.is_fitq2 = true;
    out.safetensors_path = dpath;
    out.resolved_svd_head =
        resolve_draft_svd_head_path(draft_svd_head_arg, model_path, is_fitq1_model, &out.svd_head_vram_extra);
    out.vram_reserve = out.estimate_vram(max_ctx, max_slots);
    return out;
  }
  if (axd::spec::is_dflash_safetensors_dir(dpath)) {
    out.is_dflash = true;
    out.is_safetensors = true;
    out.safetensors_path = dpath;
    out.resolved_svd_head =
        resolve_draft_svd_head_path(draft_svd_head_arg, model_path, is_fitq1_model, &out.svd_head_vram_extra);
    out.vram_reserve = out.estimate_vram(max_ctx, max_slots);
    return out;
  }

  out.draft_mf = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(dpath));
  if (axd::spec::is_dflash_gguf(*out.draft_mf)) {
    out.is_dflash = true;
    out.resolved_svd_head =
        resolve_draft_svd_head_path(draft_svd_head_arg, model_path, is_fitq1_model, &out.svd_head_vram_extra);
    out.vram_reserve = out.estimate_vram(max_ctx, max_slots);
    return out;
  }

  if (allow_companion_ar) {
    const auto d_bound = axd::model::bind_dense_gguf(*out.draft_mf);
    if (d_bound.spec.n_vocab != target_spec.n_vocab) {
      vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
               d_bound.spec.n_vocab, target_spec.n_vocab);
    }
    out.vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
    out.draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
        axd::ref::load_raw_weights_from_gguf(*out.draft_mf, d_bound));
  } else {
    out.draft_mf.reset();
  }
  return out;
}

std::unique_ptr<axd::spec::DFlashDrafter> init_dflash_drafter_or_fallback(
    const char* cmd_name,
    axd::plan::ParallelPref parallel_pref,
    PreparedCliDrafter& draft,
    axd::engine::HybridDenseEngine& target_eng,
    int device,
    int max_ctx,
    int max_slots,
    int* spec_window_to_reset_ar = nullptr) {
  if (!draft.has_dflash_source()) return nullptr;
  if (!target_eng.supports_dflash()) {
    if (parallel_pref == axd::plan::ParallelPref::Pipeline) {
      vx::fail(
          "{}: DFlash drafter is not supported with multi-GPU Pipeline Parallelism (--parallel pp); "
          "use single-GPU, --parallel tp, or --drafter none",
          cmd_name);
    }
    std::printf(
        "[DFLASH] WARNING (%s): active target backend does not support DFlash target-layer taps "
        "(e.g. multi-GPU Pipeline Parallelism); disabling DFlash and falling back to Pure AR\n",
        cmd_name);
    draft.is_dflash = false;
    draft.clear_source();
    if (spec_window_to_reset_ar) *spec_window_to_reset_ar = 1;
    return nullptr;
  }
  const auto td0 = std::chrono::steady_clock::now();
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  if (draft.is_safetensors || draft.is_fitq2) {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(
        draft.safetensors_path, target_eng, device, max_ctx, max_slots, draft.resolved_svd_head);
  } else {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(
        *draft.draft_mf, target_eng, device, max_ctx, max_slots, draft.resolved_svd_head);
  }
  draft.clear_source();
  const auto td1 = std::chrono::steady_clock::now();
  std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, mask=%d, svd_head=%s, reserve=%.1f MiB) in %.2f s\n",
              dflash_eng->spec().name.c_str(),
              dflash_eng->spec().n_layer,
              dflash_eng->block_size(),
              dflash_eng->max_slots(),
              dflash_eng->spec().mask_token_id,
              dflash_eng->has_svd_draft_head() ? "on" : "off",
              draft.vram_reserve / 1048576.0,
              std::chrono::duration<double>(td1 - td0).count());
  return dflash_eng;
}

int cmd_run(int argc, char** argv) {
  std::string config_path;
  if (const char* ec = getenv_vx_axd_vxd("VX_CONFIG", "AXD_CONFIG", "VXD_CONFIG")) config_path = ec;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vx dense run [<model.fitq|model.gguf|dir|hf:org/repo[:quant]>] [options]\n"
          "  --model <path|dir|hf:...>    Model file, directory bundle, or HuggingFace repo\n"
          "  --config <file.toml|.json>   Load defaults from config file (CLI flags override)\n"
          "  --cache-dir <dir>            Override local model cache directory\n"
          "  --drafter <path|suffix|none> Speculative drafter (auto-discovered unless --no-drafter)\n"
          "  --draft-svd-head <bin|off>   Optional SVD low-rank shortlist head for DFlash drafter\n"
          "  --no-drafter                 Disable drafter auto-discovery & speculative decoding\n"
          "  --mmproj <vision.gguf>       Vision projector (auto-discovered unless --no-vision)\n"
          "  --no-vision                  Disable vision auto-discovery\n"
          "  --prompt <text> | --prompt-file <sparkdash.json> | --prefill-only <len>\n"
          "  --ctx <auto|N>               Context length (integer or 'auto')\n"
          "  --max-tokens <N>             Max generated tokens (default: 128)\n"
          "  --temp <float>               Sampling temperature (repeatable, default: 0.0)\n"
          "  --device <idx> | --devices <0,1> [--tensor-split|--gpu-share auto|70:30]\n"
          "  --kv-q8|--kv-f16|--kv-fp4|--kv-mode <mode>  --lora <adapter.gguf[:scale]>  --engram-adapter <file.vxeg>\n");
      return 0;
    }
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string draft_svd_head_arg;
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::filesystem::path cache_dir;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
  std::vector<std::string> image_paths;
  std::string prompt_text = "Write a fast binary search function in C++:";
  std::vector<std::string> prompt_files;
  std::vector<int> prefill_only_lens;
  std::vector<float> temps;
  int max_tokens = 128;
  int max_ctx = 4096;
  bool auto_ctx = false;
  int device = 0;
  std::vector<int> devices_list;
  int tp_world_req = 0;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  std::string engram_adapter_path;
  bool allow_remote_images = false;
  int threads = 0;
  int spec_m = 0;  // 0 = auto (32 with a drafter or offload, 1 or 8 on Volta with Q4_K, else 16)
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool vram_margin_explicit = false;
  float relax_r = 0.0f;        // Default 100% strict lossless
  float relax_r_prose = 0.0f;  // Default 100% strict lossless
  bool no_relax = false;
  std::optional<bool> explicit_no_relax;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  bool explicit_kv_cli = false;
  bool exact_fp32 = false;
  std::optional<bool> explicit_exact_fp32;
  bool force_paged_kv = false;
  int paged_kv_tokens = 0;
  int dflash_slots_req = 0;
  int prefill_chunk = 0;  // 0 = auto; >0 = explicit --prefill-chunk N
  bool unlock_concurrency = false;
  bool cli_positional_model_seen = false;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = getenv_axd_vxd("AXD_REASONING_EFFORT", "VXD_REASONING_EFFORT")) {
    reasoning_effort = env_re;
  } else if (const char* env_th = getenv_axd_vxd("AXD_CHAT_THINK", "VXD_CHAT_THINK")) {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }

  static const std::unordered_set<std::string_view> kRunValFlags = {
      "config", "cache-dir", "model", "drafter", "draft-svd-head", "mmproj",
      "vision-mode", "vision-vram-layers", "vision-tokens", "max-soft-tokens",
      "image", "prompt", "prompt-file", "max-tokens", "ctx", "max-context",
      "device", "devices", "stages", "parallel", "tp-link", "gpu-share",
      "tensor-split", "paged-kv-tokens", "kv-pool-tokens", "chunked-prefill",
      "prefill-chunk", "dflash-slots", "lora", "engram-adapter", "threads",
      "prefill-only", "spec-m", "reps", "cooldown-temp", "cooldown-sec",
      "temp", "temperature", "relax", "relax-prose", "geglu-skip", "dma-ratio",
      "wddm-margin-mib", "vram-margin-mb", "kv-mode", "kv", "reasoning-effort"};
  const std::unordered_set<std::string> explicit_keys =
      collect_explicit_cli_keys(argc, argv, kRunValFlags);
  bool cli_explicit_drafter = false;
  bool cli_explicit_mmproj = false;

  if (!config_path.empty()) {
    std::map<std::string, std::string> kv;
    std::string cfg_err;
    if (!axd::cli::load_config_file(vx::platform::utf8_path(config_path), kv, cfg_err)) {
      vx::fail("vx dense run: {}", cfg_err);
    }
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    if (!explicit_keys.count("model")) {
      if (auto v = get_k("model"); !v.empty()) model_path = v;
    }
    if (!explicit_keys.count("drafter")) {
      if (auto v = get_k("drafter"); !v.empty()) { drafter_arg = v; explicit_drafter = true; no_drafter = (v == "none"); }
    }
    if (!explicit_keys.count("no-drafter") && !explicit_keys.count("drafter")) {
      if (auto v = get_k("no-drafter"); parse_cfg_bool_true(v)) { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    }
    if (!explicit_keys.count("mmproj")) {
      if (auto v = get_k("mmproj"); !v.empty()) { mmproj_path = v; explicit_mmproj = true; no_vision = false; }
    }
    if (!explicit_keys.count("no-vision") && !explicit_keys.count("mmproj")) {
      if (auto v = get_k("no-vision"); parse_cfg_bool_true(v)) { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    }
    if (!explicit_keys.count("ctx")) {
      if (auto v = get_k("ctx"); !v.empty()) {
        std::string err;
        if (!axd::cli::parse_ctx_flag(v, max_ctx, auto_ctx, err)) vx::fail("config:ctx: {}", err);
      }
    }
    if (!explicit_keys.count("kv-mode")) {
      if (auto v = get_k("kv-mode"); !v.empty()) apply_kv_mode_str(v, kv_q8, kv_fp4, &kv_xq_bits);
    }
    if (!explicit_keys.count("device") && !explicit_keys.count("devices")) {
      if (auto v = get_k("device"); !v.empty()) { device = axd::cli::parse_strict_int_flag(v, "config:device"); devices_list.clear(); }
    }
    if (!explicit_keys.count("devices")) {
      if (auto v = get_k("devices"); !v.empty()) devices_list = parse_int_csv(v);
    }
    if (!explicit_keys.count("gpu-share")) {
      if (auto v = get_k("gpu-share"); !v.empty()) gpu_share = parse_double_csv(v);
      if (auto v = get_k("tensor-split"); !v.empty()) gpu_share = parse_double_csv(v);
    }
  }
  if (const char* v = getenv_vx_axd_vxd("VX_CTX", "AXD_CTX", "VXD_CTX")) {
    std::string err;
    if (!axd::cli::parse_ctx_flag(v, max_ctx, auto_ctx, err)) vx::fail("VX_CTX: {}", err);
  }

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    bool bval = false;
    if (a == "--config") { (void)next(); }
    else if (a == "--cache-dir") cache_dir = vx::platform::utf8_path(std::string(next()));
    else if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") { drafter_arg = std::string(next()); explicit_drafter = true; cli_explicit_drafter = true; no_drafter = (drafter_arg == "none"); }
    else if (a == "--draft-svd-head") draft_svd_head_arg = std::string(next());
    else if (parse_dense_bool_arg(a, "--no-drafter", bval)) {
      if (bval) { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
      else { no_drafter = false; if (!cli_explicit_drafter && drafter_arg == "none") { drafter_arg = "suffix"; explicit_drafter = false; } }
    }
    else if (a == "--mmproj") { mmproj_path = std::string(next()); explicit_mmproj = true; cli_explicit_mmproj = true; no_vision = mmproj_path.empty(); }
    else if (parse_dense_bool_arg(a, "--no-vision", bval)) {
      if (bval) { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
      else { no_vision = false; if (!cli_explicit_mmproj && mmproj_path.empty()) explicit_mmproj = false; }
    }
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = axd::cli::parse_strict_int_flag(next(), "--vision-vram-layers");
    else if (a == "--vision-tokens" || a == "--max-soft-tokens") vision_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), "--vision-tokens"));
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = axd::cli::parse_strict_int_flag(next(), "--max-tokens");
    else if (a == "--ctx" || a == "--max-context") {
      std::string err;
      if (!axd::cli::parse_ctx_flag(next(), max_ctx, auto_ctx, err)) vx::fail("vx dense run: {}", err);
    }
    else if (a == "--device") { device = axd::cli::parse_strict_int_flag(next(), "--device"); devices_list.clear(); }
    else if (a == "--devices" || a == "--stages") devices_list = parse_int_csv(next());
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (parse_dense_bool_arg(a, "--pp", bval)) {
      if (bval) parallel_pref = axd::plan::ParallelPref::Pipeline;
      else if (parallel_pref == axd::plan::ParallelPref::Pipeline) parallel_pref = axd::plan::ParallelPref::Auto;
    }
    else if (a == "--tp") tp_world_req = parse_tp_cli_flag(i, argc, argv, parallel_pref);
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--gpu-share" || a == "--tensor-split") gpu_share = parse_double_csv(next());
    else if (parse_dense_bool_arg(a, "--paged-kv", bval)) force_paged_kv = bval;
    else if (a == "--paged-kv-tokens" || a == "--kv-pool-tokens") {
      paged_kv_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), std::string(a).c_str()));
    }
    else if (a == "--chunked-prefill" || a == "--prefill-chunk") {
      prefill_chunk = parse_prefill_chunk_cli_value(next(), std::string(a).c_str());
    }
    else if (a == "--dflash-slots") dflash_slots_req = parse_dflash_slots_arg(next(), "--dflash-slots");
    else if (parse_dense_bool_arg(a, "--unlock-concurrency", bval) ||
             parse_dense_bool_arg(a, "--max-slots-unlock", bval)) unlock_concurrency = bval;
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--engram-adapter") engram_adapter_path = std::string(next());
    else if (parse_dense_bool_arg(a, "--allow-remote-images", bval)) allow_remote_images = bval;
    else if (a == "--threads") threads = axd::cli::parse_strict_int_flag(next(), "--threads");
    else if (a == "--prefill-only") prefill_only_lens.push_back(axd::cli::parse_strict_int_flag(next(), "--prefill-only"));
    else if (a == "--spec-m") spec_m = axd::cli::parse_strict_int_flag(next(), "--spec-m");
    else if (a == "--reps") reps = std::max(1, axd::cli::parse_strict_int_flag(next(), "--reps"));
    else if (a == "--cooldown-temp") cooldown_temp = std::max(0, axd::cli::parse_strict_int_flag(next(), "--cooldown-temp"));
    else if (a == "--cooldown-sec") cooldown_sec = std::max(0, axd::cli::parse_strict_int_flag(next(), "--cooldown-sec"));
    else if (a == "--temp" || a == "--temperature") temps.push_back(static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--temp")));
    else if (a == "--relax") {
      relax_r = static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--relax"));
      no_relax = (relax_r <= 0.0f);
      explicit_no_relax = no_relax;
    }
    else if (a == "--relax-prose") {
      relax_r_prose = static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--relax-prose"));
      explicit_relax_prose = true;
      if (relax_r_prose > 0.0f && !explicit_no_relax.has_value()) {
        no_relax = false;
        explicit_no_relax = false;
      }
    }
    else if (parse_dense_bool_arg(a, "--no-relax", bval)) {
      no_relax = bval;
      explicit_no_relax = bval;
      if (bval) { relax_r = 0.0f; relax_r_prose = 0.0f; }
    }
    else if (parse_dense_bool_arg(a, "--exact-fp32", bval)) {
      exact_fp32 = bval;
      explicit_exact_fp32 = bval;
    }
    else if (a == "--geglu-skip") geglu_skip = axd::cli::parse_strict_double_flag(next(), "--geglu-skip");
    else if (a == "--dma-ratio") dma_ratio = axd::cli::parse_strict_double_flag(next(), "--dma-ratio");
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
      vram_margin_explicit = true;
    }
    else if (parse_dense_bool_arg(a, "--kv-q8", bval)) { if (bval) { kv_q8 = true; kv_fp4 = false; kv_xq_bits = 0; explicit_kv_cli = true; } }
    else if (parse_dense_bool_arg(a, "--kv-f16", bval)) { if (bval) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 0; explicit_kv_cli = true; } }
    else if (parse_dense_bool_arg(a, "--kv-fp4", bval) || parse_dense_bool_arg(a, "--kv-q4", bval) ||
             parse_dense_bool_arg(a, "--kv-nvfp4", bval) || parse_dense_bool_arg(a, "--kv-nvfp4-raw", bval)) {
      if (bval) { kv_q8 = true; kv_fp4 = true; kv_xq_bits = 0; explicit_kv_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq2", bval)) { if (bval) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 2; explicit_kv_cli = true; } }
    else if (parse_dense_bool_arg(a, "--kv-xq3", bval)) { if (bval) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 3; explicit_kv_cli = true; } }
    else if (parse_dense_bool_arg(a, "--kv-xq4", bval)) { if (bval) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 4; explicit_kv_cli = true; } }
    else if (a == "--kv-mode" || a == "--kv") { apply_kv_mode_str(next(), kv_q8, kv_fp4, &kv_xq_bits); explicit_kv_cli = true; }
    else if (parse_dense_bool_arg(a, "--chat", bval)) chat_mode = bval ? 1 : 0;
    else if (parse_dense_bool_arg(a, "--no-chat", bval)) chat_mode = bval ? 0 : 1;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string> kRunFlags = {
          "--model", "--config", "--cache-dir", "--drafter", "--draft-svd-head", "--no-drafter", "--mmproj", "--no-vision",
          "--vision-mode", "--vision-vram-layers", "--vision-tokens", "--max-soft-tokens", "--image", "--prompt", "--prompt-file", "--max-tokens",
          "--ctx", "--device", "--devices", "--parallel", "--pp", "--tp", "--tp-link", "--gpu-share", "--tensor-split",
          "--paged-kv", "--paged-kv-tokens", "--kv-pool-tokens", "--chunked-prefill", "--prefill-chunk",
          "--dflash-slots", "--unlock-concurrency", "--max-slots-unlock", "--lora", "--engram-adapter", "--allow-remote-images",
          "--threads", "--prefill-only", "--spec-m", "--reps", "--cooldown-temp", "--cooldown-sec", "--temp",
          "--relax", "--relax-prose", "--no-relax", "--geglu-skip", "--dma-ratio", "--vram-margin-mb",
          "--wddm-margin-mib", "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-q4", "--kv-nvfp4", "--kv-nvfp4-raw",
          "--kv-xq2", "--kv-xq3", "--kv-xq4",
          "--kv-mode", "--chat", "--no-chat", "--reasoning-effort", "--help"};
      fail_unknown_flag("vx dense run", a, kRunFlags);
    }
  }
  (void)unlock_concurrency;
  if (dflash_slots_req < 0) {
    no_drafter = true;
    drafter_arg = "none";
    explicit_drafter = true;
  }
  if (!explicit_no_relax.has_value()) {
    if (const char* nr = getenv_axd_vxd("AXD_NO_RELAX", "VXD_NO_RELAX"); nr && std::atoi(nr) != 0) {
      no_relax = true;
      relax_r = 0.0f;
      relax_r_prose = 0.0f;
    }
  }
  if (no_relax) {
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && relax_r <= 0.0f) {
    relax_r_prose = 0.0f;
  }
  if (model_path.empty()) vx::fail("vx dense run: specify a model path, directory, hf:org/repo, or --model <path>");
  if (!auto_ctx && max_ctx < 128) vx::fail("vx dense run: --ctx must be >= 128");
  if (max_tokens < 1) vx::fail("vx dense run: --max-tokens must be >= 1");
  if (spec_m < 0 || spec_m > 32) vx::fail("vx dense run: --spec-m must be 0 (auto) or in [1, 32]");
  if (device < 0) vx::fail("vx dense run: --device must be >= 0");
  if (temps.empty()) temps.push_back(0.0f);

  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, cache_dir);

  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0 && max_ctx < pf_len + 64) {
      max_ctx = pf_len + 64;
      auto_ctx = false;
    }
  }

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    cases.push_back(LoadedPrompt{"inline", prompt_text, ""});
  }

  materialize_tp_devices(tp_world_req, parallel_pref, devices_list, "vx dense run");
  if (!devices_list.empty()) device = devices_list[0];
  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);
  std::string gpu_pci_id;
  for (const auto& g : pr.gpus) {
    if (g.index == device) {
      gpu_pci_id = g.pci_bus_id;
      break;
    }
  }

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = axd::fitq::is_any_fitq_path(model_fs_path);

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd run: missing companion tokenizer.json for FITQ model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  const bool use_chat = (chat_mode == 1) ||
                        (chat_mode == -1 && (model_spec.family == axd::model::Family::Gemma4 ||
                                             model_spec.family == axd::model::Family::Gemma3 ||
                                             model_spec.family == axd::model::Family::Gemma2 ||
                                             model_spec.family == axd::model::Family::MuseGlimmer ||
                                             model_spec.family == axd::model::Family::Qwen ||
                                             model_spec.family == axd::model::Family::Llama ||
                                             model_spec.family == axd::model::Family::Mistral ||
                                             model_spec.family == axd::model::Family::Phi ||
                                             model_spec.family == axd::model::Family::DeepSeek ||
                                             model_spec.chat_template_hint != axd::model::ChatTemplateKind::Auto));

  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  PreparedCliDrafter draft = prepare_cli_drafter(
      drafter_arg, draft_svd_head_arg, model_path, is_fitq1_model, model_spec, max_ctx, 1, /*allow_companion_ar=*/true);

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty() && vision_mode == axd::vision::VisionOffloadMode::Vram) {
    const uint64_t mm_sz = estimate_vision_mmproj_size_bytes(mmproj_path);
    if (mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
  }

  auto engram_adapter = load_cli_engram_adapter(engram_adapter_path, model_spec);
  const uint64_t engram_vram_reserve = engram_adapter ? engram_adapter->estimate_vram_bytes(512) : 0ull;

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.paged_kv_pool_tokens = (force_paged_kv && paged_kv_tokens == 0) ? max_ctx : paged_kv_tokens;
  popts.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.kv_xq_bits = kv_xq_bits;
  popts.devices = devices_list;
  popts.parallel_pref = parallel_pref;
  if (parallel_pref == axd::plan::ParallelPref::TensorParallel &&
      (devices_list.size() == 2 || devices_list.size() == 4)) {
    popts.tp_world = static_cast<int>(devices_list.size());
  }
  popts.tp_link_mode = tp_link_mode;
  popts.tp_keep_full_head_on_rank0 =
      ((devices_list.size() == 2 || devices_list.size() == 4) &&
       parallel_pref != axd::plan::ParallelPref::Pipeline && draft.is_dflash);
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr, device);
  validate_gguf_tp_kv_fp4_or_fail(model_spec, popts, "RUN");
  bool eff_exact_fp32_run = exact_fp32;
  if (!explicit_exact_fp32.has_value()) {
    if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
      eff_exact_fp32_run = true;
    }
  }
  if (eff_exact_fp32_run && !explicit_kv_cli && !popts.kv_fp4 && popts.kv_xq_bits == 0) {
    popts.kv_fp8_or_q8 = false;
  }
  popts.drafter_loaded = draft.requested;
  popts.drafter_vram_bytes = draft.vram_reserve;
  popts.lora_vram_bytes += engram_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.vram_margin_explicit = vram_margin_explicit;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  popts.dma_share_override = dma_ratio;
  popts.enforce_host_ram_preflight = true;
  if (auto_ctx) {
    const auto rec = axd::plan::recommend_auto_context_length(
        model_spec, hw, popts, {},
        [&](int cand_ctx, axd::plan::PlanOptions& po) {
          if (force_paged_kv && paged_kv_tokens == 0) po.paged_kv_pool_tokens = cand_ctx;
          if (draft.has_dflash_source()) {
            po.drafter_vram_bytes = draft.estimate_vram(cand_ctx, 1);
            po.drafter_loaded = true;
          }
        });
    max_ctx = rec.recommended_context;
    popts.max_context = max_ctx;
    if (force_paged_kv && paged_kv_tokens == 0) popts.paged_kv_pool_tokens = max_ctx;
    if (draft.has_dflash_source()) {
      draft.vram_reserve = draft.estimate_vram(max_ctx, 1);
      popts.drafter_vram_bytes = draft.vram_reserve;
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (%s)\n",
                max_ctx, hw.gpu_name.c_str(), rec.reason.c_str());
  } else {
    warn_if_ctx_exceeds_train("RUN", auto_ctx, max_ctx, model_spec);
  }
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (spec_m <= 0) &&
                              (draft.is_dflash || (splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  const int auto_rows = (auto_wide_spec && draft.is_dflash)
      ? auto_verify_rows(model_spec, hw, splan, popts.devices.size()) : 0;
  apply_volta_auto_window(auto_rows, draft, popts);
  const int eff_spec_m = (drafter_arg == "none") ? 1 : (auto_wide_spec ? (auto_rows > 0 ? auto_rows : 32) : ((spec_m > 0) ? spec_m : 16));
  if (auto_wide_spec) {
    popts.spec_window_m = eff_spec_m;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.paged_kv_pool_tokens = (force_paged_kv && paged_kv_tokens == 0) ? max_ctx : paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.kv_xq_bits = kv_xq_bits;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.engram_adapter = engram_adapter;
  if (prefill_chunk > 0) ecfg.prefill_superchunk_micro = prefill_chunk;
  ecfg.reserved_vram_after_engine = draft.vram_reserve + vision_vram_reserve;
  if (!mmproj_path.empty() && vision_mode != axd::vision::VisionOffloadMode::Stream && vision_vram_reserve == 0) {
    const uint64_t mm_sz = estimate_vision_mmproj_size_bytes(mmproj_path);
    if (mm_sz > 0) ecfg.reserved_vram_after_engine += std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
  }
  ecfg.exact_fp32_fitq = eff_exact_fp32_run;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  if (is_fitq1_model) {
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().pf_pinned_layers, model_spec.n_layer,
              target_eng.stats().unpacked_i8_layers, model_spec.n_layer);
  if (target_eng.tp_world() > 1) {
    std::printf(", tp=%d[%s]", target_eng.tp_world(), target_eng.tp_link_label().c_str());
  }
  if (const int ds = axd::spec::parse_decode_split_env(); ds > 0) {
    std::printf(", decode_split=%d", ds);
  }
  std::printf(")\n");

  if (!prefill_only_lens.empty()) {
    std::vector<int32_t> warm(256, 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
      std::vector<int32_t> pf_toks(static_cast<size_t>(pf_len));
      for (int i = 0; i < pf_len; ++i) pf_toks[static_cast<size_t>(i)] = 100 + (i % 2048);
      const bool full_vram_chunked =
          (prefill_chunk > 0 && static_cast<size_t>(prefill_chunk) < pf_toks.size() &&
           (splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) == 0);
      double best_ms = 1e30;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, "prefill");
        target_eng.reset_kv();
        const auto t0 = std::chrono::steady_clock::now();
        if (full_vram_chunked) {
          const size_t step = static_cast<size_t>(prefill_chunk);
          for (size_t off = 0; off < pf_toks.size(); off += step) {
            const size_t take = std::min(step, pf_toks.size() - off);
            (void)target_eng.prefill(std::span<const int32_t>(pf_toks.data() + off, take), nullptr);
          }
        } else {
          (void)target_eng.prefill(pf_toks, nullptr);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best_ms = std::min(best_ms, ms);
      }
      std::printf("[PREFILL] tokens=%d best_of_%d_ms=%.2f tok_s=%.1f\n",
                  pf_len, reps, best_ms, pf_len * 1000.0 / best_ms);
    }
    if (prompt_files.empty()) return 0;
  }

  if (draft.has_dflash_source()) {
    dflash_eng = init_dflash_drafter_or_fallback(
        "vx dense run", parallel_pref, draft, target_eng, device, max_ctx, 1, nullptr);
  } else if (draft.requested && draft.draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft.draft_rw->spec, hw, splan, max_ctx, kv_q8, kv_fp4, kv_xq_bits, vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.engram_adapter.reset();
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft.draft_rw, dplan, decfg);
    draft.draft_rw.reset();
    draft.clear_source();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.max_soft_tokens = vision_tokens;
    vcfg.max_soft_tokens_cap = target_eng.stats().max_batch;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vision_eng = open_vision_encoder_any(mmproj_path, vcfg);
    if (vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }
  if (!image_paths.empty() && !vision_eng) {
    vx::fail("axd run: --image requires --mmproj <vision.gguf>");
  }

  std::vector<axd::vision::VisionEncodeResult> cli_encoded_images;
  if (vision_eng && !image_paths.empty()) {
    cli_encoded_images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
      const auto rgb = axd::vision::load_image_from_source(ip, true, allow_remote_images);
      auto er = vision_eng->encode_rgb(rgb);
      std::printf("[VISION] Encoded '%s' (%dx%d -> grid %dx%d, %d tokens, pre=%.1f ms, enc=%.1f ms)\n",
                  ip.c_str(), rgb.width, rgb.height, er.grid_h, er.grid_w, er.num_merged_tokens,
                  er.preprocess_ms, er.encode_ms);
      cli_encoded_images.push_back(std::move(er));
    }
  }

  int32_t muse_start_id = -1, muse_eom_id = -1, muse_msg_id = -1;
  if (model_spec.family == axd::model::Family::MuseGlimmer) {
    muse_start_id = tok.find_token_id("<|start|>");
    muse_eom_id = tok.find_token_id("<|eom|>");
    muse_msg_id = tok.find_token_id("<|message|>");
  }
  std::vector<int32_t> extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<int32_t> all_end_toks = extra_eos;
  if (tok.eos_id() >= 0 && std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
    all_end_toks.push_back(tok.eos_id());
  }

  std::shared_ptr<const axd::spec::VocabByteTrie> vocab_trie;

  for (float temp : temps) {
    for (const auto& c : cases) {
      std::string formatted = c.text;
      std::string route_tag = "raw";
      axd::server::MuseInitialChannel muse_init_chan = axd::server::MuseInitialChannel::User;
      if (use_chat) {
        const bool already_wrapped =
            (formatted.find("<|start|>") != std::string::npos) ||
            (formatted.find("<|turn>") != std::string::npos) ||
            (formatted.find("<start_of_turn>") != std::string::npos) ||
            (formatted.find("<|im_start|>") != std::string::npos) ||
            (formatted.find("<|start_header_id|>") != std::string::npos) ||
            (formatted.find("[INST]") != std::string::npos) ||
            (formatted.find("<|user|>") != std::string::npos) ||
            (formatted.find("<\xef\xbd\x9c" "User\xef\xbd\x9c>") != std::string::npos) ||
            (formatted.find("[|user|]") != std::string::npos);
        if (!already_wrapped) {
          std::string user_body = formatted;
          if (!cli_encoded_images.empty()) {
            std::string prefix;
            for (size_t k = 0; k < cli_encoded_images.size(); ++k) {
              prefix += axd::server::kImagePlaceholderSentinel;
            }
            user_body = prefix + user_body;
          }
          axd::server::ChatMessage um;
          um.role = "user";
          um.content = user_body;
          um.images = image_paths;
          std::vector<axd::server::ChatMessage> msgs = {std::move(um)};

          const bool has_schema = !c.json_schema.empty();
          bool think_on = false;
          if (model_spec.family == axd::model::Family::MuseGlimmer) {
            if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
              think_on = false;
            } else if (reasoning_effort == "auto") {
              think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
            } else {
              think_on = true;
            }
            route_tag = think_on ? "to=self" : "to=user";
          } else {
            think_on = (!has_schema && reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
            route_tag = axd::model::family_name(model_spec.family);
          }
          axd::server::ChatFormatOptions fopts;
          fopts.enable_thinking = think_on;
          fopts.reasoning_effort = reasoning_effort;
          fopts.response_schema_json = c.json_schema;
          fopts.template_hint = model_spec.chat_template_hint;
          formatted = axd::server::format_chat_messages(model_spec.family, msgs, fopts, &muse_init_chan);
        }
      } else if (!cli_encoded_images.empty() && formatted.find("<|patch|>") == std::string::npos) {
        std::string prefix;
        for (size_t k = 0; k < cli_encoded_images.size(); ++k) prefix += "<|patch|>";
        formatted = prefix + formatted;
      }

      auto prompt_ids = tok.encode(formatted);
      std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
      if (vision_eng && !cli_encoded_images.empty()) {
        std::vector<int32_t> expanded_ids;
        axd::server::expand_vision_placeholders(prompt_ids, cli_encoded_images, vision_eng->spec(),
                                                expanded_ids, mm_spans);
        prompt_ids = std::move(expanded_ids);
      }
      const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
      if (avail_gen < 1) {
        vx::fail("axd run: prompt length ({} tokens) exceeds --ctx {}", prompt_ids.size(), max_ctx);
      }
      const int eff_max_tokens = std::min(max_tokens, avail_gen);

      std::unique_ptr<axd::spec::JsonSchemaGrammar> grammar;
      if (!c.json_schema.empty()) {
        if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
        grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(c.json_schema, vocab_trie, all_end_toks);
      }

      axd::spec::SpecConfig scfg;
      scfg.window_size = eff_spec_m;
      scfg.temperature = temp;
      const bool active_relax = (!no_relax) && (temp <= 0.0f) && (!grammar) && (eff_spec_m > 1) && (relax_r > 0.0f || relax_r_prose > 0.0f);
      scfg.relax_r = active_relax ? relax_r : 0.0f;
      scfg.relax_r_prose = active_relax ? relax_r_prose : 0.0f;
      scfg.adaptive_relax = true;
      scfg.extra_eos_ids = extra_eos;
      scfg.grammar = grammar.get();
      scfg.tokenizer = &tok;
      scfg.mm_spans = mm_spans;

      if (reps > 1) {
        scfg.seed = 999;
        (void)axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
      }

      axd::spec::SpecResult best_res;
      double best_tps = -1.0;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, c.label.c_str());
        scfg.seed = 42 + static_cast<uint64_t>(r);
        auto res = axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
        if (res.tok_per_sec() > best_tps) {
          best_tps = res.tok_per_sec();
          best_res = std::move(res);
        }
      }

      std::string decoded;
      std::string decoded_thinking;
      if (model_spec.family == axd::model::Family::MuseGlimmer && use_chat && !grammar) {
        axd::server::MuseOutputStreamParser mp(
            tok, muse_start_id, muse_eom_id, muse_msg_id, muse_init_chan);
        axd::server::MuseParsedChunk ch;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          mp.push_token(tid, ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        }
        mp.finish(ch);
        decoded_thinking += ch.reasoning_delta;
        decoded += ch.content_delta;
      } else if (use_chat && !grammar && model_spec.family != axd::model::Family::Gemma4) {
        const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);
        axd::server::ThinkTagStreamParser tp(false);
        axd::tok::StreamDecoder sdec(tok);
        std::string r_d, c_d;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          tp.push_token(tid, think_ids, sdec, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        const std::string rem = sdec.flush();
        if (!rem.empty()) {
          tp.push(rem, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        tp.finish(r_d, c_d);
        decoded_thinking += r_d;
        decoded += c_d;
      } else {
        decoded = tok.decode(best_res.tokens, true);
      }
      bool schema_prefix_ok = false;
      bool schema_complete_ok = false;
      if (grammar) {
        auto st = grammar->start_state();
        schema_prefix_ok = grammar->step_bytes(st, decoded);
        schema_complete_ok = schema_prefix_ok && grammar->can_end(st);
      }

      std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse-60%" : "yes";
      if (geglu_skip <= 0.0 && active_relax) {
        char rb[96];
        std::snprintf(rb, sizeof(rb), "relaxed(R=%.2f/%.2f,rel=%llu)",
                      scfg.relax_r, scfg.relax_r_prose,
                      static_cast<unsigned long long>(best_res.relaxed_accepts));
        lossless_str = rb;
      }
      if (!decoded_thinking.empty()) {
        std::printf("\n--- Thinking [%s] ---\n%s\n", c.label.c_str(), decoded_thinking.c_str());
      }
      std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                  c.label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
      std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | lossless=%s\n",
                  c.label.c_str(), route_tag.c_str(), temp,
                  grammar ? "yes" : "no",
                  grammar ? (schema_complete_ok ? "(valid-complete)" : (schema_prefix_ok ? "(valid-prefix)" : "(INVALID)")) : "",
                  prompt_ids.size(), best_res.prefill_ms,
                  best_res.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / best_res.prefill_ms) : 0.0,
                  reps, best_res.tokens.size(), best_res.gen_ms, best_res.tok_per_sec(),
                  best_res.mean_tau(), static_cast<unsigned long long>(best_res.rounds),
                  best_res.draft_ms,
                  static_cast<unsigned long long>(best_res.suffix_bypasses),
                  target_eng.stats().last_step_xwait_ms,
                  target_eng.stats().last_step_cpu_ms,
                  lossless_str.c_str());
    }
  }
  return 0;
}

std::atomic<axd::server::OpenAIServer*> g_active_server{nullptr};
std::atomic<bool> g_chat_generating{false};
std::atomic<bool> g_chat_cancel{false};
std::atomic<bool> g_chat_exit{false};
void handle_shutdown_signal(int) {
  if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
}
void handle_chat_signal(int sig) {
  if (sig == SIGINT && g_chat_generating.load(std::memory_order_acquire)) {
    g_chat_cancel.store(true, std::memory_order_release);
#if defined(_WIN32)
    std::signal(SIGINT, handle_chat_signal);
#endif
    return;
  }
  g_chat_exit.store(true, std::memory_order_release);
}

void install_dense_signal_handler(void (*handler)(int)) {
#if !defined(_WIN32)
  struct sigaction sa{};
  sa.sa_handler = handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // Omit SA_RESTART so Ctrl-C interrupts blocking getline/read immediately
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
#else
  std::signal(SIGINT, handler);
#if defined(SIGTERM)
  std::signal(SIGTERM, handler);
#endif
#endif
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT ||
      ctrl_type == CTRL_SHUTDOWN_EVENT) {
    if (auto* s = g_active_server.load(std::memory_order_acquire)) s->request_stop();
    return TRUE;
  }
  return FALSE;
}
BOOL WINAPI handle_chat_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
    if (g_chat_generating.load(std::memory_order_acquire)) {
      g_chat_cancel.store(true, std::memory_order_release);
    } else {
      g_chat_exit.store(true, std::memory_order_release);
    }
    return TRUE;
  }
  if (ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
    g_chat_cancel.store(true, std::memory_order_release);
    g_chat_exit.store(true, std::memory_order_release);
    return TRUE;
  }
  return FALSE;
}
#endif

bool read_chat_line_utf8(std::string& out) {
  out.clear();
#if defined(_WIN32)
  HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
  DWORD cmode = 0;
  if (h_in != nullptr && h_in != INVALID_HANDLE_VALUE && GetConsoleMode(h_in, &cmode)) {
    std::wstring wbuf;
    wchar_t chunk[512];
    while (true) {
      DWORD nread = 0;
      if (!ReadConsoleW(h_in, chunk, static_cast<DWORD>(std::size(chunk)), &nread, nullptr) || nread == 0) {
        if (wbuf.empty()) return false;
        break;
      }
      bool got_eol = false;
      for (DWORD j = 0; j < nread; ++j) {
        if (chunk[j] == L'\x1a' && wbuf.empty() && j == 0) return false;
        if (chunk[j] == L'\n') {
          got_eol = true;
          break;
        }
        if (chunk[j] != L'\r') wbuf.push_back(chunk[j]);
      }
      if (got_eol) break;
    }
    if (!wbuf.empty()) {
      const int need = WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()),
                                           nullptr, 0, nullptr, nullptr);
      if (need > 0) {
        out.resize(static_cast<size_t>(need));
        WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), static_cast<int>(wbuf.size()),
                            out.data(), need, nullptr, nullptr);
      }
    }
    return true;
  }
#endif
  if (!std::getline(std::cin, out)) return false;
  while (!out.empty() && (out.back() == '\r' || out.back() == '\n')) out.pop_back();
  return true;
}

bool read_chat_turn_utf8(std::string& out) {
  std::string first;
  if (!read_chat_line_utf8(first)) return false;
  if (first == "/ml" || first == "/multiline") {
    std::printf("[multi-line mode: end with \"\"\" or /end on its own line]\n");
    out.clear();
    std::string seg;
    bool any = false;
    while (!g_chat_exit.load(std::memory_order_acquire)) {
      std::printf("... ");
      std::fflush(stdout);
      if (!read_chat_line_utf8(seg)) return any;
      if (seg == "\"\"\"" || seg == "/end") break;
      if (any) out.push_back('\n');
      out += seg;
      any = true;
    }
    return true;
  }
  out = std::move(first);
  while (!out.empty() && out.back() == '\\' && !g_chat_exit.load(std::memory_order_acquire)) {
    out.pop_back();
    out.push_back('\n');
    std::printf("... ");
    std::fflush(stdout);
    std::string cont;
    if (!read_chat_line_utf8(cont)) break;
    out += cont;
  }
  return true;
}

struct DenseServeLoadParams {
  int device = 0;
  std::vector<int> devices_list;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<double> gpu_share;
  int max_ctx = 4096;
  bool auto_ctx = true;
  int max_slots = 1;
  bool exact_fp32 = false;
  std::optional<bool> explicit_exact_fp32;
  bool explicit_kv_cli = false;
  int paged_kv_tokens = 0;
  std::optional<bool> paged_kv_override;
  int dflash_slots = 0;
  bool unlock_concurrency = false;
  int threads = 0;
  int spec_m = 0;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool vram_margin_explicit = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  std::vector<std::string> lora_specs;
  std::string draft_svd_head_arg;
  std::string engram_adapter_path;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  int vision_tokens = 0;
};

// Computes the largest Paged KV pool token budget in `[max_ctx, max_ctx * max_slots]` (16-token block aligned)
// that preserves baseline FFN VRAM residency (never spilling 100% Full-VRAM weights to PCIe offload!) while
// retaining enough spare VRAM headroom for prefill `max_batch` promotion, `d_w_full_f16` scratch, and `logit_row_cap`.
int resolve_vram_aware_auto_paged_kv_pool(const axd::model::DenseModelSpec& model_spec,
                                          const axd::plan::HardwareEnvelope& hw,
                                          const axd::plan::PlanOptions& base_opts,
                                          int max_ctx,
                                          int max_slots) {
  const int safe_ctx = std::max(128, max_ctx);
  const int safe_slots = std::max(1, max_slots);
  if (safe_slots <= 1) return safe_ctx;

  const int64_t desired_i64 = std::min<int64_t>(
      static_cast<int64_t>(safe_ctx) * static_cast<int64_t>(safe_slots),
      static_cast<int64_t>(1 << 24));
  const int lo_toks = ((safe_ctx + 15) / 16) * 16;
  const int hi_toks = std::max(lo_toks, static_cast<int>((desired_i64 / 16LL) * 16LL));

  auto stage_spare_ok = [](const axd::plan::SplitPlan& sp, uint64_t min_spare) -> bool {
    if (sp.total_vram_used_bytes > sp.usable_vram_budget) return false;
    const uint64_t global_spare = sp.usable_vram_budget - sp.total_vram_used_bytes;
    if (sp.per_device_budgets.size() <= 1) {
      return global_spare >= min_spare;
    }
    for (const auto& b : sp.per_device_budgets) {
      const uint64_t used = b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes;
      if (used > b.usable_vram_bytes) return false;
      if ((b.usable_vram_bytes - used) < min_spare) return false;
    }
    return true;
  };

  axd::plan::PlanOptions po_min = base_opts;
  po_min.max_context = safe_ctx;
  po_min.max_slots = safe_slots;
  po_min.paged_kv_pool_tokens = lo_toks;
  axd::plan::SplitPlan sp_min{};
  try {
    sp_min = axd::plan::build_split_plan(model_spec, hw, po_min);
  } catch (const std::exception&) {
    return axd::plan::compute_auto_paged_kv_pool_tokens(safe_slots, safe_ctx, false, 0);
  }
  if (sp_min.attn_layers_in_vram != model_spec.n_layer) {
    return lo_toks;
  }

  uint64_t min_base_spare = (sp_min.usable_vram_budget > sp_min.total_vram_used_bytes)
                                ? (sp_min.usable_vram_budget - sp_min.total_vram_used_bytes)
                                : 0ull;
  if (sp_min.per_device_budgets.size() > 1) {
    for (const auto& b : sp_min.per_device_budgets) {
      const uint64_t used = b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes;
      const uint64_t st_spare = (b.usable_vram_bytes > used) ? (b.usable_vram_bytes - used) : 0ull;
      min_base_spare = std::min(min_base_spare, st_spare);
    }
  }

  const uint64_t rich_headroom =
      (hw.vram_total_bytes >= (36ull << 30))
          ? (2560ull << 20)
          : ((hw.vram_total_bytes >= (20ull << 30))
                 ? (hw.is_wddm ? (1024ull << 20) : (1792ull << 20))
                 : (hw.is_wddm ? (768ull << 20) : (1280ull << 20)));
  const uint64_t min_headroom = 768ull << 20;
  const uint64_t eff_headroom =
      (min_base_spare > rich_headroom + (512ull << 20)) ? rich_headroom : min_headroom;

  if (sp_min.ffn_vram_ratio < 0.999 || min_base_spare <= eff_headroom) {
    return lo_toks;
  }

  auto fits_pool = [&](int cand_toks) -> bool {
    axd::plan::PlanOptions po = base_opts;
    po.max_context = safe_ctx;
    po.max_slots = safe_slots;
    po.paged_kv_pool_tokens = cand_toks;
    try {
      const auto sp = axd::plan::build_split_plan(model_spec, hw, po);
      if (sp.attn_layers_in_vram != model_spec.n_layer) return false;
      if (sp.ffn_vram_ratio + 1e-3 < sp_min.ffn_vram_ratio) return false;
      if (base_opts.drafter_vram_bytes > 0 && sp_min.drafter_vram_bytes > 0 &&
          sp.drafter_vram_bytes < sp_min.drafter_vram_bytes) {
        return false;
      }
      return stage_spare_ok(sp, eff_headroom);
    } catch (const std::exception&) {
      return false;
    }
  };

  if (fits_pool(hi_toks)) return hi_toks;

  int lo_b = lo_toks / 16;
  int hi_b = hi_toks / 16;
  int best_b = lo_b;
  while (lo_b <= hi_b) {
    const int mid_b = lo_b + (hi_b - lo_b) / 2;
    if (fits_pool(mid_b * 16)) {
      best_b = mid_b;
      lo_b = mid_b + 1;
    } else {
      hi_b = mid_b - 1;
    }
  }
  return best_b * 16;
}

std::unique_ptr<axd::server::LoadedModelRuntime> load_dense_server_runtime(
    const std::string& model_path,
    const std::string& drafter_arg,
    const std::string& mmproj_path,
    const std::string& explicit_model_id,
    const std::string& quant_hint,
    uint64_t file_size_bytes,
    const vx::probe::Result& pr,
    const axd::plan::HardwareEnvelope& hw,
    const DenseServeLoadParams& lp) {
  auto rt = std::make_unique<axd::server::LoadedModelRuntime>();
  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = axd::fitq::is_any_fitq_path(model_fs_path);

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("vx dense serve: missing companion tokenizer.json for FITQ model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  rt->tokenizer = std::make_unique<axd::tok::Tokenizer>(std::move(vocab_cfg));

  std::string resolved_id = explicit_model_id;
  if (resolved_id.empty()) {
    resolved_id = is_fitq1_model ? model_spec.name : vx::platform::path_to_utf8(model_fs_path.stem());
  }

  int max_ctx = lp.max_ctx;
  int eff_spec_w = (drafter_arg == "none") ? 1 : ((lp.spec_m > 0) ? lp.spec_m : 16);
  const int eff_df_slots = (lp.dflash_slots > 0) ? std::min(lp.dflash_slots, lp.max_slots) : lp.max_slots;
  PreparedCliDrafter draft = prepare_cli_drafter(
      drafter_arg, lp.draft_svd_head_arg, model_path, is_fitq1_model, model_spec, max_ctx, eff_df_slots,
      /*allow_companion_ar=*/true);

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty()) {
    const uint64_t mm_sz = estimate_vision_mmproj_size_bytes(mmproj_path);
    if (lp.vision_mode == axd::vision::VisionOffloadMode::Vram) {
      if (mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
    } else if (lp.vision_mode != axd::vision::VisionOffloadMode::Stream) {
      vision_vram_reserve = (model_spec.family == axd::model::Family::MuseGlimmer)
                                ? (384ull * 1024 * 1024)
                                : (320ull * 1024 * 1024);
      if (mm_sz > 0) {
        vision_vram_reserve = std::min<uint64_t>(std::max<uint64_t>(vision_vram_reserve, mm_sz + (128ull << 20)), 512ull << 20);
      }
    }
  }

  auto engram_adapter = load_cli_engram_adapter(lp.engram_adapter_path, model_spec);
  const uint64_t engram_vram_reserve = engram_adapter ? engram_adapter->estimate_vram_bytes(512) : 0ull;

  const bool force_paged_kv = lp.paged_kv_override.value_or(false);
  const bool disable_paged_kv = lp.paged_kv_override.has_value() && !(*lp.paged_kv_override);
  const bool auto_paged_kv = (!disable_paged_kv && lp.max_slots > 1 && lp.paged_kv_tokens == 0);
  int eff_paged_kv_tokens =
      (lp.paged_kv_tokens > 0)
          ? lp.paged_kv_tokens
          : (auto_paged_kv
                 ? axd::plan::compute_auto_paged_kv_pool_tokens(lp.max_slots, max_ctx, false, 0)
                 : (force_paged_kv ? std::max(1, max_ctx) : 0));
  bool eff_exact_fp32 = lp.exact_fp32;
  if (!lp.explicit_exact_fp32.has_value()) {
    if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
      eff_exact_fp32 = true;
    }
  }
  bool eff_kv_q8 = lp.kv_q8;
  bool eff_kv_fp4 = lp.kv_fp4;
  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = lp.max_slots;
  popts.paged_kv_pool_tokens = eff_paged_kv_tokens;
  popts.spec_window_m = eff_spec_w;
  popts.kv_fp8_or_q8 = eff_kv_q8;
  popts.kv_fp4 = eff_kv_fp4;
  popts.kv_xq_bits = lp.kv_xq_bits;
  popts.devices = lp.devices_list;
  popts.parallel_pref = lp.parallel_pref;
  if (lp.parallel_pref == axd::plan::ParallelPref::TensorParallel &&
      (lp.devices_list.size() == 2 || lp.devices_list.size() == 4)) {
    popts.tp_world = static_cast<int>(lp.devices_list.size());
  }
  popts.tp_link_mode = lp.tp_link_mode;
  popts.tp_keep_full_head_on_rank0 =
      ((lp.devices_list.size() == 2 || lp.devices_list.size() == 4) &&
       lp.parallel_pref != axd::plan::ParallelPref::Pipeline && draft.is_dflash);
  popts.gpu_share = lp.gpu_share;
  populate_dense_device_hints(popts, pr, lp.device);
  validate_gguf_tp_kv_fp4_or_fail(model_spec, popts, "SERVE");
  if (eff_exact_fp32 && !lp.explicit_kv_cli && !popts.kv_fp4 && popts.kv_xq_bits == 0) {
    eff_kv_q8 = false;
    popts.kv_fp8_or_q8 = false;
  }
  popts.drafter_loaded = draft.requested;
  popts.drafter_vram_bytes = draft.vram_reserve;
  popts.lora_vram_bytes += engram_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = lp.vram_margin_bytes;
  popts.vram_margin_explicit = lp.vram_margin_explicit;
  popts.cpu_geglu_skip_ratio = lp.geglu_skip;
  popts.dma_share_override = lp.dma_ratio;
  popts.enforce_host_ram_preflight = true;

  if (lp.auto_ctx) {
    const auto rec = axd::plan::recommend_auto_context_length(
        model_spec, hw, popts, {},
        [&](int cand_ctx, axd::plan::PlanOptions& po) {
          if (auto_paged_kv) {
            po.paged_kv_pool_tokens = axd::plan::compute_auto_paged_kv_pool_tokens(lp.max_slots, cand_ctx, false, 0);
          } else if (force_paged_kv && lp.paged_kv_tokens == 0) {
            po.paged_kv_pool_tokens = std::max(1, cand_ctx);
          }
          if (draft.has_dflash_source()) {
            po.drafter_vram_bytes = draft.estimate_vram(cand_ctx, eff_df_slots);
            po.drafter_loaded = true;
          }
        });
    max_ctx = rec.recommended_context;
    popts.max_context = max_ctx;
    if (force_paged_kv && lp.paged_kv_tokens == 0 && !auto_paged_kv) {
      eff_paged_kv_tokens = std::max(1, max_ctx);
      popts.paged_kv_pool_tokens = eff_paged_kv_tokens;
    }
    if (draft.has_dflash_source()) {
      draft.vram_reserve = draft.estimate_vram(max_ctx, eff_df_slots);
      popts.drafter_vram_bytes = draft.vram_reserve;
    }
    std::printf("[CTX] Auto-selected --ctx %d for '%s' on %s (%s)\n",
                max_ctx, resolved_id.c_str(), hw.gpu_name.c_str(), rec.reason.c_str());
  } else {
    warn_if_ctx_exceeds_train("SERVE", lp.auto_ctx, max_ctx, model_spec);
  }

  if (auto_paged_kv) {
    eff_paged_kv_tokens = resolve_vram_aware_auto_paged_kv_pool(
        model_spec, hw, popts, max_ctx, lp.max_slots);
    popts.paged_kv_pool_tokens = eff_paged_kv_tokens;
    const int64_t full_slots_ctx = static_cast<int64_t>(max_ctx) * static_cast<int64_t>(lp.max_slots);
    std::printf("[KV] Auto-sized Paged KV pool: %d tokens (slots=%d, ctx=%d, full=%lld)\n",
                eff_paged_kv_tokens, lp.max_slots, max_ctx,
                static_cast<long long>(full_slots_ctx));
  }

  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (lp.spec_m <= 0) &&
                              (draft.is_dflash || (splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  const int auto_rows = (auto_wide_spec && draft.is_dflash)
      ? auto_verify_rows(model_spec, hw, splan, popts.devices.size()) : 0;
  apply_volta_auto_window(auto_rows, draft, popts);
  if (auto_wide_spec) {
    eff_spec_w = auto_rows > 0 ? auto_rows : 32;
    popts.spec_window_m = eff_spec_w;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = lp.device;
  ecfg.devices = lp.devices_list;
  ecfg.parallel_pref = lp.parallel_pref;
  ecfg.tp_link_mode = lp.tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = lp.max_slots;
  ecfg.paged_kv_pool_tokens = eff_paged_kv_tokens;
  ecfg.kv_fp4 = eff_kv_fp4;
  ecfg.kv_xq_bits = lp.kv_xq_bits;
  ecfg.cpu_threads = lp.threads;
  ecfg.lora_adapters = load_lora_specs(lp.lora_specs, model_spec);
  ecfg.engram_adapter = engram_adapter;
  ecfg.reserved_vram_after_engine = draft.vram_reserve + vision_vram_reserve;
  ecfg.exact_fp32_fitq = eff_exact_fp32;
  if (is_fitq1_model) {
    rt->target = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    rt->target = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready '%s' in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d",
              resolved_id.c_str(),
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              rt->target->stats().pf_pinned_layers, model_spec.n_layer,
              rt->target->stats().unpacked_i8_layers, model_spec.n_layer);
  if (rt->target->tp_world() > 1) {
    std::printf(", tp=%d[%s]", rt->target->tp_world(), rt->target->tp_link_label().c_str());
  }
  if (const int ds = axd::spec::parse_decode_split_env(); ds > 0) {
    std::printf(", decode_split=%d", ds);
  }
  std::printf(")\n");

  if (draft.has_dflash_source() && lp.dflash_slots >= 0) {
    rt->dflash_drafter = init_dflash_drafter_or_fallback(
        "vx dense serve", lp.parallel_pref, draft, *rt->target, lp.device, max_ctx, eff_df_slots, &eff_spec_w);
  } else if (draft.requested && draft.draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft.draft_rw->spec, hw, splan, max_ctx, eff_kv_q8, eff_kv_fp4, lp.kv_xq_bits, lp.vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.engram_adapter.reset();
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    rt->companion_drafter = std::make_unique<axd::engine::HybridDenseEngine>(*draft.draft_rw, dplan, decfg);
    draft.draft_rw.reset();
    draft.clear_source();
  }

  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = lp.device;
    if (const char* vd = getenv_axd_vxd("AXD_VISION_DEVICE", "VXD_VISION_DEVICE"); vd && vd[0]) {
      vcfg.device = std::max(0, std::atoi(vd));
    } else if (rt->target->tp_world() == 2 && lp.devices_list.size() >= 2) {
      // Balance VRAM in TP=2: rank 0 holds full LM head + DFlash-2, so place VisionEncoder on rank 1.
      vcfg.device = lp.devices_list[1];
    }
    vcfg.offload_mode = lp.vision_mode;
    vcfg.explicit_vram_layers = lp.vision_vram_layers;
    vcfg.max_soft_tokens = lp.vision_tokens;
    vcfg.max_soft_tokens_cap = rt->target->stats().max_batch;
    vcfg.vram_margin_bytes = lp.vram_margin_bytes;
    rt->vision_encoder = open_vision_encoder_any(mmproj_path, vcfg);
    if (rt->vision_encoder->spec().text_hidden_size != rt->target->spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               rt->vision_encoder->spec().text_hidden_size, rt->target->spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", rt->vision_encoder->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }

  rt->model_id = resolved_id;
  rt->model_path = model_path;
  rt->quant_tag = quant_hint.empty() ? std::string(vx::ggml_type_name(model_spec.ffn_type)) : quant_hint;
  rt->family = axd::model::family_name(model_spec.family);
  rt->size_bytes = file_size_bytes > 0 ? file_size_bytes : model_spec.total_model_bytes();
  rt->vram_bytes = splan.total_vram_used_bytes;
  rt->max_context = max_ctx;
  rt->default_spec_window = eff_spec_w;
  rt->auto_verify_rows = auto_rows;
  rt->sync_raw_ptrs();
  return rt;
}

int cmd_serve(int argc, char** argv) {
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vx dense serve [<model.fitq|model.gguf|dir|hf:org/repo[:quant]>] [options]\n"
          "  Model & Router Mode:\n"
          "    --model <path|dir|hf:...>    Primary model GGUF/FITQ, directory bundle, or HuggingFace repo\n"
          "    --alias / --model-id <name>  Public API model identifier\n"
          "    --drafter <path|suffix|none> Speculative drafter (auto-discovered unless --no-drafter)\n"
          "    --draft-svd-head <bin|off>   Optional SVD low-rank shortlist head for DFlash drafter\n"
          "    --no-drafter                 Disable drafter auto-discovery & speculative decoding\n"
          "    --mmproj <vision.gguf>       Vision projector (auto-discovered unless --no-vision)\n"
          "    --no-vision                  Disable vision encoder\n"
          "    --lora <adapter.gguf[:scale]> Runtime LoRA adapter(s)\n"
          "    --engram-adapter <file.vxeg> Post-hoc Conditional Memory Engram Adapter\n"
          "    --models-dir <dir>           Router Mode: discover & hot-swap models on demand (repeatable)\n"
          "    --models-max <N>             Max resident models in Router Mode (default: 1)\n"
          "    --config <file.toml|.json>   Load defaults from config file (CLI flags override)\n"
          "    --cache-dir <dir>            Override local model cache directory\n"
          "  Server & Security:\n"
          "    --host <addr>                Listen address (default: 127.0.0.1)\n"
          "    --port <port>                Listen port (default: 8080)\n"
          "    --api-key <key>              Require Bearer or x-api-key auth\n"
          "    --cors-origin <origin>       Access-Control-Allow-Origin header (default: *, 'none' disables; alias: --cors-allow-origin)\n"
          "    --reasoning-replay <mode>    Historical thinking replay policy: auto | all | last-turn | none (default: auto)\n"
          "    --allow-local-images         Permit local filesystem image URLs\n"
          "    --allow-remote-images        Permit remote HTTP(S) image fetches\n"
          "  Engine & Multi-GPU:\n"
          "    --ctx <auto|N>               Context length (default: auto up to 32768)\n"
          "    --max-slots <N>              Concurrent continuous-batching slots (default: 1)\n"
          "    --paged-kv-tokens <N>        Paged KV pool token budget\n"
          "    --prefill-chunk <N>          Chunked prefill size\n"
          "    --kv-q8|--kv-f16|--kv-fp4|--kv-xq4|--kv-xq3|--kv-xq2|--kv-mode <auto|fp16|int8|fp4|xq4|xq3|xq2>\n"
          "    --device 0 | --devices 0,1 [--tensor-split|--gpu-share auto|70:30]\n"
          "  Protocols served simultaneously: OpenAI (/v1/chat/completions, /v1/responses, /v1/completions,\n"
          "    /v1/embeddings), Anthropic (/v1/messages, /v1/messages/count_tokens), Ollama (/api/chat,\n"
          "    /api/generate, /api/tags, /api/show, /api/ps, /api/version), Router (/v1/models/load|unload),\n"
          "    Ops (/health 503->200, /props, /slots, /metrics), and KO/EN WebUI (/, /ui).\n");
      return 0;
    }
  }

  DenseServeParsedArgs parsed = parse_dense_serve_cli_args(
      argc, argv, axd::engine::kMaxBatchSlots, 8192, /*read_env=*/true);
  std::string model_path = std::move(parsed.model_path);
  std::string drafter_arg = std::move(parsed.drafter_arg);
  bool explicit_drafter = parsed.explicit_drafter;
  bool no_drafter = parsed.no_drafter;
  std::string mmproj_path = std::move(parsed.mmproj_path);
  bool explicit_mmproj = parsed.explicit_mmproj;
  bool no_vision = parsed.no_vision;
  std::filesystem::path cache_dir = std::move(parsed.cache_dir);
  std::vector<std::filesystem::path> models_dirs = std::move(parsed.models_dirs);
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = std::move(parsed.host);
  srv_cfg.port = static_cast<uint16_t>(parsed.port_int);
  srv_cfg.model_id = std::move(parsed.model_id);
  srv_cfg.api_key = std::move(parsed.api_key);
  srv_cfg.cors_origin = std::move(parsed.cors_origin);
  srv_cfg.reasoning_replay = std::move(parsed.reasoning_replay);
  srv_cfg.allow_local_images = parsed.allow_local_images;
  srv_cfg.allow_remote_images = parsed.allow_remote_images;
  srv_cfg.allow_unauthenticated = parsed.allow_unauthenticated;
  srv_cfg.max_http_body_bytes = parsed.max_http_body_bytes;
  srv_cfg.max_pending_jobs = parsed.max_pending_jobs;
  srv_cfg.models_max = parsed.models_max;
  srv_cfg.default_relax_r = parsed.default_relax_r;
  srv_cfg.default_relax_r_prose = parsed.default_relax_r_prose;
  srv_cfg.prefill_chunk_size = parsed.prefill_chunk;
  srv_cfg.max_context = parsed.max_ctx;
  srv_cfg.default_spec_window = parsed.default_spec_window;
  int tp_world_req = parsed.tp_world_req;
  bool explicit_alias = parsed.explicit_alias;
  DenseServeLoadParams lp;
  lp.device = parsed.device;
  lp.devices_list = std::move(parsed.devices_list);
  lp.parallel_pref = parsed.parallel_pref;
  lp.tp_link_mode = parsed.tp_link_mode;
  lp.gpu_share = std::move(parsed.gpu_share);
  lp.max_ctx = parsed.max_ctx;
  lp.auto_ctx = parsed.auto_ctx;
  lp.max_slots = parsed.max_slots;
  lp.exact_fp32 = parsed.exact_fp32;
  lp.explicit_exact_fp32 = parsed.explicit_exact_fp32;
  lp.explicit_kv_cli = parsed.explicit_kv_cli;
  lp.paged_kv_tokens = parsed.paged_kv_tokens;
  lp.paged_kv_override = parsed.paged_kv_override;
  lp.dflash_slots = parsed.dflash_slots;
  lp.unlock_concurrency = parsed.unlock_concurrency;
  lp.threads = parsed.threads;
  lp.spec_m = parsed.spec_m;
  lp.geglu_skip = parsed.geglu_skip;
  lp.dma_ratio = parsed.dma_ratio;
  lp.vram_margin_bytes = parsed.vram_margin_bytes;
  lp.vram_margin_explicit = parsed.vram_margin_explicit;
  lp.kv_q8 = parsed.kv_q8;
  lp.kv_fp4 = parsed.kv_fp4;
  lp.kv_xq_bits = parsed.kv_xq_bits;
  lp.lora_specs = std::move(parsed.lora_specs);
  lp.draft_svd_head_arg = std::move(parsed.draft_svd_head_arg);
  lp.engram_adapter_path = std::move(parsed.engram_adapter_path);
  if (!parsed.vision_mode_str.empty()) {
    lp.vision_mode = axd::vision::parse_vision_offload_mode(parsed.vision_mode_str);
  }
  lp.vision_vram_layers = parsed.vision_vram_layers;
  lp.vision_tokens = parsed.vision_tokens;

  // Auto-enter Router Mode if zero model args given and local cache has downloaded models
  if (model_path.empty() && models_dirs.empty()) {
    const auto cached = axd::cli::list_cached_bundles(cache_dir);
    if (!cached.empty()) {
      models_dirs.push_back(axd::cli::resolve_cache_dir(cache_dir));
    }
  }
  if (model_path.empty() && models_dirs.empty()) {
    vx::fail("vx dense serve: specify a model path, directory, hf:org/repo, or --models-dir <dir> (or run `vx dense pull hf:org/repo`)");
  }

  materialize_tp_devices(tp_world_req, lp.parallel_pref, lp.devices_list, "vx dense serve");
  if (!lp.devices_list.empty()) lp.device = lp.devices_list[0];
  vx::probe::Options po;
  po.devices = lp.devices_list.empty() ? std::vector<int>{lp.device} : lp.devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, lp.device);

  // Discover Router Mode catalog (if --models-dir active)
  std::vector<axd::cli::DiscoveredBundle> router_bundles;
  if (!models_dirs.empty()) {
    for (const auto& d : models_dirs) {
      auto found = axd::cli::scan_models_dir(d, no_drafter, no_vision);
      router_bundles.insert(router_bundles.end(), found.begin(), found.end());
    }
    if (router_bundles.empty() && model_path.empty()) {
      vx::fail("vx dense serve: no runnable .gguf or .fitq bundles found in --models-dir");
    }
    srv_cfg.router_mode = true;
  }

  auto canon_model_key = [](const std::filesystem::path& p) -> std::string {
    std::error_code cec;
    const auto cp = std::filesystem::canonical(p, cec);
    if (!cec && !cp.empty()) return vx::platform::path_to_utf8(cp);
    const auto wp = std::filesystem::weakly_canonical(p, cec);
    return vx::platform::path_to_utf8(cec ? p : wp);
  };

  axd::cli::DiscoveredBundle primary_bundle;
  if (!model_path.empty()) {
    primary_bundle = resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                             mmproj_path, explicit_mmproj, no_vision, cache_dir);
    // AXD P1-7: In Router Mode, match positional/default model against catalog by canonical path FIRST
    // so `serve models/b/m.gguf --models-dir models` reuses catalog ID `b/m` instead of shadowing `m`!
    if (srv_cfg.router_mode && !explicit_alias) {
      const std::string pkey = canon_model_key(vx::platform::utf8_path(model_path));
      for (const auto& rb : router_bundles) {
        if (canon_model_key(rb.model_path) == pkey) {
          srv_cfg.model_id = rb.model_id;
          break;
        }
      }
    }
    if (srv_cfg.model_id.empty()) srv_cfg.model_id = primary_bundle.model_id;
    primary_bundle.model_id = srv_cfg.model_id;
  } else if (!router_bundles.empty() && srv_cfg.model_id.empty()) {
    srv_cfg.model_id = router_bundles[0].model_id;
  }

  axd::server::OpenAIServer server(srv_cfg);

  struct RouterEntry {
    axd::cli::DiscoveredBundle b;
    std::string drafter_arg;
    std::string mmproj_path;
  };
  std::unordered_map<std::string, RouterEntry> bundle_map;
  if (srv_cfg.router_mode) {
    std::vector<axd::server::ModelCatalogInfo> cat;
    for (const auto& rb : router_bundles) {
      if (bundle_map.find(rb.model_id) != bundle_map.end()) continue;
      RouterEntry re;
      re.b = rb;
      re.drafter_arg = no_drafter ? std::string("none")
                                  : (rb.drafter_path.empty() ? std::string("suffix")
                                                             : vx::platform::path_to_utf8(rb.drafter_path));
      re.mmproj_path = no_vision ? std::string() : vx::platform::path_to_utf8(rb.vision_path);
      bundle_map[rb.model_id] = re;
      axd::server::ModelCatalogInfo mi;
      mi.id = rb.model_id;
      mi.path = vx::platform::path_to_utf8(rb.model_path);
      mi.drafter_path = (re.drafter_arg != "suffix" && re.drafter_arg != "none") ? re.drafter_arg : std::string();
      mi.vision_path = re.mmproj_path;
      mi.size_bytes = rb.total_bytes;
      mi.quantization = rb.quant_tag;
      mi.context_length = lp.max_ctx;
      mi.loaded = false;
      cat.push_back(std::move(mi));
    }
    if (!model_path.empty()) {
      const std::string pkey = canon_model_key(vx::platform::utf8_path(model_path));
      auto existing_it = bundle_map.find(primary_bundle.model_id);
      if (existing_it != bundle_map.end() &&
          canon_model_key(existing_it->second.b.model_path) != pkey) {
        vx::fail("vx dense serve: model ID '{}' for '{}' collides with catalog entry pointing to '{}'; "
                 "specify a distinct --alias",
                 primary_bundle.model_id, model_path,
                 vx::platform::path_to_utf8(existing_it->second.b.model_path));
      }
      RouterEntry pre;
      pre.b = primary_bundle;
      pre.b.model_path = vx::platform::utf8_path(model_path);
      pre.drafter_arg = drafter_arg;
      pre.mmproj_path = mmproj_path;
      const bool existed = (existing_it != bundle_map.end());
      bundle_map[primary_bundle.model_id] = pre;
      axd::server::ModelCatalogInfo mi;
      mi.id = primary_bundle.model_id;
      mi.path = model_path;
      mi.drafter_path = (drafter_arg != "suffix" && drafter_arg != "none") ? drafter_arg : std::string();
      mi.vision_path = mmproj_path;
      mi.size_bytes = primary_bundle.total_bytes;
      mi.quantization = primary_bundle.quant_tag;
      mi.context_length = lp.max_ctx;
      mi.loaded = false;
      if (existed) {
        for (auto& existing_mi : cat) {
          if (existing_mi.id == primary_bundle.model_id) {
            existing_mi = mi;
            break;
          }
        }
      } else {
        cat.insert(cat.begin(), std::move(mi));
      }
    }
    server.set_model_catalog(std::move(cat));
    server.set_model_loader([&bundle_map, &pr, &hw, &lp](
                                const std::string& req_id, std::string& err_out)
                                -> std::unique_ptr<axd::server::LoadedModelRuntime> {
      try {
        auto it = bundle_map.find(req_id);
        if (it == bundle_map.end()) {
          err_out = "Router Mode: unknown model '" + req_id + "'";
          return nullptr;
        }
        const auto& re = it->second;
        const std::string m_path = vx::platform::path_to_utf8(re.b.model_path);
        std::printf("[ROUTER] Loading dense model '%s' on demand...\n", req_id.c_str());
        return load_dense_server_runtime(m_path, re.drafter_arg, re.mmproj_path, re.b.model_id,
                                         re.b.quant_tag, re.b.total_bytes, pr, hw, lp);
      } catch (const std::exception& e) {
        err_out = e.what();
        return nullptr;
      }
    });
  } else if (!model_path.empty()) {
    // P1-6: Register single-model catalog & reload callback so POST /v1/models/unload + /v1/models/load
    // works cleanly instead of permanently bricking a single-model server!
    axd::server::ModelCatalogInfo mi;
    mi.id = srv_cfg.model_id;
    mi.path = model_path;
    mi.drafter_path = (drafter_arg != "suffix" && drafter_arg != "none") ? drafter_arg : std::string();
    mi.vision_path = mmproj_path;
    mi.size_bytes = primary_bundle.total_bytes;
    mi.quantization = primary_bundle.quant_tag;
    mi.context_length = lp.max_ctx;
    mi.loaded = false;
    server.set_model_catalog({std::move(mi)});
    const std::string configured_id = srv_cfg.model_id;
    server.set_model_loader([configured_id, model_path, drafter_arg, mmproj_path, primary_bundle, &pr, &hw, &lp](
                                const std::string& req_id, std::string& err_out)
                                -> std::unique_ptr<axd::server::LoadedModelRuntime> {
      try {
        if (req_id != configured_id) {
          err_out = "Unknown model '" + req_id + "' (configured model is '" + configured_id + "')";
          return nullptr;
        }
        std::printf("[SERVE] Reloading dense model '%s'...\n", configured_id.c_str());
        return load_dense_server_runtime(model_path, drafter_arg, mmproj_path, configured_id,
                                         primary_bundle.quant_tag, primary_bundle.total_bytes, pr, hw, lp);
      } catch (const std::exception& e) {
        err_out = e.what();
        return nullptr;
      }
    });
  }

  // Bind HTTP socket EARLY so `/health` immediately answers `503 {"status":"loading"}` while weights load!
  if (!model_path.empty()) {
    server.set_loading_state(true, srv_cfg.model_id);
  }
  if (!server.bind_listening_socket()) {
    vx::fail("vx dense serve: failed to bind {}:{}", srv_cfg.host, srv_cfg.port);
  }

  g_active_server.store(&server, std::memory_order_release);
  install_dense_signal_handler(handle_shutdown_signal);
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif

  std::string async_load_error;
  std::thread loader_thread;
  if (!model_path.empty()) {
    loader_thread = std::thread([&]() {
      const bool ok = server.load_initial_runtime(
          srv_cfg.model_id,
          [&]() {
            return load_dense_server_runtime(
                model_path, drafter_arg, mmproj_path, srv_cfg.model_id,
                primary_bundle.quant_tag, primary_bundle.total_bytes, pr, hw, lp);
          },
          async_load_error);
      if (!ok) {
        if (!srv_cfg.router_mode) {
          server.request_stop();
        } else {
          std::fprintf(stderr,
                       "[ROUTER] Initial load of '%s' failed: %s (server stays ready for other catalog models)\n",
                       srv_cfg.model_id.c_str(), async_load_error.c_str());
          async_load_error.clear();
        }
      }
    });
  }

  server.serve_forever();
  if (loader_thread.joinable()) loader_thread.join();

#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  g_active_server.store(nullptr, std::memory_order_release);
  if (!async_load_error.empty()) {
    vx::fail("{}", async_load_error);
  }
  return 0;
}

axd::model::ChatTemplateKind parse_chat_template_kind_flag(std::string_view raw) {
  std::string s;
  s.reserve(raw.size());
  for (char c : raw) {
    s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (s.empty() || s == "auto") return axd::model::ChatTemplateKind::Auto;
  if (s == "muse" || s == "muse-glimmer" || s == "muse_glimmer" || s == "glimmer") {
    return axd::model::ChatTemplateKind::MuseGlimmer;
  }
  if (s == "gemma4" || s == "gemma-4") return axd::model::ChatTemplateKind::Gemma4;
  if (s == "gemma" || s == "gemma2" || s == "gemma3" || s == "gemma23" || s == "gemma-2" || s == "gemma-3") {
    return axd::model::ChatTemplateKind::Gemma23;
  }
  if (s == "llama" || s == "llama3" || s == "llama-3" || s == "llama4") {
    return axd::model::ChatTemplateKind::Llama3;
  }
  if (s == "chatml" || s == "qwen" || s == "qwen2" || s == "qwen3" || s == "qwen4") {
    return axd::model::ChatTemplateKind::ChatML;
  }
  if (s == "mistral" || s == "mistral-inst" || s == "mistral_inst") {
    return axd::model::ChatTemplateKind::MistralInst;
  }
  if (s == "phi" || s == "phi3" || s == "phi-3" || s == "phi4") {
    return axd::model::ChatTemplateKind::Phi3;
  }
  if (s == "deepseek" || s == "ds") return axd::model::ChatTemplateKind::DeepSeek;
  if (s == "exaone") return axd::model::ChatTemplateKind::Exaone;
  vx::fail(
      "Unknown --template '{}' (supported: auto, chatml, llama3, gemma4, gemma23, mistral, phi3, deepseek, exaone, muse)",
      raw);
}

int cmd_chat(int argc, char** argv) {
  std::string config_path;
  if (const char* ec = getenv_vx_axd_vxd("VX_CONFIG", "AXD_CONFIG", "VXD_CONFIG")) config_path = ec;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "Usage: vx dense chat [<model.fitq|model.gguf|dir|hf:org/repo[:quant]>] [options]\n"
          "  --model <path|dir|hf:...>    Primary model file, directory bundle, or HuggingFace repo\n"
          "  --config <file.toml|.json>   Load defaults from config file (CLI flags override)\n"
          "  --cache-dir <dir>            Override local model cache directory\n"
          "  --drafter <path|suffix|none> Speculative drafter (auto-discovered unless --no-drafter)\n"
          "  --draft-svd-head <bin|off>   Optional SVD low-rank shortlist head for DFlash drafter\n"
          "  --no-drafter                 Disable drafter auto-discovery\n"
          "  --no-vision                  Disable vision auto-discovery\n"
          "  --system <text>              System prompt\n"
          "  --ctx <auto|N>               Context length (default: auto up to 32768)\n"
          "  --temp <float>               Sampling temperature (default: 0.7)\n"
          "  --max-tokens <N>             Max generated tokens per turn (default: 1024)\n"
          "  --reasoning-effort <mode>    auto|low|medium|high|none\n"
          "  --device 0 | --devices 0,1 [--tensor-split|--gpu-share auto|70:30]\n"
          "  --kv-q8|--kv-f16|--kv-fp4|--kv-mode <mode>  --lora <adapter.gguf[:scale]>  --engram-adapter <file.vxeg>\n");
      return 0;
    }
    if (a == "--config" && i + 1 < argc) config_path = argv[++i];
  }

  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string draft_svd_head_arg;
  bool explicit_drafter = false;
  bool no_drafter = false;
  std::string mmproj_path;
  bool explicit_mmproj = false;
  bool no_vision = false;
  std::filesystem::path cache_dir;
  std::string system_prompt;
  std::string reasoning_effort = "auto";
  int max_ctx = 8192;
  bool auto_ctx = true;
  int max_tokens = 1024;
  float temperature = 0.7f;
  int device = 0;
  std::vector<int> devices_list;
  int tp_world_req = 0;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  std::string engram_adapter_path;
  int threads = 0;
  int spec_m = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  bool exact_fp32 = false;
  std::optional<bool> explicit_exact_fp32;
  bool force_paged_kv = false;
  int paged_kv_tokens = 0;
  bool cli_positional_model_seen = false;
  axd::model::ChatTemplateKind chat_template_override = axd::model::ChatTemplateKind::Auto;

  static const std::unordered_set<std::string_view> kChatValFlags = {
      "config", "cache-dir", "model", "drafter", "dflash", "draft-svd-head", "mmproj",
      "system", "reasoning-effort", "temp", "temperature", "template", "chat-template",
      "max-tokens", "ctx", "max-context", "device", "devices", "stages", "parallel",
      "tp-link", "gpu-share", "tensor-split", "paged-kv-tokens", "kv-pool-tokens",
      "lora", "engram-adapter", "threads", "spec-m", "vram-margin-mb", "wddm-margin-mib",
      "kv-mode", "kv", "mode"};
  const std::unordered_set<std::string> explicit_keys =
      collect_explicit_cli_keys(argc, argv, kChatValFlags);
  std::string requested_mode;
  bool mode_from_cli = false;
  std::string explicit_kv_norm;
  std::string explicit_kv_raw;
  bool kv_from_cli = false;
  bool cli_explicit_drafter = false;
  bool cli_explicit_mmproj = false;

  if (!config_path.empty()) {
    std::map<std::string, std::string> kv;
    std::string cfg_err;
    if (!axd::cli::load_config_file(vx::platform::utf8_path(config_path), kv, cfg_err)) {
      vx::fail("vx dense chat: {}", cfg_err);
    }
    auto get_k = [&](const char* k) -> std::string {
      auto it = kv.find(k);
      return (it != kv.end()) ? it->second : std::string();
    };
    auto get_k2 = [&](const char* k1, const char* k2) -> std::string {
      if (auto v = get_k(k1); !v.empty()) return v;
      return get_k(k2);
    };
    if (!explicit_keys.count("model")) {
      if (auto v = get_k("model"); !v.empty()) model_path = v;
    }
    if (!explicit_keys.count("drafter")) {
      if (auto v = get_k2("drafter", "dflash"); !v.empty()) { drafter_arg = v; explicit_drafter = true; no_drafter = (v == "none"); }
    }
    if (!explicit_keys.count("no-drafter") && !explicit_keys.count("drafter")) {
      if (auto v = get_k("no-drafter"); parse_cfg_bool_true(v)) { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
    }
    if (!explicit_keys.count("mmproj")) {
      if (auto v = get_k("mmproj"); !v.empty()) { mmproj_path = v; explicit_mmproj = true; no_vision = false; }
    }
    if (!explicit_keys.count("no-vision") && !explicit_keys.count("mmproj")) {
      if (auto v = get_k("no-vision"); parse_cfg_bool_true(v)) { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
    }
    if (!explicit_keys.count("exact-fp32")) {
      if (auto v = get_k("exact-fp32"); parse_cfg_bool_true(v)) exact_fp32 = true;
    }
    if (!explicit_keys.count("paged-kv")) {
      if (auto v = get_k("paged-kv"); parse_cfg_bool_true(v)) force_paged_kv = true;
    }
    if (!explicit_keys.count("ctx")) {
      if (auto v = get_k2("ctx", "max-context"); !v.empty()) {
        std::string err;
        if (!axd::cli::parse_ctx_flag(v, max_ctx, auto_ctx, err)) vx::fail("config:ctx: {}", err);
      }
    }
    if (!explicit_keys.count("kv-mode")) {
      if (auto v = get_k2("kv-mode", "kv"); !v.empty()) {
        const std::string norm = normalize_dense_kv_mode_value(v);
        if (norm.empty()) vx::fail("config:kv-mode: invalid or unsupported '{}'", v);
        explicit_kv_norm = norm;
        explicit_kv_raw = v;
      }
    }
    if (!explicit_keys.count("mode")) {
      if (auto v = get_k("mode"); !v.empty()) requested_mode = v;
    }
    if (!explicit_keys.count("device") && !explicit_keys.count("devices")) {
      if (auto v = get_k("device"); !v.empty()) { device = axd::cli::parse_strict_int_flag(v, "config:device"); devices_list.clear(); }
    }
    if (!explicit_keys.count("devices")) {
      if (auto v = get_k2("devices", "stages"); !v.empty() && v != "auto" && v != "AUTO") devices_list = parse_int_csv(v);
    }
    if (!explicit_keys.count("gpu-share")) {
      if (auto v = get_k2("gpu-share", "tensor-split"); !v.empty()) gpu_share = parse_double_csv(v);
    }
  }
  if (const char* v = getenv_vx_axd_vxd("VX_CTX", "AXD_CTX", "VXD_CTX")) {
    std::string err;
    if (!axd::cli::parse_ctx_flag(v, max_ctx, auto_ctx, err)) vx::fail("VX_CTX: {}", err);
  }

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    bool bval = false;
    if (a == "--config") { (void)next(); }
    else if (a == "--cache-dir") cache_dir = vx::platform::utf8_path(std::string(next()));
    else if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter" || a == "--dflash") {
      drafter_arg = std::string(next());
      explicit_drafter = true;
      cli_explicit_drafter = true;
      no_drafter = (drafter_arg == "none");
    }
    else if (a == "--draft-svd-head") draft_svd_head_arg = std::string(next());
    else if (parse_dense_bool_arg(a, "--no-drafter", bval)) {
      if (bval) { no_drafter = true; drafter_arg = "none"; explicit_drafter = true; }
      else { no_drafter = false; if (!cli_explicit_drafter && drafter_arg == "none") { drafter_arg = "suffix"; explicit_drafter = false; } }
    }
    else if (a == "--mmproj") {
      mmproj_path = std::string(next());
      explicit_mmproj = true;
      cli_explicit_mmproj = true;
      no_vision = mmproj_path.empty();
    }
    else if (parse_dense_bool_arg(a, "--no-vision", bval)) {
      if (bval) { no_vision = true; mmproj_path.clear(); explicit_mmproj = true; }
      else { no_vision = false; if (!cli_explicit_mmproj && mmproj_path.empty()) explicit_mmproj = false; }
    }
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--temp" || a == "--temperature") temperature = static_cast<float>(axd::cli::parse_strict_double_flag(next(), "--temp"));
    else if (a == "--template" || a == "--chat-template") chat_template_override = parse_chat_template_kind_flag(next());
    else if (a == "--max-tokens") max_tokens = std::max(1, axd::cli::parse_strict_int_flag(next(), "--max-tokens"));
    else if (a == "--ctx" || a == "--max-context") {
      std::string err;
      if (!axd::cli::parse_ctx_flag(next(), max_ctx, auto_ctx, err)) vx::fail("vx dense chat: {}", err);
    }
    else if (a == "--device") { device = axd::cli::parse_strict_int_flag(next(), "--device"); devices_list.clear(); }
    else if (a == "--devices" || a == "--stages") {
      const std::string_view dv = next();
      if (dv != "auto" && dv != "AUTO") devices_list = parse_int_csv(dv);
    }
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (parse_dense_bool_arg(a, "--pp", bval)) {
      if (bval) parallel_pref = axd::plan::ParallelPref::Pipeline;
      else if (parallel_pref == axd::plan::ParallelPref::Pipeline) parallel_pref = axd::plan::ParallelPref::Auto;
    }
    else if (a == "--tp") tp_world_req = parse_tp_cli_flag(i, argc, argv, parallel_pref);
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--gpu-share" || a == "--tensor-split") gpu_share = parse_double_csv(next());
    else if (parse_dense_bool_arg(a, "--paged-kv", bval)) force_paged_kv = bval;
    else if (a == "--paged-kv-tokens" || a == "--kv-pool-tokens") {
      paged_kv_tokens = std::max(0, axd::cli::parse_strict_int_flag(next(), std::string(a).c_str()));
    }
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--engram-adapter") engram_adapter_path = std::string(next());
    else if (a == "--threads") threads = axd::cli::parse_strict_int_flag(next(), "--threads");
    else if (a == "--spec-m") spec_m = axd::cli::parse_strict_int_flag(next(), "--spec-m");
    else if (parse_dense_bool_arg(a, "--exact-fp32", bval)) { exact_fp32 = bval; explicit_exact_fp32 = bval; }
    else if (a == "--mode") { requested_mode = std::string(next()); mode_from_cli = true; }
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (parse_dense_bool_arg(a, "--kv-q8", bval)) {
      if (bval) { explicit_kv_norm = "i8"; explicit_kv_raw = "kv-q8"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-f16", bval)) {
      if (bval) { explicit_kv_norm = "f16"; explicit_kv_raw = "kv-f16"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-fp4", bval) || parse_dense_bool_arg(a, "--kv-q4", bval) ||
             parse_dense_bool_arg(a, "--kv-nvfp4", bval) || parse_dense_bool_arg(a, "--kv-nvfp4-raw", bval)) {
      if (bval) {
        explicit_kv_norm = (a == "--kv-nvfp4-raw") ? "nvfp4-raw" : "q4";
        explicit_kv_raw = std::string(a.substr(2));
        kv_from_cli = true;
      }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq2", bval)) {
      if (bval) { explicit_kv_norm = "xq2"; explicit_kv_raw = "kv-xq2"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq3", bval)) {
      if (bval) { explicit_kv_norm = "xq3"; explicit_kv_raw = "kv-xq3"; kv_from_cli = true; }
    }
    else if (parse_dense_bool_arg(a, "--kv-xq4", bval)) {
      if (bval) { explicit_kv_norm = "xq4"; explicit_kv_raw = "kv-xq4"; kv_from_cli = true; }
    }
    else if (a == "--kv-mode" || a == "--kv") {
      const std::string_view raw_kv = next();
      const std::string norm = normalize_dense_kv_mode_value(raw_kv);
      if (norm.empty()) {
        vx::fail("invalid or unsupported --kv-mode '{}' (expected auto, fp16/f16, int8/i8/q8/fp8, fp4/q4/nvfp4, or xq2/xq3/xq4)",
                 raw_kv);
      }
      explicit_kv_norm = norm;
      explicit_kv_raw = std::string(raw_kv);
      kv_from_cli = true;
    }
    else if (!a.empty() && a[0] != '-' && !cli_positional_model_seen) { model_path = std::string(a); cli_positional_model_seen = true; }
    else {
      static const std::vector<std::string> kChatFlags = {
          "--model", "--config", "--cache-dir", "--drafter", "--dflash", "--draft-svd-head", "--no-drafter", "--mmproj", "--no-vision",
          "--system", "--reasoning-effort", "--temp", "--temperature", "--template", "--chat-template", "--max-tokens",
          "--ctx", "--max-context", "--device", "--devices", "--stages",
          "--parallel", "--pp", "--tp", "--tp-link",
          "--gpu-share", "--tensor-split", "--paged-kv", "--paged-kv-tokens", "--kv-pool-tokens",
          "--lora", "--engram-adapter", "--threads", "--spec-m", "--exact-fp32", "--mode", "--vram-margin-mb",
          "--wddm-margin-mib", "--kv-q8", "--kv-f16", "--kv-fp4", "--kv-q4", "--kv-nvfp4", "--kv-nvfp4-raw",
          "--kv-xq2", "--kv-xq3", "--kv-xq4",
          "--kv-mode", "--kv", "--help"};
      fail_unknown_flag(std::string(CX_DENSE_CLI_NAME) + " chat", a, kChatFlags);
    }
  }
  {
    bool mode_exact_fp32 = false;
    bool mode_no_relax = false;
    std::string final_kv;
    std::string mode_err;
    if (!resolve_dense_mode_and_kv(requested_mode, mode_from_cli, explicit_kv_norm, explicit_kv_raw,
                                   kv_from_cli, mode_exact_fp32, mode_no_relax, final_kv, mode_err)) {
      vx::fail("vx dense chat: {}", mode_err);
    }
    (void)mode_no_relax;
    if (mode_exact_fp32) { exact_fp32 = true; explicit_exact_fp32 = true; }
    if (!final_kv.empty()) apply_kv_mode_str(final_kv, kv_q8, kv_fp4, &kv_xq_bits);
  }
  if (model_path.empty()) vx::fail("{} chat: specify a model path, directory, hf:org/repo, or --model <path>", CX_DENSE_CLI_NAME);
  materialize_tp_devices(tp_world_req, parallel_pref, devices_list, "vx dense chat");
  if (!devices_list.empty()) device = devices_list[0];
  if (explicit_mmproj && !mmproj_path.empty()) {
    std::fprintf(stderr,
                 "[CHAT] Note: multimodal vision (--mmproj '%s') is supported in '%s serve' and '%s run --image', "
                 "not interactive text chat; ignoring --mmproj.\n",
                 mmproj_path.c_str(), CX_DENSE_CLI_NAME, CX_DENSE_CLI_NAME);
  }
  mmproj_path.clear();
  no_vision = true;
  explicit_mmproj = true;
  (void)resolve_cli_model_input(model_path, drafter_arg, explicit_drafter, no_drafter,
                                mmproj_path, explicit_mmproj, no_vision, cache_dir);

  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = axd::fitq::is_any_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  PreparedCliDrafter draft = prepare_cli_drafter(
      drafter_arg, draft_svd_head_arg, model_path, is_fitq1_model, model_spec, max_ctx, 1, /*allow_companion_ar=*/false);

  auto engram_adapter = load_cli_engram_adapter(engram_adapter_path, model_spec);
  const uint64_t engram_vram_reserve = engram_adapter ? engram_adapter->estimate_vram_bytes(512) : 0ull;

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.paged_kv_pool_tokens = (force_paged_kv && paged_kv_tokens == 0) ? max_ctx : paged_kv_tokens;
  popts.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.kv_xq_bits = kv_xq_bits;
  popts.devices = devices_list;
  popts.parallel_pref = parallel_pref;
  if (parallel_pref == axd::plan::ParallelPref::TensorParallel &&
      (devices_list.size() == 2 || devices_list.size() == 4)) {
    popts.tp_world = static_cast<int>(devices_list.size());
  }
  popts.tp_link_mode = tp_link_mode;
  popts.tp_keep_full_head_on_rank0 =
      ((devices_list.size() == 2 || devices_list.size() == 4) &&
       parallel_pref != axd::plan::ParallelPref::Pipeline && draft.is_dflash);
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr, device);
  validate_gguf_tp_kv_fp4_or_fail(model_spec, popts, "CHAT");
  bool eff_exact_fp32_chat = exact_fp32;
  if (!explicit_exact_fp32.has_value()) {
    if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
      eff_exact_fp32_chat = true;
    }
  }
  if (eff_exact_fp32_chat && !kv_from_cli && !popts.kv_fp4 && popts.kv_xq_bits == 0) {
    popts.kv_fp8_or_q8 = false;
  }
  popts.drafter_loaded = draft.is_dflash;
  popts.drafter_vram_bytes = draft.vram_reserve;
  popts.lora_vram_bytes += engram_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.enforce_host_ram_preflight = true;
  if (auto_ctx) {
    const auto rec = axd::plan::recommend_auto_context_length(
        model_spec, hw, popts, {},
        [&](int cand_ctx, axd::plan::PlanOptions& po) {
          if (force_paged_kv && paged_kv_tokens == 0) po.paged_kv_pool_tokens = cand_ctx;
          if (draft.has_dflash_source()) {
            po.drafter_vram_bytes = draft.estimate_vram(cand_ctx, 1);
            po.drafter_loaded = true;
          }
        });
    max_ctx = rec.recommended_context;
    popts.max_context = max_ctx;
    if (force_paged_kv && paged_kv_tokens == 0) popts.paged_kv_pool_tokens = max_ctx;
    if (draft.has_dflash_source()) {
      draft.vram_reserve = draft.estimate_vram(max_ctx, 1);
      popts.drafter_vram_bytes = draft.vram_reserve;
    }
    std::printf("[CTX] Auto-selected --ctx %d for %s (%s)\n",
                max_ctx, hw.gpu_name.c_str(), rec.reason.c_str());
  } else {
    warn_if_ctx_exceeds_train("CHAT", auto_ctx, max_ctx, model_spec);
  }
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (spec_m <= 0) &&
                              (draft.is_dflash || (splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  const int auto_rows = (auto_wide_spec && draft.is_dflash)
      ? auto_verify_rows(model_spec, hw, splan, popts.devices.size()) : 0;
  apply_volta_auto_window(auto_rows, draft, popts);
  if (auto_wide_spec) {
    popts.spec_window_m = auto_rows > 0 ? auto_rows : 32;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.paged_kv_pool_tokens = (force_paged_kv && paged_kv_tokens == 0) ? max_ctx : paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.kv_xq_bits = kv_xq_bits;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.engram_adapter = engram_adapter;
  ecfg.reserved_vram_after_engine = draft.vram_reserve;
  ecfg.exact_fp32_fitq = eff_exact_fp32_chat;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (draft.has_dflash_source()) {
    dflash_eng = init_dflash_drafter_or_fallback(
        "vx dense chat", parallel_pref, draft, *target_eng, device, max_ctx, 1, &popts.spec_window_m);
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, nullptr, dflash_eng.get());
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  const bool is_muse = (model_spec.family == axd::model::Family::MuseGlimmer);
  const int32_t m_start = is_muse ? tok.find_token_id("<|start|>") : -1;
  const int32_t m_eom = is_muse ? tok.find_token_id("<|eom|>") : -1;
  const int32_t m_msg = is_muse ? tok.find_token_id("<|message|>") : -1;
  const int32_t g4_chan = (model_spec.family == axd::model::Family::Gemma4) ? tok.find_token_id("<channel|>") : -1;
  const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);

  std::vector<axd::server::ChatMessage> history;
  if (!system_prompt.empty()) {
    history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
  }
  uint64_t total_gen = 0, total_cached = 0, total_turns = 0;
  double total_gen_ms = 0.0;

  std::printf("\n================================================================================\n");
  std::printf(" %s Interactive Chat REPL (v%s)\n", CX_BRAND_NAME, VX_VERSION_STR);
  std::printf(" Model: %s | ctx=%d | kv=%s | temp=%.2f | commands: /help /clear (/reset) /system /temp /max-tokens /reasoning /stats /save /ml (or \\) /exit\n",
              model_spec.name.c_str(), max_ctx, dense_kv_mode_label(kv_q8, kv_fp4, kv_xq_bits), temperature);
  std::printf("================================================================================\n");

  g_chat_generating.store(false, std::memory_order_release);
  g_chat_cancel.store(false, std::memory_order_release);
  g_chat_exit.store(false, std::memory_order_release);
  struct ScopedChatSignalGuard {
    ScopedChatSignalGuard() {
      install_dense_signal_handler(handle_chat_signal);
#if defined(_WIN32)
      SetConsoleCtrlHandler(handle_chat_win_ctrl, TRUE);
#endif
    }
    ~ScopedChatSignalGuard() {
#if defined(_WIN32)
      SetConsoleCtrlHandler(handle_chat_win_ctrl, FALSE);
#endif
      std::signal(SIGINT, SIG_DFL);
#if defined(SIGTERM)
      std::signal(SIGTERM, SIG_DFL);
#endif
    }
  } chat_sig_guard;

  std::string line;
  while (!g_chat_exit.load(std::memory_order_acquire)) {
    std::printf("\nYou> ");
    std::fflush(stdout);
    if (!read_chat_turn_utf8(line)) break;
    if (g_chat_exit.load(std::memory_order_acquire)) break;
    if (line.empty()) continue;

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf("Commands: /help | /clear (/reset) | /system <text> | /temp <0..2> | /max-tokens <n> | /reasoning <auto|low|medium|high|none> | /stats | /save <file.json> | /ml (or trailing \\) | /exit\n");
      continue;
    }
    if (line == "/clear" || line == "/reset") {
      history.clear();
      if (!system_prompt.empty()) history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      std::printf("[CHAT] History cleared.\n");
      continue;
    }
    if (line.starts_with("/system ")) {
      system_prompt = line.substr(8);
      if (!history.empty() && history[0].role == "system") history[0].content = system_prompt;
      else history.insert(history.begin(), axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      std::printf("[CHAT] System prompt updated.\n");
      continue;
    }
    if (line.starts_with("/temp ")) {
      try {
        size_t idx = 0;
        const std::string arg = line.substr(6);
        const float parsed = std::stof(arg, &idx);
        while (idx < arg.size() && std::isspace(static_cast<unsigned char>(arg[idx]))) ++idx;
        if (idx != arg.size() || !std::isfinite(parsed)) {
          std::printf("[CHAT] Invalid /temp value '%s' (expected finite number in [0, 2]).\n", arg.c_str());
          continue;
        }
        temperature = std::clamp(parsed, 0.0f, 2.0f);
        std::printf("[CHAT] temperature = %.2f\n", temperature);
      } catch (const std::exception&) {
        std::printf("[CHAT] Invalid /temp value '%s' (expected finite number in [0, 2]).\n", line.substr(6).c_str());
      }
      continue;
    }
    if (line.starts_with("/max-tokens ")) {
      try {
        size_t idx = 0;
        const std::string arg = line.substr(12);
        const int parsed = std::stoi(arg, &idx);
        while (idx < arg.size() && std::isspace(static_cast<unsigned char>(arg[idx]))) ++idx;
        if (idx != arg.size() || parsed < 1) {
          std::printf("[CHAT] Invalid /max-tokens value '%s' (expected integer >= 1).\n", arg.c_str());
          continue;
        }
        max_tokens = parsed;
        std::printf("[CHAT] max_tokens = %d\n", max_tokens);
      } catch (const std::exception&) {
        std::printf("[CHAT] Invalid /max-tokens value '%s' (expected integer >= 1).\n", line.substr(12).c_str());
      }
      continue;
    }
    if (line.starts_with("/reasoning ")) {
      reasoning_effort = line.substr(11);
      std::printf("[CHAT] reasoning_effort = %s\n", reasoning_effort.c_str());
      continue;
    }
    if (line == "/stats") {
      const double avg_tps = total_gen_ms > 0.0 ? (total_gen * 1000.0 / total_gen_ms) : 0.0;
      std::printf("[STATS] turns=%llu | generated=%llu tok | avg_decode=%.1f tok/s | cached_prefix=%llu tok\n",
                  static_cast<unsigned long long>(total_turns),
                  static_cast<unsigned long long>(total_gen),
                  avg_tps,
                  static_cast<unsigned long long>(total_cached));
      continue;
    }
    if (line.starts_with("/save ")) {
      const std::string out_p = line.substr(6);
      vx::JsonWriter jw;
      jw.begin_array();
      for (const auto& m : history) {
        jw.begin_object();
        jw.key("role").value(m.role);
        jw.key("content").value(m.content);
        if (!m.reasoning_content.empty()) jw.key("reasoning_content").value(m.reasoning_content);
        jw.end_object();
      }
      jw.end_array();
      std::ofstream ofs(vx::platform::utf8_path(out_p), std::ios::binary | std::ios::trunc);
      ofs << jw.str();
      std::printf("[CHAT] Saved %zu messages to '%s'.\n", history.size(), out_p.c_str());
      continue;
    }
    if (!line.empty() && line[0] == '/') {
      std::printf("[CHAT] Unknown command '%s' — type /help for available commands.\n", line.c_str());
      continue;
    }

    history.push_back(axd::server::ChatMessage{"user", line, "", "", "", {}, {}});

    axd::server::ChatFormatOptions fopts;
    fopts.reasoning_effort = reasoning_effort;
    fopts.template_hint = (chat_template_override != axd::model::ChatTemplateKind::Auto)
                              ? chat_template_override
                              : model_spec.chat_template_hint;
    if (is_muse) {
      fopts.enable_thinking = (reasoning_effort == "auto")
                                  ? axd::server::should_use_muse_thinking_auto(history, false)
                                  : (reasoning_effort != "none" && reasoning_effort != "off");
    } else {
      fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
    }

    axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
    const std::string prompt_str = axd::server::format_chat_messages(model_spec.family, history, fopts, &init_ch);
    const std::vector<int32_t> prompt_ids = tok.encode(prompt_str);
    const int avail = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
    if (avail < 1) {
      std::printf("[CHAT] Context limit reached (%zu/%d); run /clear.\n", prompt_ids.size(), max_ctx);
      history.pop_back();
      continue;
    }

    std::string acc_content, acc_reasoning;
    bool printed_think_hdr = false, printed_ans_hdr = false;
    bool in_g4_think = (!is_muse && fopts.enable_thinking && g4_chan >= 0);
    axd::server::ThinkTagStreamParser think_parser(false);
    axd::tok::StreamDecoder sdec(tok);
    std::unique_ptr<axd::server::MuseOutputStreamParser> mparser;
    if (is_muse) {
      mparser = std::make_unique<axd::server::MuseOutputStreamParser>(tok, m_start, m_eom, m_msg, init_ch);
    }

    auto emit_r = [&](std::string_view r) {
      if (r.empty()) return;
      if (!printed_think_hdr) {
        std::printf("\n[Thinking]\n");
        printed_think_hdr = true;
      }
      acc_reasoning += r;
      std::fwrite(r.data(), 1, r.size(), stdout);
      std::fflush(stdout);
    };
    auto emit_c = [&](std::string_view c) {
      if (c.empty()) return;
      if (!printed_ans_hdr) {
        if (printed_think_hdr) std::printf("\n");
        std::printf("\nAssistant> ");
        printed_ans_hdr = true;
      }
      acc_content += c;
      std::fwrite(c.data(), 1, c.size(), stdout);
      std::fflush(stdout);
    };

    axd::spec::BatchRequest breq{};
    breq.prompt_tokens = prompt_ids;
    breq.max_new_tokens = std::min(max_tokens, avail);
    breq.eos_id = tok.eos_id();
    breq.cfg.window_size = popts.spec_window_m;
    breq.cfg.temperature = temperature;
    breq.cfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    breq.cfg.extra_eos_ids = extra_eos;
    breq.cfg.tokenizer = &tok;
    g_chat_cancel.store(false, std::memory_order_release);
    g_chat_generating.store(true, std::memory_order_release);
    breq.is_cancelled = []() -> bool {
      return g_chat_cancel.load(std::memory_order_acquire) || g_chat_exit.load(std::memory_order_acquire);
    };
    breq.on_token = [&](int32_t tid, const axd::spec::TokenLogprobInfo*) -> bool {
      if (g_chat_cancel.load(std::memory_order_acquire) || g_chat_exit.load(std::memory_order_acquire)) {
        return false;
      }
      if (mparser) {
        axd::server::MuseParsedChunk ch;
        mparser->push_token(tid, ch);
        emit_r(ch.reasoning_delta);
        emit_c(ch.content_delta);
        return true;
      }
      if (in_g4_think) {
        if (tid == g4_chan) {
          emit_r(sdec.flush());
          in_g4_think = false;
          return true;
        }
        emit_r(sdec.push(tid, true));
        return true;
      }
      std::string r_d, c_d;
      think_parser.push_token(tid, think_ids, sdec, r_d, c_d);
      emit_r(r_d);
      emit_c(c_d);
      return true;
    };

    const auto job_res = sched.run(std::move(breq));
    g_chat_generating.store(false, std::memory_order_release);
    const bool was_cancelled = g_chat_cancel.exchange(false, std::memory_order_acq_rel) || job_res.cancelled;
    if (was_cancelled) {
      std::printf("\n[CHAT] Generation interrupted.\n");
      if (!history.empty() && history.back().role == "user") history.pop_back();
      continue;
    }
    if (!job_res.error.empty()) {
      std::printf("\n[ERROR] %s\n", job_res.error.c_str());
      history.pop_back();
      continue;
    }
    if (mparser) {
      axd::server::MuseParsedChunk tail;
      mparser->finish(tail);
      emit_r(tail.reasoning_delta);
      emit_c(tail.content_delta);
    } else {
      const std::string rem = sdec.flush();
      if (in_g4_think) emit_r(rem);
      else {
        std::string r1, c1, r2, c2;
        if (!rem.empty()) think_parser.push(rem, r1, c1);
        think_parser.finish(r2, c2);
        emit_r(r1 + r2);
        emit_c(c1 + c2);
      }
    }

    history.push_back(axd::server::ChatMessage{"assistant", acc_content, acc_reasoning, "", "", {}, {}});
    total_turns += 1;
    total_gen += job_res.spec.tokens.size();
    total_cached += static_cast<uint64_t>(std::max(0, job_res.spec.reused_prefix_tokens));
    total_gen_ms += job_res.spec.gen_ms;
    std::printf("\n  [%.1f tok/s | E[tau]=%.2f | TTFT=%.1f ms | KV reused=%d/%zu]\n",
                job_res.spec.tok_per_sec(), job_res.spec.mean_tau(), job_res.spec.prefill_ms,
                job_res.spec.reused_prefix_tokens, prompt_ids.size());
  }
  return 0;
}

int cmd_bench_serve(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "none";
  std::string draft_svd_head_arg;
  std::string prompt_file;
  std::vector<int> concurrencies = {1, 4, 8, 16};
  int max_slots = 0;
  int paged_kv_tokens = 0;
  int prefill_chunk = 0;  // 0 = auto (target.max_batch_tokens()); explicit --prefill-chunk N honored verbatim
  int max_tokens = 256;
  int max_ctx = 4096;
  int reps = 3;
  int spec_m = 0;  // 0 = auto (32 for C=1, at most block_size=16 per slot for C>=2; Volta with Q4_K: 1 or 8 rows shared by the slots)
  float temperature = 0.0f;
  int device = 0;
  std::vector<int> devices_list;
  int tp_world_req = 0;
  axd::plan::ParallelPref parallel_pref = axd::plan::ParallelPref::Auto;
  axd::plan::TpLinkMode tp_link_mode = axd::plan::TpLinkMode::Auto;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  std::string engram_adapter_path;
  int threads = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int kv_xq_bits = 0;
  bool explicit_kv_cli = false;
  bool exact_fp32 = false;
  std::optional<bool> explicit_exact_fp32;
  bool force_paged_kv = false;
  bool disable_paged_kv = false;
  int dflash_slots_req = 0;
  bool unlock_concurrency = false;
  bool verify_parity = false;
  bool use_chat = true;
  int shared_prefix_repeats = 0;
  std::string reasoning_effort = "none";

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--draft-svd-head") draft_svd_head_arg = std::string(next());
    else if (a == "--prompt-file") prompt_file = std::string(next());
    else if (a == "--concurrency") concurrencies = parse_int_csv(next());
    else if (a == "--max-slots" || a == "--slots") max_slots = std::clamp(std::stoi(std::string(next())), 1, axd::engine::kMaxBatchSlots);
    else if (bool uv = false; parse_dense_bool_arg(a, "--unlock-concurrency", uv) ||
             parse_dense_bool_arg(a, "--max-slots-unlock", uv)) unlock_concurrency = uv;
    else if (bool pv = false; parse_dense_bool_arg(a, "--paged-kv", pv)) { force_paged_kv = pv; disable_paged_kv = !pv; }
    else if (a == "--no-paged-kv") { force_paged_kv = false; disable_paged_kv = true; }
    else if (a == "--paged-kv-tokens" || a == "--kv-pool-tokens") paged_kv_tokens = std::max(0, std::stoi(std::string(next())));
    else if (a == "--prefill-chunk" || a == "--chunked-prefill") {
      prefill_chunk = parse_prefill_chunk_cli_value(next(), std::string(a).c_str());
    }
    else if (a == "--dflash-slots") {
      dflash_slots_req = parse_dflash_slots_arg(next(), "--dflash-slots");
      if (dflash_slots_req < 0) drafter_arg = "none";
    }
    else if (a == "--max-tokens") max_tokens = std::max(1, std::stoi(std::string(next())));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--spec-m") {
      auto sv = next();
      spec_m = (sv == "auto") ? 0 : std::clamp(std::stoi(std::string(sv)), 1, 32);
    }
    else if (a == "--temp" || a == "--temperature") temperature = std::stof(std::string(next()));
    else if (bool nrv = false; parse_dense_bool_arg(a, "--no-relax", nrv)) { (void)nrv; }  // ContinuousBatchScheduler is always 100% strict lossless
    else if (bool nvv = false; parse_dense_bool_arg(a, "--no-vision", nvv)) { (void)nvv; }  // Text-only serve bench never loads vision mmproj
    else if (bool vpv = false; parse_dense_bool_arg(a, "--verify-parity", vpv)) verify_parity = vpv;
    else if (bool cv = false; parse_dense_bool_arg(a, "--chat", cv)) use_chat = cv;
    else if (bool ncv = false; parse_dense_bool_arg(a, "--no-chat", ncv)) use_chat = !ncv;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--shared-prefix-repeats") shared_prefix_repeats = std::max(0, std::stoi(std::string(next())));
    else if (a == "--device") { device = std::stoi(std::string(next())); devices_list.clear(); }
    else if (a == "--devices" || a == "--stages") devices_list = parse_int_csv(next());
    else if (a == "--parallel") parallel_pref = axd::plan::parse_parallel_pref(next());
    else if (bool ppv = false; parse_dense_bool_arg(a, "--pp", ppv)) {
      if (ppv) parallel_pref = axd::plan::ParallelPref::Pipeline;
      else if (parallel_pref == axd::plan::ParallelPref::Pipeline) parallel_pref = axd::plan::ParallelPref::Auto;
    }
    else if (a == "--tp") tp_world_req = parse_tp_cli_flag(i, argc, argv, parallel_pref);
    else if (a == "--tp-link") tp_link_mode = axd::plan::parse_tp_link_mode(next());
    else if (a == "--gpu-share" || a == "--tensor-split") gpu_share = parse_double_csv(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--engram-adapter") engram_adapter_path = std::string(next());
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-q8", kvb)) { if (kvb) { kv_q8 = true; kv_fp4 = false; kv_xq_bits = 0; explicit_kv_cli = true; } }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-f16", kvb)) { if (kvb) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 0; explicit_kv_cli = true; } }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-fp4", kvb) || parse_dense_bool_arg(a, "--kv-q4", kvb) ||
             parse_dense_bool_arg(a, "--kv-nvfp4", kvb) || parse_dense_bool_arg(a, "--kv-nvfp4-raw", kvb)) {
      if (kvb) { kv_q8 = true; kv_fp4 = true; kv_xq_bits = 0; explicit_kv_cli = true; }
    }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-xq2", kvb)) { if (kvb) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 2; explicit_kv_cli = true; } }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-xq3", kvb)) { if (kvb) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 3; explicit_kv_cli = true; } }
    else if (bool kvb = false; parse_dense_bool_arg(a, "--kv-xq4", kvb)) { if (kvb) { kv_q8 = false; kv_fp4 = false; kv_xq_bits = 4; explicit_kv_cli = true; } }
    else if (a == "--kv-mode" || a == "--kv") { apply_kv_mode_str(next(), kv_q8, kv_fp4, &kv_xq_bits); explicit_kv_cli = true; }
    else if (bool eb = false; parse_dense_bool_arg(a, "--exact-fp32", eb)) { exact_fp32 = eb; explicit_exact_fp32 = eb; }
    else vx::fail("axd bench-serve: unknown argument '{}'", a);
  }
  (void)unlock_concurrency;
  if (model_path.empty()) vx::fail("axd bench-serve: --model is required");
  if (prompt_file.empty()) vx::fail("axd bench-serve: --prompt-file is required");
  if (concurrencies.empty()) concurrencies = {1, 4, 8, 16};
  int max_c = 1;
  for (int c : concurrencies) max_c = std::max(max_c, c);
  if (max_slots <= 0) max_slots = std::min(axd::engine::kMaxBatchSlots, max_c);
  if (max_slots == 1 && force_paged_kv && paged_kv_tokens == 0) paged_kv_tokens = std::max(1, max_ctx);
  materialize_tp_devices(tp_world_req, parallel_pref, devices_list, "vx dense bench-serve");
  if (!devices_list.empty()) device = devices_list[0];

  const auto items = load_prompt_items(prompt_file);
  if (items.empty()) vx::fail("axd bench-serve: no prompts loaded from '{}'", prompt_file);

  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = axd::fitq::is_any_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  const int eff_df_slots = (dflash_slots_req > 0) ? std::min(dflash_slots_req, max_slots) : max_slots;
  PreparedCliDrafter draft = prepare_cli_drafter(
      drafter_arg, draft_svd_head_arg, model_path, is_fitq1_model, model_spec, max_ctx, eff_df_slots,
      /*allow_companion_ar=*/false);
  bool& use_dflash = draft.is_dflash;

  auto engram_adapter = load_cli_engram_adapter(engram_adapter_path, model_spec);
  const uint64_t engram_vram_reserve = engram_adapter ? engram_adapter->estimate_vram_bytes(512) : 0ull;

  int eff_spec_m = use_dflash ? ((spec_m > 0) ? spec_m : 32) : 1;
  int auto_rows = 0;
  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = max_slots;
  popts.paged_kv_pool_tokens = paged_kv_tokens;
  popts.spec_window_m = eff_spec_m;
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.kv_xq_bits = kv_xq_bits;
  popts.devices = devices_list;
  popts.parallel_pref = parallel_pref;
  if (parallel_pref == axd::plan::ParallelPref::TensorParallel &&
      (devices_list.size() == 2 || devices_list.size() == 4)) {
    popts.tp_world = static_cast<int>(devices_list.size());
  }
  popts.tp_link_mode = tp_link_mode;
  popts.tp_keep_full_head_on_rank0 =
      ((devices_list.size() == 2 || devices_list.size() == 4) &&
       parallel_pref != axd::plan::ParallelPref::Pipeline && use_dflash);
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr, device);
  validate_gguf_tp_kv_fp4_or_fail(model_spec, popts, "BENCH-SERVE");
  bool eff_exact_fp32_bs = exact_fp32;
  if (!explicit_exact_fp32.has_value()) {
    if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
      eff_exact_fp32_bs = true;
    }
  }
  if (eff_exact_fp32_bs && !explicit_kv_cli && !popts.kv_fp4 && popts.kv_xq_bits == 0) {
    popts.kv_fp8_or_q8 = false;
  }
  popts.drafter_loaded = use_dflash;
  popts.drafter_vram_bytes = draft.vram_reserve;
  popts.lora_vram_bytes += engram_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.enforce_host_ram_preflight = true;
  if (!disable_paged_kv && max_slots > 1 && paged_kv_tokens == 0) {
    paged_kv_tokens = resolve_vram_aware_auto_paged_kv_pool(
        model_spec, hw, popts, max_ctx, max_slots);
    popts.paged_kv_pool_tokens = paged_kv_tokens;
    const int64_t full_slots_ctx = static_cast<int64_t>(max_ctx) * static_cast<int64_t>(max_slots);
    std::printf("[KV] Auto-sized Paged KV pool: %d tokens (slots=%d, ctx=%d, full=%lld)\n",
                paged_kv_tokens, max_slots, max_ctx,
                static_cast<long long>(full_slots_ctx));
  }
  warn_if_ctx_exceeds_train("BENCH-SERVE", false, max_ctx, model_spec);
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  if (use_dflash && spec_m <= 0) {
    auto_rows = auto_verify_rows(model_spec, hw, splan, devices_list.size());
    apply_volta_auto_window(auto_rows, draft, popts);
    if (auto_rows > 0) {
      eff_spec_m = auto_rows;
      popts.spec_window_m = auto_rows;
      splan = axd::plan::build_split_plan(model_spec, hw, popts);
    }
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.parallel_pref = parallel_pref;
  ecfg.tp_link_mode = tp_link_mode;
  ecfg.tp_keep_full_head_on_rank0 = popts.tp_keep_full_head_on_rank0;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = max_slots;
  ecfg.paged_kv_pool_tokens = paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.kv_xq_bits = kv_xq_bits;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.engram_adapter = engram_adapter;
  ecfg.reserved_vram_after_engine = draft.vram_reserve;
  ecfg.exact_fp32_fitq = eff_exact_fp32_bs;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (draft.has_dflash_source() && dflash_slots_req >= 0) {
    dflash_eng = init_dflash_drafter_or_fallback(
        "vx dense bench-serve", parallel_pref, draft, *target_eng, device, max_ctx, eff_df_slots, nullptr);
  }

  // Encode all prompt items (optionally prepending a shared system prefix to exercise Radix Prefix Sharing)
  std::string shared_sys;
  for (int k = 0; k < shared_prefix_repeats; ++k) {
    shared_sys += "You are a precise systems engineering assistant specialized in GPU kernels, compilers, and high-throughput serving. ";
  }
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<std::vector<int32_t>> encoded_prompts;
  encoded_prompts.reserve(items.size());
  for (const auto& it : items) {
    std::string full_text = it.text;
    if (use_chat) {
      std::vector<axd::server::ChatMessage> msgs;
      if (!shared_sys.empty()) msgs.push_back(axd::server::ChatMessage{"system", shared_sys, "", "", "", {}, {}});
      msgs.push_back(axd::server::ChatMessage{"user", it.text, "", "", "", {}, {}});
      axd::server::ChatFormatOptions fopts;
      if (model_spec.family == axd::model::Family::MuseGlimmer) {
        if (reasoning_effort == "none" || reasoning_effort == "off") {
          fopts.enable_thinking = false;
        } else if (reasoning_effort == "auto") {
          fopts.enable_thinking = axd::server::should_use_muse_thinking_auto(msgs, false);
        } else {
          fopts.enable_thinking = true;
        }
      } else {
        fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
      }
      fopts.reasoning_effort = reasoning_effort;
      fopts.template_hint = model_spec.chat_template_hint;
      full_text = axd::server::format_chat_messages(model_spec.family, msgs, fopts);
    } else if (!shared_sys.empty()) {
      full_text = shared_sys + "\n" + full_text;
    }
    encoded_prompts.push_back(tok.encode(full_text));
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, nullptr, dflash_eng.get(), prefill_chunk, 0, auto_rows);

  // Warmup pass (excluded from measurement)
  {
    axd::spec::BatchRequest wreq{};
    wreq.prompt_tokens = encoded_prompts[0];
    wreq.max_new_tokens = std::min(16, max_tokens);
    wreq.eos_id = tok.eos_id();
    wreq.cfg.window_size = use_dflash ? eff_spec_m : 1;
    wreq.cfg.temperature = temperature;
    wreq.cfg.extra_eos_ids = extra_eos;
    wreq.allow_prefix_cache = (shared_prefix_repeats > 0);
    (void)sched.run(std::move(wreq));
  }

  // Optional C=1 reference tokens per prompt for bit-exact parity verification
  std::vector<std::vector<int32_t>> ref_c1_tokens;
  if (verify_parity && temperature <= 0.0f) {
    const size_t n_ref = std::min<size_t>(encoded_prompts.size(), static_cast<size_t>(max_c));
    ref_c1_tokens.resize(n_ref);
    for (size_t i = 0; i < n_ref; ++i) {
      axd::spec::BatchRequest rreq{};
      rreq.prompt_tokens = encoded_prompts[i];
      rreq.max_new_tokens = max_tokens;
      rreq.eos_id = tok.eos_id();
      rreq.cfg.window_size = use_dflash ? eff_spec_m : 1;
      rreq.cfg.temperature = 0.0f;
      rreq.cfg.seed = 42 + i;
      rreq.cfg.extra_eos_ids = extra_eos;
      rreq.allow_prefix_cache = (shared_prefix_repeats > 0);
      auto rr = sched.run(std::move(rreq));
      if (!rr.error.empty()) vx::fail("bench-serve C=1 parity ref failed: {}", rr.error);
      ref_c1_tokens[i] = std::move(rr.spec.tokens);
    }
  }

  std::printf("\n[BENCH-SERVE] file=%s (%zu items) | mode=%s | T=%.1f | kv=%s%s | max_slots=%d | max_tok=%d | reps=%d\n",
              prompt_file.c_str(), encoded_prompts.size(),
              use_dflash ? "DFlash-2(Lossless)" : "Pure-AR",
              temperature,
              dense_kv_mode_label(kv_q8, kv_fp4, kv_xq_bits),
              target_eng->uses_paged_kv() ? "+PagedRadix" : "+Contig",
              max_slots, max_tokens, reps);

  for (int C : concurrencies) {
    double best_agg_tps = 0.0;
    double best_pure_dec_tps = 0.0;
    double best_per_user_tps = 0.0;
    double best_wall_ms = 0.0;
    double best_ttft_ms = 0.0;
    double best_tau = 1.0;
    int best_gen_toks = 0;
    int best_reused_toks = 0;
    int parity_ok = 0;
    int parity_tot = 0;

    for (int r = 0; r < reps; ++r) {
      std::vector<axd::spec::BatchRequest> breqs;
      breqs.reserve(static_cast<size_t>(C));
      for (int i = 0; i < C; ++i) {
        const size_t pidx = static_cast<size_t>(i) % encoded_prompts.size();
        axd::spec::BatchRequest breq{};
        breq.prompt_tokens = encoded_prompts[pidx];
        breq.max_new_tokens = max_tokens;
        breq.eos_id = tok.eos_id();
        breq.cfg.window_size = use_dflash ? eff_spec_m : 1;
        breq.cfg.temperature = temperature;
        breq.cfg.seed = 42 + static_cast<uint64_t>(i);
        breq.cfg.extra_eos_ids = extra_eos;
        breq.allow_prefix_cache = (shared_prefix_repeats > 0);
        breqs.push_back(std::move(breq));
      }
      const auto t0 = std::chrono::steady_clock::now();
      auto handles = sched.submit_batch(std::move(breqs));

      int tot_gen = 0;
      int tot_dec_after_first = 0;
      int tot_reused = 0;
      double sum_ttft = 0.0;
      double max_gen_ms = 0.0;
      uint64_t sum_rounds = 0, sum_acc = 0;
      int cur_par_ok = 0, cur_par_tot = 0;
      for (int i = 0; i < C; ++i) {
        auto res = handles[static_cast<size_t>(i)]->wait();
        if (!res.error.empty()) vx::fail("bench-serve C={} slot {} failed: {}", C, i, res.error);
        const int gn = static_cast<int>(res.spec.tokens.size());
        tot_gen += gn;
        tot_dec_after_first += std::max(0, gn - 1);
        tot_reused += res.spec.reused_prefix_tokens;
        sum_ttft += res.spec.prefill_ms;
        max_gen_ms = std::max(max_gen_ms, res.spec.gen_ms);
        sum_rounds += res.spec.rounds;
        sum_acc += res.spec.total_accepted;
        if (verify_parity && temperature <= 0.0f && static_cast<size_t>(i) < ref_c1_tokens.size()) {
          ++cur_par_tot;
          if (res.spec.tokens == ref_c1_tokens[static_cast<size_t>(i)]) ++cur_par_ok;
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double agg_tps = (wall_ms > 0.0) ? (static_cast<double>(tot_gen) * 1000.0 / wall_ms) : 0.0;
      const double pure_dec_tps = (max_gen_ms > 0.0) ? (static_cast<double>(tot_dec_after_first) * 1000.0 / max_gen_ms) : agg_tps;
      if (agg_tps >= best_agg_tps) {
        best_agg_tps = agg_tps;
        best_pure_dec_tps = pure_dec_tps;
        best_per_user_tps = agg_tps / static_cast<double>(C);
        best_wall_ms = wall_ms;
        best_ttft_ms = sum_ttft / static_cast<double>(C);
        best_tau = (sum_rounds > 0) ? (static_cast<double>(sum_acc) / static_cast<double>(sum_rounds)) : 1.0;
        best_gen_toks = tot_gen;
        best_reused_toks = tot_reused;
        parity_ok = cur_par_ok;
        parity_tot = cur_par_tot;
      }
    }

    const auto m = sched.snapshot_metrics();
    std::printf("[SERVE-RESULT] C=%-2d | mode=%-18s | T=%.1f | agg_best_of_%d=%7.2f tok/s | pure_dec=%7.2f tok/s | per_user=%6.2f tok/s | wall=%7.1f ms | mean_ttft=%6.1f ms | E[tau]=%.2f | gen=%d tok | reused_prefix=%d | lossless=yes",
                C, use_dflash ? "DFlash-2(Lossless)" : "Pure-AR", temperature, reps,
                best_agg_tps, best_pure_dec_tps, best_per_user_tps, best_wall_ms, best_ttft_ms, best_tau, best_gen_toks, best_reused_toks);
    if (parity_tot > 0) std::printf(" | parity=%d/%d", parity_ok, parity_tot);
    if (m.uses_paged_kv) {
      std::printf(" | paged_hit=%.1f%%(%d/%d blks)", m.paged_kv.hit_rate() * 100.0,
                  m.paged_kv.blocks_cached, m.paged_kv.blocks_total);
    }
    std::printf("\n");
  }
  return 0;
}

#endif  // AXD_HAVE_CUDA

}  // namespace

namespace axd::cli {

namespace {

bool json_text_has_moe_indicators(const std::string& js) {
  if (js.empty()) return false;
  auto skip_colon_ws = [&](size_t pos) -> size_t {
    while (pos < js.size() && std::isspace(static_cast<unsigned char>(js[pos]))) ++pos;
    if (pos >= js.size() || js[pos] != ':') return std::string::npos;
    ++pos;
    while (pos < js.size() && std::isspace(static_cast<unsigned char>(js[pos]))) ++pos;
    return (pos < js.size()) ? pos : std::string::npos;
  };
  for (const char* bk : {"\"moe\"", "\"enable_moe_block\""}) {
    const size_t klen = std::strlen(bk);
    size_t pos = 0;
    while ((pos = js.find(bk, pos)) != std::string::npos) {
      const size_t vp = skip_colon_ws(pos + klen);
      if (vp != std::string::npos) {
        if (js.compare(vp, 4, "true") == 0) return true;
        if (std::isdigit(static_cast<unsigned char>(js[vp])) && std::strtol(js.c_str() + vp, nullptr, 10) != 0) {
          return true;
        }
      }
      pos += klen;
    }
  }
  for (const char* ek : {"\"num_local_experts\"", "\"num_experts\"", "\"n_routed_experts\""}) {
    const size_t klen = std::strlen(ek);
    size_t pos = 0;
    while ((pos = js.find(ek, pos)) != std::string::npos) {
      const size_t vp = skip_colon_ws(pos + klen);
      if (vp != std::string::npos && std::isdigit(static_cast<unsigned char>(js[vp]))) {
        if (std::strtol(js.c_str() + vp, nullptr, 10) > 1) return true;
      }
      pos += klen;
    }
  }
  {
    const char* mk = "\"model_type\"";
    const size_t klen = std::strlen(mk);
    size_t pos = 0;
    while ((pos = js.find(mk, pos)) != std::string::npos) {
      const size_t vp = skip_colon_ws(pos + klen);
      if (vp != std::string::npos && js[vp] == '"') {
        const size_t eq = js.find('"', vp + 1);
        if (eq != std::string::npos) {
          std::string mt = js.substr(vp + 1, eq - (vp + 1));
          for (char& ch : mt) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (mt.find("moe") != std::string::npos || mt.find("deepseek") != std::string::npos ||
              mt.find("qwen4") != std::string::npos || mt.find("nemochonk") != std::string::npos ||
              mt.find("mistral5") != std::string::npos || mt.find("hy_v4") != std::string::npos ||
              mt.find("hy4") != std::string::npos) {
            return true;
          }
        }
      }
      pos += klen;
    }
  }
  return false;
}

bool fitq1_is_moe(const vx::fitq::FitqFile& ff) {
  std::string mt = ff.model_type();
  for (char& ch : mt) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (mt.find("moe") != std::string::npos || mt.find("deepseek") != std::string::npos ||
      mt.find("qwen4") != std::string::npos || mt.find("nemochonk") != std::string::npos ||
      mt.find("mistral5") != std::string::npos || mt.find("hy_v4") != std::string::npos ||
      mt.find("hy4") != std::string::npos) {
    return true;
  }
  if (json_text_has_moe_indicators(ff.meta_model_json())) return true;
  {
    const auto cfg_p = ff.folder() / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_p, ec)) {
      std::ifstream fin(cfg_p, std::ios::binary);
      if (fin) {
        std::ostringstream ss;
        ss << fin.rdbuf();
        if (json_text_has_moe_indicators(ss.str())) return true;
      }
    }
  }
  const std::string& exp_key = ff.names().experts;
  for (const auto& rec : ff.records()) {
    if (rec.role == "experts") return true;
    const bool matches_named_experts =
        !exp_key.empty() &&
        (rec.name.find("." + exp_key + ".") != std::string::npos ||
         rec.name.find("." + exp_key + "_") != std::string::npos ||
         rec.name.rfind(exp_key + ".", 0) == 0);
    if (matches_named_experts ||
        rec.name.find(".experts.") != std::string::npos ||
        rec.name.find("experts.") != std::string::npos ||
        rec.name.find(".router.") != std::string::npos ||
        rec.name.find("ffn_gate_exps") != std::string::npos ||
        rec.name.find("ffn_up_exps") != std::string::npos ||
        rec.name.find("ffn_down_exps") != std::string::npos ||
        rec.name.find("ffn_gate_up_exps") != std::string::npos ||
        rec.name.find(".moe.") != std::string::npos ||
        rec.name.find("block_sparse_moe") != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool is_dense_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch_kv = mf.kv("general.architecture");
  if (arch_kv) {
    std::string arch = arch_kv->as_string();
    std::string arch_lo = arch;
    for (char& c : arch_lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (arch_lo.empty() || arch_lo == "clip" || arch_lo == "qwen4exp" || arch_lo == "mistral5" ||
        arch_lo == "hy_v4_flash" || arch_lo == "hy_v4_dfly" || arch_lo == "hy_v4_engram" ||
        arch_lo.rfind("deepseek_v41", 0) == 0 ||
        arch_lo.find("moe") != std::string::npos ||
        arch_lo.find("dflash") != std::string::npos ||
        arch_lo.find("mtp") != std::string::npos) {
      return false;
    }
    if (const auto* exp_kv = mf.kv(arch + ".expert_count")) {
      if (exp_kv->is_int() && exp_kv->as_int() > 0) return false;
    }
  } else if (!mf.is_fitq()) {
    return false;
  }
  if (mf.is_fitq() && mf.fitq() != nullptr) {
    if (fitq1_is_moe(*mf.fitq())) return false;
  }
  for (const auto& sh : mf.shards()) {
    for (const auto& t : sh.tensors) {
      if (t.shape.size() >= 3 ||
          t.name.find("ffn_gate_exps") != std::string::npos ||
          t.name.find("ffn_up_exps") != std::string::npos ||
          t.name.find("ffn_down_exps") != std::string::npos ||
          t.name.find("ffn_gate_up_exps") != std::string::npos ||
          t.name.find(".experts.") != std::string::npos ||
          t.name.find("experts.") != std::string::npos ||
          t.name.find(".moe.") != std::string::npos ||
          t.name.find(".router.") != std::string::npos ||
          t.name.find("block_sparse_moe") != std::string::npos) {
        return false;
      }
    }
  }
  return true;
}

bool is_dense_model_path(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return false;
  if (axd::fitq::is_fitq2_path(path)) {
    if (axd::fitq::is_fitq2_drafter_path(path)) return false;
    try {
      const auto fw = axd::fitq::bind_dense_fitq2(path);
      return fw.spec.n_layer > 0;
    } catch (...) {
      return false;
    }
  }
  if (std::filesystem::is_directory(path, ec)) {
    const auto b = axd::cli::discover_local_bundle(path, /*disable_drafter=*/true, /*disable_vision=*/true);
    if (b.model_path.empty() || b.model_path == path) return false;
    return is_dense_model_path(b.model_path);
  }
  if (vx::fitq::FitqFile::is_fitq_path(path)) {
    try {
      const auto ff = vx::fitq::FitqFile::open(path);
      if (fitq1_is_moe(ff)) return false;
      const auto fw = axd::fitq::bind_dense_fitq(path);
      return fw.spec.n_layer > 0;
    } catch (...) {
      return false;
    }
  }
  if (!std::filesystem::is_regular_file(path, ec)) return false;
  const std::string ext = path.extension().string();
  if (ext != ".gguf" && ext != ".GGUF") return false;
  try {
    const auto mf = vx::gguf::ModelFiles::open(path);
    return is_dense_gguf(mf);
  } catch (...) {
    return false;
  }
}

DenseModelMeta inspect_dense_model_meta(const std::filesystem::path& path) {
  DenseModelMeta out;
  if (axd::fitq::is_any_fitq_path(path)) {
    const auto fw = axd::fitq::bind_dense_fitq(path);
    out.name = fw.spec.name;
    out.arch = fw.spec.arch_str;
    out.family = axd::model::family_name(fw.spec.family);
    out.quant_summary = fw.spec.fitq1_recipe_summary.empty()
                            ? (fw.spec.is_fitq2_container ? "FITQ-2.0" : "FITQ-1.0")
                            : fw.spec.fitq1_recipe_summary;
    out.n_layer = fw.spec.n_layer;
    out.n_embd = fw.spec.n_embd;
    out.n_vocab = fw.spec.n_vocab;
    out.ctx_train = fw.spec.ctx_train;
    out.total_bytes = fw.spec.total_model_bytes();
    out.is_fitq1_container = fw.spec.is_fitq1_container;
    out.is_fitq2_container = fw.spec.is_fitq2_container;
    out.tokenizer_json_path = fw.tokenizer_json_path;
    return out;
  }
  const auto mf = vx::gguf::ModelFiles::open(path);
  const auto bm = axd::model::bind_dense_gguf(mf);
  out.name = bm.spec.name;
  out.arch = bm.spec.arch_str;
  out.family = axd::model::family_name(bm.spec.family);
  out.quant_summary = std::string(vx::ggml_type_name(bm.spec.ffn_type));
  out.n_layer = bm.spec.n_layer;
  out.n_embd = bm.spec.n_embd;
  out.n_vocab = bm.spec.n_vocab;
  out.ctx_train = bm.spec.ctx_train;
  out.total_bytes = bm.spec.total_model_bytes();
  out.is_fitq1_container = false;
  out.is_fitq2_container = false;
  return out;
}

int print_dense_inspect(const std::filesystem::path& path, const std::string& json_out_path) {
  const DenseModelMeta meta = inspect_dense_model_meta(path);
  std::printf("Model  %s (%s, %s): %d layers, hidden %d, vocab %d, context %d\n",
              meta.name.c_str(), meta.arch.c_str(),
              meta.is_fitq2_container ? "FITQ 2.0" : (meta.is_fitq1_container ? "FITQ 1.0" : "GGUF Dense"),
              meta.n_layer, meta.n_embd, meta.n_vocab, meta.ctx_train);
  std::printf("  family: %s | quant: %s | total bytes: %.3f GB (%llu)\n",
              meta.family.c_str(), meta.quant_summary.c_str(),
              static_cast<double>(meta.total_bytes) / 1e9,
              static_cast<unsigned long long>(meta.total_bytes));
  if (!json_out_path.empty()) {
    vx::JsonWriter j;
    j.begin_object()
        .key("name").value(meta.name)
        .key("arch").value(meta.arch)
        .key("family").value(meta.family)
        .key("format").value(std::string(meta.is_fitq2_container ? "FITQ2" : (meta.is_fitq1_container ? "FITQ" : "GGUF")))
        .key("quant").value(meta.quant_summary)
        .key("n_layer").value(static_cast<int64_t>(meta.n_layer))
        .key("n_embd").value(static_cast<int64_t>(meta.n_embd))
        .key("n_vocab").value(static_cast<int64_t>(meta.n_vocab))
        .key("ctx_train").value(static_cast<int64_t>(meta.ctx_train))
        .key("total_bytes").value(static_cast<int64_t>(meta.total_bytes))
        .end_object();
    std::ofstream out(vx::platform::utf8_path(json_out_path), std::ios::binary);
    if (!out) vx::fail("cannot write {}", json_out_path);
    out << j.str() << "\n";
    std::printf("wrote %s\n", json_out_path.c_str());
  }
  return 0;
}

int print_dense_plan(const std::filesystem::path& path,
                     const vx::probe::Result& pr,
                     int max_ctx,
                     int max_slots,
                     bool kv_int8,
                     bool kv_fp4,
                     int kv_xq_bits,
                     std::string_view mode_str,
                     std::string_view kv_raw,
                     std::string_view parallel_str,
                     const std::vector<int>& devices) {
  bool eff_kv_int8 = kv_int8;
  bool eff_kv_fp4 = kv_fp4;
  int eff_kv_xq_bits = kv_xq_bits;
  if (!mode_str.empty() || !kv_raw.empty()) {
    std::string mode_lo(mode_str);
    for (char& ch : mode_lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (mode_lo.empty() || mode_lo == "default" || mode_lo == "lossless" || mode_lo == "exact") {
      std::string kv_norm;
      if (!kv_raw.empty()) {
        kv_norm = normalize_dense_kv_mode_value(kv_raw);
        if (kv_norm.empty()) {
          std::string kv_lo(kv_raw);
          for (char& ch : kv_lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (kv_lo == "f32" || kv_lo == "k32") kv_norm = "f16";
        }
      }
      bool exact_fp32 = false;
      bool no_relax = false;
      std::string final_kv;
      std::string resolve_err;
      if (!resolve_dense_mode_and_kv(mode_lo, !mode_lo.empty(), kv_norm, kv_raw, !kv_raw.empty(),
                                     exact_fp32, no_relax, final_kv, resolve_err)) {
        vx::fail("vx plan: {}", resolve_err);
      }
      if (!final_kv.empty()) {
        apply_kv_mode_str(final_kv, eff_kv_int8, eff_kv_fp4, &eff_kv_xq_bits);
      }
    }
  }
  axd::model::DenseModelSpec spec;
  if (axd::fitq::is_any_fitq_path(path)) {
    spec = axd::fitq::bind_dense_fitq(path).spec;
  } else {
    const auto mf = vx::gguf::ModelFiles::open(path);
    spec = axd::model::bind_dense_gguf(mf).spec;
  }
  axd::plan::PlanOptions opts;
  opts.max_context = std::max(64, max_ctx);
  opts.max_slots = std::clamp(max_slots, 1, 128);
  opts.kv_fp8_or_q8 = eff_kv_int8;
  opts.kv_fp4 = eff_kv_fp4;
  opts.kv_xq_bits = eff_kv_xq_bits;
  if (!parallel_str.empty()) {
    std::string par_lo(parallel_str);
    for (char& ch : par_lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (par_lo != "single") {
      opts.parallel_pref = axd::plan::parse_parallel_pref(par_lo);
      if (par_lo == "tp2") opts.tp_world = 2;
      else if (par_lo == "tp4") opts.tp_world = 4;
    }
  }
  if (!devices.empty()) {
    opts.devices = devices;
  }
  const int primary_dev = !opts.devices.empty()
                              ? opts.devices.front()
                              : (!pr.gpus.empty() ? pr.gpus.front().index : 0);
  populate_dense_device_hints(opts, pr, primary_dev);
  validate_gguf_tp_kv_fp4_or_fail(spec, opts, "PLAN");
  const axd::plan::HardwareEnvelope hw = axd::plan::envelope_from_probe(pr, primary_dev);
  const axd::plan::SplitPlan sp = axd::plan::build_split_plan(spec, hw, opts);
  const std::string report = axd::plan::format_split_plan(spec, sp);
  std::printf("%s\n", report.c_str());
  return 0;
}

int run_dense_cli(int raw_argc, char** raw_argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    std::vector<std::string> norm_storage;
    std::vector<char*> norm_argv;
    normalize_dense_argv(raw_argc, raw_argv, norm_storage, norm_argv);
    const int argc = static_cast<int>(norm_storage.size());
    char** argv = norm_argv.data();
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "--version" || cmd == "-v" || cmd == "-V" || cmd == "version") {
      vx::print_version_banner(vx::platform::build_id(), vx::arch::active_packs_csv());
      return 0;
    }
    if (cmd == "pull") return cmd_pull(argc, argv);
    if (cmd == "list" || cmd == "ls") return cmd_list(argc, argv);
    if (cmd == "rm" || cmd == "remove") return cmd_rm(argc, argv);
    if (cmd == "probe") return cmd_probe();
    if (cmd == "plan" || cmd == "inspect") return cmd_plan(argc, argv);
#if defined(AXD_HAVE_CUDA)
    if (cmd == "kcheck" || cmd == "gpu-kcheck") {
      int dev = 0;
      for (int i = 2; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--device") dev = std::stoi(argv[i + 1]);
      }
      return axd::cli::run_gpu_kcheck(dev);
    }
    if (cmd == "vision-check") return cmd_vision_check(argc, argv);
    if (cmd == "speedbench") return cmd_speedbench(argc, argv);
    if (cmd == "quantize") return cmd_quantize(argc, argv);
    if (cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill") return cmd_run(argc, argv);
    if (cmd == "bench-serve" || cmd == "serve-bench") return cmd_bench_serve(argc, argv);
    if (cmd == "chat" || cmd == "repl") return cmd_chat(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#else
    if (cmd == "kcheck" || cmd == "gpu-kcheck" || cmd == "vision-check" || cmd == "speedbench" ||
        cmd == "quantize" || cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill" ||
        cmd == "bench-serve" || cmd == "serve-bench" || cmd == "chat" || cmd == "repl" ||
        cmd == "serve" || cmd == "server") {
      vx::fail("'{} {}' requires a CUDA build (this binary was built without CUDA)", CX_DENSE_CLI_NAME, cmd);
    }
#endif
    static const std::vector<std::string> kSubcommands = {
        "pull", "list", "ls", "rm", "remove", "probe", "plan", "inspect",
        "serve", "chat", "run", "bench", "bench-serve", "quantize", "speedbench",
        "kcheck", "vision-check", "version", "help"};
    const std::string sug = axd::cli::suggest_closest_flag(cmd, kSubcommands, 2);
    if (!sug.empty()) {
      vx::fail("Unknown dense command '{}' (did you mean '{}'?) — run `{} --help`", cmd, sug, CX_DENSE_CLI_NAME);
    }
    vx::fail("Unknown dense command '{}' (run `{} --help`)", cmd, CX_DENSE_CLI_NAME);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}

int plan_dense_delegation(std::string_view cmd,
                          int argc,
                          char** argv,
                          std::vector<std::string>& out_dense_args,
                          std::string& out_candidate_model,
                          std::string& out_error) {
  out_dense_args.clear();
  out_candidate_model.clear();
  out_error.clear();
  if (cmd != "serve" && cmd != "chat") return 0;
  const bool is_serve = (cmd == "serve");

  static const std::unordered_set<std::string_view> kServeValOpts = {
      "model", "alias", "model-id", "drafter", "draft-svd-head", "mmproj",
      "models-max", "config", "cache-dir", "vision-mode", "vision-vram-layers",
      "vision-tokens", "max-soft-tokens", "host", "port", "api-key", "cors-origin",
      "cors-allow-origin", "reasoning-replay", "ctx", "max-slots", "paged-kv-tokens",
      "kv-pool-tokens", "prefill-chunk", "chunked-prefill", "dflash-slots", "device",
      "devices", "parallel", "tp-link", "gpu-share", "tensor-split", "lora",
      "engram-adapter", "threads", "spec-m", "relax", "relax-prose", "geglu-skip",
      "dma-ratio", "vram-margin-mb", "wddm-margin-mib", "kv-mode",
      "http-max-body-mib", "payload-max-mib", "max-pending-jobs",
      "kv", "stages", "slots", "requests", "max-context", "dflash", "backend", "mode"};
  static const std::unordered_set<std::string_view> kServeBoolOpts = {
      "no-drafter", "no-vision", "allow-local-images", "allow-remote-images",
      "allow-unauthenticated", "exact-fp32",
      "unlock-concurrency", "max-slots-unlock", "paged-kv", "pp", "no-relax",
      "kv-q8", "kv-f16", "kv-fp4", "kv-q4", "kv-nvfp4", "kv-nvfp4-raw", "kv-xq2", "kv-xq3", "kv-xq4"};
  static const std::unordered_set<std::string_view> kChatValOpts = {
      "model", "config", "cache-dir", "drafter", "draft-svd-head", "mmproj",
      "system", "reasoning-effort", "temp", "temperature", "max-tokens", "ctx", "device", "devices",
      "parallel", "tp-link", "gpu-share", "tensor-split", "paged-kv-tokens",
      "kv-pool-tokens", "lora", "engram-adapter", "threads", "spec-m",
      "vram-margin-mb", "wddm-margin-mib", "kv-mode",
      "kv", "stages", "max-context", "dflash", "backend", "mode"};
  static const std::unordered_set<std::string_view> kChatBoolOpts = {
      "no-drafter", "no-vision", "exact-fp32", "paged-kv", "pp",
      "kv-q8", "kv-f16", "kv-fp4", "kv-q4", "kv-nvfp4", "kv-nvfp4-raw", "kv-xq2", "kv-xq3", "kv-xq4"};

  // Canonical config keys actually honored by Dense `cmd_serve` / `cmd_chat` (fail-closed:
  // any Unified-only key such as `port-file`, `models-dir`, `temperature`, `top-p`, etc.
  // keeps execution on the Unified path).
  static const std::unordered_set<std::string_view> kServeCfgKeys = {
      "model", "drafter", "no-drafter", "mmproj", "no-vision",
      "host", "port", "model-id", "api-key",
      "allow-unauthenticated", "allow-local-images", "allow-remote-images",
      "no-relax", "exact-fp32", "paged-kv", "unlock-concurrency",
      "http-max-body-mib", "max-pending-jobs", "cors-allow-origin", "reasoning-replay",
      "ctx", "max-slots", "kv-mode", "mode", "backend",
      "device", "devices", "gpu-share"};
  static const std::unordered_set<std::string_view> kChatCfgKeys = {
      "model", "drafter", "no-drafter", "mmproj", "no-vision",
      "ctx", "kv-mode", "mode", "backend", "exact-fp32", "paged-kv",
      "device", "devices", "gpu-share"};

  const auto& val_opts = is_serve ? kServeValOpts : kChatValOpts;
  const auto& bool_opts = is_serve ? kServeBoolOpts : kChatBoolOpts;
  const auto& cfg_keys = is_serve ? kServeCfgKeys : kChatCfgKeys;

  auto looks_like_tp_arg = [](std::string_view s) -> bool {
    if (s.empty()) return false;
    for (char ch : s) {
      if (!((ch >= '0' && ch <= '9') || ch == ',')) return false;
    }
    return true;
  };
  auto is_strict_finite_number = [](const std::string& s) -> bool {
    if (s.empty()) return false;
    if (s[0] == ' ' || s[0] == '\t' || s[0] == '\r' || s[0] == '\n') return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    return end != s.c_str() && end == s.c_str() + s.size() && std::isfinite(v);
  };
  auto is_zero_port = [](const std::string& s) -> bool {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    return end != s.c_str() && end == s.c_str() + s.size() && v == 0;
  };

  // Stage 1: Parse CLI args & collect explicit overrides without emitting `--mode`/`--kv` inline.
  std::vector<std::string> base_args;
  base_args.reserve(static_cast<size_t>(argc) + 6);
  base_args.push_back((argc > 0 && argv[0]) ? argv[0] : "vx");
  base_args.push_back(std::string(cmd));

  std::unordered_set<std::string> cli_explicit_keys;
  std::string config_path;
  std::string requested_mode;
  bool mode_from_cli = false;
  std::string explicit_kv_norm;
  std::string explicit_kv_raw;
  bool kv_from_cli = false;
  bool saw_mode_opt = false;
  bool saw_relax_opt = false;
  bool saw_drafter_opt = false;
  bool saw_dflash_opt = false;
  bool emitted_model = false;
  bool cli_explicit_port = false;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i] ? std::string(argv[i]) : std::string();
    if (a.empty()) return 0;
    if (a[0] != '-') {
      if (!out_candidate_model.empty()) return 0;
      out_candidate_model = a;
      cli_explicit_keys.insert("model");
      if (!emitted_model) {
        base_args.push_back("--model");
        base_args.push_back(a);
        emitted_model = true;
      }
      continue;
    }
    if (a.rfind("--", 0) != 0) return 0;
    const size_t eq = a.find('=');
    const std::string key = (eq == std::string::npos) ? a.substr(2) : a.substr(2, eq - 2);
    const bool has_eq = (eq != std::string::npos);
    const std::string eq_val = has_eq ? a.substr(eq + 1) : std::string();

    if (key == "tp") {
      cli_explicit_keys.insert("tp");
      if (has_eq) {
        if (!looks_like_tp_arg(eq_val)) return 0;
        base_args.push_back("--tp");
        base_args.push_back(eq_val);
      } else {
        base_args.push_back("--tp");
        if (i + 1 < argc && argv[i + 1] && looks_like_tp_arg(argv[i + 1])) {
          base_args.push_back(argv[++i]);
        }
      }
      continue;
    }

    if (bool_opts.count(key) > 0) {
      bool bval = true;
      if (has_eq && !parse_bool_literal(eq_val, bval)) return 0;
      std::string kv_norm;
      if (is_kv_bool_flag(key, kv_norm)) {
        if (bval) {
          explicit_kv_norm = kv_norm;
          explicit_kv_raw = key;
          kv_from_cli = true;
          cli_explicit_keys.insert("kv-mode");
        } else {
          cli_explicit_keys.insert(key);
          base_args.push_back("--" + key + "=false");
        }
        continue;
      }
      cli_explicit_keys.insert(canonicalize_dense_opt_key(key));
      if (key == "no-relax") saw_relax_opt = true;
      if (bval) {
        base_args.push_back("--" + key);
      } else {
        // Preserve explicit `=false` booleans over `--config` (P1-1).
        base_args.push_back("--" + key + "=false");
      }
      continue;
    }

    if (val_opts.count(key) == 0) return 0;
    std::string val;
    if (has_eq) {
      val = eq_val;
    } else if (i + 1 < argc && argv[i + 1]) {
      val = argv[++i];
    } else {
      return 0;
    }

    cli_explicit_keys.insert(canonicalize_dense_opt_key(key));
    if (key == "config") {
      config_path = val;
      base_args.push_back("--config");
      base_args.push_back(val);
    } else if (key == "backend") {
      if (val != "gpu") return 0;
    } else if (key == "mode") {
      if (val != "default" && val != "lossless" && val != "exact") return 0;
      saw_mode_opt = true;
      requested_mode = val;
      mode_from_cli = true;
    } else if (key == "port") {
      cli_explicit_port = true;
      if (is_zero_port(val)) return 0;
      base_args.push_back("--port");
      base_args.push_back(val);
    } else if (key == "relax" || key == "relax-prose") {
      saw_relax_opt = true;
      if (!is_strict_finite_number(val)) return 0;
      base_args.push_back("--" + key);
      base_args.push_back(val);
    } else if (key == "model") {
      out_candidate_model = val;
      base_args.push_back("--model");
      base_args.push_back(val);
      emitted_model = true;
    } else if (key == "slots" || key == "requests") {
      base_args.push_back("--max-slots");
      base_args.push_back(val);
    } else if (key == "max-context") {
      base_args.push_back("--ctx");
      base_args.push_back(val);
    } else if (key == "kv" || key == "kv-mode") {
      const std::string norm_kv = normalize_dense_kv_mode_value(val);
      if (norm_kv.empty()) return 0;
      explicit_kv_norm = norm_kv;
      explicit_kv_raw = val;
      kv_from_cli = true;
    } else if (key == "stages") {
      if (val != "auto" && val != "AUTO") {
        base_args.push_back("--devices");
        base_args.push_back(val);
      }
    } else if (key == "temperature") {
      base_args.push_back("--temp");
      base_args.push_back(val);
    } else if (key == "payload-max-mib") {
      base_args.push_back("--http-max-body-mib");
      base_args.push_back(val);
    } else if (key == "drafter") {
      saw_drafter_opt = true;
      base_args.push_back("--drafter");
      base_args.push_back(val);
    } else if (key == "dflash") {
      saw_dflash_opt = true;
      base_args.push_back("--drafter");
      base_args.push_back(val);
    } else if (key == "alias") {
      base_args.push_back("--model-id");
      base_args.push_back(val);
    } else if (key == "cors-origin") {
      base_args.push_back("--cors-allow-origin");
      base_args.push_back(val);
    } else {
      base_args.push_back("--" + key);
      base_args.push_back(val);
    }
  }

  if ((saw_mode_opt && saw_relax_opt) || (saw_drafter_opt && saw_dflash_opt)) return 0;

  // Config-aware delegation check (P1-2): inspect `--config` / `VX_CONFIG` (merged with CLI overrides)
  // BEFORE delegating so Unified-only options (`port=0`, `port-file`, etc.) stay on Unified `vx-serve`.
  if (is_serve && !cli_explicit_port) {
    if (const char* ep = getenv_vx_axd_vxd("VX_PORT", "AXD_PORT", "VXD_PORT"); ep && is_zero_port(ep)) {
      return 0;
    }
  }
  if (config_path.empty()) {
    if (const char* ec = getenv_vx_axd_vxd("VX_CONFIG", "AXD_CONFIG", "VXD_CONFIG")) {
      config_path = ec;
    }
  }
  if (!config_path.empty()) {
    std::map<std::string, std::string> cfg_kv;
    std::string cfg_err;
    if (!axd::cli::load_config_file(vx::platform::utf8_path(config_path), cfg_kv, cfg_err)) {
      return 0;  // Keep Unified path to report config open/parse errors consistently.
    }
    for (const auto& [raw_k, raw_v] : cfg_kv) {
      const std::string canon_k = canonicalize_dense_opt_key(raw_k);
      if (cli_explicit_keys.count(canon_k) > 0) continue;
      if (cfg_keys.count(canon_k) == 0) return 0;
      if (is_serve && canon_k == "port" && is_zero_port(raw_v)) return 0;
      if (canon_k == "backend" && raw_v != "gpu") return 0;
      if (canon_k == "mode") {
        if (raw_v != "default" && raw_v != "lossless" && raw_v != "exact") return 0;
        requested_mode = raw_v;
      } else if (canon_k == "kv-mode") {
        const std::string norm_kv = normalize_dense_kv_mode_value(raw_v);
        if (norm_kv.empty()) return 0;
        explicit_kv_norm = norm_kv;
        explicit_kv_raw = raw_v;
      } else if (canon_k == "model") {
        if (out_candidate_model.empty() && !raw_v.empty()) out_candidate_model = raw_v;
      }
    }
  }

  // Stage 2: Resolve final `--mode` & `--kv` ONCE, independent of argument order (P1-3).
  bool mode_exact_fp32 = false;
  bool mode_no_relax = false;
  std::string final_kv;
  if (!resolve_dense_mode_and_kv(requested_mode, mode_from_cli, explicit_kv_norm, explicit_kv_raw,
                                 kv_from_cli, mode_exact_fp32, mode_no_relax, final_kv, out_error)) {
    return -1;
  }
  if (mode_no_relax && is_serve) base_args.push_back("--no-relax");
  if (mode_exact_fp32) base_args.push_back("--exact-fp32");
  if (final_kv == "f16" && (mode_exact_fp32 || kv_from_cli)) {
    base_args.push_back("--kv-f16");
  } else if (!final_kv.empty() && kv_from_cli) {
    base_args.push_back("--kv-mode");
    base_args.push_back(final_kv);
  }

  out_dense_args = std::move(base_args);
  return 1;
}

bool resolve_dense_serve_cli_for_test(const std::vector<std::string>& raw_args,
                                      bool& out_allow_unauth,
                                      bool& out_no_vision,
                                      bool& out_no_drafter,
                                      bool& out_exact_fp32,
                                      bool& out_kv_q8,
                                      bool& out_kv_fp4,
                                      int& out_port,
                                      std::string& out_error) {
  out_error.clear();
  try {
    std::vector<std::string> raw_copy = raw_args;
    std::vector<char*> raw_argv;
    raw_argv.reserve(raw_copy.size() + 1);
    for (auto& s : raw_copy) raw_argv.push_back(s.data());
    raw_argv.push_back(nullptr);

    std::vector<std::string> norm_storage;
    std::vector<char*> norm_argv;
    normalize_dense_argv(static_cast<int>(raw_copy.size()), raw_argv.data(), norm_storage, norm_argv);

    const DenseServeParsedArgs p = parse_dense_serve_cli_args(
        static_cast<int>(norm_storage.size()), norm_argv.data(), 32, 2048, /*read_env=*/false);
    out_allow_unauth = p.allow_unauthenticated;
    out_no_vision = p.no_vision;
    out_no_drafter = p.no_drafter;
    out_exact_fp32 = p.exact_fp32;
    out_kv_q8 = p.kv_q8;
    out_kv_fp4 = p.kv_fp4;
    out_port = p.port_int;
    return true;
  } catch (const std::exception& e) {
    out_error = e.what();
    return false;
  }
}

bool resolve_dense_serve_cli_paged_and_chunk_for_test(const std::vector<std::string>& raw_args,
                                                      int& out_paged_kv_state,
                                                      int& out_prefill_chunk,
                                                      std::string& out_error) {
  out_error.clear();
  try {
    std::vector<std::string> raw_copy = raw_args;
    std::vector<char*> raw_argv;
    raw_argv.reserve(raw_copy.size() + 1);
    for (auto& s : raw_copy) raw_argv.push_back(s.data());
    raw_argv.push_back(nullptr);

    std::vector<std::string> norm_storage;
    std::vector<char*> norm_argv;
    normalize_dense_argv(static_cast<int>(raw_copy.size()), raw_argv.data(), norm_storage, norm_argv);

    const DenseServeParsedArgs p = parse_dense_serve_cli_args(
        static_cast<int>(norm_storage.size()), norm_argv.data(), 128, 2048, /*read_env=*/false);
    out_paged_kv_state = p.paged_kv_override.has_value() ? (*p.paged_kv_override ? 1 : 0) : -1;
    out_prefill_chunk = p.prefill_chunk;
    return true;
  } catch (const std::exception& e) {
    out_error = e.what();
    return false;
  }
}

}  // namespace axd::cli
