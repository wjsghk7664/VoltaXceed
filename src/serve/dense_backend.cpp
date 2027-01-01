#include "serve/dense_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>

#include "arch/execution_tier.h"
#include "core/error.h"
#include "core/kv_mode.h"
#include "dense/engine/hybrid_engine.h"
#include "dense/fitq/fitq_dense_model.h"
#include "dense/model/dense_model.h"
#include "dense/model/lora.h"
#include "dense/plan/dense_planner.h"
#include "dense/ref/dense_ref.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::serve {
namespace {

namespace fs = std::filesystem;
using Opt = std::map<std::string, std::string>;

std::string get_opt(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}

bool has_opt(const Opt& o, const std::string& k) {
  return o.find(k) != o.end();
}

int parse_int_opt(const Opt& o, const std::string& k, int def_val) {
  const auto it = o.find(k);
  if (it == o.end() || it->second.empty()) return def_val;
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(it->second, &end_pos);
  } catch (const std::exception&) {
    fail("--{}: expected integer, got '{}'", k, it->second);
  }
  if (end_pos != it->second.size()) {
    fail("--{}: trailing characters in integer '{}'", k, it->second);
  }
  return v;
}

std::string trim_ws(std::string_view sv) {
  size_t b = 0, e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

std::string strip_layers_suffix(std::string tok) {
  tok = trim_ws(tok);
  const size_t c1 = tok.find(':');
  // Only strip ":layers" when there is a single ':' and no '.' after it (preserves PCI bus IDs like "0000:01:00.0").
  if (c1 != std::string::npos && tok.find(':', c1 + 1) == std::string::npos &&
      tok.find('.', c1 + 1) == std::string::npos) {
    tok.erase(c1);
  }
  return tok;
}

int resolve_gpu_token_strict(const std::string& raw, const std::vector<probe::GpuInfo>& gpus, const char* flag) {
  const std::string tok = strip_layers_suffix(raw);
  if (tok.empty()) fail("dense backend: {}: empty GPU specifier", flag);
  const bool all_digits = std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
  if (all_digits) {
    size_t end_pos = 0;
    int id = -1;
    try {
      id = std::stoi(tok, &end_pos);
    } catch (const std::exception&) {
      fail("dense backend: {}: invalid GPU index '{}'", flag, raw);
    }
    if (end_pos != tok.size() || id < 0) {
      fail("dense backend: {}: invalid GPU index '{}'", flag, raw);
    }
    for (const auto& g : gpus) {
      if (g.index == id && g.error.empty()) return id;
    }
    fail("dense backend: {}: GPU index {} not found among {} usable CUDA device(s)", flag, id, gpus.size());
  }
  const std::string tl = to_lower_ascii(tok);
  for (const auto& g : gpus) {
    if (!g.error.empty()) continue;
    if (!g.uuid.empty()) {
      const std::string ul = to_lower_ascii(g.uuid);
      if (ul == tl || (tl.size() >= 6 && ul.rfind(tl, 0) == 0)) return g.index;
    }
    if (!g.pci_bus_id.empty()) {
      const std::string bl = to_lower_ascii(g.pci_bus_id);
      if (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos)) return g.index;
    }
  }
  fail("dense backend: {}: unknown or unavailable GPU '{}'", flag, raw);
}

std::vector<int> parse_device_list(const Opt& o, const std::vector<probe::GpuInfo>& gpus) {
  const char* flag = "--stages";
  std::string raw = trim_ws(get_opt(o, "stages", ""));
  if (raw.empty() || to_lower_ascii(raw) == "auto") {
    flag = "--device";
    raw = trim_ws(get_opt(o, "device", ""));
  }
  const std::string raw_lo = to_lower_ascii(raw);
  if (raw.empty() || raw_lo == "auto") return {};
  std::vector<int> devs;
  size_t p = 0;
  while (p < raw.size()) {
    size_t q = raw.find_first_of(",;", p);
    if (q == std::string::npos) q = raw.size();
    const std::string item = trim_ws(std::string_view(raw).substr(p, q - p));
    if (item.empty()) {
      fail("dense backend: {}: empty GPU entry in '{}'", flag, raw);
    }
    const int id = resolve_gpu_token_strict(item, gpus, flag);
    if (std::find(devs.begin(), devs.end(), id) == devs.end()) {
      devs.push_back(id);
    }
    p = q + 1;
  }
  if (devs.empty()) fail("dense backend: {}: empty GPU list '{}'", flag, raw);
  return devs;
}

bool is_paged_kv_exhausted_error(std::string_view msg) {
  std::string lo = to_lower_ascii(std::string(msg));
  return lo.find("exhausted") != std::string::npos &&
         (lo.find("paged") != std::string::npos || lo.find("swa") != std::string::npos ||
          lo.find("kv") != std::string::npos);
}

bool is_plain_greedy_cfg(const spec::SamplerConfig& c) {
  if (!c.greedy() || c.grammar != nullptr || !c.logit_bias.empty() || c.dry_multiplier > 0.f) {
    return false;
  }
  const bool has_pen = c.penalty_last_n != 0 &&
                       (c.repeat_penalty != 1.f || c.presence_penalty != 0.f || c.frequency_penalty != 0.f);
  return !has_pen;
}

class DenseBackend final : public Backend {
 public:
  DenseBackend(const std::string& model_path,
               const std::vector<int32_t>& eos_tokens,
               const Opt& opt,
               std::string& notes) {
    const fs::path mp = platform::utf8_path(model_path);
    const bool mode_from_cli = has_opt(opt, "mode") && !trim_ws(get_opt(opt, "mode")).empty();
    const std::string mode_str = kern::resolve_mode_string(
        mode_from_cli ? std::optional<std::string>(get_opt(opt, "mode")) : std::nullopt,
        "default");
    const kern::ModePreset mode_preset = kern::parse_mode_preset(mode_str, "--mode");
    const bool exact_mode = (mode_preset.mode == kern::Mode::Exact);

    // Hardware probe for SplitPlan & architecture tier reporting:
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    po.model_path = model_path;
    probe::Result pr = probe::probe_host(po);
    probe::probe_gpus(pr, po);
    if (pr.gpus.empty()) {
      fail("dense backend: no CUDA GPUs detected");
    }

    const std::vector<int> req_devs = parse_device_list(opt, pr.gpus);
    const int primary_dev = !req_devs.empty() ? req_devs.front() : 0;
    axd::plan::HardwareEnvelope hw = axd::plan::envelope_from_probe(pr, primary_dev);

    // Resolve KV mode (default INT8 KV in default/fast mode, FP16 in exact mode; honor --kv then VX_KV_DTYPE).
    // Apply Dense exact policy last (matching `axd_main.cpp`): CLI `--mode exact` keeps FP16 KV even if
    // `VX_KV_DTYPE` is set in the environment, while conflicting explicit CLI `--kv` fails closed.
    KvMode eff_kv = exact_mode ? KvMode::F16 : KvMode::Int8;
    const bool kv_from_cli = has_opt(opt, "kv") && !trim_ws(get_opt(opt, "kv")).empty();
    std::string kv_raw;
    const char* kv_src = "--kv";
    if (kv_from_cli) {
      kv_raw = trim_ws(get_opt(opt, "kv"));
    } else if (const char* env_kv = std::getenv("VX_KV_DTYPE"); env_kv && *env_kv) {
      kv_raw = trim_ws(env_kv);
      kv_src = "VX_KV_DTYPE";
    }
    std::optional<KvMode> parsed_kv;
    if (!kv_raw.empty()) {
      const std::string kv_lo = to_lower_ascii(kv_raw);
      if (kv_lo != "auto") {
        parsed_kv = parse_kv_mode(kv_lo);
        if (!parsed_kv.has_value()) {
          fail("{} '{}': expected f16, k32, f32, k16v8, i8, k8v4, q4, or auto", kv_src, kv_raw);
        }
        eff_kv = *parsed_kv;
      }
    }
    if (exact_mode) {
      if (parsed_kv.has_value() && *parsed_kv != KvMode::F16) {
        if (kv_from_cli || !mode_from_cli) {
          fail("--mode exact requires FP16 KV cache and conflicts with {} '{}'", kv_src, kv_raw);
        }
      }
      eff_kv = KvMode::F16;
    }
    const bool kv_fp4 = (eff_kv == KvMode::Q4 || eff_kv == KvMode::K8V4);
    const bool kv_int8 = !kv_fp4 && (eff_kv == KvMode::Int8 || eff_kv == KvMode::K16V8);

    // Reserve internal engine slot 0 exclusively for stateless `extract_embedding()` scratch so concurrent
    // `/v1/embeddings` calls never clobber an open or parked user chat slot (`user_slot -> eng_slot = user_slot + 1`).
    const int user_slots = std::clamp(
        has_opt(opt, "slots") ? parse_int_opt(opt, "slots", 4) : parse_int_opt(opt, "requests", 4),
        1, axd::engine::kMaxBatchSlots - 1);
    const int eng_slots = user_slots + 1;
    const std::string raw_ctx = has_opt(opt, "ctx") ? trim_ws(get_opt(opt, "ctx")) : trim_ws(get_opt(opt, "max-context", ""));
    const std::string raw_ctx_lo = to_lower_ascii(raw_ctx);
    const bool has_numeric_ctx = !raw_ctx.empty() && raw_ctx_lo != "auto";
    const bool ctx_is_auto = !has_numeric_ctx && (raw_ctx_lo == "auto" || get_opt(opt, "ctx-auto", "0") == "1");
    int req_ctx = ctx_is_auto
                      ? 8192
                      : std::max(64, has_opt(opt, "ctx") ? parse_int_opt(opt, "ctx", 8192) : parse_int_opt(opt, "max-context", 8192));

    const axd::plan::ParallelPref parallel_pref =
        has_opt(opt, "parallel") ? axd::plan::parse_parallel_pref(to_lower_ascii(trim_ws(get_opt(opt, "parallel"))))
                                 : axd::plan::ParallelPref::Auto;
    const axd::plan::TpLinkMode tp_link_mode =
        has_opt(opt, "tp-link") ? axd::plan::parse_tp_link_mode(to_lower_ascii(trim_ws(get_opt(opt, "tp-link"))))
                                : axd::plan::TpLinkMode::Auto;

    axd::plan::PlanOptions plan_opts;
    plan_opts.max_context = req_ctx;
    plan_opts.max_slots = eng_slots;
    plan_opts.kv_fp8_or_q8 = kv_int8;
    plan_opts.kv_fp4 = kv_fp4;
    plan_opts.drafter_vram_bytes = 0;
    plan_opts.parallel_pref = parallel_pref;
    plan_opts.tp_link_mode = tp_link_mode;
    if (req_devs.size() >= 2) {
      plan_opts.devices = req_devs;
      plan_opts.device_hints.reserve(req_devs.size());
      for (int dev_id : req_devs) {
        const auto dhw = axd::plan::envelope_from_probe(pr, dev_id);
        axd::plan::DeviceHint dh{};
        dh.device = dev_id;
        dh.name = dhw.gpu_name;
        dh.cc_major = dhw.cc_major;
        dh.cc_minor = dhw.cc_minor;
        dh.is_wddm = dhw.is_wddm;
        dh.vram_total_bytes = dhw.vram_total_bytes;
        dh.vram_free_bytes = dhw.vram_free_bytes;
        dh.gddr_bw_gbs = dhw.gddr_bw_gbs;
        for (const auto& g : pr.gpus) {
          if (g.index == dev_id) {
            dh.sm_count = g.sm_count;
            break;
          }
        }
        plan_opts.device_hints.push_back(std::move(dh));
      }
      if (has_opt(opt, "gpu-share")) {
        std::string share_s = get_opt(opt, "gpu-share");
        std::replace(share_s.begin(), share_s.end(), ':', ',');
        std::stringstream gss(share_s);
        std::string item;
        while (std::getline(gss, item, ',')) {
          if (item.empty() || item == "auto") continue;
          try {
            const double w = std::stod(item);
            if (w > 0.0) plan_opts.gpu_share.push_back(w);
          } catch (...) {
          }
        }
      }
    }
    axd::engine::EngineConfig ecfg;
    ecfg.device = primary_dev;
    if (req_devs.size() >= 2) ecfg.devices = req_devs;
    ecfg.parallel_pref = parallel_pref;
    ecfg.tp_link_mode = tp_link_mode;
    ecfg.max_context = req_ctx;
    ecfg.max_slots = eng_slots;
    ecfg.cpu_threads = parse_int_opt(opt, "threads", 0);
    ecfg.exact_fp32_fitq = exact_mode;
    ecfg.deterministic = exact_mode || (mode_preset.mode == kern::Mode::Reproducible) ||
                         (has_opt(opt, "reproducible") && get_opt(opt, "reproducible", "1") != "0");
    ecfg.kv_fp4 = kv_fp4;
    ecfg.kv_int8_override = kv_fp4 ? 0 : (kv_int8 ? 1 : 0);

    auto finalize_ctx_and_pool = [&](const auto& model_spec) {
      const bool has_explicit_pool = has_opt(opt, "paged-kv-tokens");
      const int explicit_pool = has_explicit_pool ? std::max(0, parse_int_opt(opt, "paged-kv-tokens", 0)) : 0;
      const auto resolved = axd::plan::resolve_auto_context_and_paged_pool(
          model_spec, hw, plan_opts, user_slots, ctx_is_auto, req_ctx, has_explicit_pool, explicit_pool);
      req_ctx = resolved.context;
      plan_opts.max_context = req_ctx;
      plan_opts.paged_kv_pool_tokens = resolved.paged_kv_pool_tokens;
      ecfg.max_context = req_ctx;
      ecfg.paged_kv_pool_tokens = resolved.paged_kv_pool_tokens;
    };

    const bool is_any_fitq = axd::fitq::is_any_fitq_path(mp);

    if (is_any_fitq) {
      fitq_weights_ = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(mp));
      finalize_ctx_and_pool(fitq_weights_->spec);
      if (has_opt(opt, "lora")) {
        std::stringstream lss(get_opt(opt, "lora"));
        std::string item;
        while (std::getline(lss, item, ',')) {
          if (item.empty()) continue;
          const auto larg = axd::model::parse_lora_cli_arg(item);
          ecfg.lora_adapters.push_back(
              axd::model::load_lora_gguf(platform::utf8_path(larg.path), fitq_weights_->spec, larg.scale));
        }
      }
      const axd::plan::SplitPlan sp = axd::plan::build_split_plan(fitq_weights_->spec, hw, plan_opts);
      engine_ = std::make_unique<axd::engine::HybridDenseEngine>(*fitq_weights_, sp, ecfg);
      notes += axd::plan::format_split_plan(fitq_weights_->spec, sp);
    } else {
      gguf_files_ = std::make_unique<gguf::ModelFiles>(gguf::ModelFiles::open(mp));
      const axd::model::BoundDenseModel bm = axd::model::bind_dense_gguf(*gguf_files_);
      raw_weights_ = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*gguf_files_, bm));
      finalize_ctx_and_pool(raw_weights_->spec);
      if (has_opt(opt, "lora")) {
        std::stringstream lss(get_opt(opt, "lora"));
        std::string item;
        while (std::getline(lss, item, ',')) {
          if (item.empty()) continue;
          const auto larg = axd::model::parse_lora_cli_arg(item);
          ecfg.lora_adapters.push_back(
              axd::model::load_lora_gguf(platform::utf8_path(larg.path), raw_weights_->spec, larg.scale));
        }
      }
      const axd::plan::SplitPlan sp = axd::plan::build_split_plan(raw_weights_->spec, hw, plan_opts);
      engine_ = std::make_unique<axd::engine::HybridDenseEngine>(*raw_weights_, sp, ecfg);
      notes += axd::plan::format_split_plan(raw_weights_->spec, sp);
    }

    for (const auto& ad : ecfg.lora_adapters) {
      lora_states_.push_back(LoraAdapterState{
          ad.name, platform::path_to_utf8(ad.path), ad.user_scale, ad.alpha, static_cast<int>(ad.pairs.size())});
    }

    const auto& spec = engine_->spec();
    const auto& sp = engine_->split_plan();
    const auto tier = arch::query_model_support(arch::ModelFamily::Dense, hw.cc_major, hw.cc_minor);

    info_.name = std::format("gpu dense {} ({}) sm_{}{} [{}]",
                             axd::model::family_name(spec.family),
                             spec.is_fitq2_container ? "fitq2" : (spec.is_fitq1_container ? "fitq1" : "gguf"),
                             hw.cc_major, hw.cc_minor, tier.tier_slug);
    info_.n_vocab = spec.n_vocab;
    info_.eos = eos_tokens;
    for (int32_t eid : spec.extra_eos_token_ids) {
      if (eid >= 0 && eid < spec.n_vocab &&
          std::find(info_.eos.begin(), info_.eos.end(), eid) == info_.eos.end()) {
        info_.eos.push_back(eid);
      }
    }
    info_.max_slots = std::max(1, engine_->max_slots() - 1);
    info_.max_context = req_ctx;
    info_.max_rows = std::min(axd::engine::kMaxBatchTokens, std::max(1, info_.max_slots * 16));
    info_.prefill_rows = engine_->max_batch_tokens();
    info_.device_sampler = false;
    info_.drafter = false;
    info_.snapshots = false;
    info_.logprobs = true;
    info_.kv_mode = kv_fp4 ? KvMode::Q4 : (kv_int8 ? KvMode::Int8 : KvMode::F16);
    info_.mode = mode_str;
    if (kv_fp4) info_.lossy.push_back("kv-q4");
    else if (kv_int8) info_.lossy.push_back("kv-int8");
    else info_.lossy.push_back("kv-fp16");
    info_.offloading = (sp.host_pinned_dma_bytes > 0 || sp.host_avx2_ram_bytes > 0);
    info_.expert_residency = sp.ffn_vram_ratio;
    info_.radix_cache = false;  // DenseBackend does not expose save_prefix/restore_prefix to Scheduler.
    info_.page_tokens = axd::engine::kKvBlockSize;
    info_.supports_lang_guard = false;
    info_.supports_ko_en_penalty = false;

    if (!notes.empty() && notes.back() != '\n') notes.push_back('\n');
    notes += std::format("  tier      {} — {}\n", tier.tier_slug, tier.summary);

    slot_used_.assign(static_cast<size_t>(info_.max_slots), 0);
    logits_buf_.resize(static_cast<size_t>(info_.n_vocab));
  }

  const BackendInfo& info() const override { return info_; }

  int open() override {
    for (int s = 0; s < info_.max_slots; ++s) {
      if (!slot_used_[static_cast<size_t>(s)]) {
        slot_used_[static_cast<size_t>(s)] = 1;
        engine_->reset_slot_kv(to_eng_slot(s));
        return s;
      }
    }
    return -1;
  }

  void close(int slot) override {
    check_slot(slot);
    const int es = to_eng_slot(slot);
    engine_->release_slot_kv(es);
    engine_->reset_slot_kv(es);
    slot_used_[static_cast<size_t>(slot)] = 0;
  }

  int position(int slot) const override {
    check_slot(slot);
    return engine_->slot_seq_len(to_eng_slot(slot));
  }

  void prefill(std::vector<PrefillItem>& items) override {
    if (items.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t tok_cnt = 0;
    for (auto& it : items) {
      check_slot(it.slot);
      const int es = to_eng_slot(it.slot);
      for (size_t ti = 0; ti < it.tokens.size(); ++ti) {
        const int32_t tk = it.tokens[ti];
        if (tk < 0 || tk >= info_.n_vocab) {
          fail_request(it.slot, "dense: prefill token {} at index {} outside vocabulary ({})",
                       tk, ti, info_.n_vocab);
        }
      }
      const int cur_pos = engine_->slot_seq_len(es);
      if (cur_pos + static_cast<int>(it.tokens.size()) > info_.max_context) {
        fail_request(it.slot, "dense: context full ({} + {} > {})",
                     cur_pos, it.tokens.size(), info_.max_context);
      }
      ensure_paged_room(it.slot, cur_pos, static_cast<int>(it.tokens.size()));
      if (it.want_logits) {
        it.logits.resize(static_cast<size_t>(info_.n_vocab));
      }
      if (!it.tokens.empty()) {
        try {
          engine_->prefill_slot(
              es,
              std::span<const int32_t>(it.tokens.data(), it.tokens.size()),
              it.want_logits ? it.logits.data() : nullptr);
        } catch (const std::exception& e) {
          if (is_paged_kv_exhausted_error(e.what())) {
            fail_resource(it.slot, "dense: {}", e.what());
          }
          throw;
        }
        tok_cnt += it.tokens.size();
      } else if (it.want_logits) {
        std::fill(it.logits.begin(), it.logits.end(), 0.0f);
      }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard lk(stat_mu_);
    st_.prefill_tokens += tok_cnt;
    st_.prefill_ms += ms;
  }

  void decode(std::vector<DecodeItem>& items) override {
    if (items.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<size_t> valid_indices;
    valid_indices.reserve(items.size());
    std::vector<axd::engine::BatchSeqWindow> wins;
    wins.reserve(items.size());
    std::vector<axd::engine::BatchSlotCommit> commits;
    commits.reserve(items.size());
    std::vector<spec::SamplerState> after_states;
    after_states.reserve(items.size());
    bool need_any_logits = false;
    int batch_new_pages = 0;

    for (size_t i = 0; i < items.size(); ++i) {
      auto& it = items[i];
      it.error_status = 0;
      it.error_msg.clear();
      it.out.clear();
      it.logprobs.clear();
      it.drafted = 0;
      it.relaxed = 0;
      it.flags = 0;
      try {
        check_slot(it.slot);
        const int es = to_eng_slot(it.slot);
        if (it.root < 0 || it.root >= info_.n_vocab) {
          fail_request(it.slot, "dense: root token {} outside vocabulary ({})", it.root, info_.n_vocab);
        }
        const int cur_pos = engine_->slot_seq_len(es);
        if (cur_pos + 1 > info_.max_context) {
          fail_request(it.slot, "dense: context full ({} >= {})", cur_pos, info_.max_context);
        }
        const int add_p = pages_needed_delta(cur_pos, 1);
        if (engine_->uses_paged_kv() && batch_new_pages + add_p > kv_free_pages()) {
          fail_resource(it.slot, "dense: paged KV cache full (need {} page(s), {} available)",
                        batch_new_pages + add_p, kv_free_pages());
        }
        batch_new_pages += add_p;
        after_states.push_back(spec::advance(*it.st, *it.cfg, it.root));
        wins.push_back(axd::engine::BatchSeqWindow{es, {it.root}, {}});
        commits.push_back(axd::engine::BatchSlotCommit{es, {0}});
        valid_indices.push_back(i);
        if (!is_plain_greedy_cfg(*it.cfg) || it.want_top_logprobs >= 0) {
          need_any_logits = true;
        }
      } catch (const ResourceExhaustedError& re) {
        it.error_status = re.http_status;
        it.error_msg = re.what();
      } catch (const RequestError& re) {
        it.error_status = re.http_status;
        it.error_msg = re.what();
      }
    }

    if (!wins.empty()) {
      std::vector<int32_t> argmax_out(wins.size(), 0);
      bool batch_kv_exhausted = false;
      std::string batch_kv_err;
      try {
        engine_->evaluate_batch(wins, argmax_out.data(), need_any_logits);
        engine_->commit_batch_paths(commits);
      } catch (const std::exception& e) {
        if (is_paged_kv_exhausted_error(e.what())) {
          batch_kv_exhausted = true;
          batch_kv_err = e.what();
        } else {
          throw;
        }
      }

      if (batch_kv_exhausted) {
        for (size_t row = 0; row < valid_indices.size(); ++row) {
          auto& it = items[valid_indices[row]];
          it.error_status = 503;
          it.error_msg = std::format("dense: {}", batch_kv_err);
          it.out.clear();
        }
      } else for (size_t row = 0; row < valid_indices.size(); ++row) {
        auto& it = items[valid_indices[row]];
        const spec::SamplerState& after = after_states[row];
        try {
          int32_t next_tok = argmax_out[row];
          const bool need_row_logits = !is_plain_greedy_cfg(*it.cfg) || it.want_top_logprobs >= 0;
          if (need_row_logits) {
            engine_->copy_logit_row(static_cast<int>(row), logits_buf_.data());
            spec::apply_mask_and_penalties(logits_buf_, *it.cfg, after);
            if (!is_plain_greedy_cfg(*it.cfg)) {
              const spec::Dist p = spec::truncate_softmax(logits_buf_, *it.cfg);
              if (p.tok.empty()) {
                fail_request(it.slot, "dense: grammar or token filter left zero allowed tokens");
              }
              spec::PhiloxDecider dec(it.seed);
              const int32_t pos = engine_->slot_seq_len(to_eng_slot(it.slot));
              next_tok = p.tok[static_cast<size_t>(dec.pick(p, pos, 0, 0, spec::Draw::Plain))];
            }
            if (it.want_top_logprobs >= 0) {
              it.logprobs.push_back(compute_token_logprob(
                  logits_buf_.data(), static_cast<size_t>(info_.n_vocab), next_tok, it.want_top_logprobs));
            }
          }
          it.out.assign(1, next_tok);
          *it.st = after.committed();
        } catch (const RequestError& re) {
          it.error_status = re.http_status;
          it.error_msg = re.what();
          it.out.clear();
        } catch (const std::bad_alloc&) {
          throw;
        } catch (const std::exception& e) {
          it.error_status = 400;
          it.error_msg = e.what();
          it.out.clear();
        }
      }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard lk(stat_mu_);
    st_.windows += 1;
    st_.decode_rows += wins.size();
    st_.decode_ms += ms;
  }

  bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
    if (tokens.empty()) return false;
    if (static_cast<int>(tokens.size()) > info_.max_context) {
      fail_request(-1, "dense: embed input of {} tokens exceeds context ({})", tokens.size(), info_.max_context);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] < 0 || tokens[i] >= info_.n_vocab) {
        fail_request(-1, "dense: embed token {} at index {} outside vocabulary ({})", tokens[i], i, info_.n_vocab);
      }
    }
    ensure_paged_room(-1, 0, static_cast<int>(tokens.size()));
    out.resize(static_cast<size_t>(engine_->spec().n_embd));
    // Runs strictly on isolated engine slot 0 (never assigned to user slots 1..max_slots).
    try {
      engine_->extract_embedding(std::span<const int32_t>(tokens.data(), tokens.size()),
                                 out.data(), /*mean_pool=*/false, /*l2_normalize=*/true);
    } catch (const std::exception& e) {
      if (is_paged_kv_exhausted_error(e.what())) {
        fail_resource(-1, "dense: {}", e.what());
      }
      throw;
    }
    return true;
  }

  std::vector<LoraAdapterState> lora_adapters_state() const override {
    return lora_states_;
  }

  std::string lora_json() const override {
    std::string out = "{\"adapters\":[";
    auto append_escaped = [&](const std::string& s) {
      for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') {
          out.push_back('\\');
          out.push_back(static_cast<char>(ch));
        } else if (ch >= 0x20) {
          out.push_back(static_cast<char>(ch));
        }
      }
    };
    for (size_t i = 0; i < lora_states_.size(); ++i) {
      if (i > 0) out += ",";
      out += std::format("{{\"index\":{},\"name\":\"", i);
      append_escaped(lora_states_[i].name);
      out += std::format("\",\"scale\":{:.6g},\"alpha\":{:.6g},\"tensors\":{}}}",
                         lora_states_[i].scale, lora_states_[i].alpha, lora_states_[i].n_pairs);
    }
    out += "]}";
    return out;
  }

  int kv_free_pages() const override {
    if (!engine_->uses_paged_kv()) return -1;
    const auto pst = engine_->paged_kv_stats();
    return std::max(0, pst.blocks_free + pst.blocks_cached);
  }

  int kv_total_pages() const override {
    if (!engine_->uses_paged_kv()) return -1;
    return engine_->paged_kv_stats().blocks_total;
  }

  int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
    (void)slot;
    return pages_needed_delta(static_cast<int>(cur_len), static_cast<int>(add_len));
  }

  BackendStats stats() const override {
    std::lock_guard lk(stat_mu_);
    return st_;
  }

 private:
  static constexpr int to_eng_slot(int user_slot) { return user_slot + 1; }

  static int pages_needed_delta(int cur_len, int add_len) {
    if (add_len <= 0) return 0;
    constexpr int B = axd::engine::kKvBlockSize;
    const int before = (std::max(0, cur_len) + B - 1) / B;
    const int after = (std::max(0, cur_len) + add_len + B - 1) / B;
    return std::max(0, after - before);
  }

  void ensure_paged_room(int slot, int cur_len, int add_len) const {
    if (!engine_->uses_paged_kv() || add_len <= 0) return;
    const int need = pages_needed_delta(cur_len, add_len);
    const int avail = kv_free_pages();
    if (need > avail) {
      fail_resource(slot, "dense: paged KV cache full (need {} page(s), {} available)", need, avail);
    }
  }

  void check_slot(int slot) const {
    if (slot < 0 || slot >= info_.max_slots || !slot_used_[static_cast<size_t>(slot)]) {
      fail("dense: slot {} is not open", slot);
    }
  }

  BackendInfo info_;
  std::unique_ptr<gguf::ModelFiles> gguf_files_;
  std::unique_ptr<axd::ref::RawDenseWeights> raw_weights_;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq_weights_;
  std::unique_ptr<axd::engine::HybridDenseEngine> engine_;
  std::vector<uint8_t> slot_used_;
  std::vector<float> logits_buf_;
  std::vector<LoraAdapterState> lora_states_;
  mutable std::mutex stat_mu_;
  BackendStats st_{};
};

}  // namespace

std::unique_ptr<Backend> make_dense_backend(
    const std::string& model_path,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes) {
  return std::make_unique<DenseBackend>(model_path, eos_tokens, opt, notes);
}

}  // namespace vx::serve
