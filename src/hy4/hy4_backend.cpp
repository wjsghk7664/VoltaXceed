// SPDX-License-Identifier: MIT
// Hy4.1-flash (`hy_v4_flash`) Serving Backend (`vx::serve::Backend`) & CLI Runners (`vx run` / `vx-prefill`).
#include "hy4/hy4_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.h"
#include "hy4/hy4_engine.h"
#include "hy4/hy4_kernels.cuh"
#include "serve/tokenizer.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"

namespace vx::hy4 {
namespace {

using Opt = std::map<std::string, std::string>;
using Clock = std::chrono::steady_clock;

std::string opt_get(const Opt& o, const std::string& k, const std::string& def = "") {
  const auto it = o.find(k);
  return (it == o.end()) ? def : it->second;
}

std::string opt_nonempty(const Opt& o, const std::string& k, const std::string& def = "") {
  const auto it = o.find(k);
  return (it == o.end() || it->second.empty()) ? def : it->second;
}

bool opt_has(const Opt& o, const std::string& k) {
  return o.find(k) != o.end();
}

int opt_int(const Opt& o, const std::string& k, int def) {
  const auto it = o.find(k);
  if (it == o.end() || it->second.empty()) return def;
  return std::atoi(it->second.c_str());
}

double opt_dbl(const Opt& o, const std::string& k, double def) {
  const auto it = o.find(k);
  if (it == o.end() || it->second.empty()) return def;
  return std::atof(it->second.c_str());
}

std::string to_lower_ascii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

std::string trim_ws(std::string_view sv) {
  size_t b = 0, e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

bool opt_flag_on(const Opt& o, const std::string& k) {
  const auto it = o.find(k);
  if (it == o.end()) return false;
  const std::string lo = to_lower_ascii(trim_ws(it->second));
  return lo != "0" && lo != "false" && lo != "off" && lo != "no";
}

int resolve_cuda_device_token(std::string_view raw_tok) {
  std::string tok = trim_ws(raw_tok);
  // Strip optional `:layers` suffix while preserving PCI bus IDs (e.g., `0000:01:00.0`).
  const size_t c1 = tok.find(':');
  if (c1 != std::string::npos && tok.find(':', c1 + 1) == std::string::npos &&
      tok.find('.', c1 + 1) == std::string::npos) {
    tok = tok.substr(0, c1);
  }
  if (tok.empty()) fail("hy4: empty GPU specifier in --device/--stages");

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
      fail("hy4: invalid CUDA device index '{}' ({} visible device(s))", tok, n_devs);
    }
    return static_cast<int>(idx);
  }

  int pci_dev = -1;
  if (cudaDeviceGetByPCIBusId(&pci_dev, tok.c_str()) == cudaSuccess && pci_dev >= 0) {
    return pci_dev;
  }
  (void)cudaGetLastError();

  const std::string tl = to_lower_ascii(tok);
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
      const std::string bl = to_lower_ascii(bus_buf);
      if (bl == tl || (tl.size() >= 2 && bl.find(tl) != std::string::npos)) return i;
    }
  }
  (void)cudaGetLastError();
  fail("hy4: unknown or unavailable GPU specifier '{}'", tok);
}

std::vector<int> parse_devices(const Opt& o) {
  std::string raw = opt_nonempty(o, "stages",
                                 opt_nonempty(o, "gpus",
                                              opt_nonempty(o, "devices",
                                                           opt_nonempty(o, "device", ""))));
  raw = trim_ws(raw);
  const std::string raw_lo = to_lower_ascii(raw);
  if (raw_lo == "auto" || raw_lo == "all") {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) {
      std::vector<int> out;
      for (int i = 0; i < n; ++i) out.push_back(i);
      return out;
    }
    return {0};
  }
  if (raw.empty()) {
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess && n > 1) {
      // Auto-use all visible GPUs for multi-GPU Hy4.1-flash (220B MoE)
      std::vector<int> out;
      for (int i = 0; i < n; ++i) out.push_back(i);
      return out;
    }
    return {0};
  }
  std::vector<int> out;
  std::stringstream ss(raw);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    const std::string trimmed = trim_ws(tok);
    if (!trimmed.empty()) {
      const int dev = resolve_cuda_device_token(trimmed);
      if (std::find(out.begin(), out.end(), dev) == out.end()) out.push_back(dev);
    }
  }
  return out.empty() ? std::vector<int>{0} : out;
}

Hy4EngineConfig parse_hy4_config(const Opt& o, std::string* resolved_mode_label = nullptr,
                                int default_chunk = 0) {
  Hy4EngineConfig cfg;
  cfg.devices = parse_devices(o);
  cfg.max_context = opt_int(o, "ctx", opt_int(o, "context", opt_int(o, "max-context", 8192)));
  cfg.max_slots = opt_int(o, "slots", opt_int(o, "max-slots", opt_int(o, "max-requests", 2)));
  cfg.prefill_chunk = prefill_chunk_option(o, default_chunk);
  cfg.cpu_moe_threads = opt_int(o, "cpu-threads", 0);
  cfg.vram_margin_gb = opt_dbl(o, "vram-margin-gb", 0.6);
  cfg.expert_vram_gb = opt_dbl(o, "expert-vram-gb", -1.0);
  const std::string engram_lo = to_lower_ascii(trim_ws(opt_get(o, "engram", "")));
  if (opt_flag_on(o, "no-engram") || engram_lo == "off" || engram_lo == "0") {
    cfg.enable_engram = false;
  } else if (opt_has(o, "engram") && !opt_get(o, "engram").empty()) {
    cfg.engram_path_override = opt_get(o, "engram");
  }
  const std::string draft_raw = to_lower_ascii(trim_ws(opt_nonempty(o, "draft", opt_nonempty(o, "draft-depth", ""))));
  const std::string dfly_lo = to_lower_ascii(trim_ws(opt_get(o, "dfly", "")));
  if (opt_flag_on(o, "no-draft") || opt_flag_on(o, "no-drafter") || opt_flag_on(o, "no-spec") ||
      draft_raw == "0" || draft_raw == "off" || draft_raw == "none" || dfly_lo == "off") {
    cfg.enable_dfly = false;
    cfg.dfly_draft_depth = 0;
  } else {
    if (opt_has(o, "dfly") && !opt_get(o, "dfly").empty()) {
      cfg.dfly_path_override = opt_get(o, "dfly");
    } else if (opt_has(o, "drafter") && !opt_get(o, "drafter").empty()) {
      cfg.dfly_path_override = opt_get(o, "drafter");
    }
    if (draft_raw.empty() || draft_raw == "auto") {
      cfg.dfly_draft_depth = 7;
    } else {
      char* endp = nullptr;
      const long parsed_depth = std::strtol(draft_raw.c_str(), &endp, 10);
      if (!endp || *endp != '\0' || parsed_depth < 0) {
        fail("hy4: invalid --draft '{}': expected 'auto' or non-negative integer", draft_raw);
      }
      cfg.dfly_draft_depth = std::clamp(static_cast<int>(parsed_depth), 0, 7);
      if (cfg.dfly_draft_depth == 0) cfg.enable_dfly = false;
    }
    cfg.dfly_conf_thresh = static_cast<float>(opt_dbl(o, "draft-conf", 0.0));
  }
  std::string mode_raw = to_lower_ascii(trim_ws(opt_get(o, "mode", "")));
  if (mode_raw.empty()) {
    if (const char* em = std::getenv("VX_MODE"); em && *em) mode_raw = to_lower_ascii(trim_ws(em));
  }
  if (mode_raw == "exact" || mode_raw == "reproducible" || opt_flag_on(o, "reproducible")) {
    cfg.exact_mode = true;
  }
  if (resolved_mode_label) {
    if (mode_raw == "reproducible" || (mode_raw.empty() && opt_flag_on(o, "reproducible"))) {
      *resolved_mode_label = "reproducible";
    } else if (cfg.exact_mode) {
      *resolved_mode_label = "exact";
    } else {
      *resolved_mode_label = "default";
    }
  }
  return cfg;
}

bool hy4_is_sticky_cuda_fault(cudaError_t ce) {
  switch (ce) {
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorECCUncorrectable:
    case cudaErrorDevicesUnavailable:
    case cudaErrorUnknown:
      return true;
    default:
      return false;
  }
}

[[noreturn]] void throw_hy4_classified_error(int slot, const char* op, const std::string& msg) {
  const cudaError_t ce = cudaPeekAtLastError();
  if (hy4_is_sticky_cuda_fault(ce)) {
    fail_device(-1, "hy4 {} fatal CUDA fault ({}): {}", op, cudaGetErrorString(ce), msg);
  }
  (void)cudaGetLastError();
  if (ce == cudaErrorMemoryAllocation ||
      msg.find("out of memory") != std::string::npos ||
      msg.find("cudaMalloc") != std::string::npos) {
    fail_resource(slot, "hy4 {} out of memory: {}", op, msg);
  }
  const bool client_err =
      (msg.find("context length") != std::string::npos) ||
      (msg.find("invalid") != std::string::npos) ||
      (msg.find("grammar") != std::string::npos) ||
      (msg.find("masked") != std::string::npos);
  throw RequestError(slot, std::format("hy4 {}: {}", op, msg), client_err ? 400 : 500);
}

inline int32_t sample_token_from_dist(const spec::Dist& d, double u) {
  if (d.empty()) return 0;
  const int32_t idx = spec::sample_index(d, u);
  const size_t clamped = static_cast<size_t>(std::max<int32_t>(0, std::min<int32_t>(idx, static_cast<int32_t>(d.tok.size()) - 1)));
  return d.tok[clamped];
}

// Fast exact sparse distribution builder for plain (temperature / top_k / top_p / min_p) without sorting 120K zeros;
// falls back to full spec::make_dist when grammar, penalties, DRY, logit_bias, top_nsigma, or XTC are active.
spec::Dist make_dist_fast(const float* logits, int V, const spec::SamplerConfig& cfg, const spec::SamplerState& st) {
  const bool need_full = (cfg.grammar != nullptr) || (cfg.dry_multiplier > 0.f) || !cfg.logit_bias.empty() ||
                         (cfg.top_nsigma > 0.f) || (cfg.xtc_probability > 0.f) ||
                         (cfg.penalty_last_n != 0 &&
                          (cfg.repeat_penalty != 1.f || cfg.presence_penalty != 0.f || cfg.frequency_penalty != 0.f));
  if (need_full) return spec::make_dist(logits, V, cfg, st);

  float mx = -1e38f;
  int32_t best_id = 0;
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (v > mx) {
      mx = v;
      best_id = i;
    }
  }
  if (cfg.greedy()) return spec::point_mass(best_id);

  const double inv_t = 1.0 / std::max<double>(cfg.temperature, 1e-6);
  struct Entry {
    int32_t id;
    double p;
  };
  std::vector<Entry> cands;
  cands.reserve(256);
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    const double z = (static_cast<double>(logits[i]) - static_cast<double>(mx)) * inv_t;
    if (z > -24.0) {
      const double w = std::exp(z);
      cands.push_back({i, w});
      sum += w;
    }
  }
  if (cands.empty() || sum <= 0.0) return spec::point_mass(best_id);

  const bool need_sort = (cfg.top_k > 0 && static_cast<int>(cands.size()) > cfg.top_k) ||
                         (cfg.top_p > 0.f && cfg.top_p < 1.f && cands.size() > 1) ||
                         (cfg.min_p > 0.f && cands.size() > 1);
  if (need_sort) {
    std::sort(cands.begin(), cands.end(), [](const Entry& a, const Entry& b) {
      return (a.p != b.p) ? (a.p > b.p) : (a.id < b.id);
    });
    if (cfg.top_k > 0 && static_cast<int>(cands.size()) > cfg.top_k) {
      cands.resize(static_cast<size_t>(cfg.top_k));
    }
    if (cfg.min_p > 0.f && cands.size() > 1) {
      const double thresh = static_cast<double>(cfg.min_p) * cands[0].p;
      size_t keep = 1;
      while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
      cands.resize(keep);
    }
    sum = 0.0;
    for (const auto& c : cands) sum += c.p;
    if (cfg.top_p > 0.f && cfg.top_p < 1.f && cands.size() > 1 && sum > 0.0) {
      double acc = 0.0;
      size_t keep = cands.size();
      for (size_t i = 0; i < cands.size(); ++i) {
        acc += cands[i].p / sum;
        if (acc >= static_cast<double>(cfg.top_p)) {
          keep = i + 1;
          break;
        }
      }
      cands.resize(keep);
    }
    // Restore ascending token-id order required by spec::Dist!
    std::sort(cands.begin(), cands.end(), [](const Entry& a, const Entry& b) { return a.id < b.id; });
  }
  sum = 0.0;
  for (const auto& c : cands) sum += c.p;
  spec::Dist d;
  d.tok.reserve(cands.size());
  d.p.reserve(cands.size());
  const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
  for (const auto& c : cands) {
    d.tok.push_back(c.id);
    d.p.push_back(c.p * inv_s);
  }
  return d;
}

// ============================================================================
// Hy4ServeBackend (implements vx::serve::Backend for vx serve / chat / bench)
// ============================================================================

class Hy4ServeBackend final : public serve::Backend {
 public:
  Hy4ServeBackend(std::unique_ptr<Hy4Engine> eng, serve::BackendInfo info)
      : eng_(std::move(eng)), info_(std::move(info)) {
    info_.supports_lang_guard = false;
    info_.supports_ko_en_penalty = false;
  }

  const serve::BackendInfo& info() const override { return info_; }

  int open() override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->open_slot();
  }

  void close(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    eng_->close_slot(slot);
  }

  int position(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->slot_pos(slot);
  }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    const auto t0 = Clock::now();
    for (auto& it : items) {
      if (it.cancel_fn && it.cancel_fn()) continue;
      if (it.tokens.empty()) continue;
      std::string err;
      std::vector<float>* lout = it.want_logits ? &it.logits : nullptr;
      try {
        if (!eng_->forward(it.slot, it.tokens, lout, /*all_row_logits=*/false, &err)) {
          throw_hy4_classified_error(it.slot, "prefill", err);
        }
      } catch (const DeviceFaultError&) {
        throw;
      } catch (const RequestError& re) {
        if (re.slot < 0) throw RequestError(it.slot, re.what(), re.http_status);
        throw;
      } catch (const std::bad_alloc& ba) {
        fail_resource(it.slot, "hy4 prefill out of host memory: {}", ba.what());
      } catch (const std::exception& e) {
        throw_hy4_classified_error(it.slot, "prefill", e.what());
      }
      st_dirty = true;
      stats_.prefill_tokens += it.tokens.size();
    }
    st_dirty = true;
    stats_.prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    sync_cached_stats_locked();
    st_dirty = false;
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    const auto t0 = Clock::now();
    const int V = eng_->vocab_size();

    for (auto& it : items) {
      it.out.clear();
      it.logprobs.clear();
      it.drafted = 0;
      it.relaxed = 0;
      it.error_status = 0;
      it.error_msg.clear();

      try {
        const spec::SamplerConfig cfg = it.cfg ? *it.cfg : spec::SamplerConfig{};
        spec::SamplerState st = it.st ? *it.st : spec::SamplerState{};
        const int start_pos = eng_->slot_pos(it.slot);

        // 1) Optional DFly2.1 draft proposal (lossless!)
        DflyProposal prop;
        int want_k = (eng_->has_dfly() && it.policy.max_nodes > 0)
                         ? std::min<int>(it.policy.max_nodes, eng_->config().dfly_draft_depth)
                         : 0;
        want_k = spec::clamp_draft_cap(want_k, it.policy);
        if (it.max_tokens_rem >= 0) {
          want_k = std::min(want_k, std::max(0, it.max_tokens_rem - 1));
        }
        want_k = std::min(want_k, std::max(0, info_.max_context - start_pos - 1));
        want_k = std::max(0, want_k);
        std::vector<float> draft_logits_host;
        if (want_k > 0) {
          const auto handles = eng_->make_dfly_handles(it.slot);
          uint64_t rng = it.seed;
          if (eng_->dfly().propose(it.root, start_pos, eng_->last_h_t_dev(it.slot), handles,
                                   want_k, cfg.temperature, cfg.top_p, eng_->config().dfly_conf_thresh,
                                   rng, prop, eng_->primary_stream())) {
            it.drafted = static_cast<int>(prop.tokens.size());
          }
        }

        // 2) Target verification forward over [root, d_0, d_1, ..., d_{K-1}]
        std::vector<int32_t> batch_toks;
        batch_toks.reserve(1 + prop.tokens.size());
        batch_toks.push_back(it.root);
        for (int32_t d : prop.tokens) batch_toks.push_back(d);

        const bool plain_no_extras =
            (it.want_top_logprobs < 0) && (cfg.grammar == nullptr) &&
            (cfg.dry_multiplier <= 0.f) && cfg.logit_bias.empty() &&
            (cfg.top_nsigma <= 0.f) && (cfg.xtc_probability <= 0.f) &&
            !(cfg.penalty_last_n != 0 &&
              (cfg.repeat_penalty != 1.f || cfg.presence_penalty != 0.f || cfg.frequency_penalty != 0.f));
        const bool plain_gpu_greedy = cfg.greedy() && plain_no_extras;
        const bool plain_gpu_temp = (!cfg.greedy()) && plain_no_extras && (cfg.temperature > 0.0f) && eng_->supports_gpu_temp_verify();

        st = spec::advance(st, cfg, it.root);
        int n_acc = 0;
        int32_t bonus = -1;
        std::string err;

        if (plain_gpu_greedy) {
          std::vector<int32_t> target_argmax;
          if (!eng_->forward_greedy(it.slot, batch_toks, &target_argmax, /*all_row_logits=*/true, &err)) {
            throw_hy4_classified_error(it.slot, "decode", err);
          }
          for (int j = 0; j < static_cast<int>(prop.tokens.size()); ++j) {
            const int32_t d_tok = prop.tokens[j];
            const int32_t t_best = target_argmax[j];
            if (d_tok == t_best) {
              it.out.push_back(d_tok);
              st = spec::advance(st, cfg, d_tok);
              ++n_acc;
            } else {
              bonus = t_best;
              break;
            }
          }
          if (bonus < 0) {
            bonus = target_argmax[prop.tokens.size()];
          }
        } else {
          bool used_gpu_temp = false;
          bool need_host_fb = false;
          if (plain_gpu_temp) {
            int gpu_acc = 0;
            int32_t gpu_bonus = -1;
            if (!eng_->forward_verify_temp(it.slot, batch_toks,
                                           prop.draft_logits_dev,
                                           prop.tokens.empty() ? nullptr : prop.tokens.data(),
                                           static_cast<int>(prop.tokens.size()),
                                           cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k,
                                           it.seed, start_pos,
                                           gpu_acc, gpu_bonus, need_host_fb, &err)) {
              throw_hy4_classified_error(it.slot, "decode", err);
            }
            if (!need_host_fb) {
              for (int j = 0; j < gpu_acc && j < static_cast<int>(prop.tokens.size()); ++j) {
                it.out.push_back(prop.tokens[j]);
                st = spec::advance(st, cfg, prop.tokens[j]);
              }
              n_acc = gpu_acc;
              bonus = gpu_bonus;
              used_gpu_temp = true;
            }
          }
          if (!used_gpu_temp) {
            std::vector<float> target_logits;
            if (need_host_fb) {
              // Target forward already executed on GPU; pull computed logits directly without re-running!
              const size_t n_rows = prop.tokens.size() + 1;
              target_logits.resize(n_rows * static_cast<size_t>(V));
              cudaMemcpy(target_logits.data(), eng_->last_logits_dev(),
                         target_logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
            } else {
              if (!eng_->forward(it.slot, batch_toks, &target_logits, /*all_row_logits=*/true, &err)) {
                throw_hy4_classified_error(it.slot, "decode", err);
              }
            }
            if (!cfg.greedy() && prop.draft_logits_dev && !prop.tokens.empty()) {
              draft_logits_host.resize(prop.tokens.size() * static_cast<size_t>(V));
              cudaMemcpy(draft_logits_host.data(), prop.draft_logits_dev,
                         draft_logits_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
            }

            // 3) Lossless verification (T == 0 exact greedy; T > 0 exact Leviathan/Chen rejection sampling!)
            spec::SamplerConfig draft_dist_cfg{};
            draft_dist_cfg.temperature = cfg.temperature;
            draft_dist_cfg.top_p = cfg.top_p;

            auto lp_masked = [&](const float* row, int32_t tok, const spec::SamplerState& cur_st) {
              std::vector<float> z_lp(row, row + V);
              spec::apply_mask_and_penalties(z_lp, cfg, cur_st);
              return serve::compute_token_logprob(z_lp.data(), z_lp.size(), tok, it.want_top_logprobs);
            };

            for (int j = 0; j < static_cast<int>(prop.tokens.size()); ++j) {
              const float* trow = target_logits.data() + static_cast<size_t>(j) * V;
              const spec::Dist p = make_dist_fast(trow, V, cfg, st);
              if (p.empty()) fail_request(it.slot, "hy4 decode: grammar masked all tokens");
              const int32_t d_tok = prop.tokens[j];
              const int pos_j = start_pos + 1 + j;

              if (cfg.greedy()) {
                const int32_t t_best = p.argmax();
                if (d_tok == t_best) {
                  it.out.push_back(d_tok);
                  if (it.want_top_logprobs >= 0) {
                    it.logprobs.push_back(lp_masked(trow, d_tok, st));
                  }
                  st = spec::advance(st, cfg, d_tok);
                  ++n_acc;
                } else {
                  bonus = t_best;
                  if (it.want_top_logprobs >= 0) {
                    it.logprobs.push_back(lp_masked(trow, bonus, st));
                  }
                  break;
                }
              } else {
                // Lossless rejection sampling with exact Philox uniforms!
                const float* qrow = draft_logits_host.data() + static_cast<size_t>(j) * V;
                const spec::Dist q = make_dist_fast(qrow, V, draft_dist_cfg, st);
                const double pd = p.prob(d_tok);
                const double qd = q.prob(d_tok);
                const double u_acc = spec::uniform(it.seed, pos_j, 0, j, spec::Draw::Accept);
                if (qd > 0.0 && u_acc * qd < pd) {
                  it.out.push_back(d_tok);
                  if (it.want_top_logprobs >= 0) {
                    it.logprobs.push_back(lp_masked(trow, d_tok, st));
                  }
                  st = spec::advance(st, cfg, d_tok);
                  ++n_acc;
                } else {
                  spec::Dist res = spec::residual(p, q);
                  const double u_res = spec::uniform(it.seed, pos_j, 0, j, spec::Draw::Residual);
                  bonus = res.empty() ? sample_token_from_dist(p, u_res) : sample_token_from_dist(res, u_res);
                  if (it.want_top_logprobs >= 0) {
                    it.logprobs.push_back(lp_masked(trow, bonus, st));
                  }
                  break;
                }
              }
            }

            // If all K draft tokens were accepted (or K == 0), sample bonus token from row K!
            if (bonus < 0) {
              const int last_row = static_cast<int>(prop.tokens.size());
              const float* trow = target_logits.data() + static_cast<size_t>(last_row) * V;
              const spec::Dist p = make_dist_fast(trow, V, cfg, st);
              if (p.empty()) fail_request(it.slot, "hy4 decode: grammar masked all tokens");
              const int pos_b = start_pos + 1 + last_row;
              if (cfg.greedy()) {
                bonus = p.argmax();
              } else {
                const double u = spec::uniform(it.seed, pos_b, 0, 0, spec::Draw::Plain);
                bonus = sample_token_from_dist(p, u);
              }
              if (it.want_top_logprobs >= 0) {
                it.logprobs.push_back(lp_masked(trow, bonus, st));
              }
            }
          }
        }

        it.out.push_back(bonus);
        // Roll back rejected speculative KV / indexer / Engram positions & promote accepted row's h_t + DSA selection!
        const int committed_pos = start_pos + 1 + n_acc;
        eng_->rollback_slot(it.slot, committed_pos);
        if (!prop.tokens.empty()) {
          eng_->select_verify_row(it.slot, n_acc, committed_pos - 1);
        }

        if (it.st) *it.st = st.committed();
        st_dirty = true;
        ++stats_.windows;
        stats_.decode_rows += batch_toks.size();
      } catch (const DeviceFaultError&) {
        throw;
      } catch (const RequestError& re) {
        if (items.size() == 1) {
          if (re.slot < 0) throw RequestError(it.slot, re.what(), re.http_status);
          throw;
        }
        it.out.clear();
        it.logprobs.clear();
        it.error_status = re.http_status > 0 ? re.http_status : 400;
        it.error_msg = re.what();
      } catch (const std::bad_alloc& ba) {
        if (items.size() == 1) {
          fail_resource(it.slot, "hy4 decode out of host memory: {}", ba.what());
        }
        it.out.clear();
        it.logprobs.clear();
        it.error_status = 503;
        it.error_msg = ba.what();
      } catch (const std::exception& e) {
        if (items.size() == 1) {
          throw_hy4_classified_error(it.slot, "decode", e.what());
        }
        const cudaError_t ce = cudaPeekAtLastError();
        if (hy4_is_sticky_cuda_fault(ce)) {
          fail_device(-1, "hy4 decode fatal CUDA fault ({}): {}", cudaGetErrorString(ce), e.what());
        }
        (void)cudaGetLastError();
        it.out.clear();
        it.logprobs.clear();
        it.error_status = 500;
        it.error_msg = std::format("hy4 decode: {}", e.what());
      }
    }

    st_dirty = true;
    stats_.decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    sync_cached_stats_locked();
    st_dirty = false;
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(stat_mu_);
    return cached_stats_;
  }

 private:
  void sync_cached_stats_locked() noexcept {
    std::lock_guard<std::mutex> lk(stat_mu_);
    cached_stats_ = stats_;
  }

  struct StatsSyncGuard {
    Hy4ServeBackend& self;
    bool& dirty;
    StatsSyncGuard(Hy4ServeBackend& s, bool& d) noexcept : self(s), dirty(d) {}
    StatsSyncGuard(const StatsSyncGuard&) = delete;
    StatsSyncGuard& operator=(const StatsSyncGuard&) = delete;
    ~StatsSyncGuard() {
      if (dirty) self.sync_cached_stats_locked();
    }
  };

  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  std::unique_ptr<Hy4Engine> eng_;
  serve::BackendInfo info_;
  serve::BackendStats stats_{};
  serve::BackendStats cached_stats_{};
};

}  // namespace

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf,
    const model::ModelBinding& mb,
    const std::vector<int32_t>& eos_tokens,
    const std::map<std::string, std::string>& opt,
    std::string& notes) {
  std::string mode_label = "default";
  Hy4EngineConfig cfg = parse_hy4_config(opt, &mode_label);
  auto eng = std::make_unique<Hy4Engine>();
  std::string err;
  if (!eng->load(mf, mb, cfg, &err)) {
    fail("hy4 backend load failed: {}", err);
  }

  serve::BackendInfo info;
  info.name = std::format("hy4.1-flash ({} GPU{}, {:.0f}% VRAM experts{}{})",
                          eng->world_size(), eng->world_size() > 1 ? "s" : "",
                          100.0 * eng->stats().expert_residency(),
                          eng->has_engram() ? ", 0-VRAM Engram" : "",
                          eng->has_dfly() ? ", DFly2.1" : "");
  info.n_vocab = eng->vocab_size();
  info.eos = eos_tokens.empty() ? std::vector<int32_t>{Hy4Constants::kEosTokenId} : eos_tokens;
  info.max_slots = cfg.max_slots;
  info.max_context = cfg.max_context;
  info.max_rows = cfg.max_rows;
  info.prefill_rows = cfg.prefill_chunk;
  info.drafter = eng->has_dfly();
  info.auto_draft_nodes = eng->has_dfly() ? cfg.dfly_draft_depth : 0;
  info.auto_draft_conf = cfg.dfly_conf_thresh;
  info.offloading = (eng->stats().cpu_cold_experts > 0);
  info.tp_ep = (eng->world_size() > 1);
  info.expert_residency = eng->stats().expert_residency();
  info.n_embd = eng->hidden_size();
  info.logprobs = true;
  info.supports_lang_guard = false;
  info.supports_ko_en_penalty = false;
  info.mode = mode_label;
  notes = info.name;
  return std::make_unique<Hy4ServeBackend>(std::move(eng), std::move(info));
}

int run_cli_run(const gguf::ModelFiles& mf,
                const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  auto vdata = serve::load_vocab_gguf(mf);
  const int32_t vocab_eos = vdata.eos;
  serve::Tokenizer tok(std::move(vdata));
  std::vector<int32_t> eos = {Hy4Constants::kEosTokenId};
  if (vocab_eos >= 0) eos = {vocab_eos};

  std::string notes;
  auto backend = make_gpu_backend(mf, mb, eos, opt, notes);
  std::printf("[hy4-run] %s\n", notes.c_str());

  const int max_tokens = opt_int(opt, "tokens", opt_int(opt, "max-tokens", opt_int(opt, "n", 128)));
  const float temp = static_cast<float>(opt_dbl(opt, "temp", opt_dbl(opt, "temperature", 0.0)));
  const float top_p = static_cast<float>(opt_dbl(opt, "top-p", 0.95));
  const uint64_t seed = static_cast<uint64_t>(opt_int(opt, "seed", 42));
  const int reps = std::max(1, opt_int(opt, "reps", 1));
  const int draft_nodes = backend->info().drafter ? backend->info().auto_draft_nodes : 0;

  std::vector<int32_t> prompt_ids;
  const bool raw_prompt = opt_flag_on(opt, "raw");
  const bool no_think = opt_flag_on(opt, "no-think");
  const std::string pfile = opt_get(opt, "prompt-file", opt_get(opt, "prompts", ""));
  if (!pfile.empty()) {
    const auto seqs = serve::load_cli_prompt_file(
        pfile, &mf, /*raw=*/raw_prompt, /*think=*/!no_think,
        /*max_vocab=*/backend->info().n_vocab, /*is_mistral5=*/false, /*is_gemma4=*/false, /*is_hy4=*/true);
    if (seqs.empty() || seqs[0].tokens.empty()) fail("hy4 run: prompt file '{}' produced 0 tokens", pfile);
    prompt_ids = seqs[0].tokens;
  } else {
    const std::string prompt = opt_get(opt, "prompt", "Write a binary search function in Python.");
    if (raw_prompt) {
      prompt_ids = tok.encode(prompt, /*parse_special=*/true);
    } else {
      std::string formatted = "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>" + prompt +
                              "<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>";
      if (no_think) {
        formatted += "<think:opensource></think:opensource>";
      }
      prompt_ids = tok.encode(formatted, /*parse_special=*/true);
    }
  }

  spec::SamplerConfig scfg;
  scfg.temperature = temp;
  scfg.top_p = top_p;
  scfg.seed = seed;

  double best_tok_s = 0.0;
  std::vector<int32_t> best_gen;
  double best_etau = 1.0;

  for (int rep = 0; rep < reps; ++rep) {
    const int slot = backend->open();
    if (slot < 0) fail("hy4 run: failed to open slot");

    const auto tp0 = Clock::now();
    std::vector<serve::PrefillItem> pitems(1);
    pitems[0].slot = slot;
    pitems[0].tokens = prompt_ids;
    pitems[0].want_logits = true;
    backend->prefill(pitems);
    const double pf_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();

    spec::SamplerState st;
    const spec::Dist d0 = make_dist_fast(pitems[0].logits.data(), backend->info().n_vocab, scfg, st);
    int32_t cur_tok = scfg.greedy()
                          ? d0.argmax()
                          : sample_token_from_dist(d0, spec::uniform(seed, static_cast<int32_t>(prompt_ids.size()),
                                                                     0, 0, spec::Draw::Plain));
    std::vector<int32_t> gen = {cur_tok};
    int windows = 0;
    int total_drafted = 0;
    int total_accepted = 0;

    const auto td0 = Clock::now();
    while (static_cast<int>(gen.size()) < max_tokens) {
      if (std::find(eos.begin(), eos.end(), cur_tok) != eos.end()) break;
      std::vector<serve::DecodeItem> ditems(1);
      ditems[0].slot = slot;
      ditems[0].root = cur_tok;
      ditems[0].cfg = &scfg;
      ditems[0].st = &st;
      ditems[0].seed = seed;
      ditems[0].policy.max_nodes = draft_nodes;
      backend->decode(ditems);
      ++windows;
      total_drafted += ditems[0].drafted;
      total_accepted += std::max(0, static_cast<int>(ditems[0].out.size()) - 1);
      for (int32_t t : ditems[0].out) {
        gen.push_back(t);
        cur_tok = t;
        if (static_cast<int>(gen.size()) >= max_tokens ||
            std::find(eos.begin(), eos.end(), t) != eos.end()) {
          break;
        }
      }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
    const int n_gen = static_cast<int>(gen.size());
    const double tok_s = (dec_ms > 0.0 && n_gen > 1) ? ((n_gen - 1) * 1000.0 / dec_ms) : 0.0;
    const double etau = (windows > 0) ? (static_cast<double>(n_gen - 1) / windows) : 1.0;

    std::printf("[hy4-run] rep %d/%d: prompt=%zu tok (%.1f ms, %.1f tok/s) | gen=%d tok (%.1f ms, %.2f tok/s) | E[tau]=%.2f (acc %d/%d)\n",
                rep + 1, reps, prompt_ids.size(), pf_ms,
                pf_ms > 0.0 ? (prompt_ids.size() * 1000.0 / pf_ms) : 0.0,
                n_gen, dec_ms, tok_s, etau, total_accepted, total_drafted);

    if (tok_s >= best_tok_s) {
      best_tok_s = tok_s;
      best_gen = gen;
      best_etau = etau;
    }
    backend->close(slot);
  }

  uint64_t ids_fnv = 14695981039346656037ULL;
  for (int32_t id : best_gen) {
    ids_fnv ^= static_cast<uint64_t>(static_cast<uint32_t>(id));
    ids_fnv *= 1099511628211ULL;
  }
  std::printf("[hy4-run] BEST: %.2f tok/s | E[tau]=%.2f | T=%.2f | n=%zu | fnv64=%016llx | output:\n%s\n",
              best_tok_s, best_etau, temp, best_gen.size(),
              static_cast<unsigned long long>(ids_fnv), tok.decode(best_gen).c_str());
  return 0;
}

int run_cli_prefill(const gguf::ModelFiles& mf,
                    const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  Hy4EngineConfig cfg = parse_hy4_config(opt, nullptr, 1024);
  const int pf_len = opt_int(opt, "len", opt_int(opt, "prompt-len", opt_int(opt, "tokens", 4096)));
  const int reps = std::max(1, opt_int(opt, "reps", 3));
  cfg.max_context = std::max(cfg.max_context, pf_len + 64);
  cfg.enable_dfly = false;  // Pure prefill benchmark

  Hy4Engine eng;
  std::string err;
  if (!eng.load(mf, mb, cfg, &err)) {
    fail("hy4 prefill load failed: {}", err);
  }

  std::vector<int32_t> tokens(pf_len);
  for (int i = 0; i < pf_len; ++i) tokens[i] = 1000 + (i % 5000);

  double best_tok_s = 0.0;
  for (int rep = 0; rep < reps; ++rep) {
    const int slot = eng.open_slot();
    std::vector<float> logits;
    const auto t0 = Clock::now();
    if (!eng.forward(slot, tokens, &logits, /*all_row_logits=*/false, &err)) {
      fail("hy4 prefill forward failed: {}", err);
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const double tok_s = (ms > 0.0) ? (pf_len * 1000.0 / ms) : 0.0;
    int32_t next_tok = -1;
    if (!logits.empty()) {
      float best_v = logits[0];
      next_tok = 0;
      for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; next_tok = static_cast<int32_t>(i); }
      }
    }
    std::printf("[hy4-prefill] rep %d/%d: len=%d tok | %.1f ms | %.1f tok/s | next=%d\n", rep + 1, reps, pf_len, ms, tok_s, next_tok);
    best_tok_s = std::max(best_tok_s, tok_s);
    eng.close_slot(slot);
  }
  std::printf("[hy4-prefill] BEST (%d tok): %.1f tok/s\n", pf_len, best_tok_s);
  return 0;
}

int run_cli_kcheck(int device) {
  return kern::run_synthetic_kcheck(device);
}

}  // namespace vx::hy4
