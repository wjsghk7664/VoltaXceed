// Serving Backend (Mistral5GpuBackend) and CLI helpers (vx run / vx prefill / vx gpu-kcheck)
// for Mistral 5 / NemoChonk on Volta sm_70.
#include "mistral5/vtq_mod/mistral5_engine.h"
#include "mistral5/vtq_mod/mistral5_pp_plan.h"
#include "mistral5/mistral5_remote_aux.h"
#include "mistral5/mistral5_spec_plan.h"
#include "mistral5/mistral5_topk_sampler.h"
#include "mistral5/mistral5_wave6_helpers.h"
#include "platform/ram_probe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "core/kv_mode.h"
#include "core/parse_util.h"
#include "exec/sampling.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "lora/lora.h"
#include "model/qwen4exp.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "serve/backend.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/lang_guard.h"
#include "spec/philox.h"
#include "spec/sampler.h"
#include "spec/tree.h"
#include "tier/ple_budget.h"

namespace vx::mistral5::vtq_mod {

// Exposed in namespace vx::mistral5 (tested directly by vx-plan-fixture under VX_HAVE_CUDA).
Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label = nullptr,
                                     bool probe_devices = true,
                                     bool* out_kv_explicit = nullptr);
size_t required_context_for_generation(size_t prompt_len, int gen_tokens);
void validate_mistral5_run_context(size_t prompt_len, int max_context, int gen_tokens,
                                   bool has_stop_ids, bool is_bench);

namespace {

using Opt = std::map<std::string, std::string>;

std::string get_opt(const Opt& o, const std::string& k, const std::string& d = "") {
  const auto it = o.find(k);
  return it == o.end() ? d : it->second;
}

bool has_opt(const Opt& o, const std::string& k) { return o.count(k) > 0; }

bool flag_on(const Opt& o, const std::string& k) {
  const auto it = o.find(k);
  return it != o.end() && it->second != "0";
}

bool is_auto_kw(std::string_view raw) {
  std::string s(cli::trim_ascii(raw));
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s == "auto";
}

int choose_mistral5_vtq_auto_ctx(uint64_t avail_vram_b, uint64_t phys_vram_b, size_t n_devs, int slots, int ctx_train,
                                 KvRamPolicy kv_ram_policy = KvRamPolicy::Auto) {
  const uint64_t eff = (avail_vram_b > 0) ? avail_vram_b : phys_vram_b;
  int cap = 8192;
  if (eff == 0) {
    cap = 8192;
  } else if (eff < 7'000'000'000ULL) {
    cap = 4096;
  } else if (eff < 11'000'000'000ULL) {
    cap = 8192;
  } else if (eff < 19'000'000'000ULL) {
    cap = (slots <= 1) ? 16384 : 8192;
  } else if (eff < 36'000'000'000ULL) {
    cap = (slots <= 2 || n_devs >= 2) ? 16384 : 8192;
  } else {
    cap = (slots <= 4 || n_devs >= 2) ? 32768 : 16384;
  }
  if (kv_ram_policy != KvRamPolicy::ForceOff) {
    const uint64_t host_avail = platform::ram_probe().avail;
    if (kv_ram_policy == KvRamPolicy::ForceOn) {
      if (host_avail >= (96ULL << 30)) {
        cap = std::max(cap, (slots <= 2) ? 131072 : 65536);
      } else if (host_avail >= (32ULL << 30)) {
        cap = std::max(cap, (slots <= 2) ? 65536 : 32768);
      } else if (host_avail >= (16ULL << 30)) {
        cap = std::max(cap, (slots <= 2) ? 32768 : 16384);
      }
    } else if (eff >= 11'000'000'000ULL && host_avail >= (48ULL << 30)) {
      cap = std::max(cap, (slots <= 2) ? 32768 : 16384);
    }
  }
  if (ctx_train > 0) cap = std::min(cap, ctx_train);
  return std::max(512, cap);
}

std::vector<std::string> split_str(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(c, p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}

std::vector<int> parse_device_list(const Opt& o, bool probe_devices) {
  std::string raw;
  if (has_opt(o, "stages")) raw = get_opt(o, "stages");
  else if (has_opt(o, "devices")) raw = get_opt(o, "devices");
  else if (has_opt(o, "cards")) raw = get_opt(o, "cards");
  else if (has_opt(o, "device")) raw = get_opt(o, "device");

  if (raw.empty() || raw == "auto") {
    if (!probe_devices) return {0};
    probe::Result pr;
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    probe::probe_gpus(pr, po);
    std::vector<int> usable;
    for (const auto& g : pr.gpus) {
      if (g.error.empty()) usable.push_back(g.index);
    }
    if (usable.empty()) return {0};
    if (raw == "auto") {
      // Auto-select all visible GPUs (capped at 8) for TP+EP
      if (usable.size() > 8) usable.resize(8);
      return usable;
    }
    return {usable[0]};
  }

  std::vector<int> out;
  for (const auto& tok : split_str(raw, ',')) {
    const std::string dev_tok = plan::split_stage_token(tok).dev_tok;
    const int d = cli::parse_strict_int(dev_tok, "--device/--stages");
    if (d < 0) fail("mistral5: invalid device index {}", d);
    out.push_back(d);
  }
  if (out.empty()) out.push_back(0);
  return out;
}

Mistral5Config config_from_opts(const Opt& o, int default_slots, int default_ctx, int default_draft_depth,
                                std::string* resolved_mode_label = nullptr,
                                bool* out_kv_explicit = nullptr) {
  return parse_mistral5_config(o, default_slots, default_ctx, default_draft_depth, resolved_mode_label, true,
                               out_kv_explicit);
}

bool is_unconstrained_greedy(const spec::SamplerConfig& cfg) {
  if (!cfg.greedy()) return false;
  if (cfg.grammar != nullptr) return false;
  if (!cfg.logit_bias.empty()) return false;
  if (cfg.dry_multiplier > 0.0f) return false;
  if (cfg.penalty_last_n != 0 &&
      (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f)) {
    return false;
  }
  return true;
}

bool strict_grammar_mode(const spec::SamplerConfig& cfg) {
  static const bool strict_env = [] {
    const char* s = std::getenv("VX_STRICT_GRAMMAR_MASK");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return strict_env || cfg.strict_grammar_on_premasked;
}

bool can_use_gpu_shaped(const spec::SamplerConfig& cfg, bool use_relax, bool need_q_conf,
                        bool gpu_topk_enabled, bool allow_top0_zsum, bool allow_lazy_tail, int& out_topk) {
  out_topk = 0;
  if (!gpu_topk_enabled || need_q_conf) return false;
  if (!std::isfinite(cfg.temperature)) return false;
  if (cfg.dry_multiplier > 0.0f || !cfg.logit_bias.empty() || cfg.top_nsigma > 0.0f || cfg.xtc_probability > 0.0f) {
    return false;
  }
  if (cfg.grammar != nullptr && !strict_grammar_mode(cfg)) return false;
  const bool pen = cfg.penalty_last_n != 0 &&
                   (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
  if (pen && (cfg.penalty_last_n < 0 || cfg.penalty_last_n > 64)) return false;
  if (cfg.greedy()) {
    out_topk = use_relax ? 20 : 0;
    return true;
  }
  if (!std::isfinite(cfg.top_p) || cfg.top_p < 0.0f || cfg.top_p > 1.0f) return false;
  if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.0f || cfg.min_p > 1.0f) return false;
  if (cfg.top_k > 0 && cfg.top_k <= 112) {
    out_topk = std::min(128, cfg.top_k + 16);
    return true;
  }
  if (cfg.top_k <= 0 && allow_top0_zsum && (cfg.top_p < 1.0f || cfg.min_p > 0.0f || allow_lazy_tail)) {
    out_topk = 128;
    return true;
  }
  return false;
}

void build_logit_shape_row(const spec::SamplerConfig& cfg, const spec::SamplerState& st,
                           int n_vocab, LogitShapeRow& out,
                           const std::vector<uint32_t>* lg_allow_hard = nullptr) {
  out = {};
  if (!cfg.greedy() && cfg.top_k <= 0 && std::isfinite(cfg.temperature) && cfg.temperature > 0.0f) {
    out.temperature = cfg.temperature;
  }
  if (cfg.grammar != nullptr) {
    const size_t n_words = static_cast<size_t>((n_vocab + 31) >> 5);
    out.mask_words.assign(n_words, 0u);
    const int32_t m_sz = cfg.grammar->allowed_bits32(st.grammar_state, n_vocab, out.mask_words.data(), n_words);
    if (m_sz != n_vocab) {
      fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", m_sz, n_vocab);
    }
  }
  if (lg_allow_hard && !lg_allow_hard->empty()) {
    const size_t n_words = static_cast<size_t>((n_vocab + 31) >> 5);
    if (out.mask_words.empty()) {
      out.mask_words.assign(n_words, 0xffffffffu);
      const int rem = n_vocab & 31;
      if (rem != 0 && !out.mask_words.empty()) {
        out.mask_words.back() = (1u << rem) - 1u;
      }
    }
    const size_t lim = std::min(out.mask_words.size(), lg_allow_hard->size());
    for (size_t w = 0; w < lim; ++w) out.mask_words[w] &= (*lg_allow_hard)[w];
  }
  const bool pen = cfg.penalty_last_n > 0 && cfg.penalty_last_n <= 64 &&
                   (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
  if (pen) {
    const size_t L = st.size();
    const size_t W = std::min<size_t>(L, static_cast<size_t>(cfg.penalty_last_n));
    out.repeat_penalty = cfg.repeat_penalty;
    out.presence_penalty = cfg.presence_penalty;
    out.frequency_penalty = cfg.frequency_penalty;
    for (size_t i = L - W; i < L; ++i) {
      const int32_t t = st.at(i);
      if (t < 0 || t >= n_vocab) continue;
      bool found = false;
      for (size_t j = 0; j < out.pen_ids.size(); ++j) {
        if (out.pen_ids[j] == t) {
          ++out.pen_cnts[j];
          found = true;
          break;
        }
      }
      if (!found && out.pen_ids.size() < 64) {
        out.pen_ids.push_back(t);
        out.pen_cnts.push_back(1);
      }
    }
  }
}

// Bit-exact equivalent of spec::verify_relaxed using GPU Top-20 (val, id) pairs (zero full-vocab D2H!).
spec::AcceptResult verify_relaxed_from_topk(const spec::DraftTree& t, const std::vector<TopKRow>& rows, double R,
                                            const std::function<bool(int32_t)>& is_protected) {
  static const bool mtp3_ru = [] {
    const char* s = std::getenv("VX_MTP3_RUNNER_UP");
    return s && *s && std::atoi(s) != 0;
  }();
  spec::AcceptResult res;
  int32_t v = 0;
  for (;;) {
    const spec::DraftNode& nv = t.nodes[static_cast<size_t>(v)];
    const TopKRow& row = rows[static_cast<size_t>(v)];
    if (row.ids.empty()) fail_request(-1, "verify_relaxed: all logits are masked or non-finite");
    const int32_t am = row.ids[0];
    const float zmax = row.vals[0];
    auto passes = [&](int32_t tk) -> bool {
      if (is_protected(am) || is_protected(tk)) return false;
      if (!(R > 0.0) || !std::isfinite(zmax)) return false;
      const int lim = std::min<int>(20, static_cast<int>(row.ids.size()));
      for (int above = 0; above < lim; ++above) {
        if (row.ids[static_cast<size_t>(above)] == tk) {
          const float zt = row.vals[static_cast<size_t>(above)];
          if (!std::isfinite(zt)) return false;
          const double rel = std::exp(static_cast<double>(zt) - static_cast<double>(zmax));
          const double r_min = mtp3_ru ? 0.65 * R : R;
          return (rel >= R && above < 20) || (mtp3_ru && above == 1 && rel >= r_min);
        }
      }
      return false;
    };
    int32_t accepted = -1;
    for (int32_t c : nv.order) {
      if (!t.nodes[static_cast<size_t>(c)].pruned && t.nodes[static_cast<size_t>(c)].token == am) {
        accepted = c;
        break;
      }
    }
    if (accepted < 0) {
      for (int32_t c : nv.order) {
        if (!t.nodes[static_cast<size_t>(c)].pruned && passes(t.nodes[static_cast<size_t>(c)].token)) {
          accepted = c;
          ++res.rejections;
          break;
        }
      }
    }
    if (accepted >= 0) {
      res.path.push_back(accepted);
      res.tokens.push_back(t.nodes[static_cast<size_t>(accepted)].token);
      v = accepted;
      continue;
    }
    res.tokens.push_back(am);
    return res;
  }
}

std::vector<int32_t> read_token_file(const std::string& path) {
  std::ifstream f(platform::utf8_path(path));
  if (!f) fail("mistral5: cannot read prompt file '{}'", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  std::string cur;
  auto flush = [&]() {
    if (cur.empty()) return;
    ids.push_back(static_cast<int32_t>(std::stoll(cur)));
    cur.clear();
  };
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || ch == '-') cur.push_back(ch);
    else flush();
  }
  flush();
  return ids;
}

struct KlMetric {
  double kl = 0.0;
  size_t am = 0, ar = 0;
  double lse_ref = 0.0, lse = 0.0;
};

KlMetric compute_kl(const float* ref, const float* lg, size_t V) {
  if (V == 0) return {};
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j) {
      if (v[j] > m) { m = v[j]; am = j; }
    }
    double s = 0.0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  KlMetric k;
  k.lse_ref = lse(ref, k.ar);
  k.lse = lse(lg, k.am);
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - k.lse_ref;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - k.lse));
  }
  return k;
}

inline double now_sec() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// Ultra-fast (< 2 us) lossless trailing n-gram suffix lookup over prompt+generated history.
// Matches longest trailing k-gram in [min_k, max_k] (longest k first, then most recent match)
// ending with `tail` appended to `hist`, returning up to `max_ext` verified continuation tokens.
int find_ngram_suffix_ext(const int32_t* hist, int hist_len,
                          const int32_t* extra_hist, int extra_len,
                          const int32_t* tail, int tail_len,
                          int32_t eos_tok, int min_k, int max_k, int max_ext,
                          std::vector<int32_t>& out_ext) {
  out_ext.clear();
  if (!tail || tail_len <= 0 || max_ext <= 0) return 0;
  const int total_h = (hist && hist_len > 0 ? hist_len : 0) + (extra_hist && extra_len > 0 ? extra_len : 0);
  if (total_h < min_k) return 0;
  constexpr int kMaxScanH = 4096;
  int32_t buf[kMaxScanH + 32];
  int keep_h = 0;
  if (total_h <= kMaxScanH) {
    if (hist && hist_len > 0) {
      std::memcpy(buf, hist, static_cast<size_t>(hist_len) * sizeof(int32_t));
      keep_h += hist_len;
    }
    if (extra_hist && extra_len > 0) {
      std::memcpy(buf + keep_h, extra_hist, static_cast<size_t>(extra_len) * sizeof(int32_t));
      keep_h += extra_len;
    }
  } else {
    const int skip = total_h - kMaxScanH;
    const int h0 = (hist && hist_len > 0) ? hist_len : 0;
    if (skip < h0) {
      const int take0 = h0 - skip;
      std::memcpy(buf, hist + skip, static_cast<size_t>(take0) * sizeof(int32_t));
      keep_h += take0;
      if (extra_hist && extra_len > 0) {
        std::memcpy(buf + keep_h, extra_hist, static_cast<size_t>(extra_len) * sizeof(int32_t));
        keep_h += extra_len;
      }
    } else if (extra_hist && extra_len > 0) {
      const int skip1 = skip - h0;
      const int take1 = extra_len - skip1;
      if (take1 > 0) {
        std::memcpy(buf, extra_hist + skip1, static_cast<size_t>(take1) * sizeof(int32_t));
        keep_h += take1;
      }
    }
  }
  const int t_use = std::min(tail_len, 32);
  if (keep_h < min_k || t_use <= 0) return 0;
  std::memcpy(buf + keep_h, tail, static_cast<size_t>(t_use) * sizeof(int32_t));
  const int L = keep_h + t_use;
  const int k_hi = std::min({max_k, keep_h, L - 1});
  for (int k = k_hi; k >= min_k; --k) {
    const int32_t* pat = buf + (L - k);
    const int32_t p0 = pat[0];
    const int32_t p_last = pat[k - 1];
    const int j_max = keep_h - k - 1;
    for (int j = j_max; j >= 0; --j) {
      if (buf[j] == p0 && buf[j + k - 1] == p_last &&
          std::memcmp(buf + j, pat, static_cast<size_t>(k) * sizeof(int32_t)) == 0) {
        const int avail = std::min(max_ext, keep_h - (j + k));
        out_ext.reserve(static_cast<size_t>(avail));
        for (int m = 0; m < avail; ++m) {
          const int32_t tok = buf[j + k + m];
          if (tok < 0 || (eos_tok >= 0 && tok == eos_tok)) break;
          out_ext.push_back(tok);
        }
        return static_cast<int>(out_ext.size());
      }
    }
  }
  return 0;
}

// ---- Serving Backend wrapping Mistral5Engine ----

inline bool m5_mtp_adapt_enabled() {
  static const bool enabled = [] {
    const char* s = std::getenv("VX_M5_MTP_ADAPT");
    return s && *s && std::atoi(s) != 0;
  }();
  return enabled;
}

inline bool m5_is_sticky_cuda_fault(cudaError_t ce) {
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

[[noreturn]] inline void rethrow_m5_classified_error(int slot, const char* op, const std::exception& e) {
  const cudaError_t ce = cudaPeekAtLastError();
  if (m5_is_sticky_cuda_fault(ce)) {
    fail_device(-1, "mistral5 {} fatal CUDA fault ({}): {}", op, cudaGetErrorString(ce), e.what());
  }
  (void)cudaGetLastError();
  const std::string msg = e.what();
  const bool is_oom = (ce == cudaErrorMemoryAllocation) ||
                      (msg.find("out of memory") != std::string::npos) ||
                      (msg.find("cudaMalloc") != std::string::npos);
  if (is_oom) {
    fail_resource(slot, "mistral5 {} out of memory: {}", op, msg);
  }
  throw RequestError(slot, std::format("mistral5 {} failed: {}", op, msg), 500);
}

class Mistral5GpuBackend final : public serve::Backend {
 public:
  Mistral5GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes)
      : mf_(&mf) {
    std::string mode_label = "default";
    const int dflt_m5_draft = m5_mtp_adapt_enabled() ? 15 : (mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3);
    const std::vector<int> probed_devs = parse_device_list(o, true);
    uint64_t min_eff_vram = 0;
    uint64_t min_phys_vram = 0;
    int min_cc_major = 7;
    int min_cc_minor = 0;
    bool have_cc = false;
    {
      probe::Result pr;
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
      for (int d : probed_devs) {
        for (const auto& g : pr.gpus) {
          if (g.index == d && g.error.empty() && g.vram_total > 0) {
            const uint64_t ev =
                plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, g.index);
            min_eff_vram = (min_eff_vram == 0) ? ev : std::min(min_eff_vram, ev);
            min_phys_vram = (min_phys_vram == 0) ? g.vram_total : std::min(min_phys_vram, g.vram_total);
            if (!have_cc || g.cc_major < min_cc_major ||
                (g.cc_major == min_cc_major && g.cc_minor < min_cc_minor)) {
              min_cc_major = g.cc_major;
              min_cc_minor = g.cc_minor;
              have_cc = true;
            }
          }
        }
      }
    }
    int default_slots = 4;
    if (!has_opt(o, "slots") && !has_opt(o, "max-requests") && min_eff_vram > 0 && probed_devs.size() < 4) {
      if (min_eff_vram < 12'500'000'000ULL) {
        default_slots = 1;
      } else if (min_eff_vram < 18'500'000'000ULL) {
        default_slots = 2;
      }
    }
    const bool has_num_ctx =
        (has_opt(o, "ctx") && !is_auto_kw(get_opt(o, "ctx"))) ||
        (has_opt(o, "max-context") && !is_auto_kw(get_opt(o, "max-context")));
    const bool ctx_is_auto =
        !has_num_ctx &&
        (flag_on(o, "ctx-auto") ||
         (has_opt(o, "ctx") && is_auto_kw(get_opt(o, "ctx"))) ||
         (has_opt(o, "max-context") && is_auto_kw(get_opt(o, "max-context"))));
    int default_ctx = 8192;
    Opt eff_o = o;
    const KvRamPolicy pre_kv_ram = plan::resolve_cli_kv_ram(o);
    if (ctx_is_auto) {
      int eff_slots = default_slots;
      if (has_opt(o, "max-requests")) eff_slots = cli::parse_strict_int(get_opt(o, "max-requests"), "--max-requests");
      else if (has_opt(o, "slots")) eff_slots = cli::parse_strict_int(get_opt(o, "slots"), "--slots");
      default_ctx = choose_mistral5_vtq_auto_ctx(min_eff_vram, min_phys_vram, std::max<size_t>(1, probed_devs.size()),
                                                 eff_slots, mb.hp.ctx_train, pre_kv_ram);
      eff_o.erase("ctx-auto");
      if (has_opt(eff_o, "ctx") && is_auto_kw(get_opt(eff_o, "ctx"))) eff_o.erase("ctx");
      if (has_opt(eff_o, "max-context") && is_auto_kw(get_opt(eff_o, "max-context"))) eff_o.erase("max-context");
      notes += std::format("mistral5: --ctx auto selected max_context={} (usable_vram={:.2f} GB/GPU, slots={}, devs={})\n",
                           default_ctx, static_cast<double>(min_eff_vram) / 1e9, eff_slots, probed_devs.size());
      std::fprintf(stderr,
                   "[vx serve mistral5] --ctx auto selected max_context=%d (usable_vram=%.2f GB/GPU, slots=%d, devs=%zu)\n",
                   default_ctx, static_cast<double>(min_eff_vram) / 1e9, eff_slots, probed_devs.size());
    }
    bool kv_explicit = false;
    cfg_ = config_from_opts(eff_o, default_slots, default_ctx, dflt_m5_draft, &mode_label, &kv_explicit);
    const kern::Selection m5_sel = serve::build_serve_selection(o);
    if (!kv_explicit && !cfg_.exact_mode && !cfg_.reproducible && cfg_.kv_mode == KvMode::F16 && min_eff_vram > 0) {
      const uint64_t host_avail = platform::ram_probe().avail;
      const bool ram_kv_force = (cfg_.kv_ram_policy == KvRamPolicy::ForceOn) && (host_avail >= (4ULL << 30));
      plan::ModelVramPlanOptions vopts{};
      vopts.avail_vram_bytes = min_eff_vram;
      vopts.n_stages = std::max<size_t>(1, cfg_.devices.size());
      vopts.min_stage_share = 1.0 / static_cast<double>(vopts.n_stages);
      vopts.tp_ep = (cfg_.devices.size() > 1);
      vopts.slots = cfg_.max_requests;
      vopts.ctx = ram_kv_force ? std::min(cfg_.max_context, 4096) : cfg_.max_context;
      vopts.prefill_allowed = false;
      vopts.cc_major = min_cc_major;
      vopts.cc_minor = min_cc_minor;
      vopts.explicit_kv_mode = cfg_.kv_mode;
      vopts.kv_explicit = false;
      vopts.allow_dflash2 = false;
      const plan::ModelVramPlanResult vp = plan::evaluate_model_vram_plan(mf, mb, m5_sel, vopts);
      if (vp.active && (vp.plan.kv_mode == KvMode::Int8 || vp.plan.kv_mode == KvMode::K16V8)) {
        if (!ram_kv_force || min_eff_vram < (6ULL << 30)) {
          cfg_.kv_mode = vp.plan.kv_mode;
          notes += std::format("mistral5: auto-selected --kv {} to fit VRAM budget (ctx={}, slots={})\n",
                               kv_mode_name(cfg_.kv_mode), cfg_.max_context, cfg_.max_requests);
        }
      }
    }
    eng_ = std::make_unique<Mistral5Engine>(mf, mb, cfg_);
    const EngineInfo& ei = eng_->info();

    info_.name = std::format("mistral5 Volta sm_70 ({} GPU{})", ei.world_size, ei.world_size > 1 ? "s TP+EP" : "");
    info_.n_vocab = ei.n_vocab;
    info_.max_slots = ei.max_requests;
    info_.max_context = ei.max_context;
    info_.max_rows = ei.max_rows;
    info_.prefill_rows = ei.prefill_chunk > 0 ? ei.prefill_chunk : cfg_.prefill_chunk;
    gpu_topk_enabled_ = get_opt(o, "dsampler", "1") != "0";
    info_.device_sampler = gpu_topk_enabled_;
    info_.drafter = ei.has_mtp || ei.has_dflash2;
    info_.drafter_path = ei.drafter_path;
    const int base_draft_nodes = ei.has_dflash2
                                     ? std::min(15, std::max(1, ei.dflash2_block - 1))
                                     : (ei.has_mtp ? std::max(ei.mtp_depth, ei.mtp_max_adaptive_depth) : 0);
    info_.auto_draft_nodes = (cfg_.draft_depth_explicit && cfg_.draft_depth >= 0)
                                 ? std::min(base_draft_nodes, cfg_.draft_depth)
                                 : base_draft_nodes;
    info_.auto_draft_conf = 0.0f;
    info_.snapshots = m5_backend_snapshots_allowed(ei.has_dflash2_tap_dump) && !ei.has_remote_pp;
    info_.radix_cache = info_.snapshots;
    info_.radix_prefixes_in_ram = true;
    // info_.embeddings = true;
    info_.n_embd = mb.hp.n_embd;
    info_.logprobs = true;
    info_.snapshot_bytes = ei.snapshot_bytes;
    info_.kv_bytes_per_token = ei.kv_bytes_per_token;
    info_.kv_mode = ei.kv_mode;
    info_.mode = mode_label;
    info_.offloading = ei.offloading;
    info_.tp_ep = ei.tp_ep;
    info_.expert_residency = ei.expert_residency;
    if (ei.kv_mode == KvMode::F16) info_.lossy.push_back("kv_fp16");
    else if (ei.kv_mode == KvMode::Int8) info_.lossy.push_back("kv_int8");
    else if (ei.kv_mode == KvMode::K16V8) info_.lossy.push_back("kv_k16v8");
    {
      float eff_rr = 0.0f, eff_rp = 0.0f;
      serve::resolve_serve_relax_defaults(o, m5_sel, eff_rr, eff_rp);
      if (eff_rr > 0.0f || eff_rp > 0.0f) info_.lossy.push_back("relax");
    }
    {
      std::lock_guard<std::mutex> llk(lora_mu_);
      lora_snapshot_ = eng_->lora_adapters();
    }

    // Populate EOS token ids (Mistral 5 Tekken: </s> = 2) and protected control/special token mask.
    protected_tokens_.assign(static_cast<size_t>(std::max<int>(0, info_.n_vocab)), 0);
    auto mark_protected = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < protected_tokens_.size()) {
        protected_tokens_[static_cast<size_t>(id)] = 1;
      }
    };
    const int32_t ctrl_limit = std::min<int32_t>(1000, info_.n_vocab);
    for (int32_t id = 0; id < ctrl_limit; ++id) mark_protected(id);
    serve::VocabData loaded_vd;
    bool have_vd = false;
    try {
      loaded_vd = serve::load_vocab_gguf(mf);
      have_vd = true;
      if (loaded_vd.bos >= 0) mark_protected(loaded_vd.bos);
      if (loaded_vd.eos >= 0) {
        info_.eos.push_back(loaded_vd.eos);
        mark_protected(loaded_vd.eos);
      }
      if (loaded_vd.pad >= 0) mark_protected(loaded_vd.pad);
      for (size_t i = 0; i < loaded_vd.types.size(); ++i) {
        if (loaded_vd.types[i] != serve::kTokNormal) mark_protected(static_cast<int32_t>(i));
      }
      for (size_t i = 0; i < loaded_vd.tokens.size(); ++i) {
        if (loaded_vd.tokens[i] == "</s>" || loaded_vd.tokens[i] == "<|endoftext|>") {
          const int32_t id = static_cast<int32_t>(i);
          if (std::find(info_.eos.begin(), info_.eos.end(), id) == info_.eos.end()) info_.eos.push_back(id);
          mark_protected(id);
        }
      }
    } catch (const std::exception&) {
    }
    if (info_.eos.empty()) info_.eos.push_back(2);
    for (int32_t id : info_.eos) mark_protected(id);

    // Language guard (--lang-guard / --lang-profile / --ban-mask) and Korean-conversation soft EN penalty
    // (--ko-en-penalty / VX_KO_EN_PENALTY), matching Qwen4 backend.
    {
      std::string lg_str = has_opt(o, "lang-guard") ? get_opt(o, "lang-guard") : "";
      if (lg_str.empty()) {
        if (const char* e = std::getenv("VX_LANG_GUARD"); e && *e) lg_str = e;
      }
      std::string lp_str = has_opt(o, "lang-profile") ? get_opt(o, "lang-profile") : "";
      if (lp_str.empty()) {
        if (const char* e = std::getenv("VX_LANG_PROFILE"); e && *e) lp_str = e;
      }
      spec::LangGuardProfile lg_profile = spec::LangGuardProfile::KoEn;
      spec::parse_lang_guard_spec(lg_str, lp_str, lg_mode_, lg_profile);

      std::string ko_en_str = has_opt(o, "ko-en-penalty") ? get_opt(o, "ko-en-penalty") : "";
      if (ko_en_str.empty()) {
        if (const char* e = std::getenv("VX_KO_EN_PENALTY"); e && *e) ko_en_str = e;
      }
      ko_en_cfg_ = spec::parse_ko_en_penalty_opt(ko_en_str, /*auto_default_on=*/false);

      std::string bm_path = has_opt(o, "ban-mask") ? get_opt(o, "ban-mask") : "";
      if (bm_path.empty()) {
        if (const char* e = std::getenv("VX_BAN_MASK"); e && *e) bm_path = e;
      }
      auto resize_mask_vocab = [](spec::LangGuardMask& m, int32_t target_v) {
        if (m.vocab == target_v) return;
        const size_t words = static_cast<size_t>((target_v + 31) / 32);
        m.vocab = target_v;
        if (!m.ban_bits.empty()) m.ban_bits.resize(words, 0u);
        if (!m.trigger_ban_bits.empty()) m.trigger_ban_bits.resize(words, 0u);
        if (!m.control_bits.empty()) m.control_bits.resize(words, 0u);
        if (!m.role_bits.empty()) m.role_bits.resize(words, 0u);
        if (!m.hangul_bits.empty()) m.hangul_bits.resize(words, 0u);
        if (!m.en_soft_bits.empty()) m.en_soft_bits.resize(words, 0u);
      };
      if (lg_mode_ != spec::LangGuardMode::Off) {
        if (!bm_path.empty()) {
          lg_mask_ = spec::load_lang_guard_mask_file(platform::utf8_path(bm_path), info_.n_vocab);
          if (have_vd) {
            spec::LangGuardMask aux =
                spec::build_lang_guard_mask_from_tokens(loaded_vd.tokens, loaded_vd.types, -1, lg_profile);
            resize_mask_vocab(aux, info_.n_vocab);
            lg_mask_.en_soft_bits = std::move(aux.en_soft_bits);
            lg_mask_.n_en_soft = aux.n_en_soft;
            lg_mask_.control_bits = std::move(aux.control_bits);
            lg_mask_.role_bits = std::move(aux.role_bits);
            lg_mask_.hangul_bits = std::move(aux.hangul_bits);
            lg_mask_.n_hangul = aux.n_hangul;
            lg_mask_.tok_utf8_pool = std::move(aux.tok_utf8_pool);
            lg_mask_.tok_utf8_off = std::move(aux.tok_utf8_off);
          }
        } else if (have_vd) {
          lg_mask_ = spec::build_lang_guard_mask_from_tokens(loaded_vd.tokens, loaded_vd.types, -1, lg_profile);
          resize_mask_vocab(lg_mask_, info_.n_vocab);
        } else {
          fail("mistral5: --lang-guard requires GGUF vocab metadata or --ban-mask FILE");
        }
        std::fprintf(stderr, "[vx serve mistral5] lang-guard=%s profile=%s active (%d/%d banned tokens, source=%s)\n",
                     spec::lang_guard_mode_name(lg_mode_), spec::lang_guard_profile_name(lg_profile),
                     lg_mask_.n_banned, lg_mask_.vocab, bm_path.empty() ? "gguf" : bm_path.c_str());
      } else if (have_vd) {
        lg_mask_ = spec::build_lang_guard_mask_from_tokens(loaded_vd.tokens, loaded_vd.types, -1,
                                                           spec::LangGuardProfile::KoEn);
        resize_mask_vocab(lg_mask_, info_.n_vocab);
      } else {
        ko_en_cfg_ = spec::KoEnPenaltyConfig{};
      }
      if (!lg_mask_.ban_bits.empty()) {
        const size_t n_words = static_cast<size_t>((info_.n_vocab + 31) / 32);
        lg_allow_hard_bits_.assign(n_words, 0xffffffffu);
        const size_t lim = std::min(n_words, lg_mask_.ban_bits.size());
        for (size_t w = 0; w < lim; ++w) lg_allow_hard_bits_[w] = ~lg_mask_.ban_bits[w];
      }
    }

    notes += ei.load_report;
    cached_ei_ = ei;
    sync_cached_stats_locked();
  }

  const serve::BackendInfo& info() const override { return info_; }

  int open() override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->open_slot();
  }

  void close(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    slot_ema_tau_.erase(slot);
    slot_adapt_mtp_.erase(slot);
    slot_lg_code_.erase(slot);
    eng_->close_slot(slot);
  }

  bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                    bool has_grammar, std::vector<float>& logits,
                                    bool has_tools = false,
                                    float ko_en_penalty_override = -1.f,
                                    bool ko_en_penalty_force = false) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= info_.max_slots) {
      return false;
    }
    bool hard_on = false;
    if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
      hard_on = true;
    } else if (lg_mode_ == spec::LangGuardMode::Auto && !lg_mask_.empty() && !has_grammar) {
      hard_on = spec::should_enable_lang_guard(lg_mode_, lg_mask_, prompt);
    }
    float soft_pen = 0.0f;
    if (!has_grammar && !has_tools && lg_mask_.has_en_soft()) {
      const bool req_disabled = (ko_en_penalty_override == 0.0f);
      const float eff_pen = (ko_en_penalty_override > 0.0f)
                                ? ko_en_penalty_override
                                : (ko_en_cfg_.enabled ? ko_en_cfg_.penalty : 0.0f);
      if (!req_disabled && eff_pen > 0.0f) {
        if (ko_en_cfg_.force || ko_en_penalty_force ||
            spec::should_enable_ko_en_soft_penalty(lg_mask_, prompt, has_grammar, has_tools)) {
          soft_pen = eff_pen;
        }
      }
    }
    const int32_t code = spec::encode_lang_guard_slot(hard_on, soft_pen);
    slot_lg_code_[slot] = code;
    if (code != 0 && !logits.empty()) {
      spec::apply_lang_guard_logits(logits, lg_mask_, code);
    }
    return lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty();
  }

  int position(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->position(slot);
  }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    for (auto& it : items) {
      if (it.tokens.empty()) continue;
      try {
        eng_->prefill(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr,
                      nullptr, false, nullptr);
      } catch (const DeviceFaultError&) {
        throw;
      } catch (const ResourceExhaustedError& re) {
        if (re.slot < 0) fail_resource(it.slot, "{}", re.what());
        throw;
      } catch (const RequestError& re) {
        if (re.slot < 0) throw RequestError(it.slot, re.what(), re.http_status);
        throw;
      } catch (const std::bad_alloc& ba) {
        fail_resource(it.slot, "mistral5 prefill out of host memory: {}", ba.what());
      } catch (const std::runtime_error& e) {
        rethrow_m5_classified_error(it.slot, "prefill", e);
      }
      slot_ema_tau_[it.slot] = 3.0f;
      slot_adapt_mtp_[it.slot] = M5AdaptiveMtpState{};
      st_.prefill_tokens += it.tokens.size();
    }
    st_.prefill_ms += (now_sec() - t0) * 1e3;
    sync_cached_stats_locked();
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (items.empty()) return;
    const double t0 = now_sec();

    // Partition items into speculative (MTP eligible & policy allows) vs plain 1-token decode
    std::vector<size_t> spec_idx;
    std::vector<size_t> plain_idx;
    for (size_t i = 0; i < items.size(); ++i) {
      auto& it = items[i];
      it.out.clear();
      it.logprobs.clear();
      it.drafted = 0;
      it.relaxed = 0;
      it.flags = 0;
      it.error_status = 0;
      it.error_msg.clear();

      if (it.slot < 0 || it.slot >= info_.max_slots) {
        it.error_status = 400;
        it.error_msg = std::format("mistral5: invalid slot {} in decode", it.slot);
        continue;
      }
      if (it.root < 0 || it.root >= info_.n_vocab) {
        it.error_status = 400;
        it.error_msg = std::format("mistral5: token id {} out of range [0, {})", it.root, info_.n_vocab);
        continue;
      }
      int cur_pos = 0;
      try {
        cur_pos = eng_->position(it.slot);
      } catch (const std::exception& e) {
        it.error_status = 400;
        it.error_msg = e.what();
        continue;
      }
      const int rem_ctx = info_.max_context - cur_pos;
      if (rem_ctx <= 0) {
        it.error_status = 400;
        it.error_msg = "mistral5: context full";
        continue;
      }
      const int want_d = spec::clamp_draft_cap(
          std::min({it.policy.max_nodes, it.policy.max_depth, info_.auto_draft_nodes, std::max(0, rem_ctx - 1)}),
          it.policy);
      if (want_d > 0 && rem_ctx >= 2 && eng_->can_draft(it.slot)) {
        spec_idx.push_back(i);
      } else {
        plain_idx.push_back(i);
      }
    }

    auto check_eos_flags = [&](const serve::DecodeItem& it, const std::vector<int32_t>& toks) -> uint32_t {
      for (int32_t tok : toks) {
        if (std::find(info_.eos.begin(), info_.eos.end(), tok) != info_.eos.end()) return exec::kVerifyEos;
        if (it.stop_tokens &&
            std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tok) != it.stop_tokens->end()) {
          return exec::kVerifyEos;
        }
      }
      return 0u;
    };

    auto commit_sampler_state = [&](spec::SamplerState* st, const spec::SamplerConfig& cfg,
                                    int32_t root, const std::vector<int32_t>& accepted_drafts) {
      if (!st) return;
      spec::SamplerState s = spec::advance(*st, cfg, root);
      for (int32_t tok : accepted_drafts) s = spec::advance(s, cfg, tok);
      if (s.base.use_count() > 2 || s.base->size() != s.nbase) {
        s.base = std::make_shared<std::vector<int32_t>>(s.base->begin(),
                                                        s.base->begin() + static_cast<std::ptrdiff_t>(s.nbase));
      }
      s.base->insert(s.base->end(), s.tail.begin(), s.tail.end());
      s.nbase = s.base->size();
      s.tail.clear();
      *st = std::move(s);
    };

    const bool allow_lazy_tail = !cfg_.reproducible && !cfg_.exact_mode;
    auto fetch_fallback_masked_row = [&](int row_idx, const spec::SamplerConfig& cfg,
                                         const spec::SamplerState& cur_st, int32_t lg_code,
                                         bool had_gpu_penalties, std::vector<float>& out_z) {
      if (!eng_->fetch_last_lm_logits_row(row_idx, out_z)) {
        fail_request(-1, "mistral5: fallback logits row {} unavailable", row_idx);
      }
      if (lg_code != 0) {
        spec::apply_lang_guard_logits(out_z, lg_mask_, lg_code);
      }
      spec::SamplerConfig mask_cfg = cfg;
      if (had_gpu_penalties) mask_cfg.penalty_last_n = 0;  // penalties already applied in-place on GPU d_logits
      spec::apply_mask_and_penalties(out_z, mask_cfg, cur_st);
    };

    // 1. Plain batched decode items (with per-item error isolation so a single bad request never kills siblings)
    auto run_plain_batch = [&](std::vector<size_t> active_plain) {
      while (!active_plain.empty()) {
        std::vector<StepRowIn> rows;
        rows.reserve(active_plain.size());
        std::vector<uint8_t> fast_greedy(active_plain.size(), 0);
        std::vector<uint8_t> gpu_shaped(active_plain.size(), 0);
        std::vector<int> row_topk(active_plain.size(), 0);
        std::vector<int32_t> row_lg_code(active_plain.size(), 0);
        const bool allow_top0_zsum_plain = (active_plain.size() <= 16);
        bool any_plain_logits = false;
        for (size_t k = 0; k < active_plain.size(); ++k) {
          const auto& it = items[active_plain[k]];
          const spec::SamplerConfig dflt{};
          const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
          const int32_t lg_code = effective_slot_lg_code(it.slot, cfg);
          row_lg_code[k] = lg_code;
          const bool hard_lg = (lg_code != 0) && spec::decode_lang_guard_hard(lg_code) && !lg_allow_hard_bits_.empty();
          const bool soft_lg = (lg_code != 0) && (spec::decode_lang_guard_en_soft(lg_code) > 0.0f);
          const bool want_lp = (it.want_top_logprobs >= 0);
          const bool fg = !want_lp && (lg_code == 0) && is_unconstrained_greedy(cfg);
          fast_greedy[k] = fg ? 1 : 0;
          StepRowIn row{};
          row.slot = it.slot;
          row.token = it.root;
          int tk = 0;
          if (fg) {
            row.want_logits = false;
          } else if (!want_lp && !soft_lg &&
                     can_use_gpu_shaped(cfg, false, false, gpu_topk_enabled_, allow_top0_zsum_plain,
                                        allow_lazy_tail, tk)) {
            try {
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
              build_logit_shape_row(cfg, cur_st, info_.n_vocab, row.shape, hard_lg ? &lg_allow_hard_bits_ : nullptr);
              gpu_shaped[k] = 1;
              row_topk[k] = tk;
              row.top_k = tk;
              row.want_logits = false;
            } catch (const std::exception&) {
              row.shape = {};
              row.want_logits = true;
              any_plain_logits = true;
            }
          } else {
            row.want_logits = true;
            any_plain_logits = true;
          }
          rows.push_back(std::move(row));
        }
        if (any_plain_logits) {
          for (size_t k = 0; k < active_plain.size(); ++k) {
            if (gpu_shaped[k]) {
              gpu_shaped[k] = 0;
              row_topk[k] = 0;
              rows[k].want_logits = true;
              rows[k].top_k = 0;
              rows[k].shape = {};
            }
          }
        }
        StepOut so;
        try {
          eng_->decode_batch(rows, so);
        } catch (const DeviceFaultError&) {
          throw;
        } catch (const ResourceExhaustedError& re) {
          if (re.slot >= 0) {
            auto it_bad = std::find_if(active_plain.begin(), active_plain.end(),
                                       [&](size_t idx) { return items[idx].slot == re.slot; });
            if (it_bad != active_plain.end()) {
              items[*it_bad].error_status = re.http_status > 0 ? re.http_status : 503;
              items[*it_bad].error_msg = re.what();
              active_plain.erase(it_bad);
              continue;
            }
          }
          for (size_t idx : active_plain) {
            items[idx].error_status = re.http_status > 0 ? re.http_status : 503;
            items[idx].error_msg = re.what();
          }
          return;
        } catch (const RequestError& re) {
          if (re.slot >= 0) {
            auto it_bad = std::find_if(active_plain.begin(), active_plain.end(),
                                       [&](size_t idx) { return items[idx].slot == re.slot; });
            if (it_bad != active_plain.end()) {
              items[*it_bad].error_status = re.http_status > 0 ? re.http_status : 400;
              items[*it_bad].error_msg = re.what();
              active_plain.erase(it_bad);
              continue;
            }
          }
          for (size_t idx : active_plain) {
            items[idx].error_status = re.http_status > 0 ? re.http_status : 400;
            items[idx].error_msg = re.what();
          }
          return;
        } catch (const std::bad_alloc& ba) {
          for (size_t idx : active_plain) {
            items[idx].error_status = 503;
            items[idx].error_msg = std::string("mistral5 decode out of host memory: ") + ba.what();
          }
          return;
        } catch (const std::runtime_error& e) {
          try {
            rethrow_m5_classified_error(-1, "decode_batch", e);
          } catch (const DeviceFaultError&) {
            throw;
          } catch (const ResourceExhaustedError& re) {
            for (size_t idx : active_plain) {
              items[idx].error_status = re.http_status > 0 ? re.http_status : 503;
              items[idx].error_msg = re.what();
            }
            return;
          } catch (const RequestError& re) {
            for (size_t idx : active_plain) {
              items[idx].error_status = re.http_status > 0 ? re.http_status : 500;
              items[idx].error_msg = re.what();
            }
            return;
          }
        }
        for (size_t k = 0; k < active_plain.size(); ++k) {
          auto& it = items[active_plain[k]];
          const spec::SamplerConfig dflt{};
          spec::SamplerConfig cfg = it.cfg ? *it.cfg : dflt;
          if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) cfg.strict_grammar_on_premasked = true;
          try {
            int32_t next_tok = -1;
            if (fast_greedy[k]) {
              next_tok = so.argmax[k];
            } else if (gpu_shaped[k]) {
              if (row_topk[k] == 0) {
                if (so.argmax[k] < 0) fail_request(-1, "sampler: every token is masked");
                next_tok = so.argmax[k];
              } else {
                spec::PhiloxDecider dec(it.seed);
                const int32_t pos_next = eng_->position(it.slot);
                spec::Dist dist;
                if (try_make_dist_from_topk_exact(so.topk[k], cfg, dist) == M5TopKDistStatus::Exact) {
                  const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                  next_tok = dist.tok[static_cast<size_t>(idx)];
                } else if (allow_lazy_tail && cfg.top_k <= 0 && cfg.top_p >= 1.0f && cfg.min_p <= 0.0f &&
                           make_lazy_tail_target_dist(so.topk[k], cfg, dist)) {
                  const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                  const int32_t picked = dist.tok[static_cast<size_t>(idx)];
                  if (picked >= 0) {
                    next_tok = picked;
                  } else {
                    const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
                    const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
                    std::vector<float> full_z;
                    fetch_fallback_masked_row(static_cast<int>(k), cfg, cur_st, row_lg_code[k],
                                              rows[k].shape.has_penalties(), full_z);
                    std::vector<int32_t> excl = so.topk[k].ids;
                    std::sort(excl.begin(), excl.end());
                    spec::Dist tail_d = make_conditional_tail_dist(full_z, excl, cfg);
                    if (tail_d.empty()) tail_d = spec::truncate_softmax(full_z, cfg);
                    const int32_t tix = dec.pick(tail_d, pos_next, 0, 1, spec::Draw::Plain);
                    next_tok = tail_d.tok[static_cast<size_t>(tix)];
                  }
                } else {
                  const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
                  const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
                  std::vector<float> full_z;
                  fetch_fallback_masked_row(static_cast<int>(k), cfg, cur_st, row_lg_code[k],
                                            rows[k].shape.has_penalties(), full_z);
                  dist = spec::truncate_softmax(full_z, cfg);
                  const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                  next_tok = dist.tok[static_cast<size_t>(idx)];
                }
              }
            } else {
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
              std::vector<float> z_work;
              const float* z_ptr = so.logits[k].data();
              if (row_lg_code[k] != 0) {
                z_work = so.logits[k];
                spec::apply_lang_guard_logits(z_work, lg_mask_, row_lg_code[k]);
                z_ptr = z_work.data();
              }
              const spec::Dist dist = spec::make_dist(z_ptr, info_.n_vocab, cfg, cur_st);
              if (cfg.greedy()) {
                next_tok = dist.argmax();
              } else {
                spec::PhiloxDecider dec(it.seed);
                const int32_t pos_next = eng_->position(it.slot);
                const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                next_tok = dist.tok[static_cast<size_t>(idx)];
              }
              if (it.want_top_logprobs >= 0) {
                std::vector<float> z_lp = (row_lg_code[k] != 0) ? z_work : so.logits[k];
                spec::apply_mask_and_penalties(z_lp, cfg, cur_st);
                it.logprobs.push_back(
                    serve::compute_token_logprob(z_lp.data(), z_lp.size(), next_tok, it.want_top_logprobs));
              }
            }
            commit_sampler_state(it.st, cfg, it.root, {});
            it.out.push_back(next_tok);
            it.flags = check_eos_flags(it, it.out);
          } catch (const RequestError& re) {
            it.error_status = re.http_status;
            it.error_msg = re.what();
          } catch (const std::exception& e) {
            it.error_status = 400;
            it.error_msg = e.what();
          }
        }
        st_.decode_rows += active_plain.size();
        return;
      }
    };
    if (!plain_idx.empty()) {
      run_plain_batch(plain_idx);
    }

    // 2. Speculative MTP chain items (processed in waves respecting BOTH max_verify_chains AND max_verify_rows!)
    if (!spec_idx.empty()) {
      static const bool grammar_jump_on = [] {
        const char* s = std::getenv("VX_GRAMMAR_JUMP");
        return !s || !*s || std::atoi(s) != 0;
      }();
      const int max_wave = std::max(1, eng_->max_verify_chains());
      const int max_wave_rows = std::max(max_wave, eng_->max_verify_rows());
      for (size_t w0 = 0; w0 < spec_idx.size(); ) {
        size_t wb = 0;
        int wave_rows = 0;
        while (w0 + wb < spec_idx.size() && static_cast<int>(wb) < max_wave) {
          const auto& it = items[spec_idx[w0 + wb]];
          const int rem_ctx_w = std::max(0, info_.max_context - eng_->position(it.slot) - 1);
          const int est_d = spec::clamp_draft_cap(
              std::min({it.policy.max_nodes, it.policy.max_depth, info_.auto_draft_nodes, rem_ctx_w}),
              it.policy);
          const int est_cl = 1 + std::max(0, est_d);
          if (wb > 0 && wave_rows + est_cl > max_wave_rows) break;
          wave_rows += est_cl;
          ++wb;
        }
        if (wb == 0) wb = 1;

        // Initialize per-item DraftTree & TreeBuilder (DFlash2 single-pass block-diffusion OR Native MTP)
        std::vector<size_t> wave_items(spec_idx.begin() + static_cast<std::ptrdiff_t>(w0),
                                       spec_idx.begin() + static_cast<std::ptrdiff_t>(w0 + wb));
        w0 += wb;
        auto run_spec_wave = [&](std::vector<size_t> cur_wave) {
         while (!cur_wave.empty()) {
          const size_t cur_wb = cur_wave.size();
          try {
        std::vector<spec::SamplerConfig> cfgs(cur_wb);
        std::vector<int32_t> wave_lg_code(cur_wb, 0);
        std::vector<spec::PhiloxDecider> decs;
        decs.reserve(cur_wb);
        std::vector<std::unique_ptr<spec::TreeBuilder>> builders(cur_wb);
        std::vector<uint8_t> fast_greedy(cur_wb, 0);
        std::vector<uint8_t> draft_gpu_shaped(cur_wb, 0);
        std::vector<int> draft_topk(cur_wb, 0);
        std::vector<int> wave_slots(cur_wb);
        std::vector<std::vector<int32_t>> forced_jumps(cur_wb);
        std::vector<std::vector<int32_t>> suffix_jumps(cur_wb);
        std::vector<uint8_t> used_suffix_jump(cur_wb, 0);
        std::vector<int> item_d(cur_wb, 0);
        int max_d = 0;

        static const bool adaptive_mtp_env = m5_adaptive_mtp_enabled_from_env(std::getenv("VX_M5_ADAPTIVE_MTP"));
        static const bool mtp_suffix_fast_on = [] {
          const char* s = std::getenv("VX_M5_SUFFIX");
          return !s || !*s || std::atoi(s) != 0;
        }();
        static const int mtp_suffix_fast_min_k = [] {
          const char* s = std::getenv("VX_M5_SUFFIX_MIN_K");
          return (s && *s) ? std::clamp(std::atoi(s), 2, 12) : 6;
        }();
        const bool adaptive_mtp_active =
            adaptive_mtp_env && !cfg_.draft_depth_explicit && !cfg_.exact_mode && !cfg_.reproducible &&
            !eng_->has_dflash2() && eng_->info().has_mtp &&
            (eng_->info().mtp_max_adaptive_depth > eng_->info().mtp_depth);

        for (size_t k = 0; k < cur_wb; ++k) {
          const auto& it = items[cur_wave[k]];
          cfgs[k] = it.cfg ? *it.cfg : spec::SamplerConfig{};
          if (lg_mode_ == spec::LangGuardMode::Force && !lg_mask_.empty()) {
            cfgs[k].strict_grammar_on_premasked = true;
          }
          wave_lg_code[k] = effective_slot_lg_code(it.slot, cfgs[k]);
          const bool soft_lg_k = (wave_lg_code[k] != 0) && (spec::decode_lang_guard_en_soft(wave_lg_code[k]) > 0.0f);
          fast_greedy[k] = (wave_lg_code[k] == 0 && is_unconstrained_greedy(cfgs[k])) ? 1 : 0;
          const bool need_q_conf = (it.policy.q_conf > 0.0f);
          int dtk = 0;
          if (!fast_greedy[k] && !soft_lg_k &&
              can_use_gpu_shaped(cfgs[k], false, need_q_conf, gpu_topk_enabled_,
                                 cur_wb <= 16, allow_lazy_tail, dtk)) {
            draft_gpu_shaped[k] = 1;
            draft_topk[k] = dtk;
          }
          wave_slots[k] = it.slot;
          decs.emplace_back(it.seed);

          const int rem_ctx_k = std::max(0, info_.max_context - eng_->position(it.slot) - 1);
          int d = spec::clamp_draft_cap(
              std::min({it.policy.max_nodes, it.policy.max_depth, info_.auto_draft_nodes, rem_ctx_k}),
              it.policy);
          if (eng_->has_dflash2() && cur_wb > 1 && cur_wb <= 8) {
            d = std::min(d, std::max(1, (16 / static_cast<int>(cur_wb)) - 1));
          }
          item_d[k] = d;

          // Lossless Grammar Jump: when the grammar forces a deterministic literal span of >=2 (or ==d) tokens,
          // feed the forced tokens directly into TreeBuilder with ZERO drafter GPU calls!
          if (grammar_jump_on && cfgs[k].grammar != nullptr && d > 0) {
            try {
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              const spec::SamplerState s_root = spec::advance(base_st, cfgs[k], it.root);
              std::vector<int32_t> fseq = cfgs[k].grammar->forced_tokens(s_root.grammar_state, d);
              if (!fseq.empty() && (static_cast<int>(fseq.size()) >= d || static_cast<int>(fseq.size()) >= 2)) {
                forced_jumps[k] = std::move(fseq);
              }
            } catch (const std::exception&) {
              // Defer grammar error reporting to the verify loop so sibling slots in the wave stay healthy.
            }
          }

          // Wave 6C-1 Pillar 2: Lossless 0.00 ms trailing n-gram suffix speculation (both T=0.0 and T>0!).
          // Only triggers on strong verbatim k>=6-gram matches yielding >=3 continuation tokens, with per-slot cooldown.
          if (cur_wb == 1 && k == 0 && mtp_suffix_fast_on && forced_jumps[0].empty() &&
              !eng_->has_dflash2() && eng_->info().has_mtp && !cfg_.exact_mode && !cfg_.reproducible &&
              d >= 3 && it.want_top_logprobs < 0 && it.policy.q_conf <= 0.0f && cfgs[0].dry_multiplier <= 0.0f &&
              it.st && it.st->base && it.st->nbase >= static_cast<size_t>(mtp_suffix_fast_min_k)) {
            const auto& ast = slot_adapt_mtp_[it.slot];
            if (ast.suffix_cooldown <= 0) {
              const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
              const int sfx_cap = std::min(d, std::max(eng_->info().mtp_max_adaptive_depth, eng_->info().mtp_depth));
              const int32_t* ex_p = it.st->tail.empty() ? nullptr : it.st->tail.data();
              const int ex_n = static_cast<int>(it.st->tail.size());
              std::vector<int32_t> sfx;
              if (sfx_cap >= 3 &&
                  find_ngram_suffix_ext(it.st->base->data(), static_cast<int>(it.st->nbase),
                                        ex_p, ex_n, &it.root, 1, eos_tok,
                                        mtp_suffix_fast_min_k, 12, sfx_cap, sfx) >= 3) {
                if (cfgs[0].grammar != nullptr) {
                  try {
                    spec::SamplerState gs = *it.st;
                    gs = spec::advance(gs, cfgs[0], it.root);
                    std::vector<uint32_t> mask_w(static_cast<size_t>((info_.n_vocab + 31) >> 5), 0u);
                    std::vector<int32_t> g_sfx;
                    g_sfx.reserve(sfx.size());
                    for (int32_t st_tok : sfx) {
                      const int32_t m_sz = cfgs[0].grammar->allowed_bits32(
                          gs.grammar_state, info_.n_vocab, mask_w.data(), mask_w.size());
                      if (m_sz != info_.n_vocab || st_tok < 0 || st_tok >= info_.n_vocab) break;
                      if ((mask_w[static_cast<size_t>(st_tok >> 5)] & (1u << (st_tok & 31))) == 0u) break;
                      g_sfx.push_back(st_tok);
                      gs = spec::advance(gs, cfgs[0], st_tok);
                    }
                    sfx = std::move(g_sfx);
                  } catch (const std::exception&) {
                    sfx.clear();
                  }
                }
                if (sfx.size() >= 3) {
                  suffix_jumps[0] = std::move(sfx);
                  used_suffix_jump[0] = 1;
                }
              }
            }
          }
        }

        // Single-pass batched DFlash2 drafting (standalone only; DMTP runs after Native MTP pass 0)
        std::vector<uint8_t> d2_done(cur_wb, 0);
        std::vector<std::vector<int32_t>> d2_seqs(cur_wb);
        if (eng_->has_dflash2() && !eng_->has_dmtp()) {
          std::vector<size_t> d2_k;
          std::vector<DFlash2DraftReq> d2_reqs;
          bool any_d2_grammar = false;
          const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
          for (size_t k = 0; k < cur_wb; ++k) {
            if (!forced_jumps[k].empty() || item_d[k] <= 0) continue;
            const auto& it = items[cur_wave[k]];
            const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
            DFlash2DraftReq dr{};
            dr.slot = wave_slots[k];
            dr.root_token = it.root;
            dr.max_draft = item_d[k];
            if (it.st && it.st->base && it.st->nbase > 0 && it.st->tail.empty()) {
              dr.hist = it.st->base->data();
              dr.hist_len = static_cast<int>(it.st->nbase);
            }
            dr.eos_token = eos_tok;
            dr.allow_suffix = true;
            dr.prose_now = it.policy.prose_now;
            dr.relax_on = use_relax;
            dr.greedy_unshaped = (fast_greedy[k] != 0);
            dr.has_grammar = (cfgs[k].grammar != nullptr);
            if (dr.has_grammar) any_d2_grammar = true;
            d2_k.push_back(k);
            d2_reqs.push_back(dr);
          }
          if (!d2_reqs.empty()) {
            std::vector<std::vector<int32_t>> d2_toks;
            std::vector<std::vector<float>> d2_q;
            std::vector<uint8_t> d2_h;
            std::vector<std::vector<int32_t>> d2_topi;
            if (eng_->dflash2_draft_batch(d2_reqs, d2_toks, d2_q, d2_h, any_d2_grammar ? &d2_topi : nullptr)) {
              for (size_t j = 0; j < d2_k.size(); ++j) {
                if (!d2_h[j]) continue;
                const size_t k = d2_k[j];
                if (cfgs[k].grammar != nullptr) {
                  // Lossless grammar-guided filtering over DFlash2 top-16 candidates per position
                  try {
                    const auto& it = items[cur_wave[k]];
                    spec::SamplerState gs = it.st ? *it.st : spec::SamplerState{};
                    gs = spec::advance(gs, cfgs[k], it.root);
                    const size_t n_words = static_cast<size_t>((info_.n_vocab + 31) >> 5);
                    std::vector<uint32_t> mask_w(n_words, 0u);
                    const int n_pos = std::min(item_d[k], static_cast<int>(d2_toks[j].size()));
                    const auto& topi = d2_topi[j];
                    for (int m = 0; m < n_pos; ++m) {
                      const int32_t m_sz = cfgs[k].grammar->allowed_bits32(gs.grammar_state, info_.n_vocab, mask_w.data(), n_words);
                      if (m_sz != info_.n_vocab) break;
                      int32_t pick = -1;
                      auto is_allowed = [&](int32_t tid) -> bool {
                        if (tid < 0 || tid >= info_.n_vocab) return false;
                        return (mask_w[static_cast<size_t>(tid >> 5)] & (1u << (tid & 31))) != 0u;
                      };
                      if (is_allowed(d2_toks[j][static_cast<size_t>(m)])) {
                        pick = d2_toks[j][static_cast<size_t>(m)];
                      } else if (static_cast<size_t>((m + 1) * 16) <= topi.size()) {
                        for (int r = 0; r < 16; ++r) {
                          const int32_t cand = topi[static_cast<size_t>(m * 16 + r)];
                          if (is_allowed(cand)) {
                            pick = cand;
                            break;
                          }
                        }
                      }
                      if (pick < 0) break;
                      d2_seqs[k].push_back(pick);
                      gs = spec::advance(gs, cfgs[k], pick);
                    }
                  } catch (const std::exception&) {
                    d2_seqs[k].clear();
                  }
                } else {
                  const int take = std::min(item_d[k], static_cast<int>(d2_toks[j].size()));
                  d2_seqs[k].assign(d2_toks[j].begin(), d2_toks[j].begin() + take);
                }
                if (!d2_seqs[k].empty()) d2_done[k] = 1;
              }
            }
          }
        }

        const bool mtp_adapt_on = m5_mtp_adapt_enabled();
        std::vector<int> mtp_plan_d(cur_wb, 0);
        for (size_t k = 0; k < cur_wb; ++k) {
          const auto& it = items[cur_wave[k]];
          spec::TreePolicy pol = it.policy;
          pol.branch = 1;
          if (!forced_jumps[k].empty()) {
            const int n = static_cast<int>(forced_jumps[k].size());
            pol.max_nodes = n;
            pol.max_depth = n;
            pol.kind = spec::ProposalMode::Deterministic;
            pol.depth_rule.reset();
            pol.q_conf = 0.0f;
            pol.expand_min_path_q = 0.0;
            pol.d2_qconf = -1.0;
            pol.d3_qconf = -1.0;
            pol.d3_path_q = -1.0;
            builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
            for (int32_t ftok : forced_jumps[k]) {
              if (builders[k]->done() || builders[k]->want().empty()) break;
              builders[k]->feed({spec::point_mass(ftok)});
            }
          } else if (!suffix_jumps[k].empty()) {
            // Lossless 0.00 ms trailing n-gram suffix proposal (bit-exact greedy at T=0, exact rejection sampling at T>0!).
            const int n = static_cast<int>(suffix_jumps[k].size());
            pol.max_nodes = n;
            pol.max_depth = n;
            pol.kind = spec::ProposalMode::Deterministic;
            pol.depth_rule.reset();
            pol.q_conf = 0.0f;
            pol.expand_min_path_q = 0.0;
            pol.d2_qconf = -1.0;
            pol.d3_qconf = -1.0;
            pol.d3_path_q = -1.0;
            builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
            for (int32_t stok : suffix_jumps[k]) {
              if (builders[k]->done() || builders[k]->want().empty()) break;
              builders[k]->feed({spec::point_mass(stok)});
            }
          } else if (d2_done[k]) {
            // Deterministic proposal mode gives bit-exact greedy parity at T=0 AND mathematically
            // exact lossless rejection sampling (accept=p(x), residual=remove_token(p,x)) at T>0!
            const int n = static_cast<int>(d2_seqs[k].size());
            pol.max_nodes = n;
            pol.max_depth = n;
            pol.kind = spec::ProposalMode::Deterministic;
            pol.depth_rule.reset();
            pol.q_conf = 0.0f;
            pol.expand_min_path_q = 0.0;
            pol.d2_qconf = -1.0;
            pol.d3_qconf = -1.0;
            pol.d3_path_q = -1.0;
            builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
            for (int32_t dtok : d2_seqs[k]) {
              if (builders[k]->done() || builders[k]->want().empty()) break;
              builders[k]->feed({spec::point_mass(dtok)});
            }
          } else if (eng_->info().has_mtp && eng_->info().mtp_depth > 0) {
            const bool is_dmtp_item = eng_->has_dmtp() && cur_wb == 1 && item_d[k] >= 2;
            int d = 0;
            if (is_dmtp_item) {
              d = item_d[k];
            } else if (cur_wb == 1 && !mtp_adapt_on && adaptive_mtp_active) {
              const auto it_ast = slot_adapt_mtp_.find(wave_slots[k]);
              const M5AdaptiveMtpState cur_ast = (it_ast != slot_adapt_mtp_.end()) ? it_ast->second : M5AdaptiveMtpState{};
              const bool offload_heavy = (eng_->info().expert_residency < 0.50);
              d = m5_adaptive_mtp_choose_depth(cur_ast, item_d[k], eng_->info().mtp_max_adaptive_depth,
                                               true, static_cast<int>(cur_wb), eng_->info().mtp_depth, offload_heavy);
            } else {
              const int multi_cap = (cur_wb > 1 || !mtp_adapt_on)
                                        ? std::min(3, eng_->info().mtp_depth)
                                        : std::min(15, std::max(eng_->info().mtp_depth, eng_->info().mtp_max_adaptive_depth));
              d = std::min(item_d[k], multi_cap);
            }
            pol.max_nodes = d;
            pol.max_depth = d;
            pol.kind = cfgs[k].greedy() ? spec::ProposalMode::Deterministic : spec::ProposalMode::Sampled;
            mtp_plan_d[k] = d;
            max_d = std::max(max_d, pol.max_depth);
            builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
          } else {
            pol.max_nodes = 0;
            pol.max_depth = 0;
            pol.kind = spec::ProposalMode::Deterministic;
            builders[k] = std::make_unique<spec::TreeBuilder>(it.root, eng_->position(it.slot), pol, decs[k]);
          }
        }

        const bool use_dmtp_single = eng_->has_dmtp() && cur_wb == 1 && forced_jumps[0].empty() && item_d[0] >= 2;
        static const bool dmtp_replace_mode = [] {
          const char* s = std::getenv("VX_M5_DMTP_MODE");
          return s && (std::strcmp(s, "replace") == 0 || std::strcmp(s, "1") == 0);
        }();
        static const float dmtp_ext_p_env = [] {
          const char* s = std::getenv("VX_M5_DMTP_EXT_P");
          if (!s || !*s) return -1.0f;
          return std::clamp(static_cast<float>(std::atof(s)), 0.0f, 1.0f);
        }();
        static const bool adapt_d_on = [] {
          const char* s = std::getenv("VX_M5_ADAPT_D");
          return s && *s && std::atoi(s) != 0;
        }();
        static const int mtp_max_d_env = [] {
          const char* s = std::getenv("VX_M5_MTP_MAX_D");
          return (s && *s) ? std::clamp(std::atoi(s), 1, 15) : -1;
        }();
        static const int mtp_min_d_env = [] {
          const char* s = std::getenv("VX_M5_MTP_MIN_D");
          return (s && *s) ? std::clamp(std::atoi(s), 1, 15) : 1;
        }();
        static const float mtp_stop_p_env = [] {
          const char* s = std::getenv("VX_M5_MTP_STOP_P");
          return (s && *s) ? std::clamp(static_cast<float>(std::atof(s)), 0.0f, 1.0f) : -1.0f;
        }();
        static const float mtp_stop_p_rel_env = [] {
          const char* s = std::getenv("VX_M5_MTP_STOP_P_RELAX");
          return (s && *s) ? std::clamp(static_cast<float>(std::atof(s)), 0.0f, 1.0f) : -1.0f;
        }();
        static const bool mtp_suffix_on = [] {
          const char* s = std::getenv("VX_M5_SUFFIX");
          return !s || !*s || std::atoi(s) != 0;
        }();
        static const int mtp_suffix_min_k = [] {
          const char* s = std::getenv("VX_M5_SUFFIX_MIN_K");
          return (s && *s) ? std::clamp(std::atoi(s), 2, 12) : 6;
        }();
        const int native_dmtp_base = std::min(3, eng_->info().mtp_depth);
        const bool use_dmtp_handoff = use_dmtp_single && !dmtp_replace_mode &&
                                      (native_dmtp_base >= 2) && (item_d[0] > native_dmtp_base);
        const bool use_mtp_adapt = !use_dmtp_single && cur_wb == 1 && forced_jumps[0].empty() &&
                                   suffix_jumps[0].empty() && !d2_done[0] &&
                                   eng_->info().has_mtp && eng_->info().mtp_depth > 0 &&
                                   mtp_adapt_on && item_d[0] >= 1;
        bool dmtp_handoff_kicked = false;
        int32_t dmtp_ho_t1 = -1;
        float dmtp_ho_t1_p = 1.0f;
        bool mtp_suffix_jumped = false;
        double mtp_cum_p = 1.0;
        if (use_dmtp_handoff) {
          max_d = std::min(max_d, native_dmtp_base);
        } else if (use_mtp_adapt) {
          const int dflt_cap = cfgs[0].greedy() ? 8 : 6;
          const int cap_d = (mtp_max_d_env > 0) ? mtp_max_d_env : dflt_cap;
          max_d = std::min(max_d, cap_d);
        }

        // Fast Path A: Multi-Slot (cur_wb = 1..16) 1-Graph GPU-Fused MtpChain + Verify (LITERALLY 1 CPU sync per round!)
        // Supports T=0.0 Lossless (fused argmax), T=0.0 Relaxed, and mixed VX_ADAPTIVE_RELAX waves (in-graph GPU Top-20)!
        bool fused_mv_done = false;
        std::vector<ChainVerifyOut> fused_mv_vout;
        int fused_mv_vtk = 0;
        if (cur_wb >= 1 && cur_wb <= 16 && !use_dmtp_single && !use_mtp_adapt && eng_->info().has_mtp && !eng_->has_dflash2()) {
          bool all_fg = true;
          bool any_relax = false;
          int fvtk = 0;
          bool ok_ver = true;
          std::vector<int32_t> wave_roots(cur_wb);
          for (size_t k = 0; k < cur_wb; ++k) {
            const auto& it = items[cur_wave[k]];
            wave_roots[k] = it.root;
            if (it.want_top_logprobs >= 0 ||
                !m5_fused_policy_eligible(fast_greedy[k], !forced_jumps[k].empty() || !suffix_jumps[k].empty(),
                                          d2_done[k] != 0,
                                          it.policy.q_conf, it.policy.depth_rule != nullptr,
                                          it.policy.expand_min_path_q, it.policy.d2_qconf,
                                          it.policy.d3_qconf, it.policy.d3_path_q)) {
              all_fg = false;
              break;
            }
            const bool use_relax_k = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
            if (use_relax_k) {
              any_relax = true;
              int vtk_k = 0;
              if (!can_use_gpu_shaped(cfgs[k], true, false, gpu_topk_enabled_, false, false, vtk_k)) {
                ok_ver = false;
                break;
              }
              fvtk = std::max(fvtk, vtk_k);
            }
          }
          int eff_d = all_fg ? resolve_m5_fused_wave_depth(mtp_plan_d, 32) : 0;
          if (cur_wb == 1 && eff_d >= 3 && adapt_d_on && !any_relax) {
            const auto em_it = slot_ema_tau_.find(wave_slots[0]);
            const float ema = (em_it != slot_ema_tau_.end()) ? em_it->second : 3.0f;
            if (ema < 2.05f) eff_d = 1;
            else if (ema < 2.35f) eff_d = 2;
          }
          if (all_fg && ok_ver && eff_d >= 1) {
            std::vector<std::vector<int32_t>> f_toks;
            if (eng_->mtp_chain_and_verify_greedy_batch(wave_slots, wave_roots, eff_d, fvtk, f_toks, fused_mv_vout)) {
              for (size_t k = 0; k < cur_wb; ++k) {
                for (int32_t tk : f_toks[k]) {
                  if (builders[k]->done() || builders[k]->want().empty()) break;
                  builders[k]->feed({spec::point_mass(tk)});
                }
              }
              fused_mv_vtk = fvtk;
              fused_mv_done = true;
            }
          }
        }

        // Fast Path A2 (Wave 6C-1): 1-Graph GPU-Fused Greedy MtpChain for 2-server RemoteAux (9x V100)
        // where can_fused_mtp_verify() is false (seg-2srv handles Verify) while can_fused_mtp_draft() is true!
        // Collapses depth=3..6 serial host syncs + H2Ds into ONE single CUDA graph launch (0 dead __expf()!).
        bool fused_draft_done = false;
        if (!fused_mv_done && cur_wb == 1 && !use_dmtp_single && !use_mtp_adapt &&
            eng_->info().has_mtp && !eng_->has_dflash2() && fast_greedy[0] &&
            forced_jumps[0].empty() && suffix_jumps[0].empty() && !d2_done[0] &&
            items[cur_wave[0]].want_top_logprobs < 0 &&
            m5_fused_policy_eligible(fast_greedy[0], false, false,
                                     items[cur_wave[0]].policy.q_conf,
                                     items[cur_wave[0]].policy.depth_rule != nullptr,
                                     items[cur_wave[0]].policy.expand_min_path_q,
                                     items[cur_wave[0]].policy.d2_qconf,
                                     items[cur_wave[0]].policy.d3_qconf,
                                     items[cur_wave[0]].policy.d3_path_q) &&
            max_d >= 1 && !cfg_.exact_mode && !cfg_.reproducible) {
          std::vector<int32_t> f_toks;
          if (eng_->mtp_draft_chain_greedy(wave_slots[0], items[cur_wave[0]].root, max_d, f_toks, nullptr)) {
            for (int32_t tk : f_toks) {
              if (builders[0]->done() || builders[0]->want().empty()) break;
              builders[0]->feed({spec::point_mass(tk)});
            }
            fused_draft_done = true;
          }
        }

        // Fast Path B: 1-Graph GPU-Fused MtpChain + CPU Probability Verify-Trimming (zero inter-MTP syncs!)
        if (!fused_mv_done && !fused_draft_done && use_mtp_adapt && !use_dmtp_single && fast_greedy[0] &&
            forced_jumps[0].empty() && suffix_jumps[0].empty() && !d2_done[0] &&
            items[cur_wave[0]].policy.q_conf <= 0.0f && max_d >= 2) {
          static const bool mtp_trim_on = [] {
            const char* s = std::getenv("VX_M5_MTP_TRIM");
            return s && *s && std::atoi(s) != 0;
          }();
          if (mtp_trim_on) {
            const auto& it0 = items[cur_wave[0]];
            const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
            std::vector<int32_t> f_toks;
            std::vector<float> f_probs;
            if (eng_->mtp_draft_chain_greedy(wave_slots[0], it0.root, max_d, f_toks, &f_probs)) {
              const bool use_relax0 = cfgs[0].greedy() && it0.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
              const double stop_p = use_relax0
                                        ? (mtp_stop_p_rel_env >= 0.0f ? static_cast<double>(mtp_stop_p_rel_env) : 0.25)
                                        : (mtp_stop_p_env >= 0.0f ? static_cast<double>(mtp_stop_p_env) : 0.45);
              double cum_p = 1.0;
              for (int s = 0; s < static_cast<int>(f_toks.size()); ++s) {
                if (builders[0]->done() || builders[0]->want().empty()) break;
                const int32_t tk = f_toks[static_cast<size_t>(s)];
                builders[0]->feed({spec::point_mass(tk)});
                if (tk < 0 || (eos_tok >= 0 && tk == eos_tok)) break;
                const double ps = (static_cast<size_t>(s) < f_probs.size())
                                      ? static_cast<double>(std::clamp(f_probs[static_cast<size_t>(s)], 0.0f, 1.0f))
                                      : 1.0;
                cum_p *= ps;
                if (s + 1 >= mtp_min_d_env && cum_p < stop_p) break;
              }
              fused_draft_done = true;
            }
          }
        }

        // Fast Path C (Wave 6A Rank #2): 1-Graph GPU-Fused Sampled (T>0) MTP Chain with exact GPU Philox Top-128 Dist!
        // Eliminates K-1 host sync barriers & K D2H Top-128 round-trips while preserving 100% lossless rejection sampling.
        {
          static const bool sampled_mtp_graph_on = [] {
            const char* s = std::getenv("VX_M5_SAMPLED_MTP_GRAPH");
            return !s || !*s || std::atoi(s) != 0;
          }();
          if (gpu_topk_enabled_ && !fused_mv_done && !fused_draft_done && sampled_mtp_graph_on &&
              cur_wb == 1 && eng_->info().has_mtp && eng_->info().mtp_depth > 0 && !eng_->has_dflash2() &&
              !use_dmtp_single && !use_mtp_adapt && !d2_done[0] && forced_jumps[0].empty() && suffix_jumps[0].empty() &&
              !cfgs[0].greedy() && cfgs[0].grammar == nullptr && wave_lg_code[0] == 0 &&
              cfgs[0].dry_multiplier <= 0.0f && cfgs[0].logit_bias.empty() &&
              cfgs[0].top_nsigma <= 0.0f && cfgs[0].xtc_probability <= 0.0f &&
              (cfgs[0].penalty_last_n == 0 ||
               (cfgs[0].repeat_penalty == 1.0f && cfgs[0].presence_penalty == 0.0f &&
                cfgs[0].frequency_penalty == 0.0f)) &&
              items[cur_wave[0]].policy.q_conf <= 0.0f && items[cur_wave[0]].policy.q_min_p <= 0.0f &&
              items[cur_wave[0]].policy.expand_min_path_q <= 0.0 &&
              max_d >= 1 && max_d <= 8 && !cfg_.exact_mode && !cfg_.reproducible) {
            const auto& it0 = items[cur_wave[0]];
            const int32_t root_pos0 = eng_->position(it0.slot);
            std::vector<int32_t> s_toks;
            std::vector<std::vector<int32_t>> s_dtoks;
            std::vector<std::vector<double>> s_dprobs;
            if (eng_->mtp_draft_chain_sampled(wave_slots[0], it0.root, max_d, root_pos0, it0.seed,
                                              cfgs[0].temperature, cfgs[0].top_k, cfgs[0].top_p, cfgs[0].min_p,
                                              s_toks, s_dtoks, s_dprobs)) {
              for (int s = 0; s < static_cast<int>(s_toks.size()); ++s) {
                if (builders[0]->done() || builders[0]->want().empty()) break;
                spec::Dist q;
                q.tok = std::move(s_dtoks[static_cast<size_t>(s)]);
                q.p = std::move(s_dprobs[static_cast<size_t>(s)]);
                const size_t prev_nodes = builders[0]->tree().nodes.size();
                builders[0]->feed({q});
                // Guard: if TreeBuilder ever picked a different token (impossible under identical IEEE-754 + Philox),
                // stop cleanly at the already-consistent chain prefix so MTP KV stays 100% valid.
                if (builders[0]->tree().nodes.size() <= prev_nodes ||
                    builders[0]->tree().nodes.back().token != s_toks[static_cast<size_t>(s)]) {
                  break;
                }
              }
              fused_draft_done = true;
            }
          }
        }

        // Run up to max_d batched MTP draft steps (with adaptive confidence stop, 0ms suffix jump, or DMTP handoff)
        std::vector<uint8_t> stop_draft(cur_wb, 0);
        for (int step = 0; !fused_mv_done && !fused_draft_done && step < max_d; ++step) {
          std::vector<size_t> active_k;
          std::vector<int> d_slots;
          std::vector<int32_t> d_toks;
          bool any_want_lg = false;
          bool any_shaped = false;
          int batch_topk = 0;

          for (size_t k = 0; k < cur_wb; ++k) {
            if (stop_draft[k] || builders[k]->done()) continue;
            const auto& want = builders[k]->want();
            if (want.empty()) continue;
            const int32_t nid = want[0];
            active_k.push_back(k);
            d_slots.push_back(wave_slots[k]);
            d_toks.push_back(builders[k]->tree().nodes[static_cast<size_t>(nid)].token);
            const bool need_q = items[cur_wave[k]].policy.q_conf > 0.0f;
            if (fast_greedy[k] && !need_q) {
              if (use_dmtp_single && !use_dmtp_handoff && step == 0 && k == 0) {
                any_shaped = true;
                batch_topk = std::max(batch_topk, 16);
              }
              continue;
            }
            if (draft_gpu_shaped[k] && !need_q) {
              any_shaped = true;
              batch_topk = std::max(batch_topk, draft_topk[k]);
              if (use_dmtp_single && !use_dmtp_handoff && step == 0 && k == 0) batch_topk = std::max(batch_topk, 16);
            } else {
              any_want_lg = true;
            }
          }
          if (active_k.empty()) break;

          float dmtp_t1_prob_step0 = -1.0f;
          float step0_item0_prob = -1.0f;
          if (!any_want_lg && any_shaped) {
            std::vector<LogitShapeRow> d_shapes(active_k.size());
            bool shape_ok = true;
            for (size_t ak = 0; ak < active_k.size(); ++ak) {
              const size_t k = active_k[ak];
              if (fast_greedy[k]) continue;
              const auto& it = items[cur_wave[k]];
              const auto& t = builders[k]->tree();
              const int32_t nid = builders[k]->want()[0];
              std::vector<int32_t> path_toks;
              for (int32_t a = nid; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) {
                path_toks.push_back(t.nodes[static_cast<size_t>(a)].token);
              }
              try {
                spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                s = spec::advance(s, cfgs[k], t.nodes[0].token);
                for (size_t a = path_toks.size(); a-- > 0;) s = spec::advance(s, cfgs[k], path_toks[a]);
                const bool hard_lg_k = (wave_lg_code[k] != 0) && spec::decode_lang_guard_hard(wave_lg_code[k]) &&
                                       !lg_allow_hard_bits_.empty();
                build_logit_shape_row(cfgs[k], s, info_.n_vocab, d_shapes[ak],
                                      hard_lg_k ? &lg_allow_hard_bits_ : nullptr);
              } catch (const std::exception&) {
                shape_ok = false;
                break;
              }
            }
            if (shape_ok) {
              std::vector<TopKRow> d_tk;
              std::vector<int32_t> d_argmax;
              std::vector<float> d_aprob;
              eng_->mtp_draft_batch_shaped(d_slots, d_toks, step == 0, batch_topk, d_shapes, d_tk, d_argmax,
                                           (batch_topk == 0 && use_mtp_adapt) ? &d_aprob : nullptr);
              for (size_t ak = 0; ak < active_k.size(); ++ak) {
                const size_t k = active_k[ak];
                spec::Dist q;
                try {
                  if (fast_greedy[k] || draft_topk[k] == 0) {
                    if (d_argmax[ak] >= 0) {
                      q = spec::point_mass(d_argmax[ak]);
                      if (k == 0 && ak < d_aprob.size()) step0_item0_prob = d_aprob[ak];
                    } else {
                      // Grammar masked every token on draft: stop expanding this builder cleanly; target verify reports error!
                      q = spec::Dist{};
                    }
                    if (use_dmtp_single && !use_dmtp_handoff && step == 0 && k == 0 && ak < d_tk.size() && !d_tk[ak].vals.empty()) {
                      const float mx = d_tk[ak].vals[0];
                      double zsum = 0.0;
                      for (float v : d_tk[ak].vals) zsum += std::exp(static_cast<double>(v - mx));
                      dmtp_t1_prob_step0 = static_cast<float>(1.0 / std::max(1.0, zsum));
                    }
                  } else if (!d_tk[ak].ids.empty()) {
                    spec::Dist q_exact;
                    if (try_make_dist_from_topk_exact(d_tk[ak], cfgs[k], q_exact) == M5TopKDistStatus::Exact) {
                      q = std::move(q_exact);
                    } else if (allow_lazy_tail && cfgs[k].top_k <= 0 && cfgs[k].top_p >= 1.0f && cfgs[k].min_p <= 0.0f) {
                      q = make_top128_proposal_dist(d_tk[ak], cfgs[k]);
                    } else {
                      const auto& it = items[cur_wave[k]];
                      const auto& t = builders[k]->tree();
                      const int32_t nid = builders[k]->want()[0];
                      std::vector<int32_t> path_toks;
                      for (int32_t a = nid; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) {
                        path_toks.push_back(t.nodes[static_cast<size_t>(a)].token);
                      }
                      spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                      s = spec::advance(s, cfgs[k], t.nodes[0].token);
                      for (size_t a = path_toks.size(); a-- > 0;) s = spec::advance(s, cfgs[k], path_toks[a]);
                      std::vector<float> full_z;
                      fetch_fallback_masked_row(static_cast<int>(ak), cfgs[k], s, wave_lg_code[k],
                                                d_shapes[ak].has_penalties(), full_z);
                      q = spec::truncate_softmax(full_z, cfgs[k]);
                    }
                  } else {
                    q = spec::Dist{};
                  }
                } catch (const std::exception&) {
                  q = spec::Dist{};
                }
                if (q.empty()) {
                  stop_draft[k] = 1;
                } else {
                  builders[k]->feed({q});
                }
              }
              if (!(use_dmtp_single && step == 0) && !use_mtp_adapt) continue;
            } else {
              any_want_lg = true;
            }
          }

          if (any_want_lg || !any_shaped) {
            std::vector<std::vector<float>> d_logits;
            std::vector<int32_t> d_argmax;
            std::vector<float> d_aprob;
            eng_->mtp_draft_batch(d_slots, d_toks, step == 0, any_want_lg, d_logits, d_argmax,
                                  (!any_want_lg && use_mtp_adapt) ? &d_aprob : nullptr);

            for (size_t ak = 0; ak < active_k.size(); ++ak) {
              const size_t k = active_k[ak];
              const auto& it = items[cur_wave[k]];
              const auto& t = builders[k]->tree();
              const int32_t nid = builders[k]->want()[0];
              spec::Dist q;
              try {
                if (fast_greedy[k] && !any_want_lg) {
                  q = spec::point_mass(d_argmax[ak]);
                  if (k == 0 && ak < d_aprob.size()) step0_item0_prob = d_aprob[ak];
                } else {
                  std::vector<int32_t> path_toks;
                  for (int32_t a = nid; a > 0; a = t.nodes[static_cast<size_t>(a)].parent) {
                    path_toks.push_back(t.nodes[static_cast<size_t>(a)].token);
                  }
                  spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                  s = spec::advance(s, cfgs[k], t.nodes[0].token);
                  for (size_t a = path_toks.size(); a-- > 0;) s = spec::advance(s, cfgs[k], path_toks[a]);
                  spec::SamplerConfig dcfg = cfgs[k];
                  if (dcfg.greedy() && it.policy.q_conf > 0.0f) dcfg.temperature = 1.0f;
                  if (wave_lg_code[k] != 0) {
                    spec::apply_lang_guard_logits(d_logits[ak], lg_mask_, wave_lg_code[k]);
                  }
                  q = spec::make_dist(d_logits[ak].data(), info_.n_vocab, dcfg, s);
                }
              } catch (const std::exception&) {
                q = spec::Dist{};
              }
              if (q.empty()) {
                stop_draft[k] = 1;
              } else {
                builders[k]->feed({q});
              }
            }
          }

          // Adaptive Native MTP hook (0ms online-softmax confidence stop + <2us MTP-verified suffix jump)
          if (use_mtp_adapt) {
            const auto& bt = builders[0]->tree();
            const auto& it0 = items[cur_wave[0]];
            const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
            if (bt.nodes.size() >= 2) {
              const int32_t last_tok = bt.nodes.back().token;
              if (last_tok < 0 || (eos_tok >= 0 && last_tok == eos_tok)) break;

              // Trigger A: Post-step-0 MTP-verified n-gram suffix jump (skips remaining serial MTP steps!)
              if (step == 0 && mtp_suffix_on && item_d[0] > 2 && it0.st && it0.st->base && it0.st->nbase > 0) {
                const int32_t tail2[2] = {it0.root, last_tok};
                std::vector<int32_t> sfx;
                const int32_t* ex_p = it0.st->tail.empty() ? nullptr : it0.st->tail.data();
                const int ex_n = static_cast<int>(it0.st->tail.size());
                if (find_ngram_suffix_ext(it0.st->base->data(), static_cast<int>(it0.st->nbase),
                                          ex_p, ex_n, tail2, 2, eos_tok, mtp_suffix_min_k, 12,
                                          item_d[0] - 1, sfx) >= 2) {
                  if (cfgs[0].grammar != nullptr) {
                    try {
                      spec::SamplerState gs = *it0.st;
                      gs = spec::advance(gs, cfgs[0], it0.root);
                      gs = spec::advance(gs, cfgs[0], last_tok);
                      std::vector<uint32_t> mask_w(static_cast<size_t>((info_.n_vocab + 31) >> 5), 0u);
                      std::vector<int32_t> g_sfx;
                      g_sfx.reserve(sfx.size());
                      for (int32_t st : sfx) {
                        const int32_t m_sz = cfgs[0].grammar->allowed_bits32(
                            gs.grammar_state, info_.n_vocab, mask_w.data(), mask_w.size());
                        if (m_sz != info_.n_vocab || st < 0 || st >= info_.n_vocab) break;
                        if ((mask_w[static_cast<size_t>(st >> 5)] & (1u << (st & 31))) == 0u) break;
                        g_sfx.push_back(st);
                        gs = spec::advance(gs, cfgs[0], st);
                      }
                      sfx = std::move(g_sfx);
                    } catch (const std::exception&) {
                      sfx.clear();
                    }
                  }
                  if (sfx.size() >= 2) {
                    for (int32_t st : sfx) {
                      if (builders[0]->done() || builders[0]->want().empty()) break;
                      builders[0]->feed({spec::point_mass(st)});
                    }
                    mtp_suffix_jumped = true;
                    break;
                  }
                }
              }

              // Exact cumulative probability early-stop: stop drafting when expected marginal gain < verify+draft cost
              if (step0_item0_prob >= 0.0f) {
                mtp_cum_p *= static_cast<double>(std::clamp(step0_item0_prob, 0.0f, 1.0f));
              } else {
                mtp_cum_p = std::clamp(bt.nodes.back().path_q, 0.0, 1.0);
              }
              const bool use_relax0 = cfgs[0].greedy() && it0.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
              const double stop_p = use_relax0
                                        ? (mtp_stop_p_rel_env >= 0.0f ? static_cast<double>(mtp_stop_p_rel_env) : 0.05)
                                        : (mtp_stop_p_env >= 0.0f ? static_cast<double>(mtp_stop_p_env)
                                                                  : (cfgs[0].greedy() ? 0.10 : 0.25));
              if (step + 1 >= mtp_min_d_env && mtp_cum_p < stop_p) break;
            }
          }

          // DMTP step-0 hook: either zero-wait async kick (handoff mode) or immediate replacement (replace mode)
          if (use_dmtp_single && step == 0) {
            const auto& bt = builders[0]->tree();
            const auto& it0 = items[cur_wave[0]];
            const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
            if (use_dmtp_handoff) {
              if (bt.nodes.size() >= 2) {
                const int32_t t1_tok = bt.nodes[1].token;
                if (t1_tok >= 0 && t1_tok != eos_tok) {
                  dmtp_ho_t1 = t1_tok;
                  dmtp_ho_t1_p = static_cast<float>(bt.nodes[1].path_q);
                  dmtp_handoff_kicked = eng_->dmtp_kick_async(wave_slots[0], it0.root, t1_tok);
                }
              }
            } else {
              const bool use_relax0 = cfgs[0].greedy() && it0.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
              const bool has_gram0 = (cfgs[0].grammar != nullptr);
              bool dmtp_handled = false;
              if (bt.nodes.size() >= 2) {
                const int32_t t1_tok = bt.nodes[1].token;
                const float t1_prob = (dmtp_t1_prob_step0 >= 0.0f)
                                          ? dmtp_t1_prob_step0
                                          : static_cast<float>(bt.nodes[1].path_q);
                const float min_t1 = eng_->dmtp_min_t1_p(use_relax0);
                if (t1_tok >= 0 && t1_tok != eos_tok) {
                  if (!has_gram0 && t1_prob < min_t1) {
                    eng_->dmtp_note_skip_low_t1();
                  } else {
                    std::vector<int32_t> ext_toks;
                    std::vector<float> ext_q;
                    std::vector<int32_t> dmtp_topi;
                    if (eng_->dmtp_propose_chain(wave_slots[0], it0.root, t1_tok, t1_prob, item_d[0],
                                                 eos_tok, use_relax0, ext_toks, ext_q,
                                                 has_gram0 ? &dmtp_topi : nullptr) && !ext_toks.empty()) {
                      if (has_gram0) {
                        try {
                          spec::SamplerState gs = it0.st ? *it0.st : spec::SamplerState{};
                          gs = spec::advance(gs, cfgs[0], it0.root);
                          gs = spec::advance(gs, cfgs[0], t1_tok);
                          const size_t n_words = static_cast<size_t>((info_.n_vocab + 31) >> 5);
                          std::vector<uint32_t> mask_w(n_words, 0u);
                          const int n_pos = std::min(std::max(0, item_d[0] - 1),
                                                     static_cast<int>(std::max(ext_toks.size(), dmtp_topi.size() / 16)));
                          std::vector<int32_t> g_ext;
                          g_ext.reserve(static_cast<size_t>(n_pos));
                          for (int m = 0; m < n_pos; ++m) {
                            const int32_t m_sz = cfgs[0].grammar->allowed_bits32(gs.grammar_state, info_.n_vocab, mask_w.data(), n_words);
                            if (m_sz != info_.n_vocab) break;
                            auto is_allowed = [&](int32_t tid) -> bool {
                              if (tid < 0 || tid >= info_.n_vocab) return false;
                              return (mask_w[static_cast<size_t>(tid >> 5)] & (1u << (tid & 31))) != 0u;
                            };
                            int32_t pick = -1;
                            if (m < static_cast<int>(ext_toks.size()) && is_allowed(ext_toks[static_cast<size_t>(m)])) {
                              pick = ext_toks[static_cast<size_t>(m)];
                            } else if (static_cast<size_t>((m + 1) * 16) <= dmtp_topi.size()) {
                              for (int r = 0; r < 16; ++r) {
                                const int32_t cand = dmtp_topi[static_cast<size_t>(m * 16 + r)];
                                if (is_allowed(cand)) { pick = cand; break; }
                              }
                            }
                            if (pick < 0) break;
                            g_ext.push_back(pick);
                            gs = spec::advance(gs, cfgs[0], pick);
                          }
                          ext_toks = std::move(g_ext);
                        } catch (const std::exception&) {
                          ext_toks.clear();
                        }
                      }
                      if (!ext_toks.empty()) {
                        for (int32_t etok : ext_toks) {
                          if (builders[0]->done() || builders[0]->want().empty()) break;
                          builders[0]->feed({spec::point_mass(etok)});
                        }
                        dmtp_handled = true;
                      }
                    }
                  }
                }
              }
              if (dmtp_handled) break;
              max_d = std::min(max_d, eng_->info().mtp_depth);
            }
          }
        }

        // Trigger B: Post-MTP 0.00 ms trailing n-gram suffix extension (extends d up to 15 on repeated patterns!)
        if (use_mtp_adapt && mtp_suffix_on && !mtp_suffix_jumped &&
            !builders[0]->done() && !builders[0]->want().empty()) {
          const auto& bt = builders[0]->tree();
          const auto& it0 = items[cur_wave[0]];
          const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
          const int cur_d = static_cast<int>(bt.nodes.size()) - 1;
          const int rem_ext = std::min(item_d[0], 15) - cur_d;
          if (rem_ext > 0 && it0.st && it0.st->base && it0.st->nbase > 0 &&
              (bt.nodes.empty() || eos_tok < 0 || bt.nodes.back().token != eos_tok)) {
            std::vector<int32_t> tail;
            tail.reserve(bt.nodes.size());
            for (const auto& nd : bt.nodes) tail.push_back(nd.token);
            std::vector<int32_t> sfx;
            const int32_t* ex_p = it0.st->tail.empty() ? nullptr : it0.st->tail.data();
            const int ex_n = static_cast<int>(it0.st->tail.size());
            if (find_ngram_suffix_ext(it0.st->base->data(), static_cast<int>(it0.st->nbase),
                                      ex_p, ex_n, tail.data(), static_cast<int>(tail.size()),
                                      eos_tok, mtp_suffix_min_k, 12, rem_ext, sfx) > 0) {
              if (cfgs[0].grammar != nullptr) {
                try {
                  spec::SamplerState gs = *it0.st;
                  for (int32_t t : tail) gs = spec::advance(gs, cfgs[0], t);
                  std::vector<uint32_t> mask_w(static_cast<size_t>((info_.n_vocab + 31) >> 5), 0u);
                  std::vector<int32_t> g_sfx;
                  g_sfx.reserve(sfx.size());
                  for (int32_t st : sfx) {
                    const int32_t m_sz = cfgs[0].grammar->allowed_bits32(
                        gs.grammar_state, info_.n_vocab, mask_w.data(), mask_w.size());
                    if (m_sz != info_.n_vocab || st < 0 || st >= info_.n_vocab) break;
                    if ((mask_w[static_cast<size_t>(st >> 5)] & (1u << (st & 31))) == 0u) break;
                    g_sfx.push_back(st);
                    gs = spec::advance(gs, cfgs[0], st);
                  }
                  sfx = std::move(g_sfx);
                } catch (const std::exception&) {
                  sfx.clear();
                }
              }
              for (int32_t st : sfx) {
                if (builders[0]->done() || builders[0]->want().empty()) break;
                builders[0]->feed({spec::point_mass(st)});
              }
            }
          }
        }

        // Zero-Wait Parallel DMTP-Handoff collection: DMTP ran on aux GPU while Target ran Native MTP steps 1..2!
        // If DMTP independently agreed with Native MTP's T2..T3, extend chain from d=3 up to d=7 at 0.00 ms draft wait!
        if (dmtp_handoff_kicked && !builders[0]->done() && !builders[0]->want().empty()) {
          const auto& bt = builders[0]->tree();
          const auto& it0 = items[cur_wave[0]];
          const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
          const bool use_relax0 = cfgs[0].greedy() && it0.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          const bool has_gram0 = (cfgs[0].grammar != nullptr);
          const int mtp_ext = static_cast<int>(bt.nodes.size()) - 2;  // count of Native MTP tokens after T1 (typically 2: T2, T3)
          if (mtp_ext >= 1) {
            std::vector<int32_t> ext_toks;
            std::vector<float> ext_q;
            if (eng_->dmtp_propose_chain(wave_slots[0], it0.root, dmtp_ho_t1, dmtp_ho_t1_p, item_d[0],
                                         eos_tok, use_relax0, ext_toks, ext_q, nullptr, /*return_all_raw=*/true)) {
              bool agreed = (static_cast<int>(ext_toks.size()) > mtp_ext);
              for (int j = 0; agreed && j < mtp_ext; ++j) {
                if (ext_toks[static_cast<size_t>(j)] != bt.nodes[static_cast<size_t>(2 + j)].token) {
                  agreed = false;
                }
              }
              if (agreed) {
                const double ext_min_p = (dmtp_ext_p_env >= 0.0f)
                                             ? static_cast<double>(dmtp_ext_p_env)
                                             : (use_relax0 ? 0.12 : (cfgs[0].greedy() ? 0.22 : 0.35));
                try {
                  spec::SamplerState gs = it0.st ? *it0.st : spec::SamplerState{};
                  std::vector<uint32_t> mask_w;
                  if (has_gram0) {
                    for (size_t ni = 0; ni < bt.nodes.size(); ++ni) {
                      gs = spec::advance(gs, cfgs[0], bt.nodes[ni].token);
                    }
                    mask_w.assign(static_cast<size_t>((info_.n_vocab + 31) >> 5), 0u);
                  }
                  double cum_p = 1.0;
                  for (size_t m = static_cast<size_t>(mtp_ext); m < ext_toks.size(); ++m) {
                    if (builders[0]->done() || builders[0]->want().empty()) break;
                    const int32_t etok = ext_toks[m];
                    if (etok < 0 || etok >= info_.n_vocab || etok == eos_tok) break;
                    const double pm = (m < ext_q.size()) ? static_cast<double>(std::clamp(ext_q[m], 0.0f, 1.0f)) : 0.0;
                    cum_p *= pm;
                    if (cum_p < ext_min_p) break;
                    if (has_gram0) {
                      const int32_t m_sz = cfgs[0].grammar->allowed_bits32(gs.grammar_state, info_.n_vocab, mask_w.data(), mask_w.size());
                      if (m_sz != info_.n_vocab) break;
                      if ((mask_w[static_cast<size_t>(etok >> 5)] & (1u << (etok & 31))) == 0u) break;
                      gs = spec::advance(gs, cfgs[0], etok);
                    }
                    builders[0]->feed({spec::point_mass(etok)});
                  }
                } catch (const std::exception&) {
                  // Stop DMTP handoff extension cleanly on grammar exception; verify loop reports slot error.
                }
              }
            }
          }
        }

        // Build target verification chains (DFS order = linear chain [0, 1, ..., d])
        std::vector<spec::DraftTree> trees(cur_wb);
        std::vector<ChainVerifyIn> vin(cur_wb);
        std::vector<uint8_t> ver_gpu_shaped(cur_wb, 0);
        std::vector<int> ver_topk(cur_wb, 0);
        std::vector<int> ver_ch_off(cur_wb, 0);
        size_t total_ver_rows = 0;
        for (size_t k = 0; k < cur_wb; ++k) {
          ver_ch_off[k] = static_cast<int>(total_ver_rows);
          total_ver_rows += builders[k]->tree().nodes.size();
        }
        const bool allow_top0_zsum_ver = (total_ver_rows <= 16);
        bool any_vin_logits = false;
        for (size_t k = 0; k < cur_wb; ++k) {
          trees[k] = builders[k]->take();
          // TreeBuilder::feed_deterministic marks the frontier draft node `pruned=true` until a subsequent
          // feed() or budget exhaustion. When we stop drafting early (Adaptive MTP / Suffix / DMTP-Handoff),
          // unprune any finalized linear-chain leaf so verify_tree / verify_relaxed accepts it instead of discarding it!
          for (size_t ni = 1; ni < trees[k].nodes.size(); ++ni) {
            auto& nd = trees[k].nodes[ni];
            if (nd.pruned && nd.parent >= 0 && static_cast<size_t>(nd.parent) < trees[k].nodes.size()) {
              nd.pruned = false;
              nd.kind = spec::ProposalMode::Deterministic;
              auto& par = trees[k].nodes[static_cast<size_t>(nd.parent)];
              if (std::find(par.order.begin(), par.order.end(), nd.id) == par.order.end()) {
                par.order.push_back(nd.id);
              }
              if (std::find(trees[k].inclusion.begin(), trees[k].inclusion.end(), nd.id) == trees[k].inclusion.end()) {
                trees[k].inclusion.push_back(nd.id);
              }
            }
          }
          vin[k].slot = wave_slots[k];
          const auto& it = items[cur_wave[k]];
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          const bool hard_lg_k = (wave_lg_code[k] != 0) && spec::decode_lang_guard_hard(wave_lg_code[k]) &&
                                 !lg_allow_hard_bits_.empty();
          const bool soft_lg_k = (wave_lg_code[k] != 0) && (spec::decode_lang_guard_en_soft(wave_lg_code[k]) > 0.0f);
          vin[k].is_relaxed = use_relax;
          vin[k].tokens.reserve(trees[k].nodes.size());
          for (const auto& nd : trees[k].nodes) vin[k].tokens.push_back(nd.token);
          st_.decode_rows += vin[k].tokens.size();

          const bool want_lp = (it.want_top_logprobs >= 0);
          int vtk = 0;
          if (!want_lp && (fused_mv_done || (fast_greedy[k] && !use_relax))) {
            vin[k].want_logits = false;
          } else if (!want_lp && !soft_lg_k &&
                     can_use_gpu_shaped(cfgs[k], use_relax, false, gpu_topk_enabled_,
                                        allow_top0_zsum_ver, allow_lazy_tail, vtk)) {
            bool shape_ok = true;
            std::vector<LogitShapeRow> shs(trees[k].nodes.size());
            spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
            for (size_t v = 0; v < trees[k].nodes.size(); ++v) {
              try {
                s = spec::advance(s, cfgs[k], trees[k].nodes[v].token);
                build_logit_shape_row(cfgs[k], s, info_.n_vocab, shs[v], hard_lg_k ? &lg_allow_hard_bits_ : nullptr);
              } catch (const std::exception&) {
                shape_ok = false;
                break;
              }
            }
            if (shape_ok) {
              ver_gpu_shaped[k] = 1;
              ver_topk[k] = vtk;
              vin[k].want_logits = false;
              vin[k].top_k = vtk;
              vin[k].shapes = std::move(shs);
            } else {
              vin[k].want_logits = true;
              any_vin_logits = true;
            }
          } else {
            vin[k].want_logits = true;
            any_vin_logits = true;
          }
        }
        if (any_vin_logits) {
          for (size_t k = 0; k < cur_wb; ++k) {
            if (ver_gpu_shaped[k]) {
              ver_gpu_shaped[k] = 0;
              ver_topk[k] = 0;
              vin[k].want_logits = true;
              vin[k].top_k = 0;
              vin[k].shapes.clear();
            }
          }
        }

        std::vector<ChainVerifyOut> vout;
        if (fused_mv_done) {
          for (size_t k = 0; k < cur_wb; ++k) {
            ver_gpu_shaped[k] = (fused_mv_vtk > 0) ? 1 : 0;
            ver_topk[k] = fused_mv_vtk;
          }
          vout = std::move(fused_mv_vout);
        } else {
          eng_->verify_chains(vin, vout);
        }

        // Verify each tree and stage per-slot commits; mutate sampler state, EMA, and DecodeItem outputs
        // ONLY after eng_->commit_chains(commits) succeeds so a recoverable per-slot retry never duplicates history.
        struct PendingCommitApply {
          bool ok = false;
          std::vector<int32_t> acc_draft_toks;
          std::vector<int32_t> out;
          std::vector<serve::TokenLogprob> out_logprobs;
          int drafted = 0;
          int relaxed = 0;
          uint32_t flags = 0;
          float new_ema = 0.0f;
          int d_used = 0;
          int n_acc_total = 1;
          int error_status = 0;
          std::string error_msg;
        };
        std::vector<PendingCommitApply> pending(cur_wb);
        std::vector<ChainCommitIn> commits(cur_wb);
        for (size_t k = 0; k < cur_wb; ++k) {
          auto& it = items[cur_wave[k]];
          const auto& t = trees[k];
          const auto& vo = vout[k];
          const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
          spec::AcceptResult ar;
          try {
            if (use_relax) {
              if (ver_gpu_shaped[k] && !vo.topk.empty()) {
                ar = verify_relaxed_from_topk(
                    t, vo.topk, static_cast<double>(it.relax_r),
                    [&](int32_t tok) { return is_protected_token(tok, it); });
              } else {
                ar = spec::verify_relaxed(
                    t,
                    [&](int32_t v) {
                      std::vector<float> z = vo.logits[static_cast<size_t>(v)];
                      if (wave_lg_code[k] != 0) spec::apply_lang_guard_logits(z, lg_mask_, wave_lg_code[k]);
                      spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                      for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                      spec::apply_mask_and_penalties(z, cfgs[k], s);
                      return z;
                    },
                    static_cast<double>(it.relax_r),
                    std::nullopt,
                    [&](int32_t tok) { return is_protected_token(tok, it); });
              }
              pending[k].relaxed = ar.rejections;
            } else if (fast_greedy[k]) {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                pd[static_cast<size_t>(v)] = spec::point_mass(vo.argmax[static_cast<size_t>(v)]);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            } else if (ver_gpu_shaped[k]) {
              auto fetch_ver_row = [&](int32_t v, std::vector<float>& out_z) {
                spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                for (int32_t i = 0; i <= v; ++i) {
                  s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                }
                const bool had_pen = (static_cast<size_t>(v) < vin[k].shapes.size()) &&
                                     vin[k].shapes[static_cast<size_t>(v)].has_penalties();
                fetch_fallback_masked_row(ver_ch_off[k] + v, cfgs[k], s, wave_lg_code[k], had_pen, out_z);
              };
              if (ver_topk[k] > 0 && allow_lazy_tail && !cfgs[k].greedy() &&
                  cfgs[k].top_k <= 0 && cfgs[k].top_p >= 1.0f && cfgs[k].min_p <= 0.0f) {
                ar = verify_linear_chain_lazy_tail(t, vo.topk, cfgs[k], decs[k], fetch_ver_row);
              } else {
                std::vector<spec::Dist> pd(t.nodes.size());
                ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                  const size_t vi = static_cast<size_t>(v);
                  if (ver_topk[k] == 0) {
                    if (vo.argmax[vi] < 0) fail_request(-1, "sampler: every token is masked");
                    pd[vi] = spec::point_mass(vo.argmax[vi]);
                  } else if (try_make_dist_from_topk_exact(vo.topk[vi], cfgs[k], pd[vi]) != M5TopKDistStatus::Exact) {
                    std::vector<float> full_z;
                    fetch_ver_row(v, full_z);
                    pd[vi] = spec::truncate_softmax(full_z, cfgs[k]);
                  }
                  return pd[vi];
                }, decs[k]);
              }
            } else {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                std::vector<float> z_work;
                const float* z_ptr = vo.logits[static_cast<size_t>(v)].data();
                if (wave_lg_code[k] != 0) {
                  z_work = vo.logits[static_cast<size_t>(v)];
                  spec::apply_lang_guard_logits(z_work, lg_mask_, wave_lg_code[k]);
                  z_ptr = z_work.data();
                }
                pd[static_cast<size_t>(v)] =
                    spec::make_dist(z_ptr, info_.n_vocab, cfgs[k], s);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            }

            auto& pc = pending[k];
            if (it.want_top_logprobs >= 0) {
              spec::SamplerState lp_s = it.st ? *it.st : spec::SamplerState{};
              lp_s = spec::advance(lp_s, cfgs[k], t.nodes[0].token);
              pc.out_logprobs.reserve(ar.tokens.size());
              for (size_t j = 0; j < ar.tokens.size(); ++j) {
                const int32_t v_node = (j == 0) ? 0 : ar.path[j - 1];
                if (static_cast<size_t>(v_node) >= vo.logits.size() ||
                    vo.logits[static_cast<size_t>(v_node)].empty()) {
                  fail_request(wave_slots[k], "mistral5: verify missing logits for logprobs");
                }
                std::vector<float> z_lp = vo.logits[static_cast<size_t>(v_node)];
                if (wave_lg_code[k] != 0) spec::apply_lang_guard_logits(z_lp, lg_mask_, wave_lg_code[k]);
                spec::apply_mask_and_penalties(z_lp, cfgs[k], lp_s);
                pc.out_logprobs.push_back(
                    serve::compute_token_logprob(z_lp.data(), z_lp.size(), ar.tokens[j], it.want_top_logprobs));
                if (j < ar.path.size()) lp_s = spec::advance(lp_s, cfgs[k], ar.tokens[j]);
              }
            }
            pc.ok = true;
            for (int32_t v : ar.path) pc.acc_draft_toks.push_back(t.nodes[static_cast<size_t>(v)].token);

            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1 + static_cast<int>(ar.path.size());
            commits[k].bonus_token = ar.tokens.empty() ? -1 : ar.tokens.back();
            {
              const int n_acc_t = commits[k].n_accept_total;
              const int d_used = std::max(1, t.draft_nodes());
              float ema = slot_ema_tau_[wave_slots[k]];
              if (ema <= 0.0f) ema = 3.0f;
              const float obs = static_cast<float>(n_acc_t);
              if (n_acc_t > d_used) {
                // Full-draft accept burst: boost EMA immediately so depth probes back up to d=3!
                ema = std::max(ema * 0.70f + (obs + 0.8f) * 0.30f, 2.50f);
              } else {
                ema = ema * 0.82f + obs * 0.18f;
              }
              pc.new_ema = ema;
              pc.d_used = t.draft_nodes();
              pc.n_acc_total = n_acc_t;
            }

            pc.out = std::move(ar.tokens);
            pc.drafted = t.draft_nodes();
            pc.flags = check_eos_flags(it, pc.out);
          } catch (const RequestError& re) {
            pending[k].error_status = re.http_status;
            pending[k].error_msg = re.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          } catch (const std::exception& e) {
            pending[k].error_status = 400;
            pending[k].error_msg = e.what();
            commits[k].slot = wave_slots[k];
            commits[k].tokens = vin[k].tokens;
            commits[k].n_accept_total = 1;
          }
        }
        eng_->commit_chains(commits);
        for (size_t k = 0; k < cur_wb; ++k) {
          auto& it = items[cur_wave[k]];
          auto& pc = pending[k];
          if (pc.ok) {
            commit_sampler_state(it.st, cfgs[k], it.root, pc.acc_draft_toks);
            slot_ema_tau_[wave_slots[k]] = pc.new_ema;
            {
              M5AdaptiveMtpState& ast = slot_adapt_mtp_[wave_slots[k]];
              if (used_suffix_jump[k]) {
                ast.suffix_cooldown = (pc.n_acc_total <= 2) ? 2 : 0;
                const bool offload_heavy = (eng_->info().expert_residency < 0.50);
                if (adaptive_mtp_active && pc.n_acc_total > 2) {
                  m5_adaptive_mtp_update(ast, pc.d_used, pc.n_acc_total,
                                         eng_->info().mtp_depth, eng_->info().mtp_max_adaptive_depth, offload_heavy);
                }
              } else {
                const bool offload_heavy = (eng_->info().expert_residency < 0.50);
                if (ast.suffix_cooldown > 0) --ast.suffix_cooldown;
                if (adaptive_mtp_active && forced_jumps[k].empty() && !d2_done[k]) {
                  m5_adaptive_mtp_update(ast, pc.d_used, pc.n_acc_total,
                                         eng_->info().mtp_depth, eng_->info().mtp_max_adaptive_depth, offload_heavy);
                }
              }
            }
            it.relaxed = pc.relaxed;
            it.out = std::move(pc.out);
            it.logprobs = std::move(pc.out_logprobs);
            it.drafted = pc.drafted;
            it.flags = pc.flags;
          } else {
            it.error_status = pc.error_status;
            it.error_msg = std::move(pc.error_msg);
          }
        }
        return;
          } catch (const DeviceFaultError&) {
            throw;
          } catch (const ResourceExhaustedError& re) {
            if (re.slot >= 0) {
              auto it_bad = std::find_if(cur_wave.begin(), cur_wave.end(),
                                         [&](size_t idx) { return items[idx].slot == re.slot; });
              if (it_bad != cur_wave.end()) {
                items[*it_bad].error_status = re.http_status > 0 ? re.http_status : 503;
                items[*it_bad].error_msg = re.what();
                items[*it_bad].out.clear();
                items[*it_bad].logprobs.clear();
                cur_wave.erase(it_bad);
                continue;
              }
            }
            for (size_t idx : cur_wave) {
              items[idx].error_status = re.http_status > 0 ? re.http_status : 503;
              items[idx].error_msg = re.what();
              items[idx].out.clear();
              items[idx].logprobs.clear();
            }
            return;
          } catch (const RequestError& re) {
            if (re.slot >= 0) {
              auto it_bad = std::find_if(cur_wave.begin(), cur_wave.end(),
                                         [&](size_t idx) { return items[idx].slot == re.slot; });
              if (it_bad != cur_wave.end()) {
                items[*it_bad].error_status = re.http_status > 0 ? re.http_status : 400;
                items[*it_bad].error_msg = re.what();
                items[*it_bad].out.clear();
                items[*it_bad].logprobs.clear();
                cur_wave.erase(it_bad);
                continue;
              }
            }
            for (size_t idx : cur_wave) {
              items[idx].error_status = re.http_status > 0 ? re.http_status : 400;
              items[idx].error_msg = re.what();
              items[idx].out.clear();
              items[idx].logprobs.clear();
            }
            return;
          } catch (const std::bad_alloc& ba) {
            for (size_t idx : cur_wave) {
              items[idx].error_status = 503;
              items[idx].error_msg = std::string("mistral5 decode out of host memory: ") + ba.what();
              items[idx].out.clear();
              items[idx].logprobs.clear();
            }
            return;
          } catch (const std::runtime_error& e) {
            try {
              rethrow_m5_classified_error(-1, "verify_chains", e);
            } catch (const DeviceFaultError&) {
              throw;
            } catch (const ResourceExhaustedError& re) {
              for (size_t idx : cur_wave) {
                items[idx].error_status = re.http_status > 0 ? re.http_status : 503;
                items[idx].error_msg = re.what();
                items[idx].out.clear();
              items[idx].logprobs.clear();
              }
              return;
            } catch (const RequestError& re) {
              for (size_t idx : cur_wave) {
                items[idx].error_status = re.http_status > 0 ? re.http_status : 500;
                items[idx].error_msg = re.what();
                items[idx].out.clear();
              items[idx].logprobs.clear();
              }
              return;
            }
          }
         }
        };
        run_spec_wave(std::move(wave_items));
      }
    }

    st_.windows += 1;
    st_.decode_ms += (now_sec() - t0) * 1e3;
    const EngineStats es = eng_->stats();
    st_.misses = es.expert_misses;
    st_.miss_bytes = es.expert_miss_bytes;
    sync_cached_stats_locked(&es);
  }

  serve::SnapshotId snapshot(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const int64_t id = eng_->snapshot_slot(slot);
    if (id >= 0) {
      st_.snapshots += 1;
      st_.snapshot_ms += (now_sec() - t0) * 1e3;
      sync_cached_stats_locked();
    }
    return id;
  }

  bool restore(serve::SnapshotId id, int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(id, slot);
    if (ok) {
      slot_ema_tau_[slot] = 3.0f;
      slot_adapt_mtp_[slot] = M5AdaptiveMtpState{};
      slot_lg_code_.erase(slot);
      st_.restores += 1;
      st_.restore_ms += (now_sec() - t0) * 1e3;
      sync_cached_stats_locked();
    }
    return ok;
  }

  void drop(serve::SnapshotId id) override {
    std::lock_guard<std::mutex> lk(mu_);
    eng_->drop_snapshot(id);
  }

  int snapshot_position(serve::SnapshotId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_->snapshot_position(id);
  }

  serve::PrefixId save_prefix(int slot) override {
    if (!info_.radix_cache) return -1;
    std::lock_guard<std::mutex> lk(mu_);
    const double t0 = now_sec();
    const int64_t sid = eng_->snapshot_slot(slot);
    if (sid < 0) return -1;
    const serve::PrefixId pid = next_prefix_id_++;
    prefix_to_snap_.emplace(pid, sid);
    st_.snapshots += 1;
    st_.snapshot_ms += (now_sec() - t0) * 1e3;
    sync_cached_stats_locked();
    return pid;
  }

  bool restore_prefix(serve::PrefixId id, int slot) override {
    if (!info_.radix_cache) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = prefix_to_snap_.find(id);
    if (it == prefix_to_snap_.end()) return false;
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(it->second, slot);
    if (ok) {
      slot_ema_tau_[slot] = 3.0f;
      slot_adapt_mtp_[slot] = M5AdaptiveMtpState{};
      slot_lg_code_.erase(slot);
      st_.restores += 1;
      st_.restore_ms += (now_sec() - t0) * 1e3;
      sync_cached_stats_locked();
    }
    return ok;
  }

  void drop_prefix(serve::PrefixId id) override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = prefix_to_snap_.find(id);
    if (it == prefix_to_snap_.end()) return;
    const int64_t sid = it->second;
    prefix_to_snap_.erase(it);
    eng_->drop_snapshot(sid);
  }

  int prefix_position(serve::PrefixId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = prefix_to_snap_.find(id);
    if (it == prefix_to_snap_.end()) return -1;
    return eng_->snapshot_position(it->second);
  }

  uint64_t prefix_host_bytes(serve::PrefixId id = -1) const override {
    std::lock_guard<std::mutex> lk(mu_);
    if (id < 0) {
      uint64_t tot = 0;
      for (const auto& [_, sid] : prefix_to_snap_) tot += eng_->snapshot_host_bytes(sid);
      return tot;
    }
    const auto it = prefix_to_snap_.find(id);
    if (it == prefix_to_snap_.end()) return 0;
    return eng_->snapshot_host_bytes(it->second);
  }

  uint64_t prefix_demoted_bytes(serve::PrefixId id) const override { return prefix_host_bytes(id); }

  bool demote_prefix_to_ram(serve::PrefixId id) override {
    (void)id;
    return false;
  }

  bool prefix_in_ram(serve::PrefixId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return prefix_to_snap_.count(id) > 0;
  }

  uint64_t prefix_compat_hash() const override {
    uint64_t mh = 0;
    {
      std::lock_guard<std::mutex> lk(pfx_hash_mu_);
      if (model_pfx_hash_ == 0 && mf_) {
        model_pfx_hash_ = gguf::hash_model_files_content(*mf_);
      }
      mh = model_pfx_hash_;
    }
    uint64_t h = 14695981039346656037ULL ^ (mh * 1099511628211ULL);
    h = (h ^ static_cast<uint64_t>(cached_ei_.kv_mode)) * 1099511628211ULL;
    h = (h ^ static_cast<uint64_t>(info_.n_vocab)) * 1099511628211ULL;
    h = (h ^ static_cast<uint64_t>(info_.max_context)) * 1099511628211ULL;
    {
      std::lock_guard<std::mutex> llk(lora_mu_);
      for (const auto& ad : lora_snapshot_) {
        h = (h ^ ad.content_hash) * 1099511628211ULL;
      }
    }
    return h ? h : 1ULL;
  }

  std::vector<serve::LoraAdapterState> lora_adapters_state() const override {
    std::lock_guard<std::mutex> llk(lora_mu_);
    std::vector<serve::LoraAdapterState> out;
    out.reserve(lora_snapshot_.size());
    for (const auto& ad : lora_snapshot_) {
      out.push_back(serve::LoraAdapterState{ad.name, ad.path, ad.scale, ad.alpha, ad.n_pairs});
    }
    return out;
  }

  std::string lora_json() const override {
    std::vector<lora::AdapterInfo> ads;
    {
      std::lock_guard<std::mutex> llk(lora_mu_);
      ads = lora_snapshot_;
    }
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
    for (size_t i = 0; i < ads.size(); ++i) {
      if (i > 0) out += ",";
      out += std::format("{{\"index\":{},\"name\":\"", i);
      append_escaped(ads[i].name);
      out += std::format("\",\"scale\":{:.6g},\"alpha\":{:.6g},\"tensors\":{}}}",
                         ads[i].scale, ads[i].alpha, ads[i].n_pairs);
    }
    out += "]}";
    return out;
  }

  bool set_lora_scale(const std::string& name_or_idx, float scale) override {
    if (!std::isfinite(scale)) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!eng_->set_lora_scale(name_or_idx, scale)) return false;
    try {
      auto updated = eng_->lora_adapters();
      std::lock_guard<std::mutex> llk(lora_mu_);
      lora_snapshot_ = std::move(updated);
    } catch (...) {
      throw DeviceFaultError(-1, "mistral5: failed to refresh LoRA adapter state after GPU update");
    }
    return true;
  }

  bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out_vec) override {
    out_vec.clear();
    std::lock_guard<std::mutex> lk(mu_);
    if (!eng_) fail("mistral5: backend is sleeping");
    if (tokens.empty()) {
      fail_request(-1, "mistral5: embedding input must not be empty");
    }
    if (static_cast<int>(tokens.size()) > info_.max_context) {
      fail_request(-1, "mistral5: embedding input of {} tokens exceeds max_context ({})",
                   tokens.size(), info_.max_context);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] < 0 || tokens[i] >= info_.n_vocab) {
        fail_request(-1, "mistral5: embedding token {} at index {} outside active vocabulary ({})",
                     tokens[i], i, info_.n_vocab);
      }
    }
    std::string err;
    if (!eng_->compute_embedding(tokens, out_vec, err)) {
      if (err.find("no free backend slot") != std::string::npos) {
        fail_resource(-1, "mistral5: {}", err);
      }
      if (err.find("must not be empty") != std::string::npos ||
          err.find("exceeds max_context") != std::string::npos ||
          err.find("outside active vocabulary") != std::string::npos) {
        fail_request(-1, "mistral5: {}", err);
      }
      fail("mistral5: {}", err.empty() ? "embeddings are not supported by this backend" : err);
    }
    return true;
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(stat_mu_);
    return cached_st_;
  }

  std::string status_json() const override {
    EngineStats es{};
    {
      std::lock_guard<std::mutex> lk(stat_mu_);
      es = cached_es_;
    }
    size_t n_lora = 0;
    {
      std::lock_guard<std::mutex> llk(lora_mu_);
      n_lora = lora_snapshot_.size();
    }
    const uint64_t etau_denom = es.mtp_chains > 0 ? es.mtp_chains : es.mtp_windows;
    const double etau = etau_denom > 0
                            ? 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(etau_denom)
                            : 1.0;
    return std::format(
        "{{\"arch\":\"mistral5\",\"world\":{},\"p2p\":{},\"offloading\":{},\"expert_residency\":{:.4f},"
        "\"kv_mode\":\"{}\",\"radix_cache\":{},\"embeddings\":{},\"lora_adapters\":{},"
        "\"mtp\":{},\"mtp_depth\":{},\"dflash2\":{},\"dflash2_block\":{},\"mtp_etau\":{:.3f},"
        "\"prefill_tokens\":{},\"decode_tokens\":{},\"fused_draft_calls\":{},\"fused_verify_calls\":{},"
        "\"fused_verify_chains\":{},\"fused_fallbacks\":{},\"d2_restore_snapshots\":{},\"d2_restore_fallbacks\":{}}}",
        info_.tp_ep ? cached_ei_.world_size : 1,
        cached_ei_.p2p_nvlink ? "true" : "false",
        info_.offloading ? "true" : "false",
        info_.expert_residency,
        kv_mode_name(cached_ei_.kv_mode),
        info_.radix_cache ? "true" : "false",
        info_.embeddings ? "true" : "false",
        n_lora,
        info_.drafter ? "true" : "false",
        cached_ei_.mtp_depth,
        cached_ei_.has_dflash2 ? "true" : "false",
        cached_ei_.dflash2_block,
        etau,
        es.prefill_tokens,
        es.decode_tokens,
        es.fused_draft_calls,
        es.fused_verify_calls,
        es.fused_verify_chains,
        es.fused_fallbacks,
        es.d2_restore_snapshots,
        es.d2_restore_fallbacks);
  }

 private:
  void sync_cached_stats_locked(const EngineStats* pre_fetched_es = nullptr) {
    const EngineStats es = pre_fetched_es ? *pre_fetched_es : eng_->stats();
    std::lock_guard<std::mutex> slk(stat_mu_);
    cached_st_ = st_;
    cached_es_ = es;
  }
  bool is_protected_token(int32_t tok, const serve::DecodeItem& it) const {
    if (tok < 1000) return true;
    const auto u = static_cast<size_t>(tok);
    if (u < protected_tokens_.size() && protected_tokens_[u] != 0) return true;
    if (std::find(info_.eos.begin(), info_.eos.end(), tok) != info_.eos.end()) return true;
    if (it.stop_tokens &&
        std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tok) != it.stop_tokens->end()) {
      return true;
    }
    return false;
  }

  int32_t effective_slot_lg_code(int slot, const spec::SamplerConfig& cfg) const {
    const auto it = slot_lg_code_.find(slot);
    if (it == slot_lg_code_.end() || it->second == 0) return 0;
    int32_t code = it->second;
    if (cfg.grammar != nullptr) {
      const bool keep_hard = spec::decode_lang_guard_hard(code) &&
                             (lg_mode_ == spec::LangGuardMode::Force) && !lg_mask_.empty();
      code = spec::encode_lang_guard_slot(keep_hard, 0.0f);
    }
    return code;
  }

  const gguf::ModelFiles* mf_ = nullptr;
  Mistral5Config cfg_;
  std::unique_ptr<Mistral5Engine> eng_;
  serve::BackendInfo info_;
  EngineInfo cached_ei_{};
  bool gpu_topk_enabled_ = true;
  spec::LangGuardMode lg_mode_ = spec::LangGuardMode::Off;
  spec::KoEnPenaltyConfig ko_en_cfg_;
  spec::LangGuardMask lg_mask_;
  std::vector<uint32_t> lg_allow_hard_bits_;
  std::map<int, int32_t> slot_lg_code_;
  std::vector<uint8_t> protected_tokens_;
  std::map<int, float> slot_ema_tau_;
  std::map<int, M5AdaptiveMtpState> slot_adapt_mtp_;
  std::map<serve::PrefixId, int64_t> prefix_to_snap_;
  serve::PrefixId next_prefix_id_ = 1;
  mutable std::mutex pfx_hash_mu_;
  mutable uint64_t model_pfx_hash_ = 0;
  mutable std::mutex lora_mu_;
  std::vector<lora::AdapterInfo> lora_snapshot_;
  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  serve::BackendStats st_{};
  serve::BackendStats cached_st_{};
  EngineStats cached_es_{};
};

struct DecodeSeqResult {
  int produced = 0;
  double gen_sec = 0.0;
  bool stopped = false;
};

// Unified decode loop shared by both `vx run` generation and `--bench` (MTP + non-MTP).
// When `stop_ids` is non-null and non-empty, decoding stops immediately upon producing any stop ID
// (retaining the stop ID as the final emitted token, matching `vx_gpu_cmd.cpp` RunLimits).
DecodeSeqResult run_decode_sequence(Mistral5Engine& eng,
                                    const std::vector<int32_t>& prompt,
                                    int max_tokens,
                                    int requested_max_context,
                                    bool use_spec,
                                    bool keep_logits,
                                    const std::vector<int32_t>* stop_ids,
                                    std::vector<int32_t>* out_tokens,
                                    std::vector<std::vector<float>>* out_logits,
                                    int explicit_draft_cap = -1) {
  DecodeSeqResult res;
  if (out_tokens) out_tokens->clear();
  if (out_logits) out_logits->clear();

  const int sl = eng.open_slot();
  if (sl < 0) fail("mistral5: no free slot");
  struct SlotGuard {
    Mistral5Engine& e;
    int slot;
    ~SlotGuard() { e.close_slot(slot); }
  } slot_guard{eng, sl};

  int32_t next_tok = -1;
  if (keep_logits) {
    for (size_t i = 0; i < prompt.size(); ++i) {
      StepOut so;
      eng.decode_batch({StepRowIn{sl, prompt[i], true, 0, {}}}, so);
      next_tok = so.argmax[0];
      if (out_logits) out_logits->push_back(std::move(so.logits[0]));
    }
  } else {
    eng.prefill(sl, prompt, false, nullptr, &next_tok, false, nullptr);
  }

  auto is_stop = [&](int32_t tok) -> bool {
    return stop_ids && !stop_ids->empty() &&
           std::find(stop_ids->begin(), stop_ids->end(), tok) != stop_ids->end();
  };

  const int max_ctx = (requested_max_context > 0)
                          ? std::min(requested_max_context, eng.info().max_context)
                          : eng.info().max_context;
  M5AdaptiveMtpState run_adapt_st{};
  static const bool run_adaptive_mtp_env = m5_adaptive_mtp_enabled_from_env(std::getenv("VX_M5_ADAPTIVE_MTP"));
  const bool run_adaptive_mtp_on =
      run_adaptive_mtp_env && (explicit_draft_cap < 0) && !eng.has_dflash2() && eng.info().has_mtp &&
      (eng.info().mtp_max_adaptive_depth > eng.info().mtp_depth);
  const double tg0 = now_sec();
  while (res.produced < max_tokens) {
    if (is_stop(next_tok)) {
      if (out_tokens) out_tokens->push_back(next_tok);
      ++res.produced;
      res.stopped = true;
      break;
    }

    const int rem_gen = max_tokens - res.produced;
    const int rem_ctx = max_ctx - eng.position(sl);
    if (use_spec && !keep_logits && eng.can_draft(sl) && rem_gen > 1 && rem_ctx >= 2) {
      std::vector<int32_t> chain{next_tok};
      int d = 0;
      bool run_fused_mv = false;
      ChainVerifyOut run_fused_vo{};
      if (eng.has_dmtp()) {
        int max_d2 = std::min({std::max(1, eng.info().dflash2_block - 1), rem_gen - 1, rem_ctx - 1});
        if (explicit_draft_cap >= 0) max_d2 = std::min(max_d2, explicit_draft_cap);
        int mtp_d = std::min({3, eng.info().mtp_depth, rem_gen - 1, rem_ctx - 1});
        if (explicit_draft_cap >= 0) mtp_d = std::min(mtp_d, explicit_draft_cap);
        const int32_t eos_tok = (stop_ids && !stop_ids->empty()) ? (*stop_ids)[0] : -1;
        std::vector<std::vector<float>> dl0;
        std::vector<int32_t> da0;
        if (max_d2 >= 1 && mtp_d >= 1) {
          eng.mtp_draft_batch({sl}, {next_tok}, true, false, dl0, da0);
        }
        const int32_t t1_tok = da0.empty() ? -1 : da0[0];
        if (t1_tok >= 0) {
          chain.push_back(t1_tok);
          const bool kicked = (max_d2 > mtp_d && t1_tok != eos_tok)
                                  ? eng.dmtp_kick_async(sl, next_tok, t1_tok)
                                  : false;
          int32_t cur = t1_tok;
          for (int step = 1; step < mtp_d; ++step) {
            std::vector<std::vector<float>> dl;
            std::vector<int32_t> da2;
            eng.mtp_draft_batch({sl}, {cur}, false, false, dl, da2);
            cur = da2[0];
            chain.push_back(cur);
          }
          const int mtp_ext = static_cast<int>(chain.size()) - 2;
          if (kicked && mtp_ext >= 1) {
            std::vector<int32_t> ext_toks;
            std::vector<float> ext_q;
            if (eng.dmtp_propose_chain(sl, next_tok, t1_tok, 1.0f, max_d2, eos_tok, false, ext_toks, ext_q, nullptr, true)) {
              bool agreed = (static_cast<int>(ext_toks.size()) > mtp_ext);
              for (int j = 0; agreed && j < mtp_ext; ++j) {
                if (ext_toks[static_cast<size_t>(j)] != chain[static_cast<size_t>(2 + j)]) agreed = false;
              }
              if (agreed) {
                double cum_p = 1.0;
                for (size_t m = static_cast<size_t>(mtp_ext); m < ext_toks.size() && static_cast<int>(chain.size()) - 1 < max_d2; ++m) {
                  const int32_t et = ext_toks[m];
                  if (et < 0 || et == eos_tok) break;
                  cum_p *= (m < ext_q.size()) ? static_cast<double>(std::clamp(ext_q[m], 0.0f, 1.0f)) : 0.0;
                  if (cum_p < 0.22) break;
                  chain.push_back(et);
                }
              }
            }
          }
        }
        d = static_cast<int>(chain.size()) - 1;
      } else if (eng.has_dflash2()) {
        int max_d2 = std::min({std::max(1, eng.info().dflash2_block - 1), rem_gen - 1, rem_ctx - 1});
        if (explicit_draft_cap >= 0) max_d2 = std::min(max_d2, explicit_draft_cap);
        if (max_d2 >= 1) {
          DFlash2DraftReq dr{};
          dr.slot = sl;
          dr.root_token = next_tok;
          dr.max_draft = max_d2;
          if (out_tokens && !out_tokens->empty()) {
            dr.hist = out_tokens->data();
            dr.hist_len = static_cast<int>(out_tokens->size());
          }
          dr.eos_token = (stop_ids && !stop_ids->empty()) ? (*stop_ids)[0] : -1;
          dr.allow_suffix = true;
          dr.greedy_unshaped = true;
          std::vector<std::vector<int32_t>> d2_toks;
          std::vector<std::vector<float>> d2_q;
          std::vector<uint8_t> d2_h;
          if (eng.dflash2_draft_batch({dr}, d2_toks, d2_q, d2_h, nullptr) && !d2_h.empty() && d2_h[0]) {
            d = std::min(max_d2, static_cast<int>(d2_toks[0].size()));
            chain.reserve(static_cast<size_t>(d + 1));
            for (int i = 0; i < d; ++i) chain.push_back(d2_toks[0][static_cast<size_t>(i)]);
          }
        }
      } else {
        const bool run_mtp_adapt = m5_mtp_adapt_enabled();
        static const int run_mtp_max_d = [] {
          const char* s = std::getenv("VX_M5_MTP_MAX_D");
          return (s && *s) ? std::clamp(std::atoi(s), 1, 15) : 8;
        }();
        static const float run_mtp_stop_p = [] {
          const char* s = std::getenv("VX_M5_MTP_STOP_P");
          return (s && *s) ? std::clamp(static_cast<float>(std::atof(s)), 0.0f, 1.0f) : 0.30f;
        }();
        static const bool run_suffix_on = [] {
          const char* s = std::getenv("VX_M5_SUFFIX");
          return !s || !*s || std::atoi(s) != 0;
        }();
        static const int run_suffix_min_k = [] {
          const char* s = std::getenv("VX_M5_SUFFIX_MIN_K");
          return (s && *s) ? std::clamp(std::atoi(s), 2, 12) : 6;
        }();
        const int eng_max_d = std::max(eng.info().mtp_depth, eng.info().mtp_max_adaptive_depth);
        int max_tot = std::min({eng_max_d, rem_gen - 1, rem_ctx - 1});
        if (explicit_draft_cap >= 0) max_tot = std::min(max_tot, explicit_draft_cap);
        const int mtp_cap = run_mtp_adapt
                                ? std::min(max_tot, run_mtp_max_d)
                                : (run_adaptive_mtp_on
                                       ? m5_adaptive_mtp_choose_depth(run_adapt_st, max_tot, eng_max_d, true, 1,
                                                                      eng.info().mtp_depth,
                                                                      eng.info().expert_residency < 0.50)
                                       : std::min(max_tot, std::min(3, eng.info().mtp_depth)));
        const int32_t eos_tok = (stop_ids && !stop_ids->empty()) ? (*stop_ids)[0] : -1;
        chain.reserve(static_cast<size_t>(max_tot + 1));

        bool run_draft_done = false;
        bool run_used_suffix = false;
        // 0.00 ms lossless trailing n-gram suffix jump on strong verbatim k>=6-gram matches!
        if (!run_mtp_adapt && run_suffix_on && max_tot >= 3 && run_adapt_st.suffix_cooldown <= 0) {
          std::vector<int32_t> sfx;
          const int32_t* gptr = (out_tokens && !out_tokens->empty()) ? out_tokens->data() : nullptr;
          const int glen = out_tokens ? static_cast<int>(out_tokens->size()) : 0;
          if (find_ngram_suffix_ext(prompt.data(), static_cast<int>(prompt.size()), gptr, glen,
                                    &next_tok, 1, eos_tok, run_suffix_min_k, 12, max_tot, sfx) >= 3) {
            for (int32_t st_tok : sfx) chain.push_back(st_tok);
            d = static_cast<int>(chain.size()) - 1;
            run_draft_done = true;
            run_used_suffix = true;
          }
        }
        if (!run_draft_done && !run_mtp_adapt && mtp_cap >= 1) {
          std::vector<int32_t> f_toks;
          if (eng.mtp_chain_and_verify_greedy(sl, next_tok, mtp_cap, 0, f_toks, run_fused_vo)) {
            for (int32_t tk : f_toks) chain.push_back(tk);
            d = static_cast<int>(chain.size()) - 1;
            run_fused_mv = true;
            run_draft_done = true;
          } else if (eng.mtp_draft_chain_greedy(sl, next_tok, mtp_cap, f_toks, nullptr)) {
            // Wave 6C-1 Fast Path A2: 1-Graph GPU-Fused Greedy MtpChain on 2-server RemoteAux (9x V100)!
            for (int32_t tk : f_toks) chain.push_back(tk);
            d = static_cast<int>(chain.size()) - 1;
            run_draft_done = true;
          }
        }
        int32_t cur = next_tok;
        double cum_p = 1.0;
        bool jumped = false;
        for (int step = 0; !run_fused_mv && !run_draft_done && step < mtp_cap; ++step) {
          std::vector<std::vector<float>> dl;
          std::vector<int32_t> da;
          std::vector<float> dp;
          eng.mtp_draft_batch({sl}, {cur}, step == 0, false, dl, da, run_mtp_adapt ? &dp : nullptr);
          cur = da[0];
          chain.push_back(cur);
          if (cur < 0 || (eos_tok >= 0 && cur == eos_tok)) break;
          if (run_mtp_adapt && step == 0 && run_suffix_on && max_tot > 2) {
            std::vector<int32_t> sfx;
            const int32_t* gptr = (out_tokens && !out_tokens->empty()) ? out_tokens->data() : nullptr;
            const int glen = out_tokens ? static_cast<int>(out_tokens->size()) : 0;
            if (find_ngram_suffix_ext(prompt.data(), static_cast<int>(prompt.size()), gptr, glen,
                                      chain.data(), static_cast<int>(chain.size()),
                                      eos_tok, 4, 12, max_tot - 1, sfx) >= 2) {
              for (int32_t st : sfx) chain.push_back(st);
              jumped = true;
              break;
            }
          }
          if (run_mtp_adapt) {
            const double p_s = !dp.empty() ? static_cast<double>(std::clamp(dp[0], 0.0f, 1.0f)) : 1.0;
            cum_p *= p_s;
            if (cum_p < static_cast<double>(run_mtp_stop_p)) break;
          }
        }
        if (!run_fused_mv && !run_draft_done && run_mtp_adapt && run_suffix_on && !jumped &&
            static_cast<int>(chain.size()) - 1 < max_tot &&
            (eos_tok < 0 || chain.back() != eos_tok)) {
          std::vector<int32_t> sfx;
          const int32_t* gptr = (out_tokens && !out_tokens->empty()) ? out_tokens->data() : nullptr;
          const int glen = out_tokens ? static_cast<int>(out_tokens->size()) : 0;
          const int rem_ext = max_tot - (static_cast<int>(chain.size()) - 1);
          if (find_ngram_suffix_ext(prompt.data(), static_cast<int>(prompt.size()), gptr, glen,
                                    chain.data(), static_cast<int>(chain.size()),
                                    eos_tok, 4, 12, rem_ext, sfx) > 0) {
            for (int32_t st : sfx) chain.push_back(st);
          }
        }
        d = static_cast<int>(chain.size()) - 1;
        if (run_used_suffix) {
          // Track cooldown in run_adapt_st right after verify below via negative marker? Better: handled below!
          run_adapt_st.suffix_cooldown = -1;  // sentinel: suffix jump used this round
        }
      }
      std::vector<ChainVerifyOut> vo;
      if (run_fused_mv) {
        vo.push_back(std::move(run_fused_vo));
      } else {
        eng.verify_chains({ChainVerifyIn{sl, chain, false, 0, {}, false}}, vo);
      }
      int n_acc_drafts = 0;
      for (int step = 0; step < d; ++step) {
        if (vo[0].argmax[static_cast<size_t>(step)] == chain[static_cast<size_t>(step + 1)]) {
          ++n_acc_drafts;
        } else {
          break;
        }
      }
      int n_emit = 0;
      bool hit_stop = false;
      for (int j = 0; j <= n_acc_drafts && res.produced + n_emit < max_tokens; ++j) {
        const int32_t tok = chain[static_cast<size_t>(j)];
        if (out_tokens) out_tokens->push_back(tok);
        ++n_emit;
        if (is_stop(tok)) {
          hit_stop = true;
          break;
        }
      }
      const int n_commit = std::max(1, n_emit);
      const bool done_gen = hit_stop || (res.produced + n_emit >= max_tokens);
      const int32_t bonus_tok = vo[0].argmax[static_cast<size_t>(n_commit - 1)];
      eng.commit_chains({{sl, chain, n_commit, done_gen ? -1 : bonus_tok}});
      {
        const int n_acc_t = 1 + n_acc_drafts;
        if (run_adapt_st.suffix_cooldown < 0) {
          run_adapt_st.suffix_cooldown = (n_acc_t <= 2) ? 2 : 0;
          const bool offload_heavy = (eng.info().expert_residency < 0.50);
          if (run_adaptive_mtp_on && n_acc_t > 2) {
            m5_adaptive_mtp_update(run_adapt_st, d, n_acc_t,
                                   eng.info().mtp_depth, eng.info().mtp_max_adaptive_depth, offload_heavy);
          }
        } else {
          const bool offload_heavy = (eng.info().expert_residency < 0.50);
          if (run_adapt_st.suffix_cooldown > 0) --run_adapt_st.suffix_cooldown;
          if (run_adaptive_mtp_on) {
            m5_adaptive_mtp_update(run_adapt_st, d, n_acc_t,
                                   eng.info().mtp_depth, eng.info().mtp_max_adaptive_depth, offload_heavy);
          }
        }
      }
      res.produced += n_emit;
      if (hit_stop) {
        res.stopped = true;
        break;
      }
      next_tok = bonus_tok;
    } else {
      if (out_tokens) out_tokens->push_back(next_tok);
      ++res.produced;
      if (res.produced < max_tokens) {
        if (eng.position(sl) >= max_ctx) {
          fail("mistral5: context limit ({}) exceeded before completing requested {} tokens "
               "(prompt={}, generated={})",
               max_ctx, max_tokens, prompt.size(), res.produced);
        }
        StepOut so;
        eng.decode_batch({StepRowIn{sl, next_tok, keep_logits, 0, {}}}, so);
        next_tok = so.argmax[0];
        if (keep_logits && out_logits) out_logits->push_back(std::move(so.logits[0]));
      }
    }
  }
  res.gen_sec = now_sec() - tg0;
  return res;
}

}  // namespace

size_t required_context_for_generation(size_t prompt_len, int gen_tokens) {
  if (gen_tokens <= 1) return prompt_len;
  const size_t extra = static_cast<size_t>(gen_tokens - 1);
  if (prompt_len > std::numeric_limits<size_t>::max() - extra) {
    return std::numeric_limits<size_t>::max();
  }
  return prompt_len + extra;
}

void validate_mistral5_run_context(size_t prompt_len, int max_context, int gen_tokens,
                                   bool has_stop_ids, bool is_bench) {
  if (max_context < 1) {
    fail("mistral5: --max-context {} must be >= 1", max_context);
  }
  const size_t ctx = static_cast<size_t>(max_context);
  if (prompt_len > ctx) {
    fail("mistral5: prompt length ({}) exceeds --max-context ({})", prompt_len, max_context);
  }
  const size_t req = required_context_for_generation(prompt_len, gen_tokens);
  if (is_bench) {
    if (req > ctx) {
      fail("mistral5: --bench {} with prompt length {} requires context >= {}, exceeds --max-context {}",
           gen_tokens, prompt_len, req, max_context);
    }
  } else if (!has_stop_ids && req > ctx) {
    fail("mistral5: --gen {} with prompt length {} requires context >= {}, exceeds --max-context {}",
         gen_tokens, prompt_len, req, max_context);
  }
}

Mistral5Config parse_mistral5_config(const std::map<std::string, std::string>& o,
                                     int default_slots, int default_ctx, int default_draft_depth,
                                     std::string* resolved_mode_label,
                                     bool probe_devices,
                                     bool* out_kv_explicit) {
  Opt norm = o;
  plan::normalize_cli_gpu_selection_opts(norm);

  Mistral5Config c;
  c.kv_ram_policy = plan::resolve_cli_kv_ram(norm);
  if (has_opt(norm, "kv-ram-gb")) {
    c.kv_ram_gb_explicit = true;
    if (auto parsed = tier::parse_optional_gb_or_auto(get_opt(norm, "kv-ram-gb"), "--kv-ram-gb")) {
      c.kv_ram_gb = *parsed;
      if (c.kv_ram_gb == 0.0) {
        if (has_opt(norm, "kv-ram") && c.kv_ram_policy == KvRamPolicy::ForceOn) {
          fail("mistral5: conflicting --kv-ram=1 and --kv-ram-gb 0");
        }
        c.kv_ram_policy = KvRamPolicy::ForceOff;
      } else {
        if (has_opt(norm, "kv-ram") && c.kv_ram_policy == KvRamPolicy::ForceOff) {
          fail("mistral5: conflicting --kv-ram=0 and --kv-ram-gb {}", c.kv_ram_gb);
        }
        c.kv_ram_policy = KvRamPolicy::ForceOn;
      }
    } else {
      c.kv_ram_gb = -1.0;
    }
  } else if (const auto ekg = platform::env_utf8("VX_KV_RAM_GB"); ekg && !cli::trim_ascii(*ekg).empty()) {
    if (auto parsed = tier::parse_optional_gb_or_auto(*ekg, "VX_KV_RAM_GB")) {
      if (*parsed == 0.0) {
        if (!(has_opt(norm, "kv-ram") && c.kv_ram_policy == KvRamPolicy::ForceOn)) {
          c.kv_ram_gb = 0.0;
          c.kv_ram_policy = KvRamPolicy::ForceOff;
        }
      } else {
        if (c.kv_ram_policy != KvRamPolicy::ForceOff) {
          c.kv_ram_gb = *parsed;
          c.kv_ram_policy = KvRamPolicy::ForceOn;
        }
      }
    }
  }
  c.kv_ram = (c.kv_ram_policy == KvRamPolicy::ForceOn);
  if (const auto ep = platform::env_utf8("VX_KV_POOL_PAGES"); ep && !cli::trim_ascii(*ep).empty()) {
    const int64_t v = cli::parse_strict_i64(*ep, "VX_KV_POOL_PAGES");
    if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
      fail("mistral5: VX_KV_POOL_PAGES {}: expected >= 0", v);
    }
    c.kv_pool_pages = static_cast<int32_t>(v);
    c.kv_pool_pages_set = true;
  }
  if (const auto erp = platform::env_utf8("VX_KV_RAM_PAGES"); erp && !cli::trim_ascii(*erp).empty()) {
    const int64_t v = cli::parse_strict_i64(*erp, "VX_KV_RAM_PAGES");
    if (v < 0 || v > std::numeric_limits<int32_t>::max()) {
      fail("mistral5: VX_KV_RAM_PAGES {}: expected >= 0", v);
    }
    if (v > 0) {
      c.kv_ram_pages = static_cast<int32_t>(v);
      c.kv_ram_pages_set = true;
    }
  }
  if (const auto eb = platform::env_utf8("VX_KV_BUDGET_MB"); eb && !cli::trim_ascii(*eb).empty()) {
    const double mb = cli::parse_strict_double(*eb, "VX_KV_BUDGET_MB");
    if (mb < 0.0 || mb > 1e9) fail("mistral5: VX_KV_BUDGET_MB {}: expected >= 0", mb);
    c.kv_vram_mb = static_cast<int64_t>(std::llround(mb));
  }
  c.devices = parse_device_list(norm, probe_devices);
  c.max_requests = has_opt(norm, "max-requests") ? cli::parse_strict_int(get_opt(norm, "max-requests"), "--max-requests")
                   : (has_opt(norm, "slots") ? cli::parse_strict_int(get_opt(norm, "slots"), "--slots") : default_slots);
  if (c.max_requests < 1 || c.max_requests > 4096) {
    fail("mistral5: --max-requests {}: expected in [1, 4096]", c.max_requests);
  }
  const bool has_num_mctx = has_opt(norm, "max-context") && !is_auto_kw(get_opt(norm, "max-context"));
  const bool has_num_ctx = has_opt(norm, "ctx") && !is_auto_kw(get_opt(norm, "ctx"));
  c.max_context_explicit = (has_num_mctx || has_num_ctx);
  const bool ctx_auto_req =
      !has_num_mctx && !has_num_ctx &&
      (flag_on(norm, "ctx-auto") ||
       (has_opt(norm, "max-context") && is_auto_kw(get_opt(norm, "max-context"))) ||
       (has_opt(norm, "ctx") && is_auto_kw(get_opt(norm, "ctx"))));
  if (has_num_mctx) {
    c.max_context = cli::parse_strict_int(get_opt(norm, "max-context"), "--max-context");
  } else if (has_num_ctx) {
    c.max_context = cli::parse_strict_int(get_opt(norm, "ctx"), "--ctx");
  } else if (ctx_auto_req && probe_devices) {
    uint64_t min_avail = 0, min_phys = 0;
    probe::Result pr;
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    probe::probe_gpus(pr, po);
    for (int dev : c.devices) {
      for (const auto& g : pr.gpus) {
        if (g.index == dev && g.error.empty()) {
          const uint64_t b = plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, dev);
          if (b > 0) min_avail = (min_avail == 0) ? b : std::min(min_avail, b);
          if (g.vram_total > 0) min_phys = (min_phys == 0) ? g.vram_total : std::min(min_phys, g.vram_total);
          break;
        }
      }
    }
    c.max_context = choose_mistral5_vtq_auto_ctx(min_avail, min_phys, std::max<size_t>(1, c.devices.size()),
                                                 c.max_requests, 0, c.kv_ram_policy);
    std::fprintf(stderr,
                 "[mistral5] --ctx auto selected max_context=%d (usable_vram=%.2f GB/GPU, slots=%d, devs=%zu)\n",
                 c.max_context, static_cast<double>(min_avail) / 1e9, c.max_requests, c.devices.size());
  } else {
    c.max_context = default_ctx;
  }
  if (c.max_context < 2) fail("mistral5: --max-context {}: expected >= 2", c.max_context);
  if (has_opt(norm, "max-rows")) {
    c.max_rows = cli::parse_strict_int(get_opt(norm, "max-rows"), "--max-rows");
    if (c.max_rows < 1 || c.max_rows > 65536) fail("mistral5: --max-rows {}: expected in [1, 65536]", c.max_rows);
  }
  if (has_opt(norm, "chunk")) {
    c.prefill_chunk = cli::parse_strict_int(get_opt(norm, "chunk"), "--chunk");
    if (c.prefill_chunk < 1) fail("mistral5: --chunk {}: expected >= 1", c.prefill_chunk);
    c.prefill_chunk = std::clamp(c.prefill_chunk, 64, 4096);
    c.prefill_chunk_explicit = true;
  }
  if (has_opt(norm, "expert-vram-gb")) {
    c.expert_vram_gb = cli::parse_strict_double(get_opt(norm, "expert-vram-gb"), "--expert-vram-gb");
    if (c.expert_vram_gb > 1e6) fail("mistral5: --expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
  }
  if (has_opt(norm, "vram-margin-gb")) {
    c.vram_margin_gb = cli::parse_strict_double(get_opt(norm, "vram-margin-gb"), "--vram-margin-gb");
    if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6) {
      fail("mistral5: --vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
    }
  }
  if (has_opt(norm, "load-threads")) {
    c.load_threads = cli::parse_strict_int(get_opt(norm, "load-threads"), "--load-threads");
    if (c.load_threads < 0) fail("mistral5: --load-threads {}: expected >= 0", c.load_threads);
  }
  if (has_opt(norm, "drafter")) c.drafter_path = get_opt(norm, "drafter");
  else if (has_opt(norm, "mtp")) c.drafter_path = get_opt(norm, "mtp");
  c.remote_aux = resolve_m5_remote_aux_spec(
      has_opt(norm, "remote-aux") ? get_opt(norm, "remote-aux") : std::string{},
      has_opt(norm, "aux-peer") ? get_opt(norm, "aux-peer") : std::string{},
      platform::env_utf8("VX_M5_REMOTE_AUX"));
  c.pp_peer = resolve_m5_pp_peer_spec(
      has_opt(norm, "pp-peer") ? get_opt(norm, "pp-peer") : std::string{},
      platform::env_utf8("VX_M5_PP_PEER"));
  if (has_opt(norm, "parallel")) {
    std::string pm = get_opt(norm, "parallel");
    for (char& ch : pm) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (pm == "pp") {
      c.pp_enable = true;
    } else if (pm == "pp-pure" || pm == "pp_pure" || pm == "pure-pp" || pm == "pure_pp") {
      c.pp_enable = true;
      c.pp_pure_1gpu = true;
    }
  }
  if (!c.pp_peer.empty()) {
    c.pp_enable = true;
  }
  if (c.pp_enable && !c.remote_aux.empty()) {
    fail("mistral5: --pp-peer / --parallel pp cannot be combined with --remote-aux");
  }

  // Reuse canonical --draft parser (supports "auto" and non-negative integer; rejects invalid tokens).
  c.draft_depth = default_draft_depth;
  c.draft_depth_explicit = false;
  if (has_opt(norm, "draft")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, std::max(15, default_draft_depth));
      c.draft_depth_explicit = true;
    }
  } else if (has_opt(norm, "draft-depth")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft-depth"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, std::max(15, default_draft_depth));
      c.draft_depth_explicit = true;
    }
  }
  const bool no_draft = flag_on(norm, "no-spec") || flag_on(norm, "no-mtp") || flag_on(norm, "no-drafter");
  if (no_draft || c.draft_depth == 0) {
    c.draft_depth = 0;
    c.draft_depth_explicit = true;
    if (no_draft) c.drafter_path = "none";
  }

  // Reuse canonical --mode / --opt-in / --disable / --reproducible parser.
  const kern::Selection sel = serve::build_serve_selection(norm);
  if (sel.mode == kern::Mode::Exact) {
    c.exact_mode = true;
    c.reproducible = true;
  } else if (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance) {
    c.reproducible = true;
  }
  if (resolved_mode_label) {
    if (sel.mode == kern::Mode::Exact) {
      *resolved_mode_label = sel.lossless_preset ? "lossless" : "exact";
    } else if (sel.mode == kern::Mode::Reproducible || sel.require_batch_invariance) {
      *resolved_mode_label = "reproducible";
    } else if (sel.fast_preset) {
      *resolved_mode_label = "fast";
    } else {
      *resolved_mode_label = "default";
    }
  }

  // Reuse canonical --kv policy resolver; explicitly reject KV modes unsupported by mistral5 before engine creation.
  std::optional<KvMode> cli_kv;
  bool cli_kv_was_set = false;
  if (has_opt(norm, "kv")) {
    const std::string kv_raw = get_opt(norm, "kv");
    if (!kv_mode_is_auto(kv_raw)) {
      cli_kv = parse_kv_mode(kv_raw);
      if (!cli_kv.has_value()) {
        fail("mistral5: unknown --kv mode '{}' (supported: f16, f32, i8, k16v8, auto)", kv_raw);
      }
      if (!kv_mode_supported_for_mistral5(*cli_kv)) {
        fail("mistral5: --kv {} is not supported (supported: f16, f32, i8, k16v8, auto)", kv_raw);
      }
      cli_kv_was_set = true;
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  if (!kv_mode_supported_for_mistral5(rkv.mode)) {
    fail("mistral5: KV mode '{}' is not supported (supported: f16, f32, i8, k16v8, auto)", kv_mode_name(rkv.mode));
  }
  c.kv_mode = rkv.mode;
  if (out_kv_explicit) *out_kv_explicit = rkv.is_explicit;

  if (has_opt(norm, "lora")) {
    const std::string lora_raw = get_opt(norm, "lora");
    if (!cli::trim_ascii(lora_raw).empty()) {
      for (const auto& sp : split_str(lora_raw, ',')) {
        const std::string t(cli::trim_ascii(sp));
        if (t.empty()) continue;
        (void)lora::parse_lora_spec(t);
        c.lora_specs.push_back(t);
      }
      if (c.lora_specs.empty()) {
        fail("mistral5: --lora requires at least one adapter path");
      }
    }
  }

  c.timing = flag_on(norm, "timing");
  c.trace_layers = flag_on(norm, "trace");
  return c;
}

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes) {
  return std::make_unique<Mistral5GpuBackend>(mf, mb, opt, notes);
}

int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt) {
  const auto rlist = platform::env_utf8("VX_M5_REPLAY_MTPHID_LIST");
  const bool replay_on = (rlist && !rlist->empty());
  int default_ctx = replay_on ? 2048 : 1024;
  if (replay_on && !has_opt(opt, "ctx") && !has_opt(opt, "max-context")) {
    // Auto-size replay context from D2TAP02 file headers so long prompts (>=2048) never truncate silently.
    std::ifstream lf(platform::utf8_path(*rlist));
    if (lf.good()) {
      const int model_ctx_cap = (mb.hp.ctx_train > 0) ? mb.hp.ctx_train : 262144;
      for (std::string line; std::getline(lf, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::ifstream tf(platform::utf8_path(line), std::ios::binary);
        if (!tf.good()) continue;
        char magic[8] = {};
        int32_t hdr[6] = {};
        tf.read(magic, 8);
        tf.read(reinterpret_cast<char*>(hdr), 24);
        if (!tf.good() || std::memcmp(magic, "D2TAP02", 7) != 0) continue;
        const int total_taps = hdr[3];
        const int total_tokens = hdr[4];
        if (total_taps >= 2 && total_taps <= model_ctx_cap && total_tokens >= 3 && total_tokens <= model_ctx_cap) {
          const int need = std::min(model_ctx_cap, std::max(total_taps, total_tokens) + 1);
          default_ctx = std::max(default_ctx, need);
        }
      }
    }
  }
  Mistral5Config c = config_from_opts(opt, replay_on ? 1 : 4, default_ctx, replay_on ? 1 : 0);
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());
  return eng.run_kcheck();
}

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  std::vector<std::string> files = has_opt(opt, "prompts") ? split_str(get_opt(opt, "prompts"), ',') : std::vector<std::string>{};
  if (has_opt(opt, "prompts-list")) {
    std::ifstream lf(platform::utf8_path(get_opt(opt, "prompts-list")));
    if (!lf) fail("mistral5: cannot read --prompts-list '{}'", get_opt(opt, "prompts-list"));
    for (std::string line; std::getline(lf, line);) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty() && line[0] != '#') files.push_back(line);
    }
  }
  if (files.empty()) fail("usage: vx run <mistral5.gguf> --prompts FILE[,FILE..] [--gen N] [--bench N] [options]");

  struct Seq {
    std::string name;
    std::vector<int32_t> prompt;
    std::vector<int32_t> gen;
    std::vector<std::vector<float>> logits;
  };
  std::vector<Seq> seqs;
  size_t longest = 0;
  for (const auto& f : files) {
    Seq s;
    s.name = f;
    s.prompt = read_token_file(f);
    if (s.prompt.empty()) fail("mistral5: prompt '{}' has no tokens", f);
    longest = std::max(longest, s.prompt.size());
    seqs.push_back(std::move(s));
  }

  if (flag_on(opt, "check-invariance")) {
    fail("mistral5: vx run --check-invariance is not yet implemented for mistral5");
  }
  if (has_opt(opt, "kl-dump")) {
    fail("mistral5: vx run --kl-dump is not yet implemented for mistral5");
  }
  if (has_opt(opt, "dump-kv")) {
    fail("mistral5: vx run --dump-kv is not yet implemented for mistral5");
  }

  std::vector<int32_t> stop_ids;
  if (has_opt(opt, "stop-ids")) {
    for (const auto& tok : split_str(get_opt(opt, "stop-ids"), ',')) {
      const int64_t sid = cli::parse_strict_i64(tok, "--stop-ids");
      if (sid < std::numeric_limits<int32_t>::min() || sid > std::numeric_limits<int32_t>::max()) {
        fail("mistral5: --stop-ids {}: out of int32 range", sid);
      }
      stop_ids.push_back(static_cast<int32_t>(sid));
    }
  }
  size_t max_active = SIZE_MAX;
  if (has_opt(opt, "max-active")) {
    const int64_t ma = cli::parse_strict_i64(get_opt(opt, "max-active"), "--max-active");
    if (ma < 1 || ma > 4096) fail("mistral5: --max-active must be in [1, 4096], got {}", ma);
    max_active = static_cast<size_t>(ma);
  }

  const int gen = has_opt(opt, "gen") ? cli::parse_strict_int(get_opt(opt, "gen"), "--gen") : 32;
  if (gen < 0) fail("mistral5: --gen must be >= 0, got {}", gen);
  const bool has_bench = has_opt(opt, "bench");
  const int bench_n = has_bench ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench") : 0;
  if (bench_n < 0) fail("mistral5: --bench must be >= 0, got {}", bench_n);
  const int reps = has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : 1;
  if (has_bench && reps < 1) fail("mistral5: --reps must be >= 1, got {}", reps);

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  const int default_draft = keep ? 0 : (m5_mtp_adapt_enabled() ? 15 : (mb.hp.mtp_depth > 0 ? mb.hp.mtp_depth : 3));
  const int default_slots =
      max_active != SIZE_MAX ? static_cast<int>(max_active) : std::max<int>(2, static_cast<int>(seqs.size()));
  const int default_ctx = static_cast<int>(longest) + std::max({gen, bench_n, 256}) + 64;

  const bool skip_gen_loop = has_bench && gen == 0 && !keep && !has_opt(opt, "tokens-out");
  Mistral5Config c = config_from_opts(opt, default_slots, default_ctx, default_draft);
  if (!skip_gen_loop) {
    for (const auto& sq : seqs) {
      validate_mistral5_run_context(sq.prompt.size(), c.max_context, gen, !stop_ids.empty(), false);
    }
  }
  if (has_bench) {
    validate_mistral5_run_context(seqs[0].prompt.size(), c.max_context, bench_n, false, true);
  }
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool use_spec = (eng.info().has_mtp || eng.info().has_dflash2) && c.draft_depth > 0 && !keep;
  const int explicit_draft_cap = c.draft_depth_explicit ? c.draft_depth : -1;
  const double t_all0 = now_sec();
  double gen_sec = 0.0;
  size_t gen_toks = 0;

  if (!skip_gen_loop) {
    const std::vector<int32_t>* stops_ptr = stop_ids.empty() ? nullptr : &stop_ids;
    for (auto& sq : seqs) {
      const DecodeSeqResult dr = run_decode_sequence(
          eng, sq.prompt, gen, c.max_context, use_spec, keep, stops_ptr, &sq.gen, keep ? &sq.logits : nullptr,
          explicit_draft_cap);
      gen_sec += dr.gen_sec;
      gen_toks += sq.gen.size();
    }
  }

  const double total_sec = now_sec() - t_all0;
  const EngineStats es = eng.stats();
  std::printf("run: %zu prompt(s), %.2f s; generation %zu tokens in %.3f s = %.2f tok/s",
              seqs.size(), total_sec, gen_toks, gen_sec, gen_sec > 0.0 ? gen_toks / gen_sec : 0.0);
  if (es.mtp_chains > 0 || es.mtp_windows > 0) {
    const uint64_t etau_denom = es.mtp_chains > 0 ? es.mtp_chains : es.mtp_windows;
    const double etau = 1.0 + static_cast<double>(es.mtp_accepted) / static_cast<double>(etau_denom);
    if (eng.info().has_dflash2) {
      std::printf(" (%s B=%d E[tau]=%.2f accept=%llu/%llu)",
                  eng.info().is_dmtp ? "DMTP" : "DFlash2",
                  eng.info().dflash2_block, etau,
                  static_cast<unsigned long long>(es.mtp_accepted),
                  static_cast<unsigned long long>(es.mtp_drafted));
    } else {
      std::printf(" (MTP depth=%d E[tau]=%.2f accept=%llu/%llu)",
                  eng.info().mtp_depth, etau,
                  static_cast<unsigned long long>(es.mtp_accepted),
                  static_cast<unsigned long long>(es.mtp_drafted));
    }
  }
  std::printf("\n");

  for (const auto& sq : seqs) {
    std::string g;
    for (int32_t id : sq.gen) g += std::format("{},", id);
    std::printf("  %s: prompt %zu, gen [%s]\n", sq.name.c_str(), sq.prompt.size(), g.c_str());
  }

  if (has_opt(opt, "tokens-out")) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const std::string p = std::format("{}.{}.tok", get_opt(opt, "tokens-out"), i);
      std::ofstream f(platform::utf8_path(p));
      if (!f) fail("mistral5: cannot write '{}'", p);
      for (size_t k = 0; k < seqs[i].prompt.size(); ++k) f << (k ? "," : "") << seqs[i].prompt[k];
      for (int32_t id : seqs[i].gen) f << "," << id;
      f << "\n";
      f.flush();
      if (!f.good()) fail("mistral5: write error on '{}'", p);
      f.close();
      if (f.fail()) fail("mistral5: close error on '{}'", p);
    }
  }

  if (has_opt(opt, "logits-out")) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
      std::ofstream f(platform::utf8_path(p), std::ios::binary);
      if (!f) fail("mistral5: cannot write '{}'", p);
      for (const auto& r : seqs[i].logits) {
        f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * sizeof(float)));
      }
      f.flush();
      if (!f.good()) fail("mistral5: write error on '{}'", p);
      f.close();
      if (f.fail()) fail("mistral5: close error on '{}'", p);
    }
  }

  int fails = 0;
  if (has_opt(opt, "kl-ref")) {
    const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
    if (refs.size() != seqs.size()) fail("mistral5: --kl-ref needs one file per prompt");
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("mistral5: cannot read '{}'", refs[i]);
      const size_t V = seqs[i].logits.empty() ? 0 : seqs[i].logits[0].size();
      std::vector<float> rb(V);
      double sum = 0.0, mx = 0.0;
      size_t n = 0, agree = 0;
      for (size_t p = 0; p < seqs[i].logits.size(); ++p) {
        if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * sizeof(float)))) break;
        const KlMetric k = compute_kl(rb.data(), seqs[i].logits[p].data(), V);
        sum += k.kl;
        mx = std::max(mx, k.kl);
        ++n;
        if (k.am == k.ar) ++agree;
      }
      const bool ok = n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
      fails += !ok;
      std::printf("%s kl-ref %s: %zu pos, KL mean %.3g max %.3g, argmax %zu/%zu\n",
                  ok ? "ok  " : "FAIL", refs[i].c_str(), n, n ? sum / static_cast<double>(n) : 0.0, mx, agree, n);
    }
  }

  if (has_bench) {
    double best_tps = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
      eng.reset_stats();
      const DecodeSeqResult br = run_decode_sequence(
          eng, seqs[0].prompt, bench_n, c.max_context, use_spec, false, nullptr, nullptr, nullptr,
          explicit_draft_cap);
      if (br.produced != bench_n) {
        fail("mistral5: bench produced {}/{} tokens under --max-context {}",
             br.produced, bench_n, std::min(c.max_context, eng.info().max_context));
      }
      const double tps = br.gen_sec > 0.0 ? static_cast<double>(br.produced) / br.gen_sec : 0.0;
      best_tps = std::max(best_tps, tps);
      const EngineStats bes = eng.stats();
      std::printf("bench #%d: %d tok in %.3f s = %.2f tok/s", rep, br.produced, br.gen_sec, tps);
      if (bes.mtp_chains > 0 || bes.mtp_windows > 0) {
        const uint64_t etau_denom = bes.mtp_chains > 0 ? bes.mtp_chains : bes.mtp_windows;
        std::printf(" (E[tau]=%.2f)", 1.0 + static_cast<double>(bes.mtp_accepted) / static_cast<double>(etau_denom));
      }
      std::printf("\n");
    }
    if (reps > 1) std::printf("bench best-of-%d: %.2f tok/s\n", reps, best_tps);
  }
  return fails ? 2 : 0;
}

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  if (!has_opt(opt, "prompts")) {
    fail("usage: vx prefill <mistral5.gguf> --prompts FILE[,FILE..] [--bench N] [--chunk C] [options]");
  }
  const auto files = split_str(get_opt(opt, "prompts"), ',');
  std::vector<std::vector<int32_t>> prompts;
  size_t longest = 0;
  for (const auto& f : files) {
    auto ids = read_token_file(f);
    if (ids.empty()) fail("mistral5: prompt '{}' has no tokens", f);
    longest = std::max(longest, ids.size());
    prompts.push_back(std::move(ids));
  }

  const int default_ctx = static_cast<int>(longest) + 64;
  Mistral5Config c = config_from_opts(opt, 2, default_ctx, 0);
  c.prefill_only = true;
  for (const auto& p : prompts) {
    validate_mistral5_run_context(p.size(), c.max_context, 0, false, false);
  }
  Mistral5Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref");
  int fails = 0;

  if (keep) {
    std::vector<std::vector<std::vector<float>>> all_lg(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, true, &all_lg[i]);
      const double dt = now_sec() - t0;
      eng.close_slot(sl);
      std::printf("prefill %s: %zu tok in %.3f s = %.1f tok/s, next=%d\n",
                  files[i].c_str(), prompts[i].size(), dt, dt > 0.0 ? prompts[i].size() / dt : 0.0, next_tok);
    }
    if (has_opt(opt, "logits-out")) {
      for (size_t i = 0; i < prompts.size(); ++i) {
        const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
        std::ofstream f(platform::utf8_path(p), std::ios::binary);
        if (!f) fail("mistral5: cannot write '{}'", p);
        for (const auto& row : all_lg[i]) {
          f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
        }
        f.flush();
        if (!f.good()) fail("mistral5: write error on '{}'", p);
        f.close();
        if (f.fail()) fail("mistral5: close error on '{}'", p);
      }
    }
    if (has_opt(opt, "kl-ref")) {
      const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
      if (refs.size() != prompts.size()) fail("mistral5: --kl-ref needs one file per prompt");
      for (size_t i = 0; i < prompts.size(); ++i) {
        std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
        if (!f) fail("mistral5: cannot read '{}'", refs[i]);
        const size_t V = all_lg[i].empty() ? 0 : all_lg[i][0].size();
        std::vector<float> rb(V);
        double sum = 0.0, mx = 0.0;
        size_t n = 0, agree = 0;
        for (size_t p = 0; p < all_lg[i].size(); ++p) {
          if (V == 0 || !f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * sizeof(float)))) break;
          const KlMetric k = compute_kl(rb.data(), all_lg[i][p].data(), V);
          sum += k.kl;
          mx = std::max(mx, k.kl);
          ++n;
          if (k.am == k.ar) ++agree;
        }
        const bool ok = n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
        fails += !ok;
        std::printf("%s kl-ref %s: %zu pos, KL mean %.3g max %.3g, argmax %zu/%zu\n",
                    ok ? "ok  " : "FAIL", refs[i].c_str(), n, n ? sum / static_cast<double>(n) : 0.0, mx, agree, n);
      }
    }
  }

  const int reps = has_opt(opt, "bench") ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench")
                   : (has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : (keep ? 0 : 1));
  if (reps < 0) fail("mistral5: --bench/--reps must be >= 0, got {}", reps);
  for (size_t i = 0; i < prompts.size() && reps > 0; ++i) {
    // 1 warmup when reps >= 2
    if (reps >= 2) {
      const int sl = eng.open_slot();
      int32_t dummy = -1;
      eng.prefill(sl, prompts[i], false, nullptr, &dummy, false, nullptr);
      eng.close_slot(sl);
    }
    double best_tps = 0.0;
    for (int r = 0; r < reps; ++r) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, false, nullptr);
      const double dt = now_sec() - t0;
      const double tps = dt > 0.0 ? static_cast<double>(prompts[i].size()) / dt : 0.0;
      best_tps = std::max(best_tps, tps);
      eng.close_slot(sl);
      std::printf("bench %s #%d: %zu tok in %.3f s = %.1f tok/s (next=%d)\n",
                  files[i].c_str(), r, prompts[i].size(), dt, tps, next_tok);
      std::fflush(stdout);
    }
    if (reps > 1) {
      std::printf("bench %s best-of-%d: %.1f tok/s\n", files[i].c_str(), reps, best_tps);
    }
  }

  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    const auto& p = prompts[0];
    if (tail_n > 0 && static_cast<size_t>(tail_n) < p.size()) {
      const int s1 = eng.open_slot();
      const int s2 = eng.open_slot();
      std::vector<float> lg1, lg2;
      int32_t am1 = -1, am2 = -1;
      eng.prefill(s1, p, true, &lg1, &am1, false, nullptr);
      const std::vector<int32_t> head(p.begin(), p.end() - tail_n);
      eng.prefill(s2, head, false, nullptr, nullptr, false, nullptr);
      for (size_t k = p.size() - static_cast<size_t>(tail_n); k < p.size(); ++k) {
        StepOut so;
        eng.decode_batch({StepRowIn{s2, p[k], k + 1 == p.size(), 0, {}}}, so);
        am2 = so.argmax[0];
        if (k + 1 == p.size()) lg2 = std::move(so.logits[0]);
      }
      const KlMetric kl = compute_kl(lg1.data(), lg2.data(), lg1.size());
      const bool ok = (am1 == am2 && kl.kl < 1e-3);
      fails += !ok;
      std::printf("%s decode-check %s (tail=%d): argmax_pf=%d argmax_dec=%d KL=%.3e\n",
                  ok ? "ok  " : "FAIL", files[0].c_str(), tail_n, am1, am2, kl.kl);
      eng.close_slot(s1);
      eng.close_slot(s2);
    }
  }

  std::printf("prefill: %d failure(s)\n", fails);
  return fails ? 2 : 0;
}

namespace {

inline uint16_t f32_to_f16_scalar(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(uint32_t));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(14 - new_exp);
    return static_cast<uint16_t>(sign | m);
  }
  const uint32_t round_bit = 0x00001000u;
  uint32_t m = mant + round_bit;
  if (m & 0x00800000u) {
    const int32_t e2 = new_exp + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (m >> 13));
}

void reduce_f16_scalar(uint16_t* const* bufs, int W, int64_t beg, int64_t end) {
  uint16_t* dst = bufs[0];
  for (int64_t i = beg; i < end; ++i) {
    float s = quant::f16_to_f32(dst[i]);
    for (int r = 1; r < W; ++r) s += quant::f16_to_f32(bufs[r][i]);
    dst[i] = f32_to_f16_scalar(s);
  }
}

void reduce_f32_scalar(float* const* bufs, int W, int64_t beg, int64_t end) {
  float* dst = bufs[0];
  for (int64_t i = beg; i < end; ++i) {
    float s = 0.0f + dst[i];
    for (int r = 1; r < W; ++r) s += bufs[r][i];
    dst[i] = s;
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2,f16c")))
void reduce_f16_avx2(uint16_t* const* bufs, int W, int64_t beg, int64_t end) {
  uint16_t* dst = bufs[0];
  int64_t i = beg;
  for (; i + 8 <= end; i += 8) {
    __m256 sum = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
    for (int r = 1; r < W; ++r) {
      const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bufs[r] + i)));
      sum = _mm256_add_ps(sum, v);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
  }
  if (i < end) reduce_f16_scalar(bufs, W, i, end);
}

__attribute__((target("avx2")))
void reduce_f32_avx2(float* const* bufs, int W, int64_t beg, int64_t end) {
  float* dst = bufs[0];
  int64_t i = beg;
  const __m256 z = _mm256_setzero_ps();
  for (; i + 8 <= end; i += 8) {
    __m256 sum = _mm256_add_ps(z, _mm256_loadu_ps(dst + i));
    for (int r = 1; r < W; ++r) sum = _mm256_add_ps(sum, _mm256_loadu_ps(bufs[r] + i));
    _mm256_storeu_ps(dst + i, sum);
  }
  if (i < end) reduce_f32_scalar(bufs, W, i, end);
}
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
void reduce_f16_avx2(uint16_t* const* bufs, int W, int64_t beg, int64_t end) {
  uint16_t* dst = bufs[0];
  int64_t i = beg;
  for (; i + 8 <= end; i += 8) {
    __m256 sum = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
    for (int r = 1; r < W; ++r) {
      const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bufs[r] + i)));
      sum = _mm256_add_ps(sum, v);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
  }
  if (i < end) reduce_f16_scalar(bufs, W, i, end);
}

void reduce_f32_avx2(float* const* bufs, int W, int64_t beg, int64_t end) {
  float* dst = bufs[0];
  int64_t i = beg;
  const __m256 z = _mm256_setzero_ps();
  for (; i + 8 <= end; i += 8) {
    __m256 sum = _mm256_add_ps(z, _mm256_loadu_ps(dst + i));
    for (int r = 1; r < W; ++r) sum = _mm256_add_ps(sum, _mm256_loadu_ps(bufs[r] + i));
    _mm256_storeu_ps(dst + i, sum);
  }
  if (i < end) reduce_f32_scalar(bufs, W, i, end);
}
#endif

struct M5HostArPool {
  std::mutex call_mu;
  std::mutex mu;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t gen = 0;
  int active_workers = 0;
  int remaining = 0;
  bool is_f16 = true;
  bool use_avx2 = false;
  void* const* bufs = nullptr;
  int world = 0;
  int64_t n_elems = 0;
  int total_parts = 1;

  void ensure_workers(int want_workers) {
    if (static_cast<int>(workers.size()) >= want_workers) return;
    const int cur = static_cast<int>(workers.size());
    const uint64_t init_gen = gen;
    for (int id = cur; id < want_workers; ++id) {
      try {
        workers.emplace_back([this, id, init_gen]() { worker_loop(id + 1, init_gen); });
      } catch (const std::system_error&) {
        break;
      }
    }
  }

  void run_slice(int part) const {
    const int64_t a = (static_cast<int64_t>(part) * n_elems) / total_parts;
    const int64_t b = (static_cast<int64_t>(part + 1) * n_elems) / total_parts;
    if (a >= b) return;
    if (is_f16) {
      uint16_t* const* b16 = reinterpret_cast<uint16_t* const*>(bufs);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
      if (use_avx2) { reduce_f16_avx2(b16, world, a, b); return; }
#endif
      reduce_f16_scalar(b16, world, a, b);
    } else {
      float* const* b32 = reinterpret_cast<float* const*>(bufs);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
      if (use_avx2) { reduce_f32_avx2(b32, world, a, b); return; }
#endif
      reduce_f32_scalar(b32, world, a, b);
    }
  }

  void worker_loop(int part_id, uint64_t init_gen) {
    uint64_t my_gen = init_gen;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu);
      cv_start.wait(lk, [&]() { return stop || gen != my_gen; });
      if (stop) return;
      my_gen = gen;
      const bool active = (part_id <= active_workers);
      lk.unlock();
      if (active) {
        run_slice(part_id);
        lk.lock();
        if (--remaining == 0) cv_done.notify_one();
      }
    }
  }

  void dispatch(bool f16, void* const* b, int w, int64_t n, int max_threads) {
    if (w <= 1 || n <= 0) return;
    static const bool cpu_avx2_f16c = []() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
      const auto isa = vx::platform::isa_flags();
      return isa.avx2 && isa.f16c;
#else
      return false;
#endif
    }();
    static const bool cpu_avx2 = []() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      return __builtin_cpu_supports("avx2");
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
      return vx::platform::isa_flags().avx2;
#else
      return false;
#endif
    }();
    const bool simd = f16 ? cpu_avx2_f16c : cpu_avx2;
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int cap = std::min({max_threads > 0 ? max_threads : hw, hw, 12});
    const int nt = (n >= 32768 && cap > 1) ? std::min(cap, static_cast<int>(n >> 14)) : 1;
    if (nt <= 1) {
      if (f16) {
        uint16_t* const* b16 = reinterpret_cast<uint16_t* const*>(b);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        if (simd) { reduce_f16_avx2(b16, w, 0, n); return; }
#endif
        reduce_f16_scalar(b16, w, 0, n);
      } else {
        float* const* b32 = reinterpret_cast<float* const*>(b);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        if (simd) { reduce_f32_avx2(b32, w, 0, n); return; }
#endif
        reduce_f32_scalar(b32, w, 0, n);
      }
      return;
    }

    std::lock_guard<std::mutex> call_lk(call_mu);
    ensure_workers(nt - 1);
    const int avail_workers = std::min(nt - 1, static_cast<int>(workers.size()));
    if (avail_workers <= 0) {
      if (f16) {
        uint16_t* const* b16 = reinterpret_cast<uint16_t* const*>(b);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        if (simd) { reduce_f16_avx2(b16, w, 0, n); return; }
#endif
        reduce_f16_scalar(b16, w, 0, n);
      } else {
        float* const* b32 = reinterpret_cast<float* const*>(b);
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || (defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__))
        if (simd) { reduce_f32_avx2(b32, w, 0, n); return; }
#endif
        reduce_f32_scalar(b32, w, 0, n);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      is_f16 = f16;
      use_avx2 = simd;
      bufs = b;
      world = w;
      n_elems = n;
      total_parts = avail_workers + 1;
      active_workers = avail_workers;
      remaining = avail_workers;
      ++gen;
    }
    cv_start.notify_all();
    run_slice(0);
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&]() { return remaining == 0; });
  }

  ~M5HostArPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_start.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
  }
};

M5HostArPool& host_ar_pool() {
  static M5HostArPool pool;
  return pool;
}

}  // namespace

void m5_host_allreduce_f16(uint16_t* const* bufs, int world, int64_t n_elems, int max_threads) {
  host_ar_pool().dispatch(true, reinterpret_cast<void* const*>(bufs), world, n_elems, max_threads);
}

void m5_host_allreduce_f32(float* const* bufs, int world, int64_t n_elems, int max_threads) {
  host_ar_pool().dispatch(false, reinterpret_cast<void* const*>(bufs), world, n_elems, max_threads);
}

}  // namespace vx::mistral5::vtq_mod
