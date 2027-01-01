// Serving Backend (Gemma4GpuBackend) and CLI helpers (vx run / vx prefill / vx gpu-kcheck)
// for Gemma 4 26B-A4B MoE + DFlash (B=16) on Ampere sm_80/sm_86.
#include "gemma4/gemma4_engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "core/parse_util.h"
#include "exec/sampling.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "plan/vram_budget.h"
#include "plan/vram_plan_cli.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "serve/backend.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/philox.h"
#include "spec/dsampler.h"
#include "spec/sampler.h"
#include "spec/suffix_drafter.h"
#include "spec/tree.h"
#include "vision/vision_cuda.h"
#include "vision/vision_model.h"

namespace vx::gemma4 {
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

int choose_gemma4_auto_ctx(uint64_t avail_vram_b, uint64_t phys_vram_b, size_t n_devs, int slots, int ctx_train) {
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
      if (usable.size() > 8) usable.resize(8);
      return usable;
    }
    return {usable[0]};
  }

  std::vector<int> out;
  for (const auto& tok : split_str(raw, ',')) {
    const std::string dev_tok = plan::split_stage_token(tok).dev_tok;
    const int d = cli::parse_strict_int(dev_tok, "--device/--stages");
    if (d < 0) fail("gemma4: invalid device index {}", d);
    out.push_back(d);
  }
  if (out.empty()) out.push_back(0);
  return out;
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

bool can_use_gpu_ds(const spec::SamplerConfig& cfg, bool use_relax, bool want_lp,
                    bool allow_grammar_pen, uint64_t seed, spec::ds::Params& out_p) {
  if (use_relax || want_lp) return false;
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) return false;
  if (cfg.dry_multiplier > 0.0f || !cfg.logit_bias.empty() || cfg.top_nsigma > 0.0f || cfg.xtc_probability > 0.0f) {
    return false;
  }
  if (!std::isfinite(cfg.top_p) || cfg.top_p < 0.0f || cfg.top_p > 1.0f) return false;
  if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.0f || cfg.min_p > 1.0f) return false;
  const bool pen = cfg.penalty_last_n != 0 &&
                   (cfg.repeat_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
  if (!allow_grammar_pen && (cfg.grammar != nullptr || pen)) return false;
  if (cfg.grammar != nullptr && !strict_grammar_mode(cfg)) return false;
  if (pen && (cfg.penalty_last_n < 0 || cfg.penalty_last_n > 64)) return false;
  out_p = spec::ds::Params{};
  out_p.temperature = cfg.temperature;
  out_p.top_k = cfg.top_k;
  out_p.top_p = cfg.top_p;
  out_p.min_p = cfg.min_p;
  if (pen) {
    out_p.rep = cfg.repeat_penalty;
    out_p.pres = cfg.presence_penalty;
    out_p.freq = cfg.frequency_penalty;
  }
  out_p.q_min_p = 0.0f;
  out_p.relax_r = -1.0f;
  out_p.cap = spec::ds::kMaxList;
  out_p.seed = seed;
  return true;
}

bool can_use_gpu_shaped(const spec::SamplerConfig& cfg, bool use_relax, bool need_q_conf,
                        bool gpu_topk_enabled, int& out_topk) {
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
  return false;
}

void build_logit_shape_row(const spec::SamplerConfig& cfg, const spec::SamplerState& st,
                           int n_vocab, LogitShapeRow& out) {
  out = {};
  if (cfg.grammar != nullptr) {
    const size_t n_words = static_cast<size_t>((n_vocab + 31) >> 5);
    out.mask_words.assign(n_words, 0u);
    if (!cfg.grammar->copy_allowed_u32(st.grammar_state, out.mask_words.data(), n_vocab)) {
      std::vector<uint8_t> ok;
      cfg.grammar->allowed(st.grammar_state, ok);
      if (static_cast<int>(ok.size()) != n_vocab) {
        fail_request(-1, "sampler: grammar mask has {} entries, vocabulary {}", ok.size(), n_vocab);
      }
      for (int t = 0; t < n_vocab; ++t) {
        if (ok[static_cast<size_t>(t)] != 0) {
          out.mask_words[static_cast<size_t>(t >> 5)] |= (1u << (t & 31));
        }
      }
    }
    if ((n_vocab & 31) != 0 && !out.mask_words.empty()) {
      out.mask_words.back() &= ((1u << (n_vocab & 31)) - 1u);
    }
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

spec::Dist make_dist_from_topk(const TopKRow& tk, const spec::SamplerConfig& cfg) {
  if (tk.ids.empty()) fail_request(-1, "sampler: every token is masked");
  if (cfg.greedy()) return spec::point_mass(tk.ids[0]);
  const float inv_t = 1.0f / cfg.temperature;
  const float raw_mx = tk.vals[0];
  float mx = -std::numeric_limits<float>::infinity();
  if (std::isfinite(inv_t)) {
    for (float zt : tk.vals) {
      const float v = zt * inv_t;
      if (v > mx) mx = v;
    }
  }
  const bool scaled_inf = !std::isfinite(inv_t) || !std::isfinite(mx);
  auto calc_del = [&](float zt) -> float {
    float delta;
    if (scaled_inf) {
      const float diff = zt - raw_mx;
      delta = (diff == 0.0f) ? 0.0f : diff * inv_t;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    } else {
      delta = zt * inv_t - mx;
      if (std::isnan(delta)) delta = -std::numeric_limits<float>::infinity();
    }
    return delta == 0.0f ? 0.0f : delta;
  };
  struct TopCand {
    float del;
    int32_t tok;
  };
  std::vector<TopCand> top;
  top.reserve(tk.ids.size());
  for (size_t i = 0; i < tk.ids.size(); ++i) top.push_back({calc_del(tk.vals[i]), tk.ids[i]});
  auto better = [](const TopCand& a, const TopCand& b) {
    return a.del > b.del || (a.del == b.del && a.tok < b.tok);
  };
  const size_t K = std::min(static_cast<size_t>(cfg.top_k), top.size());
  if (K < top.size()) {
    std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(K), top.end(), better);
    top.resize(K);
  }
  std::sort(top.begin(), top.end(), [](const TopCand& a, const TopCand& b) { return a.tok < b.tok; });
  const size_t M = top.size();
  std::vector<double> e(M);
  double s = 0.0;
  for (size_t i = 0; i < M; ++i) {
    s += (e[i] = (top[i].del < -745.2f) ? 0.0 : std::exp(static_cast<double>(top[i].del)));
  }
  std::vector<uint8_t> keep(M, 1);
  if (cfg.top_p < 1.0f) {
    std::vector<size_t> ord(M);
    for (size_t i = 0; i < M; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
      return top[a].del > top[b].del || (top[a].del == top[b].del && top[a].tok < top[b].tok);
    });
    std::fill(keep.begin(), keep.end(), uint8_t{0});
    const double thr = static_cast<double>(cfg.top_p) * s;
    double cum = 0.0;
    for (size_t j = 0; j < M; ++j) {
      keep[ord[j]] = 1;
      cum += e[ord[j]];
      if (cum >= thr) break;
    }
  }
  if (cfg.min_p > 0.0f) {
    double emax = 0.0;
    for (size_t i = 0; i < M; ++i)
      if (keep[i]) emax = std::max(emax, e[i]);
    const double thr = static_cast<double>(cfg.min_p) * emax;
    for (size_t i = 0; i < M; ++i)
      if (keep[i] && e[i] < thr) keep[i] = 0;
  }
  double ks = 0.0;
  for (size_t i = 0; i < M; ++i)
    if (keep[i]) ks += e[i];
  spec::Dist d;
  if (!(ks > 0.0)) {
    const size_t best_i = static_cast<size_t>(std::max_element(e.begin(), e.end()) - e.begin());
    d.tok.push_back(top[best_i].tok);
    d.p.push_back(1.0);
    return d;
  }
  d.tok.reserve(M);
  d.p.reserve(M);
  for (size_t i = 0; i < M; ++i) {
    if (keep[i]) {
      d.tok.push_back(top[i].tok);
      d.p.push_back(e[i] / ks);
    }
  }
  return d;
}

spec::AcceptResult verify_relaxed_from_topk(const spec::DraftTree& t, const std::vector<TopKRow>& rows, double R,
                                            const std::function<bool(int32_t)>& is_protected) {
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
          return rel >= R;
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

// ---- Serving Backend wrapping Gemma4Engine ----

class Gemma4GpuBackend final : public serve::Backend {
 public:
  Gemma4GpuBackend(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const Opt& o, std::string& notes)
      : mf_(mf), mb_(mb) {
    std::string mode_label = "default";
    const bool pin_slots = has_opt(o, "slots") || has_opt(o, "max-requests") || has_opt(o, "requests");
    const bool has_num_ctx =
        (has_opt(o, "ctx") && !is_auto_kw(get_opt(o, "ctx"))) ||
        (has_opt(o, "max-context") && !is_auto_kw(get_opt(o, "max-context")));
    const bool ctx_is_auto =
        !has_num_ctx &&
        (flag_on(o, "ctx-auto") ||
         (has_opt(o, "ctx") && is_auto_kw(get_opt(o, "ctx"))) ||
         (has_opt(o, "max-context") && is_auto_kw(get_opt(o, "max-context"))));
    const bool pin_ctx = has_num_ctx;

    // Consumer 8-12 GB OOB defaults when slots/ctx are unpinned (16 GB+ stays 4x8192).
    int default_slots = 4;
    int default_ctx = 8192;
    uint64_t min_phys_vram = 0;
    uint64_t min_avail_vram = 0;
    int cc_maj = 8, cc_min = 0;
    size_t n_devs_probed = 1;
    {
      const std::vector<int> devs = parse_device_list(o, true);
      n_devs_probed = std::max<size_t>(1, devs.size());
      probe::Result pr;
      probe::Options po;
      po.measure_memory = false;
      po.measure_links = false;
      probe::probe_gpus(pr, po);
      for (int dev : devs) {
        for (const auto& g : pr.gpus) {
          if (g.index == dev && g.error.empty()) {
            const uint64_t b = plan::effective_card_vram_budget(g.vram_total, g.vram_free, g.driver_model, dev);
            if (b > 0) min_avail_vram = (min_avail_vram == 0) ? b : std::min(min_avail_vram, b);
            if (g.vram_total > 0) min_phys_vram = (min_phys_vram == 0) ? g.vram_total : std::min(min_phys_vram, g.vram_total);
            if (g.cc_major > 0) { cc_maj = g.cc_major; cc_min = g.cc_minor; }
            break;
          }
        }
      }
      if (min_phys_vram > 0 && plan::is_small_vram_card(min_phys_vram)) {
        if (!pin_slots) default_slots = plan::recommended_serve_slots(min_phys_vram);
        if (!pin_ctx && !ctx_is_auto) default_ctx = plan::recommended_serve_context(min_phys_vram);
      }
    }

    Opt eff_o = o;
    if (ctx_is_auto) {
      int eff_slots = default_slots;
      if (has_opt(o, "max-requests")) eff_slots = cli::parse_strict_int(get_opt(o, "max-requests"), "--max-requests");
      else if (has_opt(o, "slots")) eff_slots = cli::parse_strict_int(get_opt(o, "slots"), "--slots");
      else if (has_opt(o, "requests")) eff_slots = cli::parse_strict_int(get_opt(o, "requests"), "--requests");
      default_ctx = choose_gemma4_auto_ctx(min_avail_vram, min_phys_vram, n_devs_probed, eff_slots, mb.hp.ctx_train);
      eff_o.erase("ctx-auto");
      if (has_opt(eff_o, "ctx") && is_auto_kw(get_opt(eff_o, "ctx"))) eff_o.erase("ctx");
      if (has_opt(eff_o, "max-context") && is_auto_kw(get_opt(eff_o, "max-context"))) eff_o.erase("max-context");
      notes += std::format("gemma4: --ctx auto selected max_context={} (usable_vram={:.2f} GB/GPU, slots={}, devs={})\n",
                           default_ctx, static_cast<double>(min_avail_vram) / 1e9, eff_slots, n_devs_probed);
      std::fprintf(stderr,
                   "[vx serve gemma4] --ctx auto selected max_context=%d (usable_vram=%.2f GB/GPU, slots=%d, devs=%zu)\n",
                   default_ctx, static_cast<double>(min_avail_vram) / 1e9, eff_slots, n_devs_probed);
    }

    cfg_ = parse_gemma4_config(eff_o, default_slots, default_ctx, 15, &mode_label, true);

    // Honor dynamic VRAM budget planner KV compression (Int8 / Q4) when --kv / VX_KV_DTYPE is unpinned.
    if (!cfg_.exact_mode && !cfg_.reproducible && min_avail_vram > 0) {
      Opt norm = o;
      plan::normalize_cli_gpu_selection_opts(norm);
      const kern::Selection sel = serve::build_serve_selection(norm);
      std::optional<KvMode> cli_kv;
      bool cli_kv_was_set = false;
      if (has_opt(norm, "kv")) {
        std::string kv_low(cli::trim_ascii(get_opt(norm, "kv")));
        for (char& ch : kv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!kv_low.empty() && kv_low != "auto") {
          cli_kv = parse_kv_mode(kv_low);
          cli_kv_was_set = cli_kv.has_value();
        }
      }
      const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
      if (!rkv.is_explicit) {
        plan::ModelVramPlanOptions vp_opts{};
        vp_opts.avail_vram_bytes = min_avail_vram;
        vp_opts.n_stages = cfg_.devices.size();
        vp_opts.min_stage_share = 1.0 / static_cast<double>(std::max<size_t>(1, cfg_.devices.size()));
        vp_opts.tp_ep = cfg_.devices.size() > 1;
        vp_opts.slots = cfg_.max_requests;
        vp_opts.ctx = cfg_.max_context;
        vp_opts.prefill_allowed = true;
        vp_opts.cc_major = cc_maj;
        vp_opts.cc_minor = cc_min;
        vp_opts.explicit_kv_mode = cfg_.kv_mode;
        vp_opts.kv_explicit = false;
        vp_opts.allow_dflash2 = false;
        vp_opts.planned_stage_devs = cfg_.devices;
        const plan::ModelVramPlanResult mvp = plan::evaluate_model_vram_plan(mf, mb, sel, vp_opts);
        if (mvp.active && mvp.plan.max_rung_applied > 0 && !mvp.kv_explicit && mvp.plan.kv_mode != cfg_.kv_mode) {
          cfg_.kv_mode = mvp.plan.kv_mode;
          notes += std::format("gemma4: [VRAM-PLAN] {} (avail={:.2f} GB, kv={})\n",
                               mvp.plan.summary, static_cast<double>(min_avail_vram) / 1e9, kv_mode_name(cfg_.kv_mode));
        }
      }
    }

    serve::VocabData vd{};
    bool vd_ok = false;
    try {
      vd = serve::load_vocab_gguf(mf);
      vd_ok = !vd.tokens.empty();
    } catch (const std::exception&) {
    }

    // Load optional Gemma 4 27L SigLIP Vision Encoder BEFORE creating Gemma4Engine so max_batch and SWA ring
    // headroom are sized to fit full images intact (preserving bidirectional image attention even when > prefill_chunk!).
    std::string vision_notes;
    const std::string explicit_mm = has_opt(o, "mmproj") ? get_opt(o, "mmproj") : std::string{};
    bool from_auto_discovered_mmproj = false;
    try {
      const auto env_mm = platform::env_utf8("VX_MMPROJ");
      const bool mm_is_auto = flag_on(o, "mmproj-auto");
      const bool explicit_mm_req = (!explicit_mm.empty() && !mm_is_auto) || (env_mm && !env_mm->empty());
      const bool skip_ext_mm = explicit_mm.empty() && flag_on(o, "no-external-mmproj");
      if (!vision::is_vision_disabled(flag_on(o, "no-vision"), explicit_mm)) {
#ifdef VX_HAVE_CUDA
        vision::init_cuda_vision_backend();
#endif
        const std::string model_p = mf.shards().empty() ? std::string{} : platform::path_to_utf8(mf.shards().front().path);
        const std::string mm_path =
            skip_ext_mm ? std::string{} : vision::discover_mmproj_path(model_p, explicit_mm, mb.hp.n_embd, mm_is_auto);
        if (!mm_path.empty()) {
          from_auto_discovered_mmproj = !explicit_mm_req;
          (void)vision::validate_mmproj_compatibility(mm_path, vision::VisionArch::Gemma4, mb.hp.n_embd);
          vision_ = vision::VisionEncoder::load_file(mm_path, mb.hp.n_embd);
        } else if (vision::has_vision_tensors(mf)) {
          vision_ = vision::VisionEncoder::load(mf, model_p, mb.hp.n_embd);
        }
        if (vision_) {
          int eff_vmt = vision_->config().default_output_length;
          if (has_opt(o, "vision-max-tokens")) {
            const int vmt = cli::parse_strict_int(get_opt(o, "vision-max-tokens"), "--vision-max-tokens");
            if (vmt > 0) {
              const int64_t f = static_cast<int64_t>(vision_->config().patch_size) *
                                static_cast<int64_t>(vision_->config().spatial_merge_size);
              vision_->set_default_max_pixels(static_cast<int64_t>(vmt) * f * f);
              eff_vmt = std::max(eff_vmt, vmt);
            }
          }
          cfg_.vision_max_tokens = std::min(std::max(cfg_.vision_max_tokens, eff_vmt), cfg_.max_context);
          vision_notes = vision_->summary() + "\n";
        }
      }
    } catch (const std::exception& e) {
      if (!from_auto_discovered_mmproj ||
          vision::is_mmproj_compat_fatal(vision::VisionArch::Gemma4, explicit_mm,
                                         false, has_opt(o, "vision-max-tokens"))) {
        throw;
      }
      vision_notes = std::format("gemma4: vision encoder auto-discovery skipped ({})\n", e.what());
    }

    eng_ = std::make_unique<Gemma4Engine>(mf, mb, cfg_);
    const EngineInfo& ei = eng_->info();

    info_.name = std::format("gemma4 Ampere ({} GPU{})", ei.world_size, ei.world_size > 1 ? "s TP+EP" : "");
    info_.n_vocab = ei.n_vocab;
    info_.max_slots = ei.max_requests;
    info_.max_context = ei.max_context;
    info_.max_rows = ei.max_rows;
    info_.prefill_rows = cfg_.prefill_chunk;
    gpu_topk_enabled_ = get_opt(o, "dsampler", "1") != "0";
    info_.device_sampler = gpu_topk_enabled_;
    info_.drafter = ei.has_dflash;
    info_.drafter_path = ei.drafter_path;
    const int max_ver_cap = std::max(0, eng_->max_verify_chain_len() - 1);
    base_draft_depth_ = ei.has_dflash ? std::min(std::max(1, ei.dflash_block_size - 1), max_ver_cap) : 0;
    if (!ei.has_dflash) {
      info_.auto_draft_nodes = 0;
    } else if (cfg_.draft_depth_explicit) {
      info_.auto_draft_nodes = std::min(cfg_.draft_depth, base_draft_depth_);
    } else {
      info_.auto_draft_nodes = base_draft_depth_;
    }
    info_.auto_draft_conf = 0.0f;
    info_.snapshots = true;
    info_.snapshots_survive_sleep = false;  // sleep() destroys eng_ and resets snapshot IDs
    info_.snapshot_bytes = ei.snapshot_bytes;
    info_.kv_bytes_per_token = ei.kv_bytes_per_token;
    info_.kv_mode = ei.kv_mode;
    info_.mode = mode_label;
    info_.offloading = ei.offloading;
    info_.tp_ep = ei.tp_ep;
    info_.expert_residency = ei.expert_residency;
    info_.logprobs = true;
    info_.supports_ko_en_penalty = false;
    info_.supports_lang_guard = false;
    switch (ei.kv_mode) {
      case KvMode::F16: info_.lossy.push_back("kv_fp16"); break;
      case KvMode::K32V16: info_.lossy.push_back("kv_k32"); break;
      case KvMode::Int8: info_.lossy.push_back("kv_int8"); break;
      case KvMode::K16V8: info_.lossy.push_back("kv_k16v8"); break;
      case KvMode::K8V4: info_.lossy.push_back("kv_k8v4"); break;
      case KvMode::Q4: info_.lossy.push_back("kv_q4"); break;
      case KvMode::F32: break;
    }

    // Populate EOS token ids (Gemma 4: <eos>=1, <turn|>=106, <|tool_response>=50) and protected control/special token mask.
    protected_tokens_.assign(static_cast<size_t>(std::max<int>(0, info_.n_vocab)), 0);
    auto mark_protected = [&](int32_t id) {
      if (id >= 0 && static_cast<size_t>(id) < protected_tokens_.size()) {
        protected_tokens_[static_cast<size_t>(id)] = 1;
      }
    };
    const int32_t ctrl_limit = std::min<int32_t>(256, info_.n_vocab);
    for (int32_t id = 0; id < ctrl_limit; ++id) mark_protected(id);
    if (vd_ok) {
      if (vd.bos >= 0) mark_protected(vd.bos);
      if (vd.eos >= 0) {
        info_.eos.push_back(vd.eos);
        mark_protected(vd.eos);
      }
      if (vd.pad >= 0) mark_protected(vd.pad);
      for (size_t i = 0; i < vd.types.size(); ++i) {
        if (vd.types[i] != serve::kTokNormal) mark_protected(static_cast<int32_t>(i));
      }
      for (size_t i = 0; i < vd.tokens.size(); ++i) {
        if (vd.tokens[i] == "<turn|>" || vd.tokens[i] == "<eos>" ||
            vd.tokens[i] == "<end_of_turn>" || vd.tokens[i] == "<|tool_response>") {
          const int32_t id = static_cast<int32_t>(i);
          if (std::find(info_.eos.begin(), info_.eos.end(), id) == info_.eos.end()) info_.eos.push_back(id);
          mark_protected(id);
        }
      }
    }
    if (info_.eos.empty()) info_.eos.push_back(1);
    for (int32_t id : info_.eos) mark_protected(id);

    slot_hist_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), {});
    notes += ei.load_report;
    if (vision_) {
      info_.has_vision = true;
      info_.vision_device = cfg_.devices.empty() ? 0 : cfg_.devices[0];
    }
    if (!vision_notes.empty()) notes += vision_notes;
    publish_engine_state_locked();
  }

  const serve::BackendInfo& info() const override { return info_; }
  std::shared_ptr<vision::VisionEncoder> vision_encoder() const override { return vision_; }

  bool embed(const std::vector<int32_t>& tokens, std::vector<float>& out) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) return false;
    st_dirty = true;
    eng_->embed(tokens, out);
    sync_cached_stats_locked();
    st_dirty = false;
    return true;
  }

  int open() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) return -1;
    const int sl = eng_->open_slot();
    if (sl >= 0 && static_cast<size_t>(sl) < slot_hist_.size()) {
      slot_hist_[static_cast<size_t>(sl)].clear();
    }
    return sl;
  }

  void close(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot >= 0 && static_cast<size_t>(slot) < slot_hist_.size()) {
      slot_hist_[static_cast<size_t>(slot)].clear();
    }
    if (eng_) eng_->close_slot(slot);
  }

  int position(int slot) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_ ? eng_->position(slot) : 0;
  }

  void prefill(std::vector<serve::PrefillItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) fail("gemma4: backend is sleeping");
    const double t0 = now_sec();
    for (auto& it : items) {
      if (it.cancel_fn && it.cancel_fn()) continue;
      if (it.tokens.empty()) continue;
      st_dirty = true;
      eng_->prefill(it.slot, it.tokens, it.want_logits, it.want_logits ? &it.logits : nullptr,
                    nullptr, false, nullptr, 0,
                    it.vision_spans.empty() ? nullptr : &it.vision_spans,
                    it.cancel_fn);
      append_slot_hist(it.slot, it.tokens.data(), it.tokens.size());
      st_.prefill_tokens += it.tokens.size();
    }
    st_dirty = true;
    st_.prefill_ms += (now_sec() - t0) * 1e3;
    sync_cached_stats_locked();
    st_dirty = false;
  }

  void decode(std::vector<serve::DecodeItem>& items) override {
    std::lock_guard<std::mutex> lk(mu_);
    bool st_dirty = false;
    StatsSyncGuard stats_sync{*this, st_dirty};
    if (items.empty()) return;
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) fail("gemma4: backend is sleeping");
    const double t0 = now_sec();

    static const bool grammar_jump_on = [] {
      const char* s = std::getenv("VX_GRAMMAR_JUMP");
      return !s || !*s || std::atoi(s) != 0;
    }();
    const bool suffix_on = (spec::env_suffix_draft_mode() != 0) && !cfg_.exact_mode && !cfg_.reproducible;
    const int32_t eos_tok = info_.eos.empty() ? -1 : info_.eos[0];
    const int max_wave_rows = std::max(1, info_.max_rows);
    const int max_ver_d = std::min(std::max(0, eng_->max_verify_chain_len() - 1),
                                   std::max(0, max_wave_rows - 1));

    struct SpecPlan {
      size_t item_idx = 0;
      int cap = 0;
      bool use_dflash = false;
      std::vector<int32_t> forced_toks;
    };
    std::vector<SpecPlan> spec_plans;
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

      const spec::SamplerConfig dflt{};
      const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
      const bool greedy = cfg.greedy();
      const bool repro_block_spec = cfg_.reproducible && !greedy;
      const int rem_ctx = info_.max_context - eng_->position(it.slot);
      const int rem_tok = (it.max_tokens_rem >= 0) ? it.max_tokens_rem : rem_ctx;
      const int rem_draft = std::max(0, std::min(rem_ctx, rem_tok) - 1);
      const int req_cap = repro_block_spec
                              ? 0
                              : std::max(0, std::min({it.policy.max_nodes, it.policy.max_depth, rem_draft, max_ver_d}));

      // 1) Lossless Grammar Jump (0 GPU drafter calls when grammar forces >= 2 literal tokens)
      if (grammar_jump_on && req_cap >= 2 && cfg.grammar != nullptr) {
        const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
        const spec::SamplerState s_root = spec::advance(base_st, cfg, it.root);
        std::vector<int32_t> fseq = cfg.grammar->forced_tokens(s_root.grammar_state, req_cap);
        if (fseq.size() >= 2) {
          spec_plans.push_back({i, req_cap, false, std::move(fseq)});
          continue;
        }
      }

      // 2) Lossless Suffix Decoding 2.0 fast takeover (unconstrained greedy or grammar-validated)
      const bool fg = is_unconstrained_greedy(cfg);
      if (suffix_on && req_cap >= 3 && greedy &&
          (fg || (cfg.grammar != nullptr && cfg.logit_bias.empty() && cfg.dry_multiplier <= 0.0f)) &&
          it.slot >= 0 && static_cast<size_t>(it.slot) < slot_hist_.size()) {
        const int min_m = info_.offloading ? 5 : 4;
        const spec::SuffixMatch sm =
            spec::find_longest_suffix(slot_hist_[static_cast<size_t>(it.slot)], &it.root, 1,
                                      req_cap, info_.n_vocab, eos_tok, min_m);
        if (sm.m >= min_m && sm.len >= 3) {
          int use_len = std::min(sm.len, req_cap);
          if (cfg.grammar != nullptr) {
            spec::SamplerState gs = it.st ? *it.st : spec::SamplerState{};
            gs = spec::advance(gs, cfg, it.root);
            int valid = 0;
            for (; valid < use_len; ++valid) {
              const int32_t tk = sm.toks[static_cast<size_t>(valid)];
              if (!cfg.grammar->is_allowed(gs.grammar_state, tk)) break;
              gs = spec::advance(gs, cfg, tk);
            }
            use_len = valid;
          }
          if (use_len >= 3) {
            std::vector<int32_t> sseq(sm.toks.begin(), sm.toks.begin() + use_len);
            spec_plans.push_back({i, req_cap, false, std::move(sseq)});
            continue;
          }
        }
      }

      // 3) Native Gemma 4 DFlash B=16 GPU block-diffusion drafter
      if (req_cap > 0 && base_draft_depth_ > 0 && cfg_.draft_depth > 0 && eng_->can_dflash(it.slot)) {
        const int dcap = std::min({req_cap, base_draft_depth_, cfg_.draft_depth});
        if (dcap > 0) {
          spec_plans.push_back({i, dcap, true, {}});
          continue;
        }
      }

      plain_idx.push_back(i);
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

    // A. Plain batched decode items (chunked by max_wave_rows so GPU logit buffers never overflow)
    if (!plain_idx.empty()) {
      for (size_t p0 = 0; p0 < plain_idx.size(); p0 += static_cast<size_t>(max_wave_rows)) {
        const size_t pb = std::min(static_cast<size_t>(max_wave_rows), plain_idx.size() - p0);
        // Single-GPU lossless T>0 GPU dsampler fast path (avoids D2H logits + CPU make_dist!)
        if (gpu_topk_enabled_ && eng_->info().world_size == 1 && !cfg_.exact_mode && !cfg_.reproducible) {
          bool all_ds = true;
          bool any_sampled = false;
          std::vector<StepRowIn> ds_rows;
          std::vector<spec::ds::Params> ds_params(pb);
          std::vector<int32_t> ds_pos(pb);
          ds_rows.reserve(pb);
          for (size_t k = 0; k < pb; ++k) {
            const auto& it = items[plain_idx[p0 + k]];
            const spec::SamplerConfig dflt{};
            const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
            const bool want_lp = (it.want_top_logprobs >= 0);
            if (!can_use_gpu_ds(cfg, false, want_lp, /*allow_grammar_pen=*/true, it.seed, ds_params[k])) {
              all_ds = false;
              break;
            }
            any_sampled = true;
            StepRowIn row{};
            row.slot = it.slot;
            row.token = it.root;
            try {
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
              build_logit_shape_row(cfg, cur_st, info_.n_vocab, row.shape);
            } catch (const std::exception&) {
              all_ds = false;
              break;
            }
            ds_pos[k] = eng_->position(it.slot) + 1;
            ds_rows.push_back(std::move(row));
          }
          if (all_ds && any_sampled) {
            std::vector<int32_t> sampled_toks;
            st_dirty = true;
            if (eng_->decode_batch_ds(ds_rows, ds_params, ds_pos, sampled_toks) && sampled_toks.size() == pb) {
              for (size_t k = 0; k < pb; ++k) {
                auto& it = items[plain_idx[p0 + k]];
                const spec::SamplerConfig dflt{};
                const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
                if (sampled_toks[k] < 0) {
                  append_slot_hist(it.slot, &it.root, 1);
                  it.error_status = 400;
                  it.error_msg = "sampler: every token is masked";
                } else {
                  commit_sampler_state(it.st, cfg, it.root, {});
                  append_slot_hist(it.slot, &it.root, 1);
                  it.out.push_back(sampled_toks[k]);
                  it.flags = check_eos_flags(it, it.out);
                }
              }
              st_dirty = true;
              st_.decode_rows += pb;
              continue;
            }
          }
        }

        std::vector<StepRowIn> rows;
        rows.reserve(pb);
        std::vector<uint8_t> fast_greedy(pb, 0);
        std::vector<uint8_t> gpu_shaped(pb, 0);
        std::vector<int> row_topk(pb, 0);
        bool any_plain_logits = false;
        for (size_t k = 0; k < pb; ++k) {
          const auto& it = items[plain_idx[p0 + k]];
          const spec::SamplerConfig dflt{};
          const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
          const bool fg = is_unconstrained_greedy(cfg);
          const bool want_lp = (it.want_top_logprobs >= 0);
          fast_greedy[k] = fg ? 1 : 0;
          StepRowIn row{};
          row.slot = it.slot;
          row.token = it.root;
          int tk = 0;
          if (fg && !want_lp) {
            row.want_logits = false;
          } else if (!want_lp && can_use_gpu_shaped(cfg, false, false, gpu_topk_enabled_, tk)) {
            try {
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
              build_logit_shape_row(cfg, cur_st, info_.n_vocab, row.shape);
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
          for (size_t k = 0; k < pb; ++k) {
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
        st_dirty = true;
        eng_->decode_batch(rows, so);
        for (size_t k = 0; k < pb; ++k) {
          auto& it = items[plain_idx[p0 + k]];
          const spec::SamplerConfig dflt{};
          const spec::SamplerConfig& cfg = it.cfg ? *it.cfg : dflt;
          try {
            int32_t next_tok = -1;
            const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
            const spec::SamplerState cur_st = spec::advance(base_st, cfg, it.root);
            if (fast_greedy[k]) {
              next_tok = so.argmax[k];
            } else if (gpu_shaped[k]) {
              if (row_topk[k] == 0) {
                if (so.argmax[k] < 0) fail_request(it.slot, "sampler: every token is masked");
                next_tok = so.argmax[k];
              } else {
                const spec::Dist dist = make_dist_from_topk(so.topk[k], cfg);
                spec::PhiloxDecider dec(it.seed);
                const int32_t pos_next = eng_->position(it.slot);
                const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                next_tok = dist.tok[static_cast<size_t>(idx)];
              }
            } else {
              const spec::Dist dist = spec::make_dist(so.logits[k].data(), info_.n_vocab, cfg, cur_st);
              if (cfg.greedy()) {
                next_tok = dist.argmax();
              } else {
                spec::PhiloxDecider dec(it.seed);
                const int32_t pos_next = eng_->position(it.slot);
                const int32_t idx = dec.pick(dist, pos_next, 0, 0, spec::Draw::Plain);
                next_tok = dist.tok[static_cast<size_t>(idx)];
              }
            }
            if (it.want_top_logprobs >= 0 && !so.logits[k].empty()) {
              std::vector<float> z_lp = so.logits[k];
              spec::apply_mask_and_penalties(z_lp, cfg, cur_st);
              it.logprobs.push_back(serve::compute_token_logprob(z_lp.data(), z_lp.size(), next_tok, it.want_top_logprobs));
            }
            commit_sampler_state(it.st, cfg, it.root, {});
            append_slot_hist(it.slot, &it.root, 1);
            it.out.push_back(next_tok);
            it.flags = check_eos_flags(it, it.out);
          } catch (const RequestError& re) {
            append_slot_hist(it.slot, &it.root, 1);
            it.error_status = re.http_status;
            it.error_msg = re.what();
          } catch (const std::exception& e) {
            append_slot_hist(it.slot, &it.root, 1);
            it.error_status = 400;
            it.error_msg = e.what();
          }
        }
        st_dirty = true;
        st_.decode_rows += pb;
      }
    }

    // B. Speculative items (DFlash B=16, Suffix Decoding 2.0, Grammar Jump)
    // Multi-slot batched verification & commit works cleanly WITH DFlash via per-slot pinned tap caching!
    if (!spec_plans.empty()) {
      const int max_wave = std::max(1, eng_->max_verify_chains());
      for (size_t w0 = 0; w0 < spec_plans.size();) {
        size_t wb = 0;
        int wave_rows = 0;
        while (w0 + wb < spec_plans.size() && static_cast<int>(wb) < max_wave) {
          const int item_rows = 1 + spec_plans[w0 + wb].cap;
          if (wb > 0 && wave_rows + item_rows > max_wave_rows) break;
          wave_rows += item_rows;
          ++wb;
        }

        // Single-item lossless T>0 GPU dsampler DFlash fast path (eliminates 32.5 MB/round D2H + 31x CPU make_dist!)
        if (gpu_topk_enabled_ && wb == 1 && eng_->info().world_size == 1 && !cfg_.exact_mode && !cfg_.reproducible) {
          const auto& sp0 = spec_plans[w0];
          auto& it0 = items[sp0.item_idx];
          const spec::SamplerConfig cfg0 = it0.cfg ? *it0.cfg : spec::SamplerConfig{};
          const bool use_relax0 = cfg0.greedy() && it0.relax_r > 0.0f;
          const bool want_lp0 = (it0.want_top_logprobs >= 0);
          spec::ds::Params dp0{};
          const bool has_pen0 = cfg0.penalty_last_n != 0 &&
                                (cfg0.repeat_penalty != 1.0f || cfg0.presence_penalty != 0.0f || cfg0.frequency_penalty != 0.0f);
          if (sp0.forced_toks.empty() && sp0.use_dflash && !has_pen0 &&
              can_use_gpu_ds(cfg0, use_relax0, want_lp0, /*allow_grammar_pen=*/true, it0.seed, dp0)) {
            const int cur_pos0 = eng_->position(it0.slot);
            const int rem_ctx0 = info_.max_context - cur_pos0;
            const int rem_tok0 = (it0.max_tokens_rem >= 0) ? it0.max_tokens_rem : rem_ctx0;
            const int eff_cap0 = std::max(0, std::min({sp0.cap, std::max(0, std::min(rem_ctx0, rem_tok0) - 1),
                                                       max_ver_d, std::max(0, max_wave_rows - 1)}));
            if (rem_ctx0 > 0 && eff_cap0 > 0) {
              std::vector<int32_t> chain_toks;
              int n_acc_drafts = 0;
              int32_t bonus = -1;
              std::function<bool(int32_t, std::vector<uint32_t>&)> gram_fn;
              spec::SamplerState gram_st;
              if (cfg0.grammar != nullptr) {
                gram_st = spec::advance(it0.st ? *it0.st : spec::SamplerState{}, cfg0, it0.root);
                gram_fn = [&](int32_t adv_tok, std::vector<uint32_t>& out_m) -> bool {
                  try {
                    if (adv_tok >= 0) gram_st = spec::advance(gram_st, cfg0, adv_tok);
                    LogitShapeRow sh{};
                    build_logit_shape_row(cfg0, gram_st, info_.n_vocab, sh);
                    if (!sh.has_mask()) return false;
                    out_m = std::move(sh.mask_words);
                    return true;
                  } catch (const std::exception&) {
                    return false;
                  }
                };
              }
              st_dirty = true;
              if (eng_->dflash_propose_and_verify_ds(it0.slot, it0.root, eff_cap0, cur_pos0, dp0,
                                                     chain_toks, n_acc_drafts, bonus, gram_fn)) {
                std::vector<int32_t> acc_draft_toks;
                acc_draft_toks.reserve(static_cast<size_t>(n_acc_drafts));
                for (int i = 0; i < n_acc_drafts; ++i) {
                  acc_draft_toks.push_back(chain_toks[static_cast<size_t>(1 + i)]);
                }
                std::vector<int32_t> out_toks = acc_draft_toks;
                out_toks.push_back(bonus);
                commit_sampler_state(it0.st, cfg0, it0.root, acc_draft_toks);
                append_slot_hist(it0.slot, &it0.root, 1);
                if (!acc_draft_toks.empty()) {
                  append_slot_hist(it0.slot, acc_draft_toks.data(), acc_draft_toks.size());
                }
                ChainCommitIn cm0{};
                cm0.slot = it0.slot;
                cm0.tokens = chain_toks;
                cm0.n_accept_total = 1 + n_acc_drafts;
                st_dirty = true;
                eng_->commit_chains({cm0});
                st_dirty = true;
                st_.decode_rows += chain_toks.size();
                it0.out = std::move(out_toks);
                it0.drafted = static_cast<int>(chain_toks.size()) - 1;
                it0.flags = check_eos_flags(it0, it0.out);
                w0 += 1;
                continue;
              }
            }
          }
        }

        std::vector<spec::SamplerConfig> cfgs(wb);
        std::vector<spec::PhiloxDecider> decs;
        decs.reserve(wb);
        std::vector<spec::DraftTree> trees(wb);
        std::vector<ChainVerifyIn> vin(wb);
        std::vector<uint8_t> fast_greedy(wb, 0);
        std::vector<uint8_t> ver_gpu_shaped(wb, 0);
        std::vector<int> ver_topk(wb, 0);
        std::vector<uint8_t> item_failed(wb, 0);
        bool any_vin_logits = false;
        int actual_wave_rows = 0;

        for (size_t k = 0; k < wb; ++k) {
          const auto& sp = spec_plans[w0 + k];
          auto& it = items[sp.item_idx];
          cfgs[k] = it.cfg ? *it.cfg : spec::SamplerConfig{};
          fast_greedy[k] = is_unconstrained_greedy(cfgs[k]) ? 1 : 0;
          decs.emplace_back(it.seed);

          try {
            const int cur_pos = eng_->position(it.slot);
            const int rem_ctx_now = info_.max_context - cur_pos;
            const int rem_tok_now = (it.max_tokens_rem >= 0) ? it.max_tokens_rem : rem_ctx_now;
            const int eff_cap = std::max(0, std::min({sp.cap, std::max(0, std::min(rem_ctx_now, rem_tok_now) - 1),
                                                      max_ver_d, std::max(0, max_wave_rows - actual_wave_rows - 1)}));
            if (rem_ctx_now <= 0) {
              fail_request(it.slot, "gemma4: slot {} reached max_context {}", it.slot, info_.max_context);
            }

            spec::TreePolicy pol = it.policy;
            pol.branch = 1;
            if (!sp.forced_toks.empty()) {
              const int use_f = std::min(static_cast<int>(sp.forced_toks.size()), eff_cap);
              pol.max_nodes = use_f;
              pol.max_depth = use_f;
              pol.kind = spec::ProposalMode::Deterministic;
              spec::TreeBuilder tb(it.root, cur_pos, pol, decs[k]);
              for (int j = 0; j < use_f && !tb.done() && !tb.want().empty(); ++j) {
                tb.feed({spec::point_mass(sp.forced_toks[static_cast<size_t>(j)])});
              }
              trees[k] = tb.take();
            } else {
              // Native DFlash B=16 single-pass parallel block proposal
              const bool need_df_logits = !fast_greedy[k];
              std::vector<int32_t> df_toks;
              std::vector<float> df_logits;
              if (eff_cap > 0) {
                eng_->dflash_propose(it.slot, it.root, eff_cap, df_toks,
                                     need_df_logits, need_df_logits ? &df_logits : nullptr);
              }
              const int n_prop = std::min(static_cast<int>(df_toks.size()), eff_cap);
              pol.max_nodes = n_prop;
              pol.max_depth = n_prop;
              pol.kind = cfgs[k].greedy() ? spec::ProposalMode::Deterministic : spec::ProposalMode::Sampled;
              spec::TreeBuilder tb(it.root, cur_pos, pol, decs[k]);
              if (!need_df_logits) {
                for (int step = 0; step < n_prop && !tb.done() && !tb.want().empty(); ++step) {
                  tb.feed({spec::point_mass(df_toks[static_cast<size_t>(step)])});
                }
              } else {
                spec::SamplerState ds = it.st ? *it.st : spec::SamplerState{};
                ds = spec::advance(ds, cfgs[k], it.root);
                const size_t V = static_cast<size_t>(info_.n_vocab);
                for (int step = 0; step < n_prop && !tb.done() && !tb.want().empty(); ++step) {
                  const float* row_lg = df_logits.data() + static_cast<size_t>(step) * V;
                  spec::Dist q;
                  try {
                    q = spec::make_dist(row_lg, info_.n_vocab, cfgs[k], ds);
                  } catch (const std::exception&) {
                    q = spec::Dist{};
                  }
                  const size_t prev_n = tb.tree().nodes.size();
                  tb.feed({q});
                  if (tb.tree().nodes.size() > prev_n) {
                    ds = spec::advance(ds, cfgs[k], tb.tree().nodes.back().token);
                  }
                }
              }
              trees[k] = tb.take();
            }

            // Optional post-draft Grammar Jump tail extension strictly bounded by per-request & wave budget
            const int cur_drafts = static_cast<int>(trees[k].nodes.size()) - 1;
            const int ext_room = std::max(0, eff_cap - cur_drafts);
            if (grammar_jump_on && cfgs[k].greedy() && cfgs[k].grammar != nullptr && ext_room > 0) {
              spec::SamplerState gs = it.st ? *it.st : spec::SamplerState{};
              for (const auto& nd : trees[k].nodes) gs = spec::advance(gs, cfgs[k], nd.token);
              const std::vector<int32_t> tail_forced = cfgs[k].grammar->forced_tokens(gs.grammar_state, ext_room);
              if (!tail_forced.empty()) {
                spec::append_chain_suffix(trees[k], tail_forced.data(), static_cast<int>(tail_forced.size()));
              }
            }

            vin[k].slot = it.slot;
            vin[k].tokens.reserve(trees[k].nodes.size());
            for (const auto& nd : trees[k].nodes) vin[k].tokens.push_back(nd.token);
            actual_wave_rows += static_cast<int>(vin[k].tokens.size());
            st_dirty = true;
            st_.decode_rows += vin[k].tokens.size();

            const bool use_relax = cfgs[k].greedy() && it.relax_r > 0.0f && !cfg_.exact_mode && !cfg_.reproducible;
            const bool want_lp = (it.want_top_logprobs >= 0);
            int vtk = 0;
            if (fast_greedy[k] && !use_relax && !want_lp) {
              vin[k].want_logits = false;
            } else if (!want_lp && can_use_gpu_shaped(cfgs[k], use_relax, false, gpu_topk_enabled_, vtk)) {
              bool shape_ok = true;
              const size_t nn = trees[k].nodes.size();
              std::vector<LogitShapeRow> shs(nn);
              std::vector<spec::SamplerState> node_states(nn);
              const spec::SamplerState base_st = it.st ? *it.st : spec::SamplerState{};
              for (size_t v = 0; v < nn; ++v) {
                const spec::SamplerState& prev =
                    (v == 0) ? base_st : node_states[static_cast<size_t>(trees[k].nodes[v].parent)];
                node_states[v] = spec::advance(prev, cfgs[k], trees[k].nodes[v].token);
                try {
                  build_logit_shape_row(cfgs[k], node_states[v], info_.n_vocab, shs[v]);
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
          } catch (const RequestError& re) {
            item_failed[k] = 1;
            it.error_status = re.http_status > 0 ? re.http_status : 400;
            it.error_msg = re.what();
          }
        }

        if (any_vin_logits) {
          for (size_t k = 0; k < wb; ++k) {
            if (!item_failed[k] && ver_gpu_shaped[k]) {
              ver_gpu_shaped[k] = 0;
              ver_topk[k] = 0;
              vin[k].want_logits = true;
              vin[k].top_k = 0;
              vin[k].shapes.clear();
            }
          }
        }

        std::vector<ChainVerifyIn> active_vin;
        std::vector<size_t> active_map;
        active_vin.reserve(wb);
        active_map.reserve(wb);
        int sum_active_rows = 0;
        for (size_t k = 0; k < wb; ++k) {
          if (item_failed[k]) continue;
          const int ntok = static_cast<int>(vin[k].tokens.size());
          if (ntok < 1 || ntok > eng_->max_verify_chain_len() ||
              eng_->position(vin[k].slot) + ntok > info_.max_context ||
              sum_active_rows + ntok > max_wave_rows) {
            auto& it = items[spec_plans[w0 + k].item_idx];
            item_failed[k] = 1;
            it.error_status = 400;
            it.error_msg = "gemma4: speculative chain exceeds context or row capacity";
            continue;
          }
          sum_active_rows += ntok;
          active_vin.push_back(vin[k]);
          active_map.push_back(k);
        }

        if (active_vin.empty()) {
          w0 += wb;
          continue;
        }

        std::vector<ChainVerifyOut> vout;
        st_dirty = true;
        eng_->verify_chains(active_vin, vout);

        std::vector<ChainCommitIn> commits(active_vin.size());
        for (size_t ai = 0; ai < active_map.size(); ++ai) {
          const size_t k = active_map[ai];
          auto& it = items[spec_plans[w0 + k].item_idx];
          const auto& t = trees[k];
          const auto& vo = vout[ai];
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
                      spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                      for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                      spec::apply_mask_and_penalties(z, cfgs[k], s);
                      return z;
                    },
                    static_cast<double>(it.relax_r),
                    std::nullopt,
                    [&](int32_t tok) { return is_protected_token(tok, it); });
              }
              it.relaxed = ar.rejections;
            } else if (fast_greedy[k]) {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                pd[static_cast<size_t>(v)] = spec::point_mass(vo.argmax[static_cast<size_t>(v)]);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            } else if (ver_gpu_shaped[k]) {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                const size_t vi = static_cast<size_t>(v);
                if (ver_topk[k] == 0) {
                  if (vo.argmax[vi] < 0) fail_request(it.slot, "sampler: every token is masked");
                  pd[vi] = spec::point_mass(vo.argmax[vi]);
                } else {
                  pd[vi] = make_dist_from_topk(vo.topk[vi], cfgs[k]);
                }
                return pd[vi];
              }, decs[k]);
            } else {
              std::vector<spec::Dist> pd(t.nodes.size());
              ar = spec::verify_tree(t, [&](int32_t v) -> const spec::Dist& {
                spec::SamplerState s = it.st ? *it.st : spec::SamplerState{};
                for (int32_t i = 0; i <= v; ++i) s = spec::advance(s, cfgs[k], t.nodes[static_cast<size_t>(i)].token);
                pd[static_cast<size_t>(v)] =
                    spec::make_dist(vo.logits[static_cast<size_t>(v)].data(), info_.n_vocab, cfgs[k], s);
                return pd[static_cast<size_t>(v)];
              }, decs[k]);
            }

            if (it.want_top_logprobs >= 0) {
              it.logprobs.reserve(ar.tokens.size());
              spec::SamplerState lps = spec::advance(it.st ? *it.st : spec::SamplerState{}, cfgs[k], t.nodes[0].token);
              for (size_t idx = 0; idx < ar.tokens.size(); ++idx) {
                const int32_t src_node = (idx == 0) ? 0 : ar.path[idx - 1];
                std::vector<float> z_lp = vo.logits[static_cast<size_t>(src_node)];
                if (!z_lp.empty()) spec::apply_mask_and_penalties(z_lp, cfgs[k], lps);
                it.logprobs.push_back(
                    serve::compute_token_logprob(z_lp.data(), z_lp.size(), ar.tokens[idx], it.want_top_logprobs));
                if (idx < ar.path.size()) {
                  lps = spec::advance(lps, cfgs[k], t.nodes[static_cast<size_t>(ar.path[idx])].token);
                }
              }
            }

            std::vector<int32_t> acc_draft_toks;
            for (int32_t v : ar.path) acc_draft_toks.push_back(t.nodes[static_cast<size_t>(v)].token);
            commit_sampler_state(it.st, cfgs[k], it.root, acc_draft_toks);
            append_slot_hist(it.slot, &it.root, 1);
            if (!acc_draft_toks.empty()) {
              append_slot_hist(it.slot, acc_draft_toks.data(), acc_draft_toks.size());
            }

            commits[ai].slot = it.slot;
            commits[ai].tokens = active_vin[ai].tokens;
            commits[ai].n_accept_total = 1 + static_cast<int>(ar.path.size());

            it.out = std::move(ar.tokens);
            it.drafted = t.draft_nodes();
            it.flags = check_eos_flags(it, it.out);
          } catch (const RequestError& re) {
            append_slot_hist(it.slot, &it.root, 1);
            it.error_status = re.http_status > 0 ? re.http_status : 400;
            it.error_msg = re.what();
            commits[ai].slot = it.slot;
            commits[ai].tokens = active_vin[ai].tokens;
            commits[ai].n_accept_total = 1;
          } catch (const std::exception& e) {
            append_slot_hist(it.slot, &it.root, 1);
            it.error_status = 400;
            it.error_msg = e.what();
            commits[ai].slot = it.slot;
            commits[ai].tokens = active_vin[ai].tokens;
            commits[ai].n_accept_total = 1;
          }
        }
        st_dirty = true;
        eng_->commit_chains(commits);
        w0 += wb;
      }
    }

    st_dirty = true;
    st_.windows += 1;
    st_.decode_ms += (now_sec() - t0) * 1e3;
    const EngineStats es = eng_->stats();
    st_.misses = es.expert_misses;
    st_.miss_bytes = es.expert_miss_bytes;
    sync_cached_stats_locked(&es);
    st_dirty = false;
  }

  serve::SnapshotId snapshot(int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) return -1;
    const double t0 = now_sec();
    const int64_t id = eng_->snapshot_slot(slot);
    if (id >= 0) {
      if (slot >= 0 && static_cast<size_t>(slot) < slot_hist_.size()) {
        snap_hist_[id] = slot_hist_[static_cast<size_t>(slot)];
      }
      st_.snapshots += 1;
      st_.snapshot_ms += (now_sec() - t0) * 1e3;
      sync_cached_stats_locked();
    }
    return id;
  }

  bool restore(serve::SnapshotId id, int slot) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_.load(std::memory_order_relaxed) || !eng_) return false;
    const double t0 = now_sec();
    const bool ok = eng_->restore_slot(id, slot);
    if (ok) {
      if (slot >= 0 && static_cast<size_t>(slot) < slot_hist_.size()) {
        const auto it = snap_hist_.find(id);
        if (it != snap_hist_.end()) slot_hist_[static_cast<size_t>(slot)] = it->second;
        else slot_hist_[static_cast<size_t>(slot)].clear();
      }
      st_.restores += 1;
      st_.restore_ms += (now_sec() - t0) * 1e3;
      sync_cached_stats_locked();
    }
    return ok;
  }

  void drop(serve::SnapshotId id) override {
    std::lock_guard<std::mutex> lk(mu_);
    snap_hist_.erase(id);
    if (eng_) eng_->free_snapshot(id);
  }

  int snapshot_position(serve::SnapshotId id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    return eng_ ? eng_->snapshot_position(id) : -1;
  }

  bool sleep() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (sleeping_.load(std::memory_order_relaxed)) return true;
    eng_.reset();
    snap_hist_.clear();
    for (auto& h : slot_hist_) h.clear();
    {
      std::lock_guard<std::mutex> stat_lk(stat_mu_);
      sleeping_.store(true, std::memory_order_release);
    }
    return true;
  }

  bool wake() override {
    std::lock_guard<std::mutex> lk(mu_);
    if (!sleeping_.load(std::memory_order_relaxed)) return true;
    eng_ = std::make_unique<Gemma4Engine>(mf_, mb_, cfg_);
    slot_hist_.assign(static_cast<size_t>(std::max(0, info_.max_slots)), {});
    publish_engine_state_locked();
    return true;
  }

  bool sleeping() const override {
    return sleeping_.load(std::memory_order_acquire);
  }

  serve::BackendStats stats() const override {
    std::lock_guard<std::mutex> lk(stat_mu_);
    return cached_st_;
  }

  std::string status_json() const override {
    if (sleeping_.load(std::memory_order_acquire)) {
      return "{\"arch\":\"gemma4\",\"sleeping\":true}";
    }
    EngineStats es{};
    CachedEngineInfo ei{};
    {
      std::lock_guard<std::mutex> lk(stat_mu_);
      if (sleeping_.load(std::memory_order_relaxed)) {
        return "{\"arch\":\"gemma4\",\"sleeping\":true}";
      }
      es = cached_es_;
      ei = cached_ei_;
    }
    const double etau = es.dflash_windows > 0
                            ? 1.0 + static_cast<double>(es.dflash_accepted) / static_cast<double>(es.dflash_windows)
                            : 1.0;
    return std::format(
        "{{\"arch\":\"gemma4\",\"world\":{},\"p2p\":{},\"offloading\":{},\"expert_residency\":{:.4f},"
        "\"kv_ram_layers\":{},\"dflash\":{},\"dflash_block\":{},\"dflash_etau\":{:.3f},\"prefill_tokens\":{},\"decode_tokens\":{}}}",
        info_.tp_ep ? ei.world_size : 1,
        ei.p2p_nvlink ? "true" : "false",
        info_.offloading ? "true" : "false",
        info_.expert_residency,
        ei.kv_ram_layers,
        info_.drafter ? "true" : "false",
        ei.dflash_block_size,
        etau,
        es.prefill_tokens,
        es.decode_tokens);
  }

 private:
  void sync_cached_stats_locked(const EngineStats* pre_fetched_es = nullptr) noexcept {
    const EngineStats es = pre_fetched_es ? *pre_fetched_es : (eng_ ? eng_->stats() : EngineStats{});
    std::lock_guard<std::mutex> lk(stat_mu_);
    cached_st_ = st_;
    if (pre_fetched_es || eng_) cached_es_ = es;
  }

  void publish_engine_state_locked() noexcept {
    if (!eng_) return;
    const EngineInfo& engine_info = eng_->info();
    CachedEngineInfo new_ei{};
    new_ei.world_size = engine_info.world_size;
    new_ei.p2p_nvlink = engine_info.p2p_nvlink;
    new_ei.kv_ram_layers = engine_info.kv_ram_layers;
    new_ei.dflash_block_size = engine_info.dflash_block_size;
    const EngineStats new_es = eng_->stats();
    std::lock_guard<std::mutex> lk(stat_mu_);
    cached_ei_ = new_ei;
    cached_st_ = st_;
    cached_es_ = new_es;
    sleeping_.store(false, std::memory_order_release);
  }

  struct StatsSyncGuard {
    Gemma4GpuBackend& self;
    bool& dirty;
    StatsSyncGuard(Gemma4GpuBackend& s, bool& d) noexcept : self(s), dirty(d) {}
    StatsSyncGuard(const StatsSyncGuard&) = delete;
    StatsSyncGuard& operator=(const StatsSyncGuard&) = delete;
    ~StatsSyncGuard() {
      if (dirty) self.sync_cached_stats_locked();
    }
  };

  void append_slot_hist(int slot, const int32_t* toks, size_t n) {
    if (slot < 0 || static_cast<size_t>(slot) >= slot_hist_.size() || !toks || n == 0) return;
    auto& h = slot_hist_[static_cast<size_t>(slot)];
    if (n >= 4096u) {
      h.assign(toks + (n - 4096u), toks + n);
      return;
    }
    h.insert(h.end(), toks, toks + n);
    if (h.size() > 6144u) {
      h.erase(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(h.size() - 4096u));
    }
  }

  bool is_protected_token(int32_t tok, const serve::DecodeItem& it) const {
    if (tok < 256) return true;
    const auto u = static_cast<size_t>(tok);
    if (u < protected_tokens_.size() && protected_tokens_[u] != 0) return true;
    if (std::find(info_.eos.begin(), info_.eos.end(), tok) != info_.eos.end()) return true;
    if (it.stop_tokens &&
        std::find(it.stop_tokens->begin(), it.stop_tokens->end(), tok) != it.stop_tokens->end()) {
      return true;
    }
    return false;
  }

  const gguf::ModelFiles& mf_;
  const model::ModelBinding& mb_;
  Gemma4Config cfg_;
  std::unique_ptr<Gemma4Engine> eng_;
  std::shared_ptr<vision::VisionEncoder> vision_;
  std::atomic<bool> sleeping_{false};
  serve::BackendInfo info_;
  int base_draft_depth_ = 0;
  bool gpu_topk_enabled_ = true;
  std::vector<uint8_t> protected_tokens_;
  std::vector<std::vector<int32_t>> slot_hist_;
  std::map<int64_t, std::vector<int32_t>> snap_hist_;
  mutable std::mutex mu_;
  mutable std::mutex stat_mu_;
  serve::BackendStats st_{};
  serve::BackendStats cached_st_{};
  EngineStats cached_es_{};
  struct CachedEngineInfo {
    int world_size = 1;
    bool p2p_nvlink = false;
    int kv_ram_layers = 0;
    int dflash_block_size = 0;
  } cached_ei_{};
};

struct DecodeSeqResult {
  int produced = 0;
  double gen_sec = 0.0;
  bool stopped = false;
};

DecodeSeqResult run_decode_sequence(Gemma4Engine& eng,
                                    const std::vector<int32_t>& prompt,
                                    int max_tokens,
                                    int draft_depth,
                                    bool keep_logits,
                                    const std::vector<int32_t>* stop_ids,
                                    std::vector<int32_t>* out_tokens,
                                    std::vector<std::vector<float>>* out_logits) {
  DecodeSeqResult res;
  if (out_tokens) out_tokens->clear();
  if (out_logits) out_logits->clear();

  const int sl = eng.open_slot();
  if (sl < 0) fail("gemma4: no free slot");
  struct SlotGuard {
    Gemma4Engine& e;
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

  const int max_ctx = eng.info().max_context;
  const int max_ver_d = std::max(1, eng.max_verify_chain_len() - 1);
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
    if (draft_depth > 0 && !keep_logits && eng.can_dflash(sl) && rem_gen > 1 && rem_ctx >= 2) {
      const int d = std::min({draft_depth, eng.dflash_block_size() - 1, max_ver_d, rem_gen - 1, rem_ctx - 1});
      std::vector<int32_t> draft_toks;
      eng.dflash_propose(sl, next_tok, d, draft_toks, false, nullptr);
      std::vector<int32_t> chain{next_tok};
      chain.insert(chain.end(), draft_toks.begin(), draft_toks.end());
      std::vector<ChainVerifyOut> vo;
      eng.verify_chains({ChainVerifyIn{sl, chain, false, 0, {}}}, vo);
      int n_acc_drafts = 0;
      for (size_t step = 0; step + 1 < chain.size(); ++step) {
        if (vo[0].argmax[step] == chain[step + 1]) ++n_acc_drafts;
        else break;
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
      eng.commit_chains({{sl, chain, n_commit}});
      res.produced += n_emit;
      if (hit_stop) {
        res.stopped = true;
        break;
      }
      next_tok = vo[0].argmax[static_cast<size_t>(n_acc_drafts)];
    } else {
      if (out_tokens) out_tokens->push_back(next_tok);
      ++res.produced;
      if (res.produced < max_tokens) {
        if (eng.position(sl) >= max_ctx) break;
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

Gemma4Config parse_gemma4_config(const std::map<std::string, std::string>& o,
                                 int default_slots, int default_ctx, int default_draft_depth,
                                 std::string* resolved_mode_label,
                                 bool probe_devices) {
  Opt norm = o;
  plan::normalize_cli_gpu_selection_opts(norm);

  const kern::Selection sel = serve::build_serve_selection(norm);
  plan::validate_gemma4_cli_opts(norm, sel);

  Gemma4Config c;
  c.devices = parse_device_list(norm, probe_devices);
  c.max_requests = has_opt(norm, "max-requests") ? cli::parse_strict_int(get_opt(norm, "max-requests"), "--max-requests")
                   : (has_opt(norm, "slots") ? cli::parse_strict_int(get_opt(norm, "slots"), "--slots")
                      : (has_opt(norm, "requests") ? cli::parse_strict_int(get_opt(norm, "requests"), "--requests") : default_slots));
  if (c.max_requests < 1 || c.max_requests > 4096) {
    fail("gemma4: --max-requests {}: expected in [1, 4096]", c.max_requests);
  }
  const bool has_num_mctx = has_opt(norm, "max-context") && !is_auto_kw(get_opt(norm, "max-context"));
  const bool has_num_ctx = has_opt(norm, "ctx") && !is_auto_kw(get_opt(norm, "ctx"));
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
    c.max_context = choose_gemma4_auto_ctx(min_avail, min_phys, std::max<size_t>(1, c.devices.size()), c.max_requests, 0);
    std::fprintf(stderr,
                 "[gemma4] --ctx auto selected max_context=%d (usable_vram=%.2f GB/GPU, slots=%d, devs=%zu)\n",
                 c.max_context, static_cast<double>(min_avail) / 1e9, c.max_requests, c.devices.size());
  } else {
    c.max_context = default_ctx;
  }
  if (c.max_context < 2) fail("gemma4: --max-context {}: expected >= 2", c.max_context);
  if (has_opt(norm, "max-rows")) {
    c.max_rows = cli::parse_strict_int(get_opt(norm, "max-rows"), "--max-rows");
    if (c.max_rows < 1 || c.max_rows > 65536) fail("gemma4: --max-rows {}: expected in [1, 65536]", c.max_rows);
  }
  if (has_opt(norm, "chunk")) {
    c.prefill_chunk = cli::parse_strict_int(get_opt(norm, "chunk"), "--chunk");
    if (c.prefill_chunk < 1) fail("gemma4: --chunk {}: expected >= 1", c.prefill_chunk);
    c.prefill_chunk_explicit = true;
  }
  if (has_opt(norm, "expert-vram-gb")) {
    c.expert_vram_gb = cli::parse_strict_double(get_opt(norm, "expert-vram-gb"), "--expert-vram-gb");
    if (c.expert_vram_gb > 1e6) fail("gemma4: --expert-vram-gb {}: expected <= 1000000", c.expert_vram_gb);
  }
  if (has_opt(norm, "vram-margin-gb")) {
    c.vram_margin_gb = cli::parse_strict_double(get_opt(norm, "vram-margin-gb"), "--vram-margin-gb");
    if (c.vram_margin_gb < 0.0 || c.vram_margin_gb > 1e6) {
      fail("gemma4: --vram-margin-gb {}: expected in [0, 1000000]", c.vram_margin_gb);
    }
    c.vram_margin_explicit = true;
  }
  if (has_opt(norm, "load-threads")) {
    c.load_threads = cli::parse_strict_int(get_opt(norm, "load-threads"), "--load-threads");
    if (c.load_threads < 0) fail("gemma4: --load-threads {}: expected >= 0", c.load_threads);
  }

  if (has_opt(norm, "drafter")) c.drafter_path = get_opt(norm, "drafter");
  else if (has_opt(norm, "dflash")) c.drafter_path = get_opt(norm, "dflash");
  else if (const auto env_g4 = platform::env_utf8("VX_G4_DFLASH"); env_g4 && !env_g4->empty()) c.drafter_path = *env_g4;
  else if (const auto env_dr = platform::env_utf8("VX_DRAFTER"); env_dr && !env_dr->empty()) c.drafter_path = *env_dr;

  c.draft_depth = default_draft_depth;
  if (has_opt(norm, "draft")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, 15);
      c.draft_depth_explicit = true;
    }
  } else if (has_opt(norm, "draft-depth")) {
    const std::optional<int> parsed = plan::parse_cli_draft_nodes(get_opt(norm, "draft-depth"));
    if (parsed.has_value()) {
      c.draft_depth = std::min(*parsed, 15);
      c.draft_depth_explicit = true;
    }
  }
  const bool no_draft = flag_on(norm, "no-spec") || flag_on(norm, "no-drafter");
  if (no_draft || c.draft_depth == 0) {
    c.draft_depth = 0;
    if (no_draft) c.drafter_path = "none";
  }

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

  std::optional<KvMode> cli_kv;
  bool cli_kv_was_set = false;
  if (has_opt(norm, "kv")) {
    const std::string kv_raw = get_opt(norm, "kv");
    std::string kv_low(cli::trim_ascii(kv_raw));
    for (char& ch : kv_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (!kv_low.empty() && kv_low != "auto") {
      cli_kv = parse_kv_mode(kv_low);
      if (!cli_kv.has_value()) {
        fail("gemma4: unknown --kv mode '{}' (supported: f16, k32, f32, k16v8, i8, k8v4, q4, auto)", kv_raw);
      }
      plan::validate_arch_kv_mode(model::ArchKind::Gemma4, *cli_kv, "gemma4");
      cli_kv_was_set = true;
    }
  }
  const plan::ResolvedCliKv rkv = plan::resolve_cli_kv_policy(sel, cli_kv, cli_kv_was_set);
  plan::validate_arch_kv_mode(model::ArchKind::Gemma4, rkv.mode, "gemma4");
  c.kv_mode = rkv.mode;
  c.kv_ram_policy = plan::resolve_cli_kv_ram(norm);
  c.kv_ram = (c.kv_ram_policy == KvRamPolicy::ForceOn);
  if (has_opt(norm, "vision-max-tokens")) {
    const int vmt = cli::parse_strict_int(get_opt(norm, "vision-max-tokens"), "--vision-max-tokens");
    if (vmt > 0) c.vision_max_tokens = std::min(vmt, c.max_context);
  }

  c.timing = flag_on(norm, "timing");
  c.trace_layers = flag_on(norm, "trace");
  return c;
}

std::unique_ptr<serve::Backend> make_gpu_backend(
    const gguf::ModelFiles& mf, const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt, std::string& notes) {
  return std::make_unique<Gemma4GpuBackend>(mf, mb, opt, notes);
}

int run_cli_kcheck(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                   const std::map<std::string, std::string>& opt) {
  Gemma4Config c = parse_gemma4_config(opt, 2, 1024, 0, nullptr, true);
  Gemma4Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());
  return eng.run_kcheck();
}

int run_cli_run(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                const std::map<std::string, std::string>& opt) {
  for (const char* unsup : {"kl-dump", "dump-kv"}) {
    if (has_opt(opt, unsup)) {
      fail("gemma4 run: --{} is not supported by the gemma4 backend", unsup);
    }
  }
  std::vector<std::string> files = has_opt(opt, "prompts") ? split_str(get_opt(opt, "prompts"), ',') : std::vector<std::string>{};
  if (has_opt(opt, "prompts-list")) {
    std::ifstream lf(platform::utf8_path(get_opt(opt, "prompts-list")));
    if (!lf) fail("gemma4: cannot read --prompts-list '{}'", get_opt(opt, "prompts-list"));
    for (std::string line; std::getline(lf, line);) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty() && line[0] != '#') files.push_back(line);
    }
  }
  if (files.empty()) fail("usage: vx run <gemma4.gguf> --prompts FILE[,FILE..] [--gen N] [--bench N] [options]");

  struct Seq {
    std::string name;
    std::vector<int32_t> prompt;
    std::vector<int32_t> gen;
    std::vector<std::vector<float>> logits;
  };
  std::vector<Seq> seqs;
  size_t longest = 0;
  for (const auto& f : files) {
    for (auto& cp : serve::load_cli_prompt_file(f, &mf, has_opt(opt, "raw"), has_opt(opt, "think"),
                                                mb.hp.effective_vocab(), /*is_mistral5=*/false, /*is_gemma4=*/true)) {
      Seq s;
      s.name = std::move(cp.name);
      s.prompt = std::move(cp.tokens);
      if (s.prompt.empty()) fail("gemma4: prompt '{}' has no tokens", f);
      longest = std::max(longest, s.prompt.size());
      seqs.push_back(std::move(s));
    }
  }

  std::vector<int32_t> stop_ids;
  if (has_opt(opt, "stop-ids")) {
    for (const auto& tok : split_str(get_opt(opt, "stop-ids"), ',')) {
      const int64_t sid = cli::parse_strict_i64(tok, "--stop-ids");
      if (sid < std::numeric_limits<int32_t>::min() || sid > std::numeric_limits<int32_t>::max()) {
        fail("gemma4: --stop-ids {}: out of int32 range", sid);
      }
      stop_ids.push_back(static_cast<int32_t>(sid));
    }
  }

  const int gen = has_opt(opt, "gen") ? cli::parse_strict_int(get_opt(opt, "gen"), "--gen") : 32;
  if (gen < 0) fail("gemma4: --gen must be >= 0, got {}", gen);
  const bool has_bench = has_opt(opt, "bench");
  const int bench_n = has_bench ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench") : 0;
  if (bench_n < 0) fail("gemma4: --bench must be >= 0, got {}", bench_n);
  const int reps = has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : 1;
  if (has_bench && reps < 1) fail("gemma4: --reps must be >= 1, got {}", reps);

  const bool batch = has_opt(opt, "batch");
  const bool check_inv = has_opt(opt, "check-invariance");
  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref") || check_inv;
  const int default_slots = (batch || check_inv) ? std::max<int>(2, static_cast<int>(seqs.size())) : 2;
  const int default_ctx = static_cast<int>(longest) + std::max({gen, bench_n, 256}) + 64;

  Gemma4Config c = parse_gemma4_config(opt, default_slots, default_ctx, keep ? 0 : 15, nullptr, true);
  if (check_inv) {
    const int need_rows = std::max<int>(2, static_cast<int>(seqs.size()));
    if (c.max_rows < need_rows) {
      fail("gemma4 run: --check-invariance with {} prompt(s) requires --max-rows >= {} (got {})",
           seqs.size(), need_rows, c.max_rows);
    }
    if (c.max_requests < need_rows) {
      fail("gemma4 run: --check-invariance with {} prompt(s) requires --max-requests >= {} (got {})",
           seqs.size(), need_rows, c.max_requests);
    }
  }
  Gemma4Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  auto run_batched_decode = [&](std::vector<Seq>& batch_seqs, int max_gen, bool want_logits,
                                const std::vector<int32_t>* stops_ptr, double* out_gen_sec, size_t* out_gen_toks) {
    struct Active {
      size_t idx = 0;
      int slot = -1;
      size_t fed = 0;
      int produced = 0;
      int32_t next_tok = -1;
      bool done = false;
    };
    const int max_ctx = eng.info().max_context;
    const int max_r = std::max(1, eng.info().max_rows);
    std::vector<Active> act(batch_seqs.size());
    struct Guard {
      Gemma4Engine& e;
      std::vector<Active>& a;
      ~Guard() {
        for (auto& x : a) {
          if (x.slot >= 0) {
            e.close_slot(x.slot);
            x.slot = -1;
          }
        }
      }
    } guard{eng, act};
    for (size_t i = 0; i < batch_seqs.size(); ++i) {
      batch_seqs[i].gen.clear();
      batch_seqs[i].logits.clear();
      act[i].idx = i;
      act[i].slot = eng.open_slot();
      if (act[i].slot < 0) fail("gemma4: no free slot for batched run (need {} slots, max_requests={})", batch_seqs.size(), eng.info().max_requests);
    }
    auto is_stop = [&](int32_t tok) -> bool {
      return stops_ptr && !stops_ptr->empty() &&
             std::find(stops_ptr->begin(), stops_ptr->end(), tok) != stops_ptr->end();
    };
    double gsec = 0.0;
    size_t gtok = 0;
    for (;;) {
      std::vector<size_t> live;
      bool any_gen_step = false;
      for (size_t i = 0; i < act.size(); ++i) {
        if (act[i].done) continue;
        if (act[i].fed < batch_seqs[i].prompt.size()) {
          live.push_back(i);
        } else {
          if (act[i].produced >= max_gen) {
            act[i].done = true;
            continue;
          }
          if (is_stop(act[i].next_tok)) {
            batch_seqs[i].gen.push_back(act[i].next_tok);
            ++act[i].produced;
            ++gtok;
            act[i].done = true;
            continue;
          }
          batch_seqs[i].gen.push_back(act[i].next_tok);
          ++act[i].produced;
          ++gtok;
          if (act[i].produced >= max_gen || eng.position(act[i].slot) >= max_ctx) {
            act[i].done = true;
            continue;
          }
          live.push_back(i);
          any_gen_step = true;
        }
      }
      if (live.empty()) break;
      const double ts0 = now_sec();
      for (size_t w0 = 0; w0 < live.size(); w0 += static_cast<size_t>(max_r)) {
        const size_t wb = std::min(static_cast<size_t>(max_r), live.size() - w0);
        std::vector<StepRowIn> rows(wb);
        for (size_t k = 0; k < wb; ++k) {
          const auto& a = act[live[w0 + k]];
          const int32_t tok = (a.fed < batch_seqs[a.idx].prompt.size())
                                  ? batch_seqs[a.idx].prompt[a.fed]
                                  : a.next_tok;
          rows[k] = StepRowIn{a.slot, tok, want_logits, 0, {}};
        }
        StepOut so;
        eng.decode_batch(rows, so);
        for (size_t k = 0; k < wb; ++k) {
          auto& a = act[live[w0 + k]];
          if (a.fed < batch_seqs[a.idx].prompt.size()) ++a.fed;
          a.next_tok = so.argmax[k];
          if (want_logits) batch_seqs[a.idx].logits.push_back(std::move(so.logits[k]));
        }
      }
      if (any_gen_step) gsec += (now_sec() - ts0);
    }
    if (out_gen_sec) *out_gen_sec += gsec;
    if (out_gen_toks) *out_gen_toks += gtok;
  };

  const int eff_draft = (eng.info().has_dflash && c.draft_depth > 0 && !keep && !batch) ? c.draft_depth : 0;
  const double t_all0 = now_sec();
  double gen_sec = 0.0;
  size_t gen_toks = 0;

  const bool skip_gen_loop = has_bench && gen == 0 && !keep && !has_opt(opt, "tokens-out");
  if (!skip_gen_loop) {
    const std::vector<int32_t>* stops_ptr = stop_ids.empty() ? nullptr : &stop_ids;
    if (batch) {
      run_batched_decode(seqs, gen, keep, stops_ptr, &gen_sec, &gen_toks);
    } else {
      for (auto& sq : seqs) {
        const DecodeSeqResult dr =
            run_decode_sequence(eng, sq.prompt, gen, eff_draft, keep, stops_ptr, &sq.gen, keep ? &sq.logits : nullptr);
        gen_sec += dr.gen_sec;
        gen_toks += sq.gen.size();
      }
    }
  }

  const double total_sec = now_sec() - t_all0;
  const EngineStats es = eng.stats();
  std::printf("run: %zu prompt(s) %s, %.2f s; generation %zu tokens in %.3f s = %.2f tok/s",
              seqs.size(), batch ? "as concurrent requests" : "one by one",
              total_sec, gen_toks, gen_sec, gen_sec > 0.0 ? gen_toks / gen_sec : 0.0);
  if (es.dflash_windows > 0) {
    const double etau = 1.0 + static_cast<double>(es.dflash_accepted) / static_cast<double>(es.dflash_windows);
    std::printf(" (DFlash B=%d E[tau]=%.2f accept=%llu/%llu)",
                eng.info().dflash_block_size, etau,
                static_cast<unsigned long long>(es.dflash_accepted),
                static_cast<unsigned long long>(es.dflash_drafted));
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
      if (!f) fail("gemma4: cannot write '{}'", p);
      for (size_t k = 0; k < seqs[i].prompt.size(); ++k) f << (k ? "," : "") << seqs[i].prompt[k];
      for (int32_t id : seqs[i].gen) f << "," << id;
      f << "\n";
    }
  }

  if (has_opt(opt, "logits-out")) {
    for (size_t i = 0; i < seqs.size(); ++i) {
      const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
      std::ofstream f(platform::utf8_path(p), std::ios::binary);
      if (!f) fail("gemma4: cannot write '{}'", p);
      for (const auto& r : seqs[i].logits) {
        f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * sizeof(float)));
      }
    }
  }

  int fails = 0;
  if (has_opt(opt, "kl-ref")) {
    const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
    if (refs.size() != seqs.size()) fail("gemma4: --kl-ref needs one file per prompt");
    for (size_t i = 0; i < seqs.size(); ++i) {
      std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
      if (!f) fail("gemma4: cannot read '{}'", refs[i]);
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

  if (check_inv) {
    std::vector<Seq> solo = seqs;
    for (auto& sq : solo) {
      (void)run_decode_sequence(eng, sq.prompt, gen, 0, true, nullptr, &sq.gen, &sq.logits);
    }
    auto compare = [&](const char* what, const std::vector<Seq>& multi, const std::vector<size_t>& idx) {
      for (size_t j = 0; j < idx.size(); ++j) {
        const Seq& a = solo[idx[j]];
        const Seq& b = multi[j];
        size_t diff_pos = 0, first = SIZE_MAX;
        const size_t np = std::min(a.logits.size(), b.logits.size());
        for (size_t p = 0; p < np; ++p) {
          if (a.logits[p].size() != b.logits[p].size() ||
              std::memcmp(a.logits[p].data(), b.logits[p].data(), a.logits[p].size() * sizeof(float)) != 0) {
            ++diff_pos;
            if (first == SIZE_MAX) first = p;
          }
        }
        const bool same_tokens = (a.gen == b.gen);
        const bool ok = (diff_pos == 0 && same_tokens && np == a.logits.size() && np == b.logits.size());
        fails += !ok;
        std::printf("%s invariance %s: N=1 vs %s (N=%zu), %zu positions, %zu with any bit difference%s, generated tokens %s\n",
                    ok ? "ok  " : "FAIL", a.name.c_str(), what, multi.size(), np, diff_pos,
                    first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str(),
                    same_tokens ? "equal" : "differ");
      }
    };
    std::vector<size_t> all(seqs.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    if (seqs.size() >= 2) {
      std::vector<Seq> m = seqs;
      run_batched_decode(m, gen, true, nullptr, nullptr, nullptr);
      compare("all together", m, all);

      std::vector<size_t> rev(all.rbegin(), all.rend());
      std::vector<Seq> mr;
      for (size_t i : rev) mr.push_back(seqs[i]);
      run_batched_decode(mr, gen, true, nullptr, nullptr, nullptr);
      compare("reverse row order", mr, rev);
    } else if (c.max_requests >= 2 && c.max_rows >= 2) {
      std::vector<size_t> dup = {0, 0};
      std::vector<Seq> m = {seqs[0], seqs[0]};
      run_batched_decode(m, gen, true, nullptr, nullptr, nullptr);
      compare("2 repeated rows", m, dup);
    } else {
      fail("gemma4 run: --check-invariance needs at least 2 prompts or --max-requests/--max-rows >= 2");
    }
    if (seqs.size() >= 3 && c.max_rows >= 3) {
      std::vector<size_t> three = {0, 1, 2};
      std::vector<Seq> m(seqs.begin(), seqs.begin() + 3);
      run_batched_decode(m, gen, true, nullptr, nullptr, nullptr);
      compare("3 rows", m, three);
    }
  }

  if (has_bench) {
    double best_tps = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
      eng.reset_stats();
      if (batch) {
        std::vector<Seq> bseqs = seqs;
        double bsec = 0.0;
        size_t btok = 0;
        run_batched_decode(bseqs, bench_n, false, nullptr, &bsec, &btok);
        const double tps = bsec > 0.0 ? static_cast<double>(btok) / bsec : 0.0;
        best_tps = std::max(best_tps, tps);
        std::printf("bench #%d (batch N=%zu): %zu tok in %.3f s = %.2f tok/s\n",
                    rep, bseqs.size(), btok, bsec, tps);
      } else {
        const DecodeSeqResult br =
            run_decode_sequence(eng, seqs[0].prompt, bench_n, eff_draft, false, nullptr, nullptr, nullptr);
        const double tps = br.gen_sec > 0.0 ? static_cast<double>(br.produced) / br.gen_sec : 0.0;
        best_tps = std::max(best_tps, tps);
        const EngineStats bes = eng.stats();
        std::printf("bench #%d: %d tok in %.3f s = %.2f tok/s", rep, br.produced, br.gen_sec, tps);
        if (bes.dflash_windows > 0) {
          std::printf(" (E[tau]=%.2f)", 1.0 + static_cast<double>(bes.dflash_accepted) / static_cast<double>(bes.dflash_windows));
        }
        std::printf("\n");
      }
    }
    if (reps > 1) std::printf("bench best-of-%d: %.2f tok/s\n", reps, best_tps);
  }
  return fails ? 2 : 0;
}

int run_cli_prefill(const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                    const std::map<std::string, std::string>& opt) {
  for (const char* unsup : {"check-mixed", "check-window", "kl-dump", "debug-layers"}) {
    if (has_opt(opt, unsup)) {
      fail("gemma4 prefill: --{} is not supported by the gemma4 backend", unsup);
    }
  }
  if (!has_opt(opt, "prompts")) {
    fail("usage: vx-prefill prefill <gemma4.gguf> --prompts FILE[,FILE..] [--bench N] [--chunk C] [options]");
  }
  const auto files = split_str(get_opt(opt, "prompts"), ',');
  if (files.empty()) fail("gemma4 prefill: --prompts must specify at least one token file");

  std::vector<std::vector<int32_t>> prompts;
  std::vector<std::string> prompt_names;
  size_t longest = 0;
  for (const auto& f : files) {
    for (auto& cp : serve::load_cli_prompt_file(f, &mf, has_opt(opt, "raw"), has_opt(opt, "think"),
                                                mb.hp.effective_vocab(), /*is_mistral5=*/false, /*is_gemma4=*/true)) {
      if (cp.tokens.empty()) fail("gemma4: prompt '{}' has no tokens", cp.name);
      longest = std::max(longest, cp.tokens.size());
      prompt_names.push_back(std::move(cp.name));
      prompts.push_back(std::move(cp.tokens));
    }
  }

  const bool check_chunks = has_opt(opt, "check-chunks");
  const bool check_together = has_opt(opt, "check-together");
  if (check_together && prompts.size() < 2) {
    fail("gemma4 prefill: --check-together requires at least 2 prompts");
  }
  std::vector<int> check_chunk_sizes;
  int max_check_chunk = 0;
  if (check_chunks) {
    const auto entries = split_str(get_opt(opt, "check-chunks"), ',');
    if (entries.empty()) fail("gemma4 prefill: --check-chunks requires at least one chunk size");
    for (const auto& cs : entries) {
      if (cs.find(':') != std::string::npos) {
        fail("gemma4 prefill: --check-chunks '{}' does not support :sub syntax on gemma4 (use plain chunk sizes such as 64,128)", cs);
      }
      const int ch = cli::parse_strict_int(cs, "--check-chunks");
      if (ch < 1) fail("gemma4 prefill: invalid chunk size '{}' in --check-chunks", cs);
      check_chunk_sizes.push_back(ch);
      max_check_chunk = std::max(max_check_chunk, ch);
    }
  }

  const int default_slots = check_together ? std::max<int>(2, static_cast<int>(prompts.size())) : 2;
  const int default_ctx = static_cast<int>(longest) + 64;
  Gemma4Config c = parse_gemma4_config(opt, default_slots, default_ctx, 0, nullptr, true);
  const int base_chunk = c.prefill_chunk;
  if (max_check_chunk > c.prefill_chunk) {
    c.prefill_chunk = max_check_chunk;  // size max_batch and SWA ring headroom for largest requested check chunk
  }
  Gemma4Engine eng(mf, mb, c);
  std::printf("%s", eng.info().load_report.c_str());

  const bool keep = has_opt(opt, "logits-out") || has_opt(opt, "kl-ref") || check_chunks || check_together;
  int fails = 0;

  std::vector<std::vector<std::vector<float>>> all_lg(prompts.size());
  std::vector<int32_t> base_next(prompts.size(), -1);
  if (keep) {
    for (size_t i = 0; i < prompts.size(); ++i) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, true, &all_lg[i], base_chunk);
      const double dt = now_sec() - t0;
      eng.close_slot(sl);
      base_next[i] = next_tok;
      std::printf("prefill %s: %zu tok in %.3f s = %.1f tok/s, next=%d\n",
                  prompt_names[i].c_str(), prompts[i].size(), dt, dt > 0.0 ? prompts[i].size() / dt : 0.0, next_tok);
    }
    if (has_opt(opt, "logits-out")) {
      for (size_t i = 0; i < prompts.size(); ++i) {
        const std::string p = std::format("{}.{}.f32", get_opt(opt, "logits-out"), i);
        std::ofstream f(platform::utf8_path(p), std::ios::binary);
        for (const auto& row : all_lg[i]) {
          f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
        }
      }
    }
    if (has_opt(opt, "kl-ref")) {
      const auto refs = split_str(get_opt(opt, "kl-ref"), ',');
      if (refs.size() != prompts.size()) fail("gemma4: --kl-ref needs one file per prompt");
      for (size_t i = 0; i < prompts.size(); ++i) {
        std::ifstream f(platform::utf8_path(refs[i]), std::ios::binary);
        if (!f) fail("gemma4: cannot read '{}'", refs[i]);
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
        const bool ok = n == all_lg[i].size() && n > 0 && (sum / static_cast<double>(n)) <= 1e-3;
        fails += !ok;
        std::printf("%s kl-ref %s: %zu pos, KL mean %.3g max %.3g, argmax %zu/%zu\n",
                    ok ? "ok  " : "FAIL", refs[i].c_str(), n, n ? sum / static_cast<double>(n) : 0.0, mx, agree, n);
      }
    }

    auto same_logits = [](const std::vector<std::vector<float>>& a, int32_t anext,
                          const std::vector<std::vector<float>>& b, int32_t bnext,
                          size_t& diff, size_t& first) -> bool {
      diff = 0;
      first = SIZE_MAX;
      const size_t np = std::min(a.size(), b.size());
      for (size_t p = 0; p < np; ++p) {
        if (a[p].size() != b[p].size() ||
            std::memcmp(a[p].data(), b[p].data(), a[p].size() * sizeof(float)) != 0) {
          ++diff;
          if (first == SIZE_MAX) first = p;
        }
      }
      return diff == 0 && a.size() == b.size() && anext == bnext;
    };

    if (check_chunks) {
      for (int ch : check_chunk_sizes) {
        for (size_t i = 0; i < prompts.size(); ++i) {
          const int sl = eng.open_slot();
          std::vector<std::vector<float>> lg_ch;
          int32_t next_ch = -1;
          eng.prefill(sl, prompts[i], false, nullptr, &next_ch, true, &lg_ch, ch);
          eng.close_slot(sl);
          size_t diff = 0, first = SIZE_MAX;
          const bool ok = same_logits(all_lg[i], base_next[i], lg_ch, next_ch, diff, first);
          fails += !ok;
          std::printf("%s chunk invariance %s: chunk %d vs chunk %d, %zu positions, %zu with any bit difference%s\n",
                      ok ? "ok  " : "FAIL", prompt_names[i].c_str(), ch, base_chunk, lg_ch.size(), diff,
                      first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
        }
      }
    }

    if (check_together) {
      std::vector<int> slots(prompts.size(), -1);
      struct SlotVecGuard {
        Gemma4Engine& e;
        std::vector<int>& s;
        ~SlotVecGuard() {
          for (int sl : s) {
            if (sl >= 0) e.close_slot(sl);
          }
        }
      } sguard{eng, slots};
      for (size_t i = 0; i < prompts.size(); ++i) {
        slots[i] = eng.open_slot();
        if (slots[i] < 0) fail("gemma4 prefill: --check-together needs {} free slots (max_requests={})", prompts.size(), eng.info().max_requests);
      }
      // Interleave chunked prefill in reverse prompt order while all slots remain live concurrently.
      std::vector<std::vector<std::vector<float>>> tog_lg(prompts.size());
      std::vector<int32_t> tog_next(prompts.size(), -1);
      std::vector<size_t> off(prompts.size(), 0);
      const size_t step_sz = static_cast<size_t>(std::max(1, std::min(base_chunk, 64)));
      bool any = true;
      while (any) {
        any = false;
        for (size_t ri = prompts.size(); ri-- > 0;) {
          if (off[ri] >= prompts[ri].size()) continue;
          any = true;
          const size_t take = std::min(step_sz, prompts[ri].size() - off[ri]);
          std::vector<int32_t> slice(prompts[ri].begin() + static_cast<std::ptrdiff_t>(off[ri]),
                                     prompts[ri].begin() + static_cast<std::ptrdiff_t>(off[ri] + take));
          std::vector<std::vector<float>> part_lg;
          int32_t part_next = -1;
          eng.prefill(slots[ri], slice, false, nullptr, &part_next, true, &part_lg, base_chunk);
          for (auto& r : part_lg) tog_lg[ri].push_back(std::move(r));
          tog_next[ri] = part_next;
          off[ri] += take;
        }
      }
      for (size_t i = 0; i < prompts.size(); ++i) {
        size_t diff = 0, first = SIZE_MAX;
        const bool ok = same_logits(all_lg[i], base_next[i], tog_lg[i], tog_next[i], diff, first);
        fails += !ok;
        std::printf("%s together invariance %s: alone vs %zu prompts interleaved concurrently (reverse order), %zu positions, %zu with any bit difference%s\n",
                    ok ? "ok  " : "FAIL", prompt_names[i].c_str(), prompts.size(), tog_lg[i].size(), diff,
                    first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
      }
    }
  }

  const int reps = has_opt(opt, "bench") ? cli::parse_strict_int(get_opt(opt, "bench"), "--bench")
                   : (has_opt(opt, "reps") ? cli::parse_strict_int(get_opt(opt, "reps"), "--reps") : (keep ? 0 : 1));
  if (reps < 0) fail("gemma4: --bench/--reps must be >= 0, got {}", reps);
  for (size_t i = 0; i < prompts.size() && reps > 0; ++i) {
    if (reps >= 2) {
      const int sl = eng.open_slot();
      int32_t dummy = -1;
      eng.prefill(sl, prompts[i], false, nullptr, &dummy, false, nullptr, base_chunk);
      eng.close_slot(sl);
    }
    double best_tps = 0.0;
    for (int r = 0; r < reps; ++r) {
      const int sl = eng.open_slot();
      int32_t next_tok = -1;
      const double t0 = now_sec();
      eng.prefill(sl, prompts[i], false, nullptr, &next_tok, false, nullptr, base_chunk);
      const double dt = now_sec() - t0;
      const double tps = dt > 0.0 ? static_cast<double>(prompts[i].size()) / dt : 0.0;
      best_tps = std::max(best_tps, tps);
      eng.close_slot(sl);
      std::printf("bench %s #%d: %zu tok in %.3f s = %.1f tok/s (next=%d)\n",
                  prompt_names[i].c_str(), r, prompts[i].size(), dt, tps, next_tok);
      std::fflush(stdout);
    }
    if (reps > 1) {
      std::printf("bench %s best-of-%d: %.1f tok/s\n", prompt_names[i].c_str(), reps, best_tps);
    }
  }

  if (has_opt(opt, "decode-check")) {
    const int tail_n = cli::parse_strict_int(get_opt(opt, "decode-check"), "--decode-check");
    if (tail_n < 1) fail("gemma4 prefill: --decode-check {} must be >= 1", tail_n);
    for (size_t i = 0; i < prompts.size(); ++i) {
      const auto& p = prompts[i];
      if (static_cast<size_t>(tail_n) >= p.size()) {
        fail("gemma4 prefill: --decode-check {} must be < prompt '{}' length ({})", tail_n, prompt_names[i], p.size());
      }
      const int s1 = eng.open_slot();
      const int s2 = eng.open_slot();
      std::vector<float> lg1, lg2;
      int32_t am1 = -1, am2 = -1;
      eng.prefill(s1, p, true, &lg1, &am1, false, nullptr, base_chunk);
      const std::vector<int32_t> head(p.begin(), p.end() - tail_n);
      eng.prefill(s2, head, false, nullptr, nullptr, false, nullptr, base_chunk);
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
                  ok ? "ok  " : "FAIL", prompt_names[i].c_str(), tail_n, am1, am2, kl.kl);
      eng.close_slot(s1);
      eng.close_slot(s2);
    }
  }

  std::printf("prefill: %d failure(s)\n", fails);
  return fails ? 2 : 0;
}

}  // namespace vx::gemma4
